# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router-first MoE head push GEMM for 64 and 128 rows.

Same packed weight, mailbox layout and FP32 summation order (source rank 0, 1, 2, 3) as
`helix_head_dsmem_push_gemm`. Differences: both operands load through TMA in a seven-slot
ring, and the four split-K ranks each own every fourth token of the reduction instead of
one rank reducing them all."""

from __future__ import annotations

import dataclasses
import functools
import re
import struct
from typing import Any, NamedTuple, Optional

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from . import lamport_ar as _lam
from .lamport_allgather import (
    sanitize_f32,
)
from .lamport_ar import (
    mbarrier_test_wait_acquire_cluster,
)
from .bf16_ar_push_gemm import (
    OWNER_RANK,
    SplitKTactic,
    _AB_BUFFER_ALIGN_BYTES,
    _AB_ELEMENT_BYTES,
    _CARVEOUT_132K_MIN_BYTES,
    _CARVEOUT_132K_PAD_BYTES,
    _CTA_K,
    _EPILOG_BARRIER_ID,
    _EVICT_FIRST,
    _FP32_BYTES,
    _MAILBOX_ALIGN_BYTES,
    _MBARRIER_BYTES,
    _SMEM_CAPACITY_BYTES,
    _TMEM_POINTER_BYTES,
    _TRANSPOSE_ALIGN_BYTES,
    _align_up,
)
# The variants that clobber memory order the shared-memory accesses at both widths.
from .head_w19_asm import (
    _load_shared_f32x4,
    _load_shared_u32x4,
    _mbarrier_test_wait_cta,
    _store_shared_remote_v4,
)
from . import moe_head_shard as _mhs
from .route_ptx import _sts_v4_f32
HEAD_N_PAD = 576        # Router-First: 112 router + 16 pad (bidx 0..1) + 448 latent (bidx 2..8) = 9 x 64 M-tiles!
ROUTER_TILES = 2        # bidx 0..1 -> cols 0..111 valid FP32 router logits (28 x 16B vecs)
ROUTER_VALID_VECS = 28
OWN_VECS = 84           # 28 router + 56 latent 16B vecs per rank
ROW_BYTES = 8 * OWN_VECS * 16  # 10752 B per local token
MAX_M = 256


class _TokenStripedHeadTactic(NamedTuple):
    # Coupled Helix A/B ring with four-way token-striped reduce-scatter.
    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


_EVICT_LAST = 0x14F0000000000000
ENV_W19_H = "TLLM_K31_W19_H"
_W19_H_SMEM_HARD_CAP = 230_400
_W19_H_SPEC_RE = re.compile(r"^h:x([01]):n([01]):f([01]):t([01])$")


@dataclasses.dataclass(frozen=True)
class _W19HConfig:
    tag: str
    hyg: bool
    xor_mb: bool
    nodrain_unroll: bool
    fadd2: bool
    tmem_ovl: bool

    def compile_key(self) -> str:
        return (
            f"h:x{int(self.xor_mb)}:n{int(self.nodrain_unroll)}"
            f":f{int(self.fadd2)}:t{int(self.tmem_ovl)}"
        )


_W19_H_PRESETS = {
    "b1": _W19HConfig("b1", True, False, False, False, False),
    "b2": _W19HConfig("b2", True, True, False, False, False),
    "b3": _W19HConfig("b3", True, False, True, False, False),
    "b4": _W19HConfig("b4", True, False, False, True, False),
    "b8": _W19HConfig("b8", True, False, False, False, True),
    "b9": _W19HConfig("b9", True, True, True, True, True),
}


def w19_h_parse(raw: str) -> Optional[_W19HConfig]:
    """Fail-closed parser for TLLM_K31_W19_H (default-OFF)."""
    val = raw.strip()
    if val in ("", "0"):
        return None
    preset = _W19_H_PRESETS.get(val)
    if preset is not None:
        return preset
    m = _W19_H_SPEC_RE.match(val)
    if m is not None:
        return _W19HConfig(
            val,
            True,
            m.group(1) == "1",
            m.group(2) == "1",
            m.group(3) == "1",
            m.group(4) == "1",
        )
    raise ValueError(
        f"Invalid {ENV_W19_H}={val!r}; expected '0', one of {sorted(_W19_H_PRESETS)}, "
        "or 'h:x[01]:n[01]:f[01]:t[01]'"
    )


@dsl_user_op
def _w19_ld_volatile_v4(addr, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(4))


@dsl_user_op
def _w19_ld_nc_u64(addr, *, loc=None, ip=None):
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _w19_st_v4(addr, v0, v1, v2, v3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Int32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _w19_sts_v4_f32(smem_addr, v0, v1, v2, v3, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _w19_mbarrier_test_wait_acquire_cluster(mbar, parity, *, loc=None, ip=None):
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(mbar).ir_value(loc=loc, ip=ip), Int32(parity).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .pred p;\n\t"
            "mbarrier.test_wait.parity.acquire.cluster.shared::cta.b64 p, [$1], $2;\n\t"
            "selp.u32 $0, 1, 0, p;\n\t}",
            "=r,r,r,~{memory}",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _w19_add_f32x2(a0, a1, b0, b1, *, loc=None, ip=None):
    """Packed IEEE-754 round-to-nearest-even 2x FP32 add (Blackwell FADD2)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Float32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, b0, b1)],
        "{\n\t.reg .b64 va, vb, vc;\n\t"
        "mov.b64 va, {$2, $3};\n\t"
        "mov.b64 vb, {$4, $5};\n\t"
        "add.rn.f32x2 vc, va, vb;\n\t"
        "mov.b64 {$0, $1}, vc;\n\t}",
        "=f,=f,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


class _W5HeadTactic(NamedTuple):
    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int
    mcast_n: int
    notify_k: int
    direct: bool
    prime: bool


def _head_smem_bytes(tactic: SplitKTactic) -> int:
    token_striped = isinstance(tactic, _TokenStripedHeadTactic)
    ab = (
        _align_up(tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * tactic.ab_stages, _AB_BUFFER_ALIGN_BYTES)
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * tactic.ab_stages
    )
    cursor = _align_up(ab, _MBARRIER_BYTES) + (2 * tactic.ab_stages + 3) * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES) + _TMEM_POINTER_BYTES
    cursor = _align_up(cursor, _TRANSPOSE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _FP32_BYTES
    if tactic.split_k == 1:
        return cursor
    mailbox_elements = (
        tactic.split_k * ((tactic.mma_n + tactic.split_k - 1) // tactic.split_k) * tactic.mma_m
        if token_striped
        else (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n
    )
    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + mailbox_elements * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


class HelixHeadDsmemPushGemmKernel:
    """Router-First SM103 tcgen05 swap-AB Split-K DSMEM-reduced Head GEMM with hoisted 16B Lamport push."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool = True,
        pdl_in_epilog: bool = True,
        world: int = 8,
    ) -> None:
        if tactic.mma_m != 64:
            raise ValueError(f"HelixHeadDsmemPushGemmKernel requires mma_m=64, got {tactic.mma_m}")
        if world != 8:
            raise ValueError(f"world=8 required, got {world}")
        raw_smem = _head_smem_bytes(tactic)
        if raw_smem + 1024 > _SMEM_CAPACITY_BYTES:
            raise ValueError(
                f"Tactic {tactic} needs {raw_smem} B SMEM > capacity {_SMEM_CAPACITY_BYTES} B"
            )
        smem_bytes = min(_align_up(raw_smem, 1024) + 1024, _SMEM_CAPACITY_BYTES)
        if _CARVEOUT_132K_MIN_BYTES < smem_bytes < _CARVEOUT_132K_PAD_BYTES:
            smem_bytes = _CARVEOUT_132K_PAD_BYTES
        self.smem_bytes = smem_bytes
        self.world = world
        self.mcast_n = 1
        self.w5_direct = False
        self.w19_hyg = False
        self.w19_xor_mb = False
        self.w19_nodrain_unroll = False
        self.w19_fadd2 = False
        self.w19_tmem_ovl = False
        self.token_striped = isinstance(tactic, _TokenStripedHeadTactic)
        if self.token_striped and (tactic.mma_m != 64 or tactic.mma_n != 32 or tactic.split_k != 4):
            raise ValueError("token-striped Helix headpush requires mma_m=64, mma_n=32, split_k=4")
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.pdl_in_epilog = pdl_in_epilog

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(f"values_per_thread={values_per_thread} not divisible by 4")
        if self.token_striped:
            self.codex_slot = ((self.cta_n + self.split_k - 1) // self.split_k) * self.cta_m
            self.mailbox_elements = self.split_k * self.codex_slot
            self.expected_transaction_bytes = (
                (self.cta_n // self.split_k) * self.cta_m * _FP32_BYTES * (self.split_k - 1)
            )
        else:
            self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * values_per_thread
            self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            b,
            c,
            a_smem_layout_staged,
            peer_ptrs,
            flags,
            rank,
            m_own,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, a_smem_layout_staged, alignment=_AB_BUFFER_ALIGN_BYTES
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES).iterator
        bar_empty = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES).iterator
        bar_tma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        bar_mma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        bar_tmem_alloc = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_TMEM_POINTER_BYTES).iterator

        staging = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=_TRANSPOSE_ALIGN_BYTES,
        )

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        else:
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tile_count = cute.ceil_div(cute.size(mB, mode=[1]), self.cta_k) // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(mA, cute.slice_(mnk_tiler, (None, 0, None)), (None, None, None))
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1),
                cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
            )
            self.dma_warp_a(
                bar_full, bar_empty, tma_atom_a,
                tAgA[(None, bidx, None, l_idx)], tAsA,
                cute.size_in_bytes(ab_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))),
                k_tile_start, k_tile_count,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full, bar_empty, bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB, cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start, k_tile_count, False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
                tiled_mma, sA, sB, tmem_base_ptr, acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                utils.LayoutEnum.from_tensor(mC),
                mailbox, bar_reduce, split_rank, staging,
                cute.size(mC, mode=[1]), n_idx, bidx,
                peer_ptrs, flags, rank, m_own,
            )

    @cute.experimental.jit
    def dma_warp_a(
        self, bar_full, bar_empty, tma_atom_a, tAgA_slice, tAsA,
        tx_bytes: cutlass.Constexpr, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
            cute.copy(
                tma_atom_a, tAgA_slice[(None, k_tile_start + k_tile)], tAsA[(None, stage)],
                tma_bar_ptr=bar_full + stage, cache_policy=cutlass.Int64(_EVICT_FIRST),
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def dma_warp(
        self, bar_full, bar_empty, bar_tma_epilog, g_tile, s_tile, cta_v_map,
        k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32, is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.pdl_in_epilog):
                cute.arch.griddepcontrol_launch_dependents()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(self, bar_empty, empty_phase: cutlass.Int32, k_tile_count: cutlass.Int32):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
        tiled_mma, sA, sB, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr, k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            _mbarrier_test_wait_cta(bar_full + stage, full_phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for k_block in range(mma_inst_tile_k):
                mma_atom.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) if k_block == 0 else True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        staging: cute.Tensor,
        rows: cutlass.Int32,
        n_idx: cutlass.Int32,
        m_idx: cutlass.Int32,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                cutlass.Float32,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        # Precompute ALL destination Lamport addresses in registers while MMA runs!
        # Router (m_idx < 2): 16 chunks/tok; Latent (m_idx >= 2): 8 chunks/tok -> max iters = cta_n*16 // 128
        rot_chunks_per_tok = self.cta_m // 4  # 16
        lat_chunks_per_tok = self.cta_m // 8  # 8
        tot_rot = self.cta_n * rot_chunks_per_tok
        tot_lat = self.cta_n * lat_chunks_per_tok
        n_rot_iters = (tot_rot + self.epilog_threads - 1) // self.epilog_threads
        n_lat_iters = (tot_lat + self.epilog_threads - 1) // self.epilog_threads
        dst_addrs = cute.make_rmem_tensor((n_rot_iters,), cutlass.Int64)

        ts_dst = Int64(0)
        ts_cur = Int32(0)
        ts_nbytes = Int32(0)
        if cutlass.const_expr(self.token_striped):
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(self.w19_hyg):
                cur, _d, nbytes, _s = _w19_ld_volatile_v4(flags)
            else:
                cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags)
            ts_cur = cur
            ts_nbytes = nbytes
            if cutlass.const_expr(not self.w19_tmem_ovl):
                tok_in_tile = (epi_tid // Int32(8)) * Int32(self.split_k) + split_rank
                tok = n_idx * Int32(self.cta_n) + tok_in_tile
                vec8 = epi_tid & Int32(7)
                if tok_in_tile < Int32(self.cta_n) and tok < rows:
                    j = Int32(28) + (m_idx - Int32(ROUTER_TILES)) * Int32(8) + vec8
                    if m_idx < Int32(ROUTER_TILES):
                        j = m_idx * Int32(16) + vec8 * Int32(2)
                    if m_idx >= Int32(ROUTER_TILES) or j < Int32(ROUTER_VALID_VECS):
                        q = tok // m_own
                        if cutlass.const_expr(self.w19_hyg):
                            peer = _w19_ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        else:
                            peer = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        off = Int64(tok - q * m_own) * Int64(ROW_BYTES) + Int64(rank * Int32(OWN_VECS) + j) * Int64(16)
                        ts_dst = _lam.stage_addr(peer, cur, Int32(0), 1, nbytes) + off
        elif split_rank == OWNER_RANK:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags)
            if m_idx < Int32(ROUTER_TILES):
                for i in cutlass.range_constexpr(n_rot_iters):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(rot_chunks_per_tok)
                    col_vec = chunk - token * Int32(rot_chunks_per_tok)
                    j_local = m_idx * Int32(16) + col_vec
                    tok = n_idx * Int32(self.cta_n) + token
                    if chunk < Int32(tot_rot) and tok < rows and j_local < Int32(ROUTER_VALID_VECS):
                        q = tok // m_own
                        local_t = tok - q * m_own
                        peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        push_off = Int64(local_t) * Int64(ROW_BYTES) + Int64(
                            rank * Int32(OWN_VECS) + j_local
                        ) * Int64(16)
                        dst_addrs[i] = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + push_off
                    else:
                        dst_addrs[i] = Int64(0)
            else:
                lat_tile = m_idx - Int32(ROUTER_TILES)
                for i in cutlass.range_constexpr(n_lat_iters):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(lat_chunks_per_tok)
                    col_vec = chunk - token * Int32(lat_chunks_per_tok)
                    tok = n_idx * Int32(self.cta_n) + token
                    if chunk < Int32(tot_lat) and tok < rows:
                        q = tok // m_own
                        local_t = tok - q * m_own
                        peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        push_off = Int64(local_t) * Int64(ROW_BYTES) + Int64(
                            rank * Int32(OWN_VECS) + Int32(28) + lat_tile * Int32(8) + col_vec
                        ) * Int64(16)
                        dst_addrs[i] = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + push_off
                    else:
                        dst_addrs[i] = Int64(0)

        _mbarrier_test_wait_cta(bar_mma_epilog, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        if cutlass.const_expr(self.w19_tmem_ovl):
            if epi_tid == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
            tok_in_tile_o = (epi_tid // Int32(8)) * Int32(self.split_k) + split_rank
            tok_o = n_idx * Int32(self.cta_n) + tok_in_tile_o
            vec8_o = epi_tid & Int32(7)
            if tok_in_tile_o < Int32(self.cta_n) and tok_o < rows:
                j_o = Int32(28) + (m_idx - Int32(ROUTER_TILES)) * Int32(8) + vec8_o
                if m_idx < Int32(ROUTER_TILES):
                    j_o = m_idx * Int32(16) + vec8_o * Int32(2)
                if m_idx >= Int32(ROUTER_TILES) or j_o < Int32(ROUTER_VALID_VECS):
                    q_o = tok_o // m_own
                    peer_o = _w19_ld_nc_u64(peer_ptrs + Int64(q_o) * Int64(8))
                    off_o = Int64(tok_o - q_o * m_own) * Int64(ROW_BYTES) + Int64(rank * Int32(OWN_VECS) + j_o) * Int64(16)
                    ts_dst = _lam.stage_addr(peer_o, ts_cur, Int32(0), 1, ts_nbytes) + off_o
        cute.arch.fence_view_async_tmem_load()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Release dependent (OwnerA2AStage) right as MMA completes & non-owner CTAs exit!
        if cutlass.const_expr(self.use_pdl and self.pdl_in_epilog):
            cute.arch.griddepcontrol_launch_dependents()

        if cutlass.const_expr(self.token_striped):
            cute_ext.partition_and_copy(thr_t2r, rAcc, staging)
            cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)
            self._token_striped_scatter(staging, mailbox, bar_reduce, split_rank, epi_tid, m_idx, ts_dst)
            return

        # Cluster DSMEM FP32 split-K reduction into OWNER_RANK
        if cutlass.const_expr(self.split_k > 1):
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx], rAcc[value_idx + 1], rAcc[value_idx + 2], rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + (value_idx // 4) * group_stride
                        + epi_tid * 4,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
                while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                    pass
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        partials = _load_shared_f32x4(
                            mailbox.iterator
                            + peer * values_per_peer
                            + (value_idx // 4) * group_stride
                            + epi_tid * 4
                        )
                        for lv in cutlass.range_constexpr(4):
                            rAcc[value_idx + lv] = rAcc[value_idx + lv] + partials[lv]

        if split_rank == OWNER_RANK:
            cute_ext.partition_and_copy(thr_t2r, rAcc, staging)
            cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)

            if m_idx < Int32(ROUTER_TILES):
                # Router-First tiles (bidx 0..1): pure hoisted 16B FP32 unicast push!
                for i in cutlass.range_constexpr(n_rot_iters):
                    dst = dst_addrs[i]
                    if dst != Int64(0):
                        chunk = epi_tid + Int32(i * self.epilog_threads)
                        token = chunk // Int32(rot_chunks_per_tok)
                        col_vec = chunk - token * Int32(rot_chunks_per_tok)
                        v = _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + col_vec * Int32(4))
                        _lam.st_v4(
                            dst,
                            sanitize_f32(v[0]),
                            sanitize_f32(v[1]),
                            sanitize_f32(v[2]),
                            sanitize_f32(v[3]),
                        )
            else:
                # Latent tiles (bidx 2..8): pure hoisted 16B BF16 unicast push!
                for i in cutlass.range_constexpr(n_lat_iters):
                    dst = dst_addrs[i]
                    if dst != Int64(0):
                        chunk = epi_tid + Int32(i * self.epilog_threads)
                        token = chunk // Int32(lat_chunks_per_tok)
                        col_vec = chunk - token * Int32(lat_chunks_per_tok)
                        col = col_vec * Int32(8)
                        va = _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + col)
                        vb = _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + col + Int32(4))
                        _lam.st_v4(
                            dst,
                            sanitize_f32(_mhs._bf16x2_of_f32_words(va[0], va[1])),
                            sanitize_f32(_mhs._bf16x2_of_f32_words(va[2], va[3])),
                            sanitize_f32(_mhs._bf16x2_of_f32_words(vb[0], vb[1])),
                            sanitize_f32(_mhs._bf16x2_of_f32_words(vb[2], vb[3])),
                        )


    @cute.experimental.jit
    def _token_striped_scatter(
        self, staging, mailbox, bar_reduce, split_rank: Int32, epi_tid: Int32,
        m_idx: Int32, dst: Int64,
    ):
        # Fix x (the token tile) and vary only y (the split) in the cluster.
        lane_x = cute.arch.block_idx_in_cluster() % self.mcast_n
        # Each destination owns tokens d, d+4, ... and a source-major mailbox.
        # FP32 addition is deliberately source-rank ordered: 0,1,2,3.
        if cutlass.const_expr(not self.w19_tmem_ovl):
            if epi_tid == Int32(0):
                cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
        if cutlass.const_expr(self.w5_direct):
            # 128 threads = 8 rows x 16 vectors. All lanes name one peer per remote pass.
            if cutlass.const_expr(self.w19_xor_mb):
                mb_tok8 = epi_tid >> Int32(4)
                mb_vec8 = (epi_tid & Int32(15)) >> Int32(1)
                mb_half = epi_tid & Int32(1)
                mb_within = Int32(4) * (
                    (mb_tok8 * Int32(2) + mb_half) * Int32(8) + (mb_vec8 ^ (mb_half * Int32(4)))
                )
                target = mailbox.iterator + split_rank * Int32(self.codex_slot) + mb_within
            else:
                target = mailbox.iterator + split_rank * self.codex_slot + epi_tid * 4
            # Local producer does a contiguous copy first. Peer transfers follow in rank-relative order.
            local_tok = (epi_tid >> 4) * 4 + split_rank
            mine = _load_shared_f32x4(staging.iterator + local_tok * 64 + (epi_tid & 15) * 4)
            if cutlass.const_expr(self.w19_hyg):
                _w19_sts_v4_f32(target.toint(), mine[0], mine[1], mine[2], mine[3])
            else:
                _sts_v4_f32(target.toint(), mine[0], mine[1], mine[2], mine[3])
            for hop in cutlass.range_constexpr(1, 4):
                dest = (split_rank + Int32(hop)) & Int32(3)
                token = (epi_tid >> 4) * 4 + dest
                w = _load_shared_f32x4(staging.iterator + token * 64 + (epi_tid & 15) * 4)
                _store_shared_remote_v4(w[0], w[1], w[2], w[3], target, bar_reduce, dest * self.mcast_n + lane_x)
        else:
            for sweep in cutlass.range_constexpr(self.cta_n // 8):
                vec = epi_tid + Int32(sweep * 128)
                tok = vec // Int32(16)
                dest = tok % self.split_k
                if cutlass.const_expr(self.w19_xor_mb):
                    mb_tok8 = tok // Int32(self.split_k)
                    mb_vec8 = (vec & Int32(15)) >> Int32(1)
                    mb_half = vec & Int32(1)
                    within = Int32(4) * (
                        (mb_tok8 * Int32(2) + mb_half) * Int32(8) + (mb_vec8 ^ (mb_half * Int32(4)))
                    )
                else:
                    within = (tok // self.split_k) * self.cta_m + (vec & 15) * 4
                target = mailbox.iterator + split_rank * self.codex_slot + within
                w = _load_shared_f32x4(staging.iterator + vec * 4)
                if dest == split_rank:
                    if cutlass.const_expr(self.w19_hyg):
                        _w19_sts_v4_f32(target.toint(), w[0], w[1], w[2], w[3])
                    else:
                        _sts_v4_f32(target.toint(), w[0], w[1], w[2], w[3])
                else:
                    _store_shared_remote_v4(w[0], w[1], w[2], w[3], target, bar_reduce, dest * self.mcast_n + lane_x)
        cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)
        if cutlass.const_expr(self.w19_hyg):
            while _w19_mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == Int32(0):
                pass
        else:
            while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                pass
        if dst != Int64(0):
            sums = [None] * 8
            if cutlass.const_expr(self.w19_xor_mb):
                c_tok8 = epi_tid >> Int32(3)
                c_vec8 = epi_tid & Int32(7)
                c_off0 = c_tok8 * Int32(64) + c_vec8 * Int32(4)
                c_off1 = c_tok8 * Int32(64) + Int32(32) + (c_vec8 ^ Int32(4)) * Int32(4)
                for src in cutlass.range_constexpr(self.split_k):
                    v0 = _load_shared_f32x4(mailbox.iterator + Int32(src * self.codex_slot) + c_off0)
                    v1 = _load_shared_f32x4(mailbox.iterator + Int32(src * self.codex_slot) + c_off1)
                    if cutlass.const_expr(src == 0):
                        for j in cutlass.range_constexpr(4):
                            sums[j] = v0[j]
                            sums[4 + j] = v1[j]
                    elif cutlass.const_expr(self.w19_fadd2):
                        sums[0], sums[1] = _w19_add_f32x2(sums[0], sums[1], v0[0], v0[1])
                        sums[2], sums[3] = _w19_add_f32x2(sums[2], sums[3], v0[2], v0[3])
                        sums[4], sums[5] = _w19_add_f32x2(sums[4], sums[5], v1[0], v1[1])
                        sums[6], sums[7] = _w19_add_f32x2(sums[6], sums[7], v1[2], v1[3])
                    else:
                        for j in cutlass.range_constexpr(4):
                            sums[j] = sums[j] + v0[j]
                            sums[4 + j] = sums[4 + j] + v1[j]
            else:
                for src in cutlass.range_constexpr(self.split_k):
                    for half in cutlass.range_constexpr(2):
                        v = _load_shared_f32x4(
                            mailbox.iterator + Int32(src * self.codex_slot + half * 4) + epi_tid * 8
                        )
                        if cutlass.const_expr(src == 0):
                            for j in cutlass.range_constexpr(4):
                                sums[half * 4 + j] = v[j]
                        elif cutlass.const_expr(self.w19_fadd2):
                            p0 = half * 4
                            sums[p0], sums[p0 + 1] = _w19_add_f32x2(sums[p0], sums[p0 + 1], v[0], v[1])
                            sums[p0 + 2], sums[p0 + 3] = _w19_add_f32x2(sums[p0 + 2], sums[p0 + 3], v[2], v[3])
                        else:
                            for j in cutlass.range_constexpr(4):
                                p = half * 4 + j
                                sums[p] = sums[p] + v[j]
            words = [sums[i].bitcast(Uint32) for i in range(8)]
            if m_idx < Int32(ROUTER_TILES):
                for half in cutlass.range_constexpr(2):
                    i = half * 4
                    if cutlass.const_expr(self.w19_hyg):
                        _w19_st_v4(dst + Int64(half * 16), sanitize_f32(words[i]), sanitize_f32(words[i + 1]),
                                   sanitize_f32(words[i + 2]), sanitize_f32(words[i + 3]))
                    else:
                        _lam.st_v4(dst + Int64(half * 16), sanitize_f32(words[i]), sanitize_f32(words[i + 1]),
                                   sanitize_f32(words[i + 2]), sanitize_f32(words[i + 3]))
            else:
                if cutlass.const_expr(self.w19_hyg):
                    _w19_st_v4(
                        dst,
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[0], words[1])),
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[2], words[3])),
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[4], words[5])),
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[6], words[7])),
                    )
                else:
                    _lam.st_v4(
                        dst,
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[0], words[1])),
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[2], words[3])),
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[4], words[5])),
                        sanitize_f32(_mhs._bf16x2_of_f32_words(words[6], words[7])),
                    )


class W8WeightHeadPush(HelixHeadDsmemPushGemmKernel):
    """Router-first W8 head. Only A is shared by adjacent token tiles."""

    def __init__(self, *, tactic, use_pdl, pdl_in_epilog, world, w19_h: Optional[_W19HConfig] = None):
        if (tactic.mma_m, tactic.mma_n, tactic.split_k) != (64, 32, 4):
            raise ValueError(tactic)
        super().__init__(tactic=_TokenStripedHeadTactic(64, 32, 4, 7), use_pdl=use_pdl,
                         pdl_in_epilog=pdl_in_epilog, world=world)
        self.num_ab_stage = tactic.ab_stages
        self.w5_prime = tactic.prime
        self.w5_direct = tactic.direct
        self.notify_k = tactic.notify_k
        self.mcast_n = tactic.mcast_n
        self.cluster_shape = (self.mcast_n, self.split_k, 1)
        # _head_smem_bytes counts staging and the source-major mailbox separately.
        raw = _head_smem_bytes(_TokenStripedHeadTactic(*tactic[:4])) - 64 * 32 * _FP32_BYTES
        self.smem_bytes = _align_up(raw, 1024) + 1024
        if self.smem_bytes > _SMEM_CAPACITY_BYTES:
            raise ValueError((tactic, self.smem_bytes))
        if w19_h is not None and (1024 + self.smem_bytes > _W19_H_SMEM_HARD_CAP):
            raise ValueError(
                f"W19-B SMEM hard cap exceeded: 1024 + {self.smem_bytes} > {_W19_H_SMEM_HARD_CAP} for {tactic}"
            )
        if w19_h is not None:
            self.w19_hyg = bool(w19_h.hyg)
            self.w19_xor_mb = bool(w19_h.xor_mb and self.w5_direct and self.cta_n == 32 and self.split_k == 4)
            self.w19_nodrain_unroll = bool(
                w19_h.nodrain_unroll and self.mcast_n == 1 and self.w5_prime and self.num_ab_stage == 7
            )
            self.w19_fadd2 = bool(w19_h.fadd2)
            self.w19_tmem_ovl = bool(w19_h.tmem_ovl and self.token_striped)

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SMulticastOp(tcgen05.CtaGroup.ONE)
            if cutlass.const_expr(self.mcast_n == 2) else cpasync.CopyBulkTensorTileG2SOp(),
            a, a_smem_layout, mnk_tiler, tiled_mma, (1, 1, self.mcast_n, 1),
        )
        b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        b_smem_layout = cute.slice_(b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(),
            b, b_smem_layout, mnk_tiler, tiled_mma, (1, 1, 1, 1),
        )
        self.kernel_w8_weight(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            b,
            c,
            a_smem_layout_staged,
            b_smem_layout_staged,
            peer_ptrs,
            flags,
            rank,
            m_own,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[1], self.cta_n),
                self.split_k,
                cute.ceil_div(c.layout.shape[0], self.cta_m),
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel_w8_weight(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_tma: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        n_idx = block_idx[0]
        bidx = block_idx[2]
        l_idx = Int32(0)

        cr = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        cta_x = cr % self.mcast_n
        split_rank = cr // self.mcast_n
        a_mcast_mask = None
        if cutlass.const_expr(self.mcast_n == 2):
            v = cute.make_layout((1, 1, self.mcast_n, self.split_k))
            a_mcast_mask = cpasync.create_tma_multicast_mask(
                v, (Int32(0), Int32(0), cta_x, split_rank), mcast_mode=2
            )
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, a_smem_layout_staged, alignment=_AB_BUFFER_ALIGN_BYTES
        )
        sB = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, b_smem_layout_staged, alignment=_AB_BUFFER_ALIGN_BYTES
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES).iterator
        bar_empty = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES).iterator
        if cutlass.const_expr(self.w19_hyg):
            bar_mma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
            bar_tma_epilog = bar_mma_epilog
        else:
            bar_tma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
            bar_mma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        bar_tmem_alloc = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_TMEM_POINTER_BYTES).iterator

        # Local staging becomes writable after the inherited MMA completion wait. Keep all 8 KiB of the mailbox separate.
        staging = cute.make_tensor(
            cute.recast_ptr(sA.iterator, dtype=cutlass.Float32),
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
        )
        mailbox = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(self.mailbox_elements),
            alignment=_MAILBOX_ALIGN_BYTES,
        )
        bar_reduce = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, self.mcast_n)
                if cutlass.const_expr(not self.w19_hyg):
                    cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()

        k_tile_count = cute.ceil_div(cute.size(mB, mode=[1]), self.cta_k) // self.split_k
        k_tile_start = split_rank * k_tile_count

        cute.arch.cluster_wait()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(mA, cute.slice_(mnk_tiler, (None, 0, None)), (None, None, None))
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, cta_x, cute.make_layout(self.mcast_n),
                cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
            )
            self._dma_warp_a_w8(
                bar_full, bar_empty, tma_atom_a,
                tAgA[(None, bidx, None, l_idx)], tAsA,
                cute.size_in_bytes(ab_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))),
                k_tile_start, k_tile_count, a_mcast_mask,
            )
        elif warp_idx == 1:
            cpasync.prefetch_descriptor(tma_atom_b)
            gB = cute.local_tile(mB_tma, cute.slice_(mnk_tiler, (0, None, None)), (None, None, None))
            tCgB = tiled_mma.get_slice(0).partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout(1),
                cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
            )
            self._dma_warp_b_tma(
                bar_full, bar_empty, tma_atom_b,
                tBgB[(None, n_idx, None, l_idx)], tBsB,
                cute.size_in_bytes(ab_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0))),
                k_tile_start, k_tile_count,
            )
        elif warp_idx == 2:
            self._mma_warp_w8(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
                tiled_mma, sA, sB, tmem_base_ptr, acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count, a_mcast_mask,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                utils.LayoutEnum.from_tensor(mC),
                mailbox, bar_reduce, split_rank, staging, cute.size(mC, mode=[1]),
                n_idx, bidx, peer_ptrs, flags, rank, m_own,
            )

    @cute.experimental.jit
    def _dma_warp_a_w8(
        self, bar_full, bar_empty, tma_atom_a, tAgA_slice, tAsA,
        tx_bytes: cutlass.Constexpr, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
        a_mcast_mask,
    ):
        mask_args = {"mcast_mask": a_mcast_mask} if cutlass.const_expr(self.mcast_n == 2) else {}
        stages = self.num_ab_stage
        if cutlass.const_expr(self.w5_prime):
            # This specialization is exactly two trips through a seven-slot ring.
            # Virgin stages are initially empty, so their first acquire is redundant.
            for k_tile in cutlass.range_constexpr(14):
                stage = k_tile % 7
                if cutlass.const_expr(k_tile >= 7):
                    _mbarrier_test_wait_cta(bar_empty + stage, Int32(0))
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
                cute.copy(
                    tma_atom_a, tAgA_slice[(None, k_tile_start + Int32(k_tile))], tAsA[(None, stage)],
                    tma_bar_ptr=bar_full + stage, **mask_args,
                    cache_policy=cutlass.Int64(_EVICT_FIRST),
                )
            empty_phase = Int32(1)
        else:
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
                cute.copy(
                    tma_atom_a, tAgA_slice[(None, k_tile_start + k_tile)], tAsA[(None, stage)],
                    tma_bar_ptr=bar_full + stage, **mask_args,
                    cache_policy=cutlass.Int64(_EVICT_FIRST),
                )
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
        if cutlass.const_expr(not self.w19_nodrain_unroll):
            self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _dma_warp_b_tma(
        self, bar_full, bar_empty, tma_atom_b, tBgB_slice, tBsB,
        tx_bytes: cutlass.Constexpr, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.pdl_in_epilog and self.notify_k < 0):
                cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.w5_prime):
            # This specialization is exactly two trips through a seven-slot ring.
            # Virgin stages are initially empty, so their first acquire is redundant.
            for k_tile in cutlass.range_constexpr(14):
                stage = k_tile % 7
                if cutlass.const_expr(k_tile >= 7):
                    _mbarrier_test_wait_cta(bar_empty + stage, Int32(0))
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
                cute.copy(
                    tma_atom_b, tBgB_slice[(None, k_tile_start + Int32(k_tile))], tBsB[(None, stage)],
                    tma_bar_ptr=bar_full + stage, cache_policy=cutlass.Int64(_EVICT_LAST),
                )
                if cutlass.const_expr(self.use_pdl and self.notify_k >= 0):
                    if cutlass.const_expr(k_tile == self.notify_k):
                        cute.arch.griddepcontrol_launch_dependents()
            empty_phase = Int32(1)
        else:
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % stages
                _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
                cute.copy(
                    tma_atom_b, tBgB_slice[(None, k_tile_start + k_tile)], tBsB[(None, stage)],
                    tma_bar_ptr=bar_full + stage, cache_policy=cutlass.Int64(_EVICT_LAST),
                )
                if cutlass.const_expr(self.use_pdl and self.notify_k >= 0):
                    if k_tile == self.notify_k:
                        cute.arch.griddepcontrol_launch_dependents()
                if stage == stages - 1:
                    empty_phase = empty_phase ^ 1
        if cutlass.const_expr(not self.w19_nodrain_unroll):
            self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _mma_warp_w8(
        self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
        tiled_mma, sA, sB, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr, k_tile_count: cutlass.Int32,
        a_mcast_mask,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        if cutlass.const_expr(self.w19_nodrain_unroll):
            for k_tile in cutlass.range_constexpr(14):
                stage = k_tile % 7
                full_phase_c = 0 if k_tile < 7 else 1
                _mbarrier_test_wait_cta(bar_full + stage, Int32(full_phase_c))
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                for k_block in cutlass.range_constexpr(mma_inst_tile_k):
                    mma_atom.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) if k_block == 0 else True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                if cutlass.const_expr(k_tile + 7 < 14):
                    with cute.arch.elect_one():
                        tcgen05.commit(bar_empty + stage, None, self.cta_group)
        else:
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.num_ab_stage
                _mbarrier_test_wait_cta(bar_full + stage, full_phase)
                prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
                for k_block in range(mma_inst_tile_k):
                    mma_atom.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) if k_block == 0 else True)
                    cute_ext.dot(
                        mma_atom,
                        cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                        cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                        accumulator,
                    )
                with cute.arch.elect_one():
                    tcgen05.commit(bar_empty + stage, a_mcast_mask, self.cta_group)
                if stage == self.num_ab_stage - 1:
                    full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)


@cute.experimental.jit
def _launch_head_push(
    gemm_op: cutlass.Constexpr,
    weight: cute.Tensor,
    tokens: cute.Tensor,
    out: cute.Tensor,
    rows: Int32,
    peer_ptrs: cutlass.Int64,
    flags: cutlass.Int64,
    rank: Int32,
    m_own: Int32,
    stream: _cuda.CUstream,
):
    k = cute.size(weight, mode=[1])
    m_a = cute.make_tensor(weight.iterator, cute.make_layout((HEAD_N_PAD, k, 1), stride=(k, 1, 0)))
    m_b = cute.make_tensor(tokens.iterator, cute.make_layout((rows, k, 1), stride=(k, 1, 0)))
    m_c = cute.make_tensor(out.iterator, cute.make_layout((HEAD_N_PAD, rows, 1), stride=(1, HEAD_N_PAD, 0)))
    gemm_op(m_a, m_b, m_c, peer_ptrs, flags, rank, m_own, stream)


@functools.cache
def _compiled_head_dsmem_push_impl(
    tactic: SplitKTactic,
    k: int,
    use_pdl: bool,
    pdl_in_epilog: bool,
    device_index: int,
    w19_h_key: str,
):
    device = torch.device("cuda", device_index)
    assert k == 7168 and use_pdl and isinstance(tactic,_W5HeadTactic)
    cls = W8WeightHeadPush
    extra_kw = {"w19_h": w19_h_parse(w19_h_key)}
    kernel = cls(
        tactic=tactic, use_pdl=use_pdl, pdl_in_epilog=pdl_in_epilog, world=8, **extra_kw
    )
    weight = torch.empty((HEAD_N_PAD, k), dtype=torch.bfloat16, device=device)
    tokens = torch.empty((MAX_M, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((MAX_M, HEAD_N_PAD), dtype=torch.float32, device=device)
    return cute_ext.compile(
        _launch_head_push,
        kernel,
        from_dlpack(weight, assumed_align=32),
        from_dlpack(tokens, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        from_dlpack(out, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        Int32(MAX_M),
        cutlass.Int64(0),
        cutlass.Int64(0),
        Int32(0),
        Int32(MAX_M // 8),
        _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def run_head_dsmem_push(
    x: torch.Tensor,
    w_head_576: torch.Tensor,
    out_dummy: torch.Tensor,
    ws: Any,
    tactic: SplitKTactic,
    *,
    use_pdl: bool = True,
    pdl_in_epilog: bool = True,
) -> None:
    m, k = x.shape
    assert ws.world == 8
    fn = _compiled_head_dsmem_push_impl(
        tactic, k, bool(use_pdl), bool(pdl_in_epilog), x.device.index, _VARIANT[m]
    )
    fn(
        from_dlpack(w_head_576.detach(), assumed_align=32),
        from_dlpack(x, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        from_dlpack(out_dummy, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        Int32(m),
        cutlass.Int64(ws.peer_ptrs.data_ptr()),
        cutlass.Int64(ws.flags.data_ptr()),
        Int32(ws.rank),
        Int32(m // ws.world),
        _cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )


TACTIC = _W5HeadTactic(64, 32, 4, 7, 1, -1, True, True)
_VARIANT = {64: "h:x1:n0:f1:t0", 128: "0"}


def precompile(rows: int, pdl_in_epilog: bool, device_index: int) -> None:
    _compiled_head_dsmem_push_impl(TACTIC, 7168, True, pdl_in_epilog, device_index, _VARIANT[rows])
