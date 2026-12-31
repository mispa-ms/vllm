# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools


import cuda.bindings.driver as cuda

import cutlass

import cutlass.cute as cute

import cutlass.utils as utils

import cutlass.utils.blackwell_helpers as sm100_utils

import cutlass.utils.blockscaled_layout as blockscaled_utils

import torch

from cutlass import Int32, Int64

from cutlass.cute.nvgpu import OperandMajorMode, cpasync, tcgen05

from cutlass.cute.runtime import make_ptr

from cutlass.cutlass_dsl import dsl_user_op

from vllm.k31_genphase import col_mx as mx

from . import kda_fab, kda_qkvg_pair128 as pair128




_M, _N, _K = 128, 6144, 7168

_H, _N1, _N2 = 12, 144, 1536

_Q_CTAS = 96

_F_CTAS = 48

_GRID_CTAS = _Q_CTAS + _F_CTAS  # 144 = 72 x C2 <= 152 SMs, ZERO padding CTAs!

_K_CHUNK = kda_fab._K_CHUNK

_NUM_PARAMS = kda_fab._NUM_PARAMS

_P_M = kda_fab._P_M

_P_HALF = kda_fab._P_HALF

_P_RANK = kda_fab._P_RANK

_TMA_WARP = mx._TMA_WARP

_MMA_WARP = mx._MMA_WARP

def _check_smem(q_bytes: int, f_bytes: int) -> int:
    smem_bytes = ((max(q_bytes, f_bytes) + 1023) // 1024) * 1024
    if smem_bytes > mx._MID_SMEM_CAPACITY:
        raise ValueError(f"FusedQkvgFabM128 SMEM {smem_bytes} > {mx._MID_SMEM_CAPACITY}")
    return smem_bytes

@dsl_user_op
def _q_barrier_256(*, loc=None, ip=None):
    mx._asm(None, [], "barrier.sync 5, 256;", "", loc=loc, ip=ip)

class FusedQkvgFabM128(pair128.KdaQkvgPair128):
    """Single C2 launch fusing KdaQkvgPair128 (96 CTAs) + K3KdaFab M=128 (48 CTAs)."""

    def __init__(self, *, use_pdl: bool = True, late_pdl_kt: int = -1, fab_pdl_late: bool = False):
        super().__init__()
        self.use_pdl = bool(use_pdl)
        self.late_pdl_kt = int(late_pdl_kt)
        self.fab_pdl_late = bool(fab_pdl_late)
        # A release inside the weight loop comes after the first stage was consumed, so
        # after the grid dependency wait: the producer of the input has finished.
        steps = range(self.a_stages, self.kt_total // 2)
        if self.late_pdl_kt > 0 and self.late_pdl_kt not in steps:
            raise ValueError(f"no release point at weight step {self.late_pdl_kt}")
        cfg = kda_fab.default_config(16, _N2, _K)
        self.fab = kda_fab.K3KdaFabKernel(cfg, 16, _N1, _N2, _K, _H, self.use_pdl)
        if self.fab.num_ctas != _F_CTAS:
            raise ValueError(f"Expected 48 FAB CTAs for M=128 TP8, got {self.fab.num_ctas}")
        if self.fab.threads < self._THREADS:
            raise ValueError(f"Expected FAB threads >= {self._THREADS}, got {self.fab.threads}")
        self.fused_threads = self.fab.threads  # 416 (13 warps)

    @cute.jit
    def __call__(
        self,
        w_ptr: cute.Pointer,
        xq_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        ws_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        w1_ptr: cute.Pointer,
        x_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        m: Int32,
        w2_addr: Int64,
        beta_addr: Int64,
        fg_addr: Int64,
        ws_addr: Int64,
        state_addr: Int64,
        stream: cuda.CUstream,
    ):
        n, k = self.n, self.k
        mW = cute.make_tensor(w_ptr, cute.make_layout((n, k, 1), stride=(k, 1, n * k)))
        mXq = cute.make_tensor(xq_ptr, cute.make_layout((m, k, 1), stride=(k, 1, m * k)))
        mWS = cute.make_tensor(
            ws_ptr, cute.make_layout((mx._ceil_div(n, mx.MMA_M) * (k // mx.CTA_K) * 512,))
        )
        mOut = cute.make_tensor(out_ptr, cute.make_layout((m, n), stride=(n, 1)))

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            cutlass.Float8E4M3FN,
            cutlass.Float8E4M3FN,
            OperandMajorMode.K,
            OperandMajorMode.K,
            cutlass.Float8E8M0FNU,
            mx.SF_VEC,
            tcgen05.CtaGroup.ONE,
            (mx.MMA_M, self.mma_n),
        )
        a_layout = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.a_stages
        )
        b_layout = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, cutlass.Float8E4M3FN, self.b_stages
        )
        sfa_layout = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, mx.SF_VEC, self.a_stages
        )
        sfb_layout = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, mx.SF_VEC, self.b_stages
        )
        cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((1, 1, 1)), (tiled_mma.thr_id.shape,)
        )
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mW,
            cute.slice_(a_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
            mXq,
            cute.slice_(b_layout, (None, None, None, 0)),
            self.mma_tiler,
            tiled_mma,
            cluster_layout_vmnk.shape,
        )

        @cute.struct
        class QStorage:
            a_full: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            a_empty: cute.struct.MemRange[cutlass.Int64, self.a_stages]
            b_full: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            b_empty: cute.struct.MemRange[cutlass.Int64, self.b_stages]
            acc_full: cutlass.Int64
            tmem_ready: cutlass.Int64
            tmem_free: cutlass.Int64
            mbox_full: cutlass.Int64
            peers_done: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sk_last: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E4M3FN, self.a_region_bytes], 1024
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Float8E4M3FN, max(cute.cosize(b_layout.outer), self.out_stage_bytes)
                ],
                1024,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfa_layout)], 128
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float8E8M0FNU, cute.cosize(sfb_layout)], 128
            ]

        self.q_storage = QStorage

        f = self.fab
        mW1 = cute.make_tensor(w1_ptr, cute.make_layout((f.n1, f.k), stride=(f.k, 1)))
        mX1 = cute.make_tensor(x_ptr, cute.make_layout((m, f.k), stride=(f.k, 1)))
        atom = cute.nvgpu.warpgroup.make_smem_layout_atom(
            cute.nvgpu.warpgroup.SmemLayoutAtomKind.K_SW128, cutlass.BFloat16
        )
        w_layout = cute.tile_to_shape(atom, (f.rows_cta, _K_CHUNK, f.max_chunks), (0, 1, 2))
        x_layout = cute.tile_to_shape(atom, (f.tg, _K_CHUNK, f.max_chunks), (0, 1, 2))
        tma_atom_w, tma_w = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mW1,
            cute.tile_to_shape(atom, (f.rows_cta, _K_CHUNK), order=(0, 1)),
            (f.rows_cta, _K_CHUNK),
        )
        fab_atom_x, fab_x = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mX1,
            cute.tile_to_shape(atom, (f.tg, _K_CHUNK), order=(0, 1)),
            (f.tg, _K_CHUNK),
        )
        tma_atom_w2, tma_w2, w2_layout = f.make_w2_tma(w2_ptr)

        @cute.struct
        class FStorage:
            mbar: cute.struct.MemRange[cutlass.Int64, f.max_chunks]
            w2_full: cute.struct.MemRange[cutlass.Int64, 1]
            params: cute.struct.MemRange[cutlass.Int64, _NUM_PARAMS]
            sW: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, f.sw_elems], 1024]
            sX: cute.struct.Align[cute.struct.MemRange[cutlass.BFloat16, f.sx_elems], 1024]

        self.f_storage = FStorage
        self.smem_bytes = _check_smem(QStorage.size_in_bytes(), FStorage.size_in_bytes())

        self.fused_kernel(
            tiled_mma,
            tma_atom_a, tma_tensor_a,
            tma_atom_b, tma_tensor_b,
            xs_ptr, mWS, mOut,
            a_layout, b_layout, sfa_layout, sfb_layout,
            tma_atom_w, tma_w,
            fab_atom_x, fab_x,
            w_layout, x_layout,
            tma_atom_w2, tma_w2, w2_layout,
            m, w2_addr, beta_addr, fg_addr, ws_addr, state_addr,
        ).launch(
            grid=(_GRID_CTAS, 1, 1),
            block=(self.fused_threads, 1, 1),
            cluster=(2, 1, 1),
            smem=self.smem_bytes,
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def fused_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        xs_ptr: cute.Pointer,
        mWS: cute.Tensor,
        mOut: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        sfa_layout: cute.Layout,
        sfb_layout: cute.Layout,
        tma_atom_w: cute.CopyAtom,
        mWt: cute.Tensor,
        tma_atom_x: cute.CopyAtom,
        mXt: cute.Tensor,
        w_layout: cute.ComposedLayout,
        x_layout: cute.ComposedLayout,
        tma_atom_w2: cute.CopyAtom,
        mW2t: cute.Tensor,
        w2_layout: cute.ComposedLayout,
        m: Int32,
        w2_addr: Int64,
        beta_addr: Int64,
        fg_addr: Int64,
        ws_addr: Int64,
        state_addr: Int64,
    ):
        buf = utils.SmemAllocator().allocate_tensor(
            cutlass.Uint8, cute.make_layout((self.smem_bytes,)), 1024
        )
        raw = buf.iterator
        bidx, _, _ = cute.arch.block_idx()
        if bidx < _Q_CTAS:
            self._run_qkvg(
                raw, bidx, tiled_mma, tma_atom_a, mA, tma_atom_b, mB,
                xs_ptr, mWS, mOut, m, a_layout, b_layout, sfa_layout, sfb_layout,
            )
        else:
            self._run_fab(
                raw, bidx - _Q_CTAS,
                tma_atom_w, mWt, tma_atom_x, mXt, w_layout, x_layout,
                tma_atom_w2, mW2t, w2_layout,
                m, w2_addr, beta_addr, fg_addr, ws_addr, state_addr,
            )

    @cute.jit
    def _run_qkvg(
        self, raw, bidx, tiled_mma, tma_atom_a, mA, tma_atom_b, mB,
        xs_ptr, mWS, mOut, m, a_layout, b_layout, sfa_layout, sfb_layout,
    ):
        S = 2
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_tile = bidx // S
        kt_count = Int32(self.kt_total // S)
        kt_start = rank * kt_count

        storage = self.q_storage(raw)
        a_full = storage.a_full.data_ptr()
        a_empty = storage.a_empty.data_ptr()
        b_full = storage.b_full.data_ptr()
        b_empty = storage.b_empty.data_ptr()

        if warp_idx < 8:
            if warp_idx == _TMA_WARP:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                with cute.arch.elect_one():
                    for i in cutlass.range_constexpr(self.a_stages):
                        cute.arch.mbarrier_init(a_full + i, 1)
                        cute.arch.mbarrier_init(a_empty + i, 1)
                    for i in cutlass.range_constexpr(self.b_stages):
                        cute.arch.mbarrier_init(b_full + i, 1)
                        cute.arch.mbarrier_init(b_empty + i, 1)
                    cute.arch.mbarrier_init(storage.acc_full, 1)
                    cute.arch.mbarrier_init(storage.tmem_ready, 1)
                    cute.arch.mbarrier_init(storage.tmem_free, 4)
                    cute.arch.mbarrier_init(storage.mbox_full, 1)
                    cute.arch.mbarrier_init(storage.peers_done, 1)
            cute.arch.mbarrier_init_fence()
            _q_barrier_256()

        # All 13 warps participate in cluster barriers so warps 8..12 never deadlock cluster_wait.
        cute.arch.cluster_arrive_relaxed()

        if warp_idx == _TMA_WARP:
            if cutlass.const_expr(self.use_pdl and self.late_pdl_kt < 0):
                mx._griddepcontrol_launch_dependents()
            sA = storage.sA.get_tensor(a_layout.outer, swizzle=a_layout.inner)
            gA = cute.local_tile(
                mA, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1),
                cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
            )
            sfa_src = mWS.iterator.toint() + Int64(n_tile * self.kt_total + kt_start) * 512
            sfa_dst = storage.sSFA.data_ptr().toint()
            for kt in cutlass.range(kt_count, unroll=1):
                stage = kt % self.a_stages
                if kt >= self.a_stages:
                    cute.arch.mbarrier_wait(a_empty + stage, ((kt // self.a_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        a_full + stage, self.a_stage_bytes + 512
                    )
                    mx._bulk_load_g2s(
                        sfa_dst + stage * 512,
                        sfa_src + Int64(kt) * 512,
                        512,
                        (a_full + stage).toint(),
                    )
                cute.copy(
                    tma_atom_a,
                    tAgA[(None, n_tile, kt_start + kt, 0)],
                    tAsA[(None, stage)],
                    tma_bar_ptr=a_full + stage,
                    cache_policy=Int64(self.w_cache_policy),
                )
                if cutlass.const_expr(self.use_pdl and self.late_pdl_kt > 0):
                    if kt == Int32(self.late_pdl_kt):
                        mx._griddepcontrol_launch_dependents()
        elif warp_idx == self._B_WARP:
            if cutlass.const_expr(self.use_pdl):
                mx._griddepcontrol_wait()
            sB = storage.sB.get_tensor(b_layout.outer, swizzle=b_layout.inner)
            gB = cute.local_tile(
                mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            tCgB = tiled_mma.get_slice(0).partition_B(gB)
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b, 0, cute.make_layout(1),
                cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
            )
            sfb_base = storage.sSFB.data_ptr().toint()
            for kt in cutlass.range(kt_count, unroll=1):
                b_k = kt_start + kt
                stage = kt % self.b_stages
                if kt >= self.b_stages:
                    cute.arch.mbarrier_wait(b_empty + stage, ((kt // self.b_stages) & 1) ^ 1)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        b_full + stage, self.b_stage_bytes + self.sfb_stage_bytes
                    )
                    mx._bulk_load_g2s(
                        sfb_base + stage * self.sfb_stage_bytes,
                        xs_ptr.toint() + Int64((b_k * self.sf_total) * 512),
                        self.sfb_stage_bytes,
                        (b_full + stage).toint(),
                    )
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, 0, b_k, 0)],
                    tBsB[(None, stage)],
                    tma_bar_ptr=b_full + stage,
                )
        elif warp_idx == _MMA_WARP:
            self.mma_warp(
                tiled_mma, storage, kt_count, kt_start,
                a_layout, b_layout, sfa_layout, sfb_layout,
            )
            if cutlass.const_expr(self.use_pdl and self.late_pdl_kt == 0):
                mx._griddepcontrol_launch_dependents()
        elif warp_idx >= self._EPI_WARP0 and warp_idx < 8:
            # KdaQkvgPair128.epilogue executes cluster_wait() internally on warps 4..7!
            self.epilogue(
                tiled_mma, storage, mOut, m, tidx - 32 * self._EPI_WARP0,
                n_tile, rank, None, None, None, None, Int32(0), m,
            )

        if warp_idx < self._EPI_WARP0 or warp_idx >= 8:
            cute.arch.cluster_wait()
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

    @cute.jit
    def _run_fab(
        self, raw, fab_bid,
        tma_atom_w, mWt, tma_atom_x, mXt, w_layout, x_layout,
        tma_atom_w2, mW2t, w2_layout,
        m, w2_addr, beta_addr, fg_addr, ws_addr, state_addr,
    ):
        # Keep no Python Meta object (self.fab / cfg) in a local variable across runtime ifs.
        S = self.fab.cfg.s
        r1 = self.fab.cfg.r1
        kg = self.fab.cfg.kg
        groups = self.fab.groups
        num_k_chunks = self.fab.num_k_chunks
        max_chunks = self.fab.max_chunks
        num_mma_warps = self.fab.num_mma_warps
        rows_cta = self.fab.rows_cta
        tg = self.fab.tg
        w_chunk_bytes = self.fab.w_chunk_bytes
        x_chunk_bytes = self.fab.x_chunk_bytes
        num_ctas = self.fab.num_ctas
        n1 = self.fab.n1
        threads = self.fab.threads
        red_stride = self.fab.red_stride
        items = self.fab.items

        tidx, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        group = fab_bid % groups
        rest = fab_bid // groups
        rgrp = rest % r1
        split = rest // r1
        base_chunks = num_k_chunks // S
        rem_chunks = num_k_chunks % S
        chunk_count = Int32(base_chunks)
        chunk_start = split * base_chunks
        if cutlass.const_expr(rem_chunks > 0):
            if split < rem_chunks:
                chunk_count = chunk_count + 1
                chunk_start = chunk_start + split
            else:
                chunk_start = chunk_start + rem_chunks

        storage = self.f_storage(raw)
        mbar = storage.mbar.data_ptr()
        params = storage.params.data_ptr().toint()
        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(max_chunks):
                    cute.arch.mbarrier_init(mbar + i, 1)
                cute.arch.mbarrier_init(storage.w2_full.data_ptr(), 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp == 0:
            if cutlass.const_expr(self.use_pdl and not self.fab_pdl_late):
                kda_fab._griddepcontrol_launch_dependents()
            cpasync.prefetch_descriptor(tma_atom_w)
            cpasync.prefetch_descriptor(tma_atom_x)
            sW = storage.sW.get_tensor(w_layout.outer, swizzle=w_layout.inner)
            sX = storage.sX.get_tensor(x_layout.outer, swizzle=x_layout.inner)
            gW = cute.local_tile(mWt, (rows_cta, _K_CHUNK), (None, None))
            gX = cute.local_tile(mXt, (tg, _K_CHUNK), (None, None))
            tWs, tWg = cpasync.tma_partition(
                tma_atom_w, 0, cute.make_layout(1),
                cute.group_modes(sW, 0, 2), cute.group_modes(gW, 0, 2),
            )
            tXs, tXg = cpasync.tma_partition(
                tma_atom_x, 0, cute.make_layout(1),
                cute.group_modes(sX, 0, 2), cute.group_modes(gX, 0, 2),
            )
            for c in cutlass.range(chunk_count, unroll=1):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar + c, w_chunk_bytes + x_chunk_bytes
                    )
                cute.copy(
                    tma_atom_w, tWg[(None, rgrp, chunk_start + c)], tWs[(None, c)],
                    tma_bar_ptr=mbar + c, cache_policy=Int64(kda_fab._EVICT_FIRST),
                )
            if cutlass.const_expr(self.use_pdl):
                kda_fab._griddepcontrol_wait()
            for c in cutlass.range(chunk_count, unroll=1):
                cute.copy(
                    tma_atom_x, tXg[(None, group, chunk_start + c)], tXs[(None, c)],
                    tma_bar_ptr=mbar + c,
                )

        if warp == num_mma_warps:
            self.fab.control_warp(params, fab_bid, lane, m, w2_addr, beta_addr, fg_addr, ws_addr, state_addr)
            self.fab.refill(params, lane)
        else:
            self.fab.gemm1(storage, mbar, warp, lane, chunk_count)

        if cutlass.const_expr(self.use_pdl):
            kda_fab._griddepcontrol_wait()
        cute.arch.barrier()
        m_val = Int32(kda_fab._lds_b64(params + _P_M * 8))
        half = kda_fab._lds_b64(params + _P_HALF * 8)
        red = storage.sW.data_ptr().toint()
        units = rows_cta // 4
        part_base = half + Int64((group * S + split) * tg * n1 * 4)
        for o in cutlass.range(tidx, tg * units, threads, unroll=1):
            token = o // units
            u = o % units
            row = rgrp * rows_cta + 4 * u
            if group * tg + token < m_val and row < n1:
                v = list(kda_fab._lds_v4_f32(red + (token * red_stride + 4 * u) * 4))
                for w in cutlass.range_constexpr(1, kg):
                    v2 = kda_fab._lds_v4_f32(red + ((w * tg + token) * red_stride + 4 * u) * 4)
                    v[0], v[1] = kda_fab._fadd2(v[0], v[1], v2[0], v2[1])
                    v[2], v[3] = kda_fab._fadd2(v[2], v[3], v2[2], v2[3])
                kda_fab._st_relaxed_v4_f32(part_base + Int64((token * n1 + row) * 4), *v)

        worker = Int32(kda_fab._lds_b64(params + _P_RANK * 8)) - (num_ctas - items)
        if worker >= 0:
            cute.arch.barrier()
            sW2 = storage.sW.get_tensor(w2_layout.outer, swizzle=w2_layout.inner)
            self.fab.tail(
                red, sW2, storage.w2_full.data_ptr(), tma_atom_w2, mW2t,
                params, tidx, warp, lane, worker, m_val, half,
            )
        if cutlass.const_expr(self.use_pdl and self.fab_pdl_late):
            if warp == 0:
                kda_fab._griddepcontrol_launch_dependents()

def _w8_gemm_ptx_opts() -> str:
    m = "0".strip().lower()
    return {
        "o3": "--opt-level 2 --ptxas-options=-O3",
        "o3_ru8": "--opt-level 2 --ptxas-options '-O3 --register-usage-level=8'",
        "o3_ru10": "--opt-level 2 --ptxas-options '-O3 --register-usage-level=10'",
        "o3_ru3": "--opt-level 2 --ptxas-options '-O3 --register-usage-level=3'",
    }.get(m, "")

_COMPILED_KEYS: set[tuple[bool, int, bool, int, str]] = set()

@functools.cache
def _compiled_fused_opt(use_pdl: bool, late_pdl_kt: int, fab_pdl_late: bool, dev_idx: int, opts: str):
    kernel = FusedQkvgFabM128(use_pdl=use_pdl, late_pdl_kt=late_pdl_kt, fab_pdl_late=fab_pdl_late)
    ckw = {"options": opts} if opts else {}
    fn = cute.compile(
        kernel,
        mx._dummy_ptr(cutlass.Float8E4M3FN),
        mx._dummy_ptr(cutlass.Float8E4M3FN),
        mx._dummy_ptr(cutlass.Uint8),
        mx._dummy_ptr(cutlass.Uint8),
        mx._dummy_ptr(cutlass.BFloat16),
        mx._dummy_ptr(cutlass.BFloat16),
        mx._dummy_ptr(cutlass.BFloat16),
        mx._dummy_ptr(cutlass.BFloat16),
        Int32(128),
        Int64(0), Int64(0), Int64(0), Int64(0), Int64(0),
        cuda.CUstream(torch.cuda.current_stream(dev_idx).cuda_stream),
        **ckw,
    )
    _COMPILED_KEYS.add((bool(use_pdl), int(late_pdl_kt), bool(fab_pdl_late), int(dev_idx), opts))
    return fn

def _compiled_fused(use_pdl: bool, late_pdl_kt: int, fab_pdl_late: bool, dev_idx: int):
    return _compiled_fused_opt(use_pdl, late_pdl_kt, fab_pdl_late, dev_idx, _w8_gemm_ptx_opts())

def _default_pdl_kt() -> int:
    if "0".strip().lower() in ("1", "true", "yes", "on"):
        return -1
    return int("0".strip() or "0")

def _default_fab_pdl_late() -> bool:
    return "0".strip().lower() in ("1", "true", "yes", "on")

def run_fused_qkvg_fab_m128(
    x: torch.Tensor,
    w_qkvg: torch.Tensor,
    s_qkvg: torch.Tensor,
    w_bfa: torch.Tensor,
    w_fb: torch.Tensor,
    num_heads: int = 12,
    *,
    prequant_mid=None,
    use_pdl: bool = True,
    late_pdl_kt: int | None = None,
    fab_pdl_late: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single 144-CTA C2 launch returning (qkvg [128, 6144], beta [128, 12], forget_gate [128, 1536])."""
    stream = cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
    out_qkvg = x.new_empty((_M, _N))
    beta = x.new_empty((_M, _H))
    fg = x.new_empty((_M, _N2))
    if prequant_mid is not None and prequant_mid[2] == 1:
        q, sf = prequant_mid[0], prequant_mid[1]
        qp = mx._gmem_ptr(cutlass.Float8E4M3FN, q)
        sp = mx._gmem_ptr(cutlass.Uint8, sf)
    else:
        q = x.new_empty((_M, _K), dtype=torch.float8_e4m3fn)
        sf = x.new_empty(((_K // 128) * 1 * 512,), dtype=torch.uint8)
        qp = mx._gmem_ptr(cutlass.Float8E4M3FN, q)
        sp = mx._gmem_ptr(cutlass.Uint8, sf)
        mx._compiled_mid_quant(_K, 1, True)(
            mx._gmem_ptr(cutlass.BFloat16, x), qp, sp, Int32(_M), stream
        )
    if late_pdl_kt is None:
        late_pdl_kt = _default_pdl_kt()
    fpl = _default_fab_pdl_late() if fab_pdl_late is None else bool(fab_pdl_late)
    words, ws = kda_fab._device_state(x.device)
    dev_idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    fn = _compiled_fused(bool(use_pdl), int(late_pdl_kt), fpl, dev_idx)
    fn(
        mx._gmem_ptr(cutlass.Float8E4M3FN, w_qkvg),
        qp, sp,
        mx._gmem_ptr(cutlass.Uint8, s_qkvg),
        mx._gmem_ptr(cutlass.BFloat16, out_qkvg),
        make_ptr(cutlass.BFloat16, w_bfa.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(cutlass.BFloat16, w_fb.data_ptr(), cute.AddressSpace.gmem, assumed_align=16),
        Int32(_M),
        Int64(w_fb.data_ptr()),
        Int64(beta.data_ptr()),
        Int64(fg.data_ptr()),
        Int64(ws.data_ptr()),
        Int64(words.data_ptr()),
        stream,
    )
    return out_qkvg, beta, fg
