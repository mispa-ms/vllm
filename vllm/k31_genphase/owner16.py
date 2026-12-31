# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Owner stage of the 128-row routed MoE (TP8, 16 rows per rank): top-16 routing and
NVFP4 activations from the pushed head rows.

The top 16 are exact: seven warps bound the 16th largest logit from their own four
largest, only the logits from the bound up are ranked, and a full argmax runs when more
than 64 are."""

from __future__ import annotations

import functools
import struct
from typing import Any

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from . import lamport_ar as _lam
from .helix_head_owner_a2a_stage import (
    _THREADS,
    LATENT_ROWS,
    _lds_i32,
    _nvfp4_quant_regs,
    _sts_v4_b32,
)
from .route_ptx import (
    _asm,
    _div_rn_f32,
    _iv,
    _lds_b32,
    _renormalize,
    _sts_b32,
    _unit_scale_fast_path,
    _warp_inclusive_sum,
    _warp_sum_f32,
)
from .route_tail import (
    TOP_K,
    _bar_sync_named,
    _count_ge_u32,
    _count_greater4,
    _f32_bits,
    _ld_nc_v4_f32,
    _lds_b64_or_zero,
    _lds_f32,
    _max_u32,
    _rcp_approx_ftz,
    _redux_max_u32,
    _redux_min_u32,
    _score_bits,
    _shfl_idx_b32,
    _st_global_b32,
    _store_candidates,
    _sts_zero16,
    _syncwarp,
)

OWN_VECS = 84


@dsl_user_op
def _u32_gt(a, b, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(a, loc=loc, ip=ip), _iv(b, loc=loc, ip=ip)],
            "{\n.reg .pred p;\nsetp.gt.u32 p, $1, $2;\nselp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _atom_shared_add_u32(smem_addr, val, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_iv(smem_addr, loc=loc, ip=ip), _iv(val, loc=loc, ip=ip)],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bits_to_f32(bits, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_iv(bits, loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _extract_top4_u32(val, lane, dst_base, *, loc=None, ip=None):
    """The four largest values of the warp, descending, into dst_base[0..3]."""
    body = "{\n.reg .b32 x, mx, bm, wl, r;\n.reg .pred peq, pwin;\nmov.b32 x, $0;\n"
    for k in range(4):
        body += (
            "redux.sync.max.u32 mx, x, 0xffffffff;\n"
            "setp.eq.u32 peq, x, mx;\n"
            "vote.sync.ballot.b32 bm, peq, 0xffffffff;\n"
            "brev.b32 r, bm;\n"
            "clz.b32 wl, r;\n"
            "setp.eq.u32 pwin, $1, wl;\n"
            "@pwin mov.b32 x, 0;\n"
            f"@pwin st.shared.b32 [$2+{k * 4}], mx;\n"
        )
    body += "}"
    _asm(
        None,
        [
            _iv(val, loc=loc, ip=ip),
            _iv(lane, loc=loc, ip=ip),
            _iv(dst_base, loc=loc, ip=ip),
        ],
        body,
        "r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _16th_of_sorted_quads(value, lane, *, loc=None, ip=None):
    """16th order statistic. Input groups alternate descending and ascending."""
    body = "{\n.reg .b32 x, y, hi, lo, ix;\n.reg .pred pj, pk, pick;\nmov.b32 x, $1;\n"
    for k in (8, 16):
        j = k // 2
        while j:
            body += (
                f"shfl.sync.bfly.b32 y, x, {j}, 0x1f, 0xffffffff;\n"
                "max.u32 hi, x, y;\nmin.u32 lo, x, y;\n"
                f"and.b32 ix, $2, {j};\nsetp.eq.u32 pj, ix, 0;\n"
                f"and.b32 ix, $2, {k};\nsetp.eq.u32 pk, ix, 0;\n"
                "xor.pred pick, pj, pk;\nselp.b32 x, lo, hi, pick;\n"
            )
            j //= 2
    body += (
        "shfl.sync.bfly.b32 y, x, 16, 0x1f, 0xffffffff;\n"
        "max.u32 hi, x, y;\nredux.sync.min.u32 $0, hi, 0xffffffff;\n}"
    )
    return Int32(
        _asm(
            T.i32(),
            [_iv(value, loc=loc, ip=ip), _iv(lane, loc=loc, ip=ip)],
            body,
            "=r,r,r",
            loc=loc,
            ip=ip,
        )
    )


class Owner16Kernel:
    """16 routing blocks, 32 blocks that quantize the latents and re-arm old stages, and
    one that turns the ring."""

    def __init__(self, world: int = 8):
        assert world == 8
        self.own_vecs = OWN_VECS
        self.vecs = world * OWN_VECS

    @cute.jit
    def __call__(
        self,
        uc_local: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        m_own: Int32,
        capacity: Int32,
        sf_stride: Int32,
        stream: _cuda.CUstream,
    ):
        # Ring flags (16 words), the four maxima of each warp (32), the candidates
        # (68 x 4), the winners (16 x 4) and the scratch of the full argmax (8 x 4).
        total_words = 16 + 32 + 68 * 4 + TOP_K * 4 + 8 * 4

        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, total_words], 16
            ]

        self.shared_storage = SharedStorage
        self.kernel(
            uc_local,
            flags,
            bias_addr,
            ids_ptr,
            vals_addr,
            scale_bits,
            xq_addr,
            xsf_addr,
            m_own,
            capacity,
            sf_stride,
        ).launch(
            grid=(Int32(3) * m_own + Int32(1), 1, 1),
            block=(_THREADS, 1, 1),
            smem=self.shared_storage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        uc_local: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        m_own: Int32,
        capacity: Int32,
        sf_stride: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.vecs * 16

        worker_ctas = Int32(3) * m_own
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        scratch = storage.scratch.data_ptr().toint()

        if bidx == worker_ctas:
            _lam.griddepcontrol_wait()
            if tidx == Int32(0):
                cur, _, nbytes, _ = _lam.ld_volatile_v4(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < worker_ctas:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(
                    flags + Int64(16), m_own * row_bytes, Int32(0), Int32(0), Int32(0)
                )
                _lam.st_u32(arrivals, Int32(0))
            _lam.griddepcontrol_launch_dependents()
        elif bidx < m_own:
            local_t = bidx
            state_smem = scratch  # ring stage, stage bytes, candidate count
            top4_smem = state_smem + Int32(64)
            cand_smem = top4_smem + Int32(128)
            top_smem = cand_smem + Int32(68 * 16)
            fb_smem = top_smem + Int32(16 * 16)

            ids_t = cute.make_tensor(ids_ptr, cute.make_layout(capacity * TOP_K))

            if warp < Int32(7):
                if tidx == Int32(0):
                    f0, _f1, f2, _f3 = _lam.ld_volatile_v4(flags)
                    _lam.red_release_add(arrivals, Int32(1))
                    _sts_b32(state_smem, f0)
                    _sts_b32(state_smem + Int32(4), f2)
                    _sts_b32(state_smem + Int32(8), Int32(0))
                bv = _ld_nc_v4_f32(bias_addr + Int64(tidx * Int32(16)))
                if tidx < Int32(68):
                    _sts_zero16(cand_smem + tidx * Int32(16))
                if tidx >= Int32(28) and tidx < Int32(32):
                    _sts_b32(top4_smem + tidx * Int32(4), Int32(0))

                _bar_sync_named(Int32(1), 224)

                cur = _lds_i32(state_smem)
                nbytes = _lds_i32(state_smem + Int32(4))
                local_stage = (
                    _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
                    + Int64(local_t) * row_bytes
                )

                q = tidx // Int32(28)
                j = tidx - q * Int32(28)
                recv_r = Int64(q * self.own_vecs + j) * Int64(16)
                rr_v = _lam.poll_v4(local_stage + recv_r)

                # Experts 4 * tidx + k.
                lg = [_bits_to_f32(rr_v[k]) for k in range(4)]
                sig = [
                    cute.math.tanh(lg[k] * Float32(0.5)) * Float32(0.5) + Float32(0.5)
                    for k in range(4)
                ]
                his = [_score_bits(sig[k] + bv[k]) for k in range(4)]

                lane_max = _max_u32(_max_u32(his[0], his[1]), _max_u32(his[2], his[3]))
                _extract_top4_u32(lane_max, lane, top4_smem + warp * Int32(16))

                _bar_sync_named(Int32(1), 224)

                # A lower bound of the 16th largest logit. Every second run of four is read
                # backwards for the merge.
                ix = lane ^ (((lane >> 2) & 1) * 3)
                threshold = _16th_of_sorted_quads(_lds_b32(top4_smem + ix * 4), lane)

                cnt = _count_ge_u32(his, threshold)
                inc = _warp_inclusive_sum(cnt)
                w_cnt = _shfl_idx_b32(inc, Int32(31))
                w_base = Int32(0)
                if lane == Int32(0) and w_cnt > Int32(0):
                    w_base = _atom_shared_add_u32(state_smem + Int32(8), w_cnt)
                w_base = _shfl_idx_b32(w_base, Int32(0))

                if w_base + inc <= Int32(64) and cnt > Int32(0):
                    base_e = tidx * Int32(4)
                    los = [Int32(65535) - (base_e + Int32(k)) for k in range(4)]
                    dst = cand_smem + (w_base + inc - cnt) * Int32(16)
                    _store_candidates(dst, his, los, sig, threshold)

                _bar_sync_named(Int32(1), 224)

                n_cand = _lds_i32(state_smem + Int32(8))
                if n_cand <= Int32(64):
                    if warp == Int32(0):
                        c = lane
                        if c < n_cand:
                            key = _lds_b64_or_zero(Int32(1), cand_smem + c * Int32(16))
                            rk = Int32(0)
                            # Empty slots are zero and rank below every key.
                            for o in cutlass.range_constexpr(0, 20, 4):
                                rk = _count_greater4(rk, cand_smem + o * Int32(16), key)
                            if n_cand > Int32(20):
                                for o in cutlass.range(20, n_cand, 4, unroll=1):
                                    rk = _count_greater4(
                                        rk, cand_smem + o * Int32(16), key
                                    )
                            if rk < Int32(TOP_K):
                                _sts_b32(
                                    top_smem + rk * Int32(16),
                                    Int32(65535) - (Int32(key) & Int32(0xFFFF)),
                                )
                                _sts_b32(
                                    top_smem + rk * Int32(16) + Int32(4),
                                    _lds_b32(cand_smem + c * Int32(16) + Int32(8)),
                                )
                        if n_cand > Int32(32):
                            _bar_sync_named(Int32(2), 64)
                        else:
                            _syncwarp()
                    elif warp == Int32(1) and n_cand > Int32(32):
                        c = Int32(32) + lane
                        if c < n_cand:
                            key = _lds_b64_or_zero(Int32(1), cand_smem + c * Int32(16))
                            rk = Int32(0)
                            # Empty slots are zero and rank below every key.
                            for o in cutlass.range_constexpr(0, 20, 4):
                                rk = _count_greater4(rk, cand_smem + o * Int32(16), key)
                            if n_cand > Int32(20):
                                for o in cutlass.range(20, n_cand, 4, unroll=1):
                                    rk = _count_greater4(
                                        rk, cand_smem + o * Int32(16), key
                                    )
                            if rk < Int32(TOP_K):
                                _sts_b32(
                                    top_smem + rk * Int32(16),
                                    Int32(65535) - (Int32(key) & Int32(0xFFFF)),
                                )
                                _sts_b32(
                                    top_smem + rk * Int32(16) + Int32(4),
                                    _lds_b32(cand_smem + c * Int32(16) + Int32(8)),
                                )
                        _bar_sync_named(Int32(2), 64)
                else:
                    # Too many candidates: 16 rounds of a block-wide argmax.
                    removed = Int32(0)
                    base_e = tidx * Int32(4)
                    for r in cutlass.range_constexpr(TOP_K):
                        has_c = Int32(0)
                        b_hi = Int32(0)
                        b_k = Int32(0)
                        b_sig = Float32(0.0)
                        for k in cutlass.range_constexpr(4):
                            if (removed & (Int32(1) << k)) == Int32(0):
                                if has_c == Int32(0) or _u32_gt(his[k], b_hi) != Int32(
                                    0
                                ):
                                    has_c = Int32(1)
                                    b_hi = his[k]
                                    b_k = Int32(k)
                                    b_sig = sig[k]
                        if has_c == Int32(0):
                            b_hi = Int32(0)
                        w_max_hi = _redux_max_u32(b_hi)
                        cand_e = Int32(0xFFFF)
                        if has_c != Int32(0) and b_hi == w_max_hi:
                            cand_e = base_e + b_k
                        w_min_e = _redux_min_u32(cand_e)
                        if lane == Int32(0):
                            _sts_b32(fb_smem + warp * Int32(16), w_max_hi)
                            _sts_b32(fb_smem + warp * Int32(16) + Int32(4), w_min_e)
                        if cand_e == w_min_e and w_min_e != Int32(0xFFFF):
                            _sts_b32(
                                fb_smem + warp * Int32(16) + Int32(8), _f32_bits(b_sig)
                            )
                        _bar_sync_named(Int32(1), 224)

                        g_hi = Int32(0)
                        g_e = Int32(0xFFFF)
                        if lane < Int32(7):
                            f_e = _lds_b32(fb_smem + lane * Int32(16) + Int32(4))
                            if f_e != Int32(0xFFFF):
                                g_hi = _lds_b32(fb_smem + lane * Int32(16))
                                g_e = f_e
                        top_g_hi = _redux_max_u32(g_hi)
                        cand_ge = Int32(0xFFFF)
                        if g_e != Int32(0xFFFF) and g_hi == top_g_hi:
                            cand_ge = g_e
                        win_e = _redux_min_u32(cand_ge)
                        if cand_e == win_e and win_e != Int32(0xFFFF):
                            removed = removed | (Int32(1) << b_k)
                        if warp == Int32(0) and lane == Int32(0):
                            win_w = win_e >> Int32(7)
                            _sts_b32(top_smem + Int32(r * 16), win_e)
                            _sts_b32(
                                top_smem + Int32(r * 16 + 4),
                                _lds_b32(fb_smem + win_w * Int32(16) + Int32(8)),
                            )
                        _bar_sync_named(Int32(1), 224)

                if warp == Int32(0):
                    expert = Int32(0)
                    score = Float32(0.0)
                    if lane < Int32(TOP_K):
                        expert = _lds_b32(top_smem + lane * Int32(16))
                        score = _lds_f32(top_smem + lane * Int32(16) + Int32(4))
                    total = _warp_sum_f32(score)
                    weight = Float32(0.0)
                    unit = _unit_scale_fast_path(scale_bits, total)
                    if lane < Int32(TOP_K):
                        if unit != Int32(0):
                            weight = _div_rn_f32(score, total)
                        else:
                            weight = _renormalize(score, total, scale_bits)
                    _bar_sync_named(Int32(3), 64)
                    if lane < Int32(TOP_K):
                        out = local_t * Int32(TOP_K) + lane
                        ids_t[out] = ids_t.element_type(expert)
                        _st_global_b32(vals_addr + Int64(out * 4), _f32_bits(weight))
                    _syncwarp()
                    _lam.griddepcontrol_launch_dependents()
            else:
                if bidx == Int32(0):
                    tot_pad = (capacity - m_own) * Int32(TOP_K)
                    for ps in cutlass.range(lane, tot_pad, Int32(32), unroll=1):
                        slot = m_own * Int32(TOP_K) + ps
                        ids_t[slot] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(slot * 4), Int32(0))

                _bar_sync_named(Int32(3), 64)
        else:
            state_smem = scratch

            if tidx < Int32(2):
                f0, f1, f2, f3 = _lam.ld_volatile_v4(flags + Int64(tidx) * Int64(16))
                _sts_v4_b32(state_smem + tidx * Int32(16), f0, f1, f2, f3)
            cute.arch.barrier()
            if tidx == Int32(0):
                _lam.red_release_add(arrivals, Int32(1))

            cur = _lds_i32(state_smem)
            dirty = _lds_i32(state_smem + Int32(4))
            nbytes = _lds_i32(state_smem + Int32(8))
            dstages = _lds_i32(state_smem + Int32(12))
            c0 = _lds_i32(state_smem + Int32(16))
            c1 = _lds_i32(state_smem + Int32(20))
            c2 = _lds_i32(state_smem + Int32(24))
            c3 = _lds_i32(state_smem + Int32(28))

            c_rel = bidx - m_own
            local_t = c_rel >> Int32(1)
            half_c = c_rel & Int32(1)
            rcp6 = _rcp_approx_ftz(Float32(6.0))
            row_xq = xq_addr + Int64(local_t) * Int64(LATENT_ROWS // 2)
            row_xsf = xsf_addr + Int64(local_t) * Int64(sf_stride)
            local_stage = (
                _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes)
                + Int64(local_t) * row_bytes
            )

            if tidx < Int32(112):
                blk_idx = half_c * Int32(112) + tidx
                q = blk_idx // Int32(28)
                b = blk_idx - q * Int32(28)
                recv_l = Int64(q * self.own_vecs + Int32(28) + b * Int32(2)) * Int64(16)
                addr_a = local_stage + recv_l
                addr_b = addr_a + Int64(16)
                ra = _lam.ld_volatile_v4(addr_a)
                rb = _lam.ld_volatile_v4(addr_b)
                while _lam.clean4(ra[0], ra[1], ra[2], ra[3]) == Int32(0):
                    ra = _lam.ld_volatile_v4(addr_a)
                while _lam.clean4(rb[0], rb[1], rb[2], rb[3]) == Int32(0):
                    rb = _lam.ld_volatile_v4(addr_b)
                _nvfp4_quant_regs(
                    ra[0],
                    ra[1],
                    ra[2],
                    ra[3],
                    rb[0],
                    rb[1],
                    rb[2],
                    rb[3],
                    row_xq + Int64(blk_idx * 8),
                    row_xsf + Int64(blk_idx),
                    rcp6,
                )
            cute.arch.barrier()
            _lam.griddepcontrol_launch_dependents()
            _lam.clear_dirty_stages(
                uc_local,
                dirty,
                nbytes,
                dstages,
                c0,
                c1,
                c2,
                c3,
                c_rel * Int32(_THREADS) + tidx,
                (Int32(2) * m_own) * Int32(_THREADS),
            )


@functools.cache
def compiled(world: int):
    a = Int64(1 << 20)
    ids_ptr = make_ptr(Int64, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    return cute.compile(
        Owner16Kernel(world),
        a,
        a,
        a,
        ids_ptr,
        a,
        Int64(0),
        a,
        a,
        Int32(16),
        Int32(16),
        Int32(224),
        _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run(ring: Any, bias: torch.Tensor, bucket: Any) -> None:
    """Route the pushed rows of `ring` into the bucket's ids, weights and activations."""
    cap = bucket.max_tokens
    assert cap == 16 and bucket.topk_idx.dtype == torch.int64
    scale_bits = struct.unpack("<q", struct.pack("<d", 1.0))[0]
    compiled(ring.world)(
        Int64(ring.uc_local),
        Int64(ring.flags.data_ptr()),
        Int64(bias.data_ptr()),
        make_ptr(
            Int64, bucket.topk_idx.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
        ),
        Int64(bucket.topk_weights.data_ptr()),
        Int64(scale_bits),
        Int64(bucket.activation.data_ptr()),
        Int64(bucket.activation_sf.data_ptr()),
        Int32(cap),
        Int32(cap),
        Int32(bucket.activation_sf.stride(0)),
        _cuda.CUstream(torch.cuda.current_stream(bias.device).cuda_stream),
    )
