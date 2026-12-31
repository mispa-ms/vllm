# SPDX-License-Identifier: Apache-2.0
"""Two-shot AttnRes after the paired KDA output push: 128 rows, TP8, one CTA per row."""
from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cutlass_dsl import dsl_user_op

from vllm.k31_genphase import attn_res as _ar, lamport_ar as _lam
from vllm.k31_genphase.col_mx import (
    _bf16x2_inv_scale,
    _quant_bf16x8_to_e4m3,
    _ue8m0_of_amax,
)

from . import lamport_wave as _wave

HIDDEN_SIZE = 7168
_ROW_BYTES = HIDDEN_SIZE * 2
_PARTS = 28


# =============================================================================
# 1. Single-Wave 128-CTA Post-Attention AttnRes for W=8 M=128 (+ Patch 29 + 32)
# =============================================================================

@dsl_user_op
def _sts_f32(addr, value, *, loc=None, ip=None):
    _ar._asm_se(
        None,
        [_ar._iv(addr, loc=loc, ip=ip), _ar._fv(value, loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        loc=loc,
        ip=ip,
    )


def _unpack8(words):
    values = []
    for word in words:
        lo, hi = _ar._unpack_bf16x2(word)
        values.extend((lo, hi))
    return values


def _pack8(values):
    return [_ar._pack_bf16x2(values[2 * i], values[2 * i + 1]) for i in range(4)]


def _dot8(x, y):
    total = _ar._zero_f32()
    for e in range(8):
        total = _ar._fma(x[e], y[e], total)
    return total


@cute.jit
def _store_mx(words, vec: Int32, token: Int32, m: Int32, codes: Int64, scales: Int64, blocks: Int32):
    amax = _ar._mx_absmax_bf16x8(words[0], words[1], words[2], words[3])
    amax = _ar._mx_absmax_bf16x2(amax, _ar._shfl_xor_b32(amax, 1))
    amax = _ar._mx_absmax_bf16x2(amax, _ar._shfl_xor_b32(amax, 2))
    exponent = _ue8m0_of_amax(amax)
    inv = _bf16x2_inv_scale(exponent)
    q0, q1 = _quant_bf16x8_to_e4m3(words[0], words[1], words[2], words[3], inv)
    _ar._stg_v2_if(Int32(1), codes + Int64(token) * HIDDEN_SIZE + Int64(vec) * 8, q0, q1)
    if (vec & 3) == 0:
        g = vec >> 2
        _ar._stg_u8(scales + Int64(_ar._mx_sf_offset(token, g, blocks)), exponent)
        pad = m + token
        while pad < blocks * 128:
            _ar._stg_u8(scales + Int64(_ar._mx_sf_offset(pad, g, blocks)), Int32(127))
            pad = pad + m


class L5AttnRes1WaveW8Kernel:
    """Single-wave 128-CTA PostAttn Two-Shot AttnRes for W=8 M=128: owner drain, early PDL."""

    def __init__(
        self,
        num_candidates: int,
    ):
        assert 2 <= num_candidates <= 9
        self.k = num_candidates - 1
        self.threads = 896
        self.warps = self.threads // 32
        self.passes = 896 // self.threads
        assert self.warps * self.passes == _PARTS
        # From seven candidates on, read the snapshots twice instead of holding them.
        self.reread_snaps = num_candidates >= 7
        self.finish_world = 8
        self.finish_chunk = 8
        self.width = 1 << (2 * self.k - 1).bit_length()
        self.shift = 5 - (self.width.bit_length() - 1)
        self.snap_floats = _PARTS * 2 * self.k
        self.stats_floats = self.snap_floats + _PARTS * 4
        self.smem_floats = self.stats_floats + 12

    @cute.jit
    def __call__(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        flags_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        mx_q_addr: Int64,
        mx_s_addr: Int64,
        mx_sf_blocks: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class SharedStorage:
            red: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, self.smem_floats], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            layer_addr, add_addr, flags_addr, block_addr, res_addr, rms_addr, out_w_addr,
            out_addr, upd_addr, lam_mc, lam_rank, m, eps, out_eps,
            mx_q_addr, mx_s_addr, mx_sf_blocks,
        ).launch(
            grid=(m, 1, 1),
            block=(self.threads, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _start_twoshot(self, flags: Int64, meta: Int32, tidx: Int32):
        if tidx == 0:
            cur, dirty, nbytes, stages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            ticket = _lam.atom_add_acq_rel_u32(_lam.arrivals_addr(flags), Int32(1))
            _ar._sts_v4_b32(meta, cur, dirty, nbytes, stages)
            _ar._sts_v4_b32(meta + 16, c0, c1, c2, c3)
            _ar._sts_v4_b32(meta + 32, ticket, Int32(0), Int32(0), Int32(0))
        cute.arch.barrier()
        cur, dirty, nbytes, stages = _ar._lds_v4_b32(meta)
        c0, c1, c2, c3 = _ar._lds_v4_b32(meta + 16)
        ticket = _ar._lds_v4_b32(meta + 32)[0]
        return ticket, cur, dirty, nbytes, stages, c0, c1, c2, c3

    @cute.jit
    def _snapshot_softmax(self, smem: Int32, lane: Int32, eps: Float32):
        logit = _ar._neg_flt_max()
        if lane < self.k:
            sq = _ar._zero_f32()
            dot = _ar._zero_f32()
            for j in cutlass.range_constexpr(_PARTS // 2):
                s0, d0, s1, d1 = _ar._lds_v4_f32(smem + (j * self.k + lane) * 16)
                sq = _ar._add(_ar._add(sq, s0), s1)
                dot = _ar._add(_ar._add(dot, d0), d1)
            logit = _ar._mul_ftz(dot, _ar._rsigma(sq, eps))
        snap_max = _ar._warp_max(logit)
        weight = _ar._zero_f32()
        if lane < self.k:
            weight = _ar._ex2_scaled(_ar._add(logit, -snap_max))
        return weight, snap_max, _ar._warp_sum(weight)

    @cute.jit
    def _quad_scales(
        self, quad: Int32, lane: Int32, snap_max: Float32, snap_sum: Float32,
        eps: Float32, out_eps: Float32,
    ):
        sq = _ar._zero_f32()
        dot = _ar._zero_f32()
        cross = _ar._zero_f32()
        psq = _ar._zero_f32()
        if lane < _PARTS:
            sq, dot, cross, psq = _ar._lds_v4_f32(quad + lane * 16)
        total = _ar._warp_transpose_sum([sq, dot, cross, psq], lane)
        xx = _ar._shfl_idx(total, 0)
        xq = _ar._shfl_idx(total, 8)
        px = _ar._shfl_idx(total, 16)
        pp = _ar._shfl_idx(total, 24)
        last = _ar._mul_ftz(xq, _ar._rsigma(xx, eps))
        new_max = _ar._max_ftz(snap_max, last)
        a = _ar._ex2_scaled(_ar._add(snap_max, -new_max))
        b = _ar._ex2_scaled(_ar._add(last, -new_max))
        den = _ar._fma(snap_sum, a, b)
        aa = _ar._mul_ftz(a, a)
        bb = _ar._mul_ftz(b, b)
        ab2 = _ar._mul_ftz(_ar._mul_ftz(Float32(2.0), a), b)
        ss = _ar._fma(aa, pp, _ar._fma(ab2, px, _ar._mul_ftz(bb, xx)))
        rs = _ar._rsigma_den(ss, out_eps, den)
        return _ar._mul_ftz(a, rs), _ar._mul_ftz(b, rs)

    @cute.kernel
    def kernel(
        self,
        layer_addr: Int64,
        add_addr: Int64,
        flags_addr: Int64,
        block_addr: Int64,
        res_addr: Int64,
        rms_addr: Int64,
        out_w_addr: Int64,
        out_addr: Int64,
        upd_addr: Int64,
        lam_mc: Int64,
        lam_rank: Int32,
        m: Int32,
        eps: Float32,
        out_eps: Float32,
        mx_q_addr: Int64,
        mx_s_addr: Int64,
        mx_sf_blocks: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        storage = utils.SmemAllocator().allocate(self.shared_storage)
        smem = storage.red.data_ptr().toint()
        quad = smem + self.snap_floats * 4
        meta = smem + self.stats_floats * 4

        cols = [Int64(p * self.threads + tidx) * 16 for p in range(self.passes)]
        q = []
        for p in cutlass.range_constexpr(self.passes):
            rw = _unpack8(_ar._ldg_v4(res_addr + cols[p], True))
            nw = _unpack8(_ar._ldg_v4(rms_addr + cols[p], True))
            q.append([_ar._mul_ftz(rw[e], nw[e]) for e in range(8)])
        out_w = [_ar._ldg_v4(out_w_addr + cols[p], True) for p in range(self.passes)]

        ticket, cur, dirty, nbytes, stages, c0, c1, c2, c3 = self._start_twoshot(
            flags_addr, meta, tidx
        )
        _lam.clear_dirty_stages(
            add_addr, dirty, nbytes, stages, c0, c1, c2, c3,
            bidx * self.threads + tidx, m * self.threads,
        )
        token = _lam.two_shot_token(ticket, m, lam_rank, self.finish_world)
        row = Int64(token) * _ROW_BYTES
        plane = Int64(1) * _ROW_BYTES  # vLLM [token, snapshot, channel]

        if cutlass.const_expr(self.reread_snaps):
            for p in cutlass.range_constexpr(self.passes):
                stats = []
                for n in cutlass.range_constexpr(self.k):
                    v = _unpack8(_ar._ldg_v4(block_addr + plane * n + row * 8 + cols[p], True))
                    stats.append(_dot8(v, v))
                    stats.append(_dot8(v, q[p]))
                for _ in cutlass.range_constexpr(self.width - 2 * self.k):
                    stats.append(_ar._zero_f32())
                partial = _ar._warp_transpose_sum(stats, lane)
                part = p * self.warps + warp
                stat = lane >> self.shift
                if (lane & ((1 << self.shift) - 1)) == 0:
                    if stat < 2 * self.k:
                        pair = (part >> 1) * self.k + (stat >> 1)
                        off = pair * 16 + (part & 1) * 8 + (stat & 1) * 4
                        _sts_f32(smem + off, partial)
            cute.arch.barrier()
            weight, snap_max, snap_sum = self._snapshot_softmax(smem, lane, eps)
            weights = [_ar._shfl_idx(weight, n) for n in range(self.k)]
            premix = []
            premix_sq = []
            for p in cutlass.range_constexpr(self.passes):
                acc = [_ar._zero_f32() for _ in range(8)]
                for n in cutlass.range_constexpr(self.k):
                    v = _unpack8(_ar._ldg_v4(block_addr + plane * n + row * 8 + cols[p], True))
                    for e in cutlass.range_constexpr(8):
                        acc[e] = _ar._fma(weights[n], v[e], acc[e])
                premix.append(acc)
                premix_sq.append(_dot8(acc, acc))
        else:
            snaps = [
                [_ar._ldg_v4(block_addr + plane * n + row * 8 + cols[p], True) for n in range(self.k)]
                for p in range(self.passes)
            ]
            for p in cutlass.range_constexpr(self.passes):
                stats = []
                for n in cutlass.range_constexpr(self.k):
                    v = _unpack8(snaps[p][n])
                    stats.append(_dot8(v, v))
                    stats.append(_dot8(v, q[p]))
                for _ in cutlass.range_constexpr(self.width - 2 * self.k):
                    stats.append(_ar._zero_f32())
                partial = _ar._warp_transpose_sum(stats, lane)
                part = p * self.warps + warp
                stat = lane >> self.shift
                if (lane & ((1 << self.shift) - 1)) == 0:
                    if stat < 2 * self.k:
                        pair = (part >> 1) * self.k + (stat >> 1)
                        off = pair * 16 + (part & 1) * 8 + (stat & 1) * 4
                        _sts_f32(smem + off, partial)
            cute.arch.barrier()
            weight, snap_max, snap_sum = self._snapshot_softmax(smem, lane, eps)
            weights = [_ar._shfl_idx(weight, n) for n in range(self.k)]
            premix = []
            premix_sq = []
            for p in cutlass.range_constexpr(self.passes):
                acc = [_ar._zero_f32() for _ in range(8)]
                for n in cutlass.range_constexpr(self.k):
                    v = _unpack8(snaps[p][n])
                    for e in cutlass.range_constexpr(8):
                        acc[e] = _ar._fma(weights[n], v[e], acc[e])
                premix.append(acc)
                premix_sq.append(_dot8(acc, acc))

        _ar._griddepcontrol_launch_dependents()

        prefix = [_ar._ldg_v4(layer_addr + row + cols[p], False) for p in range(self.passes)]

        updated = []
        for p in cutlass.range_constexpr(self.passes):
            words = _wave.finish_two_shot_v4(
                add_addr, lam_mc, cur, nbytes, token, Int32(p * self.threads + tidx) * 16,
                lam_rank, Int32(1), self.finish_world, self.finish_chunk, HIDDEN_SIZE,
            )
            add = _unpack8(words)
            pre = _unpack8(prefix[p])
            x = [_ar._round_bf16(_ar._add(pre[e], add[e])) for e in range(8)]
            updated.append(x)
            stat4 = [_dot8(x, x), _dot8(x, q[p]), _dot8(premix[p], x), premix_sq[p]]
            partial4 = _ar._warp_transpose_sum(stat4, lane)
            if (lane & 7) == 0:
                _sts_f32(quad + (p * self.warps + warp) * 16 + (lane >> 3) * 4, partial4)

        cute.arch.barrier()
        ca, cp = self._quad_scales(quad, lane, snap_max, snap_sum, eps, out_eps)

        _ar._griddepcontrol_wait()

        for p in cutlass.range_constexpr(self.passes):
            wo = _unpack8(out_w[p])
            y = []
            for e in cutlass.range_constexpr(8):
                norm = _ar._fma(cp, updated[p][e], _ar._mul_ftz(ca, premix[p][e]))
                y.append(_ar._mul_ftz(norm, wo[e]))
            ow = _pack8(y)
            _lam.st_v4(out_addr + row + cols[p], *ow)
            _store_mx(ow, p * self.threads + tidx, token, m, mx_q_addr, mx_s_addr, mx_sf_blocks)
            _lam.st_v4(upd_addr + row + cols[p], *_pack8(updated[p]))

        if tidx == 0:
            _lam.arrive_rotate(
                flags_addr, ticket, m, cur, nbytes, m,
                self.finish_world, HIDDEN_SIZE, False, 0,
            )
        if (token % Int32(self.finish_world)) == lam_rank:
            cute.arch.barrier()
            if tidx == 0:
                _wave.fence_acq_rel_gpu()
            cute.arch.sync_warp()


@functools.cache
def _compiled(num_candidates: int, device_idx: int):
    addr = Int64(1 << 20)
    with torch.accelerator.device_index(device_idx):
        return cute.compile(
            L5AttnRes1WaveW8Kernel(num_candidates),
            addr, addr, addr, addr, addr, addr, addr, addr, addr, addr,
            Int32(0), Int32(128), Float32(1e-6), Float32(1e-6),
            addr, addr, Int32(1), cuda.CUstream(0),
            options="--ptxas-options '--maxrregcount=72 --override-directive-values'",
        )


def run_post_attn(
    prefix: torch.Tensor, ws, block: torch.Tensor, res_weight: torch.Tensor,
    rms_weight: torch.Tensor, out_weight: torch.Tensor, rms_eps: float, out_eps: float,
    codes: torch.Tensor, scales: torch.Tensor,
):
    """Return the updated prefix and the normalized residual. The MXFP8 form of the
    residual goes to `codes` and `scales`."""
    assert prefix.shape == (128, HIDDEN_SIZE)
    assert ws.world == 8
    assert ws.bytes_per_buffer >= _lam.required_bytes(128, HIDDEN_SIZE, 8, False)
    assert not _lam.lamport_col_twoshot_enabled(8, HIDDEN_SIZE)
    assert block.stride() == (HIDDEN_SIZE, 8 * HIDDEN_SIZE, 1)
    output, updated = torch.empty_like(prefix), torch.empty_like(prefix)
    _compiled(block.shape[0] + 1, prefix.device.index)(
        Int64(prefix.data_ptr()),
        Int64(ws.uc_local),
        Int64(ws.flags.data_ptr()),
        Int64(block.data_ptr()),
        Int64(res_weight.data_ptr()),
        Int64(rms_weight.data_ptr()),
        Int64(out_weight.data_ptr()),
        Int64(output.data_ptr()),
        Int64(updated.data_ptr()),
        Int64(ws.mc_base),
        Int32(ws.rank),
        Int32(128),
        Float32(rms_eps),
        Float32(out_eps),
        Int64(codes.data_ptr()),
        Int64(scales.data_ptr()),
        Int32(1),
        cuda.CUstream(torch.cuda.current_stream(prefix.device).cuda_stream),
    )
    return updated, output
