# Adapted for the TP8 benchmark. Replaced TRT-LLM logging and PDL defaults.
# SPDX-License-Identifier: Apache-2.0
"""SM103 TP8 MX_OUT o_proj. Fixed 128 x 7168 x 1536, two-shot row-owned scatter."""
from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.k31_genphase import col_mx as mx, lamport_ar as lam

M, N, K = 128, 7168, 1536
BASE = mx.Mxfp8MidMTactic(mma_n=128, split_k=1, a_stages=9, b_stages=4)


def _write_row(q):
    # One 16-byte slice per hidden channel. For either access, every group
    # of eight lanes hits each of the eight 16-byte bank groups once.
    return q ^ ((q & 24) >> 2)


def _read_row(q):
    # x4 address provider: matrix j, input row r -> channel
    # warp*32 + 8*(r//2) + 2*j + (r%2). The data receivers differ!
    return _write_row((q & 97) | ((q & 6) << 2) | ((q & 24) >> 2))


@dsl_user_op
def _sts4(addr, a, b, c, d, *, loc=None, ip=None):
    mx._asm(
        None,
        [mx._iv(x, loc=loc, ip=ip) for x in (addr, a, b, c, d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ldmt4(addr, *, loc=None, ip=None):
    result = mx._asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [mx._iv(addr, loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        loc=loc,
        ip=ip,
    )
    return tuple(Int32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip)) for i in range(4))


class KdaOprojPush128(mx.Mxfp8MidMGemmKernel):
    """Keep W/X TMA, all 48 K32 MMAs, SF order, PDL and the four TMEM credits."""

    def __init__(self):
        super().__init__(N, K, BASE, True, ar_push=mx.AR_PUSH_TWO_SHOT, ar_world=8)

    @cute.jit
    def epilogue(
        self, tiled_mma: cute.TiledMma, storage, mOut: cute.Tensor, m: Int32,
        q: Int32, n_tile: Int32, rank: Int32, ar_peers: Int64, ar_mc: Int64,
        ar_flags: Int64, ar_rank: Int32, m_off, m_total,
    ):
        # No flags read until the prior grid has retired. The updater cannot
        # rotate cur again until this producer exits. Never cache a slot by VA.
        mx._griddepcontrol_wait()
        cur, _, nbytes, _ = lam.ld_volatile_v4(ar_flags)
        owner = (q & 31) >> 2
        peer = lam.ld_nc_u64(ar_peers + Int64(owner) * 8)
        col = n_tile * 128 + (q & 96) + (q & 3) * 8
        dst = lam.stage_addr(peer, cur, Int32(0), 2, nbytes) + Int64(ar_rank * N + col) * 2
        cute.arch.mbarrier_wait(storage.tmem_ready, 0)
        ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc = cute.make_tensor(ptr, tiled_mma.make_fragment_C(shape).layout)[((None, None), 0, 0)]
        box = (128, 32)
        atom = cute.make_copy_atom(tcgen05.Ld32x32bOp(tcgen05.Repetition(32)), cutlass.Float32)
        copy = tcgen05.make_tmem_copy(atom, cute.local_tile(acc, box, (0, 0)))
        thr = copy.get_slice(q)
        frag = thr.partition_D(cute.make_identity_tensor(box))
        buf = [cute.make_rmem_tensor(frag.shape, cutlass.Float32) for _ in range(2)]
        wr = storage.sB.data_ptr().toint() + _write_row(q) * 16
        rd = storage.sB.data_ptr().toint() + _read_row(q) * 16

        # sB is still a live activation ring until acc_full. Only this warp
        # reads its own stores; all 16 stripes have disjoint addresses.
        cute.arch.mbarrier_wait(storage.acc_full, 0)
        cute.copy(copy, thr.partition_S(cute.local_tile(acc, box, (0, 0))), buf[0])
        for j in cutlass.range_constexpr(4):
            cute.arch.fence_view_async_tmem_load()
            r = buf[j % 2]
            if cutlass.const_expr(j < 3):
                cute.copy(copy, thr.partition_S(cute.local_tile(acc, box, (0, j + 1))), buf[(j + 1) % 2])
            for i in cutlass.range_constexpr(4):
                t = i * 8
                _sts4(
                    wr + (4 * j + i) * 2048,
                    lam.pack_bf16x2(r[t], r[t + 1]),
                    lam.pack_bf16x2(r[t + 2], r[t + 3]),
                    lam.pack_bf16x2(r[t + 4], r[t + 5]),
                    lam.pack_bf16x2(r[t + 6], r[t + 7]),
                )
            cute.arch.sync_warp()
            if cutlass.const_expr(j == 3):
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(storage.tmem_free)
            # Each lane gets four adjacent pairs from one token. Publish
            # 32 rows before draining the remaining TMEM, not after all 128.
            for i in cutlass.range_constexpr(4):
                stripe = 4 * j + i
                w0, w1, w2, w3 = _ldmt4(rd + stripe * 2048)
                lam.push_v4(dst + Int64(stripe * 8 * N * 2), w0, w1, w2, w3, False)


@functools.cache
def compiled():
    kernel = KdaOprojPush128()
    addr = Int64(1 << 20)
    return cute.compile(
        kernel.call_ar_push,
        mx._dummy_ptr(cutlass.Float8E4M3FN), mx._dummy_ptr(cutlass.Float8E4M3FN),
        mx._dummy_ptr(cutlass.Uint8), mx._dummy_ptr(cutlass.Uint8),
        Int32(M), addr, addr, addr, Int32(0),
        mx.cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def try_run(x, w, scale, ws, tactic, xq, xs, stream):
    """Only called after the stock shape, dtype, buffer capacity and PDL gates."""
    if (
        tactic != BASE or lam.lamport_col_twoshot_enabled(8, N)
        or not x.is_cuda or torch.cuda.get_device_capability(x.device) != (10, 3)
        or xq.shape != (M, K) or xq.dtype != torch.float8_e4m3fn
        or xs.numel() != K // 128 * 512 or xs.dtype != torch.uint8
        or not xq.is_contiguous() or not xs.is_contiguous()
        or xq.data_ptr() % 16 or xs.data_ptr() % 16 or ws.flags.data_ptr() % 16
        or ws.peer_ptrs.numel() != 8 or ws.peer_ptrs.dtype != torch.int64
        or not ws.peer_ptrs.is_contiguous() or not 0 <= ws.rank < 8
        or not (x.device == w.device == scale.device == xq.device == xs.device
                == ws.peer_ptrs.device == ws.flags.device)
    ):
        return False
    compiled()(
        mx._gmem_ptr(cutlass.Float8E4M3FN, w), mx._gmem_ptr(cutlass.Float8E4M3FN, xq),
        mx._gmem_ptr(cutlass.Uint8, xs), mx._gmem_ptr(cutlass.Uint8, scale), Int32(M),
        Int64(ws.peer_ptrs.data_ptr()), Int64(ws.mc_base), Int64(ws.flags.data_ptr()),
        Int32(ws.rank), stream,
    )
    return True
