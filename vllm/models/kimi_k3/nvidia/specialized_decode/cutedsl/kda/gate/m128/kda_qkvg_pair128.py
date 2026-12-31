# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations


import cutlass

import cutlass.cute as cute


from cutlass import Int32, Int64

from cutlass.cute.nvgpu import tcgen05

from cutlass.cutlass_dsl import dsl_user_op



from vllm.k31_genphase import col_mx as mx

_M, _N, _K = 128, 6144, 7168

_TACTIC = mx.Mxfp8MidMTactic(mma_n=128, split_k=2, a_stages=7, b_stages=4)

_MAILBOX_BYTES = 128 * 64 * 4

@dsl_user_op
def _store_bf16(addr, value, *, loc=None, ip=None):
    mx._asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), mx._iv(value, loc=loc, ip=ip)],
        "st.global.u16 [$0], $1;",
        "l,r",
        loc=loc,
        ip=ip,
    )

class KdaQkvgPair128(mx.Mxfp8MidMGemmKernel):
    """One 128x128 tile per pair of independent CTA-group ONE accumulators.

    The two 64-token halves have no partial rows. Each lane owns one output
    channel, so the final warp writes 64 contiguous bytes per token.
    """

    def __init__(self):
        super().__init__(_N, _K, _TACTIC, True)
        # Two fewer A stages buy a private 32 KiB DSM mailbox. The inherited
        # TMA layout only addresses the original seven stages, never the tail.
        self.mailbox_offset = self.a_region_bytes
        self.a_region_bytes += _MAILBOX_BYTES
        if mx.mid_smem_bytes(_N, _K, _TACTIC) + _MAILBOX_BYTES > mx._MID_SMEM_CAPACITY:
            raise ValueError("KDA pair128 shared-memory capacity exceeded")

    @cute.jit
    def epilogue(
        self,
        tiled_mma: cute.TiledMma,
        storage,
        mOut: cute.Tensor,
        m: Int32,
        q: Int32,
        n_tile: Int32,
        rank: Int32,
        ar_peers,
        ar_mc,
        ar_flags,
        ar_rank,
        m_off,
        m_total,
    ):
        mx._griddepcontrol_wait()
        cute.arch.mbarrier_wait(storage.tmem_ready, 0)
        ptr = cute.arch.retrieve_tmem_ptr(
            cutlass.Float32, alignment=16, ptr_to_buffer_holding_addr=storage.tmem_holding_buf
        )
        shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        acc = cute.make_tensor(ptr, tiled_mma.make_fragment_C(shape).layout)[((None, None), 0, 0)]
        peer = rank ^ 1
        half = (128, 64)
        atom = cute.make_copy_atom(
            tcgen05.Ld32x32bOp(tcgen05.Repetition(64)), cutlass.Float32
        )
        copy = tcgen05.make_tmem_copy(atom, cute.local_tile(acc, half, (0, 0)))
        thr = copy.get_slice(q)
        frag = thr.partition_D(cute.make_identity_tensor(half))
        send = cute.make_rmem_tensor(frag.shape, cutlass.Float32)
        keep = cute.make_rmem_tensor(frag.shape, cutlass.Float32)
        buf = storage.sA.data_ptr().toint() + self.mailbox_offset + q * 16
        mb = storage.mbox_full.toint()

        cute.arch.cluster_wait()
        cute.arch.fence_proxy("async.shared", space="cta")
        # Advertise each mailbox only after arming its byte counter. Both
        # receivers can grant credit while the independent MMAs are working.
        if q == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(storage.mbox_full, _MAILBOX_BYTES)
            mx._mbarrier_arrive_remote(storage.peers_done.toint(), peer)
        mx._mbarrier_try_wait_cluster(storage.peers_done, 0)
        cute.arch.mbarrier_wait(storage.acc_full, 0)
        cute.copy(copy, thr.partition_S(cute.local_tile(acc, half, (0, peer))), send)
        cute.arch.fence_view_async_tmem_load()
        cute.copy(copy, thr.partition_S(cute.local_tile(acc, half, (0, rank))), keep)
        for i in cutlass.range_constexpr(16):
            mx._st_async_v4_f32(
                buf + i * 2048,
                send[4 * i],
                send[4 * i + 1],
                send[4 * i + 2],
                send[4 * i + 3],
                mb,
                peer,
            )
        cute.arch.fence_view_async_tmem_load()
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive(storage.tmem_free)

        # Retain the original FP32 pairwise add followed by exactly one BF16 rounding.
        dst = mOut.iterator.toint() + Int64(rank * 64 * _N + n_tile * 128 + q) * 2
        mx._mbarrier_try_wait_cluster(storage.mbox_full, 0)
        for i in cutlass.range_constexpr(16):
            other = mx._lds_v4_f32(buf + i * 2048)
            for j in cutlass.range_constexpr(4):
                t = 4 * i + j
                _store_bf16(dst + t * _N * 2, mx._f32_to_bf16_bits(keep[t] + other[j]))
