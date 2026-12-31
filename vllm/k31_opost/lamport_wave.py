# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two-shot finish of `k31_genphase.lamport_ar` with polls that end for a whole warp
at once."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.k31_genphase.lamport_ar import (
    _asm,
    _iv,
    acc_bf16x2,
    add_f32,
    clean4,
    ld_volatile_v4,
    multimem_st_v4,
    pack_bf16x2,
    sanitize_bf16x2,
    stage_addr,
)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    """GPU-scope acquire-release memory fence."""
    _asm(None, [], "fence.acq_rel.gpu;", "", loc=loc, ip=ip)


@dsl_user_op
def vote_all_sync_full(pred_i32, *, loc=None, ip=None):
    """Full-warp ``vote.sync.all`` (mask 0xffffffff); caller guarantees all 32 lanes active."""
    return Int32(
        _asm(
            T.i32(),
            [_iv(pred_i32, loc=loc, ip=ip)],
            "{\n.reg .pred p, r;\nsetp.ne.s32 p, $1, 0;\n"
            "vote.sync.all.pred r, p, 0xffffffff;\nselp.u32 $0, 1, 0, r;\n}",
            "=r,r",
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def poll_reduce_v4(base: Int64, slot_bytes: int, world: int, chunk: int):
    """Poll the ``world`` 16-byte slots at ``base + r * slot_bytes`` until no word holds the
    sentinel, then sum them in FP32 in rank order, ``chunk`` ranks per partial sum (the order of
    :meth:`LamportFinishKernel.reduce_slots`); returns eight FP32 values (four BF16 pairs)."""
    words = cute.make_rmem_tensor((world * 4,), Int32)
    ready = Int32(0)
    while ready == 0:
        lane_ready = Int32(1)
        for r in cutlass.range_constexpr(world):
            w = ld_volatile_v4(base + Int64(r * slot_bytes))
            for e in cutlass.range_constexpr(4):
                words[r * 4 + e] = w[e]
            lane_ready = lane_ready & clean4(*w)
        ready = vote_all_sync_full(lane_ready)
    acc = [cutlass.Float32(0.0)] * 8
    for c0 in cutlass.range_constexpr(0, world, chunk):
        part = [cutlass.Float32(0.0)] * 8
        for r in cutlass.range_constexpr(c0, min(c0 + chunk, world)):
            for q in cutlass.range_constexpr(4):
                part[2 * q], part[2 * q + 1] = acc_bf16x2(
                    words[r * 4 + q], part[2 * q], part[2 * q + 1]
                )
        for i in cutlass.range_constexpr(8):
            acc[i] = add_f32(acc[i], part[i])
    return acc


@cute.jit
def finish_two_shot_v4(
    uc_local: Int64,
    mc_base: Int64,
    cur: Int32,
    nbytes: Int32,
    tok: Int32,
    byte_off: Int32,
    rank: Int32,
    store: Int32,
    world: int,
    chunk: int,
    hidden: int,
):
    """16 bytes at ``byte_off`` of row ``tok`` of the two-shot call in buffer ``cur``, finished by
    the caller: on the row's owner (``tok % world == rank``) the rank-order sum of its scatter
    slots (``chunk`` ranks per partial sum), rounded, ``-0`` replaced by ``+0`` and multicast into
    every rank's broadcast stage (where ``store != 0``); elsewhere the broadcast row polled until it
    arrived. Both give the bits :class:`LamportFinishKernel` broadcasts."""
    w0 = Int32(0)
    w1 = Int32(0)
    w2 = Int32(0)
    w3 = Int32(0)
    if tok % world == rank:
        scatter = stage_addr(uc_local, cur, Int32(0), 2, nbytes)
        acc = poll_reduce_v4(
            scatter + Int64((tok // world) * world * hidden) * 2 + Int64(byte_off),
            hidden * 2,
            world,
            chunk,
        )
        w0 = sanitize_bf16x2(pack_bf16x2(acc[0], acc[1]))
        w1 = sanitize_bf16x2(pack_bf16x2(acc[2], acc[3]))
        w2 = sanitize_bf16x2(pack_bf16x2(acc[4], acc[5]))
        w3 = sanitize_bf16x2(pack_bf16x2(acc[6], acc[7]))
        if store != 0:
            bcast_mc = stage_addr(mc_base, cur, Int32(1), 2, nbytes)
            multimem_st_v4(bcast_mc + Int64(tok * hidden) * 2 + Int64(byte_off), w0, w1, w2, w3)
    else:
        src = stage_addr(uc_local, cur, Int32(1), 2, nbytes) + Int64(tok * hidden) * 2
        w = ld_volatile_v4(src + Int64(byte_off))
        while vote_all_sync_full(clean4(*w)) == 0:
            w = ld_volatile_v4(src + Int64(byte_off))
        w0 = w[0]
        w1 = w[1]
        w2 = w[2]
        w3 = w[3]
    return w0, w1, w2, w3
