# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 peer verifier for full-distribution K3.1 verification.

All eight ranks must select this ABI together for the lifetime of the cache.
No global sampling transforms, batch sharding, FLy, watermarks or FP64.
Raw BF16 outputs use sentinel canonicalization before optional temperature.
"""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from vllm import envs
from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as scan
from vllm.v1.worker.gpu.spec_decode import rejection_sampler_utils as stock
from vllm.v1.worker.gpu.spec_decode.draft_logits import draft_logits_row

V, SHARD = 163840, 20480


@triton.jit
def _proposals(
    packet,
    tgt,
    draft,
    draft_pitch,
    mapping,
    reqs,
    steps,
    ids,
    R,
    K: tl.constexpr,
    BASE: tl.constexpr,
    WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
    epoch=None,
):
    if epoch is not None:
        tl.atomic_add(epoch, 1)
    r = tl.arange(0, ROWS)
    step = tl.load(steps + r, mask=r < R, other=0)
    # In a compacted sequence the next row is step zero at each boundary.
    active = (r + 1 < R) & (tl.load(steps + r + 1, mask=r + 1 < R, other=0) != 0)
    token = tl.load(ids + r + 1, mask=active, other=-1).to(tl.int32)
    v = token - BASE
    own = active & (v >= 0) & (v < WIDTH)
    req = tl.load(reqs + r, mask=r < R, other=0)
    cache = tl.maximum(0, draft_logits_row(req, mapping))
    t = tl.load(tgt + r * WIDTH + v, mask=own, other=0)
    d = tl.load(draft + (cache * K + step) * draft_pitch + v, mask=own, other=0)
    tl.store(packet + r * 17 + 15, t, mask=r < R)
    tl.store(packet + r * 17 + 16, d, mask=r < R)


@triton.jit
def _unpack(
    peers,
    output,
    R,
    FIELDS: tl.constexpr,
    UNIT: tl.constexpr,
    PITCH: tl.constexpr,
    FIX_ARGMAX: tl.constexpr,
):
    # Global block order inside each rank pair is 3+2 for statistics,
    # 24+16 for the original 1024-element Gumbel partition.
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    block = i % (20 * UNIT)
    r = (i // (20 * UNIT)) % R
    field = i // (20 * UNIT) // R
    within = block % (5 * UNIT)
    odd = (within >= 3 * UNIT).to(tl.int32)
    peer = 2 * (block // (5 * UNIT)) + odd
    local = within - odd * 3 * UNIT
    valid = field < FIELDS
    word = tl.load(
        tl.load(peers + peer).to(tl.pointer_type(tl.int32))
        + r * PITCH
        + field * 3 * UNIT
        + local,
        mask=valid,
        other=0,
    )
    if FIX_ARGMAX:
        base = (peer // 2) * 40960 + odd * 24576
        word = tl.where(field == 0, word + base, word)
    tl.store(output + i, word, mask=valid)


@triton.jit
def _select(peers, ids, cols, R, ROWS: tl.constexpr):
    r = tl.arange(0, ROWS)
    token = tl.load(ids + r + 1, mask=r + 1 < R, other=0).to(tl.int32)
    v = tl.where((token >= 0) & (token < 163840), token, 0)
    rank = 2 * (v // 40960) + (v % 40960 >= 24576).to(tl.int32)
    for f in tl.static_range(2):
        value = tl.load(
            tl.load(peers + rank).to(tl.pointer_type(tl.float32)) + r * 17 + 15 + f,
            mask=r < R,
            other=0,
        )
        tl.store(cols + f * R + r, value, mask=r < R)


@triton.jit
def _meet(flags, boxes, epoch, rank):
    # A TP8 barrier inside the launch that reads the peers' packets. Program 0 tells
    # every rank that this rank's earlier launches are complete, and every program
    # waits for all eight. It never waits before telling, so no rank holds back
    # another, however few of its programs are resident.
    now = tl.load(epoch)
    lane = tl.arange(0, 128)
    if tl.program_id(0) == 0:
        tl.inline_asm_elementwise(
            "{ .reg .pred p; setp.ne.s32 p, $3, 0; fence.acq_rel.sys; "
            "@p st.relaxed.sys.global.b64 [$1], $2; mov.b64 $0, $2; }",
            "=l,l,l,r",
            [
                tl.load(boxes + lane % 8) + rank * 8,
                now + tl.zeros([128], tl.int64),
                (lane < 8).to(tl.int32),
            ],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )
    behind = 1
    while behind > 0:
        seen = tl.inline_asm_elementwise(
            "ld.acquire.sys.global.b64 $0, [$1];",
            "=l,l",
            [flags + (lane % 8).to(tl.int64) * 8],
            dtype=tl.int64,
            is_pure=False,
            pack=1,
        )
        behind = tl.max((seen < now).to(tl.int32), axis=0)


@triton.jit
def _meet_unpack(
    flags,
    boxes,
    epoch,
    rank,
    peers,
    output,
    ids,
    cols,
    R,
    FIELDS: tl.constexpr,
    UNIT: tl.constexpr,
    PITCH: tl.constexpr,
    FIX_ARGMAX: tl.constexpr,
    ROWS: tl.constexpr,
):
    # `_unpack`, and `_select` in one more program, behind `_meet`.
    _meet(flags, boxes, epoch, rank)
    if ids is None:
        _unpack(peers, output, R, FIELDS, UNIT, PITCH, FIX_ARGMAX)
    elif tl.program_id(0) == tl.num_programs(0) - 1:
        _select(peers, ids, cols, R, ROWS)
    else:
        _unpack(peers, output, R, FIELDS, UNIT, PITCH, FIX_ARGMAX)


class TP8Verifier:
    def __init__(self, group, cache_size, k, device, full=None, max_reqs=16):
        if dist.get_world_size(group) != 8 or dist.get_backend(group) != "nccl":
            raise ValueError("Requires a dedicated eight-rank NCCL process group")
        if k not in (4, 5, 7) or not 1 <= cache_size <= 4096:
            raise ValueError("Unsupported speculative depth or cache size")
        self.group = group
        self.rank = dist.get_rank(group)
        self.k = k
        self.max_reqs, self.max_rows = max_reqs, 8 * max_reqs
        self.width = 24576 if self.rank % 2 == 0 else 16384
        self.base = (self.rank // 2) * 40960 + (self.rank % 2) * 24576
        if full is None:
            full = torch.zeros((cache_size, k, V), device=device, dtype=torch.bfloat16)
        if (
            full.shape != (cache_size, k, V)
            or not full.is_contiguous()
            or full.dtype != torch.bfloat16
            or full.device != torch.device(device)
        ):
            raise ValueError("Expected replicated contiguous BF16 cache")
        self.full = full
        self.cache = full[:, :, self.base : self.base + self.width]
        self.device = self.cache.device
        # Inputs and pool of the captured graphs, which replay one at a time.
        self.head = torch.zeros(
            (self.max_rows, SHARD), dtype=torch.bfloat16, device=self.device
        )
        self.pool = torch.cuda.graph_pool_handle()
        self.fused = envs.K31_HYB_SPEC_FUSED

    def init_packets(self):
        # Each stage has disjoint storage. The first TP8 barrier of localize
        # orders every read from the previous call before any new writes.
        shapes = (self.max_rows, 17), (self.max_rows, 3), (self.max_reqs, 48)
        sizes = [m * n for m, n in shapes]
        sizes.append(3 * 8 * 2)  # int64 flags of `_meet`, by stage and rank
        self.mail = symm.empty((sum(sizes),), device=self.device, dtype=torch.float32)
        # Only bonus rows are never written; every reader sees zeros there.
        self.mail.zero_()
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.link = peer_rendezvous(self.mail, self.group)
        *slots, flags = self.mail.split(sizes)
        self.slots = tuple(t.view(shape) for t, shape in zip(slots, shapes))
        self.flags = flags.view(torch.int64).view(3, 8)
        self.boxes = torch.tensor(
            [
                [int(p) + t.storage_offset() * 8 for p in self.link.buffer_ptrs]
                for t in self.flags
            ],
            dtype=torch.int64,
            device=self.device,
        )
        self.ptrs = torch.tensor(
            [
                [int(p) + t.storage_offset() * 4 for p in self.link.buffer_ptrs]
                for t in self.slots
            ],
            dtype=torch.int64,
            device=self.device,
        )
        assert self.ptrs.shape == (3, 8)

    def new_outputs(self, n):
        return (
            torch.empty((n, self.k + 1), dtype=torch.int64, device=self.device),
            torch.empty((n,), dtype=torch.int32, device=self.device),
        )

    def exchange(self, packet, fields, unit=1, fix=False, ids=None, cols=None):
        r, pitch = packet.shape
        slot = {17: 0, 3: 1, 48: 2}[pitch]
        assert packet.data_ptr() == self.slots[slot].data_ptr()
        peers = self.ptrs[slot]
        out = packet.new_empty((fields, r, 20 * unit))
        grid = triton.cdiv(out.numel(), 256)
        if self.fused:
            _meet_unpack[(grid + (ids is not None),)](
                self.flags[slot].data_ptr(),
                self.boxes[slot],
                self.epoch,
                self.rank,
                peers,
                out.view(torch.int32),
                ids,
                cols,
                r,
                FIELDS=fields,
                UNIT=unit,
                PITCH=pitch,
                FIX_ARGMAX=fix,
                ROWS=self.max_rows,
            )
            return out
        self.link.barrier(channel=0)
        _unpack[(grid,)](
            peers,
            out.view(torch.int32),
            r,
            FIELDS=fields,
            UNIT=unit,
            PITCH=pitch,
            FIX_ARGMAX=fix,
        )
        if ids is not None:
            _select[(1,)](peers, ids, cols, r, ROWS=self.max_rows)
        return out

    def verify(
        self,
        shard,
        ids,
        cu,
        pos,
        idx,
        reqs,
        steps,
        temp,
        seed,
        row_map=None,
        *,
        block=False,
        rates=None,
        out=None,
    ):
        """Raw head BF16, global token IDs and positions, replicated request metadata.

        Preconditions: max k drafts/request, valid cache indices and consistent
        request state on all ranks. Only temperature sampling transforms.
        """
        r, n = len(shard), len(idx)
        if (
            not 1 <= n <= self.max_reqs
            or not n <= r <= n * (self.k + 1)
            or len(cu) != n + 1
        ):
            raise ValueError("Unsupported compacted shape")
        tensors = [ids, cu, pos, idx, reqs, steps, temp, seed]
        if row_map is not None:
            tensors.append(row_map)
        if rates is not None:
            if block or len(rates) != self.k:
                raise ValueError("Invalid synthetic rates")
            tensors.append(rates)
        if any(
            t.device != self.device or t.ndim != 1 or not t.is_contiguous()
            for t in tensors
        ) or any(len(t) != r for t in (ids, pos, reqs, steps)):
            raise ValueError("Expected flat contiguous metadata")
        if any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (ids, cu, pos, idx, reqs, steps, seed)
        ):
            raise TypeError("Expected integer metadata")
        if temp.dtype != torch.float32 or len(temp) != len(seed):
            raise TypeError("Expected FP32 temperatures and per-state seeds")
        if row_map is not None and (
            len(row_map) != len(temp) or row_map.dtype not in (torch.int32, torch.int64)
        ):
            raise TypeError("Bad cache mapping")
        if row_map is None and len(temp) > len(self.cache):
            raise ValueError("Cache too small")
        t = self.localize(shard)  # temperature 1, no logits processors
        w = self.width
        db = self.cache
        m = w // 8192
        packet = self.slots[0][:r]
        if not self.fused:
            packet.zero_()
        stock._compute_local_logits_stats_kernel[(r, m)](
            packet[:, :3].view(torch.int32),
            17,
            packet[:, 3:6],
            17,
            packet[:, 6:9],
            17,
            packet[:, 9:12],
            17,
            packet[:, 12:15],
            17,
            t,
            w,
            db,
            db.stride(0),
            db.stride(1),
            w,
            row_map,
            reqs,
            steps,
            temp,
            w,
            r,
            BLOCK_SIZE=8192,
            HAS_DRAFT_LOGITS=True,
            draft_temp_ptr=temp,
        )
        _proposals[(1,)](
            packet,
            t,
            db,
            db.stride(1),
            row_map,
            reqs,
            steps,
            ids,
            r,
            K=self.k,
            BASE=self.base,
            WIDTH=w,
            ROWS=self.max_rows,
            epoch=self.epoch if self.fused else None,
        )
        cols = t.new_empty((2, r), dtype=torch.float32)
        stats = self.exchange(packet, 5, fix=True, ids=ids, cols=cols)
        arg = stats[0].view(torch.int32)
        tm, ts, dm, ds = stats[1], stats[2], stats[3], stats[4]
        # The scan kernels read sampled-column vectors, never a full vocabulary.
        prefix = mass = None
        if block:
            prefix = t.new_empty((r,), dtype=torch.float32)
            scan._compute_cumulative_log_p_kernel[(n,)](
                prefix,
                cols[0],
                1,
                tm,
                20,
                ts,
                20,
                ids,
                cols[1],
                1,
                1,
                V,
                row_map,
                dm,
                20,
                ds,
                20,
                cu,
                idx,
                temp,
                20,
                PADDED_VOCAB_NUM_BLOCKS=32,
                HAS_DRAFT_LOGITS=True,
                draft_temp_ptr=temp,
                SAMPLED_COLUMNS=True,
                num_warps=1,
            )
            mp = self.slots[1][:r].zero_()
            stock._compute_local_residual_mass_kernel[(r, m)](
                mp,
                3,
                prefix,
                t,
                w,
                tm,
                20,
                ts,
                20,
                db,
                db.stride(0),
                db.stride(1),
                w,
                row_map,
                dm,
                20,
                ds,
                20,
                ids,
                reqs,
                steps,
                temp,
                w,
                r,
                20,
                BLOCK_SIZE=8192,
                PADDED_VOCAB_NUM_BLOCKS=32,
                draft_temp_ptr=temp,
            )
            mass = self.exchange(mp, 1)[0]
        sampled, count = out or self.new_outputs(n)
        tlse = t.new_empty((n,), dtype=torch.float32)
        dlse = t.new_empty((n,), dtype=torch.float32)
        scan._rejection_kernel[(n,)](
            sampled,
            self.k + 1,
            count,
            tlse,
            dlse,
            cols[0],
            1,
            arg,
            20,
            tm,
            20,
            ts,
            20,
            ids,
            cols[1],
            1,
            1,
            V,
            row_map,
            dm,
            20,
            ds,
            20,
            cu,
            idx,
            temp,
            seed,
            pos,
            rates,
            prefix,
            mass,
            20 if block else 0,
            None,
            0.3,
            20,
            PADDED_VOCAB_NUM_BLOCKS=32,
            HAS_DRAFT_LOGITS=True,
            SAMPLED_COLUMNS=True,
            SYNTHETIC_MODE=rates is not None,
            USE_BLOCK_VERIFICATION=block,
            FLY_WINDOW_SIZE=0,
            draft_temp_ptr=temp,
            num_warps=1,
        )
        rp = self.slots[2][:n]
        if not self.fused:
            rp.zero_()
        scan._resample_kernel[(n, w // 1024)](
            rp[:, :24].view(torch.int32),
            48,
            rp[:, 24:],
            48,
            t,
            w,
            tlse,
            db,
            db.stride(0),
            db.stride(1),
            V,
            row_map,
            dlse,
            count,
            cu,
            reqs,
            ids,
            temp,
            seed,
            pos,
            prefix,
            None,
            0,
            None,
            None,
            0,
            0,
            V,
            BASE=self.base,
            BLOCK_SIZE=1024,
            HAS_DRAFT_LOGITS=True,
            USE_FP64=False,
            USE_BLOCK_VERIFICATION=block,
            CONTEXT_WIDTH=1,
            WATERMARK=False,
            DEDUPLICATE_CONTEXTS=False,
            SKIP_MASKED_BLOCKS=False,
            draft_temp_ptr=temp,
        )
        winners = self.exchange(rp, 2, unit=8)
        stock._insert_resampled_kernel[(n,)](
            sampled,
            self.k + 1,
            count,
            winners[0].view(torch.int32),
            160,
            winners[1],
            160,
            160,
            cu,
            reqs,
            temp,
            PADDED_RESAMPLE_NUM_BLOCKS=256,
            num_warps=1,
        )
        return sampled, count
