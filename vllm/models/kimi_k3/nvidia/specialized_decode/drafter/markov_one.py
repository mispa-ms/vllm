# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""All draft steps of a full TP8 batch (16 requests, k = 7) in one launch.

`markov.ShardedMarkov.run` takes two launches per draft step and multicasts every
rank's final logits to the whole TP group. Here one cooperative grid runs the
steps: each program owns 64 vocabulary entries of this rank's shard for all 16
rows. Per step a program

* reads the Markov bias of its entries from `table` (previous token x this rank's
  vocabulary): the BF16 result of the step kernel's FP32 dot product, computed
  once by the same 16 x 64 x rank product;
* adds the base logits, rounds, and takes its first maximum with the step kernel's
  noise and key;
* publishes it as an ordered word (key order bits, inverted token) tagged with the
  call. Program `r` < 16 reduces row `r` of this rank and stores the winner into
  every rank's mailbox; every program polls the eight words of each row.

The final logits go only where the peer verification reads them: this rank's
verification columns, or its pair rank's (`k31_peer.owner`, which rebuilds the full
cache for a step that verifies another way). They need no barrier here: the
verification's first barrier follows them, and every earlier read of the cache
precedes the draft layers' all-reduces that lead to this launch.

Waiting: every program of the grid is resident (cooperative launch, checked when
compiled), so a rank's words always arrive once its grid starts, and all eight
ranks replay the same draft graph.
"""

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from vllm.logger import init_logger
from vllm.models.kimi_k3.nvidia.specialized_decode.symm import peer_rendezvous
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.sample.gumbel import spec_step_seed

from .markov import (
    _DRAFT_NOISE_SALT,
    _TAG_MOD,
    _TAG_SHIFT,
    _TOKEN_BITS,
    _add_rn,
    _gumbel_log_arg32,
    _resident_ctas,
    _store_sys_b64,
    why_not,
)

logger = init_logger(__name__)

ROWS, STEPS, TP = 16, 7, 8
VOCAB, SHARD, TILE = 163840, 20480, 64
CTAS, PITCH = SHARD // TILE, 512
# Vocabulary entries of an odd rank's shard that its pair rank verifies.
LENT = 4096


@triton.jit
def _bias_table_kernel(
    w1_ptr, w2_ptr, table_ptr, RANK: tl.constexpr, SHARD: tl.constexpr
):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, RANK)
    x = tl.load(w1_ptr + rows[:, None] * RANK + k[None, :])
    w = tl.load(w2_ptr + cols[:, None] * RANK + k[None, :])
    bias = tl.dot(x, tl.trans(w)).to(tl.bfloat16)
    tl.store(table_ptr + rows[:, None].to(tl.int64) * SHARD + cols[None, :], bias)


@triton.jit
def _load_sys_b64(addr):
    return tl.inline_asm_elementwise(
        "ld.relaxed.sys.global.b64 $0, [$1];",
        "=l,l",
        [addr],
        dtype=tl.int64,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _wait_tagged(addr, tag, COUNT: tl.constexpr, N: tl.constexpr):
    # The words addr[0..COUNT) once all of them carry `tag`. N >= the threads of a
    # program: each thread keeps the words it checked.
    i = tl.arange(0, N).to(tl.int64)
    got = _load_sys_b64(addr + i * 8)
    while tl.max(((i < COUNT) & ((got >> _TAG_SHIFT) != tag)).to(tl.int32), axis=0) > 0:
        got = _load_sys_b64(addr + i * 8)
    return got


@triton.jit
def _order_word(key, token):
    # Larger word = larger key, then smaller token; -0 orders as +0.
    bits = key.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    bits = tl.where(bits == 0x80000000, 0, bits)
    order = tl.where(bits >= 0x80000000, 0xFFFFFFFF - bits, bits + 0x80000000)
    return (order << _TOKEN_BITS) | ((1 << _TOKEN_BITS) - 1 - token)


@triton.jit
def _step_inputs(
    base_ptr,
    idx_map_ptr,
    pos_ptr,
    temp_ptr,
    seeds_ptr,
    rows,
    cols,
    first,
    step,
    K: tl.constexpr,
    SHARD: tl.constexpr,
    SALT: tl.constexpr,
):
    # What a step needs besides its previous tokens.
    at = rows * K + step
    req = tl.load(idx_map_ptr + at).to(tl.int64)
    valid = req >= 0
    temp = tl.load(temp_ptr + req, mask=valid, other=0.0).to(tl.float32)
    seed = spec_step_seed(tl.load(seeds_ptr + req, mask=valid, other=0), step)
    pos = (tl.load(pos_ptr + at) - 1).to(tl.int64) + SALT
    base = tl.load(
        base_ptr + at[:, None] * SHARD + cols[None, :], eviction_policy="evict_first"
    )
    arg = _gumbel_log_arg32(seed[:, None], pos[:, None], (first + cols)[None, :])
    return req, temp, base, arg


@triton.jit
def _markov_one_kernel(
    input_ids_ptr,
    anchor_idx_ptr,
    table_ptr,  # [VOCAB, SHARD] BF16
    base_ptr,  # [16 * K, SHARD] this rank's base logits, row * K + step
    own_ptr,  # this rank's logits cache [slot, K, VOCAB]
    pair_ptr,  # its pair rank's
    idx_map_ptr,  # [16, K]
    pos_ptr,  # [16, K]
    temp_ptr,
    seeds_ptr,
    count_ptr,  # [programs] calls so far
    words,  # address of [2, K, 16, PITCH] int64: this rank's best words
    box,  # address of [2, K, 16, 8] int64: every rank's
    boxes_ptr,  # [8] the mailbox's address on every rank
    tokens_ptr,
    tokens_stride,
    rank,
    ODD: tl.constexpr,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    VOCAB: tl.constexpr,
    SHARD: tl.constexpr,
    TILE: tl.constexpr,
    LENT: tl.constexpr,
    CTAS: tl.constexpr,
    PITCH: tl.constexpr,
    SALT: tl.constexpr,
):
    pid = tl.program_id(0)
    call = tl.load(count_ptr + pid)
    tag = call % _TAG_MOD + 1
    bank = (call % 2) * K
    rows = tl.arange(0, ROWS)
    cols = pid * TILE + tl.arange(0, TILE)
    first = rank * SHARD
    lane = tl.arange(0, 128).to(tl.int64)
    boxes = tl.load(boxes_ptr + lane % 8)
    prev = tl.load(input_ids_ptr + tl.load(anchor_idx_ptr + rows)).to(tl.int64)
    req, temp, base, arg = _step_inputs(
        base_ptr, idx_map_ptr, pos_ptr, temp_ptr, seeds_ptr,
        rows, cols, first, 0, K, SHARD, SALT,
    )  # fmt: skip
    for step in range(0, K):
        ok = (prev >= 0) & (prev < VOCAB)
        bias = tl.load(
            table_ptr + prev[:, None] * SHARD + cols[None, :],
            mask=ok[:, None],
            other=0.0,
        )
        logits = _add_rn(base.to(tl.float32), bias.to(tl.float32)).to(base.dtype)
        noisy = temp[:, None] != 0.0
        lf = logits.to(tl.float32)
        lf = tl.where(noisy, lf / temp[:, None], lf)
        x = tl.where(noisy, lf + -tl.log(arg), lf)
        top, at = tl.max(
            x, axis=1, return_indices=True, return_indices_tie_break_left=True
        )
        take = top > float("-inf")
        token = tl.where(take, (first + pid * TILE + at).to(tl.int64), 0)
        word = (tag << _TAG_SHIFT) | _order_word(
            tl.where(take, top, float("-inf")), token
        )
        slot = (bank + step) * ROWS
        wide = tl.broadcast_to(word[None, :], (128 // ROWS, ROWS))
        _store_sys_b64(
            words + ((slot + lane) * PITCH + pid) * 8,
            tl.reshape(wide, (128,)),
            (lane < ROWS).to(tl.int32),
        )
        if pid < ROWS:
            mine = _wait_tagged(words + (slot + pid) * PITCH * 8, tag, CTAS, PITCH)
            best = tl.max(tl.where(tl.arange(0, PITCH) < CTAS, mine, 0), axis=0)
            _store_sys_b64(
                boxes + ((slot + pid) * 8 + rank) * 8,
                best + tl.zeros([128], tl.int64),
                (lane < 8).to(tl.int32),
            )
        live = req >= 0
        dst = (tl.where(live, req, 0) * K + step) * VOCAB + first
        dst = dst[:, None] + cols[None, :]
        if ODD:
            if pid * TILE < LENT:
                tl.store(pair_ptr + dst, logits, mask=live[:, None])
            else:
                tl.store(own_ptr + dst, logits, mask=live[:, None])
        else:
            tl.store(own_ptr + dst, logits, mask=live[:, None])
        # The next step's (the last step reads its own again).
        req, temp, base, arg = _step_inputs(
            base_ptr, idx_map_ptr, pos_ptr, temp_ptr, seeds_ptr,
            rows, cols, first, tl.minimum(step + 1, K - 1), K, SHARD, SALT,
        )  # fmt: skip
        got = _wait_tagged(box + slot * 8 * 8, tag, 128, 128)
        won = tl.max(tl.reshape(got, (ROWS, 8)), axis=1)
        prev = (1 << _TOKEN_BITS) - 1 - (won & ((1 << _TOKEN_BITS) - 1))
        if pid == 0:
            tl.store(tokens_ptr + rows * tokens_stride + step, prev)
    tl.store(count_ptr + pid, call + 1)


class MarkovOne:
    """`K31_DRF_MARKOV_ONE`: the state of `_markov_one_kernel` on this rank."""

    def __init__(self, spec, model, writer):
        comm = model._drafter_comm
        self.model, self.writer, self.group = model, writer, comm.group
        self.rank, self.device = comm.rank, writer.device
        self.pair = writer.sync.get_buffer(
            self.rank ^ 1, tuple(writer.values.shape), torch.bfloat16
        )
        dev = self.device
        self.table = torch.empty((VOCAB, SHARD), dtype=torch.bfloat16, device=dev)
        self.fill()
        self.count = torch.zeros(CTAS, dtype=torch.int64, device=dev)
        self.words = torch.zeros(
            2 * STEPS * ROWS * PITCH, dtype=torch.int64, device=dev
        )
        self.box = symm.empty(2 * STEPS * ROWS * TP, dtype=torch.int64, device=dev)
        self.box.zero_()
        self.link = peer_rendezvous(self.box, self.group)
        self.boxes = torch.tensor(
            [int(p) for p in self.link.buffer_ptrs], dtype=torch.int64, device=dev
        )
        self.kernel = None
        self.meta = dict(
            ODD=bool(self.rank % 2),
            K=STEPS,
            ROWS=ROWS,
            VOCAB=VOCAB,
            SHARD=SHARD,
            TILE=TILE,
            LENT=LENT,
            CTAS=CTAS,
            PITCH=PITCH,
            SALT=_DRAFT_NOISE_SALT,
            num_warps=4,
            num_stages=1,
            maxnreg=168,  # three programs per SM
            launch_cooperative_grid=True,
        )
        torch.accelerator.synchronize(dev)
        dist.barrier(group=self.group)
        logger.info(
            "K31_DRF_MARKOV_ONE: Markov bias table %s, %.2f GiB",
            tuple(self.table.shape),
            self.table.numel() * 2 / 2**30,
        )

    def fill(self):
        """Compute the table from the Markov weights (again after a reload)."""
        head = self.model.model.markov_head
        w1, w2 = head.markov_w1.weight, head.markov_w2.weight
        shard = w2.narrow(0, SHARD * self.rank, SHARD)
        _bias_table_kernel[(VOCAB // 16, SHARD // 64)](
            w1, shard, self.table, RANK=w1.shape[1], SHARD=SHARD, num_warps=4
        )

    def _args(self, spec, local):
        tokens = spec.draft_tokens
        return (
            spec.input_buffers.input_ids,
            spec._anchor_idx,
            self.table,
            local,
            self.writer.values,
            self.pair,
            spec.sample_idx_mapping,
            spec.sample_pos,
            spec.temperature,
            spec.seeds,
            self.count,
            self.words.data_ptr(),
            self.box.data_ptr(),
            self.boxes,
            tokens,
            tokens.stride(0),
            self.rank,
        )

    def _compile(self, spec):
        local = torch.empty(
            ROWS * STEPS, SHARD, dtype=torch.bfloat16, device=self.device
        )
        kernel = _markov_one_kernel.warmup(
            *self._args(spec, local), grid=(CTAS,), **self.meta
        )
        resident = _resident_ctas(kernel, self.device)
        fits = torch.tensor(
            int(resident >= CTAS), dtype=torch.int32, device=self.device
        )
        dist.all_reduce(fits, op=dist.ReduceOp.MIN, group=self.group)
        if not fits.item():
            raise RuntimeError(
                f"K31_DRF_MARKOV_ONE: {CTAS} programs do not fit a GPU of the TP group "
                f"at once ({resident} here)"
            )
        self.kernel = kernel
        logger.info(
            "K31_DRF_MARKOV_ONE: %d programs resident, %s registers, %s spills",
            resident,
            getattr(kernel, "n_regs", None),
            getattr(kernel, "n_spills", None),
        )

    def run(self, spec, sharded, num_reqs, head_hidden) -> bool:
        """The draft steps of a full batch in the served graph's capture, or False:
        eager steps and other batch sizes take `ShardedMarkov.run`."""
        if num_reqs != ROWS:
            return False
        if not torch.cuda.is_current_stream_capturing():
            if self.kernel is None:
                self._compile(spec)
            return False
        # Only the peer verification reads the split cache; its owner object
        # exists while the served draft graph is captured.
        owner = getattr(self.writer, "owner", None)
        if owner is None or not owner.capturing:
            return False
        # One query per draft token: a full batch samples every row in order.
        local = sharded.local_logits(self.model, head_hidden[: ROWS * STEPS])
        if (
            self.kernel is None
            or local.shape != (ROWS * STEPS, SHARD)
            or local.dtype != torch.bfloat16
            or not local.is_contiguous()
            or spec.draft_logits.values is not self.writer.values
        ):
            raise RuntimeError("K31_DRF_MARKOV_ONE: unexpected draft graph")
        _markov_one_kernel[(CTAS,)](*self._args(spec, local), **self.meta)
        logger.info("K31_DRF_MARKOV_ONE: captured %d rows, %d steps", ROWS, STEPS)
        return True


def prepare(spec, model) -> None:
    """Build the state before the KV cache is sized (collective over the TP group);
    raises for a deployment it does not serve."""
    writer = getattr(spec, "_markov_publisher", None)
    head = getattr(model.model, "markov_head", None)
    problem = None
    if writer is None or writer.k != STEPS or len(writer.values) != ROWS:
        problem = (
            "the TP8 hybrid decode with 16 seats, 7 draft tokens and multicast memory"
        )
    elif spec.use_fp64_gumbel or why_not(spec, model, ROWS) is not None:
        problem = f"plain FP32 sampling ({why_not(spec, model, ROWS)})"
    elif head.markov_w1.weight.shape != (VOCAB, 512) or (
        head.markov_w2.weight.shape != (VOCAB, 512)
    ):
        problem = "full Markov weights of rank 512"
    elif spec.num_query_per_req != STEPS:
        problem = "one query per draft token"
    if problem is not None:
        raise ValueError(f"K31_DRF_MARKOV_ONE needs {problem}")
    spec._markov_one = model._markov_one = MarkovOne(spec, model, writer)
