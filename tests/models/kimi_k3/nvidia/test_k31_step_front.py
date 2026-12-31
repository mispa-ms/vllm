# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Work between two target forwards of the Kimi K3.1 hybrid TP8 decode.

The Triton kernels run here as Python, one thread per program, on a small torch
stand-in for `triton.language`: it checks their addresses, waits and arithmetic, not
their compilation.
"""

import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.triton_utils import HAS_TRITON

SWITCHES = (
    "K31_HYB_EMB_REPL",
    "K31_HYB_SPEC_GLUE",
    "K31_HYB_SPEC_FUSED",
    "K31_DRF_MARKOV_ONE",
)
needs_plain_kernels = pytest.mark.skipif(
    HAS_TRITON, reason="the kernels are plain functions only without Triton"
)


@pytest.mark.parametrize("name", SWITCHES)
def test_switches_default_off(monkeypatch, name):
    monkeypatch.delenv(name, raising=False)
    assert getattr(envs, name) is False
    monkeypatch.setenv(name, "1")
    assert getattr(envs, name) is True


class Value(torch.Tensor):
    def to(self, dtype, bitcast=False):
        if isinstance(dtype, PointerTo):
            return Pointer(None, self, dtype.dtype)
        return self.view(dtype) if bitcast else super().to(dtype)


def value(x, dtype=None):
    return torch.as_tensor(x, dtype=dtype).as_subclass(Value)


class PointerTo(NS):
    pass


class Pointer:
    """Elements of `data` at `at`, or typed addresses when `data` is None."""

    def __init__(self, data, at=0, dtype=None):
        self.data, self.at, self.dtype = data, at, dtype

    def __add__(self, n):
        scale = 1 if self.data is not None else self.dtype.itemsize
        return Pointer(self.data, self.at + n * scale, self.dtype)

    def __sub__(self, n):
        return self + -n


class Language:
    """The operations of `triton.language` that the kernels under test use."""

    int32, int64 = torch.int32, torch.int64
    float32, bfloat16 = torch.float32, torch.bfloat16

    def __init__(self, *memory):
        self.memory = memory  # tensors reachable by address
        self.here = threading.local()
        self.turn = threading.Lock()  # held by the program that runs

    def program_id(self, axis):
        return self.here.pid[axis]

    def num_programs(self, axis):
        return self.here.grid[axis]

    def pointer_type(self, dtype):
        return PointerTo(dtype=dtype)

    def arange(self, a, b):
        return value(torch.arange(a, b, dtype=torch.int32))

    def zeros(self, shape, dtype):
        return value(torch.zeros(shape, dtype=dtype))

    def where(self, c, a, b):
        return value(torch.where(torch.as_tensor(c), a, b))

    def minimum(self, a, b):
        return min(a, b)

    def maximum(self, a, b):
        return value(torch.clamp(b, min=a))

    def log(self, x):
        return torch.log(x)

    def trans(self, x):
        return x.t()

    def dot(self, a, b):
        return a.to(torch.float32) @ b.to(torch.float32)

    def reshape(self, x, shape):
        return x.reshape(shape)

    def broadcast_to(self, x, shape):
        return x.broadcast_to(shape)

    def static_range(self, n):
        return range(n)

    def max(self, x, axis, return_indices=False, return_indices_tie_break_left=True):
        top = x.amax(axis)
        if not return_indices:
            return top
        return top, value(np.argmax(x.numpy(), axis=axis)).to(torch.int32)

    def _cells(self, at):
        # (tensor, index) of the 8-byte or 4-byte cells at the addresses.
        at = torch.as_tensor(at).reshape(-1)
        for t in self.memory:
            first, size = t.data_ptr(), t.element_size()
            hit = (at >= first) & (at < first + t.numel() * size)
            if hit.any():
                yield hit, t.view(-1), (at[hit] - first) // size

    def load(self, p, mask=None, other=0, eviction_policy=None):
        if p.data is None:
            out = torch.empty(p.at.shape, dtype=p.dtype)
            hits = torch.zeros(out.numel(), dtype=torch.bool)
            for hit, t, i in self._cells(p.at):
                hits |= hit
                out.view(-1)[hit] = t[i].view(p.dtype)
            live = torch.ones_like(out, dtype=torch.bool) if mask is None else mask
            assert hits[live.broadcast_to(out.shape).reshape(-1)].all()
        else:
            at = torch.as_tensor(p.at, dtype=torch.int64)
            if mask is not None:
                mask = torch.as_tensor(mask).as_subclass(torch.Tensor)
                at, mask = torch.broadcast_tensors(at, mask)
                at = torch.where(mask, at, 0)
            out = p.data[at.as_subclass(torch.Tensor)]
        if mask is not None:
            out = torch.where(mask, out, torch.tensor(other, dtype=out.dtype))
        return value(out)

    def store(self, p, x, mask=None):
        at = torch.as_tensor(p.at, dtype=torch.int64)
        x = torch.as_tensor(x).to(p.data.dtype)
        live = torch.as_tensor(True if mask is None else mask)
        at, x, live = torch.broadcast_tensors(at, x, live)
        live = live.as_subclass(torch.Tensor)
        p.data[at.as_subclass(torch.Tensor)[live]] = x.as_subclass(torch.Tensor)[live]

    def inline_asm_elementwise(self, asm, constraints, args, **_):
        if "add.rn.f32" in asm:
            return args[0] + args[1]
        if "st.relaxed" in asm:
            addr, word, ok = args
            for a, w in zip(addr[ok != 0].tolist(), word[ok != 0].tolist()):
                ((_, t, i),) = self._cells(a)
                t[i] = w
            return word
        self.turn.release()  # a poll: let the others run
        time.sleep(1e-3)
        self.turn.acquire()
        out = torch.zeros(args[0].numel(), dtype=torch.int64)
        for hit, t, i in self._cells(args[0]):
            out[hit] = t[i]
        return value(out)

    def run(self, launches):
        """Run every program of the (kernel, grid, args, kwargs) launches at once."""
        errors = []

        def program(kernel, grid, pid, args, kwargs):
            self.here.grid, self.here.pid = grid, pid
            args = [
                Pointer(a.view(-1)) if isinstance(a, torch.Tensor) else a for a in args
            ]
            try:
                with self.turn:
                    kernel(*args, **kwargs)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=program, args=(k, g, pid, a, kw), daemon=True)
            for k, g, a, kw in launches
            for pid in np.ndindex(*g)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        assert not errors, errors[0]
        assert not any(t.is_alive() for t in threads), "a program never finished"


@needs_plain_kernels
def test_markov_steps_match_the_sequential_sampling(monkeypatch):
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import (
        markov,
        markov_one,
    )

    tp, k, rows, tile, ctas, rank_ = 8, 7, 16, 64, 16, 32
    shard, lent = tile * ctas, tile * 4
    vocab = tp * shard
    torch.manual_seed(0)

    def rand(*shape):
        return torch.randn(shape).to(torch.bfloat16)

    # Coarse values, so that equal keys occur and the first one has to win.
    w1, w2 = rand(vocab, rank_).round(), rand(vocab, rank_).round() / 8
    slots = torch.randperm(rows)
    slots[-2:] = -1  # padded rows
    idx_map = slots.repeat_interleave(k)
    temp = torch.ones(rows)
    temp[slots[3]] = 0.0
    seeds = torch.randint(0, 2**31, (rows,))
    pos = torch.randint(5, 9000, (rows * k,))
    ids = torch.randint(0, vocab, (rows * k,), dtype=torch.int32)
    anchor = torch.arange(rows) * k

    def noise_arg(seed, pos, v):
        x = (seed % 9973) * 31 + (pos % 9973) * 17 + (v.to(torch.int64) + 7) * 7919
        return (x % 97 + 1).to(torch.float32) / 98

    tables = [torch.empty(vocab, shard, dtype=torch.bfloat16) for _ in range(tp)]
    caches = [torch.zeros(rows, k, vocab, dtype=torch.bfloat16) for _ in range(tp)]
    words = [torch.zeros(2 * k * rows * 64, dtype=torch.int64) for _ in range(tp)]
    boxes = [torch.zeros(2 * k * rows * tp, dtype=torch.int64) for _ in range(tp)]
    ptrs = torch.tensor([b.data_ptr() for b in boxes])
    counts = [torch.full((ctas,), 8190, dtype=torch.int64) for _ in range(tp)]
    tokens = [torch.full((rows, k + 1), -1) for _ in range(tp)]
    tl = Language(*words, *boxes)
    for module in (markov, markov_one):
        monkeypatch.setattr(module, "tl", tl)
    monkeypatch.setattr(markov_one, "_gumbel_log_arg32", noise_arg)
    monkeypatch.setattr(markov_one, "spec_step_seed", lambda s, step: s ^ step)
    for r in range(tp):
        part = w2[r * shard : (r + 1) * shard]
        tables[r][:] = (w1.float() @ part.float().t()).to(torch.bfloat16)
        table = torch.zeros_like(tables[r])
        pids = [(0, 0), (vocab // 16 - 1, ctas - 1), (r, 3)]
        for tl.here.pid in pids:
            args = (Pointer(t.reshape(-1)) for t in (w1, part, table))
            markov_one._bias_table_kernel(*args, RANK=rank_, SHARD=shard)
        for y, x in pids:
            at = slice(16 * y, 16 * y + 16), slice(tile * x, tile * x + tile)
            assert torch.equal(table[at], tables[r][at])
            table[at] = 0
        assert not table.any()

    # Both banks, across the wrap of the tags.
    for _ in range(2):
        base = rand(rows * k, vocab).round()
        want, prev = [], ids[anchor].to(torch.int64)
        full = torch.empty(rows, k, vocab, dtype=torch.bfloat16)
        t = torch.where(slots >= 0, temp[slots], 0.0)[:, None]
        seed = torch.where(slots >= 0, seeds[slots], 0)[:, None]
        for step in range(k):
            bias = (w1[prev].float() @ w2.float().t()).to(torch.bfloat16)
            logits = (base[step::k].float() + bias.float()).to(torch.bfloat16)
            full[:, step] = logits
            arg = noise_arg(
                seed ^ step,
                pos[step::k, None] - 1 + markov_one._DRAFT_NOISE_SALT,
                torch.arange(vocab)[None],
            )
            key = torch.where(
                t != 0, logits.float() / torch.where(t != 0, t, 1.0) - arg.log(),
                logits.float(),
            )  # fmt: skip
            prev = torch.from_numpy(np.argmax(key.numpy(), axis=1))
            want.append(prev)
        for c in caches:
            c.zero_()
        tl.run(
            [
                (
                    markov_one._markov_one_kernel,
                    (ctas,),
                    (
                        ids, anchor, tables[r],
                        base[:, r * shard : (r + 1) * shard].contiguous(),
                        caches[r], caches[r ^ 1], idx_map, pos, temp, seeds,
                        counts[r], words[r].data_ptr(), boxes[r].data_ptr(), ptrs,
                        tokens[r], k + 1, r,
                    ),
                    dict(
                        ODD=bool(r % 2), K=k, ROWS=rows, VOCAB=vocab, SHARD=shard,
                        TILE=tile, LENT=lent, CTAS=ctas, PITCH=64,
                        SALT=markov_one._DRAFT_NOISE_SALT,
                    ),
                )
                for r in range(tp)
            ]
        )  # fmt: skip
        live = slots >= 0
        for r in range(tp):
            assert torch.equal(tokens[r][:, :k], torch.stack(want, 1))
            # Each rank has exactly the columns that its verification reads.
            split = (r & ~1) * shard + shard + lent
            own = slice(split, split + shard - lent)
            if r % 2 == 0:
                own = slice(r * shard, split)
            expect = torch.zeros_like(caches[r])
            expect[slots[live], :, own] = full[live][:, :, own]
            assert torch.equal(caches[r], expect)
            assert (tokens[r][:, k] == -1).all()


@needs_plain_kernels
@pytest.mark.parametrize("odd", [False, True])
def test_staged_head_matches_the_pair_copy(monkeypatch, odd):
    from vllm.v1.worker.gpu.spec_decode.k31_peer import pair, replay

    n, k, cap = 2, 7, 16
    r = n * (k + 1)
    tl = Language()
    for module in (pair, replay):
        monkeypatch.setattr(module, "tl", tl)
    head = torch.randint(-(2**31), 2**31 - 1, (r, 10240), dtype=torch.int32)
    head[::3, ::5] = -(2**31)
    a, b = (torch.zeros(2, r * 12288, dtype=torch.int32) for _ in range(2))
    for pid in range(r * 40):
        tl.here.pid = (pid,)
        pair._pair(Pointer(head.view(-1)), Pointer(a[0]), Pointer(a[1]), ODD=odd)
    ids, idx = torch.arange(r, dtype=torch.int32), torch.arange(n)
    pos, seed, rates = torch.arange(r), torch.arange(cap) * 3, torch.rand(k)
    src = (head, ids, pos, idx, seed, rates)
    out = [torch.zeros_like(t) for t in src[1:]]
    tl.here.grid = (1 + 5 * r,)
    for pid in range(1 + 5 * r):
        tl.here.pid = (pid,)
        replay._stage_verify_inputs(
            *(Pointer(t.view(-1)) for t in (*src, b[0], *out)),
            CAPACITY=cap, REQS=16, STEPS=k + 1, remote=Pointer(b[1]), ODD=odd,
        )  # fmt: skip
    assert torch.equal(a, b)
    assert all(torch.equal(x, y) for x, y in zip(out, src[1:]))


@needs_plain_kernels
def test_exchange_waits_for_every_rank(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.k31_peer import verifier_cuda as v

    r, tp = 16, 8
    packets = [torch.randint(0, 9999, (r, 17), dtype=torch.int32) for _ in range(tp)]
    sent = [torch.zeros_like(p) for p in packets]
    flags = [torch.zeros(tp, dtype=torch.int64) for _ in range(tp)]
    tl = Language(*sent, *flags)
    monkeypatch.setattr(v, "tl", tl)
    ids = torch.randint(0, 163840, (r,), dtype=torch.int32)
    peers = torch.tensor([p.data_ptr() for p in sent])
    boxes = torch.tensor([f.data_ptr() for f in flags])
    grid = -(-5 * r * 20 // 256)
    want = torch.zeros(5 * r * 20, dtype=torch.int32), torch.zeros(2, r)
    got = [tuple(torch.zeros_like(t) for t in want) for _ in range(tp)]
    epochs = [torch.zeros(1, dtype=torch.int64) for _ in range(tp)]

    def rank(q):
        sent[q].copy_(packets[q])
        epochs[q] += 1
        tl.run([
            (
                v._meet_unpack,
                (grid + 1,),
                (
                    flags[q].data_ptr(), boxes, epochs[q], q, peers, got[q][0], ids,
                    got[q][1], r,
                ),
                dict(FIELDS=5, UNIT=1, PITCH=17, FIX_ARGMAX=True, ROWS=128),
            )
        ])  # fmt: skip

    for call in range(1, 3):
        for p in packets:
            p += call
        before = [out[0].clone() for out in got]
        ranks = [threading.Thread(target=rank, args=(q,)) for q in range(tp)]
        for t in ranks[1:]:
            t.start()
        while any(int(f[1:].min()) < call for f in flags):
            time.sleep(1e-3)
        # Seven ranks are waiting and nobody has read a packet.
        assert all(torch.equal(a, out[0]) for a, out in zip(before, got))
        ranks[0].start()
        for t in ranks:
            t.join()
        tl.run([(v._unpack, (grid,), (peers, want[0], r),
                 dict(FIELDS=5, UNIT=1, PITCH=17, FIX_ARGMAX=True))])  # fmt: skip
        tl.run([(v._select, (1,), (peers, ids, want[1], r), dict(ROWS=128))])
        for out in got:
            assert torch.equal(out[0], want[0]) and torch.equal(out[1], want[1])


def test_one_launch_needs_its_deployment():
    from vllm.models.kimi_k3.nvidia.specialized_decode.drafter import markov_one

    for writer in (None, NS(k=5, values=range(16)), NS(k=7, values=range(32))):
        with pytest.raises(ValueError, match="16 seats, 7 draft tokens"):
            markov_one.prepare(NS(_markov_publisher=writer), NS(model=NS()))


def test_verification_switches_fail_without_the_peer_path(monkeypatch):
    from vllm.v1.worker.gpu.spec_decode.k31_peer import adapter

    runner = NS(speculator=NS(), _k31_peer_verifier=None)
    monkeypatch.setattr(adapter, "_prepare", lambda r: None)
    for name in ("K31_HYB_SPEC_FUSED", "K31_DRF_MARKOV_ONE"):
        with monkeypatch.context() as m:
            m.setenv(name, "1")
            with pytest.raises(ValueError, match=name):
                adapter.prepare(runner)
    adapter.prepare(runner)


@pytest.mark.parametrize("depth", (2, 3))
def test_fused_verification_keeps_two_results(monkeypatch, depth):
    from vllm.v1.worker.gpu.spec_decode.k31_peer import adapter

    config = NS(async_scheduling_depth=depth)
    runner = NS(speculator=NS(), _k31_peer_verifier=(), scheduler_config=config)
    monkeypatch.setattr(adapter, "_prepare", lambda r: None)
    monkeypatch.setenv("K31_HYB_SPEC_FUSED", "1")
    if depth == 2:
        adapter.prepare(runner)
    else:
        with pytest.raises(ValueError, match="depth of 2"):
            adapter.prepare(runner)


def test_two_graphs_keep_the_previous_outputs():
    from vllm.v1.worker.gpu.spec_decode.k31_peer.replay import VerifyGraph

    graph = VerifyGraph.__new__(VerifyGraph)
    graph.fused, graph.mode = True, "standard"
    graph.verifier = NS(pair=lambda head: None)
    graph.head = torch.zeros(8, 2, dtype=torch.bfloat16)
    graph.ids = torch.zeros(8, dtype=torch.int32)
    graph.pos, graph.idx = torch.zeros(8, dtype=torch.int64), torch.zeros(1)
    graph.seed, graph.rates = torch.zeros(16), torch.ones(7)

    def pair():
        out = torch.zeros(8, dtype=torch.int32), torch.zeros(1)
        return NS(replay=lambda: out[0].copy_(graph.ids)), out

    (graph.graph, graph.outputs), graph.spare = pair(), pair()
    ids, seen = graph.ids.clone(), []
    for step in range(4):
        ids.fill_(step)
        args = graph.head, ids, graph.pos, graph.idx, graph.seed, None
        seen.append(graph.run(*args)[0])
        for back in range(min(2, len(seen))):
            assert (seen[-1 - back] == step - back).all()
