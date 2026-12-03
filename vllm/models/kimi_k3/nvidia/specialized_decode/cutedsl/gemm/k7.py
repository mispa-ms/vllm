# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K7: the DEP decode step's dense GEMMs at decode row counts (swap-AB: the weight is
the MMA-M operand, all of the step's rows one MMA-N tile, split-K over a cluster of up
to 8 CTAs), and the per-shape engine tables that route them.

BF16 (`k7_bf.K7SplitKGemm`): a `PreparedProjection` prepared while the DEP decode step
builds its layers (inside `dep_gemms()`) looks up its weight shape and each row count
in `BF_TABLE` and runs that engine instead of its own split-K tactic. Every engine
accumulates in FP32 and rounds once; only the split-K summation order differs.

`VLLM_KIMI_K3_DEP_SPLITK_GEMMS=0` leaves every table unused.
"""

import contextlib
from functools import cache

import torch

import vllm.envs as envs

_DEP_SCOPE = False


@contextlib.contextmanager
def dep_gemms():
    """The scope of the DEP decode build: GEMMs prepared inside it take this
    module's engine tables (unless VLLM_KIMI_K3_DEP_SPLITK_GEMMS=0)."""
    global _DEP_SCOPE
    prev, _DEP_SCOPE = _DEP_SCOPE, envs.VLLM_KIMI_K3_DEP_SPLITK_GEMMS
    try:
        yield
    finally:
        _DEP_SCOPE = prev


# ------------------------------------------------------ BF16 (k7_bf.K7SplitKGemm)


@cache
def compile_bf(tactic, output_dtype, arch):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    from .k7_bf import K7SplitKGemm

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32 if output_dtype == torch.float32 else cutlass.BFloat16)
    kernel = K7SplitKGemm(tactic=tactic)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


def bf_tactic(m, split):
    """The K7 tactic of `m` rows (128-row weight tiles, K tile 64): one token tile
    covers every row."""
    from .k7_bf import K7Tactic, k7_stages

    # tcgen05 kind::f16 at M 128: N % 16; subtiles of 32 columns above 32 rows
    mma_n = min(-(-m // 16) * 16 if m <= 32 else -(-m // 32) * 32, 256)
    return K7Tactic(128, mma_n, split, k7_stages(128, mma_n, split, 64), 64)


# BF16 engine per (N, K) weight shape: [(max rows, engine, split), ...]; the first
# entry whose max rows covers the row count applies, rows past the last entry keep
# the caller's kernel. Engines: "k7" (K7SplitKGemm, 128-row weight tiles, K tile 64,
# that split), "cublas" (torch.mm; BF16 output only) and "stock" (the caller's
# kernel). Picked from cold-weight timings of every engine on one GB300 GPU at the
# DEP decode row counts (an engine replaces the caller's kernel when it is at least
# 5% faster). Shapes at TP1: the DSA input projection (14560 x 7168), q_b
# (18432 x 1536), the indexer query projection (4096 x 1536), o_proj (7168 x 12288),
# the MoE router (896 x 7168, FP32 output) and latent down projection (3584 x 7168).
BF_TABLE: dict = {
    (896, 7168): [(24, "stock", 0), (48, "k7", 4), (78, "k7", 6), (120, "k7", 8)],
    (3584, 7168): [(6, "stock", 0), (12, "k7", 4), (24, "stock", 0), (192, "k7", 4),
                   (318, "stock", 0)],
    (4096, 1536): [(6, "stock", 0), (24, "k7", 3), (48, "k7", 2), (384, "cublas", 0)],
    (7168, 12288): [(78, "k7", 2), (120, "stock", 0), (192, "k7", 2),
                    (318, "stock", 0)],
    (14560, 7168): [(192, "k7", 1), (318, "stock", 0)],
    (18432, 1536): [(78, "k7", 1), (120, "stock", 0), (318, "cublas", 0)],
}  # fmt: skip


def bf_entry(n, k, rows):
    """The non-stock BF_TABLE entry of an [N, K] weight at `rows`, else None (also
    outside the DEP decode build)."""
    if not _DEP_SCOPE:
        return None
    plan = BF_TABLE.get((n, k))
    if not plan:
        return None
    hit = next((e for e in plan if rows <= e[0]), None)
    return None if hit is None or hit[1] == "stock" else hit


def bf_policy(n, k, rows):
    """The K7 split-K tactic of an [N, K] BF16 weight at `rows`, else None."""
    hit = bf_entry(n, k, rows)
    if hit is None or hit[1] != "k7" or rows > 256:
        return None
    return bf_tactic(rows, hit[2])


def bf_vendor(weight, rows, output_dtype):
    """A cuBLAS `run(x, out)` for an [N, K] BF16 weight at `rows` when the table
    says so, else None."""
    n, k = weight.shape
    hit = bf_entry(n, k, rows)
    # torch.mm: CUDA-graph safe; BF16 output only
    if hit is None or hit[1] != "cublas" or output_dtype != torch.bfloat16:
        return None
    return lambda x, out: torch.mm(x, weight.t(), out=out)
