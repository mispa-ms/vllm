# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DEP GenPhase stage kernel over an EPLB slot map with redundant experts."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

EXPERTS, TOPK, LATENT, CAP = 896, 16, 3584, 96


def _state(slots, unpadded):
    """The EPLB state of a layer whose replicas cover all `slots` physical slots."""
    from vllm.distributed.eplb.eplb_state import compute_logical_maps

    extra = torch.randint(0, 5, (slots - EXPERTS,))  # some experts get many replicas
    order = torch.cat([torch.arange(EXPERTS), extra])[torch.randperm(slots)]
    slot_map, replicas = compute_logical_maps(order, EXPERTS)
    slot_map = torch.nn.functional.pad(
        slot_map, (0, slots - EXPERTS + 1 - slot_map.shape[1]), value=-1
    )
    return SimpleNamespace(
        logical_to_physical_map=slot_map.cuda(),
        logical_replica_count=replicas.cuda(),
        expert_load_view=torch.zeros(slots, dtype=torch.int32, device="cuda"),
        should_record_tensor=torch.ones((), dtype=torch.bool, device="cuda"),
        num_unpadded_tokens_tensors=[
            torch.tensor(unpadded, dtype=torch.int32, device="cuda")
        ],
    )


def _stage(rows, state, logits, bias, latent, real, packed=False):
    from cuda.bindings import driver as cuda

    from vllm.k31_genphase import dep_nvfp4_stage as s

    stride = 1 if state is None else state.logical_to_physical_map.shape[1]
    ids = torch.full((CAP, TOPK), -7, dtype=torch.int64, device="cuda")
    weights = torch.empty(CAP, TOPK, device="cuda")
    codes = torch.zeros(CAP, LATENT // 2, dtype=torch.uint8, device="cuda")
    scales = torch.zeros(CAP, LATENT // 16, dtype=torch.uint8, device="cuda")
    i32, i64 = s.Int32, s.Int64
    kernel = s._compiled_stage(
        LATENT,
        s._QUANT_ROWS,
        True,
        s.Int64,
        eplb=state is not None,
        map_stride=stride,
        packed=packed,
    )
    kernel(
        i32(rows),
        i32(CAP),
        i32(scales.stride(0)),
        i64(logits.data_ptr()),
        i64(bias.data_ptr()),
        s.make_ptr(s.Int64, ids.data_ptr(), s.cute.AddressSpace.gmem, assumed_align=16),
        i64(weights.data_ptr()),
        i64(0x3FF0000000000000),
        i64(latent.data_ptr()),
        i64(codes.data_ptr()),
        i64(scales.data_ptr()),
        i64(real.data_ptr()),
        *(s.eplb_replica_pointers(state) if state is not None else [i64(0)] * 5),
        i32(0),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.accelerator.synchronize()
    return ids, weights, codes, scales


@pytest.mark.parametrize("slots", [None, 920])
@pytest.mark.parametrize("rows,real", [(24, 24), (66, 61), (96, 96)])
def test_packed_front_output_matches_the_split_one(rows, real, slots):
    pytest.importorskip("cutlass")
    torch.manual_seed(rows)
    both = torch.randn(rows, EXPERTS + LATENT, device="cuda")
    both[:, EXPERTS::7] *= 2.0 ** torch.randint(-30, 8, (rows, 1), device="cuda")
    bias = torch.randn(EXPERTS, device="cuda") / 8
    real = torch.tensor([real], dtype=torch.int32, device="cuda")
    logits, latent = both.split([EXPERTS, LATENT], 1)
    dense = logits.contiguous(), bias, latent.to(torch.bfloat16)
    n = int(real)
    state = _state(slots, n) if slots else None
    split = _stage(rows, state, *dense, real)
    packed = _stage(rows, state, logits, bias, latent, real, packed=True)
    assert all(torch.equal(a[:n], b[:n]) for a, b in zip(split, packed))
    assert (packed[0][n:] == -1).all() and packed[2][:n].any()


def test_layouts_take_the_default_redundancy():
    from vllm.config.parallel import get_min_num_redundant_experts
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime.dep_genphase import (
        LAYOUTS,
    )

    for ranks, local in LAYOUTS.items():
        redundant = get_min_num_redundant_experts(EXPERTS, ranks)
        assert ranks * local == EXPERTS + redundant


@pytest.mark.parametrize("slots", [896, 912, 920, 924])
@pytest.mark.parametrize("rows,real", [(24, 24), (66, 61), (96, 96)])
def test_replicas_match_the_stock_map(slots, rows, real):
    pytest.importorskip("cutlass")
    from vllm.model_executor.layers.fused_moe.router.base_router import (
        eplb_map_to_physical_and_record,
    )

    torch.manual_seed(slots + rows)
    logits = torch.randn(rows, EXPERTS, device="cuda")
    bias = torch.zeros(EXPERTS, device="cuda")
    bias[:5] = 1.0  # every row picks the replicated experts
    latent = torch.randn(rows, LATENT, device="cuda", dtype=torch.bfloat16)
    real = torch.tensor([real], dtype=torch.int32, device="cuda")
    state = _state(slots, int(real))
    logical = _stage(rows, None, logits, bias, latent, real)
    mapped = _stage(rows, state, logits, bias, latent, real)
    assert all(torch.equal(a, b) for a, b in zip(logical[1:], mapped[1:]))
    n = int(real)
    assert (mapped[0][n:] == -1).all() and (logical[0][:n, :5] < 5).any()

    load = torch.zeros_like(state.expert_load_view)
    stock = eplb_map_to_physical_and_record(
        topk_ids=logical[0][:n],
        expert_load_view=load,
        logical_to_physical_map=state.logical_to_physical_map,
        logical_replica_count=state.logical_replica_count,
        record_enabled=state.should_record_tensor,
        num_unpadded_tokens=state.num_unpadded_tokens_tensors[0],
    )
    assert torch.equal(mapped[0][:n], stock)
    assert torch.equal(state.expert_load_view, load) and load.sum() == n * TOPK
    if slots > EXPERTS:  # an expert's rows go to more than one of its slots
        used = mapped[0][:n][logical[0][:n] < 5].unique()
        assert used.numel() > 5
