# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The batch rows that the align postprocess launches in a step (K31_HP_BR): the
RecoverSSM build marks the rows near a mamba block boundary, and every row whose
running state must be saved at a boundary is one of them."""

import random
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest
import torch

from vllm.models.kimi_k3.nvidia.model_state import KimiK3ModelState
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm import state as recoverssm
from vllm.models.kimi_k3.nvidia.specialized_decode.recoverssm.state import (
    _build_deferred,
    _dense_near_mask,
    _row_span,
)
from vllm.v1.kv_cache_interface import MambaSpec


def test_row_span():
    assert _row_span(None) is None
    assert _row_span([]) == _row_span([False, False]) == (0, 0)
    assert _row_span([False, True, False, True, False]) == (1, 4)
    assert _row_span([True]) == (0, 1)


def _needs_copy(computed, accepted, block):
    """`postprocess_mamba_fused_kernel` with the post-step computed count."""
    new = computed + accepted
    return new // block * block >= new - accepted + 1


def _builder(num_spec, block, groups, rows):
    return SimpleNamespace(
        num_spec=num_spec,
        recoverssm_pending=torch.zeros(rows, dtype=torch.int32),
        recoverssm_record_rows=torch.zeros(rows, dtype=torch.int32),
        recoverssm_request_slots=torch.arange(rows, dtype=torch.int32),
        kv_cache_spec=MambaSpec(block_size=block, shapes=((1,),), dtypes=(torch.half,)),
        vllm_config=SimpleNamespace(
            cache_config=SimpleNamespace(enable_prefix_caching=True),
            parallel_config=SimpleNamespace(
                enable_expert_parallel=True,
                data_parallel_size=groups,
                tensor_parallel_size=8,
                decode_context_parallel_size=8,
                pipeline_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
        ),
    )


# (K, DP groups, rows); six groups with up to 16 rows take the dense mask.
@pytest.mark.parametrize(
    ("num_spec", "groups", "rows"),
    [(7, 4, 16), (5, 4, 32), (5, 6, 32), (7, 7, 16), (5, 6, 16), (7, 6, 16)],
)
@pytest.mark.parametrize("block", [1280, 1408])
def test_rows_with_a_boundary_copy_are_in_the_span(
    num_spec, groups, rows, block, monkeypatch
):
    monkeypatch.setattr(recoverssm, "_join_step_peers", lambda *_: None)
    window = num_spec + 1
    builder = _builder(num_spec, block, groups, rows)
    rng = random.Random(num_spec * block + groups + rows)
    single = several = 0
    for trial in range(300):
        # Most rows are far from a boundary; the others end the step around one.
        near = {rng.randrange(rows) for _ in range(trial % 4)}
        accepted = [
            rng.choice((1, window, rng.randint(1, window))) for _ in range(rows)
        ]
        computed = [
            rng.randrange(1, 6) * block
            + (rng.randint(-window - 1, 1) if i in near else rng.randint(100, 1000))
            for i in range(rows)
        ]
        # The host has not seen the rejections of up to two steps in flight.
        late = [
            rng.choice((0, 2 * num_spec, rng.randint(0, 2 * num_spec))) for _ in near
        ]
        upper = torch.tensor([c + window for c in computed])
        upper[list(near)] += torch.tensor(late, dtype=torch.int64)
        metadata = SimpleNamespace(
            num_reqs=rows,
            query_start_loc_cpu=torch.arange(0, window * rows + 1, window),
            is_prefilling=torch.zeros(rows, dtype=torch.bool),
            seq_lens_cpu_upper_bound=upper,
        )
        drafts = torch.full((rows,), num_spec)
        dense = _dense_near_mask(
            builder, metadata, rows, rows, None, drafts, upper, block, None
        )
        assert (dense is None) == (groups != 6 or rows > 16)
        deferred = _build_deferred(
            builder,
            metadata,
            SimpleNamespace(),
            rows,
            None,
            drafts,
            torch.arange(rows, dtype=torch.int32),
        )
        first, last = deferred.boundary_rows
        copies = [
            i for i in range(rows) if _needs_copy(computed[i], accepted[i], block)
        ]
        assert set(copies) <= near
        assert all(first <= i < last for i in copies)
        assert (deferred.eager is None) == (first == last)
        if deferred.eager is not None:
            assert all(deferred.eager[i] for i in copies)
        single += len(copies) == 1
        several += len(copies) > 1
    assert single > 20 and several > 10


def _metadata(rows, *, num_reqs=4, request_indices=None):
    return SimpleNamespace(
        num_spec_decodes=num_reqs,
        recoverssm_commit=SimpleNamespace(request_indices=request_indices),
        recoverssm_context=SimpleNamespace(
            deferred=SimpleNamespace(boundary_rows=rows)
        ),
    )


@pytest.mark.parametrize(
    ("step", "expected"),
    [
        ([_metadata((0, 0)), _metadata((0, 0))], (0, 0)),
        ([_metadata((1, 2)), _metadata((0, 0)), _metadata((2, 4))], (1, 4)),
        ([_metadata((1, 2)), _metadata(None)], None),
        ([_metadata((1, 2), num_reqs=3)], None),  # a row outside the speculative ones
        ([_metadata((1, 2), request_indices=torch.tensor([0]))], None),
        ([], None),
        (None, None),
    ],
)
def test_step_boundary_rows(step, expected):
    state = object.__new__(KimiK3ModelState)
    state.recoverssm = SimpleNamespace(_step=step)
    rows = state._step_boundary_rows(torch.arange(4), torch.ones(4))
    assert rows == expected
    state._boundary_rows = rows
    assert state._align_rows() == ({} if expected is None else {"rows": expected})


@pytest.mark.parametrize("forked", [False, True])
def test_owner_join_stays_on_the_main_stream(forked):
    """K31_STEP_PREP_OVERLAP: the owner's collective never runs beside the drafter."""
    pytest.importorskip("cuda")
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import mla_owner

    calls = Mock()
    main, side = calls.main, calls.side
    owner = object.__new__(mla_owner.MlaOwner)
    owner.main = main if forked else None
    owner.ahead, owner.flag, owner.group = "ahead", "flag", "group"
    owner.free, owner.retired = [[]], [(0, [3, 4])]
    calls.stream.side_effect = lambda _: nullcontext()
    with (
        patch.object(
            torch.cuda, "current_stream", return_value=side if forked else main
        ),
        patch.object(torch.cuda, "stream", calls.stream),
        patch.object(mla_owner.dist, "all_reduce", calls.all_reduce),
    ):
        owner.join()
    reduce = [call.stream(main), call.all_reduce("flag", group="group")]
    expected = [call.main.wait_stream("ahead"), *reduce]
    if forked:
        expected.insert(1, call.main.wait_stream(side))
        expected.append(call.side.wait_stream(main))
    assert calls.mock_calls == expected
    assert owner.free == [[3, 4]] and not owner.retired
