# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Just-in-time forming of the batch in front of a full pipeline
(VLLM_PP_LOOKAHEAD_MARGIN_MS)."""

from collections import deque
from concurrent.futures import Future
from functools import partial
from types import SimpleNamespace
from unittest import mock
from unittest.mock import MagicMock

import pytest

import vllm.v1.engine.core as engine_core
from vllm.v1.engine.core import EngineCore, PipelineLookahead

PP = 4
STAGE = 0.150
MARGIN = 0.040


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(engine_core, "time", clock)
    return clock


def warm(lookahead, clock, num_tokens=4096, n=PipelineLookahead.MIN_SAMPLES + 1):
    for _ in range(n):
        clock.now += STAGE
        lookahead.record_output(num_tokens, PP)


def make_config(pp_size):
    return SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size)
    )


@pytest.mark.parametrize(
    "margin,pp_size,queue_size,enabled",
    [
        (None, 4, 5, False),  # default
        ("40", 4, 5, True),
        ("0", 4, 5, True),
        ("40", 1, 2, False),  # no pipeline
        ("40", 4, 4, False),  # no async scheduling: no lookahead batch
        ("40", 4, 6, False),  # a deeper queue was asked for
    ],
)
def test_enabled(monkeypatch, margin, pp_size, queue_size, enabled):
    if margin is None:
        monkeypatch.delenv("VLLM_PP_LOOKAHEAD_MARGIN_MS", raising=False)
    else:
        monkeypatch.setenv("VLLM_PP_LOOKAHEAD_MARGIN_MS", margin)
    lookahead = PipelineLookahead.from_config(make_config(pp_size), queue_size)
    assert (lookahead is not None) == enabled
    if lookahead is not None and margin is not None:
        assert lookahead.margin_s == pytest.approx(float(margin) / 1e3)


def test_forms_batch_one_stage_after_last_output(clock):
    lookahead = PipelineLookahead(PP, MARGIN)
    assert lookahead.form_batch_at(4096) is None  # no estimate yet
    warm(lookahead, clock)
    assert lookahead.form_batch_at(4096) == pytest.approx(clock.now + STAGE - MARGIN)
    # Another size has its own estimate.
    assert lookahead.form_batch_at(1000) is None


def test_estimate_is_low_quantile(clock):
    """A few slow steps (another rank's larger batch) don't delay the batch."""
    lookahead = PipelineLookahead(PP, MARGIN)
    warm(lookahead, clock)
    for _ in range(PipelineLookahead.MIN_SAMPLES):
        clock.now += 2 * STAGE
        lookahead.record_output(4096, PP)
    assert lookahead.form_batch_at(4096) == pytest.approx(clock.now + STAGE - MARGIN)


def test_only_a_full_pipeline_gives_samples(clock):
    lookahead = PipelineLookahead(PP, MARGIN)
    for _ in range(100):
        clock.now += STAGE
        lookahead.record_output(4096, PP - 1)
    assert lookahead.form_batch_at(4096) is None
    # The interval that ends a drained period is not a stage time either.
    lookahead.record_output(4096, PP)
    assert not lookahead._samples
    warm(lookahead, clock)
    lookahead.record_output(4096, PP - 1)
    assert lookahead.form_batch_at(4096) is None


@pytest.mark.parametrize(
    "in_flight,deferred,held",
    [(PP, False, True), (PP - 1, False, False), (PP, True, False)],
)
def test_holds_only_the_lookahead_batch(clock, in_flight, deferred, held):
    core = MagicMock()
    core._handle_inputs_while_waiting.return_value = False
    core.deferred_step = object() if deferred else None
    core._pp_lookahead = PipelineLookahead(PP, MARGIN)
    warm(core._pp_lookahead, clock)
    futures = [Future() for _ in range(in_flight)]
    queue = deque(
        (f, SimpleNamespace(total_num_scheduled_tokens=4096), f) for f in futures
    )
    EngineCore._wait_for_first_stage(core, queue)
    if held:
        core._handle_inputs_while_waiting.assert_called_once_with(
            futures[-1],
            until=pytest.approx(clock.now + STAGE - MARGIN),
            stop_when=core.scheduler.can_start_kv_loads,
        )
        # Already late: form it right away.
        core._handle_inputs_while_waiting.reset_mock()
        clock.now += STAGE
        EngineCore._wait_for_first_stage(core, queue)
    core._handle_inputs_while_waiting.assert_not_called()


@pytest.mark.parametrize("room", [True, False])
def test_starts_kv_loads_during_the_hold(clock, room):
    """Loads start as soon as they can; those there is no room for wait for the
    batch instead of ending the hold again and again."""
    core = MagicMock()
    core.deferred_step = None
    core._pp_lookahead = PipelineLookahead(PP, MARGIN)
    warm(core._pp_lookahead, clock)
    until = pytest.approx(clock.now + STAGE - MARGIN)
    core._handle_inputs_while_waiting.side_effect = [True, False]
    core.scheduler.can_start_kv_loads.return_value = not room
    future = Future()
    out = SimpleNamespace(total_num_scheduled_tokens=4096)
    EngineCore._wait_for_first_stage(core, deque([(future, out, future)] * PP))
    core.scheduler.start_kv_loads.assert_called_once_with()
    stop_when = core.scheduler.can_start_kv_loads
    assert core._handle_inputs_while_waiting.call_args_list == [
        mock.call(future, until=until, stop_when=stop_when),
        mock.call(future, until=until, stop_when=stop_when if room else None),
    ]


def test_step_schedules_after_the_hold(clock):
    """The requests taken during the hold are in the batch: the hold comes before
    schedule(), and its output is recorded when it leaves."""
    core = MagicMock()
    core.batch_queue_size = PP + 1
    core._pp_admission = False
    core.is_mm_encoder_only = core.is_pooling_model = False
    core.num_executed_steps = 0
    core.deferred_step = None
    core._pp_lookahead = PipelineLookahead(PP, MARGIN)
    warm(core._pp_lookahead, clock)
    out = SimpleNamespace(
        total_num_scheduled_tokens=4096,
        pending_structured_output_tokens=False,
        has_structured_output_spec_decode=False,
    )
    core.batch_queue = deque((Future(), out, Future()) for _ in range(PP))
    core._wait_for_first_stage = partial(EngineCore._wait_for_first_stage, core)
    core._wait_for_new_request.return_value = False
    core._wait_for_output.return_value = object()
    order = []

    def hold(future, until, stop_when):
        order.append("hold")
        clock.now = until

    def schedule(throttle):
        order.append("schedule")
        return out

    core._handle_inputs_while_waiting.side_effect = hold
    core.scheduler.schedule.side_effect = schedule
    with mock.patch.object(
        core._pp_lookahead, "record_output", wraps=core._pp_lookahead.record_output
    ) as record:
        EngineCore.step_with_batch_queue(core)
    assert order == ["hold", "schedule"]
    record.assert_called_once_with(4096, PP)
    assert len(core.batch_queue) == PP
