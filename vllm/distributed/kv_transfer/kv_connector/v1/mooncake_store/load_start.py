# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Starting asynchronous Mooncake store loads early (`start_loads_early`).

An async load lands in blocks the scheduler handed out in the step that
carries it, outside stream order, so it waits for a step fence (step_fence.py).
By default that is the fence of its own step, recorded before the step's
forward, which completes once all earlier GPU work of the rank is done.

With overlapping batches the scheduler returns a request's blocks to the pool
only after the outputs of all steps that ran the request were processed
(`Scheduler.defer_block_free`). The blocks of a load were therefore last used
by a processed step, so all their earlier GPU work, including post-sample work
such as the drafter, was enqueued before the oldest step that was not yet
processed when the load's step was scheduled
(`SchedulerOutput.oldest_unprocessed_step_seq`). The fence of that step is
enough, and it is usually done already when the load's step runs. A load into
the tail block of a partial local prefix hit keeps the fence of its own step:
that block's copy-on-write copy is enqueued in the same step.
"""

from collections import OrderedDict
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1 import step_fence
from vllm.logger import init_logger

logger = init_logger(__name__)


def starts_loads_early(
    vllm_config: VllmConfig, kv_role: str, extra_config: dict[str, Any]
) -> bool:
    """Whether async loads wait only for the fence of the oldest step in
    flight when their step was scheduled (`start_loads_early`).

    Off without overlapping batches (every load's step is the oldest one), for
    non-consumers (no deferred frees), and with pipeline parallelism (a stage
    starts a step's loads only when it runs the step).
    """
    if not (
        extra_config.get("start_loads_early", False)
        and extra_config.get("load_async", True)
    ):
        return False
    reason = None
    if vllm_config.max_concurrent_batches <= 1:
        reason = "batches do not overlap"
    elif vllm_config.parallel_config.pipeline_parallel_size != 1:
        reason = "pipeline parallelism is not supported"
    elif kv_role not in ("kv_consumer", "kv_both"):
        reason = f"kv_role {kv_role} does not defer block frees"
    if reason is not None:
        logger.info("start_loads_early has no effect: %s", reason)
        return False
    return True


class EarlyLoadStarter:
    """Worker side: the fences of recent steps by step sequence number."""

    # Steps whose fences are kept; far more than the steps in flight.
    _MAX_STEPS = 64

    def __init__(self) -> None:
        # step_seq -> fence, in recording (= step) order.
        self._fences: OrderedDict[int, torch.cuda.Event | None] = OrderedDict()

    def record_step(self, step_seq: int | None) -> None:
        """Record the fence of the step starting now (before its forward)."""
        if step_seq is None:
            return
        self._fences[step_seq] = step_fence.current_event()
        while len(self._fences) > self._MAX_STEPS:
            self._fences.popitem(last=False)

    def fence(self, fence_step_seq: int | None) -> torch.cuda.Event | None:
        """The fence for a load of the current step: that of step
        `fence_step_seq` (or a later one), else the current step's, which
        covers everything enqueued before it."""
        if fence_step_seq is not None:
            # A later step's fence also covers all GPU work before
            # fence_step_seq.
            for step_seq, fence in self._fences.items():
                if step_seq >= fence_step_seq:
                    return fence
        return step_fence.current_event()
