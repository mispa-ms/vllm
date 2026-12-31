# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_K31_HYB_KDA_SCAN_EARLY: the early start of the KDA scan."""

from types import SimpleNamespace as NS

import pytest

from vllm import envs
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.kda.gate import provider

SWITCH = "VLLM_K31_HYB_KDA_SCAN_EARLY"


def test_off_by_default(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    assert envs.VLLM_K31_HYB_KDA_SCAN_EARLY is False
    assert provider.early(128) == 0
    provider.check_early([NS()])


def test_start_up_stops_without_the_graph(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    mla, other, wide = NS(), NS(gate_pairs={}), NS(gate_pairs={128: 1})
    for attentions in ([], [mla], [mla, other]):
        with pytest.raises(RuntimeError, match=SWITCH):
            provider.check_early(attentions)
    provider.check_early([mla, wide])


@pytest.mark.parametrize("on", [False, True])
def test_release_reaches_the_producer(monkeypatch, on):
    monkeypatch.setenv(SWITCH, str(int(on)))
    seen = []
    mod = NS(
        _default_pdl_kt=lambda: 0,
        _default_fab_pdl_late=lambda: False,
        _compiled_fused=lambda *args: seen.append(args),
        mx=NS(_compiled_mid_quant=lambda *args: None),
    )
    monkeypatch.setattr(provider, "donor", lambda r: mod)
    provider.compile_producer(128, 3)
    assert seen == [(True, 27 if on else 0, False, 3)]


def test_release_only_after_the_grid_dependency_wait():
    pytest.importorskip("cutlass")
    kernel = provider.donor(128).FusedQkvgFabM128
    for step in (-1, 0, 7, 20, 27):
        assert kernel(late_pdl_kt=step).late_pdl_kt == step
    for step in (1, 6, 28):
        with pytest.raises(ValueError, match="release point"):
            kernel(late_pdl_kt=step)
