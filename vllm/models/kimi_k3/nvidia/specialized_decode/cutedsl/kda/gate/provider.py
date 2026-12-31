# SPDX-License-Identifier: Apache-2.0
"""KDA input projection and forget gate in one launch, and the deferred scan that
reads the finished gate."""

from copy import copy
from functools import partial
from typing import NamedTuple

import torch

from vllm import envs

# Rows: the weight step of the input projection that lets the scan start, its last.
_EARLY = {128: 27}


class Projections(NamedTuple):
    qkvg: torch.Tensor
    beta: torch.Tensor
    forget: torch.Tensor

    @property
    def shape(self):
        return self.qkvg.shape


def donor(rows):
    if rows != 128:
        raise ValueError(rows)
    from .m128 import kda_fused_qkvg_fab_m128 as mod

    return mod


def early(rows):
    return _EARLY.get(rows, 0) if envs.VLLM_K31_HYB_KDA_SCAN_EARLY else 0


def check_early(attentions):
    if envs.VLLM_K31_HYB_KDA_SCAN_EARLY and not any(
        rows in _EARLY for a in attentions for rows in getattr(a, "gate_pairs", ())
    ):
        raise RuntimeError(
            "VLLM_K31_HYB_KDA_SCAN_EARLY needs the 128-row VLLM_K31_HYB_KDA_GATE graph"
        )


def compile_producer(rows, index):
    mod = donor(rows)
    release = early(rows) or mod._default_pdl_kt()
    mod._compiled_fused(True, release, mod._default_fab_pdl_late(), index)
    mod.mx._compiled_mid_quant(7168, 1, True)


def bfa(weight, scales):
    # First 48 R128 packets are QKVG. Undo the last two scale packets only.
    sf = scales[6144 * 224 :].view(2, 56, 32, 4, 4).transpose(1, 3)
    sf = sf.contiguous().view(256, 224)[:144]
    values = weight[6144:].view(144, 224, 32).float()
    return torch.ldexp(values, sf.int().unsqueeze(-1) - 127).bfloat16().view(144, 7168)


def specialize(args):
    specs = list(args[0])
    rows = specs[0][0][0]
    assert rows == 128
    assert specs[0] == ((rows, 4608), (6288, 1), torch.bfloat16)
    assert specs[4] == ((rows, 128), (6288, 1), torch.bfloat16)
    assert specs[5] == ((rows, 12), (6288, 1), torch.bfloat16)
    assert specs[11] == ((rows, 1536), (6288, 1), torch.bfloat16)
    for idx, width, stride in (
        (0, 4608, 6144),
        (4, 1536, 1536),
        (5, 12, 12),
        (11, 1536, 6144),
    ):
        specs[idx] = ((rows, width), (stride, 1), torch.bfloat16)
    return (tuple(specs), *args[1:])


class Pair:
    def __init__(self, attention, rows, shared=None):
        from ..prepared import executable

        key = (rows // 8, 8)
        owner = attention.paired_outputs[rows][1]
        self.replay = copy(owner)
        args = specialize(owner.exe_args[key])
        op = executable(
            *args, hyb="1", fuse="1", scan=(2, 2), paired=True, precomputed_gate=True
        )
        self.replay.kernels = {key: op}
        self.replay.exe_args = {key: args}
        self.replay.precomputed_gate = True
        self.rows = rows
        self.proj = attention.projection.mx
        self.fb = owner.weights[2]
        assert (
            self.fb.shape == (1536, 128)
            and self.fb.dtype == torch.bfloat16
            and self.fb.is_contiguous()
        )
        self.w = self.proj.weight.t()
        self.sf = self.proj.weight_scale
        self.bfa = bfa(self.w, self.sf) if shared is None else shared.bfa
        self.launch = partial(
            getattr(donor(rows), f"run_fused_qkvg_fab_m{rows}"),
            late_pdl_kt=early(rows) or None,
        )

    def refresh(self):
        assert self.proj.weight.data_ptr() == self.w.data_ptr()
        assert self.proj.weight_scale.data_ptr() == self.sf.data_ptr()
        self.bfa.copy_(bfa(self.w, self.sf))

    def __call__(self, x, qa):
        assert (
            x.shape == (self.rows, 7168)
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
        )
        pre = None
        if qa is not None:
            assert qa.data.shape == x.shape and qa.data.dtype == torch.float8_e4m3fn
            assert qa.scale.shape == (128 * 224,) and qa.scale.dtype == torch.uint8
            assert qa.data.is_contiguous() and qa.scale.is_contiguous()
            assert qa.data.device == qa.scale.device == x.device == self.w.device
            pre = (qa.data, qa.scale, 1)
        p = self.launch(
            x, self.w[:6144], self.sf[: 6144 * 224], self.bfa, self.fb, prequant_mid=pre
        )
        return Projections(*p), self.replay


@torch.no_grad()
def bind(rt, layers, rows):
    from ....runtime.qin import _supported

    assert rows == 128
    assert all(
        rows in a.paired_outputs and _supported(a.projection.mx, rt.device)
        for a in layers
    )
    compile_producer(
        rows,
        rt.device.index if rt.device.index is not None else torch.cuda.current_device(),
    )
    donor(rows).kda_fab._device_state(rt.device)
    pairs = [Pair(a, rows, next(iter(a.gate_pairs.values()), None)) for a in layers]
    assert all(torch.isfinite(p.bfa).all().item() for p in pairs)
    for a, p in zip(layers, pairs):
        a.gate_pairs[rows] = p
        a.core.refresh_gate = p.refresh
    print(f"K31 KDA gate: {rows} rows, {len(pairs)} layers", flush=True)
