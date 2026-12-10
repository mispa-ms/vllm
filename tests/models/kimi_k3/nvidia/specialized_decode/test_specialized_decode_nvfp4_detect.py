# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The specialized decode picks the NVFP4 path from the checkpoint's routed experts
and refuses FP8 weights in the linears it reads itself."""

import pytest
import torch
from torch import nn

decode = pytest.importorskip(
    "vllm.models.kimi_k3.nvidia.specialized_decode.runtime.decode"
)


def _linear(dtype=torch.bfloat16):
    linear = nn.Linear(8, 8, bias=False)
    linear.weight = nn.Parameter(linear.weight.data.to(dtype), requires_grad=False)
    return linear


class _Routed(nn.Module):
    def __init__(self, scale_dtype):
        super().__init__()
        scale = torch.zeros(4, 4).to(scale_dtype)
        self.w13_weight_scale = nn.Parameter(scale, requires_grad=False)


class _Decoder(nn.Module):
    def __init__(self, index, moe_scale=None, fp8=()):
        super().__init__()
        self.layer_idx, self.is_moe_layer = index, moe_scale is not None
        self.self_attn = nn.Module()
        self.self_attn.fused_qkv_a_proj = _linear()
        self.self_attn.o_proj = _linear()
        self.mlp = nn.Module()
        if self.is_moe_layer:
            self.mlp.gate = _linear()
            self.mlp.routed_expert_down_proj = _linear()
            self.mlp.experts = nn.Module()
            self.mlp.experts.routed_experts = _Routed(moe_scale)
        for path in fp8:
            parent, name = path.rsplit(".", 1)
            setattr(self.get_submodule(parent), name, _linear(torch.float8_e4m3fn))


def test_nvfp4_routed_from_the_block_scales():
    dense = _Decoder(0)
    assert decode.nvfp4_routed([dense, _Decoder(1, torch.float8_e4m3fn)])
    # MXFP4 routed experts carry UE8M0 scales (uint8 storage).
    assert not decode.nvfp4_routed([dense, _Decoder(1, torch.uint8)])
    assert not decode.nvfp4_routed([dense])
    # MegaMoE experts (DEP, hybrid EP) have no `routed_experts`.
    mega = _Decoder(1, torch.float8_e4m3fn)
    mega.mlp.experts = nn.Module()
    assert not decode.nvfp4_routed([dense, mega])


def test_fp8_direct_linears_lists_only_the_linears_read_directly():
    nv = torch.float8_e4m3fn
    assert decode.fp8_direct_linears([_Decoder(0), _Decoder(1, nv)]) == []
    layers = [
        _Decoder(2, nv, fp8=("self_attn.fused_qkv_a_proj", "self_attn.o_proj")),
        _Decoder(3, nv, fp8=("mlp.routed_expert_down_proj",)),
    ]
    # o_proj runs through the stock layer, so its MXFP8 kernel serves it.
    assert decode.fp8_direct_linears(layers) == [
        "layers.2.self_attn.fused_qkv_a_proj",
        "layers.3.mlp.routed_expert_down_proj",
    ]
