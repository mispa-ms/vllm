# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inputs and output slots of the shared expert inside the routed kernel (TP8)."""

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import Int32, Int64

from . import col_mx, col_reduce
from .genphase_weights import interleave, interleave_scales
from .support import _cute_launch_helpers

HIDDEN, GATE_UP, DOWN = 7168, 1536, 768
PART = HIDDEN // 8
_SENTINEL = -(2**31)
_REDUCE_BLOCKS = 56


def kernel_options(rows):
    """The shared expert's arguments of `build_k31_genphase_kernel`."""
    return dict(
        shared_expert=True,
        shared_max_tokens=rows,
        shared_gateup=GATE_UP,
        shared_act_sf_kmajor=True,
    )


class SharedSlots:
    """Four rounds of eight sender slots [rows, 896]. Every sender writes its partial
    into its own slot of the owner, which sums them in FP32 and rounds once."""

    def __init__(self, buffer, rank, rows):
        # One round more than used: each view keeps the kernel's full-width shape.
        assert buffer.shape == (5 * rows, HIDDEN) and buffer.dtype == torch.bfloat16
        self.rows, self.bytes = rows, rows * HIDDEN * 2
        self.base = buffer.data_ptr()
        buffer.view(torch.int32).fill_(_SENTINEL)
        flat, to_cute = buffer.view(-1), _cute_launch_helpers()[0]
        self.outputs = [
            to_cute(
                flat[(i * HIDDEN + rank * PART) * rows :][: rows * HIDDEN].view(
                    rows, HIDDEN
                ),
                32,
            )
            for i in range(4)
        ]
        self.fn = col_reduce.compile_slot_reduce(_REDUCE_BLOCKS, buffer.device.index)

    def reduce(self, slot, out, stream):
        """Sum round `slot` into `out` and re-arm the round two calls behind."""
        self.fn(
            Int64(self.base + slot * self.bytes),
            Int64(self.base + (slot + 2) % 4 * self.bytes),
            Int64(out.data_ptr()),
            Int32(self.rows),
            stream,
        )


class SharedInputs:
    """One layer's MXFP8 weights in the kernel's layout, and its activation. The views
    keep their tensors alive."""

    def __init__(self, mod, rows, output):
        assert rows == 128
        if (mod.act.beta, mod.act.linear_beta) != (4.0, 25.0):
            raise RuntimeError("unsupported shared expert activation")
        gate_up, down = mod.mx_gate_up.layer, mod.mx_down.layer
        g, w = gate_up.weight.detach(), down.weight.detach()
        g = g.t() if g.shape == (HIDDEN, GATE_UP) else g
        w = w.t() if w.shape == (DOWN, HIDDEN) else w
        gs, ws = (x.weight_scale.detach().view(torch.uint8) for x in (gate_up, down))
        if (
            g.shape != (GATE_UP, HIDDEN)
            or w.shape != (HIDDEN, DOWN)
            or not (g.dtype == w.dtype == torch.float8_e4m3fn)
            or not (w.is_contiguous() and gs.is_contiguous() and ws.is_contiguous())
            or (gs.numel(), ws.numel()) != (GATE_UP * 224, HIDDEN * 24)
        ):
            raise RuntimeError("unsupported shared expert weights")
        g = interleave(g.view(torch.uint8)).contiguous().view(torch.float8_e4m3fn)
        self.rows = rows
        self.view = view = _cute_launch_helpers()[0]
        e8 = torch.float8_e8m0fnu
        self.operands = dict(
            shared_fc1_weight=view(g[None].transpose(1, 2), 16),
            shared_fc1_weight_sf=view(interleave_scales(gs).view(e8), 16),
            shared_fc2_weight=view(w[None].transpose(1, 2), 16),
            shared_fc2_weight_sf=view(ws.reshape(1, -1).view(e8), 16),
            shared_output=output,
        )
        self.quantize = col_mx._compiled_mid_quant(HIDDEN, 1, True)

    def args(self, x, quant):
        if quant is None:
            codes = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            scales = x.new_empty(self.rows * 224, dtype=torch.uint8)
            self.quantize(
                col_mx._gmem_ptr(cutlass.BFloat16, x),
                col_mx._gmem_ptr(cutlass.Float8E4M3FN, codes),
                col_mx._gmem_ptr(cutlass.Uint8, scales),
                Int32(self.rows),
                cuda.CUstream(torch.cuda.current_stream().cuda_stream),
            )
        else:
            codes, scales = quant.data, quant.scale.view(-1)[: self.rows * 224]
        assert codes.shape == x.shape and codes.is_contiguous()
        assert scales.numel() == self.rows * 224 and scales.dtype == torch.uint8
        return dict(
            self.operands,
            shared_activation=self.view(codes, 16),
            shared_activation_sf=self.view(scales.view(torch.float8_e8m0fnu), 16),
        )
