# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The shared expert inside the routed GenPhase kernel (VLLM_K31_HYB_GP_FUSED)."""

import importlib
from types import SimpleNamespace

import pytest
import torch


def test_shared_scales_follow_the_interleaved_rows():
    from vllm.k31_genphase.genphase_weights import interleave, interleave_scales

    rows, kblocks = 1536, 56
    scale = torch.arange(rows)[:, None] * 1000 + torch.arange(4 * kblocks)

    def tile(natural):
        # Tiles of 128 rows by 4 scales, rows r and r + 32 in the same 16 bytes.
        out = torch.empty(rows // 128, kblocks, 32, 4, 4, dtype=natural.dtype)
        for row in range(128):
            out[:, :, row % 32, row // 32] = natural[row::128].view(-1, kblocks, 4)
        return out.reshape(1, -1)

    mixed = interleave(scale)
    assert mixed[:48, 0].div(1000).tolist() == [
        *range(16), *range(768, 784), *range(16, 32),
    ]  # fmt: skip
    assert torch.equal(interleave_scales(tile(scale)), tile(mixed))


def test_fused_settings_reach_the_kernel_modules():
    import vllm.k31_genphase as package

    for fused in (False, True):
        fresh = importlib.reload(package)
        assert fresh.configure((fresh.FUSED_CAP,), 7, fused)
        assert ("TLLM_K31_L6_FUSED_SHARED_SLOTS" in fresh._environment) is fused
    importlib.reload(package)


@pytest.mark.parametrize("fused", [False, True])
def test_no_silent_fallback(monkeypatch, capsys, fused):
    pytest.importorskip("cutlass")
    from vllm.models.kimi_k3.nvidia.specialized_decode.runtime import hybrid

    monkeypatch.setenv("VLLM_K31_HYB_GENPHASE", "1")
    monkeypatch.setenv("VLLM_K31_HYB_GP_FUSED", str(int(fused)))
    if fused:
        with pytest.raises(RuntimeError, match="unsupported layout"):
            hybrid._gp_off("unsupported layout")
    else:
        hybrid._gp_off("unsupported layout")
        assert "K31 GP off: unsupported layout" in capsys.readouterr().out


@pytest.mark.parametrize("dp,experts", [(6, 19), (7, 16), (8, 14)])
def test_every_part_of_the_fused_kernel(dp, experts):
    pytest.importorskip("cutlass")
    import vllm.k31_genphase as package

    saved = dict(package._environment), package._caps
    package._environment.clear()
    package._caps = None
    try:
        assert package.configure((package.FUSED_CAP,), dp, True)
        from vllm.k31_genphase import dep_nvfp4_genphase, hybrid_port, shared_fused

        kernel = dep_nvfp4_genphase.build_k31_genphase_kernel(
            8 * dp, experts, 3584, 3072, 16, package.FUSED_CAP, (4.0, 25.0),
            wsf_e4=True, rms_norm=True, t3b_mcast=True,
            **shared_fused.kernel_options(128),
        )  # fmt: skip
        hybrid_port._check_fused(
            SimpleNamespace(cute_views={"fused_kernel": kernel}, shared_col_buf=1)
        )
        # The four senders of a token share all ranks between them, none idle.
        ranks = (1 << 8 * dp) - 1
        parts = [kernel.token_comm._peer_quarter(i) & ranks for i in range(4)]
        assert all(parts) and sum(parts) == ranks
        assert sum(part.bit_count() for part in parts) == 8 * dp
    finally:
        package._environment.clear()
        package._environment.update(saved[0])
        package._caps = saved[1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_slot_reduce_rounds_once():
    pytest.importorskip("cutlass")
    import cuda.bindings.driver as cuda
    from cutlass import Int32, Int64

    from vllm.k31_genphase import col_reduce

    rows, sentinel = 128, -(2**31)
    parts = torch.randn(8, rows, 896, device="cuda").mul_(3).bfloat16()
    slots = torch.empty(2, 8, rows, 896, dtype=torch.bfloat16, device="cuda")
    slots[0] = parts
    out = torch.empty(rows, 7168, dtype=torch.bfloat16, device="cuda").fill_(7)
    device = out.device.index
    col_reduce.compile_slot_reduce(56, device)(
        Int64(slots[0].data_ptr()),
        Int64(slots[1].data_ptr()),
        Int64(out.data_ptr()),
        Int32(rows),
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
    torch.accelerator.synchronize()
    total = parts[0].float()
    for part in parts[1:]:
        total += part.float()
    torch.testing.assert_close(out[:, :896], total.bfloat16(), rtol=0, atol=0)
    assert (out[:, 896:] == 7).all()
    assert (slots[1].view(torch.int32) == sentinel).all()
