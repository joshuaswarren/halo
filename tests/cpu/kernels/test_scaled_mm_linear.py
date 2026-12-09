"""GPU tests for the rowwise-scaled FP8 dense linear: forward parity within fp8 tolerance, straight-through
backward against the exact master-weight gradient, and the family gate."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from halo.kernels.lowp.dense_fp8 import DENSE_FP8_FAMILIES, Fp8ScaledMMLinear, apply_dense_fp8
from halo.kernels.lowp.scaled_mm import scaled_mm_linear

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch._scaled_mm is CUDA-only")
def test_forward_parity_within_fp8_tolerance():
    torch.manual_seed(0)
    x = torch.randn(8192, 2304, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(3072, 2304, device="cuda", dtype=torch.bfloat16) * 0.02
    out = scaled_mm_linear(x, w)
    ref = x @ w.t()
    rel = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    assert rel < 0.05, f"fp8 forward drifted {rel:.3f} against bf16"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="torch._scaled_mm is CUDA-only")
def test_backward_carries_master_gradients():
    torch.manual_seed(1)
    x = torch.randn(1024, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(768, 512, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = scaled_mm_linear(x, w)
    out.sum().backward()
    assert x.grad is not None and w.grad is not None
    assert torch.isfinite(x.grad).all() and torch.isfinite(w.grad).all()
    # The backward reuses the master operands, so it tracks the exact bf16 gradient.
    x2 = x.detach().clone().requires_grad_(True)
    w2 = w.detach().clone().requires_grad_(True)
    (x2 @ w2.t()).sum().backward()
    assert w.grad is not None and w2.grad is not None
    assert torch.allclose(w.grad, w2.grad, rtol=1e-2, atol=1e-3)


def test_family_gate_and_retype():
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"model_type": "inkling2"})()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.attn = nn.Linear(8, 8, bias=False)

    model = _Model()
    model.gate_proj = torch.nn.Linear(8, 16, bias=False)
    model.attn = torch.nn.Linear(8, 8, bias=False)
    result = apply_dense_fp8(model)
    assert result["converted"] == 1 and result["skipped"] == 0
    assert isinstance(model.gate_proj, Fp8ScaledMMLinear)
    assert not isinstance(model.attn, Fp8ScaledMMLinear)
    assert "inkling2" in DENSE_FP8_FAMILIES


def test_gate_is_off_for_other_families():
    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("Config", (), {"model_type": "gemma4"})()
            self.gate_proj = nn.Linear(8, 16, bias=False)

    model = _Model()
    result = apply_dense_fp8(model)
    assert result["converted"] == 0
    assert not isinstance(model.gate_proj, Fp8ScaledMMLinear)
