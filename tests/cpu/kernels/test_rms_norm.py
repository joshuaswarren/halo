#!/usr/bin/env python
"""The fused gemma-mode RMS norm: the Triton kernels under Triton's interpreter against the eager fp32 chain they
replace (output and the gradients of the activations and the weight), and the native forward routing CUDA inputs to
them."""

import pytest
import torch

from halo.model_loading.liger import fused_modules
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "RMS_NORM_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import torch.nn.functional as F
from halo.kernels.rms_norm import fused_rms_norm

findings = []
# The interpreter's reduction emulation flips a step of the output dtype more often than the GPU's, so the probe
# holds bf16 looser than the on-device test does.
for x_dtype, tolerance in ((torch.float32, 1e-4), (torch.bfloat16, 1.5e-2)):
    for weight_dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(0)
        eps = 1e-6
        weight = torch.nn.Parameter((torch.randn(96) * 0.2 + 1.0).to(weight_dtype))
        for rows, hidden in ((2, 96), (5, 96)):
            x0 = (torch.randn(rows, hidden) * 3).to(x_dtype)
            results = []
            for fused in (False, True):
                weight.grad = None
                x = x0.clone().requires_grad_(True)
                if fused:
                    out = fused_rms_norm(x, weight, eps)
                else:
                    out = F.rms_norm(x.float(), (hidden,), weight.float(), eps).type_as(x)
                (out * out).sum().backward()
                results.append((out.detach(), x.grad.clone(), weight.grad.clone()))
            for name, want, got in zip(("out", "x grad", "weight grad"), *results):
                if want.dtype != got.dtype:
                    findings.append(f"{{x_dtype}} {{weight_dtype}} {{name}}: {{got.dtype}}, not {{want.dtype}}")
                scale = max(want.float().abs().max().item(), 1.0)
                if (got.float() - want.float()).abs().max().item() > tolerance * scale:
                    findings.append(
                        f"{{x_dtype}} {{weight_dtype}} {{name}} differs by {{(got.float() - want.float()).abs().max():.2e}} at scale {{scale:.2e}}"
                    )
# The weightless call normalizes unscaled.
x = (torch.randn(3, 96) * 2).to(torch.bfloat16).requires_grad_(True)
out = fused_rms_norm(x, None, 1e-6)
want = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)).type_as(x)
if (out.float() - want.float()).abs().max().item() > 2e-2:
    findings.append(f"weightless out differs by {{(out.float() - want.float()).abs().max():.2e}}")
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_the_eager_norm():
    """fp32 weights and the run's bf16 ones; the gradients reach the activations and the weight."""
    assert probe_findings(_PROBE, _MARKER) == []


def test_cuda_inputs_take_the_fused_kernel(monkeypatch):
    calls = []

    def fused(x, weight, eps, offset=0.0):
        calls.append((x.shape, weight.dtype if weight is not None else None, eps, offset))
        return x

    monkeypatch.setattr(fused_modules, "fused_rms_norm", fused)
    module = torch.nn.Module()
    module.weight = torch.nn.Parameter(torch.ones(8))
    module.variance_epsilon = 1e-6
    module.native_rms_casting_mode = "gemma"
    hidden = torch.zeros(2, 4, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
    fused_modules.native_rms_norm_forward(module, hidden)
    assert calls == [((2, 4, 8), torch.float32, 1e-6, 0.0)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
