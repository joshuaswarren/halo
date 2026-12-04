#!/usr/bin/env python
"""The fused gemma-mode RMS norm on CUDA: output and activation and weight gradients against the eager fp32 chain it
replaces, weighted and weightless, at an off-power-of-two width."""

import torch
import torch.nn.functional as F

from halo.kernels.rms_norm import fused_rms_norm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _eager(x, weight, eps):
    if weight is None:
        return F.rms_norm(x.float(), (x.shape[-1],), None, eps).type_as(x)
    return F.rms_norm(x.float(), (x.shape[-1],), weight.float(), eps).type_as(x)


def _run(fused, x0, weight, eps, weights):
    if weight is not None:
        weight.grad = None
    x = x0.clone().requires_grad_(True)
    out = fused_rms_norm(x, weight, eps) if fused else _eager(x, weight, eps)
    (out * weights).sum().backward()
    return out.detach(), x.grad.clone(), None if weight is None else weight.grad.clone()


def test_matches_the_eager_norm():
    eps = 1e-6
    torch.manual_seed(0)
    # The kernel's fp32 reduction rounds the borderline element a step of the output dtype off the eager chain's.
    for x_dtype, tolerance in ((torch.float32, 1e-4), (torch.bfloat16, 5e-3)):
        for weight_dtype in (torch.float32, torch.bfloat16):
            for rows, hidden in ((257, 2304), (5, 96)):
                x0 = (torch.randn(rows, hidden, device="cuda") * 3).to(x_dtype)
                weight = torch.nn.Parameter((torch.randn(hidden, device="cuda") * 0.2 + 1.0).to(weight_dtype))
                for weighted in (weight, None):
                    weights = torch.randn(rows, hidden, device="cuda") * 2
                    expected = _run(False, x0, weighted, eps, weights)
                    actual = _run(True, x0, weighted, eps, weights)
                    for name, got, want in zip(("out", "x grad", "weight grad"), actual, expected, strict=True):
                        if want is None:
                            continue
                        err = (
                            (got.float() - want.float()).abs().max() / want.float().abs().max().clamp(min=1.0)
                        ).item()
                        log(f"  {x_dtype} {weight_dtype} {'weighted' if weighted is not None else 'bare'} {name}: {err:.2e}")
                        assert got.dtype == want.dtype, f"{name}: {got.dtype} against {want.dtype}"
                        assert err < tolerance, f"{x_dtype} {name} differs: {err:.2e}"
    print("  fused rms norm matches the eager fp32 chain PASS")


def test_eager_chain_still_serves_cpu():
    weight = torch.nn.Parameter(torch.randn(96) + 1.0)
    x = torch.randn(4, 96)
    out = _eager(x, weight, 1e-6)
    assert out.dtype == x.dtype and out.shape == x.shape
    print("  eager chain still serves cpu PASS")


@gpu_test_main(exact_world_size=1, prefix="rms_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_eager_norm", test_matches_the_eager_norm)
    record_check(checks, "eager_chain_still_serves_cpu", test_eager_chain_still_serves_cpu)
    return {"checks": checks}


if __name__ == "__main__":
    run()
