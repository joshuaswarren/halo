#!/usr/bin/env python
"""The offset RMS norm kernels under Triton's interpreter against Muse Glimmer's own norms (the ``1 + w`` centered one
and the weightless query/key one in its transposed layout), output and every gradient, and the family patch routing
CUDA states to them."""

import pytest
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.models.families import muse_glimmer
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "OFFSET_RMS_NORM_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer as m
from halo.kernels.offset_rms_norm import offset_rms_norm

findings = []
torch.manual_seed(0)


def check(name, fused, upstream, x, params, tolerance):
    results = []
    for run in (fused, upstream):
        for p in params:
            p.grad = None
        leaf = x.clone().requires_grad_(True)
        out = run(leaf)
        (out.float() * torch.linspace(-1, 1, out.numel()).view_as(out)).sum().backward()
        results.append([out.detach(), leaf.grad, *(p.grad for p in params)])
    for part, (got, want) in enumerate(zip(*results)):
        if got.dtype != want.dtype or got.shape != want.shape or got.stride() != want.stride():
            findings.append(f"{{name}} tensor {{part}}: {{got.dtype}} {{tuple(got.stride())}} against {{want.dtype}} "
                            f"{{tuple(want.stride())}}")
        elif (got.float() - want.float()).abs().max() > tolerance * max(want.float().abs().max().item(), 1.0):
            findings.append(f"{{name}} tensor {{part}} differs by {{(got.float() - want.float()).abs().max():.2e}}")


# Widths off every power of two, row counts off the per-program row blocks.
for dtype, tolerance in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
    centered = m.MuseGlimmerTextCenteredRMSNorm(40, eps=1e-6)
    torch.nn.init.normal_(centered.weight, std=0.5)
    centered.to(dtype)
    x = (torch.randn(2, 7, 40) * 3).to(dtype)
    check(f"centered {{dtype}}", lambda t: offset_rms_norm(t, centered.weight, centered.eps, 1.0),
          lambda t: m.MuseGlimmerTextCenteredRMSNorm.forward(centered, t), x, [centered.weight], tolerance)
    scaled = m.MuseGlimmerRMSNorm(24, eps=1e-6, with_scale=True)
    torch.nn.init.normal_(scaled.weight, std=0.5)
    scaled.to(dtype)
    x = (torch.randn(3, 5, 24) * 3).to(dtype)
    check(f"scaled {{dtype}}", lambda t: offset_rms_norm(t, scaled.weight, scaled.eps, 0.0),
          lambda t: m.MuseGlimmerRMSNorm.forward(scaled, t), x, [scaled.weight], tolerance)
    qk = m.MuseGlimmerRMSNorm(eps=1e-6, with_scale=False)
    # [batch, heads, seq, head_dim] as the attention hands it: transposed from the contiguous projection output.
    x = (torch.randn(2, 9, 3, 24) * 3).to(dtype).transpose(1, 2)
    check(f"query/key {{dtype}}", lambda t: offset_rms_norm(t.transpose(1, 2), None, qk.eps, 0.0).transpose(1, 2),
          lambda t: m.MuseGlimmerRMSNorm.forward(qk, t), x, [], tolerance)
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_the_muse_glimmer_norms():
    """Centered, scaled and weightless; fp32 and bf16; the query/key layout keeps its strides."""
    assert probe_findings(_PROBE, _MARKER) == []


def _routed(monkeypatch, module, x) -> list:
    calls = []

    def fused(t, weight, eps, offset):
        calls.append((tuple(t.shape), t.is_contiguous(), None if weight is None else tuple(weight.shape), offset))
        return t

    monkeypatch.setattr(muse_glimmer, "offset_rms_norm", fused)
    muse_glimmer.apply_muse_glimmer_patches()
    out = module(x.as_subclass(CudaLike))
    return [*calls, tuple(out.shape)]


def test_a_centered_norm_takes_the_kernel_with_offset_one(monkeypatch):
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(16)
    assert _routed(monkeypatch, norm, torch.zeros(1, 3, 16)) == [((1, 3, 16), True, (16,), 1.0), (1, 3, 16)]


def test_a_transposed_query_runs_in_its_contiguous_layout_and_comes_back_transposed(monkeypatch):
    norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(with_scale=False)
    query = torch.zeros(1, 5, 4, 8).transpose(1, 2)
    assert _routed(monkeypatch, norm, query) == [((1, 5, 4, 8), True, None, 0.0), (1, 4, 5, 8)]


def test_cpu_states_keep_the_upstream_norm(monkeypatch):
    monkeypatch.setattr(muse_glimmer, "offset_rms_norm", lambda *args: pytest.fail("the kernel ran on CPU states"))
    muse_glimmer.apply_muse_glimmer_patches()
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(16)
    x = torch.randn(2, 16)
    variance = x.pow(2).mean(-1, keepdim=True)
    torch.testing.assert_close(norm(x), x * torch.rsqrt(variance + norm.eps), rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
