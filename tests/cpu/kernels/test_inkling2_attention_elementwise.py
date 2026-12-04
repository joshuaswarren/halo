#!/usr/bin/env python
"""Inkling 2's fused attention elementwise ops: the L2 clip kernels (plain, scaled, log-position scaled) and the output
gate's under Triton's interpreter against upstream's modules, output and every gradient, and the patches routing CUDA
inputs to them."""

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families import inkling2 as inkling2_family
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "ATTENTION_ELEMENTWISE_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from halo.kernels.inkling2_attention_elementwise import l2_clip, sigmoid_gate
from halo.models.families.inkling2 import _log_scale_factors

findings = []
HEADS, WIDTH, THRESHOLD = 3, 16, 4.0
config = Inkling2LoopTextConfig(log_scaling_alpha=0.1, log_scaling_n_floor=4)
positions = torch.arange(9).unsqueeze(0)


def compare(name, want, got, tolerance):
    for part, a, b in zip(("out",) + tuple(f"grad {{i}}" for i in range(len(want) - 1)), want, got):
        if a is None and b is None:
            continue
        scale = max(a.float().abs().max().item(), 1.0)
        if a.dtype != b.dtype:
            findings.append(f"{{name}} {{part}}: {{b.dtype}}, not {{a.dtype}}")
        elif (a.float() - b.float()).abs().max().item() > tolerance * scale:
            findings.append(f"{{name}} {{part}} differs by {{(a.float() - b.float()).abs().max():.2e}}")


def weighted_backward(out):
    (out.float() * torch.linspace(-1, 1, out.numel()).view(out.shape)).sum().backward()


def run(fn, *leaves):
    leaves = [t.clone().requires_grad_(True) for t in leaves]
    out = fn(*leaves)
    weighted_backward(out)
    return [out.detach()] + [t.grad for t in leaves]


def module_run(module, x, *args):
    module.zero_grad()
    leaf = x.clone().requires_grad_(True)
    out = module(leaf, *args)
    weighted_backward(out)
    scale = getattr(module, "scale", None)
    return [out.detach(), leaf.grad] + ([] if scale is None else [scale.grad])


for dtype, tolerance in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
    torch.manual_seed(0)
    # Rows from well inside the threshold to well past it, so both sides of the clip and its bound show.
    x = (torch.randn(1, 9, HEADS, WIDTH) * torch.linspace(0.1, 3.0, 9).view(1, 9, 1, 1)).to(dtype)
    scale = torch.rand(HEADS, WIDTH) + 0.5

    plain = loop_modeling.Inkling2LoopL2Clip(THRESHOLD)
    compare(f"{{dtype}} L2Clip", module_run(plain, x), run(lambda a: l2_clip(a, THRESHOLD), x), tolerance)

    scaled = loop_modeling.Inkling2LoopScaledL2Clip(HEADS, WIDTH, THRESHOLD)
    scaled.scale.data.copy_(scale)
    got = run(lambda a, s: l2_clip(a, THRESHOLD, s), x, scale)
    compare(f"{{dtype}} ScaledL2Clip", module_run(scaled, x), got, tolerance)

    logged = loop_modeling.Inkling2LoopLogScaledL2Clip(config, HEADS, WIDTH, THRESHOLD)
    logged.scale.data.copy_(scale)
    tau = _log_scale_factors(positions, config.log_scaling_alpha, config.log_scaling_n_floor)
    got = run(lambda a, s: l2_clip(a, THRESHOLD, s, tau.expand(1, 9)), x, scale)
    compare(f"{{dtype}} LogScaledL2Clip", module_run(logged, x, positions), got, tolerance)

    attn, gate = (torch.randn(2, 5, 24) * 3).to(dtype), (torch.randn(2, 5, 24) * 3).to(dtype)
    upstream = lambda a, g: (a.float() * torch.sigmoid(g.float())).to(a.dtype)
    compare(f"{{dtype}} gate", run(upstream, attn, gate), run(sigmoid_gate, attn, gate), tolerance)
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_upstream():
    """fp32 and bf16 states; rows inside, at and past the threshold; the scale's gradient; the log-position factor."""
    assert probe_findings(_PROBE, _MARKER) == []


def _cuda(*shape):
    return torch.zeros(*shape).as_subclass(CudaLike)


def test_cuda_inputs_take_the_fused_kernels(monkeypatch):
    calls = []
    monkeypatch.setattr(
        inkling2_family,
        "l2_clip",
        lambda x, t, scale=None, tau=None: calls.append(("clip", t, scale is not None)) or x,
    )
    monkeypatch.setattr(inkling2_family, "sigmoid_gate", lambda x, g: calls.append(("gate",)) or x)
    inkling2_family.apply_inkling2_patches()
    loop_modeling.Inkling2LoopL2Clip(2.0)(_cuda(1, 2, 3, 4))
    loop_modeling.Inkling2LoopScaledL2Clip(3, 4, 5.0)(_cuda(1, 2, 3, 4))
    projection = loop_modeling.Inkling2LoopGatedOutputProjection(
        loop_modeling.Inkling2LoopTextConfig(hidden_size=8), num_heads=2, head_dim=4
    )
    projection.gate_proj = projection.linear = torch.nn.Identity()
    projection(_cuda(1, 2, 8), _cuda(1, 2, 8))
    assert calls == [("clip", 2.0, False), ("clip", 5.0, True), ("gate",)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
