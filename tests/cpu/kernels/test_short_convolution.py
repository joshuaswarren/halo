#!/usr/bin/env python
"""Inkling 2's fused short convolutions, static and dynamic: the Triton kernels under Triton's interpreter, given the
taps and scale the patched forwards build, against the patched modules' CPU paths (upstream's convolutions, less the
taps that cross a packed row's document starts), output and every input's and parameter's gradient, and the patch
routing CUDA inputs to them."""

import math

import pytest
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.models.families import inkling2 as inkling2_family
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "SHORT_CONVOLUTION_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from halo.kernels.short_convolution import short_convolution
from halo.models.families.inkling2 import _dynamic_scale, _static_scale, _static_taps, apply_inkling2_patches

apply_inkling2_patches()
findings = []
# Static widths and lengths off the kernel's 128-channel and 32-token tiles; the dynamic one's two 128-wide heads.
SEQ, INPUT = 70, 24
packed = torch.cat([torch.arange(n) for n in (2, 30, 38)]).unsqueeze(0)
padding = torch.ones(1, SEQ, dtype=torch.long)
padding[0, -9:] = 0
cases = {{
    "one document": (None, None, torch.float32),
    "packed row": (packed, None, torch.float32),
    "padding mask": (None, padding, torch.float32),
    "bf16 input": (packed, None, torch.bfloat16),
}}


def static():
    conv = loop_modeling.Inkling2LoopShortConvolution(40, 4, layer_idx=0, conv_idx=2).float()
    torch.nn.init.normal_(conv.conv1d.weight, std=0.5)
    return conv


def dynamic():
    conv = loop_modeling.Inkling2LoopDynamicShortConvolution(256, INPUT, 2, 4, layer_idx=0, conv_idx=0).float()
    torch.nn.init.normal_(conv.static_weight, std=0.5)
    torch.nn.init.normal_(conv.weight_proj.weight, std=0.5)
    return conv


def fused_call(conv, x, d, positions, mask):
    if d is None:
        return short_convolution(x, _static_taps(conv.conv1d.weight), positions, mask, scale=_static_scale(conv))
    taps = conv.weight_proj(d).view(1, SEQ, conv.num_heads, conv.conv_kernel_size)
    return short_convolution(x, conv.static_weight.T, positions, mask, dynamic=taps, scale=_dynamic_scale(conv))


for make in (static, dynamic):
    for name, (positions, mask, dtype) in cases.items():
        torch.manual_seed(0)
        conv = make()
        conv.document_positions = positions
        width = 256 if make is dynamic else 40
        hidden = (torch.randn(1, SEQ, width) * 2).to(dtype)
        dynamic_input = torch.randn(1, SEQ, INPUT) if make is dynamic else None
        weights = torch.randn(1, SEQ, width)
        results = []
        for fused in (False, True):
            conv.zero_grad()
            x = hidden.clone().requires_grad_(True)
            d = None if dynamic_input is None else dynamic_input.clone().requires_grad_(True)
            if fused:
                out = fused_call(conv, x, d, None if positions is None else positions[0], mask)
            elif d is None:
                out = conv(x, conv_mask=mask)
            else:
                out = conv(x, d, conv_mask=mask)
            (out.float() * weights).sum().backward()
            grads = [x.grad] + ([] if d is None else [d.grad])
            results.append([out.detach(), *grads, *(p.grad.clone() for p in conv.parameters())])
        tolerance = 1e-5 if dtype == torch.float32 else 2e-2
        for part, (want, got) in enumerate(zip(*results)):
            scale = max(want.float().abs().max().item(), 1.0)
            label = f"{{make.__name__}} {{name}} tensor {{part}}"
            if want.dtype != got.dtype:
                findings.append(f"{{label}}: {{got.dtype}}, not {{want.dtype}}")
            elif (got.float() - want.float()).abs().max().item() > tolerance * scale:
                findings.append(f"{{label}} differs by {{(got.float() - want.float()).abs().max():.2e}}")
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_the_modules():
    """Static and dynamic: one document, a packed row whose taps stop at two document starts, a padding mask, and bf16
    states."""
    assert probe_findings(_PROBE, _MARKER) == []


def _route(monkeypatch, conv, packed: bool, *args):
    calls = []

    def fused(hidden_states, taps, positions, padding_mask=None, *, dynamic=None, scale):
        calls.append(
            (
                tuple(taps.shape),
                None if positions is None else positions.tolist(),
                None if dynamic is None else tuple(dynamic.shape),
                scale,
            )
        )
        return hidden_states

    monkeypatch.setattr(inkling2_family, "short_convolution", fused)
    inkling2_family.apply_inkling2_patches()
    conv.document_positions = torch.tensor([[0, 1, 0, 1, 2]]) if packed else None
    conv(*args)
    return calls


def _static_route(monkeypatch, packed: bool):
    conv = loop_modeling.Inkling2LoopShortConvolution(8, 4, layer_idx=0, conv_idx=2)
    return _route(monkeypatch, conv, packed, torch.zeros(1, 5, 8).as_subclass(CudaLike))


def test_cuda_inputs_take_the_fused_kernel(monkeypatch):
    assert _static_route(monkeypatch, packed=False) == [((8, 4), None, None, 1 / math.sqrt(5))]


def test_a_packed_row_hands_the_kernel_its_positions(monkeypatch):
    assert _static_route(monkeypatch, packed=True) == [((8, 4), [0, 1, 0, 1, 2], None, 1 / math.sqrt(5))]


def _dynamic_route(monkeypatch, heads: int, width: int):
    conv = loop_modeling.Inkling2LoopDynamicShortConvolution(width, 6, heads, 4, layer_idx=0, conv_idx=0)
    hidden = torch.zeros(1, 5, width).as_subclass(CudaLike)
    return _route(monkeypatch, conv, True, hidden, torch.zeros(1, 5, 6))


def test_dynamic_cuda_inputs_take_the_fused_kernel_with_per_head_taps(monkeypatch):
    assert _dynamic_route(monkeypatch, heads=2, width=256) == [((256, 4), [0, 1, 0, 1, 2], (1, 5, 2, 4), 1 / 3)]


def test_dynamic_heads_off_the_kernels_width_stay_on_the_upstream_path(monkeypatch):
    assert _dynamic_route(monkeypatch, heads=2, width=128) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
