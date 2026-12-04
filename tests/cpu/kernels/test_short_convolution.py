#!/usr/bin/env python
"""Inkling 2's fused short convolution: the Triton kernels under Triton's interpreter against the patched module's CPU
path (upstream's convolution, less the taps that cross a packed row's document starts), output and the gradients of
the input and the weight, and the patch routing CUDA inputs to them."""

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
from halo.models.families.inkling2 import apply_inkling2_patches

apply_inkling2_patches()
findings = []
# Widths and lengths off the kernel's 128-channel and 32-token tiles.
HIDDEN, SEQ = 40, 70
packed = torch.cat([torch.arange(n) for n in (2, 30, 38)]).unsqueeze(0)
padding = torch.ones(1, SEQ, dtype=torch.long)
padding[0, -9:] = 0
cases = {{
    "one document": (None, None, torch.float32),
    "packed row": (packed, None, torch.float32),
    "padding mask": (None, padding, torch.float32),
    "bf16 input": (packed, None, torch.bfloat16),
}}
for name, (positions, mask, dtype) in cases.items():
    torch.manual_seed(0)
    conv = loop_modeling.Inkling2LoopShortConvolution(HIDDEN, 4, layer_idx=0, conv_idx=2).float()
    torch.nn.init.normal_(conv.conv1d.weight, std=0.5)
    conv.document_positions = positions
    hidden = (torch.randn(1, SEQ, HIDDEN) * 2).to(dtype)
    weights = torch.randn(1, SEQ, HIDDEN)
    results = []
    for fused in (False, True):
        conv.zero_grad()
        x = hidden.clone().requires_grad_(True)
        if fused:
            out = short_convolution(x, conv.conv1d.weight.squeeze(1), None if positions is None else positions[0], mask)
        else:
            out = conv(x, conv_mask=mask)
        (out.float() * weights).sum().backward()
        results.append((out.detach(), x.grad, conv.conv1d.weight.grad.clone()))
    tolerance = 1e-5 if dtype == torch.float32 else 2e-2
    for part, want, got in zip(("out", "input grad", "weight grad"), *results):
        scale = max(want.float().abs().max().item(), 1.0)
        if want.dtype != got.dtype:
            findings.append(f"{{name}} {{part}}: {{got.dtype}}, not {{want.dtype}}")
        elif (got.float() - want.float()).abs().max().item() > tolerance * scale:
            findings.append(f"{{name}} {{part}} differs by {{(got.float() - want.float()).abs().max():.2e}}")
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_the_module():
    """One document, a packed row whose taps stop at two document starts, a padding mask, and bf16 states."""
    assert probe_findings(_PROBE, _MARKER) == []


def _conv(monkeypatch, packed: bool):
    calls = []

    def fused(hidden_states, weight, positions, padding_mask=None):
        calls.append((tuple(weight.shape), None if positions is None else positions.tolist(), padding_mask))
        return hidden_states

    monkeypatch.setattr(inkling2_family, "short_convolution", fused)
    inkling2_family.apply_inkling2_patches()
    conv = loop_modeling.Inkling2LoopShortConvolution(8, 4, layer_idx=0, conv_idx=2)
    conv.document_positions = torch.tensor([[0, 1, 0, 1, 2]]) if packed else None
    conv(torch.zeros(1, 5, 8).as_subclass(CudaLike))
    return calls


def test_cuda_inputs_take_the_fused_kernel(monkeypatch):
    assert _conv(monkeypatch, packed=False) == [((8, 4), None, None)]


def test_a_packed_row_hands_the_kernel_its_positions(monkeypatch):
    assert _conv(monkeypatch, packed=True) == [((8, 4), [0, 1, 0, 1, 2], None)]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
