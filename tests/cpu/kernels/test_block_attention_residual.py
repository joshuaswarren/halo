#!/usr/bin/env python
"""Inkling 2's fused block attention residual: the Triton kernels under Triton's interpreter against the patched
matmul forward (outputs and the gradients of the block states, the partial state and the queries), and the patched
block and message residuals routing CUDA inputs to them."""

from types import SimpleNamespace

import pytest
import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopBlockAttentionResidual,
    Inkling2LoopMessageAttentionResidual,
)

from halo.models.families import inkling2 as inkling2_family
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "BLOCK_RESIDUAL_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from types import SimpleNamespace
import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual
from halo.kernels.block_attention_residual import block_attention_residual
from halo.models.families.inkling2 import _block_attention_residual_forward

findings = []
hidden = 72  # off the kernel's 128-wide hidden tile
for blocks, queries, block_dtype, partial_dtype in (
    (0, 1, torch.float32, torch.float32),
    (1, 3, torch.float32, torch.float32),
    (8, 4, torch.float32, torch.float32),
    # The model's layout: bf16 block states, an fp32 partial state inside the layer.
    (3, 1, torch.bfloat16, torch.float32),
):
    torch.manual_seed(blocks)
    module = Inkling2BlockAttentionResidual(SimpleNamespace(hidden_size=hidden, _attn_implementation="eager"), num_queries=queries)
    torch.nn.init.normal_(module.query, std=1.0)
    block_states = (torch.randn(2, 5, blocks, hidden) * 3).to(block_dtype)
    partial = (torch.randn(2, 5, hidden) * 3).to(partial_dtype)
    weights = torch.randn(2, 5, queries, hidden)
    results = []
    for fused in (False, True):
        b = block_states.clone().requires_grad_(True)
        p = partial.clone().requires_grad_(True)
        module.query.grad = None
        if fused:
            out = block_attention_residual(b, p, module.query.view(queries, hidden), module.norm.eps)
        else:
            out = torch.stack(_block_attention_residual_forward(module, b, p), dim=-2)
        (out * weights).sum().backward()
        grad_b = b.grad if blocks else torch.zeros(0)
        results.append((out.detach(), grad_b, p.grad, module.query.grad.clone()))
    tolerance = 1e-5 if block_dtype == torch.float32 else 2e-2
    for name, want, got in zip(("out", "block grad", "partial grad", "query grad"), *results):
        if want.dtype != got.dtype:
            findings.append(f"{{blocks}} blocks, {{queries}} queries: {{name}} dtype {{got.dtype}}, not {{want.dtype}}")
        elif not torch.allclose(got.float(), want.float(), rtol=tolerance, atol=tolerance):
            findings.append(
                f"{{blocks}} blocks, {{queries}} queries, {{block_dtype}}: {{name}} differs by "
                f"{{(got.float() - want.float()).abs().max():.2e}}"
            )
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_the_matmul_residual():
    """Zero, one and the full eight blocks; one, three and four queries; fp32 and the model's bf16 block states."""
    assert probe_findings(_PROBE, _MARKER) == []


def _record(monkeypatch):
    calls = []

    def fused(block_states, partial, queries, eps):
        calls.append((tuple(queries.shape), eps))
        return torch.zeros(*partial.shape[:-1], queries.shape[0], partial.shape[-1])

    monkeypatch.setattr(inkling2_family, "block_attention_residual", fused)
    return calls


def test_cuda_inputs_take_the_fused_block_residual(monkeypatch):
    calls = _record(monkeypatch)
    config = SimpleNamespace(hidden_size=8, _attn_implementation="eager")
    module = Inkling2LoopBlockAttentionResidual(config, num_queries=3)
    outputs = inkling2_family._block_attention_residual_forward(
        module, torch.zeros(1, 2, 1, 8).as_subclass(CudaLike), torch.zeros(1, 2, 8).as_subclass(CudaLike)
    )
    assert calls == [((3, 8), module.norm.eps)] and len(outputs) == 3


def test_cuda_inputs_take_the_fused_message_residual(monkeypatch):
    """The looped layer's four queries, at its own index."""
    calls = _record(monkeypatch)
    config = SimpleNamespace(
        hidden_size=8, loop_layer_index_start=6, loop_layer_index_end=18, _attn_implementation="eager"
    )
    module = Inkling2LoopMessageAttentionResidual(config)
    out = inkling2_family._message_attention_residual_forward(
        module, torch.zeros(1, 2, 1, 8).as_subclass(CudaLike), torch.zeros(1, 2, 8).as_subclass(CudaLike), 5
    )
    assert calls == [((4, 8), module.norm.eps)] and out.shape == (1, 2, 4, 8)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
