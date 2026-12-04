#!/usr/bin/env python
"""Inkling-2-Mini's fused message gate: the Triton kernels under Triton's interpreter, around the module's own three
projections, against the patched eager forward (output and the gradients of the hidden states, the message and every
projection weight), and the patch routing CUDA inputs to them."""

import pytest
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.models.families import inkling2 as inkling2_family
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_MARKER = "MESSAGE_GATE_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate
from halo.kernels.message_gate import message_gate_input, message_gate_mix
from halo.models.families.inkling2 import _message_gate_forward

findings = []
for weight_dtype, tolerance in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):
    torch.manual_seed(0)
    # A width off a power of two, so the row tile is masked.
    gate = Inkling2LoopMessageGate(Inkling2LoopTextConfig(hidden_size=72, loop_gate_rank=8)).to(weight_dtype)
    for parameter in gate.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    hidden, message, weights = (torch.randn(2, 5, 72) * 3 for _ in range(3))
    results = []
    for fused in (False, True):
        gate.zero_grad()
        h, m = hidden.clone().requires_grad_(True), message.clone().requires_grad_(True)
        if fused:
            # The patch's CUDA branch, on CPU tensors.
            gate_hidden = gate.down_proj(message_gate_input(h, m, gate.norm.eps, gate.down_proj.weight.dtype))
            forget = gate.forget_gate_proj(gate_hidden.to(gate.forget_gate_proj.weight.dtype))
            gain = gate.message_gate_proj(gate_hidden.to(gate.message_gate_proj.weight.dtype))
            out = message_gate_mix(h, m, forget, gain)
        else:
            out = _message_gate_forward(gate, h, m)
        (out * weights).sum().backward()
        results.append([out.detach(), h.grad, m.grad] + [p.grad.clone() for p in gate.parameters()])
    names = ["out", "hidden grad", "message grad"] + [name + " grad" for name, _ in gate.named_parameters()]
    for name, want, got in zip(names, *results):
        if want.dtype != got.dtype:
            findings.append(f"{{weight_dtype}} {{name}}: {{got.dtype}}, not {{want.dtype}}")
        scale = max(want.float().abs().max().item(), 1.0)
        if (got.float() - want.float()).abs().max().item() > tolerance * scale:
            findings.append(
                f"{{weight_dtype}} {{name}} differs by {{(got.float() - want.float()).abs().max():.2e}} at scale {{scale:.2e}}"
            )
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_the_eager_gate():
    """fp32 projections and the run's bf16 ones; the gradients reach every projection weight."""
    assert probe_findings(_PROBE, _MARKER) == []


def test_cuda_inputs_take_the_fused_kernels(monkeypatch):
    calls = []

    def gate_input(hidden, message, eps, dtype):
        calls.append(("input", eps, dtype))
        return torch.zeros(*hidden.shape[:-1], 2 * hidden.shape[-1])

    def mix(hidden, message, forget, gain):
        calls.append(("mix", forget.shape, gain.shape))
        return torch.zeros(hidden.shape)

    monkeypatch.setattr(inkling2_family, "message_gate_input", gate_input)
    monkeypatch.setattr(inkling2_family, "message_gate_mix", mix)
    gate = Inkling2LoopMessageGate(Inkling2LoopTextConfig(hidden_size=8, loop_gate_rank=4))
    hidden, message = (torch.zeros(1, 3, 8).as_subclass(CudaLike) for _ in range(2))
    inkling2_family._message_gate_forward(gate, hidden, message)
    assert calls == [("input", gate.norm.eps, torch.float32), ("mix", (1, 3, 8), (1, 3, 8))]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
