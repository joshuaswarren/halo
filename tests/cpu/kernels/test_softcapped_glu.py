#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU as a fused combine: the EP layer latches the kernel at the module's own caps, a
module computing anything else keeps its forward, and the kernels' arithmetic is the module's forward and its
autograd backward."""

import torch
import torch.nn as nn
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul
from tests.common.parallelism import single_process_ep_config

E, H, M, K = 4, 16, 8, 2
GATE_SOFTCAP, UP_SOFTCAP = 0.5, 0.3


def _config(**overrides) -> Inkling2TextConfig:
    values = {
        "hidden_size": H,
        "moe_intermediate_size": M,
        "n_routed_experts": E,
        "num_experts_per_tok": K,
        "mlp_gate_softcap": GATE_SOFTCAP,
        "mlp_up_softcap": UP_SOFTCAP,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "vocab_size": 32,
    }
    return Inkling2TextConfig(**(values | overrides))


def test_the_layer_latches_the_fused_combine_at_the_modules_caps():
    block = Inkling2SparseMoeBlock(_config())
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.2)
    layer = EPInkling2MoELayer(block, single_process_ep_config(E))
    assert layer._fused_glu_mul == GluCombine.softcapped_silu(GATE_SOFTCAP, UP_SOFTCAP)
    assert layer._glu_combine_name() == "softcapped_silu"


def test_the_combine_is_the_upstream_module_bit_for_bit_off_cuda():
    """Off CUDA the combine runs its eager form, which must be the module's own arithmetic."""
    act = Inkling2SoftcappedSwiGLU(_config())
    gate, up = (torch.randn(64, M, generator=torch.Generator().manual_seed(seed)).bfloat16() * 2 for seed in (0, 1))
    assert torch.equal(resolve_softcapped_glu_mul(act)(gate, up), act(gate, up))


class _CapsSwapped(Inkling2SoftcappedSwiGLU):
    def forward(self, gate, up):
        return super().forward(up, gate)


def test_a_module_computing_another_function_keeps_its_own_forward():
    """The caps alone would latch the kernel onto a module whose arithmetic changed upstream."""
    act = _CapsSwapped(_config())
    assert resolve_softcapped_glu_mul(act) == act.forward


def _kernel_math(gate, up, dout, gate_softcap, up_softcap):
    """The kernel pair's arithmetic in float64 (libdevice's tanh does not run under Triton's interpreter); deliberately
    not written in terms of the eager reference, which is the contract it is checked against. The Triton body is
    ``tests/gpu/kernels/test_fused_glu.py``'s."""
    tanh_gate, tanh_up = torch.tanh(gate / gate_softcap), torch.tanh(up / up_softcap)
    capped_gate, s, capped_up = tanh_gate * gate_softcap, torch.sigmoid(gate), tanh_up * up_softcap
    out = capped_gate * s * capped_up
    dgate = dout * capped_up * s * ((1.0 - tanh_gate * tanh_gate) + capped_gate * (1.0 - s))
    dup = dout * capped_gate * s * (1.0 - tanh_up * tanh_up)
    return out, dgate, dup


def test_the_kernel_arithmetic_is_the_modules_forward_and_autograd_backward():
    """Scale 3 against caps under 1 saturates both tanh on most entries, where a wrong derivative term shows."""
    generator = torch.Generator().manual_seed(0)
    gate, up, dout = (torch.randn(64, M, generator=generator, dtype=torch.float64) * 3 for _ in range(3))
    out, dgate, dup = _kernel_math(gate, up, dout, GATE_SOFTCAP, UP_SOFTCAP)
    act = Inkling2SoftcappedSwiGLU(_config())
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    # The module rounds through fp32 whatever the input dtype, hence the tolerance.
    expected = act(eager_gate, eager_up)
    expected.backward(dout)
    torch.testing.assert_close(out, expected.detach(), rtol=0, atol=1e-6)
    torch.testing.assert_close(dgate, eager_gate.grad, rtol=0, atol=1e-6)
    torch.testing.assert_close(dup, eager_up.grad, rtol=0, atol=1e-6)


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-v"]))
