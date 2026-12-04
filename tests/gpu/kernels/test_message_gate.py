#!/usr/bin/env python
"""Inkling-2-Mini's fused message gate on CUDA at its width against the patched eager gate on the CPU, and no kernel
compile after the load-time warm-up."""

import copy

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels import message_gate as fused
from halo.models.families.inkling2 import _message_gate_forward, warm_message_gate
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

CONFIG = Inkling2LoopTextConfig(hidden_size=2304, loop_gate_rank=64)


def _gate(dtype: torch.dtype) -> Inkling2LoopMessageGate:
    torch.manual_seed(0)
    gate = Inkling2LoopMessageGate(CONFIG).to(dtype)
    for parameter in gate.parameters():
        torch.nn.init.normal_(parameter, std=0.05)
    return gate


def _run(gate, hidden, message, weights):
    gate.zero_grad()
    h, m = hidden.clone().requires_grad_(True), message.clone().requires_grad_(True)
    out = _message_gate_forward(gate, h, m)
    (out * weights).sum().backward()
    return [out.detach(), h.grad, m.grad] + [p.grad.clone() for p in gate.parameters()]


def test_matches_the_eager_gate():
    for dtype, tolerance in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
        gate = _gate(dtype)
        hidden, message, weights = (torch.randn(1, 257, 2304) * 3 for _ in range(3))
        expected = _run(gate, hidden, message, weights)
        cuda_gate = copy.deepcopy(gate).cuda()
        actual = _run(cuda_gate, hidden.cuda(), message.cuda(), weights.cuda())
        names = ["out", "hidden grad", "message grad"] + [name + " grad" for name, _ in gate.named_parameters()]
        for name, got, want in zip(names, actual, expected, strict=True):
            err = ((got.float().cpu() - want.float()).abs().max() / want.float().abs().max().clamp(min=1.0)).item()
            log(f"  {dtype} {name}: max error over max magnitude {err:.2e}")
            assert got.dtype == want.dtype, f"{name}: {got.dtype} against {want.dtype}"
            assert err < tolerance, f"{dtype} {name} differs: {err:.2e}"
    print("  fused message gate matches the eager gate PASS")


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_no_call_compiles_after_the_warm_up():
    """A training step's gates: fp32 hidden states and messages, bf16 projections, any row count."""
    model = torch.nn.ModuleList([_gate(torch.bfloat16)]).cuda()
    kernels = (fused._norm_pair_fwd_kernel, fused._norm_pair_bwd_kernel, fused._mix_fwd_kernel, fused._mix_bwd_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_message_gate(model)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for rows in (1, 17, 1024):
        hidden, message = (torch.randn(1, rows, 2304, device="cuda", requires_grad=True) for _ in range(2))
        _message_gate_forward(model[0], hidden, message).sum().backward()
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a call compiled a binary the warm-up missed"
    print("  no call compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_eager_gate", test_matches_the_eager_gate)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
