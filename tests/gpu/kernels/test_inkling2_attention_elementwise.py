#!/usr/bin/env python
"""Inkling 2's fused attention elementwise ops on CUDA at Inkling-2-Mini's widths against upstream's modules on the
CPU, and no kernel compile after the load-time warm-up whatever the token count."""

import copy

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.kernels import inkling2_attention_elementwise as fused
from halo.models.families.inkling2 import apply_inkling2_patches, warm_attention_elementwise
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

CONFIG = Inkling2LoopTextConfig(hidden_size=2304)
HEADS, HEAD_DIM, D_REL, SEQ = 24, 128, 16, 513


def _run(module, *inputs):
    module.zero_grad()
    leaf = inputs[0].clone().requires_grad_(True)
    out = module(leaf, *inputs[1:])
    weights = torch.randn(out.shape, generator=torch.Generator().manual_seed(1)).to(out.device)
    (out.float() * weights).sum().backward()
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    return [out.detach(), leaf.grad, *grads]


def _compare(name, module, *inputs):
    expected = _run(module, *inputs)
    cuda_module = copy.deepcopy(module).cuda()
    actual = _run(cuda_module, *(t.cuda() for t in inputs))
    for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
        err = ((got.float().cpu() - want.float()).abs().max() / want.float().abs().max().clamp(min=1.0)).item()
        log(f"  {name} tensor {index}: max error over max magnitude {err:.2e}")
        assert got.dtype == want.dtype, f"{name} tensor {index}: {got.dtype} against {want.dtype}"
        assert err < 1e-2, f"{name} tensor {index} differs: {err:.2e}"


def test_matches_upstream():
    apply_inkling2_patches()
    torch.manual_seed(0)
    states = (torch.randn(1, SEQ, HEADS, HEAD_DIM) * torch.linspace(0.05, 0.5, SEQ).view(1, SEQ, 1, 1)).bfloat16()
    threshold = CONFIG.qk_l2_clip_threshold
    _compare("key clip", loop_modeling.Inkling2LoopL2Clip(threshold), states)
    scaled = loop_modeling.Inkling2LoopScaledL2Clip(HEADS, HEAD_DIM, threshold)
    torch.nn.init.uniform_(scaled.scale, 0.5, 1.5)
    _compare("query clip", scaled, states)
    logged = loop_modeling.Inkling2LoopLogScaledL2Clip(CONFIG, HEADS, D_REL, CONFIG.rel_l2_clip_threshold)
    torch.nn.init.uniform_(logged.scale, 0.5, 1.5)
    relative = (torch.randn(1, SEQ, HEADS, D_REL) * 3).bfloat16()
    _compare("relative clip", logged, relative, torch.arange(SEQ).unsqueeze(0) * 20)
    projection = loop_modeling.Inkling2LoopGatedOutputProjection(CONFIG, HEADS, HEAD_DIM).bfloat16()
    _compare(
        "output gate",
        projection,
        torch.randn(1, SEQ, HEADS * HEAD_DIM).bfloat16(),
        torch.randn(1, SEQ, 2304).bfloat16(),
    )
    print("  fused attention elementwise ops match upstream PASS")


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.query = loop_modeling.Inkling2LoopScaledL2Clip(HEADS, HEAD_DIM, 1.0)
        self.relative = loop_modeling.Inkling2LoopLogScaledL2Clip(CONFIG, HEADS, D_REL, 1.0)
        self.key = loop_modeling.Inkling2LoopKeyValueProjection(CONFIG, 8, HEAD_DIM, 0, conv_idx=0, is_key=True)
        self.gate = loop_modeling.Inkling2LoopGatedOutputProjection(CONFIG, HEADS, HEAD_DIM)
        self.embed = torch.nn.Embedding(4, 2304)
        self.cuda().bfloat16().requires_grad_(False)

    def get_input_embeddings(self):
        return self.embed


def test_no_call_compiles_after_the_warm_up():
    """Frozen scales and projections, as under LoRA; token counts of every divisibility class."""
    apply_inkling2_patches()
    model = _Model()
    kernels = (fused._l2_clip_fwd_kernel, fused._l2_clip_bwd_kernel)
    kernels += (fused._sigmoid_gate_fwd_kernel, fused._sigmoid_gate_bwd_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_attention_elementwise(model)
    warm = [_compiled_binaries(kernel) for kernel in kernels]

    def states(seq, *shape):
        return torch.randn(1, seq, *shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    for seq in (1, 16, 17, 1000):
        positions = torch.arange(seq, device="cuda").unsqueeze(0)
        model.query(states(seq, HEADS, HEAD_DIM)).float().sum().backward()
        model.relative(states(seq, HEADS, D_REL), positions).float().sum().backward()
        model.key.norm(states(seq, 8, HEAD_DIM)).float().sum().backward()
        model.gate(states(seq, HEADS * HEAD_DIM), states(seq, 2304)).float().sum().backward()
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a call compiled a binary the warm-up missed"
    print("  no call compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="inkling2_attention_elementwise", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_upstream", test_matches_upstream)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
