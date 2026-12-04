#!/usr/bin/env python
"""The fused PEFT LoRA ``Linear`` on CUDA at Muse Glimmer's MLP width with live dropout, against PEFT's forward from
the same seed (both draw ``native_dropout``, so the masks match): output and every gradient, eagerly and under a
non-reentrant checkpoint, whose recompute must draw the same mask."""

import copy

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.checkpoint import checkpoint

from halo.models import peft_lora_linear
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HIDDEN, WIDTH, RANK, TOKENS = 6656, 19968, 64, 1000


def _model():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(HIDDEN, WIDTH, bias=False))
    peft = get_peft_model(model, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.1, target_modules=["0"]))
    layer = peft.base_model.model[0]
    nn.init.normal_(layer.lora_B["default"].weight, std=0.02)
    return peft.cuda().bfloat16().train(), layer


def _step(peft, layer, x, weights, *, checkpointed: bool):
    for p in peft.parameters():
        p.grad = None
    leaf = x.clone().requires_grad_(True)
    torch.manual_seed(1)
    out = checkpoint(peft, leaf, use_reentrant=False) if checkpointed else peft(leaf)
    (out.float() * weights).sum().backward()
    return [out.detach(), leaf.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad]


def test_matches_peft_with_dropout():
    peft, layer = _model()
    x = torch.randn(1, TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(1, TOKENS, WIDTH, device="cuda")
    for checkpointed in (False, True):
        peft_lora_linear.patch_peft_lora_linear()
        assert peft_lora_linear._fused_adapter(layer, x, (), {}) == "default"
        fused = _step(peft, layer, x, weights, checkpointed=checkpointed)
        reference = copy.deepcopy(peft)
        reference_layer = reference.base_model.model[0]
        type(reference_layer).forward = peft_lora_linear.UPSTREAM_LORA_LINEAR_FORWARD
        try:
            upstream = _step(reference, reference_layer, x, weights, checkpointed=checkpointed)
        finally:
            peft_lora_linear.patch_peft_lora_linear()
        for part, (got, want) in enumerate(zip(fused, upstream, strict=True)):
            err = ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()
            log(f"  checkpointed={checkpointed} tensor {part}: max error over max magnitude {err:.2e}")
            assert err < 2e-2, f"checkpointed={checkpointed} tensor {part} differs: {err:.2e}"
    print("  fused LoRA linear matches PEFT with dropout PASS")


def test_matches_peft_with_upcast_adapters_under_autocast():
    """PEFT's default: a bf16 base, the adapters upcast to fp32, the step under bf16 autocast as the trainers run
    it. No dropout, so the two paths compute the same values."""
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(HIDDEN, WIDTH, bias=False)).cuda().bfloat16()
    peft = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, target_modules=["0"]))
    layer = peft.base_model.model[0]
    assert layer.lora_A["default"].weight.dtype == torch.float32
    nn.init.normal_(layer.lora_B["default"].weight, std=0.02)
    peft.train()
    x = torch.randn(1, TOKENS, HIDDEN, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(1, TOKENS, WIDTH, device="cuda")
    results = []
    for fused in (True, False):
        type(layer).forward = (
            peft_lora_linear._lora_linear_forward if fused else peft_lora_linear.UPSTREAM_LORA_LINEAR_FORWARD
        )
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                assert (peft_lora_linear._fused_adapter(layer, x, (), {}) == "default") or not fused
                results.append(_step(peft, layer, x, weights, checkpointed=False))
        finally:
            peft_lora_linear.patch_peft_lora_linear()
    for part, (got, want) in enumerate(zip(*results, strict=True)):
        assert got.dtype == want.dtype, f"tensor {part}: {got.dtype} against {want.dtype}"
        err = ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()
        log(f"  upcast adapters tensor {part}: max error over max magnitude {err:.2e}")
        assert err < 2e-2, f"upcast adapters tensor {part} differs: {err:.2e}"
    print("  fused LoRA linear matches PEFT with upcast adapters under autocast PASS")


@gpu_test_main(exact_world_size=1, prefix="peft_lora_linear", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_peft_with_dropout", test_matches_peft_with_dropout)
    record_check(checks, "matches_peft_with_upcast_adapters", test_matches_peft_with_upcast_adapters_under_autocast)
    return {"checks": checks}


if __name__ == "__main__":
    run()
