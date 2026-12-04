#!/usr/bin/env python
"""Muse Glimmer's patched dense MLP at the release's widths on CUDA against the upstream forward, output and gradients,
and no GLU kernel compile after the load-time warm-up whatever the sequence length."""

import copy

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels import fused_glu
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_mlp
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
CONFIG = MuseGlimmerTextConfig()  # the release's 6656 hidden and 19968 intermediate widths


def _mlp() -> modeling_muse_glimmer.MuseGlimmerTextMLP:
    torch.manual_seed(0)
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP(CONFIG)
    for parameter in mlp.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    return mlp.cuda().bfloat16()


def _run(mlp, forward, x, weights):
    mlp.zero_grad()
    x = x.clone().requires_grad_(True)
    out = forward(mlp, x)
    (out.float() * weights).sum().backward()
    return [out.detach(), x.grad, *(p.grad for p in mlp.parameters())]


def test_matches_the_upstream_forward():
    apply_muse_glimmer_patches()
    mlp = _mlp()
    x = torch.randn(1, 1000, CONFIG.hidden_size, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(1, 1000, CONFIG.hidden_size, device="cuda")
    fused = _run(mlp, modeling_muse_glimmer.MuseGlimmerTextMLP.forward, x, weights)
    eager = _run(copy.deepcopy(mlp), UPSTREAM_MLP_FORWARD, x, weights)
    for part, (got, want) in enumerate(zip(fused, eager, strict=True)):
        err = ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()
        log(f"  tensor {part}: max error over max magnitude {err:.2e}")
        assert err < 2e-2, f"tensor {part} differs: {err:.2e}"
    print("  fused MLP matches upstream PASS")


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _mlp().requires_grad_(False)
        self.embed = torch.nn.Embedding(4, CONFIG.hidden_size, device="cuda", dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    return sum(len(k.device_caches[device][0]) for k in (fused_glu._glu_fwd_kernel, fused_glu._glu_bwd_kernel))


def test_no_call_compiles_after_the_warm_up():
    """Frozen projections as under LoRA, states taking a gradient, lengths of every divisibility class."""
    apply_muse_glimmer_patches()
    model = _Model()
    for kernel in (fused_glu._glu_fwd_kernel, fused_glu._glu_bwd_kernel):
        kernel.device_caches.clear()
    warm_muse_glimmer_mlp(model)
    warm = _compiled_binaries()
    for seq in (1, 16, 17, 1024, 8191):
        x = torch.randn(1, seq, CONFIG.hidden_size, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        model.mlp(x).float().sum().backward()
    assert _compiled_binaries() == warm, "a call compiled a binary the warm-up missed"
    print("  no call compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_mlp", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_upstream_forward", test_matches_the_upstream_forward)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
