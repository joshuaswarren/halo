#!/usr/bin/env python
"""Muse Glimmer's patched RMS norms at the release's widths on CUDA against upstream (the ``1 + w`` sandwich norm and
the weightless query norm in the attention's transposed layout), output and input gradient, and no norm kernel compile
after the load-time warm-up whatever the sequence length."""

import torch
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.kernels import offset_rms_norm
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches, warm_muse_glimmer_norms
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

CENTERED_FORWARD = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm.forward
PLAIN_FORWARD = modeling_muse_glimmer.MuseGlimmerRMSNorm.forward
CONFIG = MuseGlimmerTextConfig()
HIDDEN, HEADS, HEAD_DIM = CONFIG.hidden_size, CONFIG.num_attention_heads, CONFIG.head_dim


def _centered():
    norm = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm(HIDDEN, eps=CONFIG.rms_norm_eps)
    torch.nn.init.normal_(norm.weight, std=0.5)
    return norm.cuda().bfloat16().requires_grad_(False)


def _compare(name, norm, x, upstream):
    results = []
    for forward in (type(norm).forward, upstream):
        leaf = x.clone().requires_grad_(True)
        out = forward(norm, leaf)
        (out.float() * torch.linspace(-1, 1, out.numel(), device="cuda").view_as(out)).sum().backward()
        results.append((out.detach(), leaf.grad))
    for part, got, want in zip(("out", "input grad"), *results, strict=True):
        assert got.stride() == want.stride(), f"{name} {part}: strides {got.stride()} against {want.stride()}"
        err = ((got.float() - want.float()).abs().max() / want.float().abs().max()).item()
        log(f"  {name} {part}: max error over max magnitude {err:.2e}")
        assert err < 1e-2, f"{name} {part} differs: {err:.2e}"


def test_matches_upstream():
    apply_muse_glimmer_patches()
    torch.manual_seed(0)
    _compare(
        "centered",
        _centered(),
        torch.randn(1, 1000, HIDDEN, device="cuda", dtype=torch.bfloat16) * 4,
        CENTERED_FORWARD,
    )
    query = torch.randn(1, 1000, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    qk = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=CONFIG.rms_norm_eps, with_scale=False)
    _compare("query", qk, query, PLAIN_FORWARD)
    print("  fused norms match upstream PASS")


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = CONFIG
        self.norm = _centered()
        self.qk_norm = modeling_muse_glimmer.MuseGlimmerRMSNorm(eps=CONFIG.rms_norm_eps, with_scale=False)
        self.embed = torch.nn.Embedding(4, HIDDEN, device="cuda", dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed


def _compiled_binaries() -> int:
    device = torch.cuda.current_device()
    kernels = (offset_rms_norm._fwd_kernel, offset_rms_norm._bwd_kernel)
    return sum(len(k.device_caches[device][0]) for k in kernels)


def test_no_call_compiles_after_the_warm_up():
    """Frozen weights as under LoRA, states taking a gradient, lengths of every divisibility class."""
    apply_muse_glimmer_patches()
    model = _Model()
    for kernel in (offset_rms_norm._fwd_kernel, offset_rms_norm._bwd_kernel):
        kernel.device_caches.clear()
    warm_muse_glimmer_norms(model)
    warm = _compiled_binaries()
    for seq in (1, 16, 17, 1024, 8191):
        x = torch.randn(1, seq, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        model.norm(x).float().sum().backward()
        q = torch.randn(1, seq, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        model.qk_norm(q.transpose(1, 2)).float().sum().backward()
    assert _compiled_binaries() == warm, "a call compiled a binary the warm-up missed"
    print("  no call compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="muse_glimmer_norms", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_upstream", test_matches_upstream)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
