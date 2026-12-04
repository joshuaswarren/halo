#!/usr/bin/env python
"""Muse Glimmer's patched dense MLP: the upstream forward on CPU, the fused GLU combine on CUDA inputs, the eager product
for an activation no kernel computes, and the family patch installing it."""

import pytest
import torch
from transformers.activations import ACT2FN
from transformers.models.muse_glimmer import modeling_muse_glimmer
from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerTextConfig

from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import muse_glimmer
from tests.common.fake_cuda import CudaLike
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG

UPSTREAM_MLP_FORWARD = modeling_muse_glimmer.MuseGlimmerTextMLP.forward
CONFIG = MuseGlimmerTextConfig(**TINY_MUSE_GLIMMER_TEXT_CONFIG)


def _mlp() -> modeling_muse_glimmer.MuseGlimmerTextMLP:
    torch.manual_seed(0)
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP(CONFIG)
    for parameter in mlp.parameters():
        torch.nn.init.normal_(parameter, std=0.2)
    return mlp


def test_the_family_patch_installs_the_mlp():
    apply_family_patches(CONFIG, None)
    assert modeling_muse_glimmer.MuseGlimmerTextMLP.forward is muse_glimmer._mlp_forward


def test_cpu_states_take_the_upstream_forward_bit_for_bit():
    muse_glimmer.apply_muse_glimmer_patches()
    mlp, x = _mlp(), torch.randn(2, 5, CONFIG.hidden_size, requires_grad=True)
    got = mlp(x)
    got.square().sum().backward()
    got_grads = [x.grad.clone(), *(p.grad.clone() for p in mlp.parameters())]
    x.grad = None
    mlp.zero_grad()
    want = UPSTREAM_MLP_FORWARD(mlp, x)
    want.square().sum().backward()
    assert torch.equal(got, want)
    for got_grad, want_grad in zip(got_grads, [x.grad, *(p.grad for p in mlp.parameters())], strict=True):
        assert torch.equal(got_grad, want_grad)


def _combined(monkeypatch, act_fn: str) -> list:
    calls = []

    def fused(gate, up):
        calls.append((tuple(gate.shape), tuple(up.shape)))
        return gate

    silu = muse_glimmer.resolve_fused_glu_mul
    monkeypatch.setattr(muse_glimmer, "resolve_fused_glu_mul", lambda act: fused if silu(act) is not None else None)
    muse_glimmer.apply_muse_glimmer_patches()
    mlp = _mlp()
    mlp.act_fn = ACT2FN[act_fn]
    mlp(torch.zeros(1, 3, CONFIG.hidden_size).as_subclass(CudaLike))
    return calls


def test_a_silu_mlp_hands_both_halves_to_the_fused_combine(monkeypatch):
    width = CONFIG.intermediate_size
    assert _combined(monkeypatch, "silu") == [((1, 3, width), (1, 3, width))]


def test_an_activation_no_kernel_computes_keeps_the_eager_product(monkeypatch):
    assert _combined(monkeypatch, "relu") == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
