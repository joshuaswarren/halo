#!/usr/bin/env python
"""The stacked aux-loss pass reproduces transformers' per-layer ``load_balancing_loss_func`` values
(masked and unmasked) and falls back to it above the element budget or on ragged tuples."""

import torch
from transformers.models.gpt_oss.modeling_gpt_oss import load_balancing_loss_func

from halo.models.moe import aux_loss_batching
from halo.models.moe.aux_loss_batching import _batched_load_balancing_loss_func


def _logits(layers=4, tokens=96, experts=8, dtype=torch.bfloat16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(tokens, experts, generator=g, dtype=dtype) for _ in range(layers))


def test_batched_matches_upstream_unmasked():
    logits = _logits()
    ref = load_balancing_loss_func(logits, 8, top_k=2)
    out = _batched_load_balancing_loss_func(load_balancing_loss_func, logits, 8, top_k=2)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_batched_matches_upstream_masked():
    logits = _logits()
    mask = (torch.arange(96) % 3 != 0).reshape(4, 24).long()
    ref = load_balancing_loss_func(logits, 8, top_k=2, attention_mask=mask)
    out = _batched_load_balancing_loss_func(load_balancing_loss_func, logits, 8, top_k=2, attention_mask=mask)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_none_and_scalar_pass_through():
    assert _batched_load_balancing_loss_func(load_balancing_loss_func, None, 8) == 0
    assert _batched_load_balancing_loss_func(load_balancing_loss_func, 0, 8) == 0


def test_ragged_tuple_falls_back():
    logits = _logits() + (torch.randn(48, 8, dtype=torch.bfloat16),)
    ref = load_balancing_loss_func(logits, 8, top_k=2)
    out = _batched_load_balancing_loss_func(load_balancing_loss_func, logits, 8, top_k=2)
    # Upstream's per-layer loop accepts ragged T; the batched path defers to it.
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_element_budget_falls_back(monkeypatch):
    monkeypatch.setattr(aux_loss_batching, "_STACKED_ELEMENT_BUDGET", 1)
    logits = _logits()
    ref = load_balancing_loss_func(logits, 8, top_k=2)
    out = _batched_load_balancing_loss_func(load_balancing_loss_func, logits, 8, top_k=2)
    torch.testing.assert_close(out, ref, rtol=1e-4, atol=1e-5)


def test_patch_is_idempotent_and_intercepts():
    import types

    module = types.ModuleType("probe_module")
    module.load_balancing_loss_func = load_balancing_loss_func
    aux_loss_batching.patch_batched_aux_loss(module, "probe")
    first = module.load_balancing_loss_func
    aux_loss_batching.patch_batched_aux_loss(module, "probe")
    assert module.load_balancing_loss_func is first
    logits = _logits()
    ref = load_balancing_loss_func(logits, 8, top_k=2)
    torch.testing.assert_close(module.load_balancing_loss_func(logits, 8, 2), ref, rtol=1e-4, atol=1e-5)
