#!/usr/bin/env python
"""The adaptive checkpoint wrap: above the free-VRAM line a checkpointed call runs the function directly, below it
the checkpoint applies. CPU tests stub ``torch.cuda``'s availability and free-memory probes."""

import torch

from halo.models.gradient_checkpointing import _adaptive_checkpoint, _adaptive_skip_free_bytes

GiB = 1 << 30


def _patch_free(monkeypatch, free_bytes):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (free_bytes, 96 * GiB))


def test_above_the_line_runs_the_function_directly(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB)
    assert wrapped(lambda: "direct") == "direct"
    assert calls == []


def test_below_the_line_delegates_to_the_checkpoint(monkeypatch):
    _patch_free(monkeypatch, 4 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB)
    assert wrapped(lambda: "through") == "through"
    assert calls == ["inner"]


def test_no_grad_calls_never_skip(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB)
    with torch.no_grad():
        assert wrapped(lambda: "through") == "through"
    assert calls == ["inner"]


def test_no_cuda_delegates(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB)
    assert wrapped(lambda: "through") == "through"
    assert calls == ["inner"]


def test_wrapping_is_idempotent(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    inner = lambda fn, *a, **k: fn(*a, **k)
    once = _adaptive_checkpoint(inner, 12 * GiB)
    assert _adaptive_checkpoint(once, 12 * GiB) is once


def test_threshold_reads_the_env(monkeypatch):
    monkeypatch.setenv("HALO_CKPT_SKIP_FREE_GIB", "24")
    assert _adaptive_skip_free_bytes() == 24 * GiB
    monkeypatch.setenv("HALO_CKPT_SKIP_FREE_GIB", "junk")
    assert _adaptive_skip_free_bytes() == 20 * GiB
    monkeypatch.delenv("HALO_CKPT_SKIP_FREE_GIB")
    assert _adaptive_skip_free_bytes() == 20 * GiB
