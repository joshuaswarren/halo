#!/usr/bin/env python
"""The adaptive checkpoint wrap: above the free-VRAM line a checkpointed call runs the function directly, below it
the checkpoint applies. CPU tests stub ``torch.cuda``'s availability and free-memory probes."""

import torch

from halo.models.gradient_checkpointing import (
    _adaptive_checkpoint,
    _adaptive_skip_free_bytes,
    _adaptive_skip_max_elems,
)

GiB = 1 << 30


def _patch_free(monkeypatch, free_bytes):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_a: (free_bytes, 96 * GiB))


def test_above_the_line_runs_the_function_directly(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    assert wrapped(lambda *a: "direct", torch.empty(4)) == "direct"
    assert calls == []


def test_below_the_line_delegates_to_the_checkpoint(monkeypatch):
    _patch_free(monkeypatch, 4 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    assert wrapped(lambda *a: "through", torch.empty(4)) == "through"
    assert calls == ["inner"]


def test_no_grad_calls_never_skip(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    with torch.no_grad():
        assert wrapped(lambda *a: "through", torch.empty(4)) == "through"
    assert calls == ["inner"]


def test_no_cuda_delegates(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    assert wrapped(lambda *a: "through", torch.empty(4)) == "through"
    assert calls == ["inner"]


def test_wrapping_is_idempotent(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    inner = lambda fn, *a, **k: fn(*a, **k)
    once = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    assert _adaptive_checkpoint(once, 12 * GiB, 6_000_000) is once


def test_threshold_reads_the_env(monkeypatch):
    monkeypatch.setenv("HALO_CKPT_SKIP_FREE_GIB", "24")
    assert _adaptive_skip_free_bytes() == 24 * GiB
    monkeypatch.setenv("HALO_CKPT_SKIP_FREE_GIB", "junk")
    assert _adaptive_skip_free_bytes() == 12 * GiB
    monkeypatch.delenv("HALO_CKPT_SKIP_FREE_GIB")
    assert _adaptive_skip_free_bytes() == 12 * GiB


def test_input_over_the_elements_line_keeps_the_checkpoint(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    big = torch.empty(2_400, 2_500)
    assert wrapped(lambda *a: "through", big) == "through"
    assert calls == ["inner"]
    calls.clear()
    small = torch.empty(2_400, 2_400)
    assert wrapped(lambda *a: "direct", small) == "direct"
    assert calls == []


def test_non_tensor_first_arg_never_skips(monkeypatch):
    _patch_free(monkeypatch, 64 * GiB)
    calls = []
    inner = lambda fn, *a, **k: calls.append("inner") or fn(*a, **k)
    wrapped = _adaptive_checkpoint(inner, 12 * GiB, 6_000_000)
    assert wrapped(lambda *a: "through", "not-a-tensor") == "through"
    assert calls == ["inner"]


def test_elements_threshold_reads_the_env(monkeypatch):
    monkeypatch.setenv("HALO_CKPT_SKIP_MAX_ELEMS", "12345")
    assert _adaptive_skip_max_elems() == 12_345
    monkeypatch.setenv("HALO_CKPT_SKIP_MAX_ELEMS", "junk")
    assert _adaptive_skip_max_elems() == 25_000_000
    monkeypatch.delenv("HALO_CKPT_SKIP_MAX_ELEMS")
    assert _adaptive_skip_max_elems() == 25_000_000
