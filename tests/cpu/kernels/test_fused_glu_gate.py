"""The fused-GLU enable gate: the eager combine carries sm100 (B200) because the kernel's sm100 compilation drifts
first-step loss (measured 1.2898 fused against 1.2759 eager); sm120 and sm90 keep the fused path."""

from __future__ import annotations

import pytest
import torch

from halo.kernels.fused_glu import fused_glu_enabled

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


@pytest.mark.parametrize("capability", [(9, 0), (12, 0)])
def test_fused_enabled_on_sm90_and_sm120(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.delenv("HALO_FUSED_GLU", raising=False)
    assert fused_glu_enabled() is True


def test_eager_on_sm100(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (10, 0))
    monkeypatch.delenv("HALO_FUSED_GLU", raising=False)
    assert fused_glu_enabled() is False


def test_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("HALO_FUSED_GLU", raising=False)
    # The env-only behavior of a CUDA-less host is unchanged: no capability probe, no raise.
    assert fused_glu_enabled() is True
