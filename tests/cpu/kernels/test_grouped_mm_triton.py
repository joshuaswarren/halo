#!/usr/bin/env python
"""The compute-capability-12.x grouped GEMM: the Triton kernels under Triton's interpreter against one matmul per group,
and the gate that routes ``grouped_mm`` and its grads to them only where torch has no fused kernel."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as grouped_mm_module
from tests.common.fake_cuda import CudaLike
from tests.common.repo import probe_findings

_INTERPRETED_MARKER = "GROUPED_MM_TRITON_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_INTERPRETED_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.grouped_mm_triton import grouped_mm_rows, grouped_mm_weight_grad

findings = []
generator = torch.Generator().manual_seed(0)
# (counts per group, K, N): empty groups first, middle and last; groups spanning several row tiles; widths off the
# 64- and 128-wide column tiles.
cases = [
    ((0, 5, 70, 0, 1, 33, 0), 72, 136),
    ((3, 1, 2), 8, 16),
    ((140, 0, 300), 40, 280),
]
for counts, depth, width in cases:
    offs = torch.tensor(counts).cumsum(0).to(torch.int32)
    rows = int(offs[-1])
    a = torch.randn(rows, depth, generator=generator)
    b = torch.randn(len(counts), depth, width, generator=generator)
    grad = torch.randn(rows, width, generator=generator)
    starts = [0, *offs[:-1].tolist()]
    groups = list(zip(starts, offs.tolist()))
    expected = torch.cat([a[s:e] @ b[g] for g, (s, e) in enumerate(groups)])
    # The input gradient reads the weight transposed in place, as grouped_mm_grads hands it.
    expected_grad = torch.cat([grad[s:e] @ b[g].t() for g, (s, e) in enumerate(groups)])
    for wide in (False, True):
        got = grouped_mm_rows(a, b, offs, wide=wide)
        if not torch.allclose(got, expected, rtol=1e-5, atol=1e-4):
            findings.append(f"{{counts}} wide={{wide}}: forward differs by {{(got - expected).abs().max():.2e}}")
        got = grouped_mm_rows(grad, b.transpose(-2, -1), offs, wide=wide)
        if not torch.allclose(got, expected_grad, rtol=1e-5, atol=1e-4):
            findings.append(f"{{counts}} wide={{wide}}: input grad differs by {{(got - expected_grad).abs().max():.2e}}")
    expected = torch.stack([a[s:e].t() @ grad[s:e] for s, e in groups])
    got = grouped_mm_weight_grad(a, grad, offs)
    if not torch.allclose(got, expected, rtol=1e-5, atol=1e-4):
        findings.append(f"{{counts}}: weight grad differs by {{(got - expected).abs().max():.2e}}")
    if counts[0] == 0 and got[0].abs().max() != 0:
        findings.append(f"{{counts}}: an empty group's weight grad is not zero")
print("{_INTERPRETED_MARKER}" + "|".join(findings))
"""


def test_kernels_match_one_matmul_per_group():
    """Forward and the input gradient through a transposed weight view on both column tiles, and the weight gradient,
    with empty groups, groups spanning several row tiles, and widths off every tile edge."""
    assert probe_findings(_INTERPRETED_PROBE, _INTERPRETED_MARKER) == []


class _Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, name):
        def record(*args, **kwargs):
            self.calls.append(f"{name}:{'wide' if kwargs['wide'] else 'narrow'}" if "wide" in kwargs else name)
            first = args[0].as_subclass(torch.Tensor)
            return torch.zeros(1).as_subclass(CudaLike) if first.numel() else first

        return record


@pytest.mark.parametrize(
    ("capability", "dtype", "triton"),
    [
        ((12, 0), torch.bfloat16, True),
        ((12, 0), torch.float16, True),
        ((12, 0), torch.float32, False),
        ((10, 0), torch.bfloat16, False),
        ((9, 0), torch.bfloat16, False),
    ],
)
def test_only_half_precision_on_compute_capability_12_takes_the_triton_kernels(monkeypatch, capability, dtype, triton):
    """torch's fused bf16 kernel exists for 9.x and 10.x; every grouped GEMM elsewhere keeps torch's."""
    recorder = _Recorder()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(grouped_mm_module, "grouped_mm_rows", recorder("triton_rows"))
    monkeypatch.setattr(grouped_mm_module, "grouped_mm_weight_grad", recorder("triton_weight_grad"))
    monkeypatch.setattr(F, "grouped_mm", recorder("torch"))
    a, b, grad = (torch.ones(shape, dtype=dtype).as_subclass(CudaLike) for shape in ((4, 8), (2, 8, 8), (4, 8)))
    offs = torch.tensor([1, 4]).as_subclass(CudaLike)
    with torch.no_grad():
        grouped_mm_module.grouped_mm(a, b, offs=offs)
    grouped_mm_module.grouped_mm_grads(a, b, grad, offs, needs_a=True, needs_b=True)
    expected = ["triton_rows:narrow", "triton_rows:narrow", "triton_weight_grad"] if triton else ["torch"] * 3
    assert recorder.calls == expected


def test_no_offsets_keeps_torch(monkeypatch):
    """A batched (offset-free) grouped GEMM is torch's own path on every GPU."""
    recorder = _Recorder()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    monkeypatch.setattr(grouped_mm_module, "grouped_mm_rows", recorder("triton_rows"))
    monkeypatch.setattr(F, "grouped_mm", recorder("torch"))
    a = torch.ones(2, 4, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
    b = torch.ones(2, 8, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
    with torch.no_grad():
        grouped_mm_module.grouped_mm(a, b)
    assert recorder.calls == ["torch"]


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        (2 * grouped_mm_module.GROUPED_MM_SMALL_TILE_DIM, ["triton_rows:narrow", "triton_weight_grad"]),
        (2 * grouped_mm_module.GROUPED_MM_SMALL_TILE_DIM + 1, ["triton_rows:wide", "torch"]),
    ],
)
def test_groups_past_the_small_tile_take_the_wide_tile_and_torchs_weight_grad(monkeypatch, rows, expected):
    """Past ``GROUPED_MM_SMALL_TILE_DIM`` rows per group on average the rows kernel takes its wide tile, and the
    weight gradient, which trails torch's loop there, goes back to torch."""
    recorder = _Recorder()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    monkeypatch.setattr(grouped_mm_module, "grouped_mm_rows", recorder("triton_rows"))
    monkeypatch.setattr(grouped_mm_module, "grouped_mm_weight_grad", recorder("triton_weight_grad"))
    monkeypatch.setattr(F, "grouped_mm", recorder("torch"))
    a, grad = (torch.ones(rows, 8, dtype=torch.bfloat16).as_subclass(CudaLike) for _ in range(2))
    b = torch.ones(2, 8, 8, dtype=torch.bfloat16).as_subclass(CudaLike)
    offs = torch.tensor([1, rows]).as_subclass(CudaLike)
    grouped_mm_module.grouped_mm_grads(a, b, grad, offs, needs_a=True, needs_b=True)
    assert recorder.calls == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
