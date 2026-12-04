#!/usr/bin/env python
"""Inkling 2's banded relative-bias attention kernels under Triton's interpreter against dense fp32 attention: the
output and the gradients of the query, key, value, relative bias and sink, on the unmasked interior path (sliding and
full layers, the full layer crossing the bias extent) and the masked one (packed documents, padded keys, a partial
query block)."""

import pytest

from tests.common.repo import probe_findings

_MARKER = "BANDED_ATTENTION_FINDINGS:"
# Triton's interpreter runs the kernel source on CPU tensors; it must be set before Triton is imported.
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch
from halo.kernels.inkling2_banded_attention import BandedAttention

findings = []
H, KV, D, E = 4, 2, 16, 64
SCALING = D ** -0.5


def first_keys(starts, length, window):
    first = []
    for q in range(length):
        start = max(s for s in starts if s <= q)
        first.append(start if window is None else max(start, q - window + 1))
    return first


def reference(q, k, v, bias, sinks, first, valid):
    batch, _, length, _ = q.shape
    kk, vv = (t.repeat_interleave(H // KV, 1) for t in (k, v))
    scores = q @ kk.transpose(-1, -2) * SCALING
    qi, ki = torch.arange(length)[:, None], torch.arange(length)[None, :]
    distance = qi - ki
    dense = torch.gather(bias, -1, distance.clamp(0, E - 1).expand(batch, H, length, length))
    scores = scores + torch.where((distance >= 0) & (distance < E), dense, 0.0)
    allowed = (distance >= 0) & (ki >= first[:, None, :, None]) & (valid[:, None, None, :] > 0)
    scores = scores.masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1]
    return (weights @ vv).transpose(1, 2)


def check(name, length, window, starts_per_row, pad_tail, has_padding, model_sinks=False):
    batch = len(starts_per_row)
    g = torch.Generator().manual_seed(length + batch)
    q = torch.randn(batch, H, length, D, generator=g)
    k = torch.randn(batch, KV, length, D, generator=g)
    v = torch.randn(batch, KV, length, D, generator=g)
    bias = torch.randn(batch, H, length, E, generator=g)
    sinks = torch.randn(batch, H, length, 1, generator=g)
    if model_sinks:
        # As the attention layer builds them: a [B, L, H] projection transposed, the sequence stride the head count.
        sinks = torch.randn(batch, length, H, generator=g).transpose(1, 2).unsqueeze(-1)
    first = torch.tensor([first_keys(s, length, window) for s in starts_per_row], dtype=torch.int32)
    valid = torch.ones(batch, length, dtype=torch.int32)
    if pad_tail:
        valid[:, -pad_tail:] = 0
    dout = torch.randn(batch, length, H, D, generator=g)
    results = []
    for use_kernel in (True, False):
        leaves = [t.clone().requires_grad_() for t in (q, k, v, bias)]
        # The sink leaf keeps the layout it arrived in; clone() would make it contiguous.
        sink_leaf = sinks.detach().requires_grad_()
        leaves.append(sink_leaf if model_sinks else sinks.clone().requires_grad_())
        if use_kernel:
            out = BandedAttention.apply(*leaves, first, valid, SCALING, has_padding)
        else:
            out = reference(*leaves, first, valid)
        (out * dout).sum().backward()
        results.append([out.detach(), *(t.grad for t in leaves)])
    for label, got, want in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), *results):
        if not torch.allclose(got, want, rtol=1e-4, atol=1e-4):
            findings.append(f"{{name}} {{label}} max error {{(got - want).abs().max().item():.2e}}")
    if results[1][4].abs().sum() == 0:
        findings.append(f"{{name}}: the fixture reaches no bias entry")


check("interior-window", 256, 96, [[0]], 0, False)
check("interior-full", 256, None, [[0]], 0, False)
check("documents", 256, None, [[0, 130], [0, 40, 200]], 0, False)
check("padded-partial", 200, 96, [[0, 120]], 10, True)
check("model-layout sinks", 256, 96, [[0, 70]], 0, False, model_sinks=True)
print("{_MARKER}" + "|".join(findings))
"""


def test_the_kernels_match_dense_attention():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
