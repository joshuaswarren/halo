#!/usr/bin/env python
"""Inkling 2's banded relative-bias attention kernels on CUDA at Inkling-2-Mini's widths against the compiled flex path
they replace (output and the gradients of the query, key, value, relative bias and sink, over documents, a sliding
window and padded keys), and no kernel compile after the load-time warm-up whatever the token count."""

from unittest import mock

import torch

from halo.kernels import inkling2_banded_attention as banded
from halo.models.attention import inkling2_relative_flex as kernel
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HEADS, KV_HEADS, HEAD_DIM, EXTENT = 24, 8, 128, 1024
SCALING = HEAD_DIM**-0.5
_KERNELS = (banded._fwd_kernel, banded._bwd_preprocess, banded._bwd_dq_kernel, banded._bwd_dkdv_kernel)


def _inputs(batch, length, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    shapes = [
        (batch, HEADS, length, HEAD_DIM),
        (batch, KV_HEADS, length, HEAD_DIM),
        (batch, KV_HEADS, length, HEAD_DIM),
        (batch, HEADS, length, EXTENT),
    ]
    leaves = [torch.randn(s, device="cuda", generator=g, dtype=torch.bfloat16) for s in shapes]
    # The sinks as the attention layer builds them: a [B, L, H] projection transposed, not contiguous.
    leaves.append(
        torch.randn(batch, length, HEADS, device="cuda", generator=g, dtype=torch.bfloat16)
        .transpose(1, 2)
        .unsqueeze(-1)
    )
    dout = torch.randn(batch, length, HEADS, HEAD_DIM, device="cuda", generator=g, dtype=torch.bfloat16)
    return leaves, dout


def _run(leaves, dout, mask, window, position_ids):
    # detach() keeps each input's layout, where clone() would make the sinks contiguous.
    leaves = [t.detach().requires_grad_() for t in leaves]
    q, k, v, bias, sinks = leaves
    out, _ = kernel.inkling2_relative_flex_attention(
        None, q, k, v, mask, SCALING, sliding_window=window, position_bias=bias, sinks=sinks, position_ids=position_ids
    )
    out.backward(dout)
    return [out.detach().float()] + [t.grad.float() for t in leaves]


def _positions(starts, length):
    ends = [*starts[1:], length]
    return torch.cat([torch.arange(end - start) for start, end in zip(starts, ends, strict=True)]).cuda().unsqueeze(0)


CASES = {
    # name: batch, length, window, document starts, padded tail keys
    "two documents, window 1024, off the tile edge": (1, 2051, 1024, [0, 700], 0),
    "two rows, full, padded": (2, 1500, None, [0], 37),
    "4k full": (1, 4096, None, [0], 0),
}


def test_matches_flex():
    for seed, (name, (batch, length, window, starts, pad)) in enumerate(CASES.items()):
        leaves, dout = _inputs(batch, length, seed)
        mask = None
        if pad:
            mask = torch.ones(batch, length, dtype=torch.long, device="cuda")
            mask[:, -pad:] = 0
            dout[:, -pad:] = 0  # a padded query's output is never read
        position_ids = _positions(starts, length)
        got = _run(leaves, dout, mask, window, position_ids)
        with mock.patch.object(kernel, "banded_attention_supported", return_value=False):
            want = _run(leaves, dout, mask, window, position_ids)
        for label, g, w in zip(("out", "dq", "dk", "dv", "dbias", "dsink"), got, want, strict=True):
            err = ((g - w).norm() / w.norm().clamp_min(1e-30)).item()
            log(f"  {name} {label}: relative error {err:.2e}")
            assert err < 1e-2, f"{name} {label} differs from flex: {err:.2e}"
    print("  banded attention matches flex PASS")


def _compiled() -> int:
    return sum(len(cache) for k in _KERNELS for cache, *_ in k.device_caches.values())


def test_no_call_compiles_after_the_warm_up():
    """The warm-up's odd-length row, then rows of other lengths, padded and not: no kernel compiles again."""
    for padded in (False, True):
        leaves, dout = _inputs(1, 2 * EXTENT + 3, 0)
        mask = torch.ones(1, 2 * EXTENT + 3, dtype=torch.long, device="cuda") if padded else None
        _run(leaves, dout, mask, EXTENT, torch.arange(2 * EXTENT + 3, device="cuda").unsqueeze(0))
    compiled = _compiled()
    for length in (1024, 1500, 4096, 8192):
        for padded in (False, True):
            leaves, dout = _inputs(1, length, 1)
            mask = torch.ones(1, length, dtype=torch.long, device="cuda") if padded else None
            _run(leaves, dout, mask, EXTENT, torch.arange(length, device="cuda").unsqueeze(0))
            assert _compiled() == compiled, f"a {length}-token {'padded ' if padded else ''}row compiled a kernel"
    print("  no banded kernel compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="inkling2_banded_attention", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_flex", test_matches_flex)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
