#!/usr/bin/env python
"""Compute capability 12.x's grouped GEMM: the Triton kernels behind ``grouped_mm`` against an fp32 matmul per group,
forward, input gradient and weight gradient, with empty and skewed groups, and with no host sync on the way.

torch's own grouped GEMM on 12.x is a per-group loop that reads the offsets back to the host, so the sync check also
fails if the routing to the kernels breaks.
"""

import sys

import torch

from halo.kernels.grouped_mm import grouped_mm, uses_triton_grouped_mm
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
K, N = 320, 200
# Empty groups first, interior and last; one group past several 64-row tiles; 33 rows per group on average.
COUNTS = (0, 3, 150, 0, 64, 1, 17, 0, 65, 0, 0, 3)


def _operands():
    generator = torch.Generator(device=DEV).manual_seed(0)
    rows = sum(COUNTS)
    x = torch.randn(rows, K, device=DEV, generator=generator).bfloat16().requires_grad_(True)
    w = (torch.randn(len(COUNTS), K, N, device=DEV, generator=generator) * 0.05).bfloat16().requires_grad_(True)
    seed = torch.randn(rows, N, device=DEV, generator=generator).bfloat16()
    offs = torch.tensor(COUNTS, device=DEV).cumsum(0).to(torch.int32)
    return x, w, seed, offs


def _bound(got, expected):
    """Largest error over the fp32 reference's magnitude; bf16 rounding of the output alone gives up to 2**-8."""
    return ((got.float() - expected).abs().max() / expected.abs().max()).item()


def test_matches_an_fp32_matmul_per_group_without_a_host_sync():
    x, w, seed, offs = _operands()
    assert uses_triton_grouped_mm(x, offs), "compute capability 12.x bf16 did not route to the Triton kernels"
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = grouped_mm(x, w, offs=offs)
        out.backward(seed)
    finally:
        torch.cuda.set_sync_debug_mode("default")

    ends = offs.tolist()
    spans = list(zip([0, *ends[:-1]], ends, strict=True))
    xf, wf, sf = x.detach().float(), w.detach().float(), seed.float()
    expected_out = torch.cat([xf[s:e] @ wf[g] for g, (s, e) in enumerate(spans)])
    expected_dx = torch.cat([sf[s:e] @ wf[g].t() for g, (s, e) in enumerate(spans)])
    expected_dw = torch.stack([xf[s:e].t() @ sf[s:e] for s, e in spans])
    errors = {
        "forward": _bound(out, expected_out),
        "input grad": _bound(x.grad, expected_dx),
        "weight grad": _bound(w.grad, expected_dw),
    }
    log(f"  max error over max magnitude: {errors}")
    assert all(err < 2**-7 for err in errors.values()), (
        f"differs from the fp32 reference beyond bf16 rounding: {errors}"
    )
    for group, count in enumerate(COUNTS):
        if count == 0:
            assert w.grad[group].abs().max().item() == 0.0, f"empty group {group} received a nonzero weight grad"
    print("  forward, input grad and weight grad match fp32 per group, no host sync PASS")


# 236 rows per group on average, past GROUPED_MM_SMALL_TILE_DIM, so the rows kernel takes its 256-column tile; 520
# columns end inside a third one.
WIDE_COUNTS, WIDE_N = (0, 600, 129, 0, 450), 520


def test_the_wide_tile_matches_an_fp32_matmul_per_group_without_a_host_sync():
    """Frozen weights, as Inkling-2-Mini's LoRA row: the forward and the input gradient, with no weight gradient (torch's
    loop past the small tile, which reads the offsets back)."""
    generator = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(sum(WIDE_COUNTS), K, device=DEV, generator=generator).bfloat16().requires_grad_(True)
    w = (torch.randn(len(WIDE_COUNTS), K, WIDE_N, device=DEV, generator=generator) * 0.05).bfloat16()
    seed = torch.randn(sum(WIDE_COUNTS), WIDE_N, device=DEV, generator=generator).bfloat16()
    offs = torch.tensor(WIDE_COUNTS, device=DEV).cumsum(0).to(torch.int32)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        out = grouped_mm(x, w, offs=offs)
        out.backward(seed)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    ends = offs.tolist()
    spans = list(zip([0, *ends[:-1]], ends, strict=True))
    xf, wf, sf = x.detach().float(), w.float(), seed.float()
    errors = {
        "forward": _bound(out, torch.cat([xf[s:e] @ wf[g] for g, (s, e) in enumerate(spans)])),
        "input grad": _bound(x.grad, torch.cat([sf[s:e] @ wf[g].t() for g, (s, e) in enumerate(spans)])),
    }
    log(f"  wide tile, max error over max magnitude: {errors}")
    assert all(err < 2**-7 for err in errors.values()), f"wide tile differs from fp32 beyond bf16 rounding: {errors}"
    print("  wide tile: forward and input grad match fp32 per group, no host sync PASS")


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_sm120", partial_state=False)
def run(ctx) -> dict:
    log(f"Compute capability 12.x grouped GEMM on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(
        checks, "matches_fp32_per_group_without_host_sync", test_matches_an_fp32_matmul_per_group_without_a_host_sync
    )
    record_check(
        checks,
        "wide_tile_matches_fp32_per_group_without_host_sync",
        test_the_wide_tile_matches_an_fp32_matmul_per_group_without_a_host_sync,
    )
    return {"checks": checks}


if __name__ == "__main__":
    if torch.cuda.get_device_capability()[0] != 12:
        log("SKIP: the Triton grouped GEMM runs on compute capability 12.x only")
        sys.exit(0)
    run()
