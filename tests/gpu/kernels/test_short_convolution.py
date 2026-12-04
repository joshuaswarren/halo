#!/usr/bin/env python
"""Inkling 2's fused short convolution on CUDA at Inkling-2-Mini's width against the patched module's CPU path, and no
kernel compile after the load-time warm-up whatever the sequence length."""

import copy

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import short_convolution as fused
from halo.models.families.inkling2 import apply_inkling2_patches, warm_short_convolution
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HIDDEN, SEQ = 2304, 1000


def _conv() -> loop_modeling.Inkling2LoopShortConvolution:
    torch.manual_seed(0)
    conv = loop_modeling.Inkling2LoopShortConvolution(HIDDEN, 4, layer_idx=0, conv_idx=2).float()
    torch.nn.init.normal_(conv.conv1d.weight, std=0.5)
    return conv


def _run(conv, hidden, mask, weights):
    conv.zero_grad()
    x = hidden.clone().requires_grad_(True)
    out = conv(x, conv_mask=mask)
    (out.float() * weights).sum().backward()
    return out.detach(), x.grad, conv.conv1d.weight.grad.clone()


def test_matches_the_module():
    apply_inkling2_patches()
    packed = torch.cat([torch.arange(n) for n in (300, 2, 698)]).unsqueeze(0)
    padding = torch.ones(1, SEQ, dtype=torch.long)
    padding[0, -40:] = 0
    for name, positions, mask in (
        ("one document", None, None),
        ("packed row", packed, None),
        ("padded", None, padding),
    ):
        conv = _conv()
        conv.document_positions = positions
        hidden = (torch.randn(1, SEQ, HIDDEN) * 2).bfloat16()
        weights = torch.randn(1, SEQ, HIDDEN)
        expected = _run(conv, hidden, mask, weights)
        cuda_conv = copy.deepcopy(conv).cuda()
        cuda_conv.document_positions = None if positions is None else positions.cuda()
        actual = _run(cuda_conv, hidden.cuda(), None if mask is None else mask.cuda(), weights.cuda())
        for part, got, want in zip(("out", "input grad", "weight grad"), actual, expected, strict=True):
            err = ((got.float().cpu() - want.float()).abs().max() / want.float().abs().max().clamp(min=1.0)).item()
            log(f"  {name} {part}: max error over max magnitude {err:.2e}")
            assert got.dtype == want.dtype, f"{name} {part}: {got.dtype} against {want.dtype}"
            assert err < 1e-2, f"{name} {part} differs: {err:.2e}"
    print("  fused short convolution matches the module PASS")


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = _conv().cuda().requires_grad_(False)
        self.embed = torch.nn.Embedding(4, HIDDEN, device="cuda", dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed


def test_no_call_compiles_after_the_warm_up():
    """Frozen weights as under LoRA; lengths of every divisibility class, with and without positions and a mask."""
    model = _Model()
    weight = model.conv.conv1d.weight.squeeze(1)
    kernels = (fused._taps_fwd_kernel, fused._taps_bwd_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_short_convolution(model)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for seq in (1, 16, 17, 1024, 8191):
        for positions in (None, torch.arange(seq, device="cuda")):
            for mask in (None, torch.ones(1, seq, device="cuda", dtype=torch.long)):
                hidden = torch.randn(1, seq, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                fused.short_convolution(hidden, weight, positions, mask).float().sum().backward()
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a call compiled a binary the warm-up missed"
    print("  no call compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="short_convolution", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_module", test_matches_the_module)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
