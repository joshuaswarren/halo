#!/usr/bin/env python
"""Inkling 2's fused short convolutions, static and dynamic, on CUDA at Inkling-2-Mini's widths against the patched
modules' CPU paths, and no kernel compile after the load-time warm-up whatever the sequence length."""

import copy

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.kernels import short_convolution as fused
from halo.models.families.inkling2 import apply_inkling2_patches, warm_short_convolution
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HIDDEN, KV_WIDTH, KV_HEADS, SEQ = 2304, 1024, 8, 1000


def _static() -> loop_modeling.Inkling2LoopShortConvolution:
    torch.manual_seed(0)
    conv = loop_modeling.Inkling2LoopShortConvolution(HIDDEN, 4, layer_idx=0, conv_idx=2).float()
    torch.nn.init.normal_(conv.conv1d.weight, std=0.5)
    return conv


def _dynamic() -> loop_modeling.Inkling2LoopDynamicShortConvolution:
    torch.manual_seed(0)
    conv = loop_modeling.Inkling2LoopDynamicShortConvolution(KV_WIDTH, HIDDEN, KV_HEADS, 4, layer_idx=0, conv_idx=0)
    torch.nn.init.normal_(conv.static_weight, std=0.5)
    torch.nn.init.normal_(conv.weight_proj.weight, std=0.02)
    return conv.float()


def _width(conv) -> int:
    return KV_WIDTH if isinstance(conv, loop_modeling.Inkling2LoopDynamicShortConvolution) else HIDDEN


def _call(conv, hidden, dynamic_input, mask):
    if dynamic_input is None:
        return conv(hidden, conv_mask=mask)
    return conv(hidden, dynamic_input, conv_mask=mask)


def _run(conv, hidden, dynamic_input, mask, weights):
    conv.zero_grad()
    x = hidden.clone().requires_grad_(True)
    d = None if dynamic_input is None else dynamic_input.clone().requires_grad_(True)
    out = _call(conv, x, d, mask)
    (out.float() * weights).sum().backward()
    grads = [x.grad] + ([] if d is None else [d.grad])
    return [out.detach(), *grads, *(p.grad.clone() for p in conv.parameters())]


def test_matches_the_module():
    apply_inkling2_patches()
    packed = torch.cat([torch.arange(n) for n in (300, 2, 698)]).unsqueeze(0)
    padding = torch.ones(1, SEQ, dtype=torch.long)
    padding[0, -40:] = 0
    for make in (_static, _dynamic):
        for name, positions, mask in (
            ("one document", None, None),
            ("packed row", packed, None),
            ("padded", None, padding),
        ):
            name = f"{make.__name__[1:]} {name}"
            conv = make()
            conv.document_positions = positions
            hidden = (torch.randn(1, SEQ, _width(conv)) * 2).bfloat16()
            dynamic_input = torch.randn(1, SEQ, HIDDEN) if make is _dynamic else None
            weights = torch.randn(1, SEQ, _width(conv))
            expected = _run(conv, hidden, dynamic_input, mask, weights)
            cuda_conv = copy.deepcopy(conv).cuda()
            cuda_conv.document_positions = None if positions is None else positions.cuda()
            actual = _run(
                cuda_conv,
                hidden.cuda(),
                None if dynamic_input is None else dynamic_input.cuda(),
                None if mask is None else mask.cuda(),
                weights.cuda(),
            )
            for part, (got, want) in enumerate(zip(actual, expected, strict=True)):
                err = ((got.float().cpu() - want.float()).abs().max() / want.float().abs().max().clamp(min=1.0)).item()
                log(f"  {name} tensor {part}: max error over max magnitude {err:.2e}")
                assert got.dtype == want.dtype, f"{name} tensor {part}: {got.dtype} against {want.dtype}"
                assert err < 1e-2, f"{name} tensor {part} differs: {err:.2e}"
    print("  fused short convolutions match the modules PASS")


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = _static().cuda().requires_grad_(False)
        self.kv_conv = _dynamic().cuda().bfloat16().requires_grad_(False)
        self.embed = torch.nn.Embedding(4, HIDDEN, device="cuda", dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed


def test_no_call_compiles_after_the_warm_up():
    """Frozen weights as under LoRA, through the patched modules; lengths of every divisibility class, with and without
    positions and a mask, the dynamic input with and without a gradient."""
    apply_inkling2_patches()
    model = _Model()
    kernels = (fused._taps_fwd_kernel, fused._taps_bwd_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_short_convolution(model)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    for seq in (1, 16, 17, 1024, 8191):
        for positions in (None, torch.cat([torch.arange(1), torch.arange(seq - 1)]).unsqueeze(0).cuda()):
            for mask in (None, torch.ones(1, seq, device="cuda", dtype=torch.long)):
                for conv, dynamic_grad in ((model.conv, None), (model.kv_conv, True), (model.kv_conv, False)):
                    conv.document_positions = positions
                    hidden = torch.randn(1, seq, _width(conv), device="cuda", dtype=torch.bfloat16, requires_grad=True)
                    dynamic_input = None
                    if dynamic_grad is not None:
                        dynamic_input = torch.randn(1, seq, HIDDEN, device="cuda", dtype=torch.bfloat16)
                        dynamic_input.requires_grad_(dynamic_grad)
                    _call(conv, hidden, dynamic_input, mask).float().sum().backward()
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
