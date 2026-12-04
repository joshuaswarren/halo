#!/usr/bin/env python
"""Inkling 2's fused block attention residual on CUDA against the patched matmul forward on the same inputs, at
Inkling-2-Mini's width: outputs and the gradients of the block states, the partial state and the queries."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels.block_attention_residual import block_attention_residual
from halo.models.families.inkling2 import _block_attention_residual_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

HIDDEN = 2304
# (blocks, queries, block-state dtype): none to the full eight; the attention and MLP inputs' one and three queries and
# the message residual's four; the model's bf16 block states beside an fp32 partial state.
CASES = ((0, 1, torch.float32), (1, 3, torch.float32), (8, 4, torch.float32), (4, 1, torch.bfloat16))


def _run(module, block_states, partial, weights, fused):
    b, p = block_states.clone().requires_grad_(True), partial.clone().requires_grad_(True)
    module.query.grad = None
    if fused:
        out = block_attention_residual(b, p, module.query.view(weights.shape[-2], HIDDEN), module.norm.eps)
    else:
        # The CPU path of the patch: the same arithmetic as plain matmuls.
        out = torch.stack(_block_attention_residual_forward(module, b.cpu(), p.cpu()), dim=-2).cuda()
    (out * weights).sum().backward()
    return out.detach(), b.grad, p.grad, module.query.grad.clone()


def test_matches_the_matmul_residual():
    for blocks, queries, block_dtype in CASES:
        torch.manual_seed(blocks)
        config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
        module = Inkling2BlockAttentionResidual(config, num_queries=queries)
        torch.nn.init.normal_(module.query, std=1.0)
        block_states = (torch.randn(2, 129, blocks, HIDDEN) * 3).to(block_dtype)
        partial = torch.randn(2, 129, HIDDEN) * 3
        weights = torch.randn(2, 129, queries, HIDDEN)
        expected = _run(module, block_states, partial, weights, fused=False)
        module.cuda()
        actual = _run(module, block_states.cuda(), partial.cuda(), weights.cuda(), fused=True)
        module.cpu()
        for name, got, want in zip(("out", "block grad", "partial grad", "query grad"), actual, expected, strict=True):
            if got is None or got.numel() == 0:
                assert want is None or want.numel() == 0, name
                continue
            want = want.to(got.device)
            err = ((got.float() - want.float()).abs().max() / want.float().abs().max().clamp(min=1e-12)).item()
            log(f"  {blocks} blocks, {queries} queries, {block_dtype}: {name} max error over max magnitude {err:.2e}")
            assert got.dtype == want.dtype, f"{name}: {got.dtype} against {want.dtype}"
            assert err < (1e-5 if block_dtype == torch.float32 else 1e-2), f"{name} differs: {err:.2e}"
    print("  fused block attention residual matches the matmul residual PASS")


@gpu_test_main(exact_world_size=1, prefix="block_attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_matmul_residual", test_matches_the_matmul_residual)
    return {"checks": checks}


if __name__ == "__main__":
    run()
