#!/usr/bin/env python
"""Inkling 2's fused block attention residual on CUDA against the patched matmul forward on the same inputs, at
Inkling-2-Mini's width: outputs and the gradients of the block states, the partial state and the queries."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels import block_attention_residual as fused
from halo.kernels.block_attention_residual import block_attention_residual
from halo.models.families.inkling2 import _block_attention_residual_forward, warm_block_attention_residual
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
        out = torch.stack(_block_attention_residual_forward(module, b, p), dim=-2)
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
            # Against the larger of the reference's magnitude and 1: a zero gradient (one state) carries rounding.
            err = ((got.float() - want.float()).abs().max() / want.float().abs().max().clamp(min=1.0)).item()
            log(f"  {blocks} blocks, {queries} queries, {block_dtype}: {name} max error over max magnitude {err:.2e}")
            assert got.dtype == want.dtype, f"{name}: {got.dtype} against {want.dtype}"
            assert err < (1e-5 if block_dtype == torch.float32 else 1e-2), f"{name} differs: {err:.2e}"
    print("  fused block attention residual matches the matmul residual PASS")


class _Model(torch.nn.Module):
    """What the warm-up reads: the residual modules, their config and the input embedding's dtype."""

    def __init__(self, config, queries_per_residual):
        super().__init__()
        self.residuals = torch.nn.ModuleList(
            Inkling2BlockAttentionResidual(config, num_queries=n) for n in queries_per_residual
        ).cuda()
        self.embed = torch.nn.Embedding(4, HIDDEN, device="cuda", dtype=torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed


def _compiled_binaries(kernel) -> int:
    return len(kernel.device_caches[torch.cuda.current_device()][0])


def test_no_call_compiles_after_the_warm_up():
    """Inkling-2-Mini's calls: zero to four bf16 blocks, a bf16 or fp32 partial state, one, three or four queries, any
    position count. A count or dtype the warm-up missed would compile mid-run."""
    config = SimpleNamespace(
        hidden_size=HIDDEN, num_hidden_layers=24, n_layers_per_attn_res_block=6, _attn_implementation="eager"
    )
    model = _Model(config, (1, 3))
    kernels = (fused._block_residual_fwd_kernel, fused._block_residual_bwd_kernel)
    for kernel in kernels:
        kernel.device_caches.clear()
    warm_block_attention_residual(model)
    warm = [_compiled_binaries(kernel) for kernel in kernels]
    query = model.residuals[0].query
    for blocks in range(5):
        for partial_dtype in (torch.bfloat16, torch.float32):
            for queries, positions in ((1, 1), (3, 17), (4, 64)):
                block_states = torch.randn(1, positions, blocks, HIDDEN, device="cuda", dtype=torch.bfloat16)
                partial = torch.randn(1, positions, HIDDEN, device="cuda", dtype=partial_dtype, requires_grad=True)
                block_states.requires_grad_(True)
                q = query.detach().expand(queries, HIDDEN)
                block_attention_residual(block_states, partial, q, 1e-6).sum().backward()
    assert [_compiled_binaries(kernel) for kernel in kernels] == warm, "a call compiled a binary the warm-up missed"
    print("  no call compiles after the warm-up PASS")


@gpu_test_main(exact_world_size=1, prefix="block_attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "matches_the_matmul_residual", test_matches_the_matmul_residual)
    record_check(checks, "no_call_compiles_after_the_warm_up", test_no_call_compiles_after_the_warm_up)
    return {"checks": checks}


if __name__ == "__main__":
    run()
