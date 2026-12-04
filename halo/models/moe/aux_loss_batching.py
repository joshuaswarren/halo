"""Batch transformers' per-layer ``load_balancing_loss_func`` accumulation into one stacked pass.

Upstream iterates the ``gate_logits`` tuple one layer at a time, so every aux-loss call spends a
softmax, top-k, histogram and a handful of adds per layer — about a dozen launches a layer. Stacking
the tuple once runs the same reductions over ``[L, T, E]`` in one pass. When the stacked tensor would
grow past a fixed element budget the original function runs instead, keeping its
O(seq_len * num_experts) peak at long sequences.
"""

from __future__ import annotations

import inspect
import logging
import types

import torch

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_batched_aux_loss"

# Elements above which the stacked pass's O(L * T * E) peak memory loses to upstream's per-layer loop.
_STACKED_ELEMENT_BUDGET = 64 * 1024 * 1024


def _batched_load_balancing_loss_func(
    fn,
    gate_logits: torch.Tensor | tuple[torch.Tensor] | None,
    num_experts: int | None = None,
    top_k: int = 2,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor | int:
    if gate_logits is None or not isinstance(gate_logits, tuple):
        return 0
    compute_device = gate_logits[0].device
    num_layers, tokens = len(gate_logits), gate_logits[0].shape[0]
    if (
        num_layers * tokens * num_experts > _STACKED_ELEMENT_BUDGET
        or any(g.shape != gate_logits[0].shape for g in gate_logits)
        or any(g.dtype != gate_logits[0].dtype for g in gate_logits)
        or (attention_mask is not None and attention_mask.numel() != tokens)
    ):
        return fn(gate_logits, num_experts, top_k, attention_mask)

    stacked = torch.stack([g.to(compute_device) for g in gate_logits])
    routing_weights = torch.nn.functional.softmax(stacked, dim=-1)
    _, selected_experts = torch.topk(routing_weights, top_k, dim=-1)

    counts = torch.zeros(num_layers, num_experts, dtype=torch.float32, device=compute_device)
    if attention_mask is None:
        counts.scatter_add_(
            1,
            selected_experts.reshape(num_layers, -1),
            torch.ones(num_layers, tokens * top_k, dtype=torch.float32, device=compute_device),
        )
        router_prob_sum = routing_weights.float().sum(dim=(0, 1))
        total_rows = float(num_layers * tokens)
    else:
        flat_mask = attention_mask.reshape(-1).to(device=compute_device, dtype=torch.float32)
        counts.scatter_add_(
            1,
            selected_experts.reshape(num_layers, -1),
            flat_mask.view(1, tokens, 1).expand(num_layers, tokens, top_k).reshape(num_layers, -1),
        )
        router_prob_sum = (routing_weights.float() * flat_mask.view(1, tokens, 1)).sum(dim=(0, 1))
        total_rows = flat_mask.sum() * num_layers

    tokens_per_expert = counts.sum(0) / total_rows
    router_prob_per_expert = router_prob_sum / total_rows
    return torch.sum(tokens_per_expert * router_prob_per_expert.unsqueeze(0)) * num_experts


def patch_batched_aux_loss(module: types.ModuleType, owner: str) -> None:
    """Replace ``module``'s ``load_balancing_loss_func`` with the stacked variant; bare-name callers in
    the same module and the ``sys.modules`` lookups the trainers make both resolve the replacement."""
    fn = getattr(module, "load_balancing_loss_func", None)
    if fn is None or getattr(fn, _PATCHED_ATTR, False):
        return
    params = list(inspect.signature(fn).parameters)
    if params[:4] != ["gate_logits", "num_experts", "top_k", "attention_mask"]:
        raise RuntimeError(
            f"{owner}'s load_balancing_loss_func signature drifted ({params}); re-audit the stacked "
            "reduction in halo/models/moe/aux_loss_batching.py before patching."
        )

    def patched(gate_logits, num_experts=None, top_k=2, attention_mask=None):
        return _batched_load_balancing_loss_func(fn, gate_logits, num_experts, top_k, attention_mask)

    patched._halo_batched_aux_loss = True
    module.load_balancing_loss_func = patched
    logger.info("Batched %s.load_balancing_loss_func over stacked layer logits", owner)


def patch_gpt_oss_aux_loss() -> None:
    from transformers.models.gpt_oss import modeling_gpt_oss

    patch_batched_aux_loss(modeling_gpt_oss, "gpt_oss")
