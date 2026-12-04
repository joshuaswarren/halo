#!/usr/bin/env python
"""The hidden-state scoring sweeps run inside the wrapper's forward, so FSDP2 has gathered the
sharded parameters before the head reads them and reduce-scatters their grads in the backward."""

from __future__ import annotations

import types

import pytest
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.preference.smpo import SMPOTrainer
from halo.trainers.preference.trl_preference import TRLPreferenceMixin
from tests.common.gloo import run_gloo_ranks
from tests.common.models import TINY_QWEN3_CONFIG

WORLD = 2


def _sharded_tied_model() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**{**TINY_QWEN3_CONFIG, "tie_word_embeddings": True}))
    mesh = init_device_mesh("cpu", (WORLD,))
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh)
    fully_shard(model, mesh=mesh)
    return model


def _preference_trainer() -> TRLPreferenceMixin:
    trainer = TRLPreferenceMixin.__new__(TRLPreferenceMixin)
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda module: module)
    return trainer


def _smpo_trainer() -> SMPOTrainer:
    trainer = SMPOTrainer.__new__(SMPOTrainer)
    trainer.accelerator = types.SimpleNamespace(unwrap_model=lambda module: module)
    return trainer


def _rank_inputs(rank: int):
    generator = torch.Generator().manual_seed(100 + rank)
    input_ids = torch.randint(0, TINY_QWEN3_CONFIG["vocab_size"], (2, 8), generator=generator)
    completion_mask = torch.ones_like(input_ids)
    completion_mask[:, :2] = 0
    return input_ids, completion_mask


def _reference_head_grad(rank: int, loss_fn) -> torch.Tensor:
    """The expected averaged head grad: the per-rank loss of an unsharded twin, all-reduced."""
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(Qwen3Config(**{**TINY_QWEN3_CONFIG, "tie_word_embeddings": True}))
    input_ids, completion_mask = _rank_inputs(rank)
    loss_fn(model, input_ids, completion_mask).backward()
    local = model.get_output_embeddings().weight.grad
    expected = local.clone()
    dist.all_reduce(expected)
    return expected / WORLD


def _hidden_state_worker(rank: int) -> None:
    model = _sharded_tied_model()
    trainer = _preference_trainer()
    input_ids, completion_mask = _rank_inputs(rank)
    model_kwargs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    logps, entropies, _ = trainer._get_per_token_logps_and_entropies(model, model_kwargs, input_ids, completion_mask)
    assert logps.requires_grad, "the sweep's logps must stay in the graph for the policy loss"
    (logps.sum() + entropies.sum()).backward()
    grad = model.get_output_embeddings().weight.grad
    assert grad is not None, "the head's grad did not reduce-scatter back to the sharded param"
    assert isinstance(grad, DTensor), "the head's grad landed on a gathered copy, not the sharded param"

    def twin_loss(twin, ids, mask):
        twin_logps, twin_entropies, _ = TRLPreferenceMixin._hidden_logps_and_entropies(
            _preference_trainer(), twin, {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, ids, mask
        )
        return twin_logps.sum() + twin_entropies.sum()

    expected = _reference_head_grad(rank, twin_loss)
    torch.testing.assert_close(grad.full_tensor(), expected, rtol=1e-4, atol=1e-4)


def _smpo_worker(rank: int) -> None:
    model = _sharded_tied_model()
    trainer = _smpo_trainer()
    projected = trainer._smpo_projected(model)
    assert projected is not None, "the tiny model's head must resolve for this test"
    input_ids, _ = _rank_inputs(rank)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    logps, loss_mask, sums, vocab = trainer._chunked_forward_redirection(
        model,
        trainer._unwrap_for_scoring(model),
        trainer._smpo_projected_scores,
        projected,
        input_ids,
        attention_mask,
        labels,
        0,
        {},
    )
    logps.sum().backward()
    grad = model.get_output_embeddings().weight.grad
    assert grad is not None, "the head's grad did not reduce-scatter back to the sharded param"
    assert isinstance(grad, DTensor), "the head's grad landed on a gathered copy, not the sharded param"

    def twin_loss(twin, ids, mask):
        twin_trainer = _smpo_trainer()
        twin_projected = twin_trainer._smpo_projected(twin)
        return twin_trainer._chunked_forward_redirection(
            twin,
            twin,
            twin_trainer._smpo_projected_scores,
            twin_projected,
            ids,
            torch.ones_like(ids),
            ids.clone(),
            0,
            {},
        )[0].sum()

    expected = _reference_head_grad(rank, twin_loss)
    torch.testing.assert_close(grad.full_tensor(), expected, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    "worker",
    [_hidden_state_worker, _smpo_worker],
    ids=["preference_hook", "smpo_projected"],
)
def test_hidden_state_sweep_gathers_and_reduce_scatters_under_fsdp2(worker):
    run_gloo_ranks(worker, WORLD)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
