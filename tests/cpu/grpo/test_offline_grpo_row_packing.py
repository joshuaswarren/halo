#!/usr/bin/env python
"""Offline GRPO packs a micro-batch's rows into one varlen backbone call when the model and layout allow it: the
decision, the trainer's switch onto the chunked scorer, and the packed scores against the padded batch's."""

from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.trainers.grpo.offline.offline_rules import packs_training_rows
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.models import TINY_QWEN3_CONFIG

SEED = 23
PROMPT_LENS = (5, 3, 7, 1)
COMPLETION_LENS = (6, 4, 2, 5)
_TOL = {"atol": 1e-4, "rtol": 1e-4}


def _tiny_model(attn_impl: str = "sdpa"):
    torch.manual_seed(SEED)
    model = Qwen3ForCausalLM(Qwen3Config(**TINY_QWEN3_CONFIG)).float().train()
    # Relabelled after construction: the rules read only the name, and the host has no flash build to load.
    model.config._attn_implementation = attn_impl
    return model


def _layout(cp: bool = False, pp: bool = False, ep: int = 1):
    return SimpleNamespace(is_cp_mode=cp, is_pp_mode=pp, ep_size=ep)


@pytest.mark.parametrize("parallelism", [None, _layout()])
def test_a_varlen_backend_packs_the_rows(parallelism):
    assert packs_training_rows(2, parallelism, _tiny_model(), "flash_attention_2")


def test_a_single_row_batch_keeps_the_padded_path():
    # One row carries no padding to drop, so packing would only add its bookkeeping and the fp32 head.
    assert not packs_training_rows(1, None, _tiny_model(), "flash_attention_2")


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager", None])
def test_a_dense_backend_keeps_the_padded_batch(attn_impl):
    assert not packs_training_rows(2, None, _tiny_model(), attn_impl)


@pytest.mark.parametrize("layout", [_layout(cp=True), _layout(pp=True), _layout(ep=2)])
def test_a_sharded_or_staged_layout_keeps_the_padded_batch(layout):
    assert not packs_training_rows(2, layout, _tiny_model(), "flash_attention_2")


def _stub_trainer() -> OfflineGRPOTrainer:
    trainer = OfflineGRPOTrainer.__new__(OfflineGRPOTrainer)
    trainer._use_chunked_grpo_logprobs = False
    trainer._packs_microbatches = False
    trainer.temperature = 1.0
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda m, **kw: m)
    trainer.args = SimpleNamespace(policy_gradient_formulation="reinforce")
    trainer.beta = 0.0
    return trainer


def test_the_trainer_moves_a_packable_model_onto_the_packed_chunked_scorer():
    trainer = _stub_trainer()
    trainer._configure_row_packing(2, _tiny_model("flash_attention_2"), None, None)
    assert trainer._packs_microbatches and trainer._use_chunked_grpo_logprobs


def test_the_trainer_leaves_an_sdpa_model_on_the_padded_path():
    trainer = _stub_trainer()
    trainer._configure_row_packing(2, _tiny_model("sdpa"), None, None)
    assert not trainer._packs_microbatches and not trainer._use_chunked_grpo_logprobs


def test_the_trainer_leaves_single_row_micro_batches_on_the_padded_path():
    trainer = _stub_trainer()
    trainer._configure_row_packing(1, _tiny_model("flash_attention_2"), None, None)
    assert not trainer._packs_microbatches and not trainer._use_chunked_grpo_logprobs


def test_a_live_reference_on_a_dense_backend_keeps_the_policy_padded():
    # The live reference scores inside the training step, so it would take the packed branch with the policy.
    trainer = _stub_trainer()
    trainer._configure_row_packing(2, _tiny_model("flash_attention_2"), _tiny_model("sdpa"), None)
    assert not trainer._packs_microbatches and not trainer._use_chunked_grpo_logprobs


def test_a_live_reference_on_a_varlen_backend_packs_with_the_policy():
    trainer = _stub_trainer()
    trainer._configure_row_packing(2, _tiny_model("flash_attention_2"), _tiny_model("flash_attention_2"), None)
    assert trainer._packs_microbatches


def _collated_batch(vocab_size: int):
    """The offline collator's layout: left-padded prompts, right-padded completions."""
    torch.manual_seed(SEED + 1)
    max_p, max_c = max(PROMPT_LENS), max(COMPLETION_LENS)
    input_ids = torch.zeros(len(PROMPT_LENS), max_p + max_c, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids)
    for i, (p_len, c_len) in enumerate(zip(PROMPT_LENS, COMPLETION_LENS, strict=True)):
        input_ids[i, max_p - p_len : max_p + c_len] = torch.randint(1, vocab_size, (p_len + c_len,))
        attention_mask[i, max_p - p_len : max_p + c_len] = 1
    return input_ids, attention_mask, max_c


def _logps(model, packed: bool):
    trainer = _stub_trainer()
    trainer._packs_microbatches = packed
    trainer._use_chunked_grpo_logprobs = packed
    trainer.model = model
    calls = []
    backbone_forward = model.model.forward
    model.model.forward = lambda *a, **kw: calls.append(kw["input_ids"].shape) or backbone_forward(*a, **kw)
    input_ids, attention_mask, keep = _collated_batch(model.config.vocab_size)
    logps = trainer._get_per_token_logps(model, input_ids, attention_mask, keep)
    return logps * attention_mask[:, -keep:], calls


def test_packed_rows_score_as_the_padded_batch_does():
    # SDPA reads a flattened row's documents off position_ids here, which is what lets the host check the packed path.
    padded, padded_calls = _logps(_tiny_model(), packed=False)
    packed, packed_calls = _logps(_tiny_model(), packed=True)
    assert padded_calls[0][0] == len(PROMPT_LENS), padded_calls
    assert len(packed_calls) == 1 and packed_calls[0][0] == 1, f"want one flattened call, got {packed_calls}"
    torch.testing.assert_close(packed, padded, **_TOL)
    assert padded.abs().sum() > 0


def test_packed_rows_train_as_the_padded_batch_does():
    grads = {}
    for packed in (False, True):
        model = _tiny_model()
        _logps(model, packed)[0].sum().backward()
        grads[packed] = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    assert grads[True].keys() == grads[False].keys() and grads[True]
    for name, grad in grads[False].items():
        torch.testing.assert_close(grads[True][name], grad, **_TOL, msg=name)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
