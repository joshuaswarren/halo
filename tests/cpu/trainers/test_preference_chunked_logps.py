#!/usr/bin/env python
"""TRLPreferenceMixin's hidden-state log-prob hook: TRL's chunked dispatch (``use_liger_kernel``) gets
``(logps, entropies, outputs)`` from the family head transform off the last hidden state — no logits
plane — while a model the head projection cannot reproduce keeps TRL's logits forward."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import PretrainedConfig

from halo.kernels.logprobs import selective_logprobs
from halo.trainers.preference.dpo import DistributedDPOTrainer
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

TOLERANCE = 1e-3


def _trainer():
    """The mixin methods' minimal host: ``__new__`` skips the constructor, and the hooks read only the
    attributes set here."""
    trainer = DistributedDPOTrainer.__new__(DistributedDPOTrainer)
    trainer.accelerator = SimpleNamespace(unwrap_model=lambda model: model)
    return trainer


def _gpt_oss(**overrides):
    return tiny_family_model(TINY_MOE_FAMILIES["gpt_oss"], overrides=overrides or None)


def _batch(model, seed=0):
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(2, model.config.vocab_size, (2, 12), generator=generator)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, -2:] = 0
    completion_mask = torch.zeros_like(input_ids)
    completion_mask[:, 5:] = 1
    return input_ids, attention_mask, completion_mask


def _reference_logps(model, input_ids, attention_mask, mask):
    """The logits path the hook replaces: fp32 log-probs at the same next-token positions."""
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    return selective_logprobs(logits[:, :-1], input_ids[:, 1:], row_mask=mask)


def test_chunked_logps_match_the_logits_forward():
    model = _gpt_oss()
    input_ids, attention_mask, completion_mask = _batch(model)
    mask = completion_mask[:, 1:].bool()
    trainer = _trainer()
    logps, entropies, outputs = trainer._get_per_token_logps_and_entropies(
        model,
        {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False},
        input_ids,
        completion_mask,
    )
    torch.testing.assert_close(logps, _reference_logps(model, input_ids, attention_mask, mask).float(),
                               rtol=TOLERANCE, atol=TOLERANCE)
    # The entropy is the fp32 softmax entropy at each masked position, zero elsewhere.
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits[:, :-1]
    ref_entropy = -(F.log_softmax(logits[mask].float(), dim=-1).exp() *
                    F.log_softmax(logits[mask].float(), dim=-1)).sum(-1)
    assert entropies.shape == mask.shape
    torch.testing.assert_close(entropies[mask], ref_entropy, rtol=TOLERANCE, atol=TOLERANCE)
    assert entropies[~mask].eq(0).all()


def test_router_aux_loss_is_reattached_from_router_logits():
    model = _gpt_oss(router_aux_loss_coef=0.01, output_router_logits=True)
    input_ids, attention_mask, completion_mask = _batch(model)
    trainer = _trainer()
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
        "output_router_logits": True,
    }
    _, _, outputs = trainer._get_per_token_logps_and_entropies(model, kwargs, input_ids, completion_mask)
    ref = model(**kwargs)
    assert outputs.aux_loss is not None and ref.aux_loss is not None
    torch.testing.assert_close(outputs.aux_loss, ref.aux_loss)


def test_logps_grad_reaches_the_head_weights():
    model = _gpt_oss()
    input_ids, attention_mask, completion_mask = _batch(model)
    trainer = _trainer()
    logps, _, _ = trainer._get_per_token_logps_and_entropies(
        model,
        {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False},
        input_ids,
        completion_mask,
    )
    logps.sum().backward()
    head = model.get_output_embeddings()
    assert head.weight.grad is not None and head.weight.grad.abs().sum() > 0


def test_non_transformers_model_stays_on_the_logits_path():
    model = torch.nn.Linear(4, 4)
    model.config = PretrainedConfig()
    trainer = _trainer()
    trainer.model = model
    assert trainer._chunked_logps_supported() is False


def test_transformers_model_resolves_the_chunked_path():
    model = _gpt_oss()
    trainer = _trainer()
    trainer.model = model
    assert trainer._chunked_logps_supported() is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
