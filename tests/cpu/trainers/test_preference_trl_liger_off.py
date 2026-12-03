#!/usr/bin/env python
"""DPO and KTO switch TRL's ``use_liger_kernel`` off before the distributed setup reads it, except where
TRL's chunked log-prob path provably reproduces the family's head transform — then the flag stands and the
forward's [batch, seq, vocab] logits plane is never materialized."""

import types

import pytest
import torch.nn as nn
from transformers import PretrainedConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.distributed_trainer import DistributedTrainerMixin
from halo.trainers.preference.dpo import DistributedDPOTrainer
from halo.trainers.preference.kto import DistributedKTOTrainer
from halo.trainers.preference.trl_preference import _trl_chunked_logps_covers
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model


class _SetupReached(Exception):
    pass


@pytest.fixture
def flag_at_setup(monkeypatch):
    seen = []

    def record(self, kwargs, *args, training_args=None, ctor_args=(), ctor_positions=None, **extra):
        config = kwargs.get("args") if "args" in kwargs else ctor_args[ctor_positions["args"]]
        seen.append(config.use_liger_kernel)
        raise _SetupReached

    monkeypatch.setattr(DistributedTrainerMixin, "_init_distributed_config", record)
    return seen


def _training_args(**overrides):
    return types.SimpleNamespace(**{"use_liger_kernel": True, **overrides})


def _model():
    model = nn.Linear(2, 2)
    model.config = PretrainedConfig(num_experts=8, output_router_logits=True, router_aux_loss_coef=0.01)
    return model


def _gemma4_wrapper():
    return tiny_family_model(
        TINY_MOE_VLM_FAMILIES["gemma4"], overrides={"final_logit_softcapping": 30.0}
    )


@pytest.mark.parametrize("trainer_cls", [DistributedDPOTrainer, DistributedKTOTrainer], ids=lambda c: c.__name__)
@pytest.mark.parametrize("positional", [False, True], ids=["keyword", "positional"])
def test_trls_liger_flag_is_off_before_the_distributed_setup(flag_at_setup, trainer_cls, positional):
    model, training_args = _model(), _training_args()
    call = ((model, None, training_args), {}) if positional else ((), {"model": model, "args": training_args})
    with pytest.raises(_SetupReached):
        trainer_cls(*call[0], parallelism_config=ParallelismConfig(), **call[1])
    assert flag_at_setup == [False]


@pytest.mark.parametrize("trainer_cls", [DistributedDPOTrainer, DistributedKTOTrainer], ids=lambda c: c.__name__)
def test_trls_liger_flag_stands_when_the_chunked_path_reproduces_the_head(flag_at_setup, trainer_cls):
    """Gemma 4's softcap is the ``(scale, softcap)`` pair the chunked path applies on top of the head's bias."""
    with pytest.raises(_SetupReached):
        trainer_cls(
            model=_gemma4_wrapper(), args=_training_args(), parallelism_config=ParallelismConfig()
        )
    assert flag_at_setup == [True]


@pytest.mark.parametrize("trainer_cls", [DistributedDPOTrainer, DistributedKTOTrainer], ids=lambda c: c.__name__)
def test_trls_liger_flag_drops_when_the_transform_exceeds_the_chunked_path(flag_at_setup, trainer_cls):
    """Inkling's μP hidden scale is a multiply TRL's chunked projection never applies."""
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling_mm_model"])
    with pytest.raises(_SetupReached):
        trainer_cls(model=model, args=_training_args(), parallelism_config=ParallelismConfig())
    assert flag_at_setup == [False]


@pytest.mark.parametrize(
    "arg_delta, kwarg_delta, expected",
    [
        ({"use_liger_kernel": False}, {}, False),
        ({"use_weighting": True}, {}, False),
        ({}, {"compute_metrics": object()}, False),
        ({}, {"peft_config": types.SimpleNamespace(is_prompt_learning=False, target_modules=["lm_head"])}, False),
        ({}, {"peft_config": types.SimpleNamespace(is_prompt_learning=True, target_modules=["o_proj"])}, False),
        ({"use_peft": True, "lora_target_modules": ["q_proj", "o_proj"]}, {}, True),
        ({"use_peft": True, "lora_target_modules": ["o_proj", "lm_head"]}, {}, False),
        # Gemma 4's config declares no output_router_logits, so TRL cannot enable the aux loss here.
        ({"router_aux_loss_coef": 0.01}, {}, True),
    ],
    ids=[
        "flag-already-off",
        "wpo-weighting",
        "compute-metrics",
        "peft-config-lm-head",
        "prompt-learning",
        "attention-lora",
        "lora-on-lm-head",
        "aux-coef-without-field",
    ],
)
def test_the_keep_predicate_reproduces_trls_own_refusals(arg_delta, kwarg_delta, expected):
    assert (
        _trl_chunked_logps_covers(_gemma4_wrapper(), _training_args(**arg_delta), kwarg_delta) is expected
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
