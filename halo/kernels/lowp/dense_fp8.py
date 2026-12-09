"""Family-scoped dense-FP8 default: retypes Inkling-2's frozen MLP gate/up/down projections to rowwise-scaled
``torch._scaled_mm`` compute. The config's ``lowp_*`` fields stay untouched (they drive the simulated/native paths);
this applies only when the config left low precision off, the family opted in, and ``HALO_DENSE_FP8`` is not 0.
Attention, embeddings, the LM head and norms stay bf16, so the LoRA adapters are untouched."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.lowp.linear import LowPrecisionLinear
from halo.kernels.lowp.scaled_mm import scaled_mm_linear

logger = logging.getLogger(__name__)

# The families whose reference rows declare dense-FP8 defaults, with the probe that measured the win.
DENSE_FP8_FAMILIES = frozenset({"inkling2"})


class Fp8ScaledMMLinear(nn.Linear):
    """A retyped ``nn.Linear`` whose forward runs rowwise-scaled FP8 ``torch._scaled_mm``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return scaled_mm_linear(x, self.weight, self.bias)


def apply_dense_fp8(model: nn.Module) -> dict:
    """Retype the dense MLP projections of a family that opted in. Returns ``{converted, skipped}``; a module that
    carries an instance-level forward (transformers' TP transforms) is skipped, never broken, per the LowPrecisionLinear
    guard."""
    model_type = getattr(getattr(model, "config", None), "model_type", "")
    if model_type not in DENSE_FP8_FAMILIES:
        return {"converted": 0, "skipped": 0}
    if not env_flag("HALO_DENSE_FP8", True):
        return {"converted": 0, "skipped": 0}
    converted, skipped = 0, 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear) or isinstance(module, LowPrecisionLinear | Fp8ScaledMMLinear):
            continue
        if not any(part in name for part in ("gate_proj", "up_proj", "down_proj")):
            continue
        if vars(module).get("forward") is not None:
            skipped += 1
            continue
        module.__class__ = Fp8ScaledMMLinear
        converted += 1
    logger.info("dense fp8: retyped %d MLP projections (%d skipped), family %s", converted, skipped, model_type)
    return {"converted": converted, "skipped": skipped}
