"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul
from halo.kernels.lowp.glu_fp8 import glu_fp8_b128_packed, glu_fp8_rowwise_packed
from halo.kernels.lowp.grouped_fp8 import (
    ep_expert_fp8_enabled,
    grouped_mm_fp8,
    grouped_mm_fp8_prequant,
    uses_b128_mode,
)
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine, latched as the fused kernel that computes it; one
        that does not match it keeps its bound ``forward``, since assigning the module would register it as a
        submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = resolve_softcapped_glu_mul(experts.act_fn)

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        if (
            sorted_tokens.is_cuda
            and not self.has_frozen_banks
            and self._lowp is None
            and self._stores_fused_glu
            and isinstance(self._fused_glu_mul, GluCombine)
            and ep_expert_fp8_enabled()
            and not self.gate_up_proj.requires_grad
            and not self.down_proj.requires_grad
            and sorted_tokens.shape[1] % 128 == 0
            and self._expert_intermediate_width() % 128 == 0
        ):
            w_gu = self.gate_up_proj.to(output_dtype)
            small_batch = sorted_tokens.shape[0] <= 64 * max(1, offs.shape[0])
            cache_mode = os.environ.get("HALO_EP_FP8_CACHE", "auto")
            if getattr(self, "_warming_fp8", False):
                allow_cache = False
            elif cache_mode == "all" or (cache_mode == "auto" and small_batch):
                allow_cache = True
            else:
                allow_cache = getattr(self, "_is_loop_expert", True)
            b128 = uses_b128_mode(sorted_tokens.shape[0], offs.shape[0])
            gate_up = grouped_mm_fp8(sorted_tokens, w_gu, offs=offs, allow_cache=allow_cache, small_batch=small_batch)
            if self._expert_adapters_enabled and "gate_up_proj" in self._expert_lora_attrs:
                lora_a = self.gate_up_proj_lora_A.to(output_dtype)
                lora_b = self.gate_up_proj_lora_B.to(output_dtype)
                hidden = self._grouped_mm(self.expert_lora_dropout(sorted_tokens), lora_a, offs=offs, lowp=False)
                gate_up = gate_up + self.expert_lora_scaling * self._grouped_mm(hidden, lora_b, offs=offs, lowp=False)
            glu_fn = glu_fp8_b128_packed if b128 else glu_fp8_rowwise_packed
            act_out, act_fp8, act_scale = glu_fn(gate_up, self._fused_glu_mul)
            w_down = self.down_proj.to(output_dtype)
            out = grouped_mm_fp8_prequant(act_out, act_fp8, act_scale, w_down, offs=offs, allow_cache=allow_cache, small_batch=small_batch)
            if self._expert_adapters_enabled and "down_proj" in self._expert_lora_attrs:
                lora_a = self.down_proj_lora_A.to(output_dtype)
                lora_b = self.down_proj_lora_B.to(output_dtype)
                hidden = self._grouped_mm(self.expert_lora_dropout(act_out), lora_a, offs=offs, lowp=False)
                out = out + self.expert_lora_scaling * self._grouped_mm(hidden, lora_b, offs=offs, lowp=False)
            return out
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
