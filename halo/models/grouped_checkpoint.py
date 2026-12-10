"""Grouped gradient checkpointing for the inkling2 loop model: one checkpoint call per ``HALO_CKPT_GROUP``
consecutive decoder layers instead of one per layer. Per-layer calls each save their full arg set — most of
it a fresh ~hundreds-of-MiB ``block_states``/``messages`` snapshot — and the retained set keeps the device
full enough at mid-sequence points that the adaptive skip never engages. Grouping saves the group's inputs
once (hidden states, the incoming ``block_states`` and the pass boundary tensors), divides the saved-input
footprint by the group factor, and produces identical outputs and gradients: the recompute replays the same
layer ops in the same order.

Install is env-gated (``HALO_CKPT_GROUP`` > 1). Layers inside a group are invoked through ``.forward``
directly — their own checkpoint wrapper stays out of the nest (reentrant checkpoints cannot nest)."""

from __future__ import annotations

import copy
import os
from typing import Unpack

import torch
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.utils import TransformersKwargs


def _group_size() -> int:
    try:
        return int(os.environ.get("HALO_CKPT_GROUP", "0"))
    except ValueError:
        return 0


def install_grouped_checkpoint(model) -> int:
    """Wrap the loop text-model's forward so each group of G layers runs under one checkpoint. Returns the
    group size in effect; 0 when the env is unset or the model is not the loop family."""
    group = _group_size()
    if group <= 1:
        return 0
    text = _loop_text_model(model)
    if text is None:
        print(f"[grpckpt] HALO_CKPT_GROUP={group} set but no loop text model found under {type(model).__name__}", flush=True)
        return 0
    cls = type(text)
    if getattr(cls, "_grouped_ckpt_installed", False):
        return group
    cls.forward = _grouped_text_forward(group)
    cls._grouped_ckpt_installed = True
    # stdout, not logger: compare.py's child processes don't surface INFO logging, and the last
    # verification job ran with the install silently skipped.
    print(f"[grpckpt] grouped checkpointing installed on {type(text).__name__}: {group} layers per call", flush=True)
    return group


def _loop_text_model(model):
    """The text model under any wrapper depth (PeftModel → ForCausalLM → model, or a VLM's language_model).
    ``loop_layer_index_start`` lives on the text config only, so the scan cannot land on a parent."""
    modules = model.modules() if hasattr(model, "modules") else [model]
    for cand in modules:
        cfg = getattr(cand, "config", None)
        if hasattr(cand, "layers") and hasattr(cfg, "loop_layer_index_start"):
            return cand
    return None


def _grouped_text_forward(group: int):
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance
    from transformers.cache_utils import DynamicCache

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, cache, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, is_sliding=True),
        }

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_num_passes - 1)]

        ckpt = self.layers[0]._gradient_checkpointing_func
        layers = list(self.layers)

        # ``cls.forward`` on each layer is transformers' checkpointing wrapper: the group calls ``.forward``
        # so the wrapper is the inner one inside the checkpoint, where on the recompute pass (grad enabled) it
        # would engage a nested checkpoint and null the cache kwargs — diverging from the pass it replays.
        for decoder_layer in layers:
            decoder_layer.gradient_checkpointing = False

        def layer_kwargs(decoder_layer):
            return dict(
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )

        def run_group(
            hidden_states, block_states, group_layers, prev_block_states, prev_hidden_states, cache_offset
        ):
            """One checkpointed segment: each (layer, kw, loop_idx) triple runs ``.forward`` so the layers'
            own checkpoint wrappers stay out of the nest. The pass-boundary tensors are top-level args so
            the checkpoint saves them and their gradients flow back; messages are re-derived by loop-layer
            index inside the segment, so the recompute produces the same values the forward did."""
            for decoder_layer, kw, loop_layer_idx in group_layers:
                call_kw = dict(kw)
                if cache_offset:
                    call_kw["cache_offset"] = cache_offset
                if loop_layer_idx is None:
                    new_hidden = decoder_layer.forward(hidden_states, block_states, **call_kw)
                else:
                    messages = self.message_input(prev_block_states, prev_hidden_states, loop_layer_idx)
                    new_hidden = decoder_layer.forward(hidden_states, block_states, messages, **call_kw)
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                hidden_states = new_hidden
            return hidden_states, block_states

        def run_segment(segment, hidden_states, block_states, prev_block_states, prev_hidden_states, cache_offset):
            """``segment`` items are (layer, kw, loop_idx) triples; each group of ``group`` runs under one
            checkpoint call whose saved tensors are the group's inputs."""
            for i in range(0, len(segment), group):
                # A reentrant checkpoint's outputs carry a gradient only if an input does; the layers bypass
                # ``__call__`` (and its gradient-carrying-input fix), so the group's first float tensor is
                # marked instead — the same detached-alias semantics as the stock path.
                if torch.is_grad_enabled() and not any(
                    isinstance(arg, torch.Tensor) and arg.requires_grad
                    for arg in (hidden_states, block_states, prev_block_states, prev_hidden_states)
                ):
                    hidden_states = hidden_states.detach().requires_grad_()
                hidden_states, block_states = ckpt(
                    run_group,
                    hidden_states,
                    block_states,
                    segment[i : i + group],
                    prev_block_states,
                    prev_hidden_states,
                    cache_offset,
                )
            return hidden_states, block_states

        def seg(layers_slice, with_messages):
            return [(l, layer_kwargs(l), i if with_messages else None) for i, l in enumerate(layers_slice)]

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        hidden_states, block_states = run_segment(
            seg(layers[:loop_start], False), hidden_states, block_states, None, None, 0
        )

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        hidden_states, block_states = run_segment(
            seg(layers[loop_start:loop_end], False), hidden_states, block_states, None, None, 0
        )

        for loop_idx in range(1, self.config.loop_num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            hidden_states, block_states = run_segment(
                seg(layers[loop_start:loop_end], True),
                hidden_states,
                block_states,
                previous_block_states,
                previous_hidden_states,
                cache_offset,
            )

        hidden_states, block_states = run_segment(
            seg(layers[loop_end:], False), hidden_states, block_states, None, None, 0
        )

        hidden_states = self.final_input(block_states, hidden_states)[0]
        hidden_states = self.norm(hidden_states).to(inputs_embeds.dtype)
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    return forward
