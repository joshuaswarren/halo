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
import traceback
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

# ---------------------------------------------------------------------------
# Dual-graph layers (HALO_LAYER_GRAPHS): replace per-layer checkpointing with
# torch.cuda.make_graphed_callables per (layer, pass) sharing one memory pool.
# ---------------------------------------------------------------------------
#
# The 4096x1/8192x1 points are launch-bound: ~17k kernel launches per step leave the GPU ~30% idle, and
# grouped checkpointing proved those launches live inside the layers, not in the checkpoint machinery.
# Each graphed (layer, loop-pass) replays that invocation's forward and backward as two captured CUDA
# graphs — ~48 graph replays per step instead of ~17k launches — and the shared pool holds activations
# the checkpoints used to save-and-recompute, so recompute work disappears entirely.
#
# Capture is lazy: the first training forward runs the stock per-layer-checkpointed path (same behavior
# and memory as the unpatched model) while recording each invocation's real tensor args, so the sample
# args handed to ``make_graphed_callables`` carry exactly the right requires_grad pattern. After that
# forward returns, one ``make_graphed_callables`` call captures fwd 1..N then bwd N..1 in execution
# order over a shared pool; step 2 onward replays. A capture failure restores the stock class forward
# and the run continues checkpointed — the recording pass is semantics-identical, so nothing is lost.
#
# Correctness boundary: every tensor input (hidden states, block/messages, masks, position ids) is a
# graph arg — the Graphed wrapper copies fresh values into the static surfaces each call, so batch
# content may vary. Only non-tensor values (cache=None, cache_offset, scalar kwargs) are baked. The
# shared-pool contract requires capture order == execution order; the recording pass guarantees it.

_GRAPHS_SAMPLE_RG = 0


def _layer_graphs_mode() -> str | None:
    raw = os.environ.get("HALO_LAYER_GRAPHS")
    if raw is None:
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8:
            return "layers"
        return None
    if raw in ("", "0"):
        return None
    return raw if raw in ("full", "full2", "full3", "full4") else "layers"


def _layer_graphs_warmup() -> int:
    try:
        return int(os.environ.get("HALO_GRAPHS_WARMUP", "3"))
    except ValueError:
        return 3


def _layer_graphs_stride() -> int:
    """HALO_GRAPHS_EVERY: capture every n-th recorded layer invocation (default 1 = all). Selective
    coverage spreads captured graphs evenly across pre/loop/post segments; invocations left out keep
    their checkpointed stock call, so step-1 semantics and recompute memory savings are preserved."""
    try:
        return max(1, int(os.environ.get("HALO_GRAPHS_EVERY", "1")))
    except ValueError:
        return 1


# Measured on B200: one graphed layer call retains ~15 GiB at 10k tokens (inputs + outputs +
# saved-for-backward in the shared capture pool), i.e. ~1.5 MiB/token. 1.7 adds margin.
_GRAPH_RETENTION_BYTES_PER_TOKEN = 1_700_000


def _layer_graphs_budget() -> int:
    """HALO_GRAPHS_FREE_GIB: free VRAM (GiB) to leave uncommitted for the optimizer/backward when
    sizing graph coverage. 0 = no budget, capture every recorded call (default)."""
    try:
        return max(0, int(os.environ.get("HALO_GRAPHS_FREE_GIB", "0")))
    except ValueError:
        return 0


def _layer_graphs_stride_table(tokens: int) -> int:
    """HALO_GRAPHS_STRIDE_TABLE: comma list of ``max_tokens:stride`` — first entry whose max_tokens
    covers the call's token count wins. Which calls get graphed matters as much as how many (the
    subset decides the win), and n_fit jitters run to run at the free-memory boundary; the table
    pins the measured-best subset per size class deterministically. Memory still raises the stride
    above the table value when fewer calls fit."""
    raw = os.environ.get("HALO_GRAPHS_STRIDE_TABLE")
    if raw is None:
        return 1 if tokens <= 1536 else 999
    try:
        for entry in raw.split(","):
            bound, _, stride = entry.partition(":")
            if tokens <= int(bound):
                return max(1, int(stride))
    except ValueError:
        pass
    return 1


def _layer_graphs_reserve_cap() -> int:
    """HALO_GRAPHS_RESERVE_GIB: absolute cap (GiB) on the total memory graphed calls may pin in the
    shared capture pool, independent of current free VRAM. Per-call retention scales with tokens, so
    a fixed cap widens coverage at small points and tightens it at xmax. 0 = no cap (default)."""
    try:
        return max(0, int(os.environ.get("HALO_GRAPHS_RESERVE_GIB", "0")))
    except ValueError:
        return 0


def _tokens_per_call(state, order) -> int:
    for key in order:
        for t in state["samples"][key].values():
            if isinstance(t, torch.Tensor) and t.dim() >= 2:
                return t.shape[0] * t.shape[1]
    return 0


def _graphs_compile() -> bool:
    return os.environ.get("HALO_GRAPHS_COMPILE", "0").strip().lower() in (
        "1", "true", "yes", "on"
    )


def _compiled_layer_forward(layer):
    """Inductor-fused forward for a loop layer, compiled once per layer object and shared by its
    pass-role callables. ``max-autotune-no-cudagraphs`` requests fusion + Triton autotune for the
    kernels that land inside the CUDA graph; Inductor's own graph wrapper stays off because
    ``make_graphed_callables`` owns the graphs."""
    fn = getattr(layer, "_graphs_compiled_forward", None)
    if fn is None:
        fn = torch.compile(
            layer.forward, mode="max-autotune-no-cudagraphs", dynamic=False
        )
        layer._graphs_compiled_forward = fn
    return fn


class _GraphedLayerCall(torch.nn.Module):
    """One (layer, pass-role) invocation as a Module: ``make_graphed_callables`` appends a Module's
    parameters to the graph's input surface, so attention LoRA and message gates still train through
    the captured backward. A plain-function callable would leave every parameter grad-less."""

    def __init__(self, layer, arg_names: list[str], baked_kwargs: dict):
        super().__init__()
        self.layer = layer
        self.arg_names = arg_names
        self.baked_kwargs = baked_kwargs
        self._layer_fn = _compiled_layer_forward(layer) if _graphs_compile() else layer.forward

    def forward(self, *args):
        vals = dict(zip(self.arg_names, args))
        hidden_states = vals.pop("hidden_states")
        block_states = vals.pop("block_states")
        messages = vals.pop("messages", None)
        kw = dict(self.baked_kwargs)
        kw.update(vals)
        new_hidden = self._layer_fn(
            hidden_states, block_states, *(() if messages is None else (messages,)), **kw
        )
        if self.layer.is_block_boundary:
            block_states = torch.cat(
                [block_states.to(new_hidden.device), hidden_states.unsqueeze(-2)], dim=-2
            )
        return new_hidden, block_states


class _GraphedMessageCall(torch.nn.Module):
    """One (pass, loop-layer) ``message_input`` invocation as a Module. ``loop_layer_idx`` is baked:
    it only indexes ``message_module.query``, which rides the graph's parameter input surface."""

    def __init__(self, message_module, loop_layer_idx):
        super().__init__()
        self.message_module = message_module
        self.loop_layer_idx = loop_layer_idx

    def forward(self, block_states, partial_block_states):
        return self.message_module(block_states, partial_block_states, self.loop_layer_idx)


class _GraphedTailCall(torch.nn.Module):
    """``final_input`` + ``norm`` + the final dtype cast as one captured callable."""

    def __init__(self, final_input, norm, dtype):
        super().__init__()
        self.final_input = final_input
        self.norm = norm
        self.dtype = dtype

    def forward(self, block_states, hidden_states):
        return self.norm(self.final_input(block_states, hidden_states)[0]).to(self.dtype)


def tag_loop_experts(model) -> None:
    text = _loop_text_model(model)
    if text is None:
        return
    cfg = text.config
    start = getattr(cfg, "loop_layer_index_start", -1)
    end = getattr(cfg, "loop_layer_index_end", -1)
    for i, layer in enumerate(text.layers):
        is_loop = (start <= i < end)
        for attr in ("mlp", "block_sparse_moe"):
            m = getattr(layer, attr, None)
            if m is not None:
                m._is_loop_expert = is_loop


def install_layer_graphs(model) -> int:
    """Wrap the loop text-model's forward so the model replays captured CUDA graphs after a one-time
    recording+capture step. Returns 1 when installed, 0 when disabled or not the loop family.
    ``HALO_LAYER_GRAPHS=full`` captures the whole forward as one graph pair; any other truthy value
    captures one graph pair per (layer, pass)."""
    mode = _layer_graphs_mode()
    if mode is None:
        return 0
    text = _loop_text_model(model)
    if text is None:
        print(
            f"[layergraphs] HALO_LAYER_GRAPHS set but no loop text model under {type(model).__name__}",
            flush=True,
        )
        return 0
    cls = type(text)
    if getattr(cls, "_layer_graphs_installed", False):
        return 1
    cls._graph_fallback_forward = cls.forward
    cls.forward = (
        _full_graph_text_forward(mode)
        if mode in ("full", "full2", "full3", "full4")
        else _graphed_text_forward()
    )
    cls._layer_graphs_installed = True
    # stdout, not logger: compare.py's child processes don't surface INFO logging.
    print(f"[layergraphs] {mode} graph mode installed on {cls.__name__}", flush=True)
    return 1


def _graphed_text_forward():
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
        state = self.__dict__.setdefault(
            "_layer_graph_state", {"ready": False, "failed": False, "layers": None}
        )
        if not self.training or not torch.is_grad_enabled():
            return type(self)._graph_fallback_forward(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        default_position_ids = position_ids is None
        if default_position_ids:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        # Masks and relative distances depend only on (shape, dtype, device, attention_mask content) for a
        # training step: build once per point instead of once per step. The all-ones benchmark mask costs one
        # torch.equal (~20us sync) instead of three mask builders + two distance builds; caller-supplied
        # position_ids or a live KV cache bypass the cache entirely.
        mask_key = (inputs_embeds.shape, inputs_embeds.dtype, inputs_embeds.device)
        cached_masks = state.get("mask_cache")
        if (
            default_position_ids
            and cache is None
            and cached_masks is not None
            and cached_masks[0] == mask_key
            and (attention_mask is None) == (cached_masks[3] is None)
            and (attention_mask is None or torch.equal(attention_mask, cached_masks[3]))
        ):
            causal_mask_mapping, relative_distance_mapping = cached_masks[1], cached_masks[2]
            position_ids = cached_masks[4]
        else:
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
            if default_position_ids and cache is None:
                state["mask_cache"] = (
                    mask_key,
                    causal_mask_mapping,
                    relative_distance_mapping,
                    attention_mask.detach().clone() if attention_mask is not None else None,
                    position_ids,
                )

        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        num_loop_layers = loop_end - loop_start

        if not state["ready"] and not state["failed"]:
            tokens_per_call = inputs_embeds.shape[0] * inputs_embeds.shape[1]
            expected_total = (
                loop_start
                + num_loop_layers * self.config.loop_num_passes
                + (len(self.layers) - loop_end)
            )
            if max(_layer_graphs_stride(), _layer_graphs_stride_table(tokens_per_call)) >= expected_total:
                state["failed"] = True

        if state["failed"]:
            # Pass the (cached) mask dict straight in: the stock forward accepts a prebuilt mapping,
            # so the un-graphed points skip the per-step mask construction too.
            return type(self)._graph_fallback_forward(
                self,
                input_ids=None,
                attention_mask=causal_mask_mapping,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if cache is not None and len(cache.layers) == self.config.num_hidden_layers:
            loop_cache_layers = cache.layers[loop_start:loop_end]
            cache.layers += [copy.deepcopy(layer) for layer in loop_cache_layers * (self.config.loop_num_passes - 1)]

        layers = list(self.layers)
        state["layers"] = layers
        ready = state["ready"]
        if not ready:
            state["aux"] = os.environ.get("HALO_GRAPHS_AUX", "1").strip().lower() in (
                "1", "true", "yes", "on"
            )
            state["order"] = []
            state["samples"] = {}
            state["specs"] = {}
            # The recording pass must stay checkpointed: on big-VRAM parts the adaptive skip would
            # otherwise run it eager and pin ~all of memory, leaving nothing for the capture pools.
            # The skip threshold is baked into the closure at install, so bypass the adaptive layer
            # on each decoder layer via its functools.__wrapped__ (the scoped inner) instead of env.
            state["ckpt_funcs"] = {
                layer: fn
                for layer in layers
                if (fn := getattr(layer, "_gradient_checkpointing_func", None))
                and getattr(fn, "__wrapped__", None)
            }
            for layer, fn in state["ckpt_funcs"].items():
                layer._gradient_checkpointing_func = fn.__wrapped__

        def layer_kwargs(decoder_layer, cache_offset=0):
            kw = dict(
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=cache,
                position_ids=position_ids,
                **kwargs,
            )
            if cache_offset:
                kw["cache_offset"] = cache_offset
            return kw

        def call_layer(decoder_layer, key, hidden_states, block_states, messages, cache_offset):
            kw = layer_kwargs(decoder_layer, cache_offset)
            shim = state["shims"].get(key) if ready else None
            if shim is not None:
                names = state["specs"][key][2]
                arg_vals = {"hidden_states": hidden_states, "block_states": block_states}
                if messages is not None:
                    arg_vals["messages"] = messages
                arg_vals.update(kw)
                samples = state["samples"][key]
                args = []
                for name in names:
                    arg, sample = arg_vals[name], samples[name]
                    if arg.shape != sample.shape:
                        raise RuntimeError(
                            f"[layergraphs] arg {name} shape drifted {tuple(sample.shape)} -> "
                            f"{tuple(arg.shape)} at {key}: fixed-shape graphs cannot follow"
                        )
                    if arg.requires_grad != sample.requires_grad:
                        if not sample.requires_grad:
                            raise RuntimeError(
                                f"[layergraphs] arg {name} requires_grad drifted at {key}"
                            )
                        arg = arg.detach().requires_grad_(True)
                    args.append(arg)
                return shim(*args)

            # Recording pass, or an invocation left outside selective coverage (HALO_GRAPHS_EVERY): run
            # the stock per-layer-checkpointed call so memory and semantics are unchanged. On the
            # recording pass, record the real tensor args (their requires_grad pattern must match the
            # graph's).
            if not any(
                isinstance(arg, torch.Tensor) and arg.requires_grad
                for arg in (hidden_states, block_states, messages)
            ):
                hidden_states = hidden_states.detach().requires_grad_()
            if not ready:
                tensor_names, baked, samples = [], {}, {}
                base_vals = {"hidden_states": hidden_states, "block_states": block_states}
                if messages is not None:
                    base_vals["messages"] = messages
                for name, val in [*base_vals.items(), *kw.items()]:
                    if isinstance(val, torch.Tensor):
                        tensor_names.append(name)
                        samples[name] = val
                    else:
                        baked[name] = val
                state["order"].append(key)
                state["samples"][key] = samples
                state["specs"][key] = ("layer", decoder_layer, tensor_names, baked)
            new_hidden = decoder_layer.forward(
                hidden_states, block_states, *(() if messages is None else (messages,)), **kw
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat(
                    [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                )
            return new_hidden, block_states

        def run_segment(segment, hidden_states, block_states, prev_block_states, prev_hidden_states, cache_offset):
            for decoder_layer, key, loop_layer_idx in segment:
                if loop_layer_idx is None:
                    messages = None
                else:
                    mkey = ("msg", key[0], loop_layer_idx)
                    shim = state["shims"].get(mkey) if ready else None
                    if shim is not None:
                        messages = shim(prev_block_states, prev_hidden_states)
                    else:
                        messages = self.message_input(
                            prev_block_states, prev_hidden_states, loop_layer_idx
                        )
                        if not ready and state["aux"]:
                            # One callable per (pass, layer): the shared capture pool gives each graphed
                            # callable a fixed output region, so a second same-step replay of one
                            # callable would clobber the first call's saved-for-backward tensors.
                            state["order"].append(mkey)
                            state["samples"][mkey] = {
                                "block_states": prev_block_states,
                                "partial_block_states": prev_hidden_states,
                            }
                            state["specs"][mkey] = (
                                "msg",
                                (self.message_input, loop_layer_idx),
                                ["block_states", "partial_block_states"],
                                {},
                            )
                hidden_states, block_states = call_layer(
                    decoder_layer, key, hidden_states, block_states, messages, cache_offset
                )
            return hidden_states, block_states

        def seg(layers_slice, role, with_messages):
            return [(l, (role, i), i if with_messages else None) for i, l in enumerate(layers_slice)]

        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        hidden_states, block_states = run_segment(
            seg(layers[:loop_start], "pre", False), hidden_states, block_states, None, None, 0
        )

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        hidden_states, block_states = run_segment(
            seg(layers[loop_start:loop_end], "loop0", False), hidden_states, block_states, None, None, 0
        )

        for loop_idx in range(1, self.config.loop_num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
            hidden_states, block_states = run_segment(
                seg(layers[loop_start:loop_end], f"loop{loop_idx}", True),
                hidden_states,
                block_states,
                previous_block_states,
                previous_hidden_states,
                cache_offset,
            )

        hidden_states, block_states = run_segment(
            seg(layers[loop_end:], "post", False), hidden_states, block_states, None, None, 0
        )

        tail_shim = state["shims"].get(("tail",)) if ready else None
        if tail_shim is not None:
            hidden_states = tail_shim(block_states, hidden_states)
        else:
            if not ready and state["aux"]:
                state["order"].append(("tail",))
                state["samples"][("tail",)] = {
                    "block_states": block_states,
                    "hidden_states": hidden_states,
                }
                state["specs"][("tail",)] = (
                    "tail",
                    (self, inputs_embeds.dtype),
                    ["block_states", "hidden_states"],
                    {},
                )
            hidden_states = self.final_input(block_states, hidden_states)[0]
            hidden_states = self.norm(hidden_states).to(inputs_embeds.dtype)

        if not ready:
            for layer, fn in state.pop("ckpt_funcs", {}).items():
                layer._gradient_checkpointing_func = fn
            try:
                state["shims"] = _capture_layer_graphs(state)
                if state["shims"]:
                    try:
                        state["shims"].update(_capture_aux_graphs(state))
                    except Exception as aux_exc:
                        # Aux capture has its own pool and its own failure domain: keep the layer graphs.
                        print(
                            f"[layergraphs] aux capture failed, messages/tail stay eager: "
                            f"{type(aux_exc).__name__}: {aux_exc}",
                            flush=True,
                        )
                state["ready"] = True
                print(f"[layergraphs] captured {len(state['shims'])} graphs", flush=True)
            except Exception as exc:
                state["failed"] = True
                _restore_graph_fallback(self, state)
                print(
                    f"[layergraphs] capture failed, restored stock forward: {type(exc).__name__}: {exc}\n"
                    + traceback.format_exc(),
                    flush=True,
                )
        return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=cache)

    return forward


def _capture_layer_graphs(state):
    """Build one ``_GraphedLayerCall`` per recorded invocation and capture them all in execution order so
    the shared pool's fwd-1..N / bwd-N..1 contract matches the live workload. The layers' own checkpoint
    wrappers must be off before capture: ``torch.utils.checkpoint`` inside a capture nests RNG bookkeeping
    the graph cannot replay."""
    order = [key for key in state["order"] if state["specs"][key][0] == "layer"]
    total = len(order)
    tokens_per_call = _tokens_per_call(state, order)
    stride = max(_layer_graphs_stride(), _layer_graphs_stride_table(tokens_per_call))
    reserve_gib = _layer_graphs_budget()
    cap_gib = _layer_graphs_reserve_cap()
    if (reserve_gib or cap_gib) and torch.cuda.is_available():
        cached_slack = max(0, torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
        free_bytes = torch.cuda.mem_get_info()[0] + cached_slack - reserve_gib * (1 << 30)
        est_per_call = _GRAPH_RETENTION_BYTES_PER_TOKEN * tokens_per_call
        n_fit = max(0, int(free_bytes // max(1, est_per_call)))
        if cap_gib:
            n_fit = min(n_fit, int(cap_gib * (1 << 30) // max(1, est_per_call)))
        n = min(total, n_fit)
        if n == 0:
            print(
                f"[layergraphs] HALO_GRAPHS_FREE_GIB={reserve_gib}: 0 calls fit "
                f"(est {est_per_call / (1 << 30):.1f} GiB/graph, free {free_bytes / (1 << 30):.1f} GiB), "
                f"all layers stay checkpointed",
                flush=True,
            )
            return {}
        stride = max(stride, -(-total // n))
    if stride >= total:
        return {}
    if stride > 1:
        order = order[::stride]
        print(
            f"[layergraphs] selective coverage: {len(order)}/{total} layer calls graphed "
            f"(stride {stride}), rest stay checkpointed",
            flush=True,
        )
    if not order:
        return {}
    saved_gc = {id(layer): layer.gradient_checkpointing for layer in state["layers"]}
    graphed_layers = {id(state["specs"][key][1]) for key in order}
    for decoder_layer in state["layers"]:
        if id(decoder_layer) in graphed_layers:
            decoder_layer.gradient_checkpointing = False
    try:
        callables = tuple(
            _GraphedLayerCall(target, names, baked)
            for key in order
            for _, target, names, baked in (state["specs"][key],)
        )
        sample_args = tuple(
            tuple(
                state["samples"][key][name]
                .detach()
                .clone()
                .requires_grad_(state["samples"][key][name].requires_grad)
                for name in state["specs"][key][2]
            )
            for key in order
        )
        graphed = torch.cuda.make_graphed_callables(
            callables,
            sample_args,
            num_warmup_iters=_layer_graphs_warmup(),
            allow_unused_input=True,
        )
        return dict(zip(order, graphed))
    finally:
        # Once captured, graphed invocations replay via CUDA graphs without invoking layer.forward;
        # restoring gradient_checkpointing preserves checkpointing on any ungraphed pass of a loop layer.
        for decoder_layer in state["layers"]:
            if id(decoder_layer) in saved_gc:
                decoder_layer.gradient_checkpointing = saved_gc[id(decoder_layer)]


def _capture_aux_graphs(state):
    """Capture the non-layer eager islands (message_input calls, final_input+norm tail) in a second,
    isolated ``make_graphed_callables`` call: separate pool, separate failure domain."""
    order = [key for key in state["order"] if state["specs"][key][0] in ("msg", "tail")]
    if not order:
        return {}
    callables = []
    for key in order:
        kind, target, _, _ = state["specs"][key]
        if kind == "msg":
            module, loop_layer_idx = target
            callables.append(_GraphedMessageCall(module, loop_layer_idx))
        else:
            text, dtype = target
            callables.append(_GraphedTailCall(text.final_input, text.norm, dtype))
    sample_args = tuple(
        tuple(
            state["samples"][key][name]
            .detach()
            .clone()
            .requires_grad_(state["samples"][key][name].requires_grad)
            for name in state["specs"][key][2]
        )
        for key in order
    )
    graphed = torch.cuda.make_graphed_callables(
        tuple(callables),
        sample_args,
        num_warmup_iters=_layer_graphs_warmup(),
        allow_unused_input=True,
    )
    return dict(zip(order, graphed))


def _restore_graph_fallback(text, state):
    """Undo everything the graph path touched so the stock checkpointed forward works again."""
    if state.get("layers"):
        for decoder_layer in state["layers"]:
            decoder_layer.gradient_checkpointing = True
    cls = type(text)
    cls.forward = cls._graph_fallback_forward
    cls._layer_graphs_installed = False


# Whole-forward graph (HALO_LAYER_GRAPHS=full): the loop's layer sequence is fixed for a given
# row, so the entire text forward can be ONE captured graph pair instead of 48. Replay costs one
# dispatch per step instead of ~48 staging+replay pairs — the win is biggest at the small points
# where per-callable host overhead dominates. Memory is the same eager-equivalent profile.

_FULL_ARG_NAMES = (
    "inputs_embeds",
    "full_mask",
    "sw_mask",
    "la_mask",
    "fa_dist",
    "sw_dist",
    "position_ids",
)


class _WholeForwardCall(torch.nn.Module):
    """The loop text forward as one callable (``part=None``) or one half of the two-callable split:
    ``part="loop"`` runs through the last loop pass; ``part="b"`` runs the post-loop layers and
    takes ``hidden_states``/``block_states`` as its first args. Holding the text model as a
    submodule puts every parameter (LoRA, message gates, frozen banks) on the input surface."""

    def __init__(self, text, arg_names: list[str], baked: dict, part: str | None = None):
        super().__init__()
        self._text = text
        self._arg_names = tuple(arg_names)
        self._baked = baked
        self._part = part

    def forward(self, *args):
        vals = dict(zip(self._arg_names, args))
        if self._part == "b":
            hidden_states = vals.pop("hidden_states")
            block_states = vals.pop("block_states")
            return _raw_post_loop(self._text, hidden_states, block_states, vals, self._baked)
        if self._part == "rest":
            hidden_states = vals.pop("hidden_states")
            block_states = vals.pop("block_states")
            return _raw_rest(self._text, hidden_states, block_states, vals, self._baked)
        if self._part == "passes":
            prev_hidden = vals.pop("prev_hidden_states")
            prev_block = vals.pop("prev_block_states")
            pre_hidden = vals.pop("pre_loop_hidden_states")
            pre_block = vals.pop("pre_loop_block_states")
            return _raw_loop_passes(
                self._text, prev_hidden, prev_block, pre_hidden, pre_block, vals, self._baked
            )
        return _raw_loop_body(self._text, vals, self._baked, upto=self._part)


def _loop_ctx(text, vals: dict, baked: dict):
    """Shared machinery for the loop-text body: mask/distance picks plus the per-layer call
    and segment runner, so the body can run whole or split into capture callables."""
    pick = lambda name: vals.get(name, baked["vals"].get(name))
    causal_mask_mapping = {
        "full_attention": pick("full_mask"),
        "sliding_attention": pick("sw_mask"),
        "linear_attention": pick("la_mask"),
    }
    relative_distance_mapping = {
        "full_attention": pick("fa_dist"),
        "sliding_attention": pick("sw_dist"),
    }
    position_ids = pick("position_ids")
    layers = list(text.layers)

    def call(decoder_layer, hidden_states, block_states, messages, cache_offset):
        kw = dict(
            attention_mask=causal_mask_mapping[decoder_layer.attention_type],
            relative_distance=relative_distance_mapping[decoder_layer.attention_type],
            conv_mask=causal_mask_mapping["linear_attention"],
            cache=None,
            position_ids=position_ids,
            **baked["kwargs"],
        )
        if cache_offset:
            kw["cache_offset"] = cache_offset
        new_hidden = decoder_layer.forward(
            hidden_states, block_states, *(() if messages is None else (messages,)), **kw
        )
        if decoder_layer.is_block_boundary:
            block_states = torch.cat(
                [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
            )
        return new_hidden, block_states

    def run_segment(segment, hidden_states, block_states, prev_block_states, prev_hidden_states, cache_offset):
        for decoder_layer, loop_layer_idx in segment:
            messages = (
                None
                if loop_layer_idx is None
                else text.message_input(prev_block_states, prev_hidden_states, loop_layer_idx)
            )
            hidden_states, block_states = call(
                decoder_layer, hidden_states, block_states, messages, cache_offset
            )
        return hidden_states, block_states

    def seg(layers_slice, with_messages):
        return [(l, i if with_messages else None) for i, l in enumerate(layers_slice)]

    return layers, seg, run_segment


def _raw_loop_body(text, vals: dict, baked: dict, upto: str | None = None):
    """The loop text forward below the mask/position prefix: every layer called raw (checkpoint
    flags off under capture), block_states and messages inside, returning the final hidden states.
    ``upto="loop"`` stops after the last loop pass (post-loop layers excluded) so the body can
    split into two capture callables there."""
    layers, seg, run_segment = _loop_ctx(text, vals, baked)
    loop_start = text.config.loop_layer_index_start
    loop_end = text.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start

    hidden_states = vals["inputs_embeds"]
    block_states = hidden_states.new_zeros(*hidden_states.shape[:-1], 0, hidden_states.shape[-1])

    hidden_states, block_states = run_segment(
        seg(layers[:loop_start], False), hidden_states, block_states, None, None, 0
    )
    pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
    if upto == "pre":
        return hidden_states, block_states
    num_pre_loop_blocks = pre_loop_block_states.shape[-2]
    hidden_states, block_states = run_segment(
        seg(layers[loop_start:loop_end], False), hidden_states, block_states, None, None, 0
    )
    if upto == "pass1":
        return hidden_states, block_states, pre_loop_hidden_states, pre_loop_block_states
    for loop_idx in range(1, text.config.loop_num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        cache_offset = text.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
        hidden_states, block_states = run_segment(
            seg(layers[loop_start:loop_end], True),
            hidden_states,
            block_states,
            previous_block_states,
            previous_hidden_states,
            cache_offset,
        )
    if upto == "loop":
        return hidden_states, block_states
    hidden_states, block_states = run_segment(
        seg(layers[loop_end:], False), hidden_states, block_states, None, None, 0
    )
    return hidden_states, block_states


def _raw_loop_passes(
    text, hidden_states, block_states, pre_loop_hidden_states, pre_loop_block_states, vals, baked
):
    """Loop passes 2..N plus the post-loop layers — the second half of the three-way split."""
    layers, seg, run_segment = _loop_ctx(text, vals, baked)
    loop_start = text.config.loop_layer_index_start
    loop_end = text.config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start
    num_pre_loop_blocks = pre_loop_block_states.shape[-2]
    for loop_idx in range(1, text.config.loop_num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        cache_offset = text.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start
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
    return hidden_states, block_states


def _raw_rest(text, hidden_states, block_states, vals: dict, baked: dict):
    """Pass 1 plus everything after it — the second half of the pre-loop split (``full4``).
    The incoming boundary tensors ARE the pre-loop boundary values every pass reuses."""
    layers, seg, run_segment = _loop_ctx(text, vals, baked)
    loop_start = text.config.loop_layer_index_start
    loop_end = text.config.loop_layer_index_end
    pre_hidden, pre_block = hidden_states, block_states
    hidden_states, block_states = run_segment(
        seg(layers[loop_start:loop_end], False), hidden_states, block_states, None, None, 0
    )
    return _raw_loop_passes(
        text, hidden_states, block_states, pre_hidden, pre_block, vals, baked
    )


def _raw_post_loop(text, hidden_states, block_states, vals: dict, baked: dict):
    """The post-loop layers only — the second half of the two-callable whole-forward split."""
    layers, seg, run_segment = _loop_ctx(text, vals, baked)
    loop_end = text.config.loop_layer_index_end
    return run_segment(
        seg(layers[loop_end:], False), hidden_states, block_states, None, None, 0
    )


def _raw_loop_tail(text, hidden_states, block_states, dtype):
    """The tail below the graph: final residual mix + norm run eagerly every step. They stay out of
    the captured region because the whole-model backward capture hits a default-stream autograd node
    in this tail (pytorch#164302); per-layer captures never covered it."""
    hidden_states = text.final_input(block_states, hidden_states)[0]
    return text.norm(hidden_states).to(dtype)


def _full_graph_text_forward(mode: str = "full"):
    from transformers.masking_utils import (
        create_causal_mask,
        create_recurrent_attention_mask,
        create_sliding_window_causal_mask,
    )
    from transformers.models.inkling2_loop.modeling_inkling2_loop import get_relative_distance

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
        state = self.__dict__.setdefault(
            "_layer_graph_state", {"ready": False, "failed": False, "layers": None}
        )
        fallback = type(self)._graph_fallback_forward
        if (
            state["failed"]
            or not self.training
            or not torch.is_grad_enabled()
            or cache is not None
            or use_cache
        ):
            return fallback(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
        if not isinstance(attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }
        else:
            causal_mask_mapping = attention_mask
        relative_distance_mapping = {
            "full_attention": get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": get_relative_distance(inputs_embeds, None, is_sliding=True),
        }
        candidates = dict(
            zip(
                _FULL_ARG_NAMES,
                (
                    inputs_embeds,
                    causal_mask_mapping["full_attention"],
                    causal_mask_mapping["sliding_attention"],
                    causal_mask_mapping["linear_attention"],
                    relative_distance_mapping["full_attention"],
                    relative_distance_mapping["sliding_attention"],
                    position_ids,
                ),
            )
        )
        for name, val in kwargs.items():
            if isinstance(val, torch.Tensor):
                candidates[name] = val
        if state["ready"]:
            args_a = [candidates[name] for name in state["arg_names"]]
            outs = state["shim_a"](*args_a)
            if state["mode"] in ("full2", "full3", "full4"):
                hidden_states, block_states = state["shim_b"](*outs, *args_a)
            else:
                hidden_states, block_states = outs
            hidden_states = _raw_loop_tail(self, hidden_states, block_states, inputs_embeds.dtype)
            return MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)

        # Step 1 records the outer args, then runs the stock checkpointed forward verbatim — the
        # same semantics and memory as the unpatched model — and captures after it returns. In
        # full2 mode the raw body itself runs (checkpointed) so the A|B boundary tensors are
        # recorded as callable-B sample args; it is the same computation as the stock forward.
        arg_names = [n for n, v in candidates.items() if isinstance(v, torch.Tensor)]
        baked = {
            "vals": {n: v for n, v in candidates.items() if not isinstance(v, torch.Tensor)},
            "kwargs": {n: v for n, v in kwargs.items() if not isinstance(v, torch.Tensor)},
        }
        state["layers"] = list(self.layers)
        state["arg_names"] = arg_names
        state["mode"] = mode
        state["samples"] = [
            candidates[name].detach().clone().requires_grad_(candidates[name].requires_grad)
            for name in arg_names
        ]
        if mode in ("full2", "full3", "full4"):
            boundary = (
                _raw_loop_body(self, candidates, baked, upto="pre")
                if mode == "full4"
                else (
                    _raw_loop_body(self, candidates, baked, upto="pass1")
                    if mode == "full3"
                    else _raw_loop_body(self, candidates, baked, upto="loop")
                )
            )
            if mode == "full4":
                hidden_states, block_states = _raw_rest(
                    self, *boundary, candidates, baked
                )
            elif mode == "full3":
                hidden_states, block_states = _raw_loop_passes(
                    self, *boundary, candidates, baked
                )
            else:
                hidden_states, block_states = _raw_post_loop(
                    self, *boundary, candidates, baked
                )
            state["samples_b"] = [
                *(
                    t.detach().clone().requires_grad_(t.requires_grad)
                    for t in boundary
                ),
                *(
                    s.detach().clone().requires_grad_(s.requires_grad)
                    for s in state["samples"]
                ),
            ]
            hidden_states = _raw_loop_tail(
                self, hidden_states, block_states, inputs_embeds.dtype
            )
            out = MoeModelOutputWithPast(last_hidden_state=hidden_states, cache=None)
        else:
            out = fallback(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
        try:
            state["shim_a"], state["shim_b"] = _capture_whole_graphs(
                self, state, arg_names, baked, mode
            )
            state["ready"] = True
            print(f"[layergraphs] captured whole-forward graph(s), mode={mode}", flush=True)
        except Exception as exc:
            state["failed"] = True
            _restore_graph_fallback(self, state)
            print(
                f"[layergraphs] whole-forward capture failed, restored stock forward: "
                f"{type(exc).__name__}: {exc}\n" + traceback.format_exc(),
                flush=True,
            )
        return out

    return forward


def _capture_whole_graphs(text, state, arg_names, baked, mode):
    """One ``make_graphed_callables`` pair for the whole forward (``full``), or two pairs splitting
    at the post-loop boundary (``full2``) — each half captured by its own call so the error names
    which side holds the capture-illegal node. The layers' checkpoint wrappers go off for
    warmup+capture (nested reentrant checkpoints cannot replay) and stay off on success — replay
    never calls them; a failure restores them in ``_restore_graph_fallback``."""
    for decoder_layer in state["layers"]:
        decoder_layer.gradient_checkpointing = False
    warmup = _layer_graphs_warmup()

    if mode in ("full2", "full3", "full4"):
        part_a = "pre" if mode == "full4" else ("pass1" if mode == "full3" else "loop")
        shim_a = _WholeForwardCall(text, arg_names, baked, part=part_a)
        try:
            graphed_a = torch.cuda.make_graphed_callables(
                (shim_a,),
                (tuple(state["samples"]),),
                num_warmup_iters=warmup,
                allow_unused_input=True,
            )[0]
        except Exception as exc:
            raise RuntimeError(f"{part_a}-half: {type(exc).__name__}: {exc}") from exc
        part_b, boundary_names = (
            ("passes", ["prev_hidden_states", "prev_block_states",
                        "pre_loop_hidden_states", "pre_loop_block_states"])
            if mode == "full3"
            else ("b", ["hidden_states", "block_states"])
        )
        if mode == "full4":
            part_b, boundary_names = "rest", ["hidden_states", "block_states"]
        arg_names_b = [*boundary_names, *arg_names]
        shim_b = _WholeForwardCall(text, arg_names_b, baked, part=part_b)
        try:
            graphed_b = torch.cuda.make_graphed_callables(
                (shim_b,),
                (tuple(state["samples_b"]),),
                num_warmup_iters=warmup,
                allow_unused_input=True,
            )[0]
        except Exception as exc:
            raise RuntimeError(f"{part_b}-half: {type(exc).__name__}: {exc}") from exc
        return graphed_a, graphed_b

    shim = _WholeForwardCall(text, arg_names, baked)
    graphed = torch.cuda.make_graphed_callables(
        (shim,),
        (tuple(state["samples"]),),
        num_warmup_iters=warmup,
        allow_unused_input=True,
    )
    return graphed[0], None
