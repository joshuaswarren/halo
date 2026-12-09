"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype (their norms and mix fused on CUDA), the compact relative logits ``inkling2_relative_flex``
reads, short convolutions whose taps stop at the start of each packed document, and the block and message attention
residuals as one fused kernel pair on CUDA and plain matmuls elsewhere."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.kernels.block_attention_residual import block_attention_residual
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul
from halo.kernels.lowp.glu_fp8 import glu_fp8_packed
from halo.kernels.lowp.scaled_mm import scaled_mm_linear, scaled_mm_linear_prequant
from halo.kernels.inkling2_attention_elementwise import l2_clip, sigmoid_gate
from halo.kernels.message_gate import message_gate_input, message_gate_mix
from halo.kernels.short_convolution import DYNAMIC_HEAD_DIM, short_convolution
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# The residuals that run :func:`block_attention_residual` on CUDA.
_RESIDUAL_CLASSES = (
    inkling2_modeling.Inkling2BlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopBlockAttentionResidual,
    inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual,
)

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# Set on the forward's ``position_ids``: the log-position scale factors, by (alpha, floor).
_LOG_SCALE_ATTR = "_inkling2_log_scale"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states: on CUDA one fused kernel pair, elsewhere two matmuls and a
    softmax over the blocks. Under SDPA the memory-efficient kernel's backward holds a gradient tile of a whole query
    block per position, three times this peak at Inkling-2-Small's width; upstream's attention interface runs the eager
    attention for this family, the same two matmuls."""
    if partial_block_states.is_cuda:
        queries = self.query.view(-1, partial_block_states.shape[-1])
        return block_attention_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def warm_block_attention_residual(model: nn.Module) -> None:
    """Compile the fused residual's kernel pair at load for each pairing its calls reach: run-dtype block states beside
    a run-dtype partial state (a layer's attention input, the message residual) or an fp32 one (its MLP input), each
    query dtype, and the 8-row state tile, plus the 16-row one where the model has eight or more blocks."""
    residuals = [module for module in model.modules() if isinstance(module, _RESIDUAL_CLASSES)]
    if not residuals or residuals[0].query.device.type != "cuda":
        return
    device = residuals[0].query.device
    run_dtype = model.get_input_embeddings().weight.dtype
    config = residuals[0].config
    most_blocks = -(-config.num_hidden_layers // config.n_layers_per_attn_res_block)
    hidden = config.hidden_size
    for query_dtype in sorted({module.query.dtype for module in residuals}, key=str):
        queries = torch.zeros(1, hidden, device=device, dtype=query_dtype)
        for partial_dtype in sorted({run_dtype, torch.float32}, key=str):
            for blocks in sorted({0, most_blocks}):
                block_states = torch.zeros(1, 2, blocks, hidden, device=device, dtype=run_dtype, requires_grad=True)
                partial = torch.zeros(1, 2, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                block_attention_residual(block_states, partial, queries, 1e-6).sum().backward()


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts. On CUDA the gate input and the mix around
    the three projections are fused kernels; the projections keep their own calls."""
    if hidden_states.is_cuda:
        gate_input = message_gate_input(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(gate_input)
        forget = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
        gain = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
        return message_gate_mix(hidden_states, message, forget, gain)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def warm_message_gate(model: nn.Module) -> None:
    """Compile the fused message gate's kernels at load for each width and projection dtypes the model's gates have,
    on the fp32 hidden states and messages every looped layer hands them."""
    gates = [
        module for module in model.modules() if isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageGate)
    ]
    if not gates or gates[0].down_proj.weight.device.type != "cuda":
        return
    device = gates[0].down_proj.weight.device
    signatures = {
        (
            gate.forget_gate_proj.out_features,
            gate.down_proj.weight.dtype,
            gate.forget_gate_proj.weight.dtype,
            gate.message_gate_proj.weight.dtype,
        )
        for gate in gates
    }
    for width, input_dtype, forget_dtype, gain_dtype in signatures:
        hidden, message = (torch.zeros(1, 2, width, device=device, requires_grad=True) for _ in range(2))
        forget, gain = (
            torch.zeros(1, 2, width, device=device, dtype=dtype, requires_grad=True)
            for dtype in (forget_dtype, gain_dtype)
        )
        message_gate_input(hidden, message, 1e-6, input_dtype).float().sum().backward()
        message_gate_mix(hidden, message, forget, gain).sum().backward()


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if partial_block_states.is_cuda:
        return block_attention_residual(block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent], built in that
        # order: the attention's gradient comes back in it, which a transposed product would copy whole in backward.
        return relative_states.transpose(1, 2) @ self.proj

    return forward


def _experts_forward(self, hidden_states, top_k_index, top_k_weights):
    """``Inkling2[Loop]Experts.forward``: under ``HALO_EXPERT_FP8`` on CUDA and a softcapped-SwiGLU the fused
    combine computes, each routed expert's gate-up and down GEMMs run rowwise fp8 ``scaled_mm`` and the packed GLU
    emits the down GEMM's quantized input. Upstream's bf16 path elsewhere."""
    combine = (
        resolve_softcapped_glu_mul(self.act_fn)
        if hidden_states.is_cuda and env_flag("HALO_EXPERT_FP8", True)
        else None
    )
    fp8 = isinstance(combine, GluCombine)
    # accumulate the top-k expert outputs in fp32, as in the original
    final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
    with torch.no_grad():
        expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        if expert_idx == self.num_experts:
            continue
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        if fp8:
            gate_up = scaled_mm_linear(current_state, self.gate_up_proj[expert_idx])
            out, out_fp8, out_scale = glu_fp8_packed(gate_up, combine)
            current_hidden_states = scaled_mm_linear_prequant(out, out_fp8, out_scale, self.down_proj[expert_idx])
        else:
            current_hidden_states = self._apply_gate(F.linear(current_state, self.gate_up_proj[expert_idx]))
            current_hidden_states = F.linear(current_hidden_states, self.down_proj[expert_idx])
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

    return final_hidden_states.to(hidden_states.dtype)


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On CUDA without a cache, the fused kernel with the taps stopped at each document start; elsewhere, on a packed
    row, the upstream convolution less the taps that reach into the previous document, and on a row holding one document
    the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and self.conv1d.bias is None and hidden_states.is_cuda:
            positions = self.document_positions[0] if taps else None
            return short_convolution(
                hidden_states, _static_taps(self.conv1d.weight), positions, conv_mask, scale=_static_scale(self)
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _static_taps(conv_weight: torch.Tensor) -> torch.Tensor:
    """``[hidden, K]`` with the token ``lag`` back at column ``lag``, from ``F.conv1d``'s ``[hidden, 1, K]``, whose
    last column weighs the current token."""
    return conv_weight.squeeze(1).flip(-1)


def _static_scale(convolution) -> float:
    return 1.0 / math.sqrt(convolution.conv_kernel_size + 1)


def _dynamic_scale(convolution) -> float:
    return 1.0 / math.sqrt(2 * convolution.conv_kernel_size + 1)


def _fuses_dynamic(convolution) -> bool:
    return convolution.static_weight.shape[1] == convolution.num_heads * DYNAMIC_HEAD_DIM


def _dynamic_short_convolution_forward(upstream):
    """On CUDA without a cache, over 128-wide heads, the fused kernel with the taps stopped at each document start;
    elsewhere, on a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the
    previous document, and on a row holding one document the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and hidden_states.is_cuda and _fuses_dynamic(self):
            batch_size, seq_len, _ = hidden_states.shape
            dynamic = self.weight_proj(dynamic_input).view(batch_size, seq_len, self.num_heads, self.conv_kernel_size)
            positions = self.document_positions[0] if taps else None
            return short_convolution(
                hidden_states, self.static_weight.T, positions, conv_mask, dynamic=dynamic, scale=_dynamic_scale(self)
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _l2_clip_forward(upstream):
    """The keys' L2 clip as one fused kernel pair on CUDA."""

    @functools.wraps(upstream)
    def forward(self, hidden_states):
        if hidden_states.is_cuda:
            return l2_clip(hidden_states, self.threshold)
        return upstream(self, hidden_states)

    return forward


def _scaled_l2_clip_forward(upstream):
    """The queries' and relative states' scaled L2 clip as one fused kernel pair on CUDA."""

    @functools.wraps(upstream)
    def forward(self, hidden_states, position_ids=None):
        if hidden_states.is_cuda:
            return l2_clip(hidden_states, self.threshold, self.scale)
        return upstream(self, hidden_states, position_ids)

    return forward


def _log_scale_factors(position_ids: torch.Tensor, alpha: float, floor: float) -> torch.Tensor:
    """``1 + alpha * log(max((position + 1) / floor, 1))`` per position, fp32, cached on ``position_ids`` so the layers
    and the checkpoint recompute of one forward share it."""
    cache = getattr(position_ids, _LOG_SCALE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _LOG_SCALE_ATTR, cache)
    if (alpha, floor) not in cache:
        cache[alpha, floor] = 1.0 + alpha * torch.log(((position_ids + 1).float() / floor).clamp(min=1.0))
    return cache[alpha, floor]


def _log_scaled_l2_clip_forward(upstream):
    """The log-position-scaled L2 clip as one fused kernel pair on CUDA: the clip rounded to the run dtype, then the
    position's factor, as upstream's two modules round it."""

    @functools.wraps(upstream)
    def forward(self, hidden_states, position_ids):
        if hidden_states.is_cuda:
            log_scale = self.log_scale
            tau = _log_scale_factors(position_ids, log_scale.log_scaling_alpha, log_scale.log_scaling_n_floor)
            return l2_clip(hidden_states, self.l2_clip.threshold, self.scale, tau.expand(hidden_states.shape[:-2]))
        return upstream(self, hidden_states, position_ids)

    return forward


def _gated_output_projection_forward(upstream):
    """The attention output's sigmoid gate as one fused kernel pair on CUDA; both projections keep their own calls."""

    @functools.wraps(upstream)
    def forward(self, attn_output, hidden_states):
        if attn_output.is_cuda:
            return self.linear(sigmoid_gate(attn_output, self.gate_proj(hidden_states)))
        return upstream(self, attn_output, hidden_states)

    return forward


def _classes(name: str) -> tuple[type, ...]:
    return (getattr(inkling2_modeling, f"Inkling2{name}"), getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"))


def warm_attention_elementwise(model: nn.Module) -> None:
    """Compile the fused L2 clips and output gate at load for each head width, scale and gate dtype the model's
    attention layers have, over run-dtype states: so no layer's first call compiles mid-run."""
    gates = [module for module in model.modules() if isinstance(module, _classes("GatedOutputProjection"))]
    if not gates or gates[0].gate_proj.weight.device.type != "cuda":
        return
    device = gates[0].gate_proj.weight.device
    run_dtype = model.get_input_embeddings().weight.dtype

    def states(*shape, dtype=run_dtype):
        return torch.zeros(1, 2, *shape, device=device, dtype=dtype, requires_grad=True)

    scaled = {
        (
            *module.scale.shape,
            module.scale.dtype,
            module.scale.requires_grad,
            isinstance(module, _classes("LogScaledL2Clip")),
        )
        for module in model.modules()
        if isinstance(module, _classes("ScaledL2Clip") + _classes("LogScaledL2Clip"))
    }
    for heads, width, scale_dtype, trains, log_scaled in scaled:
        scale = torch.ones(heads, width, device=device, dtype=scale_dtype, requires_grad=trains)
        tau = torch.ones(1, 2, device=device) if log_scaled else None
        l2_clip(states(heads, width), 1.0, scale, tau).float().sum().backward()
    key_widths = {
        module.head_dim
        for module in model.modules()
        if isinstance(module, _classes("KeyValueProjection")) and isinstance(module.norm, _classes("L2Clip"))
    }
    for width in key_widths:
        l2_clip(states(1, width), 1.0).float().sum().backward()
    for gate_dtype in {gate.gate_proj.weight.dtype for gate in gates}:
        width = gates[0].gate_proj.out_features
        sigmoid_gate(states(width), states(width, dtype=gate_dtype)).float().sum().backward()


# (class name, forward factory, upstream parameters) of the elementwise ops fused on CUDA.
_ELEMENTWISE_PATCHES = (
    ("L2Clip", _l2_clip_forward, ("self", "hidden_states")),
    ("ScaledL2Clip", _scaled_l2_clip_forward, ("self", "hidden_states", "position_ids")),
    ("LogScaledL2Clip", _log_scaled_l2_clip_forward, ("self", "hidden_states", "position_ids")),
    ("GatedOutputProjection", _gated_output_projection_forward, ("self", "attn_output", "hidden_states")),
)


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name, factory, parameters in _ELEMENTWISE_PATCHES:
        upstream_forward = cls(name).forward
        verify_upstream_parameters(upstream_forward, parameters, factory.__name__)
        patch_layer_forward(cls(name), factory(upstream_forward))
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    experts = cls("Experts")
    verify_upstream_parameters(
        experts.forward, ("self", "hidden_states", "top_k_index", "top_k_weights"), "_experts_forward"
    )
    patch_layer_forward(experts, _experts_forward)


def warm_short_convolution(model: nn.Module) -> None:
    """Compile the fused short convolutions' kernels at load for each width, tap count and trainability of the model's
    static and dynamic convolutions, over run-dtype states, with and without document positions and a padding mask,
    passing the taps in the layouts the forwards pass."""
    static_types = (inkling2_modeling.Inkling2ShortConvolution, inkling2_loop_modeling.Inkling2LoopShortConvolution)
    dynamic_types = (
        inkling2_modeling.Inkling2DynamicShortConvolution,
        inkling2_loop_modeling.Inkling2LoopDynamicShortConvolution,
    )
    calls = set()
    for conv in model.modules():
        if isinstance(conv, static_types):
            weight = conv.conv1d.weight
            calls.add(
                (weight.device, conv.conv1d.in_channels, conv.conv_kernel_size, weight.dtype, weight.requires_grad, 0)
            )
        elif isinstance(conv, dynamic_types) and _fuses_dynamic(conv):
            weight = conv.static_weight
            calls.add(
                (
                    weight.device,
                    weight.shape[1],
                    conv.conv_kernel_size,
                    weight.dtype,
                    weight.requires_grad,
                    conv.num_heads,
                )
            )
    run_dtype = model.get_input_embeddings().weight.dtype
    for device, width, kernel_size, weight_dtype, trains, heads in calls:
        if device.type != "cuda":
            continue
        for dynamic_trains in (True, False) if heads else (None,):
            for positions in (None, torch.arange(3, device=device)):
                for mask in (None, torch.ones(1, 3, device=device)):
                    hidden = torch.zeros(1, 3, width, device=device, dtype=run_dtype, requires_grad=True)
                    shape = (kernel_size, width) if heads else (width, 1, kernel_size)
                    weight = torch.zeros(shape, device=device, dtype=weight_dtype, requires_grad=trains)
                    taps = weight.T if heads else _static_taps(weight)
                    dynamic = None
                    if heads:
                        dynamic = torch.zeros(1, 3, heads, kernel_size, device=device, dtype=run_dtype)
                        dynamic.requires_grad_(dynamic_trains)
                    short_convolution(
                        hidden, taps, positions, mask, dynamic=dynamic, scale=1.0
                    ).float().sum().backward()


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once, and the fused residual's, message gate's, short
    convolution's and attention elementwise ops' load-time warm-ups."""
    register_kernel_warmup(warm_block_attention_residual)
    register_kernel_warmup(warm_message_gate)
    register_kernel_warmup(warm_short_convolution)
    register_kernel_warmup(warm_attention_elementwise)
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
