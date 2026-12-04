"""Liger-backed cross-entropy scoped to ``transformers.loss.loss_utils``, the fused-loss forward every
toolkit causal-LM spec installs, and the fused head loss a caller scoring hidden states itself runs."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from liger_kernel.transformers import LigerCrossEntropyLoss
from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy
from liger_kernel.transformers.model.loss_utils import LigerForCausalLMLoss, unpack_cross_entropy_result
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.loss import loss_utils

from halo.kernels.logprobs import LABEL_IGNORE_INDEX, chunked_token_sum, cross_entropy_sum, logit_chunk_rows
from halo.models.head_transform import HeadTransform, resolve_head_transform, resolve_head_transform_spec
from halo.models.introspection.config_access import get_config_field
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.upstream.upstream_guard import resolve_cache_name, takes_legacy_cache_names
from halo.log import warn_once

logger = logging.getLogger(__name__)
_warned: set = set()

# Captured before any patch so the CPU / unsupported-kwarg fallback below cannot recurse.
_TORCH_CROSS_ENTROPY = F.cross_entropy

# Transient-logits ceiling per fused-CE row chunk, in bytes. Upstream defaults ``chunk_mem_const`` to 1, which
# binds the transient plane to one hidden plane and shards a 200k-vocab head into ~64 row chunks of 16: those
# skinny GEMMs leave nvjet for sm80 split-K CUTLASS. The budget keeps chunks wide enough for the fast
# kernels while the transient plane stays a small fraction of the ``[rows, vocab]`` logits it replaces.
_FUSED_CHUNK_BUDGET = 512 << 20


def _flce_chunk_mem_const(vocab: int, hidden: int, rows: int, elem_bytes: int) -> int:
    """The ``chunk_mem_const`` whose row chunks stay under the byte budget: Liger partitions ``rows`` into
    ``ceil(vocab / (const * hidden))`` chunks of about ``budget_rows`` each."""
    budget_rows = max(1, _FUSED_CHUNK_BUDGET // (vocab * elem_bytes))
    budget_rows = max(1, 1 << (budget_rows.bit_length() - 1))  # Liger rounds chunk rows up to a power of 2
    num_chunks = max(1, -(-rows // budget_rows))
    return -(-vocab // (hidden * num_chunks))


@functools.lru_cache(maxsize=1)
def _default_ce():
    return LigerCrossEntropyLoss(ignore_index=LABEL_IGNORE_INDEX, reduction="mean")


def liger_cross_entropy(
    input: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor | None = None,
    size_average: bool | None = None,
    ignore_index: int = LABEL_IGNORE_INDEX,
    reduce: bool | None = None,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Drop-in ``F.cross_entropy`` backed by Liger; CPU tensors and deprecated ``size_average``/``reduce`` stay on
    torch, as Liger is Triton/CUDA-only."""
    if not input.is_cuda or size_average is not None or reduce is not None:
        return _TORCH_CROSS_ENTROPY(
            input,
            target,
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )
    if weight is not None or (ignore_index, reduction, label_smoothing) != (LABEL_IGNORE_INDEX, "mean", 0.0):
        return LigerCrossEntropyLoss(
            weight=weight,
            ignore_index=ignore_index,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )(input, target)
    return _default_ce()(input, target)


class _AttributeOverride:
    """Read-through view of a module with attributes replaced; writes reach the wrapped module, so a later writer
    through ``torch.nn`` (upstream Liger's appliers) mutates the real one."""

    def __init__(self, wrapped, **overrides):
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "_overrides", overrides)

    def __getattr__(self, name: str):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_wrapped"], name)

    def __setattr__(self, name: str, value) -> None:
        setattr(self.__dict__["_wrapped"], name, value)


# ``loss_utils`` reaches cross-entropy only as ``nn.functional.cross_entropy``, so overriding its ``nn`` global
# redirects that call alone. Assigning ``torch.nn.functional.cross_entropy`` would swap the kernel process-wide,
# including CP's fp32 loss and any 3-D or soft-target call, which this replacement cannot serve.
_LOSS_UTILS_NN = _AttributeOverride(
    nn, functional=_AttributeOverride(nn.functional, cross_entropy=liger_cross_entropy)
)


def patch_loss_utils_cross_entropy() -> None:
    """Route ``transformers.loss.loss_utils``' cross-entropy through Liger. Idempotent."""
    loss_utils.nn = _LOSS_UTILS_NN
    patch_ce_stats_readback()
    patch_flce_backward_sync()


def _ce_forward_one_readback(
    _input,
    target,
    weight,
    ignore_index,
    lse_square_scale,
    label_smoothing,
    reduction,
    softcap,
    return_z_loss,
    return_token_accuracy=False,
    return_predicted_tokens=False,
):
    """``liger_kernel.ops.cross_entropy.cross_entropy_forward`` with its mask statistics taken in one ``tolist``
    instead of an ``.item()`` per quantity (three host syncs each step on gpt-oss-ep2). Identical numerics: the same
    sum/min/max/weight sums, read in fp64 so integer counts stay exact."""
    ops = _liger_ops_cross_entropy()
    assert isinstance(return_z_loss, bool)
    assert isinstance(return_token_accuracy, bool)
    assert isinstance(return_predicted_tokens, bool)

    BT, V = _input.shape
    n_rows = BT
    BLOCK_SIZE = min(ops.MAX_FUSED_SIZE, ops.triton.next_power_of_2(V))

    loss_1d = torch.zeros(n_rows, dtype=_input.dtype, device=_input.device)
    z_loss_1d = torch.zeros(n_rows, dtype=_input.dtype, device=_input.device) if return_z_loss else None
    token_accuracy_1d = (
        torch.zeros(n_rows, dtype=torch.float32, device=_input.device) if return_token_accuracy else None
    )
    predicted_tokens_1d = (
        torch.full((n_rows,), -1, dtype=torch.int64, device=_input.device) if return_predicted_tokens else None
    )

    target_mask = target != ignore_index
    masked_target = target * target_mask
    stats = [
        target_mask.sum().to(torch.float64),
        masked_target.max().to(torch.float64),
        masked_target.min().to(torch.float64),
    ]
    if weight is not None:
        assert weight.shape[0] == V, f"If given, weight has to be a Tensor of size V. Got: {weight.shape}"
        assert torch.is_floating_point(weight), (
            f"If given, weight has to be a Tensor of floating point dtype. Got: {weight.dtype}"
        )
        stats.extend(
            [
                torch.gather(weight, dim=0, index=target.masked_select(target_mask)).sum().to(torch.float64),
                weight.sum().to(torch.float64),
            ]
        )
    readback = torch.stack(stats).tolist()

    n_non_ignore = int(readback[0])
    assert readback[1] < V, f"Target {readback[1]} is out of bounds. Expected < {V}"
    assert readback[2] >= 0, f"Target {readback[2]} is out of bounds. Expected >= 0"
    sum_non_ignore_weight = readback[3] if weight is not None else n_non_ignore
    weight_sum = readback[4] if weight is not None else 0.0
    if weight is not None and weight.stride(-1) != 1:
        weight = weight.contiguous()

    if _input.stride(-1) != 1:
        _input = _input.contiguous()
    if target.stride(-1) != 1:
        target = target.contiguous()

    # num_warps mirrors upstream: Blackwell bf16/fp16 -> 8, Hopper/earlier and fp32 -> 32, ROCm -> 16.
    if ops.is_hip():
        ce_num_warps = 16
    else:
        is_blackwell = ops.infer_device_arch().startswith("blackwell")
        ce_num_warps = 8 if (_input.element_size() == 2 and is_blackwell) else 32

    ops.liger_cross_entropy_kernel[(n_rows,)](
        X_ptr=_input,
        X_stride=_input.stride(-2),
        Y_ptr=target,
        Y_stride=target.stride(-1),
        weight_ptr=weight,
        loss_ptr=loss_1d,
        z_loss_ptr=z_loss_1d,
        loss_stride=loss_1d.stride(-1),
        token_accuracy_ptr=token_accuracy_1d,
        token_accuracy_stride=token_accuracy_1d.stride(-1) if return_token_accuracy else 0,
        predicted_tokens_ptr=predicted_tokens_1d,
        predicted_tokens_stride=predicted_tokens_1d.stride(-1) if return_predicted_tokens else 0,
        n_cols=V,
        n_non_ignore=n_non_ignore,
        sum_non_ignore_weight=sum_non_ignore_weight,
        ignore_index=ignore_index,
        weight_sum=weight_sum,
        lse_square_scale=lse_square_scale,
        label_smoothing=label_smoothing,
        reduction=reduction,
        softcap=softcap,
        RETURN_Z_LOSS=return_z_loss,
        RETURN_TOKEN_ACCURACY=return_token_accuracy,
        RETURN_PREDICTED_TOKENS=return_predicted_tokens,
        BLOCK_SIZE=BLOCK_SIZE,
        HAS_WEIGHT=weight is not None,
        HAS_SOFTCAPPING=softcap is not None,
        HAS_GRADIENTS=_input.requires_grad,
        num_warps=ce_num_warps,
    )

    if reduction == "none":
        loss = loss_1d
        z_loss = z_loss_1d if return_z_loss else None
        token_accuracy = token_accuracy_1d if return_token_accuracy else None
    else:
        loss = torch.sum(loss_1d)
        z_loss = torch.sum(z_loss_1d) if return_z_loss else None
        token_accuracy = torch.sum(token_accuracy_1d) / n_non_ignore if return_token_accuracy else None
    predicted_tokens = predicted_tokens_1d if return_predicted_tokens else None
    return loss, z_loss, token_accuracy, predicted_tokens, _input


def _liger_ops_cross_entropy():
    from liger_kernel.ops import cross_entropy

    return cross_entropy


def patch_ce_stats_readback() -> None:
    """Swap Liger's ``cross_entropy_forward`` for the one-readback version; idempotent, and skipped when upstream
    drifts off the signature this copy reproduces (0.8.x)."""
    ops = _liger_ops_cross_entropy()
    if getattr(ops.cross_entropy_forward, "_halo_one_readback", False):
        return
    params = list(inspect.signature(ops.cross_entropy_forward).parameters)
    if params != [
        "_input",
        "target",
        "weight",
        "ignore_index",
        "lse_square_scale",
        "label_smoothing",
        "reduction",
        "softcap",
        "return_z_loss",
        "return_token_accuracy",
        "return_predicted_tokens",
    ]:
        warn_once(
            logger,
            _warned,
            "liger_ce_readback",
            "liger_kernel cross_entropy_forward signature changed; skipping halo's single-readback patch.",
        )
        return
    _ce_forward_one_readback._halo_one_readback = True
    ops.cross_entropy_forward = _ce_forward_one_readback


def _liger_ops_flce():
    from liger_kernel.ops import fused_linear_cross_entropy

    return fused_linear_cross_entropy


def _flce_backward_no_sync(grad_output, grad_input, grad_weight, grad_bias):
    """``liger_kernel.ops.fused_linear_cross_entropy.fused_linear_cross_entropy_backward`` without its
    ``torch.equal(grad_output, 1.0)`` guard: that check is a host sync per backward call (inkling2-mini profile:
    ~57 ms/step), and skipping the scale buys one triton launch. Multiplying by exactly 1.0 is IEEE-exact, so
    always running the mul kernels keeps identical numerics."""
    ops = _liger_ops_flce()
    num_warps = 32 if not ops.is_hip() else 16

    BT, H = grad_input.shape
    ops.element_mul_kernel[(BT,)](
        grad_input,
        grad_input.stride(-2),
        grad_output,
        H,
        BLOCK_SIZE=min(ops.MAX_FUSED_SIZE, ops.triton.next_power_of_2(H)),
        num_warps=num_warps,
    )

    if grad_weight is not None:
        V, H = grad_weight.shape
        ops.element_mul_kernel[(V,)](
            grad_weight,
            grad_weight.stride(-2),
            grad_output,
            H,
            BLOCK_SIZE=min(ops.MAX_FUSED_SIZE, ops.triton.next_power_of_2(H)),
            num_warps=num_warps,
        )

    if grad_bias is not None:
        ops.element_mul_kernel[(grad_bias.shape[0],)](
            grad_bias,
            grad_bias.stride(-1),
            grad_output,
            1,
            BLOCK_SIZE=min(ops.MAX_FUSED_SIZE, ops.triton.next_power_of_2(H)),
            num_warps=num_warps,
        )
    return grad_input, grad_weight, grad_bias


def patch_flce_backward_sync() -> None:
    """Swap Liger's ``fused_linear_cross_entropy_backward`` for the no-sync version; idempotent, and skipped when
    upstream drifts off the signature this copy reproduces (0.8.x)."""
    ops = _liger_ops_flce()
    if getattr(ops.fused_linear_cross_entropy_backward, "_halo_no_sync", False):
        return
    params = list(inspect.signature(ops.fused_linear_cross_entropy_backward).parameters)
    if params != ["grad_output", "grad_input", "grad_weight", "grad_bias"]:
        warn_once(
            logger,
            _warned,
            "liger_flce_backward",
            "liger_kernel fused_linear_cross_entropy_backward signature changed; skipping halo's no-sync patch.",
        )
        return
    _flce_backward_no_sync._halo_no_sync = True
    ops.fused_linear_cross_entropy_backward = _flce_backward_no_sync


def _resolve_fused_scoring(model: nn.Module, skip_logits: bool | None, has_labels: bool) -> tuple[bool, HeadTransform]:
    """Whether a forward scores through the fused loss (unset, a training forward with labels does), and the family's
    head transform; checked before the backbone runs."""
    if skip_logits and not has_labels:
        raise ValueError("skip_logits is True, but labels and shift_labels are None")
    if skip_logits is None:
        skip_logits = model.training and has_labels
    transform = resolve_head_transform_spec(type(model)).transform(model.config)
    return skip_logits, transform


def _resolve_router_logits_flag(model: nn.Module, explicit: bool | None, router_aux_loss_in_head: bool) -> bool | None:
    """The ``output_router_logits`` to forward as the family's head does: an explicit value as given, True where only
    the config asks, else ``None`` (the backbone resolves an omitted flag from the config)."""
    requested = explicit if explicit is not None else get_config_field(model.config, "output_router_logits", False)
    if requested and router_aux_loss_in_head:
        raise ValueError(
            f"Liger fused_linear_cross_entropy on {type(model).__name__} requires "
            f"output_router_logits=False: the fused loss replaces the lm_head projection the "
            f"family's own head runs before assembling a router aux loss, so nothing would add "
            f"that term to the objective. Use moe_balancing: bias_update (or none), or set "
            f"fused_linear_cross_entropy: false in liger_kernel_config."
        )
    if explicit is not None:
        return explicit
    return True if requested else None


def _unfused_head_logits(model: nn.Module, transform, hidden_states: torch.Tensor, fp32_logits: bool) -> torch.Tensor:
    """The family's order: the vocabulary cut precedes the fp32 cast, and rescaling runs on the cast logits."""
    logits = model.lm_head(transform.scale_hidden(hidden_states))
    if transform.vocab_size is not None:
        logits = logits[..., : transform.vocab_size]
    if fp32_logits:
        logits = logits.float()
    return transform.scale_logits(logits)


def _fused_causal_lm_loss(
    model: nn.Module, transform, hidden_states: torch.Tensor, labels, shift_labels, kwargs: dict, fp32_logits: bool
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The fused loss and token accuracy over the kept hidden states, the logit scale folded onto them."""
    head = model.lm_head
    if not isinstance(head, nn.Linear) or getattr(head, "base_layer", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy contracts {type(model).__name__}'s lm_head.weight alone, but the "
            f"head is a {type(head).__name__} — a PEFT wrapper's delta would silently drop out of the loss. Set "
            f"fused_linear_cross_entropy: false for this checkpoint."
        )
    if getattr(model.lm_head, "bias", None) is not None:
        raise ValueError(
            f"Liger fused_linear_cross_entropy computes logits from lm_head.weight alone, but "
            f"{type(model).__name__} carries an lm_head bias — the fused loss would silently "
            f"differ from the unfused one. Set fused_linear_cross_entropy: false for this "
            f"checkpoint."
        )
    if not hidden_states.is_cuda:
        # The kernel exists on CUDA only: a CPU forward scores the family's unfused path, the same arithmetic in
        # eager ops, and keeps the fused contract (no logits leave the forward).
        logits = _unfused_head_logits(model, transform, hidden_states, fp32_logits)
        loss = model.loss_function(
            logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
        )
        return loss, None
    # LigerForCausalLMLoss applies the shift, the `num_items_in_batch` normalisation matching ForCausalLMLoss (a mean
    # would normalise per-rank, scaling the loss by world_size), and the token accuracy TRL reads under
    # use_liger_kernel.
    fused_hidden_states = transform.scale_hidden(hidden_states)
    if transform.logit_scale is not None:
        fused_hidden_states = fused_hidden_states * transform.logit_scale
    # The kernel contracts the hidden states with the weight it is given, so a vocabulary cut trims the weight's rows
    # and a softcap reaches it as `final_logit_softcapping`; both reproduce the family's head.
    lm_head_weight, _ = transform.kept_rows(model.lm_head.weight, None)
    kwargs.setdefault(
        "chunk_mem_const",
        _flce_chunk_mem_const(
            lm_head_weight.shape[0],
            model.lm_head.weight.shape[-1],
            fused_hidden_states.numel() // model.lm_head.weight.shape[-1],
            fused_hidden_states.element_size(),
        ),
    )
    result = LigerForCausalLMLoss(
        hidden_states=fused_hidden_states,
        lm_head_weight=lm_head_weight,
        labels=labels,
        shift_labels=shift_labels,
        # Off the head, as a composite wrapper's `config.hidden_size` is the wrapper's.
        hidden_size=model.lm_head.weight.shape[-1],
        final_logit_softcapping=transform.softcap,
        **kwargs,
    )
    loss, _, token_accuracy, _ = unpack_cross_entropy_result(result)
    return loss, token_accuracy


def build_lce_forward(router_aux_loss_in_head: bool = False, fp32_logits: bool = False) -> Callable:
    """A fused-loss ``forward`` applying the family's head transform. A logit scale folds onto the hidden states
    (``(s·h) @ Wᵀ == s·(h @ Wᵀ)``), bit-exact in bf16 for power-of-two scales; a softcap scores in the fused kernel's
    ``final_logit_softcapping`` and a vocabulary cut trims the weight rows the kernel sees.
    ``router_aux_loss_in_head`` refuses ``output_router_logits``, since nothing would add that term to the
    objective. ``fp32_logits`` casts the logits of a forward that returns them before the logit scale and softcap,
    as a family head that rescales in fp32 does. The backbone takes and returns the cache under the name its forward
    declares, since remote code keeps the legacy one."""

    @takes_legacy_cache_names
    def lce_forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache=None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        skip_logits: bool | None = None,
        **kwargs,
    ) -> LigerMoeCausalLMOutputWithPast:
        shift_labels = kwargs.pop("shift_labels", None)
        # From kwargs: `honors_router_logits_flag` looks for this parameter on the forward, and declaring it would
        # report that a family whose head lacks it honors the flag, moving its router balancing off `bias_update`.
        explicit_router_logits = kwargs.pop("output_router_logits", None)
        skip_logits, transform = _resolve_fused_scoring(
            self, skip_logits, labels is not None or shift_labels is not None
        )
        router_logits_flag = _resolve_router_logits_flag(self, explicit_router_logits, router_aux_loss_in_head)
        if router_logits_flag is not None:
            kwargs["output_router_logits"] = router_logits_flag

        cache_name = resolve_cache_name(self.model.forward)
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **{cache_name: cache},
            **kwargs,
        )

        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        kept_hidden_states = outputs.last_hidden_state[:, slice_indices, :]
        logits = loss = token_accuracy = None
        if skip_logits:
            loss, token_accuracy = _fused_causal_lm_loss(
                self, transform, kept_hidden_states, labels, shift_labels, kwargs, fp32_logits
            )
        else:
            logits = _unfused_head_logits(self, transform, kept_hidden_states, fp32_logits)
            if labels is not None or shift_labels is not None:
                loss = self.loss_function(
                    logits=logits, labels=labels, shift_labels=shift_labels, vocab_size=logits.shape[-1], **kwargs
                )

        # Liger's own output class: TRL reads token_accuracy off it whenever use_liger_kernel is on.
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=logits,
            cache=getattr(outputs, cache_name),
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=getattr(outputs, "router_logits", None),
        )

    return lce_forward


class FusedHeadLossUnavailable(ValueError):
    """Liger's fused linear cross-entropy cannot reproduce a model's head path; the message says why."""


def fused_head_ce_sum(
    head: nn.Linear,
    transform: HeadTransform,
    hidden: torch.Tensor,
    targets: torch.Tensor,
    *,
    frozen_head: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy summed over the rows of ``hidden`` under ``transform.project(head, hidden)``, and each
    supervised row's argmax (``-1`` when ignored), through Liger's fused linear cross-entropy: a loop over row chunks,
    each a head GEMM and a Triton cross-entropy kernel that writes the gradients in the forward, so no ``[N, V]`` logits
    plane exists. A logit scale needs a bias-free head; the softcap runs in the cross-entropy kernel. ``frozen_head``
    leaves the head out of the graph, as Liger keys the weight gradient on the weight's ``requires_grad``."""
    weight, bias = transform.kept_rows(head.weight, head.bias)
    if frozen_head:
        weight, bias = weight.detach(), None if bias is None else bias.detach()
    fused_hidden = transform.scale_hidden(hidden)
    if transform.logit_scale is not None:
        fused_hidden = fused_hidden * transform.logit_scale
    result = liger_fused_linear_cross_entropy(
        fused_hidden,
        weight,
        targets,
        bias,
        ignore_index=LABEL_IGNORE_INDEX,
        reduction="sum",
        softcap=transform.softcap,
        accum_dtype=torch.float32,
        return_predicted_tokens=True,
        chunk_mem_const=_flce_chunk_mem_const(
            weight.shape[0], weight.shape[1], fused_hidden.shape[0], fused_hidden.element_size()
        ),
    )
    return result.loss, result.predicted_tokens


def fused_head_loss(model: nn.Module) -> Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """:func:`fused_head_ce_sum` bound to ``model``'s head. Raises :class:`FusedHeadLossUnavailable` on a PEFT tuner or
    a low-precision module on the output embedding, an unverifiable head path, or a logit scale over a biased head."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    if not isinstance(head, nn.Linear) or type(head).forward is not nn.Linear.forward:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s output embedding is a {type(head).__name__}, not a plain nn.Linear"
        )
    if any(getattr(module, "base_layer", None) is head for module in base.modules()):
        raise FusedHeadLossUnavailable(
            f"a PEFT tuner wraps {type(base).__name__}'s output embedding, whose delta the kernel would drop"
        )
    try:
        transform = resolve_head_transform(base)
    except (TypeError, ValueError) as error:
        raise FusedHeadLossUnavailable(str(error)) from error
    if transform.logit_scale is not None and head.bias is not None:
        raise FusedHeadLossUnavailable(
            f"{type(base).__name__}'s logit scale multiplies a biased head, so it cannot fold onto the hidden states"
        )
    return functools.partial(fused_head_ce_sum, head, transform)


def head_token_ce_sum(model: nn.Module, *, fused: bool) -> Callable[..., torch.Tensor]:
    """``(hidden [N, H], targets [N], *, frozen_head) -> fp32 CE sum`` under ``model``'s head path, for hidden states
    the forward's own loss does not score: Liger's fused linear cross-entropy where ``fused`` and the rows sit on a GPU,
    else chunked fp32 logits, the fallback CP and PP use. An empty plane skips Liger, whose chunking divides by its
    length."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings()
    transform = resolve_head_transform(base)
    chunk_rows = logit_chunk_rows(head.out_features)
    fused_loss = fused_head_loss(base) if fused else None

    def chunk_ce(frozen_head: bool, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        project = head
        if frozen_head:
            weight, bias = head.weight.detach(), None if head.bias is None else head.bias.detach()
            project = functools.partial(F.linear, weight=weight, bias=bias)
        return cross_entropy_sum(transform.project(project, hidden), targets)

    def score(hidden: torch.Tensor, targets: torch.Tensor, *, frozen_head: bool = False) -> torch.Tensor:
        if fused_loss is not None and hidden.is_cuda and targets.numel() > 0:
            return fused_loss(hidden, targets, frozen_head=frozen_head)[0]
        return chunked_token_sum(functools.partial(chunk_ce, frozen_head), hidden, targets, chunk_rows)

    return score
