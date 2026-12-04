"""Muse Glimmer's dense MLP with its ``act_fn(gate) * up`` on the fused GLU kernel pair (``halo/kernels/fused_glu.py``):
one pass over the ``[tokens, intermediate]`` halves each way, where the eager SiLU, its multiply and their backward
take five. Its RMS norms, the four ``1 + w`` sandwich norms of every decoder layer and the weightless query, key and
embedding norms, run on CUDA as one fused kernel pair each way (``halo/kernels/offset_rms_norm.py``)."""

import functools

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
from halo.kernels.offset_rms_norm import offset_rms_norm
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters

_COMBINE_ATTR = "_halo_glu_combine"


def _combine(mlp: nn.Module) -> GluCombine | None:
    """The fused combine computing the MLP's ``act_fn``, latched on first use; None keeps the eager product."""
    if _COMBINE_ATTR not in mlp.__dict__:
        mlp.__dict__[_COMBINE_ATTR] = resolve_fused_glu_mul(mlp.act_fn)
    return mlp.__dict__[_COMBINE_ATTR]


def _mlp_forward(self, x):
    combine = _combine(self)
    gate, up = self.gate_proj(x), self.up_proj(x)
    return self.down_proj(self.act_fn(gate) * up if combine is None else combine(gate, up))


def _centered_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x):
        if x.is_cuda:
            return offset_rms_norm(x, self.weight, self.eps, 1.0)
        return upstream(self, x)

    return forward


def _rms_norm_forward(upstream):
    """A ``[batch, heads, seq, head_dim]`` query or key, transposed from the contiguous projection output, runs in
    that layout and comes back the same transposed view upstream's elementwise ops return."""

    @functools.wraps(upstream)
    def forward(self, hidden_states):
        if not hidden_states.is_cuda:
            return upstream(self, hidden_states)
        weight = self.weight if self.with_scale else None
        if hidden_states.dim() == 4 and hidden_states.transpose(1, 2).is_contiguous():
            return offset_rms_norm(hidden_states.transpose(1, 2), weight, self.eps, 0.0).transpose(1, 2)
        return offset_rms_norm(hidden_states, weight, self.eps, 0.0)

    return forward


def warm_muse_glimmer_norms(model: nn.Module) -> None:
    """Compile the norm kernels at load for each width, dtype and weight of the model's norms; they specialize on the
    width, not the row count."""
    embeddings = model.get_input_embeddings().weight
    if embeddings.device.type != "cuda":
        return
    calls = set()
    for module in model.modules():
        if isinstance(module, modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm):
            calls.add((module.weight.shape[0], module.weight.dtype, 1.0))
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerRMSNorm) and module.with_scale:
            calls.add((module.weight.shape[0], module.weight.dtype, 0.0))
        elif isinstance(module, modeling_muse_glimmer.MuseGlimmerRMSNorm):
            calls.add((getattr(model.config.get_text_config(), "head_dim", None), None, 0.0))
            calls.add((model.config.get_text_config().hidden_size, None, 0.0))
    for width, weight_dtype, offset in calls:
        if width is None:
            continue
        x = torch.zeros(3, width, device=embeddings.device, dtype=embeddings.dtype, requires_grad=True)
        weight = None if weight_dtype is None else torch.zeros(width, device=x.device, dtype=weight_dtype)
        offset_rms_norm(x, weight, 1e-6, offset).float().sum().backward()


def warm_muse_glimmer_mlp(model: nn.Module) -> None:
    """Compile the GLU kernels at load for each width of the model's text MLPs, at the run dtype; they specialize on
    the width and the row stride, which a contiguous projection output sets to it."""
    embeddings = model.get_input_embeddings().weight
    if embeddings.device.type != "cuda":
        return
    mlps = [m for m in model.modules() if isinstance(m, modeling_muse_glimmer.MuseGlimmerTextMLP)]
    for width, combine in {(m.intermediate_size, _combine(m)) for m in mlps}:
        if combine is not None:
            gate, up = (
                torch.zeros(3, width, device=embeddings.device, dtype=embeddings.dtype, requires_grad=True)
                for _ in range(2)
            )
            combine(gate, up).sum().backward()


def apply_muse_glimmer_patches() -> None:
    """Idempotent."""
    mlp = modeling_muse_glimmer.MuseGlimmerTextMLP
    if mlp.forward is _mlp_forward:
        return
    centered = modeling_muse_glimmer.MuseGlimmerTextCenteredRMSNorm
    plain = modeling_muse_glimmer.MuseGlimmerRMSNorm
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
    verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_norm_forward")
    verify_upstream_parameters(plain.forward, ("self", "hidden_states"), "_rms_norm_forward")
    patch_layer_forward(mlp, _mlp_forward)
    patch_layer_forward(centered, _centered_norm_forward(centered.forward))
    patch_layer_forward(plain, _rms_norm_forward(plain.forward))
    register_kernel_warmup(warm_muse_glimmer_mlp)
    register_kernel_warmup(warm_muse_glimmer_norms)
