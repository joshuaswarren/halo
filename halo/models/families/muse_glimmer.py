"""Muse Glimmer's dense MLP with its ``act_fn(gate) * up`` on the fused GLU kernel pair (``halo/kernels/fused_glu.py``):
one pass over the ``[tokens, intermediate]`` halves each way, where the eager SiLU, its multiply and their backward
take five."""

import torch
from torch import nn
from transformers.models.muse_glimmer import modeling_muse_glimmer

from halo.kernels.fused_glu import GluCombine, resolve_fused_glu_mul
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
    verify_upstream_parameters(mlp.forward, ("self", "x"), "_mlp_forward")
    patch_layer_forward(mlp, _mlp_forward)
    register_kernel_warmup(warm_muse_glimmer_mlp)
