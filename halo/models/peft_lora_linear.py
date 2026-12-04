"""PEFT's LoRA ``Linear`` over a frozen ``nn.Linear`` base as one autograd function whose GEMM epilogues do the glue:
``addmm(base, h, B.T, alpha=scaling)`` adds the scaled adapter output to the base, and the backward's
``addmm(lora_dx, grad, W)`` adds the base's input gradient to the adapter's. PEFT runs ``base + B(A(dropout(x))) *
scaling`` as separate passes: the scaling multiply and the add over every ``[tokens, out]`` output, both again in
backward, and an add of the two input gradients. Dropout is the same ``native_dropout`` call PEFT's ``nn.Dropout``
makes, so the masks, the RNG it draws and a checkpoint's recompute are PEFT's."""

import torch
import torch.nn.functional as F
from peft.tuners.lora import layer as lora_layer
from torch import nn
from torch.distributed.tensor import DTensor

# The op PEFT's nn.Dropout reaches on CUDA in training, so the masks and the RNG it draws match PEFT's.
_dropout = torch.ops.aten.native_dropout

# The forward PEFT ships, before patch_peft_lora_linear replaces it.
UPSTREAM_LORA_LINEAR_FORWARD = lora_layer.Linear.forward


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, lora_a, lora_b, scaling, p):
        rows = x.reshape(-1, x.shape[-1])
        base = F.linear(rows, weight, bias)
        dropped, mask = _dropout(rows, p, True) if p > 0 else (rows, None)
        h = dropped @ lora_a.t()
        out = torch.addmm(base, h, lora_b.t(), alpha=scaling)
        ctx.save_for_backward(
            dropped if ctx.needs_input_grad[3] else None,
            h if ctx.needs_input_grad[4] else None,
            mask,
            weight,
            lora_a,
            lora_b,
        )
        ctx.scaling, ctx.p, ctx.x_shape = scaling, p, x.shape
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        dropped, h, mask, weight, lora_a, lora_b = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1])
        dh = (g @ lora_b) * ctx.scaling
        d_lora_b = (g.t() @ h) * ctx.scaling if h is not None else None
        d_lora_a = dh.t() @ dropped if dropped is not None else None
        dx = None
        if ctx.needs_input_grad[0]:
            lora_dx = dh @ lora_a
            if mask is not None:
                lora_dx = torch.ops.aten.native_dropout_backward(lora_dx, mask, 1.0 / (1.0 - ctx.p))
            dx = torch.addmm(lora_dx, g, weight).view(ctx.x_shape)
        return dx, None, None, d_lora_a, d_lora_b, None, None


def _plain(tensor: torch.Tensor | None) -> bool:
    return tensor is None or not isinstance(tensor, DTensor)


def _fused_adapter(layer: lora_layer.Linear, x: torch.Tensor, args: tuple, kwargs: dict) -> str | None:
    """The one active vanilla adapter the fused function computes exactly as PEFT does, or None for PEFT's forward:
    a frozen ``nn.Linear`` base, bias-free ``nn.Linear`` adapters, all at ``x``'s dtype, plain tensors on CUDA."""
    if args or kwargs or layer.disable_adapters or layer.merged or not x.is_cuda or layer.fan_in_fan_out:
        return None
    active = [name for name in layer.active_adapters if name in layer.lora_A]
    if len(active) != 1 or active[0] in layer.lora_variant:
        return None
    name = active[0]
    base, lora_a, lora_b, dropout = layer.base_layer, layer.lora_A[name], layer.lora_B[name], layer.lora_dropout[name]
    if type(base) is not nn.Linear or base.weight.requires_grad or (base.bias is not None and base.bias.requires_grad):
        return None
    if (
        type(lora_a) is not nn.Linear
        or type(lora_b) is not nn.Linear
        or lora_a.bias is not None
        or lora_b.bias is not None
    ):
        return None
    if type(dropout) not in (nn.Dropout, nn.Identity) or (isinstance(dropout, nn.Dropout) and dropout.p >= 1):
        return None
    tensors = (base.weight, base.bias, lora_a.weight, lora_b.weight)
    if not all(_plain(t) for t in tensors) or any(t is not None and t.dtype != x.dtype for t in tensors):
        return None
    if torch.is_autocast_enabled(x.device.type) and torch.get_autocast_dtype(x.device.type) != x.dtype:
        return None
    return name


def _lora_linear_forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    name = _fused_adapter(self, x, args, kwargs)
    if name is None:
        return UPSTREAM_LORA_LINEAR_FORWARD(self, x, *args, **kwargs)
    self._check_forward_args(x)
    dropout = self.lora_dropout[name]
    p = dropout.p if isinstance(dropout, nn.Dropout) and dropout.training else 0.0
    base = self.base_layer
    return _LoraLinear.apply(
        x, base.weight, base.bias, self.lora_A[name].weight, self.lora_B[name].weight, self.scaling[name], p
    )


def patch_peft_lora_linear() -> None:
    """Idempotent."""
    lora_layer.Linear.forward = _lora_linear_forward
