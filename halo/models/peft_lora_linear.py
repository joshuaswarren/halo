"""PEFT's LoRA ``Linear`` over a frozen ``nn.Linear`` base as one autograd function whose GEMM epilogues do the glue:
an in-place ``base.addmm_(h, B.T, alpha=scaling)`` adds the scaled adapter output to the base, and the backward's
``lora_dx.addmm_(grad, W)`` adds the base's input gradient to the adapter's. PEFT runs ``base + B(A(dropout(x))) *
scaling`` as separate passes: the scaling multiply and the add over every ``[tokens, out]`` output, both again in
backward, and an add of the two input gradients. Dropout is the same ``native_dropout`` call PEFT's ``nn.Dropout``
makes, and a checkpoint's recompute draws the same mask again. With adapters at ``x``'s dtype the masks are PEFT's.
PEFT's default fp32 adapters under autocast at ``x``'s dtype, as the trainers' bf16 mixed precision runs them, take
the adapter matmuls in that dtype as autocast does, with the dropout on ``x`` itself where PEFT drops an fp32 copy:
the same values once rounded, from the same distribution, without the two casts."""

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
    def forward(ctx, x, weight, bias, lora_a_param, lora_b_param, scaling, p):
        lora_a, lora_b = lora_a_param.to(x.dtype), lora_b_param.to(x.dtype)
        rows = x.reshape(-1, x.shape[-1])
        base = F.linear(rows, weight, bias)
        dropped, mask = _dropout(rows, p, True) if p > 0 else (rows, None)
        h = dropped @ lora_a.t()
        # In place on the base output this function owns: out-of-place addmm first copies it whole into a new buffer.
        out = base.addmm_(h, lora_b.t(), alpha=scaling)
        ctx.save_for_backward(
            dropped if ctx.needs_input_grad[3] else None,
            h if ctx.needs_input_grad[4] else None,
            mask,
            weight,
            lora_a,
            lora_b,
        )
        ctx.scaling, ctx.p, ctx.x_shape = scaling, p, x.shape
        ctx.adapter_dtype = lora_a_param.dtype
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        dropped, h, mask, weight, lora_a, lora_b = ctx.saved_tensors
        g = grad.reshape(-1, grad.shape[-1])
        # One launch each: the scaling rides addmm's alpha, and upcast adapters take their gradients in their own
        # dtype from the GEMM (fp32 accumulation kept), not as a bf16 product cast after it.
        dh = torch.empty((g.shape[0], lora_b.shape[1]), device=g.device, dtype=g.dtype)
        dh.addmm_(g, lora_b, beta=0, alpha=ctx.scaling)
        d_lora_b = _grad_mm(g.t(), h, ctx.adapter_dtype).mul_(ctx.scaling) if h is not None else None
        d_lora_a = _grad_mm(dh.t(), dropped, ctx.adapter_dtype) if dropped is not None else None
        dx = None
        if ctx.needs_input_grad[0]:
            lora_dx = dh @ lora_a
            if mask is not None:
                lora_dx = torch.ops.aten.native_dropout_backward(lora_dx, mask, 1.0 / (1.0 - ctx.p))
            dx = lora_dx.addmm_(g, weight).view(ctx.x_shape)
        return dx, None, None, d_lora_a, d_lora_b, None, None


def _grad_mm(a: torch.Tensor, b: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``a @ b`` in ``dtype``: on CUDA a half-precision product writes fp32 straight from the GEMM."""
    if dtype == a.dtype:
        return a @ b
    if a.is_cuda and dtype == torch.float32:
        return torch.mm(a, b, out_dtype=dtype)
    return (a @ b).to(dtype)


def _plain(tensor: torch.Tensor | None) -> bool:
    return tensor is None or not isinstance(tensor, DTensor)


def _fused_adapter(layer: lora_layer.Linear, x: torch.Tensor, args: tuple, kwargs: dict) -> str | None:
    """The one active vanilla adapter the fused function computes as PEFT does, or None for PEFT's forward: a frozen
    ``nn.Linear`` base at ``x``'s dtype, bias-free ``nn.Linear`` adapters at it or under autocast to it, plain tensors on
    CUDA."""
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
    if not all(_plain(t) for t in (base.weight, base.bias, lora_a.weight, lora_b.weight)):
        return None
    autocast = torch.is_autocast_enabled(x.device.type)
    if autocast and torch.get_autocast_dtype(x.device.type) != x.dtype:
        return None
    if any(t is not None and t.dtype != x.dtype for t in (base.weight, base.bias)):
        return None
    adapters = {lora_a.weight.dtype, lora_b.weight.dtype}
    if adapters != {x.dtype} and not (autocast and len(adapters) == 1):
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
