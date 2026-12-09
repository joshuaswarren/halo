"""Rowwise-scaled FP8 dense linear on ``torch._scaled_mm``, for frozen or QAT dense MLP weights on SM120.

The probe measured 532 TFLOPS fp8 against nvjet's 386 TFLOPS bf16 at the row's shapes, a 1.38x kernel win
(halo probe, RTX 6000 PRO). Activations quantize per row, weights per output channel, both e4m3; the
straight-through backward returns the fp32/bf16 master gradient. ``torch._scaled_mm`` wants ``mat2`` column
major, so the weight stores ``[N, K]`` and the call passes its transpose view."""

from __future__ import annotations

import torch
from torch.autograd import Function

from halo.kernels.lowp.quantization import WeightVersionCache

E4M3_MAX = 448.0

# A frozen MLP weight quantizes once per process; the fingerprint (the parameter's ``_version``) re-quantizes on
# the update a QAT step makes.
_WEIGHT_CACHE = WeightVersionCache()


def _cached_weight_fp8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    fingerprint = ("scaled_mm_rowwise", weight.dtype, weight.shape, weight._version)
    hit = _WEIGHT_CACHE.get(weight, fingerprint)
    if hit is not None:
        return hit
    entry = _colwise_fp8(weight)
    _WEIGHT_CACHE.put(weight, fingerprint, entry)
    return entry


def _rowwise_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``t``'s last-axis rows to e4m3 with one scale per row: ``(fp8, scale)``."""
    amax = t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12).float()
    scale = amax / E4M3_MAX
    return (t.float() / scale).to(torch.float8_e4m3fn), scale


def _quant_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The activation's per-call quant: one Triton launch where the kernel applies, else the same recipe in
    eager ops. ``quant_fp8_triton.rowwise_fp8`` computes the identical amax/scale/cast, so the paths agree
    bit-for-bit."""
    try:
        from halo.kernels.lowp import quant_fp8_triton
    except ImportError:
        return _rowwise_fp8(x)
    if quant_fp8_triton.supports_rowwise_fp8(x):
        return quant_fp8_triton.rowwise_fp8(x)
    return _rowwise_fp8(x)


def _colwise_fp8(t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a ``[N, K]`` weight per output channel (its ``dim=-1`` is K): ``(fp8 [N, K], scale [N, 1])``."""
    return _rowwise_fp8(t)


class _ScaledMMLinear(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        x_fp8, x_scale = _quant_activation(x)
        w_fp8, w_scale = _cached_weight_fp8(weight)
        out = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_scale, scale_b=w_scale, out_dtype=torch.bfloat16)
        ctx.save_for_backward(x, weight)
        return out + bias if bias is not None else out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_x = grad_out @ weight.to(grad_out.dtype)
        grad_w = grad_out.reshape(-1, grad_out.shape[-1]).t() @ x.reshape(-1, x.shape[-1])
        grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(0) if ctx.needs_input_grad[2] else None
        return grad_x.to(x.dtype), grad_w.reshape(weight.shape).to(weight.dtype), grad_b


def scaled_mm_linear(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """FP8 compute with the bf16/fp32 master operands carried through autograd (straight-through)."""
    if x.requires_grad or weight.requires_grad:
        return _ScaledMMLinear.apply(x, weight, bias)
    x_fp8, x_scale = _quant_activation(x)
    w_fp8, w_scale = _cached_weight_fp8(weight)
    out = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_scale, scale_b=w_scale, out_dtype=torch.bfloat16)
    return out + bias if bias is not None else out


class _ScaledMMPrequant(Function):
    """``x`` arrives already quantized by its producer (the fp8 GLU epilogue): forward runs ``torch._scaled_mm`` on
    the emitted pair; backward keeps the straight-through recipe on the bf16 copy."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, x_fp8: torch.Tensor, x_scale: torch.Tensor, weight: torch.Tensor,
                bias: torch.Tensor | None):
        w_fp8, w_scale = _cached_weight_fp8(weight)
        out = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_scale, scale_b=w_scale, out_dtype=torch.bfloat16)
        ctx.save_for_backward(x, weight)
        return out + bias if bias is not None else out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_x = grad_out @ weight.to(grad_out.dtype)
        grad_w = grad_out.reshape(-1, grad_out.shape[-1]).t() @ x.reshape(-1, x.shape[-1])
        grad_b = grad_out.reshape(-1, grad_out.shape[-1]).sum(0) if ctx.needs_input_grad[4] else None
        return grad_x.to(x.dtype), None, None, grad_w.reshape(weight.shape).to(weight.dtype), grad_b


def scaled_mm_linear_prequant(
    x: torch.Tensor,
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """``scaled_mm_linear`` when ``x``'s producer already emitted ``(x_fp8, x_scale)``; ``x`` is the bf16 copy the
    straight-through backward needs."""
    if x.requires_grad or weight.requires_grad:
        return _ScaledMMPrequant.apply(x, x_fp8, x_scale, weight, bias)
    w_fp8, w_scale = _cached_weight_fp8(weight)
    out = torch._scaled_mm(x_fp8, w_fp8.t(), scale_a=x_scale, scale_b=w_scale, out_dtype=torch.bfloat16)
    return out + bias if bias is not None else out
