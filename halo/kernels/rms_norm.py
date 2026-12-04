"""A Triton RMS norm for the families whose reference forward normalizes in fp32 and multiplies the weight there
before casting back (the ``gemma`` casting mode): ``type_as(x, F.rms_norm(x.float(), w.float(), eps))`` in one
kernel, so a call launches once instead of materializing two fp32 copies around the fused torch kernel. Each row is
one program's work with no atomic, so a run is repeatable."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

# One program's columns, a power of two as ``tl.arange`` takes.
_MAX_BLOCK = 1024
# Rows whose fp32 products the weight's gradient holds at once.
_WEIGHT_GRAD_ROWS = 4096


def _block(hidden: int) -> int:
    return min(_MAX_BLOCK, triton.next_power_of_2(hidden))


@triton.jit
def _fwd_kernel(
    x_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    hidden,
    eps,
    OFFSET: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # With w_eff = offset + weight (offset 1 normalizes unscaled), out = x * rstd * w_eff, all in fp32.
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    squares = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        squares += x * x
    rstd = tl.rsqrt(tl.sum(squares, axis=0) / hidden + eps)
    tl.store(rstd_ptr + row, rstd)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + cols, mask=in_col & HAS_W, other=0.0).to(tl.float32)
        tl.store(out_ptr + base + cols, (x * rstd * (OFFSET + w)).to(out_ptr.dtype.element_ty), mask=in_col)


@triton.jit
def _bwd_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    dx_ptr,
    hidden,
    OFFSET: tl.constexpr,
    HAS_W: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # With y = r * x * w_eff and r = rsqrt(mean(x^2) + eps): dx = r * dy * w_eff - x * r^3 * mean(dy * w_eff * x).
    row = tl.program_id(0).to(tl.int64)
    base = row * hidden
    rstd = tl.load(rstd_ptr + row)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + cols, mask=in_col & HAS_W, other=0.0).to(tl.float32)
        dot += grad * (OFFSET + w) * x
    coefficient = rstd * rstd * rstd * tl.sum(dot, axis=0) / hidden
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        in_col = cols < hidden
        grad = tl.load(grad_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + base + cols, mask=in_col, other=0.0).to(tl.float32)
        w = tl.load(weight_ptr + cols, mask=in_col & HAS_W, other=0.0).to(tl.float32)
        dx = grad * (OFFSET + w) * rstd - x * coefficient
        tl.store(dx_ptr + base + cols, dx.to(dx_ptr.dtype.element_ty), mask=in_col)


class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1]).contiguous()
        weight = None if weight is None else weight.contiguous()
        hidden = flat.shape[-1]
        out = torch.empty_like(flat)
        rstd = torch.empty(flat.shape[0], device=x.device, dtype=torch.float32)
        # A weightless norm reads a dummy weight vector at offset 1, so w_eff is 1.
        _fwd_kernel[(flat.shape[0],)](
            flat, flat if weight is None else weight, out, rstd, hidden, eps,
            OFFSET=1.0 if weight is None else offset, HAS_W=weight is not None, BLOCK=_block(hidden),
        )  # fmt: skip
        ctx.save_for_backward(flat, weight, rstd)
        ctx.offset = offset
        return out.view_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight, rstd = ctx.saved_tensors
        hidden = x.shape[-1]
        grad = grad_out.reshape(-1, hidden).contiguous()
        dx = torch.empty_like(x)
        _bwd_kernel[(x.shape[0],)](
            grad, x, x if weight is None else weight, rstd, dx, hidden,
            OFFSET=1.0 if weight is None else ctx.offset, HAS_W=weight is not None, BLOCK=_block(hidden),
        )  # fmt: skip
        dweight = None
        if weight is not None and ctx.needs_input_grad[1]:
            dweight = torch.zeros(hidden, device=x.device, dtype=torch.float32)
            for start in range(0, x.shape[0], _WEIGHT_GRAD_ROWS):
                stop = start + _WEIGHT_GRAD_ROWS
                normalized = x[start:stop].float() * rstd[start:stop, None]
                dweight += (grad[start:stop].float() * normalized).sum(0)
            dweight = dweight.to(weight.dtype)
        return dx.view_as(grad_out), dweight, None, None


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float = 0.0) -> torch.Tensor:
    """``x * rsqrt(mean(x^2) + eps) * (offset + weight)`` in fp32 stored in ``x``'s dtype, for a last-dim ``weight``;
    a ``None`` weight normalizes without scaling, as the weightless norms do."""
    if not x.is_cuda:
        raise ValueError("the fused RMS norm runs on CUDA only")
    if weight is not None and weight.numel() != x.shape[-1]:
        raise ValueError(f"an RMS norm takes a {x.shape[-1]}-wide weight, got {tuple(weight.shape)}")
    return _FusedRMSNorm.apply(x, weight, eps, offset)
