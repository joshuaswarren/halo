"""Inkling-2-Mini's message gate around its three projections as two Triton kernel pairs: the gate input
``[norm(hidden) | norm(message)]`` at the down projection's dtype, and the mix ``(1 - tanh(forget)) * hidden +
tanh(gain) * message`` in fp32. Upstream runs each as a chain of casts, norms, a cat and elementwise passes."""

import torch
import triton
import triton.language as tl


def _row_tile(hidden: int) -> int:
    return triton.next_power_of_2(hidden)


@triton.jit
def _tanh(x):
    # Through the sigmoid, which Triton's interpreter runs (libdevice's tanh does not).
    return 2.0 * tl.sigmoid(2.0 * x) - 1.0


@triton.jit
def _norm_pair_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, rstd_ptr, stride_h, stride_m, stride_o, eps,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    ok = cols < HIDDEN
    hidden = tl.load(hidden_ptr + row * stride_h + cols, mask=ok, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * stride_m + cols, mask=ok, other=0.0).to(tl.float32)
    rstd_h = 1.0 / tl.sqrt(tl.sum(hidden * hidden, 0) / HIDDEN + eps)
    rstd_m = 1.0 / tl.sqrt(tl.sum(message * message, 0) / HIDDEN + eps)
    out_ty = out_ptr.dtype.element_ty
    tl.store(out_ptr + row * stride_o + cols, (hidden * rstd_h).to(out_ty), mask=ok)
    tl.store(out_ptr + row * stride_o + HIDDEN + cols, (message * rstd_m).to(out_ty), mask=ok)
    tl.store(rstd_ptr + row * 2, rstd_h)
    tl.store(rstd_ptr + row * 2 + 1, rstd_m)


@triton.jit
def _norm_half_bwd(x_ptr, dnorm_ptr, rstd, dx_ptr, cols, ok, HIDDEN: tl.constexpr):
    """A weightless RMS norm's input gradient over one row: ``rstd * (dn - n * (dn . n) / H)``."""
    norm = tl.load(x_ptr + cols, mask=ok, other=0.0).to(tl.float32) * rstd
    dnorm = tl.load(dnorm_ptr + cols, mask=ok, other=0.0).to(tl.float32)
    dx = rstd * (dnorm - norm * (tl.sum(dnorm * norm, 0) / HIDDEN))
    tl.store(dx_ptr + cols, dx.to(dx_ptr.dtype.element_ty), mask=ok)


@triton.jit
def _norm_pair_bwd_kernel(
    hidden_ptr, message_ptr, grad_ptr, rstd_ptr, dhidden_ptr, dmessage_ptr,
    stride_h, stride_m, stride_g, stride_dh, stride_dm,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    ok = cols < HIDDEN
    grad_row = grad_ptr + row * stride_g
    rstd_h, rstd_m = tl.load(rstd_ptr + row * 2), tl.load(rstd_ptr + row * 2 + 1)
    _norm_half_bwd(hidden_ptr + row * stride_h, grad_row, rstd_h, dhidden_ptr + row * stride_dh, cols, ok, HIDDEN)
    _norm_half_bwd(message_ptr + row * stride_m, grad_row + HIDDEN, rstd_m, dmessage_ptr + row * stride_dm, cols, ok,
                   HIDDEN)  # fmt: skip


@triton.jit
def _mix_fwd_kernel(
    hidden_ptr, message_ptr, forget_ptr, gain_ptr, out_ptr, stride_h, stride_m, stride_f, stride_g,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    ok = cols < HIDDEN
    hidden = tl.load(hidden_ptr + row * stride_h + cols, mask=ok, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * stride_m + cols, mask=ok, other=0.0).to(tl.float32)
    forget = _tanh(tl.load(forget_ptr + row * stride_f + cols, mask=ok, other=0.0).to(tl.float32))
    gain = _tanh(tl.load(gain_ptr + row * stride_g + cols, mask=ok, other=0.0).to(tl.float32))
    tl.store(out_ptr + row * HIDDEN + cols, (1.0 - forget) * hidden + gain * message, mask=ok)


@triton.jit
def _mix_bwd_kernel(
    hidden_ptr, message_ptr, forget_ptr, gain_ptr, grad_ptr, dhidden_ptr, dmessage_ptr, dforget_ptr, dgain_ptr,
    stride_h, stride_m, stride_f, stride_g,
    HIDDEN: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    ok = cols < HIDDEN
    hidden = tl.load(hidden_ptr + row * stride_h + cols, mask=ok, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * stride_m + cols, mask=ok, other=0.0).to(tl.float32)
    forget = _tanh(tl.load(forget_ptr + row * stride_f + cols, mask=ok, other=0.0).to(tl.float32))
    gain = _tanh(tl.load(gain_ptr + row * stride_g + cols, mask=ok, other=0.0).to(tl.float32))
    grad = tl.load(grad_ptr + row * HIDDEN + cols, mask=ok, other=0.0).to(tl.float32)
    offset = row * HIDDEN + cols
    tl.store(dhidden_ptr + offset, ((1.0 - forget) * grad).to(dhidden_ptr.dtype.element_ty), mask=ok)
    tl.store(dmessage_ptr + offset, (gain * grad).to(dmessage_ptr.dtype.element_ty), mask=ok)
    tl.store(
        dforget_ptr + offset, (-grad * hidden * (1.0 - forget * forget)).to(dforget_ptr.dtype.element_ty), mask=ok
    )
    tl.store(dgain_ptr + offset, (grad * message * (1.0 - gain * gain)).to(dgain_ptr.dtype.element_ty), mask=ok)


def _rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


class _NormPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, out_dtype):
        width = hidden.shape[-1]
        hidden2d, message2d = _rows(hidden), _rows(message)
        rows = hidden2d.shape[0]
        out = torch.empty((rows, 2 * width), device=hidden.device, dtype=out_dtype)
        rstd = torch.empty((rows, 2), device=hidden.device, dtype=torch.float32)
        if rows:
            _norm_pair_fwd_kernel[(rows,)](
                hidden2d, message2d, out, rstd, hidden2d.stride(0), message2d.stride(0), out.stride(0), eps,
                HIDDEN=width, BLOCK=_row_tile(width),
            )  # fmt: skip
        ctx.save_for_backward(hidden2d, message2d, rstd)
        ctx.shapes = (hidden.shape, message.shape)
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out):
        hidden2d, message2d, rstd = ctx.saved_tensors
        width, rows = hidden2d.shape[-1], hidden2d.shape[0]
        grad2d = _rows(grad_out)
        dhidden, dmessage = torch.empty_like(hidden2d), torch.empty_like(message2d)
        if rows:
            _norm_pair_bwd_kernel[(rows,)](
                hidden2d, message2d, grad2d, rstd, dhidden, dmessage,
                hidden2d.stride(0), message2d.stride(0), grad2d.stride(0), dhidden.stride(0), dmessage.stride(0),
                HIDDEN=width, BLOCK=_row_tile(width),
            )  # fmt: skip
        hidden_shape, message_shape = ctx.shapes
        return dhidden.view(hidden_shape), dmessage.view(message_shape), None, None


class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget, gain):
        width = hidden.shape[-1]
        tensors = [_rows(t) for t in (hidden, message, forget, gain)]
        rows = tensors[0].shape[0]
        out = torch.empty((rows, width), device=hidden.device, dtype=torch.float32)
        if rows:
            _mix_fwd_kernel[(rows,)](
                *tensors, out, *(t.stride(0) for t in tensors), HIDDEN=width, BLOCK=_row_tile(width)
            )  # fmt: skip
        ctx.save_for_backward(*tensors)
        ctx.shapes = tuple(t.shape for t in (hidden, message, forget, gain))
        return out.view(*hidden.shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out):
        tensors = ctx.saved_tensors
        width, rows = tensors[0].shape[-1], tensors[0].shape[0]
        grads = [torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in tensors]
        if rows:
            _mix_bwd_kernel[(rows,)](
                *tensors, grad_out.contiguous(), *grads, *(t.stride(0) for t in tensors),
                HIDDEN=width, BLOCK=_row_tile(width),
            )  # fmt: skip
        return tuple(g.view(shape) for g, shape in zip(grads, ctx.shapes, strict=True))


def message_gate_input(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(hidden), norm(message)], -1)`` at ``dtype``: each half's weightless RMS norm (``eps``) in fp32."""
    return _NormPair.apply(hidden, message, eps, dtype)


def message_gate_mix(
    hidden: torch.Tensor, message: torch.Tensor, forget: torch.Tensor, gain: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget)) * hidden + tanh(gain) * message`` in fp32, the gates' pre-activations at their own
    dtype."""
    return _Mix.apply(hidden, message, forget, gain)
