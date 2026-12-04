"""Inkling 2's short convolution, ``(causal_depthwise_conv(x) + x) / sqrt(K + 1)`` in fp32, as one Triton kernel pair.
Upstream casts, transposes into a grouped ``F.conv1d`` and back, adds and scales: several passes and copies over the
``[batch, seq, hidden]`` states. A tap reaching back ``lag`` tokens counts only where the token's position in its
document is at least ``lag``, so a packed row's taps stop at each document start, and a padding mask zeroes the tokens
the taps read, as upstream's does, but not the residual."""

import math

import torch
import triton
import triton.language as tl

_BLOCK_T, _BLOCK_C = 32, 128


# The sequence length changes every micro-batch; specialized, it and the strides it sets would compile a binary per
# divisibility class mid-run.
@triton.jit(do_not_specialize=["seq", "stride_xb", "stride_mb", "stride_ob"])
def _taps_fwd_kernel(
    x_ptr, w_ptr, pos_ptr, mask_ptr, out_ptr, seq, hidden, scale, stride_xb, stride_xt, stride_wc, stride_mb,
    stride_ob, stride_ot,
    K: tl.constexpr, HAS_POSITIONS: tl.constexpr, HAS_MASK: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    ts = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok, c_ok = ts < seq, cs < hidden
    reach = tl.load(pos_ptr + ts, mask=t_ok, other=0) if HAS_POSITIONS else ts
    x_row = x_ptr + b * stride_xb
    acc = tl.load(x_row + ts[:, None] * stride_xt + cs[None, :], mask=t_ok[:, None] & c_ok[None, :], other=0.0)
    acc = acc.to(tl.float32)
    for lag in tl.static_range(K):
        w = tl.load(w_ptr + cs * stride_wc + (K - 1 - lag), mask=c_ok, other=0.0).to(tl.float32)
        ok = t_ok & (reach >= lag) & (ts >= lag)
        x = tl.load(x_row + (ts - lag)[:, None] * stride_xt + cs[None, :], mask=ok[:, None] & c_ok[None, :], other=0.0)
        x = x.to(tl.float32)
        if HAS_MASK:
            x *= tl.load(mask_ptr + b * stride_mb + ts - lag, mask=ok, other=0).to(tl.float32)[:, None]
        acc += x * w[None, :]
    out = acc * scale
    tl.store(out_ptr + b * stride_ob + ts[:, None] * stride_ot + cs[None, :], out.to(out_ptr.dtype.element_ty),
             mask=t_ok[:, None] & c_ok[None, :])  # fmt: skip


@triton.jit(do_not_specialize=["seq", "stride_xb", "stride_mb", "stride_gb", "stride_dxb"])
def _taps_bwd_kernel(
    x_ptr, w_ptr, pos_ptr, mask_ptr, grad_ptr, dx_ptr, dw_ptr, seq, hidden, scale,
    stride_xb, stride_xt, stride_wc, stride_mb, stride_gb, stride_gt, stride_dxb, stride_dxt,
    K: tl.constexpr, HAS_POSITIONS: tl.constexpr, HAS_MASK: tl.constexpr, WEIGHT_GRAD: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    pid_t = tl.program_id(1)
    ts = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok, c_ok = ts < seq, cs < hidden
    g_row = grad_ptr + b * stride_gb
    tile = t_ok[:, None] & c_ok[None, :]
    g = tl.load(g_row + ts[:, None] * stride_gt + cs[None, :], mask=tile, other=0.0).to(tl.float32) * scale
    taps = tl.zeros((BLOCK_T, BLOCK_C), tl.float32)
    if WEIGHT_GRAD:
        reach = tl.load(pos_ptr + ts, mask=t_ok, other=0) if HAS_POSITIONS else ts
    for lag in tl.static_range(K):
        w = tl.load(w_ptr + cs * stride_wc + (K - 1 - lag), mask=c_ok, other=0.0).to(tl.float32)
        # Token t feeds token t + lag through this tap where t + lag's position reaches back lag.
        later = ts + lag
        later_ok = later < seq
        later_reach = tl.load(pos_ptr + later, mask=later_ok, other=0) if HAS_POSITIONS else later
        fed = later_ok & (later_reach >= lag)
        g_later = tl.load(g_row + later[:, None] * stride_gt + cs[None, :], mask=fed[:, None] & c_ok[None, :],
                          other=0.0)  # fmt: skip
        taps += g_later.to(tl.float32) * scale * w[None, :]
        if WEIGHT_GRAD:
            ok = t_ok & (reach >= lag) & (ts >= lag)
            x = tl.load(x_ptr + b * stride_xb + (ts - lag)[:, None] * stride_xt + cs[None, :],
                        mask=ok[:, None] & c_ok[None, :], other=0.0)  # fmt: skip
            x = x.to(tl.float32)
            if HAS_MASK:
                x *= tl.load(mask_ptr + b * stride_mb + ts - lag, mask=ok, other=0).to(tl.float32)[:, None]
            partial = tl.sum(g * x, 0)
            row = b * tl.num_programs(1) + pid_t
            tl.store(dw_ptr + (row * K + (K - 1 - lag)) * hidden + cs, partial, mask=c_ok)
    if HAS_MASK:
        taps *= tl.load(mask_ptr + b * stride_mb + ts, mask=t_ok, other=0).to(tl.float32)[:, None]
    dx = g + taps
    tl.store(dx_ptr + b * stride_dxb + ts[:, None] * stride_dxt + cs[None, :], dx.to(dx_ptr.dtype.element_ty),
             mask=tile)  # fmt: skip


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight, positions, padding_mask):
        batch, seq, hidden = hidden_states.shape
        kernel_size = weight.shape[-1]
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        # One dtype each, so the binaries do not depend on the caller's.
        padding_mask = None if padding_mask is None else padding_mask.to(torch.float32).contiguous()
        positions = None if positions is None else positions.to(torch.int32).contiguous()
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        scale = 1.0 / math.sqrt(kernel_size + 1)
        grid = (batch, triton.cdiv(seq, _BLOCK_T), triton.cdiv(hidden, _BLOCK_C))
        if out.numel():
            _taps_fwd_kernel[grid](
                x, weight, x if positions is None else positions, x if padding_mask is None else padding_mask, out,
                seq, hidden, scale, x.stride(0), x.stride(1), weight.stride(0),
                0 if padding_mask is None else padding_mask.stride(0), out.stride(0), out.stride(1),
                K=kernel_size, HAS_POSITIONS=positions is not None, HAS_MASK=padding_mask is not None,
                BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C,
            )  # fmt: skip
        ctx.save_for_backward(x, weight, positions, padding_mask)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, positions, padding_mask = ctx.saved_tensors
        batch, seq, hidden = x.shape
        kernel_size = weight.shape[-1]
        grad = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        weight_grad = ctx.needs_input_grad[1]
        t_blocks = triton.cdiv(seq, _BLOCK_T)
        partials = torch.empty(
            (batch * t_blocks, kernel_size, hidden) if weight_grad else (1,), device=x.device, dtype=torch.float32
        )
        if dx.numel():
            _taps_bwd_kernel[(batch, t_blocks, triton.cdiv(hidden, _BLOCK_C))](
                x, weight, x if positions is None else positions, x if padding_mask is None else padding_mask, grad,
                dx, partials, seq, hidden, ctx.scale, x.stride(0), x.stride(1), weight.stride(0),
                0 if padding_mask is None else padding_mask.stride(0), grad.stride(0), grad.stride(1), dx.stride(0),
                dx.stride(1),
                K=kernel_size, HAS_POSITIONS=positions is not None, HAS_MASK=padding_mask is not None,
                WEIGHT_GRAD=weight_grad,
                BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C,
            )  # fmt: skip
        dweight = partials.sum(0).T.to(weight.dtype) if weight_grad else None
        return dx, dweight, None, None


def short_convolution(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    positions: torch.Tensor | None,
    padding_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(causal_depthwise_conv(x) + x) / sqrt(K + 1)`` over ``hidden_states [batch, seq, hidden]``, at its dtype, with
    ``weight [hidden, K]`` (tap ``K - 1`` the current token). ``positions [seq]``, each token's position in its
    document, stops the taps at document starts; None reads the row as one document. ``padding_mask [batch, seq]``
    zeroes the tokens the taps read."""
    return _ShortConvolution.apply(hidden_states, weight, positions, padding_mask)
