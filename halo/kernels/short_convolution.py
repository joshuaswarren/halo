"""Inkling 2's short convolutions, ``(causal_depthwise_conv(x) + x) * scale`` in fp32, as one Triton kernel pair: the
static one, whose taps are per channel, and the dynamic one on the full layers' keys and values, whose taps add a
per-token, per-head term projected from the layer input. Upstream casts, transposes into a grouped ``F.conv1d`` (or
unfolds windows and multiplies) and back, adds and scales: several passes and copies over the ``[batch, seq, hidden]``
states. A tap reaching back ``lag`` tokens counts only where the token's position in its document is at least ``lag``,
so a packed row's taps stop at each document start, and a padding mask zeroes the tokens the taps read, as upstream's
does, but not the residual."""

import torch
import triton
import triton.language as tl

_BLOCK_T, _BLOCK_C = 32, 128
# One channel tile per head, so a tile's channel sum is its head's dynamic tap gradient.
DYNAMIC_HEAD_DIM = _BLOCK_C


@triton.jit
def _tap_weight(w_ptr, dyn_ptr, b, ts, cs, lag, t_ok, c_ok, stride_wc, stride_wk, stride_db, stride_dt, stride_dh,
                head_dim, DYNAMIC: tl.constexpr):  # fmt: skip
    """``[BLOCK_T, BLOCK_C]`` fp32: tap ``lag``'s weight for each token and channel."""
    w = tl.load(w_ptr + cs * stride_wc + lag * stride_wk, mask=c_ok, other=0.0).to(tl.float32)[None, :]
    if DYNAMIC:
        dyn_offsets = b * stride_db + ts[:, None] * stride_dt + (cs // head_dim)[None, :] * stride_dh + lag
        w = w + tl.load(dyn_ptr + dyn_offsets, mask=t_ok[:, None] & c_ok[None, :], other=0.0).to(tl.float32)
    return w


@triton.jit
def _tap_source(x_ptr, mask_ptr, b, ts, cs, lag, ok, c_ok, stride_xb, stride_xt, stride_mb, HAS_MASK: tl.constexpr):
    """``[BLOCK_T, BLOCK_C]`` fp32: the token ``lag`` back from each token, masked, zero where the tap is off."""
    x = tl.load(x_ptr + b * stride_xb + (ts - lag)[:, None] * stride_xt + cs[None, :], mask=ok[:, None] & c_ok[None, :],
                other=0.0).to(tl.float32)  # fmt: skip
    if HAS_MASK:
        x *= tl.load(mask_ptr + b * stride_mb + ts - lag, mask=ok, other=0).to(tl.float32)[:, None]
    return x


# The sequence length changes every micro-batch; specialized, it and the strides it sets would compile a binary per
# divisibility class mid-run.
@triton.jit(do_not_specialize=["seq", "stride_xb", "stride_mb", "stride_db", "stride_ob"])
def _taps_fwd_kernel(
    x_ptr, w_ptr, dyn_ptr, pos_ptr, mask_ptr, out_ptr, seq, hidden, head_dim, scale,
    stride_xb, stride_xt, stride_wc, stride_wk, stride_db, stride_dt, stride_dh, stride_mb, stride_ob, stride_ot,
    K: tl.constexpr, DYNAMIC: tl.constexpr, HAS_POSITIONS: tl.constexpr, HAS_MASK: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    ts = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = tl.program_id(2) * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok, c_ok = ts < seq, cs < hidden
    reach = tl.load(pos_ptr + ts, mask=t_ok, other=0) if HAS_POSITIONS else ts
    tile = t_ok[:, None] & c_ok[None, :]
    acc = tl.load(x_ptr + b * stride_xb + ts[:, None] * stride_xt + cs[None, :], mask=tile, other=0.0).to(tl.float32)
    for lag in tl.static_range(K):
        ok = t_ok & (reach >= lag) & (ts >= lag)
        x = _tap_source(x_ptr, mask_ptr, b, ts, cs, lag, ok, c_ok, stride_xb, stride_xt, stride_mb, HAS_MASK)
        w = _tap_weight(w_ptr, dyn_ptr, b, ts, cs, lag, t_ok, c_ok, stride_wc, stride_wk, stride_db, stride_dt,
                        stride_dh, head_dim, DYNAMIC)  # fmt: skip
        acc += x * w
    tl.store(out_ptr + b * stride_ob + ts[:, None] * stride_ot + cs[None, :], (acc * scale).to(out_ptr.dtype.element_ty),
             mask=tile)  # fmt: skip


@triton.jit(do_not_specialize=["seq", "stride_xb", "stride_mb", "stride_db", "stride_gb", "stride_dxb"])
def _taps_bwd_kernel(
    x_ptr, w_ptr, dyn_ptr, pos_ptr, mask_ptr, grad_ptr, dx_ptr, dw_ptr, ddyn_ptr, seq, hidden, head_dim, scale,
    stride_xb, stride_xt, stride_wc, stride_wk, stride_db, stride_dt, stride_dh, stride_mb, stride_gb, stride_gt,
    stride_dxb, stride_dxt,
    K: tl.constexpr, DYNAMIC: tl.constexpr, HAS_POSITIONS: tl.constexpr, HAS_MASK: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr, DYNAMIC_GRAD: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):  # fmt: skip
    b = tl.program_id(0).to(tl.int64)
    pid_t, pid_c = tl.program_id(1), tl.program_id(2)
    ts = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    cs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    t_ok, c_ok = ts < seq, cs < hidden
    g_row = grad_ptr + b * stride_gb
    tile = t_ok[:, None] & c_ok[None, :]
    g = tl.load(g_row + ts[:, None] * stride_gt + cs[None, :], mask=tile, other=0.0).to(tl.float32) * scale
    taps = tl.zeros((BLOCK_T, BLOCK_C), tl.float32)
    reach = tl.load(pos_ptr + ts, mask=t_ok, other=0) if HAS_POSITIONS else ts
    for lag in tl.static_range(K):
        # Token t feeds token t + lag through this tap where t + lag's position reaches back lag.
        later = ts + lag
        later_ok = later < seq
        later_reach = tl.load(pos_ptr + later, mask=later_ok, other=0) if HAS_POSITIONS else later
        fed = later_ok & (later_reach >= lag)
        g_later = tl.load(g_row + later[:, None] * stride_gt + cs[None, :], mask=fed[:, None] & c_ok[None, :],
                          other=0.0).to(tl.float32)  # fmt: skip
        w_later = _tap_weight(w_ptr, dyn_ptr, b, later, cs, lag, fed, c_ok, stride_wc, stride_wk, stride_db,
                              stride_dt, stride_dh, head_dim, DYNAMIC)  # fmt: skip
        taps += g_later * scale * w_later
        if WEIGHT_GRAD or DYNAMIC_GRAD:
            ok = t_ok & (reach >= lag) & (ts >= lag)
            products = g * _tap_source(x_ptr, mask_ptr, b, ts, cs, lag, ok, c_ok, stride_xb, stride_xt, stride_mb,
                                       HAS_MASK)  # fmt: skip
            if WEIGHT_GRAD:
                row = b * tl.num_programs(1) + pid_t
                tl.store(dw_ptr + (row * K + lag) * hidden + cs, tl.sum(products, 0), mask=c_ok)
            if DYNAMIC_GRAD:
                # One head per channel tile, so its channels' sum is the head's per-token tap gradient.
                ddyn = ddyn_ptr + b * stride_db + ts * stride_dt + pid_c * stride_dh + lag
                tl.store(ddyn, tl.sum(products, 1).to(ddyn_ptr.dtype.element_ty), mask=t_ok)
    if HAS_MASK:
        taps *= tl.load(mask_ptr + b * stride_mb + ts, mask=t_ok, other=0).to(tl.float32)[:, None]
    tl.store(dx_ptr + b * stride_dxb + ts[:, None] * stride_dxt + cs[None, :], (g + taps).to(dx_ptr.dtype.element_ty),
             mask=tile)  # fmt: skip


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, taps, positions, padding_mask, dynamic, scale):
        batch, seq, hidden = hidden_states.shape
        kernel_size = taps.shape[-1]
        x = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
        # One dtype each, so the binaries do not depend on the caller's.
        padding_mask = None if padding_mask is None else padding_mask.to(torch.float32).contiguous()
        positions = None if positions is None else positions.to(torch.int32).contiguous()
        head_dim = DYNAMIC_HEAD_DIM
        if dynamic is not None:
            dynamic = dynamic.contiguous()
            if hidden // dynamic.shape[2] != head_dim:
                raise ValueError(
                    f"the fused dynamic convolution takes {head_dim}-wide heads, not {hidden // dynamic.shape[2]}"
                )
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        if out.numel():
            _taps_fwd_kernel[(batch, triton.cdiv(seq, _BLOCK_T), triton.cdiv(hidden, _BLOCK_C))](
                x, taps, x if dynamic is None else dynamic, x if positions is None else positions,
                x if padding_mask is None else padding_mask, out, seq, hidden, head_dim, scale,
                x.stride(0), x.stride(1), taps.stride(0), taps.stride(1), *_dynamic_strides(dynamic),
                0 if padding_mask is None else padding_mask.stride(0), out.stride(0), out.stride(1),
                K=kernel_size, DYNAMIC=dynamic is not None, HAS_POSITIONS=positions is not None,
                HAS_MASK=padding_mask is not None, BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C,
            )  # fmt: skip
        ctx.save_for_backward(x, taps, positions, padding_mask, dynamic)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, taps, positions, padding_mask, dynamic = ctx.saved_tensors
        batch, seq, hidden = x.shape
        kernel_size = taps.shape[-1]
        grad = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        dx = torch.empty_like(x, memory_format=torch.contiguous_format)
        weight_grad = ctx.needs_input_grad[1]
        dynamic_grad = dynamic is not None and ctx.needs_input_grad[4]
        t_blocks = triton.cdiv(seq, _BLOCK_T)
        partials = torch.empty(
            (batch * t_blocks, kernel_size, hidden) if weight_grad else (1,), device=x.device, dtype=torch.float32
        )
        ddynamic = torch.empty_like(dynamic) if dynamic_grad else partials
        if dx.numel():
            _taps_bwd_kernel[(batch, t_blocks, triton.cdiv(hidden, _BLOCK_C))](
                x, taps, x if dynamic is None else dynamic, x if positions is None else positions,
                x if padding_mask is None else padding_mask, grad, dx, partials, ddynamic, seq, hidden, DYNAMIC_HEAD_DIM,
                ctx.scale, x.stride(0), x.stride(1), taps.stride(0), taps.stride(1), *_dynamic_strides(dynamic),
                0 if padding_mask is None else padding_mask.stride(0), grad.stride(0), grad.stride(1), dx.stride(0),
                dx.stride(1),
                K=kernel_size, DYNAMIC=dynamic is not None, HAS_POSITIONS=positions is not None,
                HAS_MASK=padding_mask is not None, WEIGHT_GRAD=weight_grad, DYNAMIC_GRAD=dynamic_grad,
                BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C,
            )  # fmt: skip
        dtaps = partials.sum(0).T.to(taps.dtype) if weight_grad else None
        return dx, dtaps, None, None, ddynamic if dynamic_grad else None, None


def _dynamic_strides(dynamic: torch.Tensor | None) -> tuple[int, int, int]:
    return (0, 0, 0) if dynamic is None else (dynamic.stride(0), dynamic.stride(1), dynamic.stride(2))


def short_convolution(
    hidden_states: torch.Tensor,
    taps: torch.Tensor,
    positions: torch.Tensor | None,
    padding_mask: torch.Tensor | None = None,
    *,
    dynamic: torch.Tensor | None = None,
    scale: float,
) -> torch.Tensor:
    """``(causal_depthwise_conv(x) + x) * scale`` over ``hidden_states [batch, seq, hidden]``, at its dtype. ``taps
    [hidden, K]`` weighs the token ``lag`` back at column ``lag``; ``dynamic [batch, seq, heads, K]`` adds each token's
    per-head taps over 128-wide heads. ``positions [seq]``, each token's position in its document, stops the taps at
    document starts; None reads the row as one document. ``padding_mask [batch, seq]`` zeroes the tokens the taps
    read."""
    return _ShortConvolution.apply(hidden_states, taps, positions, padding_mask, dynamic, scale)
