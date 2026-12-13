"""Fused GLU with an fp8 epilogue: one launch produces the bf16 output the autograd tape and eager consumers keep,
plus the rowwise e4m3 activation and per-row scale a following ``torch._scaled_mm`` consumes, so the down projection
skips its own quant pass. The fp8 pair is bitwise with ``_rowwise_fp8`` over the bf16 output: the kernel quantizes
the bf16-rounded value, not the fp32 intermediate."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.fused_glu import (
    GluCombine,
    _as_rows,
    _clamped_glu_terms,
    _FusedPackedGLU,
    _gelu_tanh_terms,
    _glu_backward,
    _halves,
    _softcapped_glu_terms,
    fused_glu_enabled,
)

E4M3_MAX = 448.0
_BLOCK_W = 1024
_WARPS = 8


# ``n_rows`` changes every step; specialized, each class of it (1, a multiple of 16, neither) would compile
# its own binary, an unseen one between an EP dispatch and its combine.
@triton.jit(do_not_specialize=["n_rows"])
def _glu_fp8_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    fp8_ptr,
    scale_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    fp8_max,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    # The rowwise amax needs the whole row: one program per row, the width looped twice — once to find the scale,
    # once to emit the bf16 output, the quantized value and the scale.
    amax = tl.zeros((), dtype=tl.float32)
    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = cols < width
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == 0:
            act = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            act = activated * up
        elif ACTIVATION == 3:
            capped_gate, s, capped_up, _, _ = _softcapped_glu_terms(gate, up, alpha, limit)
            act = capped_gate * s * capped_up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            act = activated * up_g
        rounded = act.to(out_ptr.dtype.element_ty)
        amax = tl.maximum(amax, tl.max(tl.abs(rounded.to(tl.float32)), 0))
    amax = tl.maximum(amax, 1e-12)
    scale = amax / fp8_max
    tl.store(scale_ptr + row, scale)
    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = cols < width
        gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == 0:
            act = gate * tl.sigmoid(gate) * up
        elif ACTIVATION == 1:
            activated, _ = _gelu_tanh_terms(gate)
            act = activated * up
        elif ACTIVATION == 3:
            capped_gate, s, capped_up, _, _ = _softcapped_glu_terms(gate, up, alpha, limit)
            act = capped_gate * s * capped_up
        else:
            activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
            act = activated * up_g
        rounded = act.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * width + cols, rounded, mask=mask)
        tl.store(fp8_ptr + row * width + cols, (rounded.to(tl.float32) / scale).to(fp8_ptr.dtype.element_ty), mask=mask)


def _glu_fp8_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine):
    """``(out bf16, out fp8 [rows, width], scale [rows, 1])``."""
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    fp8 = torch.empty((n_rows, width), device=gate.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n_rows, 1), device=gate.device, dtype=torch.float32)
    if n_rows:
        _glu_fp8_fwd_kernel[(n_rows,)](
            gate,
            up,
            out,
            fp8,
            scale,
            n_rows,
            width,
            gate.stride(0),
            up.stride(0),
            combine.alpha,
            combine.limit,
            E4M3_MAX,
            ACTIVATION=combine.activation,
            CLAMP_ACTIVATED=combine.clamp_activated,
            UP_PLUS_ONE=combine.up_plus_one,
            BLOCK_W=_BLOCK_W,
            num_warps=_WARPS,
        )
    return out, fp8, scale


class _FusedPackedGLUFp8(torch.autograd.Function):
    """``_FusedPackedGLU`` over a ``[..., gate | up]`` fused output whose forward also emits the quantized pair."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine):
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out, fp8, scale = _glu_fp8_forward(*_halves(rows2d, False), combine)
        half = (*shape[:-1], shape[-1] // 2)
        return out.view(half), fp8.view(half), scale.view(*shape[:-1], 1)

    @staticmethod
    def backward(ctx, grad_out, grad_fp8, grad_scale):
        (rows2d,) = ctx.saved_tensors
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(*_halves(rows2d, False), grad_out, *_halves(grad, False), ctx.combine, 1)
        return grad.view(ctx.shape), None


def glu_fp8_packed(gate_up: torch.Tensor, combine: GluCombine):
    """``(out, out_fp8, scale)`` for a packed ``[gate | up]`` input on CUDA; the plain packed GLU plus an eager
    quant elsewhere."""
    if gate_up.is_cuda and fused_glu_enabled():
        return _FusedPackedGLUFp8.apply(gate_up, combine)
    out = _FusedPackedGLU.apply(gate_up, combine, False)
    from halo.kernels.lowp.scaled_mm import _rowwise_fp8

    fp8, scale = _rowwise_fp8(out)
    return out, fp8, scale


@triton.jit(do_not_specialize=["n_rows"])
def _glu_fp8_b128_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    fp8_ptr,
    scale_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    stride_scale,
    alpha,
    limit,
    fp8_max,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    # Single-load 1x128 blockwise quant + GLU epilogue for width <= 2048 (e.g. width=1152 -> 9 blocks of 128).
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
    if ACTIVATION == 0:
        act = gate * tl.sigmoid(gate) * up
    elif ACTIVATION == 1:
        activated, _ = _gelu_tanh_terms(gate)
        act = activated * up
    elif ACTIVATION == 3:
        capped_gate, s, capped_up, _, _ = _softcapped_glu_terms(gate, up, alpha, limit)
        act = capped_gate * s * capped_up
    else:
        activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
        act = activated * up_g
    rounded = act.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * width + cols, rounded, mask=mask)
    rounded_f = tl.where(mask, rounded.to(tl.float32), 0.0)
    # Reshape to [BLOCK_W // 128, 128] to quantize every 128-element contraction block!
    N_BLKS: tl.constexpr = BLOCK_W // 128
    blocks = tl.reshape(rounded_f, (N_BLKS, 128))
    amax = tl.maximum(tl.max(tl.abs(blocks), axis=1), 1e-12)
    scales = amax / fp8_max
    blk_idx = tl.arange(0, N_BLKS)
    blk_ok = (blk_idx * 128) < width
    tl.store(scale_ptr + row * stride_scale + blk_idx, scales, mask=blk_ok)
    q_blocks = (blocks / scales[:, None]).to(fp8_ptr.dtype.element_ty)
    tl.store(fp8_ptr + row * width + cols, tl.reshape(q_blocks, (BLOCK_W,)), mask=mask)


def _glu_fp8_b128_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine):
    n_rows, width = gate.shape
    assert width % 128 == 0 and width <= 2048
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    fp8 = torch.empty((n_rows, width), device=gate.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n_rows, width // 128), device=gate.device, dtype=torch.float32)
    if n_rows:
        _glu_fp8_b128_fwd_kernel[(n_rows,)](
            gate,
            up,
            out,
            fp8,
            scale,
            n_rows,
            width,
            gate.stride(0),
            up.stride(0),
            scale.stride(0),
            combine.alpha,
            combine.limit,
            E4M3_MAX,
            ACTIVATION=combine.activation,
            CLAMP_ACTIVATED=combine.clamp_activated,
            UP_PLUS_ONE=combine.up_plus_one,
            BLOCK_W=triton.next_power_of_2(width),
            num_warps=4,
        )
    return out, fp8, scale


class _FusedPackedGLUFp8B128(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine):
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out, fp8, scale = _glu_fp8_b128_forward(*_halves(rows2d, False), combine)
        half = (*shape[:-1], shape[-1] // 2)
        return out.view(half), fp8.view(half), scale.view(*shape[:-1], scale.shape[-1])

    @staticmethod
    def backward(ctx, grad_out, grad_fp8, grad_scale):
        (rows2d,) = ctx.saved_tensors
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(*_halves(rows2d, False), grad_out, *_halves(grad, False), ctx.combine, 1)
        return grad.view(ctx.shape), None


def glu_fp8_b128_packed(gate_up: torch.Tensor, combine: GluCombine):
    if gate_up.is_cuda and fused_glu_enabled() and (gate_up.shape[-1] // 2) % 128 == 0 and (gate_up.shape[-1] // 2) <= 2048:
        return _FusedPackedGLUFp8B128.apply(gate_up, combine)
    return glu_fp8_packed(gate_up, combine)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_fp8_rowwise_1pass_fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    fp8_ptr,
    scale_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    alpha,
    limit,
    fp8_max,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    gate = tl.load(gate_ptr + row * stride_gate + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(up_ptr + row * stride_up + cols, mask=mask, other=0.0).to(tl.float32)
    if ACTIVATION == 0:
        act = gate * tl.sigmoid(gate) * up
    elif ACTIVATION == 1:
        activated, _ = _gelu_tanh_terms(gate)
        act = activated * up
    elif ACTIVATION == 3:
        capped_gate, s, capped_up, _, _ = _softcapped_glu_terms(gate, up, alpha, limit)
        act = capped_gate * s * capped_up
    else:
        activated, up_g, _, _, _ = _clamped_glu_terms(gate, up, alpha, limit, CLAMP_ACTIVATED, UP_PLUS_ONE)
        act = activated * up_g
    rounded = act.to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * width + cols, rounded, mask=mask)
    rounded_f = tl.where(mask, rounded.to(tl.float32), 0.0)
    amax = tl.maximum(tl.max(tl.abs(rounded_f), axis=0), 1e-12)
    scale = amax / fp8_max
    tl.store(scale_ptr + row, scale)
    tl.store(fp8_ptr + row * width + cols, (rounded_f / scale).to(fp8_ptr.dtype.element_ty), mask=mask)


def _glu_fp8_rowwise_1pass_forward(gate: torch.Tensor, up: torch.Tensor, combine: GluCombine):
    n_rows, width = gate.shape
    out = torch.empty((n_rows, width), device=gate.device, dtype=gate.dtype)
    fp8 = torch.empty((n_rows, width), device=gate.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((n_rows, 1), device=gate.device, dtype=torch.float32)
    if n_rows:
        _glu_fp8_rowwise_1pass_fwd_kernel[(n_rows,)](
            gate, up, out, fp8, scale, n_rows, width, gate.stride(0), up.stride(0),
            combine.alpha, combine.limit, E4M3_MAX,
            ACTIVATION=combine.activation, CLAMP_ACTIVATED=combine.clamp_activated,
            UP_PLUS_ONE=combine.up_plus_one, BLOCK_W=triton.next_power_of_2(width), num_warps=4,
        )
    return out, fp8, scale


class _FusedPackedGLUFp8Row1Pass(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, combine: GluCombine):
        shape = gate_up.shape
        rows2d = _as_rows(gate_up)
        ctx.save_for_backward(rows2d)
        ctx.combine, ctx.shape = combine, shape
        out, fp8, scale = _glu_fp8_rowwise_1pass_forward(*_halves(rows2d, False), combine)
        half = (*shape[:-1], shape[-1] // 2)
        return out.view(half), fp8.view(half), scale.view(*shape[:-1], 1)

    @staticmethod
    def backward(ctx, grad_out, grad_fp8, grad_scale):
        (rows2d,) = ctx.saved_tensors
        grad = torch.empty(rows2d.shape, device=rows2d.device, dtype=rows2d.dtype)
        _glu_backward(*_halves(rows2d, False), grad_out, *_halves(grad, False), ctx.combine, 1)
        return grad.view(ctx.shape), None


def glu_fp8_rowwise_packed(gate_up: torch.Tensor, combine: GluCombine):
    if gate_up.is_cuda and fused_glu_enabled() and (gate_up.shape[-1] // 2) <= 2048:
        return _FusedPackedGLUFp8Row1Pass.apply(gate_up, combine)
    return glu_fp8_packed(gate_up, combine)
