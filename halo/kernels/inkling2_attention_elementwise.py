"""Inkling 2's attention-side elementwise ops as Triton kernel pairs: the per-head L2 clip of the queries, keys and
relative states (with its learned scale and the log-position scale), and the sigmoid gate on the attention output.
Upstream runs each as a chain of casts and elementwise passes over the ``[batch, seq, heads, head_dim]`` states."""

import torch
import triton
import triton.language as tl

_CLIP_ROWS = 16
_GATE_BLOCK = 1024


# The row and element counts change with every micro-batch and the head count with the layer; specialized, each class
# (1, a multiple of 16, neither) would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_rows", "heads"])
def _l2_clip_fwd_kernel(
    x_ptr, scale_ptr, tau_ptr, out_ptr, n_rows, heads, threshold,
    D: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    ds = tl.arange(0, D)
    row_ok = rows < n_rows
    offsets = rows[:, None] * D + ds[None, :]
    y = tl.load(x_ptr + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    if HAS_SCALE:
        y *= tl.load(scale_ptr + (rows % heads)[:, None] * D + ds[None, :], mask=row_ok[:, None], other=0.0).to(
            tl.float32
        )
    norm = tl.sqrt(tl.sum(y * y, 1))
    y *= tl.minimum(threshold / (norm + 1e-6), 1.0)[:, None]
    out_ty = out_ptr.dtype.element_ty
    if HAS_TAU:
        # Upstream rounds the clipped states to the run dtype before the log-position scale.
        y = y.to(out_ty).to(tl.float32) * tl.load(tau_ptr + rows // heads, mask=row_ok, other=0.0)[:, None]
    tl.store(out_ptr + offsets, y.to(out_ty), mask=row_ok[:, None])


@triton.jit(do_not_specialize=["n_rows", "heads"])
def _l2_clip_bwd_kernel(
    x_ptr, scale_ptr, tau_ptr, grad_ptr, dx_ptr, dscale_ptr, n_rows, heads, threshold,
    D: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_TAU: tl.constexpr, SCALE_GRAD: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    ds = tl.arange(0, D)
    row_ok = rows < n_rows
    offsets = rows[:, None] * D + ds[None, :]
    x = tl.load(x_ptr + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    y = x
    if HAS_SCALE:
        scale = tl.load(scale_ptr + (rows % heads)[:, None] * D + ds[None, :], mask=row_ok[:, None], other=0.0).to(
            tl.float32
        )
        y = x * scale
    g = tl.load(grad_ptr + offsets, mask=row_ok[:, None], other=0.0).to(tl.float32)
    if HAS_TAU:
        g *= tl.load(tau_ptr + rows // heads, mask=row_ok, other=0.0)[:, None]
    norm = tl.sqrt(tl.sum(y * y, 1))
    ratio = threshold / (norm + 1e-6)
    # torch's clamp(max=1) passes its gradient where the ratio is at most 1: the clipped rows and the bound itself.
    live = ratio <= 1.0
    dy = g * tl.minimum(ratio, 1.0)[:, None]
    radial = tl.sum(y * g, 1) * threshold / (tl.maximum(norm, 1e-30) * (norm + 1e-6) * (norm + 1e-6))
    dy -= tl.where(live, radial, 0.0)[:, None] * y
    if HAS_SCALE:
        if SCALE_GRAD:
            tl.store(dscale_ptr + offsets, dy * x, mask=row_ok[:, None])
        dy *= scale
    tl.store(dx_ptr + offsets, dy.to(dx_ptr.dtype.element_ty), mask=row_ok[:, None])


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, tau, threshold):
        heads, head_dim = x.shape[-2], x.shape[-1]
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n_rows = x_c.numel() // head_dim
        tau_c = None if tau is None else tau.to(torch.float32).contiguous()
        if n_rows:
            _l2_clip_fwd_kernel[(triton.cdiv(n_rows, _CLIP_ROWS),)](
                x_c, x_c if scale is None else scale, x_c if tau_c is None else tau_c, out, n_rows, heads, threshold,
                D=head_dim, HAS_SCALE=scale is not None, HAS_TAU=tau_c is not None, ROWS=_CLIP_ROWS,
            )  # fmt: skip
        ctx.save_for_backward(x_c, scale, tau_c)
        ctx.threshold = threshold
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, scale, tau_c = ctx.saved_tensors
        heads, head_dim = x_c.shape[-2], x_c.shape[-1]
        n_rows = x_c.numel() // head_dim
        dx = torch.empty_like(x_c)
        scale_grad = scale is not None and ctx.needs_input_grad[1]
        dscale_rows = torch.empty((n_rows, head_dim) if scale_grad else (1,), device=x_c.device, dtype=torch.float32)
        if n_rows:
            _l2_clip_bwd_kernel[(triton.cdiv(n_rows, _CLIP_ROWS),)](
                x_c, x_c if scale is None else scale, x_c if tau_c is None else tau_c, grad_out.contiguous(), dx,
                dscale_rows, n_rows, heads, ctx.threshold,
                D=head_dim, HAS_SCALE=scale is not None, HAS_TAU=tau_c is not None, SCALE_GRAD=scale_grad,
                ROWS=_CLIP_ROWS,
            )  # fmt: skip
        dscale = dscale_rows.view(-1, heads, head_dim).sum(0).to(scale.dtype) if scale_grad else None
        return dx, dscale, None, None


def l2_clip(
    x: torch.Tensor, threshold: float, scale: torch.Tensor | None = None, tau: torch.Tensor | None = None
) -> torch.Tensor:
    """Each head vector of ``x [..., heads, head_dim]``, times ``scale [heads, head_dim]`` when given, scaled down to
    norm ``threshold`` where longer (in fp32, ``1e-6`` beside the norm), then, when given, rounded to ``x``'s dtype
    and times ``tau [...]``, one factor per leading position. Returned at ``x``'s dtype."""
    return _L2Clip.apply(x, scale, tau, threshold)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_fwd_kernel(x_ptr, gate_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offsets < n
    x = tl.load(x_ptr + offsets, mask=ok, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + offsets, mask=ok, other=0.0).to(tl.float32))
    tl.store(out_ptr + offsets, (x * gate).to(out_ptr.dtype.element_ty), mask=ok)


@triton.jit(do_not_specialize=["n"])
def _sigmoid_gate_bwd_kernel(x_ptr, gate_ptr, grad_ptr, dx_ptr, dgate_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = offsets < n
    x = tl.load(x_ptr + offsets, mask=ok, other=0.0).to(tl.float32)
    gate = tl.sigmoid(tl.load(gate_ptr + offsets, mask=ok, other=0.0).to(tl.float32))
    g = tl.load(grad_ptr + offsets, mask=ok, other=0.0).to(tl.float32)
    tl.store(dx_ptr + offsets, (g * gate).to(dx_ptr.dtype.element_ty), mask=ok)
    tl.store(dgate_ptr + offsets, (g * x * gate * (1.0 - gate)).to(dgate_ptr.dtype.element_ty), mask=ok)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        x_c, gate_c = x.contiguous(), gate.contiguous()
        out = torch.empty_like(x_c)
        if x_c.numel():
            _sigmoid_gate_fwd_kernel[(triton.cdiv(x_c.numel(), _GATE_BLOCK),)](
                x_c, gate_c, out, x_c.numel(), BLOCK=_GATE_BLOCK
            )
        ctx.save_for_backward(x_c, gate_c)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x_c, gate_c = ctx.saved_tensors
        dx, dgate = torch.empty_like(x_c), torch.empty_like(gate_c)
        if x_c.numel():
            _sigmoid_gate_bwd_kernel[(triton.cdiv(x_c.numel(), _GATE_BLOCK),)](
                x_c, gate_c, grad_out.contiguous(), dx, dgate, x_c.numel(), BLOCK=_GATE_BLOCK
            )
        return dx, dgate


def sigmoid_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(x * sigmoid(gate))`` in fp32, at ``x``'s dtype; ``gate`` the same shape at its own dtype."""
    return _SigmoidGate.apply(x, gate)
