"""``x * rsqrt(mean(x²) + eps) * (offset + w)`` over the last axis in fp32, rounded once to ``x``'s dtype, as one
Triton kernel pair: Gemma-style centered norms (``offset`` 1) and plain or weightless ones (``offset`` 0). The eager
form casts to fp32, squares, averages, scales, multiplies and casts back, each a pass over the states, and its
backward as many again."""

import torch
import triton
import triton.language as tl

# Elements per program: a whole row each for wide rows, several narrow (per-head) rows together.
_TILE = 8192


def _launch(n_rows: int, n_cols: int) -> tuple[tuple[int], dict]:
    block = triton.next_power_of_2(n_cols)
    rows = max(1, _TILE // block)
    return (triton.cdiv(n_rows, rows),), {"BLOCK": block, "ROWS": rows, "num_warps": 8 if block >= 4096 else 4}


# The row count changes with every micro-batch; specialized, each class would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, n_rows, n_cols, eps, offset,
    HAS_WEIGHT: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    row_ok, col_ok = rows < n_rows, cols < n_cols
    tile = row_ok[:, None] & col_ok[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=tile, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, 1) / n_cols + eps)
    y = x * rstd[:, None]
    if HAS_WEIGHT:
        y *= (tl.load(w_ptr + cols, mask=col_ok, other=0.0).to(tl.float32) + offset)[None, :]
    tl.store(y_ptr + offsets, y.to(y_ptr.dtype.element_ty), mask=tile)
    tl.store(rstd_ptr + rows, rstd, mask=row_ok)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    x_ptr, w_ptr, rstd_ptr, dy_ptr, dx_ptr, n_rows, n_cols, offset,
    HAS_WEIGHT: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    row_ok, col_ok = rows < n_rows, cols < n_cols
    tile = row_ok[:, None] & col_ok[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]
    rstd = tl.load(rstd_ptr + rows, mask=row_ok, other=0.0)
    x_hat = tl.load(x_ptr + offsets, mask=tile, other=0.0).to(tl.float32) * rstd[:, None]
    g = tl.load(dy_ptr + offsets, mask=tile, other=0.0).to(tl.float32)
    if HAS_WEIGHT:
        g *= (tl.load(w_ptr + cols, mask=col_ok, other=0.0).to(tl.float32) + offset)[None, :]
    dx = rstd[:, None] * (g - x_hat * (tl.sum(g * x_hat, 1) / n_cols)[:, None])
    tl.store(dx_ptr + offsets, dx.to(dx_ptr.dtype.element_ty), mask=tile)


class _OffsetRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, offset):
        n_cols = x.shape[-1]
        rows = x.contiguous().view(-1, n_cols)
        y = torch.empty_like(rows)
        rstd = torch.empty(rows.shape[0], device=x.device, dtype=torch.float32)
        if rows.numel():
            grid, tile = _launch(rows.shape[0], n_cols)
            _fwd_kernel[grid](
                rows, rows if weight is None else weight, y, rstd, rows.shape[0], n_cols, eps, offset,
                HAS_WEIGHT=weight is not None, **tile,
            )  # fmt: skip
        ctx.save_for_backward(rows, weight, rstd)
        ctx.offset = offset
        return y.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        rows, weight, rstd = ctx.saved_tensors
        n_cols = rows.shape[1]
        dy_rows = dy.contiguous().view(-1, n_cols)
        dx = torch.empty_like(rows)
        if rows.numel():
            grid, tile = _launch(rows.shape[0], n_cols)
            _bwd_kernel[grid](
                rows, rows if weight is None else weight, rstd, dy_rows, dx, rows.shape[0], n_cols, ctx.offset,
                HAS_WEIGHT=weight is not None, **tile,
            )  # fmt: skip
        dweight = None
        if weight is not None and ctx.needs_input_grad[1]:
            # shortcut: an eager reduction over [rows, n_cols] fp32 temporaries; a trainable norm weight (full fine-tune)
            # pays it, the LoRA rows freeze the weight. Fold it into the kernel if a full fine-tune row needs the time.
            dweight = (dy_rows.float() * rows.float() * rstd[:, None]).sum(0).to(weight.dtype)
        return dx.view(dy.shape), dweight, None, None


def offset_rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float) -> torch.Tensor:
    """``x * rsqrt(mean(x²) + eps) * (offset + weight)`` over the last axis, computed in fp32 and returned in ``x``'s
    dtype; no weight skips the scale."""
    return _OffsetRMSNorm.apply(x, weight, eps, offset)
