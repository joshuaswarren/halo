"""Inkling 2's block attention residual as one Triton kernel pair. Per position the block states and the partial block
state are RMS-normalized without a weight, each query scores them, a softmax over the blocks weights them, and the
weighted sum is the output: upstream's cat, cast, norm, two matmuls and softmax, each a pass over a
``[..., blocks, hidden]`` fp32 copy. Here the forward reads the states twice and writes the outputs once; the backward
reads the states and the output gradient twice and writes the state gradients once."""

import torch
import triton
import triton.language as tl

# Swept on an RTX PRO 6000 at Inkling-2-Mini's width and 8k positions (HF job 6b121026eac0109646acf3c8): a 512-wide
# hidden tile on two warps, and eight state rows, which Mini's at most five states fit. Inkling-2-Small's final residual
# reads eight finished blocks and the partial one, which take the 16-row tile. Four queries is the message residual's.
_BLOCK_JS, _BLOCK_Q = (8, 16), 4
_BLOCK_H, _WARPS = 512, 2


def _state_tile(n_blocks: int) -> int:
    return next(tile for tile in _BLOCK_JS if n_blocks + 1 <= tile)


@triton.jit
def _load_states(blocks_ptr, partial_ptr, p, js, hs, n_blocks, stride_bp, stride_bj, stride_pp, h_ok):
    """``[BLOCK_J, BLOCK_H]`` fp32: block ``j`` for ``j < n_blocks``, the partial state at ``j == n_blocks``, zero past."""
    blocks = tl.load(
        blocks_ptr + p * stride_bp + js[:, None].to(tl.int64) * stride_bj + hs[None, :],
        mask=(js < n_blocks)[:, None] & h_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.load(
        partial_ptr + p * stride_pp + hs[None, :] + js[:, None] * 0,
        mask=(js == n_blocks)[:, None] & h_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    return blocks + partial


# Specialized, a count of 0, 1 or a multiple of 16 would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_blocks", "n_queries"])
def _block_residual_fwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, out_ptr, rstd_ptr, weight_ptr,
    n_blocks, n_queries, eps, scale,
    stride_bp, stride_bj, stride_pp, stride_qq, stride_op, stride_oq,
    HIDDEN: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    p = tl.program_id(0).to(tl.int64)
    js = tl.arange(0, BLOCK_J)
    qs = tl.arange(0, BLOCK_Q)
    j_ok = js <= n_blocks
    q_ok = qs < n_queries
    # One pass over the hidden axis: each state's sum of squares and its raw dot with each query.
    sumsq = tl.zeros((BLOCK_J,), tl.float32)
    dots = tl.zeros((BLOCK_J, BLOCK_Q), tl.float32)
    for h0 in range(0, HIDDEN, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        h_ok = hs < HIDDEN
        x = _load_states(blocks_ptr, partial_ptr, p, js, hs, n_blocks, stride_bp, stride_bj, stride_pp, h_ok)
        q = tl.load(
            query_ptr + qs[:, None] * stride_qq + hs[None, :], mask=q_ok[:, None] & h_ok[None, :], other=0.0
        ).to(tl.float32)
        sumsq += tl.sum(x * x, 1)
        dots += tl.sum(x[:, None, :] * q[None, :, :], 2)
    rstd = 1.0 / tl.sqrt(sumsq / HIDDEN + eps)
    logits = tl.where(j_ok[:, None], dots * rstd[:, None] * scale, float("-inf"))
    shifted = tl.exp(logits - tl.max(logits, 0)[None, :])
    weights = shifted / tl.sum(shifted, 0)[None, :]
    tl.store(rstd_ptr + p * BLOCK_J + js, rstd)
    tl.store(weight_ptr + p * BLOCK_J * BLOCK_Q + js[:, None] * BLOCK_Q + qs[None, :], weights)
    coef = weights * rstd[:, None]
    for h0 in range(0, HIDDEN, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        h_ok = hs < HIDDEN
        x = _load_states(blocks_ptr, partial_ptr, p, js, hs, n_blocks, stride_bp, stride_bj, stride_pp, h_ok)
        out = tl.sum(coef[:, :, None] * x[:, None, :], 0)
        tl.store(
            out_ptr + p * stride_op + qs[:, None] * stride_oq + hs[None, :], out, mask=q_ok[:, None] & h_ok[None, :]
        )


@triton.jit(do_not_specialize=["n_blocks", "n_queries"])
def _block_residual_bwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, grad_ptr, rstd_ptr, weight_ptr, dblocks_ptr, dpartial_ptr, dlogit_ptr,
    n_blocks, n_queries, scale,
    stride_bp, stride_bj, stride_pp, stride_qq, stride_gp, stride_gq, stride_dbp, stride_dbj, stride_dpp,
    HIDDEN: tl.constexpr, BLOCK_J: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
    p = tl.program_id(0).to(tl.int64)
    js = tl.arange(0, BLOCK_J)
    qs = tl.arange(0, BLOCK_Q)
    q_ok = qs < n_queries
    rstd = tl.load(rstd_ptr + p * BLOCK_J + js)
    weights = tl.load(weight_ptr + p * BLOCK_J * BLOCK_Q + js[:, None] * BLOCK_Q + qs[None, :])
    # Pass 1: each output gradient's and each query's dot with each raw state.
    grad_dots = tl.zeros((BLOCK_J, BLOCK_Q), tl.float32)
    query_dots = tl.zeros((BLOCK_J, BLOCK_Q), tl.float32)
    for h0 in range(0, HIDDEN, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        h_ok = hs < HIDDEN
        x = _load_states(blocks_ptr, partial_ptr, p, js, hs, n_blocks, stride_bp, stride_bj, stride_pp, h_ok)
        g = tl.load(
            grad_ptr + p * stride_gp + qs[:, None] * stride_gq + hs[None, :],
            mask=q_ok[:, None] & h_ok[None, :],
            other=0.0,
        )
        q = tl.load(
            query_ptr + qs[:, None] * stride_qq + hs[None, :], mask=q_ok[:, None] & h_ok[None, :], other=0.0
        ).to(tl.float32)
        grad_dots += tl.sum(x[:, None, :] * g[None, :, :], 2)
        query_dots += tl.sum(x[:, None, :] * q[None, :, :], 2)
    # d(weight) = g . n_j; softmax over the blocks; the normalized state's gradient dotted with itself.
    dweights = grad_dots * rstd[:, None]
    dlogits = weights * (dweights - tl.sum(weights * dweights, 0)[None, :])
    logits = query_dots * rstd[:, None] * scale
    self_dot = tl.sum(weights * dweights + dlogits * logits, 1)
    tl.store(dlogit_ptr + p * BLOCK_J * BLOCK_Q + js[:, None] * BLOCK_Q + qs[None, :], dlogits * scale * rstd[:, None])
    # Pass 2: dn_j = sum_q w_jq g_q + dl_jq scale q_q; dx_j = rstd_j (dn_j - n_j (dn_j . n_j) / H).
    for h0 in range(0, HIDDEN, BLOCK_H):
        hs = h0 + tl.arange(0, BLOCK_H)
        h_ok = hs < HIDDEN
        x = _load_states(blocks_ptr, partial_ptr, p, js, hs, n_blocks, stride_bp, stride_bj, stride_pp, h_ok)
        g = tl.load(
            grad_ptr + p * stride_gp + qs[:, None] * stride_gq + hs[None, :],
            mask=q_ok[:, None] & h_ok[None, :],
            other=0.0,
        )
        q = tl.load(
            query_ptr + qs[:, None] * stride_qq + hs[None, :], mask=q_ok[:, None] & h_ok[None, :], other=0.0
        ).to(tl.float32)
        dnorm = tl.sum(weights[:, :, None] * g[None, :, :] + (dlogits * scale)[:, :, None] * q[None, :, :], 1)
        dx = rstd[:, None] * (dnorm - x * (rstd * self_dot / HIDDEN)[:, None])
        tl.store(
            dblocks_ptr + p * stride_dbp + js[:, None].to(tl.int64) * stride_dbj + hs[None, :],
            dx.to(dblocks_ptr.dtype.element_ty),
            mask=(js < n_blocks)[:, None] & h_ok[None, :],
        )
        tl.store(
            dpartial_ptr + p * stride_dpp + hs[None, :] + js[:, None] * 0,
            dx.to(dpartial_ptr.dtype.element_ty),
            mask=(js == n_blocks)[:, None] & h_ok[None, :],
        )


def _rows(t: torch.Tensor, positions: int, trailing: int) -> torch.Tensor:
    """``t`` as ``positions`` rows over its leading axes (explicit, as a zero-block stack has no inferable count), its
    hidden axis contiguous."""
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(positions, *t.shape[t.dim() - trailing :])


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, eps):
        lead, hidden = partial.shape[:-1], partial.shape[-1]
        n_blocks, n_queries = block_states.shape[-2], queries.shape[0]
        if n_blocks + 1 > _BLOCK_JS[-1] or n_queries > _BLOCK_Q:
            raise ValueError(
                f"the fused block attention residual takes up to {_BLOCK_JS[-1] - 1} blocks and {_BLOCK_Q} queries, "
                f"not {n_blocks} and {n_queries}"
            )
        block_j = _state_tile(n_blocks)
        positions = partial.numel() // hidden
        blocks2d, partial2d = _rows(block_states, positions, 2), _rows(partial, positions, 1)
        queries2d = queries.contiguous()
        out = torch.empty((positions, n_queries, hidden), device=partial.device, dtype=torch.float32)
        rstd = torch.empty((positions, block_j), device=partial.device, dtype=torch.float32)
        weights = torch.empty((positions, block_j, _BLOCK_Q), device=partial.device, dtype=torch.float32)
        scale = hidden**-0.5
        if positions:
            _block_residual_fwd_kernel[(positions,)](
                blocks2d, partial2d, queries2d, out, rstd, weights,
                n_blocks, n_queries, eps, scale,
                blocks2d.stride(0), blocks2d.stride(1), partial2d.stride(0), queries2d.stride(0),
                out.stride(0), out.stride(1),
                HIDDEN=hidden, BLOCK_J=block_j, BLOCK_Q=_BLOCK_Q, BLOCK_H=_BLOCK_H, num_warps=_WARPS,
            )  # fmt: skip
        ctx.save_for_backward(blocks2d, partial2d, queries2d, rstd, weights)
        ctx.shapes = (block_states.shape, partial.shape, queries.dtype)
        ctx.scale = scale
        return out.view(*lead, n_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out):
        blocks2d, partial2d, queries2d, rstd, weights = ctx.saved_tensors
        block_shape, partial_shape, query_dtype = ctx.shapes
        positions, n_blocks, hidden = blocks2d.shape[0], blocks2d.shape[1], partial2d.shape[-1]
        n_queries = queries2d.shape[0]
        grad2d = grad_out.contiguous().view(positions, n_queries, hidden)
        dblocks = torch.empty_like(blocks2d, memory_format=torch.contiguous_format)
        dpartial = torch.empty_like(partial2d, memory_format=torch.contiguous_format)
        block_j = rstd.shape[1]
        dlogits = torch.empty((positions, block_j, _BLOCK_Q), device=grad_out.device, dtype=torch.float32)
        if positions:
            _block_residual_bwd_kernel[(positions,)](
                blocks2d, partial2d, queries2d, grad2d, rstd, weights, dblocks, dpartial, dlogits,
                n_blocks, n_queries, ctx.scale,
                blocks2d.stride(0), blocks2d.stride(1), partial2d.stride(0), queries2d.stride(0),
                grad2d.stride(0), grad2d.stride(1), dblocks.stride(0), dblocks.stride(1), dpartial.stride(0),
                HIDDEN=hidden, BLOCK_J=block_j, BLOCK_Q=_BLOCK_Q, BLOCK_H=_BLOCK_H, num_warps=_WARPS,
            )  # fmt: skip
        dqueries = None
        if ctx.needs_input_grad[2]:
            # sum over positions and states of dlogit * scale * rstd * x, the states' raw rows.
            coef = dlogits[:, :, :n_queries]
            dqueries = coef[:, :n_blocks].reshape(-1, n_queries).T @ blocks2d.reshape(-1, hidden).float()
            dqueries += coef[:, n_blocks].T @ partial2d.float()
            dqueries = dqueries.to(query_dtype)
        return dblocks.view(block_shape), dpartial.view(partial_shape), dqueries, None


def block_attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32: for each query, the softmax-weighted sum over ``block_states [..., blocks,
    hidden]`` and ``partial [..., hidden]`` of their weightless RMS norms (``eps``), weighted by each norm's dot with
    the query ``queries [queries, hidden]`` over ``sqrt(hidden)``."""
    return _BlockAttentionResidual.apply(block_states, partial, queries, eps)
