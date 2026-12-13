"""Grouped GEMM as two Triton kernels, for the GPUs torch's ``F.grouped_mm`` has no fused kernel for. On compute
capability 12.x (RTX PRO 6000, RTX 50-series) torch falls back to one cuBLAS GEMM per group, most with a split-K reduce
after it, which leaves an MoE layer launch-bound. Both kernels read the group ends ``offs`` on the device, so neither
syncs the host, and each group's rows are tiled without padding."""

import torch
import triton
import triton.language as tl

# Swept on an RTX PRO 6000 at Inkling-2-Mini's expert shapes (HF jobs 6b11e6639a452457e18639ef and
# 6b1223719a452457e18689b6).
# At 64 rows per expert on average the narrow tile runs 1.8x to 3.1x torch's per-group loop per projection. At 512 the
# wide one runs the four projections in 7.5 ms against the loop's 10.1, launched column tiles first: the column tiles
# of one row tile run together and read its rows from L2, where row tiles first read every row block from memory once
# per column tile. (row tile, column tile, depth tile, stages), all on four warps.
_ROW_TILE, _COL_TILE, _K_TILE, _STAGES = 64, 64, 64, 4
# Stages 4 -> 3 measured 2-3% faster on both projections at 512 rows/expert, flat at the narrow tile (HF job
# 6b139b90dccc34da945109ae, 21-config sweep on the same card and shapes).
_MID_WIDE = (64, 128, 64, 3, 4)
_WIDE = (128, 128, 64, 3, 8)
_WARPS = 4


@triton.jit
def _rows_by_group_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    offs_ptr,
    n_cols,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_om,
    stride_on,
    DEPTH: tl.constexpr,
    N_GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``out[rows of g] = a[rows of g] @ b[g]``. Program ``(n, m)`` takes column tile ``n`` and row tile ``m`` of the
    groups' row tiles laid end to end; programs past the last tile exit. Each program builds that tile list from the
    group ends itself, so the caller launches nothing before it."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    gs = tl.arange(0, BLOCK_G)
    g_ok = gs < N_GROUPS
    ends = tl.load(offs_ptr + gs, mask=g_ok, other=0).to(tl.int32)
    starts = tl.load(offs_ptr + gs - 1, mask=g_ok & (gs > 0), other=0).to(tl.int32)
    tile_end = tl.cumsum((ends - starts + BLOCK_M - 1) // BLOCK_M, 0)
    if pid_m >= tl.max(tile_end, 0):
        return
    # The tile's group is the first whose tiles end past it; an empty group adds no tile.
    group = tl.sum((tile_end <= pid_m).to(tl.int32), 0)
    first_tile = tl.sum(tl.where(gs == group - 1, tile_end, 0), 0)
    group_start = tl.sum(tl.where(gs == group, starts, 0), 0)
    group_end = tl.sum(tl.where(gs == group, ends, 0), 0)

    rows = group_start + (pid_m - first_tile) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    row_ok = rows < group_end
    col_ok = cols < n_cols
    a_ptrs = a_ptr + rows[:, None].to(tl.int64) * stride_am + ks[None, :] * stride_ak
    b_ptrs = b_ptr + group.to(tl.int64) * stride_be + ks[:, None] * stride_bk + cols[None, :] * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in tl.range(0, DEPTH, BLOCK_K):
        k_ok = (k + ks) < DEPTH
        a = tl.load(a_ptrs, mask=row_ok[:, None] & k_ok[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_ok[:, None] & col_ok[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    out_ptrs = out_ptr + rows[:, None].to(tl.int64) * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])


@triton.jit
def _weight_grad_kernel(
    a_ptr,
    g_ptr,
    out_ptr,
    offs_ptr,
    n_left,
    n_right,
    stride_am,
    stride_ak,
    stride_gm,
    stride_gn,
    stride_oe,
    stride_ok,
    stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``out[g] = a[rows of g].T @ grad[rows of g]``: program ``(g, k, n)`` sums its group's rows in order, so the
    result is deterministic, and an empty group writes zeros."""
    group = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)
    group_start = tl.where(group > 0, tl.load(offs_ptr + group - 1, mask=group > 0, other=0), 0)
    group_end = tl.load(offs_ptr + group)
    ks = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    ms = tl.arange(0, BLOCK_M)
    k_ok = ks < n_left
    col_ok = cols < n_right
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    # A data-dependent trip count: a while loop, as Triton's interpreter cannot index a runtime range bound.
    m = group_start
    while m < group_end:
        rows = m + ms
        row_ok = rows < group_end
        a = tl.load(
            a_ptr + rows[None, :].to(tl.int64) * stride_am + ks[:, None] * stride_ak,
            mask=k_ok[:, None] & row_ok[None, :],
            other=0.0,
        )
        g = tl.load(
            g_ptr + rows[:, None].to(tl.int64) * stride_gm + cols[None, :] * stride_gn,
            mask=row_ok[:, None] & col_ok[None, :],
            other=0.0,
        )
        acc = tl.dot(a, g, acc)
        m += BLOCK_M
    out_ptrs = out_ptr + group.to(tl.int64) * stride_oe + ks[:, None] * stride_ok + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=k_ok[:, None] & col_ok[None, :])


def grouped_mm_rows(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor, *, wide: bool) -> torch.Tensor:
    """``F.grouped_mm(mat_a [M, K], mat_b [G, K, N], offs=offs)``: ``offs`` the int32 group ends; rows past the last
    end are left unwritten, as torch leaves them. ``wide`` takes the 128x128 tile, for many rows per group."""
    n_rows, depth = mat_a.shape
    n_groups, _, n_cols = mat_b.shape
    out = torch.empty((n_rows, n_cols), device=mat_a.device, dtype=mat_a.dtype)
    if n_rows == 0 or n_cols == 0:
        return out
    if not wide:
        row_tile, col_tile, k_tile, stages, warps = _ROW_TILE, _COL_TILE, _K_TILE, _STAGES, _WARPS
    elif n_rows <= 384 * max(1, n_groups):
        row_tile, col_tile, k_tile, stages, warps = _MID_WIDE
    else:
        row_tile, col_tile, k_tile, stages, warps = _WIDE
    # At most one partial tile per group beyond the full ones.
    grid = (triton.cdiv(n_cols, col_tile), triton.cdiv(n_rows, row_tile) + n_groups)
    _rows_by_group_kernel[grid](
        mat_a,
        mat_b,
        out,
        offs,
        n_cols,
        *mat_a.stride(),
        *mat_b.stride(),
        *out.stride(),
        DEPTH=depth,
        N_GROUPS=n_groups,
        BLOCK_G=triton.next_power_of_2(n_groups),
        BLOCK_M=row_tile,
        BLOCK_N=col_tile,
        BLOCK_K=k_tile,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def grouped_mm_weight_grad(mat_a: torch.Tensor, grad: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """``F.grouped_mm(mat_a.T, grad, offs=offs)`` for ``mat_a [M, K]`` and ``grad [M, N]``: ``[G, K, N]``, one
    ``mat_a.T @ grad`` over each group's rows."""
    n_left, n_right, n_groups = mat_a.shape[1], grad.shape[1], offs.shape[0]
    out = torch.empty((n_groups, n_left, n_right), device=grad.device, dtype=grad.dtype)
    if out.numel() == 0:
        return out
    grid = (n_groups, triton.cdiv(n_left, _K_TILE), triton.cdiv(n_right, _COL_TILE))
    _weight_grad_kernel[grid](
        mat_a,
        grad,
        out,
        offs,
        n_left,
        n_right,
        *mat_a.stride(),
        *grad.stride(),
        *out.stride(),
        BLOCK_M=_ROW_TILE,
        BLOCK_K=_K_TILE,
        BLOCK_N=_COL_TILE,
        num_warps=_WARPS,
        num_stages=_STAGES,
    )
    return out
