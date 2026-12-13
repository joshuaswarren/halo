"""Hybrid FP8 Triton grouped GEMM for compute capability >= 8.9 (targeted at SM120 / RTX PRO 6000).

Uses 1x128 block scaling (``b128``) when mean rows/group <= 96 (matches BF16 step-1 loss within <0.7% on 1k/2k
without slowing the narrow tile: 0.516ms vs 0.961ms = 1.86x), and per-row scaling (``rowwise``) when mean
rows/group > 96 (0.633ms at 256 rows/group = 1.80x, 1.110ms at 512 rows/group = 1.77x; +28% faster than b128
with <0.2% step-1/mean loss delta). Weights cache per ``(_version, mode)`` inside a headroom-guarded cache;
backward uses straight-through BF16 ``grouped_mm_rows``."""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_grads, grouped_mm_rows
from halo.kernels.lowp.quantization import WeightVersionCache

_FWD_WEIGHT_CACHE = WeightVersionCache()
_E4M3_MAX = tl.constexpr(448.0)


def ep_expert_fp8_enabled() -> bool:
    return (
        env_flag("HALO_EP_EXPERT_FP8", True)
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] >= 9
    )


def uses_b128_mode(n_rows: int, n_groups: int) -> bool:
    mode = os.environ.get("HALO_EP_FP8_MODE", "auto")
    if mode == "b128":
        return True
    if mode == "rowwise":
        return False
    return n_rows <= 96 * max(1, n_groups)


@triton.jit(do_not_specialize=["total_b128"])
def _quant_b128_vec_kernel(x_ptr, out_ptr, scale_ptr, total_b128, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs_b = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    ok_b = offs_b < total_b128
    idx = offs_b[:, None] * 128 + tl.arange(0, 128)[None, :]
    vals = tl.load(x_ptr + idx, mask=ok_b[:, None], other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(vals), axis=1), 1e-12)
    scale = amax / 448.0
    tl.store(scale_ptr + offs_b, scale, mask=ok_b)
    tl.store(out_ptr + idx, (vals / scale[:, None]).to(out_ptr.dtype.element_ty), mask=ok_b[:, None])


def quantize_b128_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    width = x.shape[-1]
    assert width % 128 == 0
    x_c = x.contiguous()
    total_b128 = x_c.numel() // 128
    out = torch.empty(x_c.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((*x_c.shape[:-1], width // 128), device=x.device, dtype=torch.float32)
    if total_b128:
        bn = 8
        _quant_b128_vec_kernel[(triton.cdiv(total_b128, bn),)](
            x_c.view(-1), out.view(-1), scale.view(-1), total_b128, BLOCK_N=bn, num_warps=4
        )
    return out, scale


@triton.jit(do_not_specialize=["rows"])
def _quant_rowwise_1pass_kernel(x_ptr, out_ptr, scale_ptr, rows, width, stride_xr, stride_or, BLOCK_W: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < width
    vals = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(vals), axis=0), 1e-12)
    scale = amax / _E4M3_MAX
    tl.store(scale_ptr + row, scale)
    tl.store(out_ptr + row * stride_or + cols, (vals / scale).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["rows"])
def _quant_rowwise_loop_kernel(x_ptr, out_ptr, scale_ptr, rows, width, stride_xr, stride_or, BLOCK_W: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    amax = tl.zeros((), dtype=tl.float32)
    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = cols < width
        vals = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))
    scale = tl.maximum(amax, 1e-12) / _E4M3_MAX
    tl.store(scale_ptr + row, scale)
    for w0 in range(0, width, BLOCK_W):
        cols = w0 + tl.arange(0, BLOCK_W)
        mask = cols < width
        vals = tl.load(x_ptr + row * stride_xr + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * stride_or + cols, (vals / scale).to(out_ptr.dtype.element_ty), mask=mask)


def quantize_rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    width = x.shape[-1]
    rows = x.numel() // width
    x2 = x.reshape(rows, width).contiguous()
    out = torch.empty((rows, width), device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty((rows,), device=x.device, dtype=torch.float32)
    if rows:
        if width <= 4096:
            _quant_rowwise_1pass_kernel[(rows,)](
                x2, out, scale, rows, width, x2.stride(0), out.stride(0),
                BLOCK_W=triton.next_power_of_2(width), num_warps=4,
            )
        else:
            _quant_rowwise_loop_kernel[(rows,)](
                x2, out, scale, rows, width, x2.stride(0), out.stride(0),
                BLOCK_W=2048, num_warps=8,
            )
    return out.view(*x.shape), scale.view(*x.shape[:-1])


@triton.jit
def _fp8_b128_rows_by_group_kernel(
    a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, out_ptr, offs_ptr, n_cols,
    stride_am, stride_ak, stride_asm,
    stride_be, stride_bk, stride_bn, stride_bse, stride_bsn,
    stride_om, stride_on,
    DEPTH: tl.constexpr, N_GROUPS: tl.constexpr, BLOCK_G: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    gs = tl.arange(0, BLOCK_G)
    g_ok = gs < N_GROUPS
    ends = tl.load(offs_ptr + gs, mask=g_ok, other=0).to(tl.int32)
    starts = tl.load(offs_ptr + gs - 1, mask=g_ok & (gs > 0), other=0).to(tl.int32)
    tile_end = tl.cumsum((ends - starts + BLOCK_M - 1) // BLOCK_M, 0)
    if pid_m >= tl.max(tile_end, 0):
        return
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
    z_a = tl.zeros((), dtype=a_ptr.dtype.element_ty)
    z_b = tl.zeros((), dtype=b_ptr.dtype.element_ty)
    a_s_base = a_scale_ptr + rows.to(tl.int64) * stride_asm
    b_s_base = b_scale_ptr + group.to(tl.int64) * stride_bse + cols.to(tl.int64) * stride_bsn
    for k_idx in tl.range(0, DEPTH // BLOCK_K):
        a = tl.load(a_ptrs, mask=row_ok[:, None], other=z_a)
        b = tl.load(b_ptrs, mask=col_ok[None, :], other=z_b)
        a_s = tl.load(a_s_base + k_idx, mask=row_ok, other=1.0)[:, None]
        b_s = tl.load(b_s_base + k_idx, mask=col_ok, other=1.0)[None, :]
        acc += tl.dot(a, b) * (a_s * b_s)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    out_ptrs = out_ptr + rows[:, None].to(tl.int64) * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])


@triton.jit
def _fp8_rowwise_rows_by_group_kernel(
    a_ptr, a_scale_ptr, b_ptr, b_scale_ptr, out_ptr, offs_ptr, n_cols,
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_bs_e, stride_om, stride_on,
    DEPTH: tl.constexpr, N_GROUPS: tl.constexpr, BLOCK_G: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    gs = tl.arange(0, BLOCK_G)
    g_ok = gs < N_GROUPS
    ends = tl.load(offs_ptr + gs, mask=g_ok, other=0).to(tl.int32)
    starts = tl.load(offs_ptr + gs - 1, mask=g_ok & (gs > 0), other=0).to(tl.int32)
    tile_end = tl.cumsum((ends - starts + BLOCK_M - 1) // BLOCK_M, 0)
    if pid_m >= tl.max(tile_end, 0):
        return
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
    z_a = tl.zeros((), dtype=a_ptr.dtype.element_ty)
    z_b = tl.zeros((), dtype=b_ptr.dtype.element_ty)
    for k in tl.range(0, DEPTH, BLOCK_K):
        k_ok = (k + ks) < DEPTH
        a = tl.load(a_ptrs, mask=row_ok[:, None] & k_ok[None, :], other=z_a)
        b = tl.load(b_ptrs, mask=k_ok[:, None] & col_ok[None, :], other=z_b)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    a_s = tl.load(a_scale_ptr + rows, mask=row_ok, other=1.0)[:, None]
    b_s = tl.load(b_scale_ptr + group.to(tl.int64) * stride_bs_e + cols, mask=col_ok, other=1.0)[None, :]
    acc = acc * (a_s * b_s)
    out_ptrs = out_ptr + rows[:, None].to(tl.int64) * stride_om + cols[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=row_ok[:, None] & col_ok[None, :])


def _fp8_grouped_mm_raw(
    a_fp8: torch.Tensor, a_scale: torch.Tensor, b_fp8: torch.Tensor, b_scale: torch.Tensor,
    offs: torch.Tensor, out_dtype: torch.dtype, b128: bool,
) -> torch.Tensor:
    n_rows, depth = a_fp8.shape
    n_groups, _, n_cols = b_fp8.shape
    out = torch.empty((n_rows, n_cols), device=a_fp8.device, dtype=out_dtype)
    if n_rows == 0 or n_cols == 0:
        return out
    mean_rows = n_rows // max(1, n_groups)
    if b128:
        bm, bn, ns, nw = (64, 64, 3, 4) if mean_rows <= 128 else (128, 128, 4, 8)
        grid = (triton.cdiv(n_cols, bn), triton.cdiv(n_rows, bm) + n_groups)
        _fp8_b128_rows_by_group_kernel[grid](
            a_fp8, a_scale, b_fp8, b_scale, out, offs, n_cols,
            *a_fp8.stride(), a_scale.stride(0),
            *b_fp8.stride(), b_scale.stride(0), b_scale.stride(1), *out.stride(),
            DEPTH=depth, N_GROUPS=n_groups, BLOCK_G=triton.next_power_of_2(n_groups),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=128, num_stages=ns, num_warps=nw,
        )
    else:
        if mean_rows <= 256:
            bm, bn, bk, ns, nw = 64, 128, 128, 3, 4
        else:
            bm, bn, bk, ns, nw = 128, 128, 64, 3, 4
        grid = (triton.cdiv(n_cols, bn), triton.cdiv(n_rows, bm) + n_groups)
        _fp8_rowwise_rows_by_group_kernel[grid](
            a_fp8, a_scale.reshape(-1), b_fp8, b_scale, out, offs, n_cols,
            *a_fp8.stride(), *b_fp8.stride(), b_scale.stride(0), *out.stride(),
            DEPTH=depth, N_GROUPS=n_groups, BLOCK_G=triton.next_power_of_2(n_groups),
            BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_stages=ns, num_warps=nw,
        )
    return out


def _reserve_bytes(small_batch: bool) -> int:
    env = os.environ.get("HALO_EP_FP8_RESERVE_GIB")
    if env is not None:
        return int(float(env) * (1 << 30))
    return (5 if small_batch else 14) << 30


def _can_cache_bytes(device: torch.device, needed_bytes: int, small_batch: bool) -> bool:
    if not torch.cuda.is_available():
        return True
    total = torch.cuda.get_device_properties(device).total_memory
    alloc = torch.cuda.memory_allocated(device)
    return (alloc + needed_bytes) <= (total - _reserve_bytes(small_batch))


def get_cached_colmajor_fp8(weight_kn: torch.Tensor, *, b128: bool, allow_cache: bool, small_batch: bool) -> tuple[torch.Tensor, torch.Tensor] | None:
    mode = "b128" if b128 else "rowwise"
    fp = ("ep_fp8_fwd", mode, weight_kn.dtype, weight_kn.shape, weight_kn._version)
    hit = _FWD_WEIGHT_CACHE.get(weight_kn, fp)
    if hit is not None:
        return hit
    if not (allow_cache and weight_kn.is_leaf):
        return None
    scale_bytes = (weight_kn.numel() // (128 if b128 else weight_kn.shape[1])) * 4
    needed = weight_kn.numel() + scale_bytes
    if not _can_cache_bytes(weight_kn.device, needed, small_batch):
        return None
    with torch.no_grad():
        w_nk = weight_kn.transpose(-2, -1).contiguous()
        if b128:
            w_nk_fp8, w_scale = quantize_b128_fp8(w_nk)
        else:
            w_nk_fp8, w_scale = quantize_rowwise_fp8(w_nk)
        del w_nk
        entry = (w_nk_fp8.transpose(-2, -1), w_scale)
    _FWD_WEIGHT_CACHE.put(weight_kn, fp, entry)
    return entry


class _GroupedMMFp8(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, w_fp8_kn: torch.Tensor, w_scale: torch.Tensor, offs: torch.Tensor, b128: bool):
        offs = offs.to(torch.int32)
        x_fp8, x_scale = quantize_b128_fp8(x) if b128 else quantize_rowwise_fp8(x)
        out = _fp8_grouped_mm_raw(x_fp8, x_scale, w_fp8_kn, w_scale, offs, out_dtype=x.dtype, b128=b128)
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, w, offs)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w, offs = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad[:2]
        if any(s == 0 for s in grad_output.stride()):
            grad_output = torch.empty_like(grad_output) if grad_output.numel() == 0 else grad_output.contiguous()
        grad_x = grouped_mm_rows(grad_output, w.transpose(-2, -1), offs, wide=grad_output.shape[0] > 128 * offs.shape[0]) if needs_x else None
        grad_w = None
        if needs_w:
            _, grad_w = grouped_mm_grads(x, w, grad_output, offs, False, True)
        return grad_x, grad_w, None, None, None, None


class _GroupedMMFp8Prequant(Function):
    @staticmethod
    def forward(ctx, x_bf16: torch.Tensor, x_fp8: torch.Tensor, x_scale: torch.Tensor, w: torch.Tensor, w_fp8_kn: torch.Tensor, w_scale: torch.Tensor, offs: torch.Tensor, b128: bool):
        offs = offs.to(torch.int32)
        out = _fp8_grouped_mm_raw(x_fp8, x_scale, w_fp8_kn, w_scale, offs, out_dtype=w.dtype, b128=b128)
        ctx.save_for_backward(x_bf16 if ctx.needs_input_grad[3] else None, w, offs)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, w, offs = ctx.saved_tensors
        needs_x, needs_w = ctx.needs_input_grad[0], ctx.needs_input_grad[3]
        if any(s == 0 for s in grad_output.stride()):
            grad_output = torch.empty_like(grad_output) if grad_output.numel() == 0 else grad_output.contiguous()
        grad_x = grouped_mm_rows(grad_output, w.transpose(-2, -1), offs, wide=grad_output.shape[0] > 128 * offs.shape[0]) if needs_x else None
        grad_w = None
        if needs_w:
            _, grad_w = grouped_mm_grads(x, w, grad_output, offs, False, True)
        return grad_x, None, None, grad_w, None, None, None, None


def grouped_mm_fp8(x: torch.Tensor, w: torch.Tensor, *, offs: torch.Tensor, allow_cache: bool = True, small_batch: bool = False) -> torch.Tensor:
    b128 = uses_b128_mode(x.shape[0], offs.shape[0])
    entry = get_cached_colmajor_fp8(w, b128=b128, allow_cache=allow_cache, small_batch=small_batch)
    if entry is None:
        return grouped_mm(x, w, offs=offs)
    w_fp8_kn, w_scale = entry
    return _GroupedMMFp8.apply(x, w, w_fp8_kn, w_scale, offs, b128)


def grouped_mm_fp8_prequant(
    x_bf16: torch.Tensor, x_fp8: torch.Tensor, x_scale: torch.Tensor, w: torch.Tensor,
    *, offs: torch.Tensor, allow_cache: bool = True, small_batch: bool = False,
) -> torch.Tensor:
    b128 = uses_b128_mode(x_fp8.shape[0], offs.shape[0])
    entry = get_cached_colmajor_fp8(w, b128=b128, allow_cache=allow_cache, small_batch=small_batch)
    if entry is None:
        return grouped_mm(x_bf16, w, offs=offs)
    w_fp8_kn, w_scale = entry
    return _GroupedMMFp8Prequant.apply(x_bf16, x_fp8, x_scale, w, w_fp8_kn, w_scale, offs, b128)
