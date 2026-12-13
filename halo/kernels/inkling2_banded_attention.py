"""Inkling 2's attention as one Triton kernel family: scaled ``q·k``, the compact relative-logits bias added at each
score's distance below its extent, a causal band from each query's first key (document start or window edge) with
padded keys masked, and the query-conditioned sink as one extra zero-value logit. The output is written ``[B, L, H,
D]`` with the sink's share folded in, and the forward keeps ``LSE' = logaddexp(lse, sink)`` for the backward."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _fwd_tile(
    acc,
    l_i,
    m_i,
    q,
    k_base,
    v_base,
    bias_rows,
    valid_row,
    first,
    offs_m,
    offs_d,
    row_ok,
    start_n,
    length,
    extent,
    qk_scale,
    stride_kn,
    stride_vn,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    BIAS: tl.constexpr,
):
    """One key tile of the online softmax in the log2 domain. An unmasked tile lies wholly inside every row's reach.
    ``BIAS``: 0 every distance past the extent, 1 every distance inside it, 2 under the band and row masks."""
    offs_n = start_n + tl.arange(0, BLOCK_N)
    if MASKED:
        col_ok = offs_n < length
        k = tl.load(k_base + offs_n[None, :] * stride_kn + offs_d[:, None], mask=col_ok[None, :])
    else:
        k = tl.load(k_base + offs_n[None, :] * stride_kn + offs_d[:, None])
    s = tl.dot(q, k) * qk_scale
    distance = offs_m[:, None] - offs_n[None, :]
    if BIAS == 1:
        s += tl.load(bias_rows + distance).to(tl.float32) * LOG2E
    elif BIAS == 2:
        in_band = (distance >= 0) & (distance < extent) & row_ok[:, None]
        s += tl.load(bias_rows + distance, mask=in_band, other=0.0).to(tl.float32) * LOG2E
    if MASKED:
        valid = tl.load(valid_row + offs_n, mask=col_ok, other=0)
        allowed = (distance >= 0) & (offs_n[None, :] >= first[:, None]) & (valid[None, :] > 0)
        s = tl.where(allowed, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    else:
        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        m_safe = m_new
    p = tl.math.exp2(s - m_safe[:, None])
    alpha = tl.math.exp2(m_i - m_safe)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    if MASKED:
        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=col_ok[:, None])
    else:
        v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :])
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, l_i, m_new


@triton.jit(do_not_specialize=["length", "stride_sb", "stride_sh"])
def _fwd_kernel(
    Q,
    K,
    V,
    BIAS,
    SINK,
    FIRST,
    VALID,
    OUT,
    LSE,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_sb,
    stride_sh,
    stride_ob,
    stride_om,
    stride_oh,
    length,
    heads,
    group,
    extent,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // heads
    h = pid_bh % heads
    kvh = h // group
    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < length
    q = tl.load(
        Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :], mask=row_ok[:, None]
    )
    first = tl.load(FIRST + b * length + offs_m, mask=row_ok, other=length)
    lo = (tl.min(first, axis=0) // BLOCK_N) * BLOCK_N
    hi = tl.minimum(m0 + BLOCK_M, length)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    k_base = K + b * stride_kb + kvh * stride_kh
    v_base = V + b * stride_vb + kvh * stride_vh
    bias_rows = BIAS + b * stride_bb + h * stride_bh + offs_m[:, None] * stride_bm
    valid_row = VALID + b * length
    qk_scale = scale * LOG2E
    if HAS_PADDING or m0 + BLOCK_M > length:
        for start_n in range(lo, hi, BLOCK_N):
            acc, l_i, m_i = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                k_base,
                v_base,
                bias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                True,
                2,
            )
    else:
        # Tiles wholly inside every row's reach: past the latest first key and before the block's diagonal.
        inner_lo = tl.minimum(tl.maximum((tl.max(first, axis=0) + BLOCK_N - 1) // BLOCK_N * BLOCK_N, lo), m0)
        far_hi = tl.minimum(tl.maximum(m0 - extent, inner_lo), m0)
        band_lo = tl.minimum(tl.maximum(m0 + BLOCK_M - extent, far_hi), m0)
        for start_n in range(lo, inner_lo, BLOCK_N):
            acc, l_i, m_i = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                k_base,
                v_base,
                bias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                True,
                2,
            )
        for start_n in range(inner_lo, far_hi, BLOCK_N):
            acc, l_i, m_i = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                k_base,
                v_base,
                bias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                False,
                0,
            )
        for start_n in range(far_hi, band_lo, BLOCK_N):
            acc, l_i, m_i = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                k_base,
                v_base,
                bias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                False,
                2,
            )
        for start_n in range(band_lo, m0, BLOCK_N):
            acc, l_i, m_i = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                k_base,
                v_base,
                bias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                False,
                1,
            )
        for start_n in range(m0, hi, BLOCK_N):
            acc, l_i, m_i = _fwd_tile(
                acc,
                l_i,
                m_i,
                q,
                k_base,
                v_base,
                bias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                True,
                2,
            )
    sink = tl.load(SINK + b * stride_sb + h * stride_sh + offs_m, mask=row_ok, other=0.0).to(tl.float32) * LOG2E
    m_safe = tl.where(m_i == float("-inf"), sink, tl.maximum(m_i, sink))
    # LSE' over the keys and the sink column, base 2: the sink takes 2^(sink - LSE') of the mass and adds no value.
    lse2 = m_safe + tl.math.log2(l_i * tl.math.exp2(m_i - m_safe) + tl.math.exp2(sink - m_safe))
    out = acc * tl.math.exp2(m_i - lse2)[:, None]
    tl.store(
        OUT + b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :],
        out.to(OUT.dtype.element_ty),
        mask=row_ok[:, None],
    )
    tl.store(LSE + pid_bh * length + offs_m, lse2 / LOG2E, mask=row_ok)


def banded_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor,
    scaling: float,
    *,
    block_m: int = 128,
    block_n: int = 64,
    num_warps: int = 8,
    num_stages: int = 1,
    has_padding: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``query`` ``[B, H, L, D]``, ``key``/``value`` ``[B, KV, L, D]``, ``position_bias`` ``[B, H, L, E]``, ``sinks``
    ``[B, H, L]``, ``first``/``valid`` int32 ``[B, L]``. Returns the ``[B, L, H, D]`` output and the fp32
    ``[B, H, L]`` ``LSE'``."""
    batch, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    for name, t in {"query": query, "key": key, "value": value, "position_bias": position_bias}.items():
        if t.stride(-1) != 1:
            raise ValueError(f"{name} must be contiguous in its last dimension, got strides {t.stride()}.")
    out = torch.empty(batch, length, heads, head_dim, dtype=query.dtype, device=query.device)
    lse = torch.empty(batch, heads, length, dtype=torch.float32, device=query.device)
    sinks = sinks.contiguous()
    grid = (triton.cdiv(length, block_m), batch * heads)
    _fwd_kernel[grid](
        query,
        key,
        value,
        position_bias,
        sinks,
        first,
        valid,
        out,
        lse,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        position_bias.stride(0),
        position_bias.stride(1),
        position_bias.stride(2),
        sinks.stride(0),
        sinks.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        length,
        heads,
        heads // kv_heads,
        position_bias.shape[-1],
        scaling,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        HAS_PADDING=has_padding,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


@triton.jit(do_not_specialize=["length", "stride_sb", "stride_sh"])
def _bwd_preprocess(
    OUT,
    DOUT,
    LSE,
    SINK,
    DELTA,
    DSINK,
    stride_ob,
    stride_om,
    stride_oh,
    stride_sb,
    stride_sh,
    length,
    heads,
    BLOCK_M: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """``delta = rowsum(out * dout)``, and the sink's gradient ``-exp(sink - LSE') * delta``: its zero value takes
    the sink column out of ``dP``."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // heads
    h = pid_bh % heads
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < length
    at = b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :]
    o = tl.load(OUT + at, mask=row_ok[:, None], other=0.0).to(tl.float32)
    do = tl.load(DOUT + at, mask=row_ok[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(DELTA + pid_bh * length + offs_m, delta, mask=row_ok)
    lse = tl.load(LSE + pid_bh * length + offs_m, mask=row_ok, other=0.0)
    sink = tl.load(SINK + b * stride_sb + h * stride_sh + offs_m, mask=row_ok, other=0.0).to(tl.float32)
    tl.store(DSINK + pid_bh * length + offs_m, -tl.exp(sink - lse) * delta, mask=row_ok)


@triton.jit
def _dq_tile(
    dq,
    q,
    do,
    lse2,
    delta,
    k_base,
    v_base,
    bias_rows,
    dbias_rows,
    valid_row,
    first,
    offs_m,
    offs_d,
    row_ok,
    start_n,
    length,
    extent,
    qk_scale,
    stride_kn,
    stride_vn,
    BLOCK_N: tl.constexpr,
    MASKED: tl.constexpr,
    BIAS: tl.constexpr,
):
    """One key tile of a query block's backward: ``dq`` and the tile's in-band ``dS`` into ``dbias``. ``MASKED`` and
    ``BIAS`` as in :func:`_fwd_tile`."""
    offs_n = start_n + tl.arange(0, BLOCK_N)
    if MASKED:
        col_ok = offs_n < length
        k = tl.load(k_base + offs_n[None, :] * stride_kn + offs_d[:, None], mask=col_ok[None, :])
        vt = tl.load(v_base + offs_n[None, :] * stride_vn + offs_d[:, None], mask=col_ok[None, :])
    else:
        k = tl.load(k_base + offs_n[None, :] * stride_kn + offs_d[:, None])
        vt = tl.load(v_base + offs_n[None, :] * stride_vn + offs_d[:, None])
    s = tl.dot(q, k) * qk_scale
    distance = offs_m[:, None] - offs_n[None, :]
    if BIAS == 1:
        s += tl.load(bias_rows + distance).to(tl.float32) * LOG2E
    elif BIAS == 2:
        in_band = (distance >= 0) & (distance < extent) & row_ok[:, None]
        s += tl.load(bias_rows + distance, mask=in_band, other=0.0).to(tl.float32) * LOG2E
    p = tl.math.exp2(s - lse2[:, None])
    if MASKED:
        valid = tl.load(valid_row + offs_n, mask=col_ok, other=0)
        allowed = (distance >= 0) & (offs_n[None, :] >= first[:, None]) & (valid[None, :] > 0) & row_ok[:, None]
        p = tl.where(allowed, p, 0.0)
    ds = p * (tl.dot(do, vt) - delta[:, None])
    dq += tl.dot(ds.to(k.dtype), tl.trans(k))
    if BIAS == 1:
        tl.store(dbias_rows + distance, ds.to(dbias_rows.dtype.element_ty))
    elif BIAS == 2:
        if MASKED:
            tl.store(dbias_rows + distance, ds.to(dbias_rows.dtype.element_ty), mask=in_band & allowed)
        else:
            tl.store(dbias_rows + distance, ds.to(dbias_rows.dtype.element_ty), mask=in_band)
    return dq


@triton.jit(do_not_specialize=["length"])
def _bwd_dq_kernel(
    Q,
    K,
    V,
    BIAS,
    DOUT,
    LSE,
    DELTA,
    FIRST,
    VALID,
    DQ,
    DBIAS,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_ob,
    stride_om,
    stride_oh,
    length,
    heads,
    group,
    extent,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    """Per query block over its key tiles, split into the forward's regions: ``dq``, and each in-band ``dS`` stored
    once at ``dbias[q, q - kv]``."""
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // heads
    h = pid_bh % heads
    kvh = h // group
    m0 = pid_m * BLOCK_M
    offs_m = m0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < length
    q = tl.load(
        Q + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :], mask=row_ok[:, None]
    )
    do = tl.load(
        DOUT + b * stride_ob + offs_m[:, None] * stride_om + h * stride_oh + offs_d[None, :], mask=row_ok[:, None]
    )
    lse2 = tl.load(LSE + pid_bh * length + offs_m, mask=row_ok, other=0.0) * LOG2E
    delta = tl.load(DELTA + pid_bh * length + offs_m, mask=row_ok, other=0.0)
    first = tl.load(FIRST + b * length + offs_m, mask=row_ok, other=length)
    lo = (tl.min(first, axis=0) // BLOCK_N) * BLOCK_N
    hi = tl.minimum(m0 + BLOCK_M, length)
    k_base = K + b * stride_kb + kvh * stride_kh
    v_base = V + b * stride_vb + kvh * stride_vh
    bias_off = b * stride_bb + h * stride_bh + offs_m[:, None] * stride_bm
    bias_rows = BIAS + bias_off
    dbias_rows = DBIAS + bias_off
    valid_row = VALID + b * length
    qk_scale = scale * LOG2E
    dq = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    if HAS_PADDING or m0 + BLOCK_M > length:
        for start_n in range(lo, hi, BLOCK_N):
            dq = _dq_tile(
                dq,
                q,
                do,
                lse2,
                delta,
                k_base,
                v_base,
                bias_rows,
                dbias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                True,
                2,
            )
    else:
        inner_lo = tl.minimum(tl.maximum((tl.max(first, axis=0) + BLOCK_N - 1) // BLOCK_N * BLOCK_N, lo), m0)
        far_hi = tl.minimum(tl.maximum(m0 - extent, inner_lo), m0)
        band_lo = tl.minimum(tl.maximum(m0 + BLOCK_M - extent, far_hi), m0)
        for start_n in range(lo, inner_lo, BLOCK_N):
            dq = _dq_tile(
                dq,
                q,
                do,
                lse2,
                delta,
                k_base,
                v_base,
                bias_rows,
                dbias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                True,
                2,
            )
        for start_n in range(inner_lo, far_hi, BLOCK_N):
            dq = _dq_tile(
                dq,
                q,
                do,
                lse2,
                delta,
                k_base,
                v_base,
                bias_rows,
                dbias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                False,
                0,
            )
        for start_n in range(far_hi, band_lo, BLOCK_N):
            dq = _dq_tile(
                dq,
                q,
                do,
                lse2,
                delta,
                k_base,
                v_base,
                bias_rows,
                dbias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                False,
                2,
            )
        for start_n in range(band_lo, m0, BLOCK_N):
            dq = _dq_tile(
                dq,
                q,
                do,
                lse2,
                delta,
                k_base,
                v_base,
                bias_rows,
                dbias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                False,
                1,
            )
        for start_n in range(m0, hi, BLOCK_N):
            dq = _dq_tile(
                dq,
                q,
                do,
                lse2,
                delta,
                k_base,
                v_base,
                bias_rows,
                dbias_rows,
                valid_row,
                first,
                offs_m,
                offs_d,
                row_ok,
                start_n,
                length,
                extent,
                qk_scale,
                stride_kn,
                stride_vn,
                BLOCK_N,
                True,
                2,
            )
    tl.store(
        DQ + b * stride_qb + h * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
        (dq * scale).to(DQ.dtype.element_ty),
        mask=row_ok[:, None],
    )


@triton.jit
def _dkdv_tile(
    dk,
    dv,
    k,
    v,
    q_base,
    do_base,
    lse_row,
    delta_row,
    bias_base,
    first_row,
    valid,
    offs_n,
    offs_d,
    col_ok,
    start_m,
    length,
    extent,
    qk_scale,
    stride_qm,
    stride_om,
    stride_bm,
    BLOCK_M: tl.constexpr,
    MASKED: tl.constexpr,
    BIAS: tl.constexpr,
):
    """One query tile of a key block's backward, transposed: ``dk`` and ``dv``."""
    offs_m = start_m + tl.arange(0, BLOCK_M)
    if MASKED:
        row_ok = offs_m < length
        q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :], mask=row_ok[:, None])
        do = tl.load(do_base + offs_m[:, None] * stride_om + offs_d[None, :], mask=row_ok[:, None])
        lse2 = tl.load(lse_row + offs_m, mask=row_ok, other=0.0) * LOG2E
        delta = tl.load(delta_row + offs_m, mask=row_ok, other=0.0)
    else:
        q = tl.load(q_base + offs_m[:, None] * stride_qm + offs_d[None, :])
        do = tl.load(do_base + offs_m[:, None] * stride_om + offs_d[None, :])
        lse2 = tl.load(lse_row + offs_m) * LOG2E
        delta = tl.load(delta_row + offs_m)
    st = tl.dot(k, tl.trans(q)) * qk_scale
    distance = offs_m[None, :] - offs_n[:, None]
    bias_at = bias_base + offs_m[None, :] * stride_bm + distance
    if BIAS == 1:
        st += tl.load(bias_at).to(tl.float32) * LOG2E
    elif BIAS == 2:
        if MASKED:
            in_band = (distance >= 0) & (distance < extent) & row_ok[None, :] & col_ok[:, None]
        else:
            in_band = (distance >= 0) & (distance < extent)
        st += tl.load(bias_at, mask=in_band, other=0.0).to(tl.float32) * LOG2E
    pt = tl.math.exp2(st - lse2[None, :])
    if MASKED:
        first = tl.load(first_row + offs_m, mask=row_ok, other=length)
        allowed = (distance >= 0) & (offs_n[:, None] >= first[None, :]) & (valid[:, None] > 0) & row_ok[None, :]
        pt = tl.where(allowed, pt, 0.0)
    dv += tl.dot(pt.to(do.dtype), do)
    dst = pt * (tl.dot(v, tl.trans(do)) - delta[None, :])
    dk += tl.dot(dst.to(q.dtype), q)
    return dk, dv


@triton.jit(do_not_specialize=["length"])
def _bwd_dkdv_kernel(
    Q,
    K,
    V,
    BIAS,
    DOUT,
    LSE,
    DELTA,
    FIRST,
    LAST,
    VALID,
    DK,
    DV,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_kb,
    stride_kh,
    stride_kn,
    stride_vb,
    stride_vh,
    stride_vn,
    stride_bb,
    stride_bh,
    stride_bm,
    stride_ob,
    stride_om,
    stride_oh,
    length,
    heads,
    kv_heads,
    group,
    extent,
    scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_PADDING: tl.constexpr,
):
    """Per key block, over every query head of its KV head and the query tiles that reach it (``LAST``). A query tile
    past the block's diagonal whose every row reaches the block's first key runs unmasked."""
    pid_n = tl.program_id(0)
    pid_bkv = tl.program_id(1)
    b = pid_bkv // kv_heads
    kvh = pid_bkv % kv_heads
    n0 = pid_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    col_ok = offs_n < length
    k = tl.load(
        K + b * stride_kb + kvh * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :], mask=col_ok[:, None]
    )
    v = tl.load(
        V + b * stride_vb + kvh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :], mask=col_ok[:, None]
    )
    valid = tl.load(VALID + b * length + offs_n, mask=col_ok, other=0)
    last = tl.load(LAST + b * length + offs_n, mask=col_ok, other=-1)
    q_lo = (n0 // BLOCK_M) * BLOCK_M
    q_hi = tl.minimum(tl.max(last, axis=0) + 1, length)
    qk_scale = scale * LOG2E
    first_row = FIRST + b * length
    dk = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    masked_only = HAS_PADDING or n0 + BLOCK_N > length
    # Unmasked tiles: start at or past the block's last key, end at or before the last query reaching its first key.
    inner_lo = tl.minimum((n0 + BLOCK_N - 1 + BLOCK_M - 1) // BLOCK_M * BLOCK_M, q_hi)
    inner_hi = tl.maximum(tl.minimum((tl.min(last, axis=0) + 1) // BLOCK_M * BLOCK_M, q_hi), inner_lo)
    # Within them: every distance inside the extent up to band_hi, partly inside up to far_lo, past it after.
    band_hi = tl.maximum(tl.minimum((n0 + extent) // BLOCK_M * BLOCK_M, inner_hi), inner_lo)
    far_lo = tl.maximum(tl.minimum((n0 + BLOCK_N - 1 + extent + BLOCK_M - 1) // BLOCK_M * BLOCK_M, inner_hi), band_hi)
    for g in range(group):
        h = kvh * group + g
        bh = b * heads + h
        q_base = Q + b * stride_qb + h * stride_qh
        do_base = DOUT + b * stride_ob + h * stride_oh
        lse_row = LSE + bh * length
        delta_row = DELTA + bh * length
        bias_base = BIAS + b * stride_bb + h * stride_bh
        if masked_only:
            for start_m in range(q_lo, q_hi, BLOCK_M):
                dk, dv = _dkdv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    q_base,
                    do_base,
                    lse_row,
                    delta_row,
                    bias_base,
                    first_row,
                    valid,
                    offs_n,
                    offs_d,
                    col_ok,
                    start_m,
                    length,
                    extent,
                    qk_scale,
                    stride_qm,
                    stride_om,
                    stride_bm,
                    BLOCK_M,
                    True,
                    2,
                )
        else:
            for start_m in range(q_lo, inner_lo, BLOCK_M):
                dk, dv = _dkdv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    q_base,
                    do_base,
                    lse_row,
                    delta_row,
                    bias_base,
                    first_row,
                    valid,
                    offs_n,
                    offs_d,
                    col_ok,
                    start_m,
                    length,
                    extent,
                    qk_scale,
                    stride_qm,
                    stride_om,
                    stride_bm,
                    BLOCK_M,
                    True,
                    2,
                )
            for start_m in range(inner_lo, band_hi, BLOCK_M):
                dk, dv = _dkdv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    q_base,
                    do_base,
                    lse_row,
                    delta_row,
                    bias_base,
                    first_row,
                    valid,
                    offs_n,
                    offs_d,
                    col_ok,
                    start_m,
                    length,
                    extent,
                    qk_scale,
                    stride_qm,
                    stride_om,
                    stride_bm,
                    BLOCK_M,
                    False,
                    1,
                )
            for start_m in range(band_hi, far_lo, BLOCK_M):
                dk, dv = _dkdv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    q_base,
                    do_base,
                    lse_row,
                    delta_row,
                    bias_base,
                    first_row,
                    valid,
                    offs_n,
                    offs_d,
                    col_ok,
                    start_m,
                    length,
                    extent,
                    qk_scale,
                    stride_qm,
                    stride_om,
                    stride_bm,
                    BLOCK_M,
                    False,
                    2,
                )
            for start_m in range(far_lo, inner_hi, BLOCK_M):
                dk, dv = _dkdv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    q_base,
                    do_base,
                    lse_row,
                    delta_row,
                    bias_base,
                    first_row,
                    valid,
                    offs_n,
                    offs_d,
                    col_ok,
                    start_m,
                    length,
                    extent,
                    qk_scale,
                    stride_qm,
                    stride_om,
                    stride_bm,
                    BLOCK_M,
                    False,
                    0,
                )
            for start_m in range(inner_hi, q_hi, BLOCK_M):
                dk, dv = _dkdv_tile(
                    dk,
                    dv,
                    k,
                    v,
                    q_base,
                    do_base,
                    lse_row,
                    delta_row,
                    bias_base,
                    first_row,
                    valid,
                    offs_n,
                    offs_d,
                    col_ok,
                    start_m,
                    length,
                    extent,
                    qk_scale,
                    stride_qm,
                    stride_om,
                    stride_bm,
                    BLOCK_M,
                    True,
                    2,
                )
    tl.store(
        DK + b * stride_kb + kvh * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
        (dk * scale).to(DK.dtype.element_ty),
        mask=col_ok[:, None],
    )
    tl.store(
        DV + b * stride_vb + kvh * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :],
        dv.to(DV.dtype.element_ty),
        mask=col_ok[:, None],
    )


def last_queries(first: torch.Tensor) -> torch.Tensor:
    """``[B, L]`` int32: the last query whose reach (``first``, nondecreasing along a row) includes each key."""
    keys = torch.arange(first.shape[-1], device=first.device, dtype=first.dtype).expand_as(first).contiguous()
    return (torch.searchsorted(first.contiguous(), keys, right=True) - 1).to(torch.int32)


def banded_attention_backward(
    dout,
    query,
    key,
    value,
    position_bias,
    sinks,
    first,
    last,
    valid,
    out,
    lse,
    scaling,
    *,
    dq_blocks=(128, 32),
    dkdv_blocks=(32, 64),
    dq_warps=4,
    dkdv_warps=4,
    num_stages=1,
    has_padding=True,
):
    """Gradients of :func:`banded_attention_forward`'s output: ``dq``, ``dk``, ``dv``, ``dbias`` (zero where no
    allowed score reads the entry) and the ``[B, H, L]`` fp32 ``dsink``."""
    batch, heads, length, head_dim = query.shape
    kv_heads = key.shape[1]
    dout = dout.contiguous()
    # The kernels step one query at a time along the sinks; the attention layer hands them in transposed.
    sinks = sinks.contiguous()
    delta = torch.empty(batch, heads, length, dtype=torch.float32, device=query.device)
    dsink = torch.empty_like(delta)
    _bwd_preprocess[(triton.cdiv(length, 64), batch * heads)](
        out,
        dout,
        lse,
        sinks,
        delta,
        dsink,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        sinks.stride(0),
        sinks.stride(1),
        length,
        heads,
        BLOCK_M=64,
        HEAD_DIM=head_dim,
    )
    dq = torch.empty_like(query)
    dk = torch.empty_like(key)
    dv = torch.empty_like(value)
    dbias = torch.zeros_like(position_bias)
    strides = (
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        position_bias.stride(0),
        position_bias.stride(1),
        position_bias.stride(2),
        dout.stride(0),
        dout.stride(1),
        dout.stride(2),
    )
    extent = position_bias.shape[-1]
    block_m, block_n = dq_blocks
    _bwd_dq_kernel[(triton.cdiv(length, block_m), batch * heads)](
        query,
        key,
        value,
        position_bias,
        dout,
        lse,
        delta,
        first,
        valid,
        dq,
        dbias,
        *strides,
        length,
        heads,
        heads // kv_heads,
        extent,
        scaling,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        HAS_PADDING=has_padding,
        num_warps=dq_warps,
        num_stages=num_stages,
    )
    block_m, block_n = dkdv_blocks
    _bwd_dkdv_kernel[(triton.cdiv(length, block_n), batch * kv_heads)](
        query,
        key,
        value,
        position_bias,
        dout,
        lse,
        delta,
        first,
        last,
        valid,
        dk,
        dv,
        *strides,
        length,
        heads,
        kv_heads,
        heads // kv_heads,
        extent,
        scaling,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        HAS_PADDING=has_padding,
        num_warps=dkdv_warps,
        num_stages=num_stages,
    )
    return dq, dk, dv, dbias, dsink


FORWARD_BLOCK_N = 128
# The backward launch shape on cc 12.x: at Inkling-2-Mini's widths and 8,192 tokens a 1,024-window layer's forward and
# backward take 5.28 ms against flex's 9.10, a full layer's 11.00 against 24.72 (HF job 6b12cf48dccc34da944ddb27).
BACKWARD_TILES = {"dq_blocks": (128, 32), "dkdv_blocks": (64, 64), "dq_warps": 8, "dkdv_warps": 8, "num_stages": 1}


class BandedAttention(torch.autograd.Function):
    """Differentiable in ``query``, ``key``, ``value``, ``position_bias`` and ``sinks`` (``[B, H, L, 1]``)."""

    @staticmethod
    def forward(ctx, query, key, value, position_bias, sinks, first, valid, scaling, has_padding):
        flat_sinks = sinks.reshape(sinks.shape[:3])
        # The unmasked regions start and end on the extent, so a key tile must not straddle it.
        has_padding = (
            has_padding or position_bias.shape[-1] % math.lcm(FORWARD_BLOCK_N, BACKWARD_TILES["dq_blocks"][1]) != 0
        )
        out, lse = banded_attention_forward(
            query,
            key,
            value,
            position_bias,
            flat_sinks,
            first,
            valid,
            scaling,
            block_n=FORWARD_BLOCK_N,
            num_warps=8,
            num_stages=1,
            has_padding=has_padding,
        )
        ctx.save_for_backward(query, key, value, position_bias, flat_sinks, first, valid, out, lse)
        ctx.scaling, ctx.has_padding = scaling, has_padding
        ctx.sinks_shape, ctx.sinks_dtype = sinks.shape, sinks.dtype
        return out

    @staticmethod
    def backward(ctx, dout):
        query, key, value, position_bias, sinks, first, valid, out, lse = ctx.saved_tensors
        dq, dk, dv, dbias, dsink = banded_attention_backward(
            dout,
            query,
            key,
            value,
            position_bias,
            sinks,
            first,
            last_queries(first),
            valid,
            out,
            lse,
            ctx.scaling,
            has_padding=ctx.has_padding,
            **BACKWARD_TILES,
        )
        return dq, dk, dv, dbias, dsink.reshape(ctx.sinks_shape).to(ctx.sinks_dtype), None, None, None, None


def banded_attention_supported(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """The inputs the kernels take: CUDA, one 16-bit dtype across query, key and value, a power-of-two head width
    ``tl.dot`` tiles, and whole query groups per KV head."""
    head_dim = query.shape[-1]
    return (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == value.dtype == query.dtype
        and head_dim in (64, 128)
        and query.shape[1] % key.shape[1] == 0
    )
