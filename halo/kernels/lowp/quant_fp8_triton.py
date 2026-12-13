"""Single-launch rowwise e4m3 activation quantization for ``scaled_mm_linear``'s FP8 path.

``scaled_mm_linear`` quantized each activation with three eager passes (abs-amax, the float divide, the e4m3
cast), so a dense-FP8 linear paid several elementwise launches beside its ``torch._scaled_mm``. This kernel does
the identical math in one launch: one program per row, a first pass for the row amax, a second to write the
scaled e4m3 values plus the row's fp32 scale. The recipe matches ``_rowwise_fp8`` in ``scaled_mm.py`` exactly —
amax over the last axis, floored at 1e-12, scaled to e4m3's 448 max — so the quantized values round-trip the
same.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

E4M3_MAX = tl.constexpr(448.0)
_MAX_WIDTH = 16384


@triton.jit
def _rowwise_fp8_kernel(
    x_ptr,
    out_ptr,
    scale_ptr,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    x_row = x_ptr + row * width
    out_row = out_ptr + row * width

    amax = 0.0
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < width
        vals = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(vals)))
    scale = tl.maximum(amax, 1e-12) / E4M3_MAX
    tl.store(scale_ptr + row, scale)

    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < width
        vals = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + cols, (vals / scale).to(out_ptr.dtype.element_ty), mask=mask)


def supports_rowwise_fp8(x: torch.Tensor) -> bool:
    return x.is_cuda and x.is_contiguous() and 0 < x.shape[-1] <= _MAX_WIDTH


def rowwise_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(fp8, scale)`` per last-axis row of ``x``, in one launch; the scale keeps ``_rowwise_fp8``'s
    ``keepdim`` shape."""
    width = x.shape[-1]
    rows = x.numel() // width
    out = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    scale = torch.empty(x.shape[:-1] + (1,), device=x.device, dtype=torch.float32)
    _rowwise_fp8_kernel[(rows,)](
        x.reshape(rows, width), out.reshape(rows, width), scale.reshape(rows),
        width, BLOCK=min(triton.next_power_of_2(width), 4096),
    )
    return out, scale
