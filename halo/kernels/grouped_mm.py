"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires. On compute
capability 12.x, where torch loops one cuBLAS GEMM per group, the Triton kernels of :mod:`grouped_mm_triton` run
instead."""

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.grouped_mm_triton import grouped_mm_rows, grouped_mm_weight_grad

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def uses_triton_grouped_mm(rows: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """Whether a grouped GEMM over ``rows`` split at ``offs`` runs the Triton kernels: half precision on compute
    capability 12.x, where torch has no fused grouped GEMM and loops over the groups after reading ``offs`` back to the
    host."""
    return (
        offs is not None
        and rows.is_cuda
        and rows.dtype in (torch.bfloat16, torch.float16)
        and torch.cuda.get_device_capability(rows.device)[0] == 12
    )


def _past_small_tile(rows: torch.Tensor, offs: torch.Tensor) -> bool:
    """More than ``GROUPED_MM_SMALL_TILE_DIM`` rows per group on average; the EP warm-up runs both sides."""
    return rows.shape[0] > GROUPED_MM_SMALL_TILE_DIM * offs.shape[0]


def _rows_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    """``mat_a [M, K]`` by the group's ``mat_b [G, K, N]``."""
    if uses_triton_grouped_mm(mat_a, offs):
        return grouped_mm_rows(mat_a, mat_b, offs, wide=_past_small_tile(mat_a, offs))
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    if offs is not None:
        offs = offs.to(torch.int32)
    grad_a = _rows_mm(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = None
    if needs_b:
        grad_b = (
            grouped_mm_weight_grad(mat_a, grad_output, offs)
            # Past the small tile the weight-grad kernel trails torch's loop: 8.0 against 5.1 ms for both projections
            # at 512 rows per group (HF job 6b11e6169a452457e18639b4).
            if uses_triton_grouped_mm(grad_output, offs) and not _past_small_tile(grad_output, offs)
            else F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs)
        )
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a if ctx.needs_input_grad[1] else None, mat_b, offs)
        return _rows_mm(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        a_ref = mat_a if needs_b else grad_output
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            a_ref, mat_b, grad_output, offs, needs_a, needs_b
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
