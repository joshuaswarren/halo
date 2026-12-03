"""The ``liger_cross_entropy`` CPU fallback (``halo/model_loading/liger/cross_entropy.py``): Liger's kernel is
Triton/CUDA-only, so CPU falls back to torch."""

import pytest
import torch
import torch.nn.functional as F

from halo.model_loading.liger.cross_entropy import _FUSED_CHUNK_BUDGET, _flce_chunk_mem_const, liger_cross_entropy


def test_cpu_tensors_fall_back_to_torch():
    torch.manual_seed(0)
    logits = torch.randn(4, 10, requires_grad=True)
    target = torch.randint(0, 10, (4,))
    loss = liger_cross_entropy(logits, target)
    assert torch.allclose(loss, F.cross_entropy(logits.detach(), target))
    loss.backward()  # The fallback keeps the autograd path intact.
    assert logits.grad is not None


def _liger_chunk_rows(vocab: int, hidden: int, rows: int, const: int) -> int:
    """``fused_linear_cross_entropy_forward``'s partition: ``cdiv(vocab, const*hidden)`` chunks of rows."""
    chunks = -(-vocab // (const * hidden))
    chunk_rows = 1 << (-(-rows // chunks) - 1).bit_length()
    return min(chunk_rows, rows)


def test_flce_chunk_mem_const_bounds_the_transient_plane():
    """A 200k-vocab head at one hidden-plane ``chunk_mem_const`` would shard 1024 rows into ~16-row
    chunks; the budgeted const covers them in one chunk whose transient plane stays under the budget."""
    vocab, hidden = 200_058, 2304
    assert _flce_chunk_mem_const(vocab, hidden, 1024, 2) == -(-vocab // hidden)
    assert _liger_chunk_rows(vocab, hidden, 1024, 1) == 16
    for rows in (512, 1024, 8192, 32768):
        const = _flce_chunk_mem_const(vocab, hidden, rows, 2)
        chunk_rows = _liger_chunk_rows(vocab, hidden, rows, const)
        assert chunk_rows * vocab * 2 <= 2 * _FUSED_CHUNK_BUDGET  # pow2 rounding headroom
        assert -(-rows // chunk_rows) <= -(-rows // 1024)  # chunks never thinner than the row budget


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
