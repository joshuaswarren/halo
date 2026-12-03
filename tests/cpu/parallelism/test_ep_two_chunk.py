"""CPU tests for the two-chunk DeepEP overlap in ``EPMoELayerBase``.

The overlap itself (a side CUDA stream carrying chunk B) needs GPU hardware, so these tests pin the parts
that are verifiable without it: the split/join is byte-identical to the serial span, the issue order puts
chunk B's dispatch before chunk A's expert compute (the schedule that hides the a2a), each chunk's dispatch
and combine are keyed per chunk for the recompute scope, and the CPU fallback keeps the same results.
"""

from __future__ import annotations

import contextlib
import types

import torch

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.gradient_checkpointing import RecomputeScope, active_recompute_scope


class _RecordingDispatcher:
    """Stands in for ``DeepEPDispatcher``: records the call order and echoes its inputs the way the
    no-op dispatcher does (``recv`` is the input, the handle identifies the chunk)."""

    def __init__(self):
        self.calls: list[tuple[str, int | None]] = []
        self.ep_size = 8
        self.group_min_tokens = 64

    def _ensure_buffer(self, num_tokens: int, num_topk: int) -> None:
        self.calls.append(("ensure", None))

    def dispatch(self, x, topk_idx, topk_weights, *, owner, chunk=None, ensured=False):
        self.calls.append(("dispatch", chunk))
        # Chunk dispatches ride the capacity ensure the split gate ran on the full token count.
        assert ensured == (chunk is not None)
        return x, topk_idx, topk_weights, ("handle", chunk), None

    def combine(self, x, topk_weights, handle, *, owner, chunk=None):
        self.calls.append(("combine", chunk))
        assert handle == ("handle", chunk)
        return x


def _layer(dispatcher) -> types.SimpleNamespace:
    """The attributes ``_dispatch_compute_combine_two_chunk`` reads off ``self``."""

    def compute(x, topk_idx, topk_weights, input_dtype, *, recv_counts=None):
        dispatcher.calls.append(("compute", None))
        return x * 2 + 1

    return types.SimpleNamespace(
        dispatcher=dispatcher,
        _compute_experts=compute,
        _perf=lambda name: contextlib.nullcontext(),
        _lowp=None,
    )


def _serial_reference(layer, flat, experts, weights, input_dtype):
    """The same dispatcher driven the serial way, for a byte-identical comparison."""
    recv = layer.dispatcher.dispatch(flat, experts, weights, owner=layer)
    out = layer._compute_experts(recv[0], recv[1], recv[2], input_dtype, recv_counts=recv[4])
    return layer.dispatcher.combine(out, recv[2], recv[3], owner=layer)


def test_two_chunk_output_is_byte_identical_to_serial():
    dispatcher = _RecordingDispatcher()
    layer = _layer(dispatcher)
    flat = torch.randn(9, 16, dtype=torch.float64)  # odd count exercises the ragged second chunk
    experts = torch.randint(0, 8, (9, 4))
    weights = torch.rand(9, 4, dtype=torch.float64)

    dispatcher.calls.clear()
    chunked = EPMoELayerBase._dispatch_compute_combine_two_chunk(layer, flat, experts, weights, flat.dtype)

    dispatcher.calls.clear()
    serial = _serial_reference(layer, flat, experts, weights, flat.dtype)

    assert torch.equal(chunked, serial)
    assert chunked.dtype == serial.dtype


def test_two_chunk_issue_order_stages_dispatch_b_before_experts_a():
    dispatcher = _RecordingDispatcher()
    layer = _layer(dispatcher)
    flat = torch.randn(8, 4)
    experts = torch.randint(0, 8, (8, 2))
    weights = torch.rand(8, 2)

    EPMoELayerBase._dispatch_compute_combine_two_chunk(layer, flat, experts, weights, flat.dtype)

    assert dispatcher.calls == [
        ("dispatch", 0),  # chunk A's all-to-all issues first, on the main stream
        ("dispatch", 1),  # chunk B's queues behind it, on the side stream
        ("compute", None),  # chunk A's GEMMs run while B's all-to-all is in flight
        ("combine", 0),  # A's combine queues behind B's dispatch on the comm stream
        ("compute", None),  # B's GEMMs run while A's combine is in flight
        ("combine", 1),
    ]


def test_two_chunk_dispatches_see_the_split_halves():
    dispatcher = _RecordingDispatcher()
    seen = []
    layer = _layer(dispatcher)
    real_dispatch = dispatcher.dispatch

    def dispatch(x, topk_idx, topk_weights, *, owner, chunk=None, ensured=False):
        seen.append((chunk, x.clone(), topk_weights.clone()))
        return real_dispatch(x, topk_idx, topk_weights, owner=owner, chunk=chunk, ensured=ensured)

    dispatcher.dispatch = dispatch
    flat = torch.arange(15, dtype=torch.float64).view(5, 3)
    experts = torch.randint(0, 8, (5, 2))
    weights = torch.arange(10, dtype=torch.float64).view(5, 2)

    EPMoELayerBase._dispatch_compute_combine_two_chunk(layer, flat, experts, weights, flat.dtype)

    assert [c for c, _, _ in seen] == [0, 1]
    assert seen[0][1].shape[0] == 2 and seen[1][1].shape[0] == 3
    assert torch.equal(seen[0][1], flat[:2])
    assert torch.equal(seen[1][1], flat[2:])
    assert torch.equal(seen[0][2], weights[:2])
    assert torch.equal(seen[1][2], weights[2:])


def test_recompute_slots_are_keyed_per_chunk():
    owner = object()
    scope = RecomputeScope()
    with scope:
        assert active_recompute_scope() is scope
        a = scope.slot(owner, "dispatch.0")
        b = scope.slot(owner, "dispatch.1")
        a["tag"] = "a"
        b["tag"] = "b"
        assert a is not b
    with scope:
        assert scope.is_recompute
        assert scope.slot(owner, "dispatch.0")["tag"] == "a"
        assert scope.slot(owner, "dispatch.1")["tag"] == "b"


def test_use_two_chunk_gate_requires_cuda_and_a_group_min():
    dispatcher = _RecordingDispatcher()
    layer = _layer(dispatcher)
    flat = torch.randn(8, 4)  # CPU tensor

    # CPU: never chunk, whatever the group-min says.
    assert not EPMoELayerBase._use_two_chunk(layer, flat, num_topk=2)
    # ep_size <= 1 (noop dispatcher): never chunk.
    dispatcher.ep_size = 1
    assert not EPMoELayerBase._use_two_chunk(layer, flat, num_topk=2)
