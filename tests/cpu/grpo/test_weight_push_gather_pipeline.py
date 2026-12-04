"""CPU tests for the double-buffered gather pipeline in ``_send_dense_weights``.

One batch's all-gather is issued right after the previous batch's drain, on a side stream on CUDA, so it
overlaps the sends the previous drain leaves in flight. These tests pin the shape that is verifiable
without GPUs: issue/drain order around serial sends, batch boundaries, and unchanged send order and bytes.
"""

from __future__ import annotations

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

import halo.trainers.grpo.rollout.weight_push as wp
from halo.trainers.grpo.rollout.weight_push import _send_dense_weights


@pytest.fixture(scope="module")
def mesh1():
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", world_size=1, rank=0)
    mesh = init_device_mesh("cpu", (1,))
    yield mesh
    dist.destroy_process_group()


def _dt(t: torch.Tensor, mesh) -> DTensor:
    return DTensor.from_local(t, mesh, [Shard(0)], run_check=False)


class _RecordingForwarder:
    def __init__(self):
        self.sent: list[tuple[str, torch.Tensor, dict]] = []

    def send(self, name, tensor, **kwargs):
        self.sent.append((name, tensor, kwargs))

    def flush(self):
        pass


class _DTParam:
    """A param stand-in whose ``.data`` is a ``Shard(0)`` DTensor — assigning a DTensor to a real
    ``nn.Parameter``'s ``.data`` unwraps it, so the batch-path tests feed these through a stub
    ``_dense_params``."""

    def __init__(self, data):
        self.data = data


def test_gather_prefetches_across_a_serial_gap(mesh1, monkeypatch):
    # Params interleave serial -> batch -> serial -> batch -> serial; the second batch's all-gather must
    # be issued before the serial sends that separate the two batches, so it flies through them.
    model = nn.Sequential(*[nn.Linear(2, 2) for _ in range(4)])
    dts = {
        "1.weight": _dt(model[1].weight.data, mesh1),
        "1.bias": _dt(model[1].bias.data, mesh1),
        "3.weight": _dt(model[3].weight.data, mesh1),
    }
    stubs = [(name, _DTParam(dts[name]) if name in dts else param) for name, param in model.named_parameters()]
    monkeypatch.setattr(wp, "_dense_params", lambda m, ep_layers: iter(stubs))
    monkeypatch.setattr(wp, "lora_folded_data", lambda param, folds: param.data)
    events = []

    def gather(t, dim, group, ws):
        events.append(("gather", t.numel()))
        return t

    monkeypatch.setattr(wp, "all_gather_cat", gather)
    forwarder = _RecordingForwarder()
    orig_send = forwarder.send
    forwarder.send = lambda name, tensor, **kw: (events.append(("send", name)), orig_send(name, tensor, **kw))

    _send_dense_weights(model, {}, forwarder, {})

    assert events == [
        ("gather", 6),  # batch {1.weight, 1.bias} issued before anything sends
        ("send", "0.weight"),
        ("send", "0.bias"),
        ("send", "1.weight"),
        ("send", "1.bias"),
        ("gather", 4),  # batch {3.weight} issued before 2.*'s serial sends — the prefetch
        ("send", "2.weight"),
        ("send", "2.bias"),
        ("send", "3.weight"),
        ("send", "3.bias"),
    ]


def test_pipeline_send_order_and_bytes_match_serial_reference(mesh1, monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4), nn.Linear(2, 2))
    dts = {
        "0.weight": _dt(model[0].weight.data, mesh1),
        "1.weight": _dt(model[1].weight.data, mesh1),
    }
    stubs = [(name, _DTParam(dts[name]) if name in dts else param) for name, param in model.named_parameters()]
    monkeypatch.setattr(wp, "_dense_params", lambda m, ep_layers: iter(stubs))
    monkeypatch.setattr(wp, "lora_folded_data", lambda param, folds: param.data)
    monkeypatch.setattr(wp, "all_gather_cat", lambda t, dim, group, ws: t)
    forwarder = _RecordingForwarder()

    _send_dense_weights(model, {}, forwarder, {})

    names = [name for name, _, _ in forwarder.sent]
    assert names == [name for name, _ in model.named_parameters()], "send order must stay param order"
    sent = {name: t for name, t, _ in forwarder.sent}
    for name, param in model.named_parameters():
        expected = dts[name].to_local() if name in dts else param.data
        assert torch.equal(sent[name], expected), f"{name} changed on the wire"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
