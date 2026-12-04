#!/usr/bin/env python
"""The weight push marks tensors it made for the send ``owned``, so the client adopts them instead of copying a
second full-size snapshot; a tensor that still aliases the live weight keeps the copy."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.runtime.consensus import DeferredRankFailure
from halo.trainers.grpo.rollout.weight_push import _HubForwarder, _send_dense_weights
from halo.weight_sync.clients.vllm import VLLMWeightSyncClient
from halo.weight_sync.pool import WeightSyncPool
from tests.common.weight_sync import Wire, offline_client


class _RecordingSender:
    def __init__(self):
        self.sent: list[tuple[str, torch.Tensor, bool]] = []

    def scope_co_load_groups(self, module_names) -> None: ...

    def update_named_param(self, name, weights, *, owned: bool = False) -> None:
        self.sent.append((name, weights, owned))

    def finish_weight_update(self) -> None: ...

    def abort_weight_update(self) -> None: ...


class _RecordingForwarder:
    def __init__(self):
        self.sent: list[tuple[str, torch.Tensor, dict]] = []
        self.flushed = 0

    def send(self, name, tensor, **kwargs) -> None:
        self.sent.append((name, tensor, kwargs))

    def flush(self) -> None:
        self.flushed += 1


def _bare_pool() -> tuple[WeightSyncPool, VLLMWeightSyncClient]:
    pool = WeightSyncPool(
        server_configs=[{"url": "http://server0:8000", "group_port": 51216}],
        connection_timeout=0.0,
        client_cls=VLLMWeightSyncClient,
        base_group_port=51216,
    )
    client = Wire().attach(offline_client(VLLMWeightSyncClient))
    pool._clients = [client]
    pool._initialized = True
    return pool, client


def test_owned_snapshot_is_adopted_not_copied():
    pool, client = _bare_pool()
    weights = torch.randn(4, 4)
    pool.update_named_param("w", weights, owned=True)
    _, stored = client._param_buffer[0]
    assert stored is weights, "an owned contiguous snapshot copied anyway"


def test_unowned_snapshot_still_copies():
    pool, client = _bare_pool()
    weights = torch.randn(4, 4)
    pool.update_named_param("w", weights)
    _, stored = client._param_buffer[0]
    assert stored is not weights and stored.data_ptr() != weights.data_ptr()


def test_owned_noncontiguous_still_copies():
    pool, client = _bare_pool()
    weights = torch.randn(4, 4).t()
    pool.update_named_param("w", weights, owned=True)
    _, stored = client._param_buffer[0]
    assert stored is not weights and stored.is_contiguous()


def test_forwarder_passes_owned_to_the_client():
    client = _RecordingSender()
    forwarder = _HubForwarder(
        client=client,
        model=nn.Linear(4, 4),
        ep_layers={},
        peft_prefix=None,
        guard=DeferredRankFailure("test"),
    )
    forwarder.send("w0", torch.zeros(4), owned=True)
    forwarder.send("w1", torch.zeros(4))
    assert [flag for _, _, flag in client.sent] == [True, False]


def test_dense_push_marks_only_fresh_tensors_owned(monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 4))
    forwarder = _RecordingForwarder()
    _send_dense_weights(model, {}, forwarder, {})
    # Plain params alias the live weight: every send must keep the snapshotting copy.
    assert [kwargs["owned"] for _, _, kwargs in forwarder.sent] == [False, False, False, False]

    forwarder = _RecordingForwarder()
    monkeypatch.setattr(
        "halo.trainers.grpo.rollout.weight_push.lora_folded_data",
        lambda param, folds: param.data.clone(),
    )
    _send_dense_weights(model, {}, forwarder, {})
    assert all(kwargs["owned"] for _, _, kwargs in forwarder.sent), "a tensor made for the push was not marked owned"


# --- batched Shard(0) gathers -------------------------------------------------------

import pytest
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

import halo.trainers.grpo.rollout.weight_push as wp


@pytest.fixture(scope="module")
def mesh1():
    dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29531", world_size=1, rank=0)
    mesh = init_device_mesh("cpu", (1,))
    yield mesh
    dist.destroy_process_group()


def _dt(t: torch.Tensor, mesh) -> DTensor:
    return DTensor.from_local(t, mesh, [Shard(0)], run_check=False)


class _FakeDT:
    """Just what _shard0_full_tensors reads: a local shard view and the global shape."""

    def __init__(self, local: torch.Tensor, shape: torch.Size):
        self._local = local
        self.shape = shape

    def to_local(self) -> torch.Tensor:
        return self._local


def test_shard0_batchable(mesh1):
    group = mesh1.get_group()
    dt = _dt(torch.randn(4, 3), mesh1)
    assert wp._shard0_batchable(dt, group, None)
    assert wp._shard0_batchable(dt, None, None)
    assert wp._shard0_batchable(dt, group, torch.float32)
    # A batch already holding another dtype refuses — torch.cat cannot promote.
    assert not wp._shard0_batchable(dt, group, torch.float64)
    assert not wp._shard0_batchable(torch.randn(4, 3), None, None)
    rep = DTensor.from_local(torch.randn(4), mesh1, [torch.distributed.tensor.Replicate()], run_check=False)
    assert not wp._shard0_batchable(rep, None, None)


def test_shard0_batchable_refuses_uneven_dim0():
    # A Shard(0) whose global dim-0 does not divide by the mesh size gives ranks uneven to_local() shards —
    # the all-gather would get different input sizes per rank. Exercised with a stub mesh since a real
    # multi-rank mesh needs a multi-rank world.
    class _Mesh:
        ndim = 1

        def size(self):
            return 6

        def get_group(self):
            return None

    class _DT:
        def __init__(self, rows):
            self.shape = torch.Size([rows, 4])
            self.device_mesh = _Mesh()
            self.placements = [Shard(0)]
            self.dtype = torch.float32

    # The gate checks isinstance(DTensor) first, so stub it by patching the class in.
    real = wp.DTensor
    try:
        wp.DTensor = _DT
        assert not wp._shard0_batchable(_DT(64), None, None)  # 64 % 6 != 0
        assert wp._shard0_batchable(_DT(66), None, None)  # 66 % 6 == 0
    finally:
        wp.DTensor = real


def test_shard0_full_tensors_trim_padding_and_keep_rank_order(monkeypatch):
    # Simulate world=3: two rows per padded shard, five global rows — rank 2's second row is padding.
    local = torch.arange(2 * 3, dtype=torch.float32).reshape(2, 3)
    monkeypatch.setattr(wp, "all_gather_cat", lambda t, dim, group, ws: torch.cat([t + 1000 * r for r in range(ws)]))
    dt = _FakeDT(local, torch.Size([5, 3]))
    ((name, full),) = list(wp._shard0_full_tensors([("w", dt)], None, 3))
    assert name == "w"
    expected = torch.cat([local, local + 1000, local + 2000])[:5]
    assert torch.equal(full, expected), "rows must come out in group-rank order, padding trimmed"


class _DTParam:
    """A param stand-in whose ``.data`` is a ``Shard(0)`` DTensor — assigning a DTensor to a real
    ``nn.Parameter``'s ``.data`` unwraps it, so the batch-path tests feed these through a stub
    ``_dense_params``."""

    def __init__(self, data):
        self.data = data


def _shard0_stubs(model, mesh, monkeypatch):
    """Feed ``_send_dense_weights`` stub params whose ``.data`` is a Shard(0) DTensor; folds pass it through."""
    dts = {name: _dt(param.data, mesh) for name, param in model.named_parameters()}
    stubs = {name: _DTParam(dt) for name, dt in dts.items()}
    monkeypatch.setattr(wp, "_dense_params", lambda m, ep_layers: iter(stubs.items()))
    monkeypatch.setattr(wp, "lora_folded_data", lambda param, folds: param.data)
    return dts


def test_dense_push_batches_shard0_into_one_gather(mesh1, monkeypatch):
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    dts = _shard0_stubs(model, mesh1, monkeypatch)
    calls = []
    monkeypatch.setattr(wp, "all_gather_cat", lambda t, dim, group, ws: (calls.append(t.numel()), t)[1])
    forwarder = _RecordingForwarder()
    _send_dense_weights(model, {}, forwarder, {})
    assert len(calls) == 1, f"{len(calls)} collects ran, expected one batched gather"
    assert [kwargs["owned"] for _, _, kwargs in forwarder.sent] == [True] * len(forwarder.sent)
    sent = {name: t for name, t, _ in forwarder.sent}
    for name, dt in dts.items():
        assert torch.equal(sent[name], dt.to_local()), f"{name} changed on the wire"


def test_dense_push_splits_batches_at_the_chunk_cap(mesh1, monkeypatch):
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    _shard0_stubs(model, mesh1, monkeypatch)
    monkeypatch.setattr(wp, "WEIGHT_SYNC_CHUNK_BYTES", 80)
    calls = []
    monkeypatch.setattr(wp, "all_gather_cat", lambda t, dim, group, ws: (calls.append(t.numel()), t)[1])
    forwarder = _RecordingForwarder()
    _send_dense_weights(model, {}, forwarder, {})
    # 80-byte cap, 4-byte floats at world 1: the 64-el weight flushes alone, then bias+weight share.
    assert calls == [64, 72, 8], calls
    assert len(forwarder.sent) == 4


def test_dense_push_serial_fallback_between_batches(mesh1, monkeypatch):
    lin, plain = nn.Linear(8, 8), nn.Linear(4, 4)
    model = nn.Sequential(lin, plain)
    stubs = [
        ("0.weight", _DTParam(_dt(lin.weight.data, mesh1))),
        ("0.bias", _DTParam(_dt(lin.bias.data, mesh1))),
        ("1.weight", plain.weight),
        ("1.bias", plain.bias),
    ]
    monkeypatch.setattr(wp, "_dense_params", lambda m, ep_layers: iter(stubs))
    monkeypatch.setattr(wp, "lora_folded_data", lambda param, folds: param.data)
    monkeypatch.setattr(wp, "all_gather_cat", lambda t, dim, group, ws: t)
    forwarder = _RecordingForwarder()
    _send_dense_weights(model, {}, forwarder, {})
    names = [name for name, _, _ in forwarder.sent]
    assert names == ["0.weight", "0.bias", "1.weight", "1.bias"], "send order must stay param order"
    assert forwarder.sent[-1][2]["owned"] is False, "the plain param still aliases its live weight"


def test_dense_push_starts_a_fresh_batch_after_a_dtype_boundary(mesh1, monkeypatch):
    # N2: a dtype that mismatches the open batch closes it but the param itself is still batchable — it
    # must start the next batch, not fall to a serial gather.
    w_a = _dt(torch.randn(4, 4, dtype=torch.float32), mesh1)
    w_b = _dt(torch.randn(4, 4, dtype=torch.float64), mesh1)
    w_c = _dt(torch.randn(4, 4, dtype=torch.float64), mesh1)
    stubs = [("a", _DTParam(w_a)), ("b", _DTParam(w_b)), ("c", _DTParam(w_c))]
    monkeypatch.setattr(wp, "_dense_params", lambda m, ep_layers: iter(stubs))
    monkeypatch.setattr(wp, "lora_folded_data", lambda param, folds: param.data)
    calls = []
    monkeypatch.setattr(wp, "all_gather_cat", lambda t, dim, group, ws: (calls.append(t.numel()), t)[1])
    forwarder = _RecordingForwarder()
    _send_dense_weights(nn.Linear(1, 1), {}, forwarder, {})
    assert calls == [16, 32], calls  # {a} alone on fp32, then {b, c} share one fp64 gather
    assert [name for name, _, _ in forwarder.sent] == ["a", "b", "c"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
