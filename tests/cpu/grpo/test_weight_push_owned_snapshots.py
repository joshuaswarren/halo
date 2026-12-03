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
