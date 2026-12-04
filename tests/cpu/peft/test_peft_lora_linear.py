#!/usr/bin/env python
"""The fused PEFT LoRA ``Linear``: PEFT's output and every gradient in fp64 without dropout and, with dropout, through
the same mask; and the adapters it takes, leaving every other case to PEFT's forward."""

import pytest
import torch
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import layer as lora_layer
from torch import nn

from halo.configs.script_arguments import ModelArguments
from halo.model_loading.parallel.peft_setup import build_peft_config, build_peft_model
from halo.models import peft_lora_linear
from tests.common.fake_cuda import CudaLike

IN, OUT, RANK, SCALE = 24, 40, 4, 2.5


def _layer(dtype=torch.float64, *, dropout=0.0, dora=False):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(IN, OUT, bias=True)).to(dtype)
    config = LoraConfig(r=RANK, lora_alpha=RANK * SCALE, lora_dropout=dropout, target_modules=["0"], use_dora=dora)
    peft = get_peft_model(model, config)
    layer = peft.base_model.model[0]
    for name in ("lora_A", "lora_B"):
        nn.init.normal_(getattr(layer, name)["default"].weight, std=0.5)
    return layer


def _grads(layer, x, forward):
    for p in layer.parameters():
        p.grad = None
    leaf = x.clone().requires_grad_(True)
    out = forward(leaf)
    (out * torch.linspace(-1, 1, out.numel(), dtype=out.dtype).view_as(out)).sum().backward()
    return [out.detach(), leaf.grad, layer.lora_A["default"].weight.grad, layer.lora_B["default"].weight.grad]


def _fused(layer, p):
    base = layer.base_layer
    a, b = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    return lambda x: peft_lora_linear._LoraLinear.apply(x, base.weight, base.bias, a, b, layer.scaling["default"], p)


def test_without_dropout_it_is_peft_in_fp64():
    layer = _layer()
    x = torch.randn(2, 5, IN, dtype=torch.float64)
    got = _grads(layer, x, _fused(layer, 0.0))
    want = _grads(layer, x, lambda t: peft_lora_linear.UPSTREAM_LORA_LINEAR_FORWARD(layer, t))
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-12, atol=1e-12)


def test_with_dropout_it_is_peft_on_the_same_mask(monkeypatch):
    p = 0.3
    layer = _layer(dropout=p)
    masks = []

    def recording(rows, prob, train):
        out, mask = torch.ops.aten.native_dropout(rows, prob, train)
        masks.append(mask)
        return out, mask

    monkeypatch.setattr(peft_lora_linear, "_dropout", recording)
    x = torch.randn(2, 5, IN, dtype=torch.float64)
    got = _grads(layer, x, _fused(layer, p))
    mask = masks[0].view(x.shape)
    base, a, b = layer.base_layer, layer.lora_A["default"].weight, layer.lora_B["default"].weight

    def eager(t):
        return base(t) + ((t * mask / (1 - p)) @ a.t() @ b.t()) * layer.scaling["default"]

    want = _grads(layer, x, eager)
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-12, atol=1e-12)


def _takes(layer, x=None) -> str | None:
    x = torch.zeros(1, 2, IN, dtype=torch.float32).as_subclass(CudaLike) if x is None else x
    return peft_lora_linear._fused_adapter(layer, x, (), {})


def test_a_frozen_linear_base_with_one_adapter_is_fused():
    layer = _layer(torch.float32, dropout=0.1)
    assert _takes(layer) == "default"


@pytest.mark.parametrize("autocast", [True, False])
def test_fp32_adapters_over_a_bf16_base_are_fused_only_under_bf16_autocast(autocast, monkeypatch):
    """PEFT's default upcast adapters, as the bf16 mixed-precision trainers run them."""
    layer = _layer(torch.float32)
    layer.base_layer.to(torch.bfloat16)
    monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: autocast)
    monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type: torch.bfloat16)
    x = torch.zeros(1, 2, IN, dtype=torch.bfloat16).as_subclass(CudaLike)
    assert _takes(layer, x) == ("default" if autocast else None)


@pytest.mark.parametrize(
    "change",
    ["trainable base", "dora", "disabled", "cpu", "dtype", "autocast"],
)
def test_everything_else_keeps_peft(change, monkeypatch):
    layer = _layer(torch.float32, dora=change == "dora")
    x = None
    if change == "trainable base":
        layer.base_layer.weight.requires_grad_(True)
    if change == "disabled":
        layer.enable_adapters(False)
    if change == "cpu":
        x = torch.zeros(1, 2, IN)
    if change == "dtype":
        x = torch.zeros(1, 2, IN, dtype=torch.bfloat16).as_subclass(CudaLike)
    if change == "autocast":
        monkeypatch.setattr(torch, "is_autocast_enabled", lambda device_type: True)
        monkeypatch.setattr(torch, "get_autocast_dtype", lambda device_type: torch.bfloat16)
    assert _takes(layer, x) is None


def test_the_peft_config_build_installs_the_patch(monkeypatch):
    """The SFT route: the trainer wraps with TRL's own get_peft_model, after halo built the config."""
    monkeypatch.setattr(lora_layer.Linear, "forward", peft_lora_linear.UPSTREAM_LORA_LINEAR_FORWARD)
    model = nn.Sequential(nn.Linear(IN, OUT))
    build_peft_config(model, ModelArguments(use_peft=True, lora_r=RANK, lora_target_modules=["0"]))
    assert lora_layer.Linear.forward is peft_lora_linear._lora_linear_forward


def test_the_peft_build_installs_the_patch(monkeypatch):
    monkeypatch.setattr(lora_layer.Linear, "forward", peft_lora_linear.UPSTREAM_LORA_LINEAR_FORWARD)
    model = nn.Sequential(nn.Linear(IN, OUT))
    build_peft_model(model, LoraConfig(r=RANK, target_modules=["0"]), type("Args", (), {})())
    assert lora_layer.Linear.forward is peft_lora_linear._lora_linear_forward


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
