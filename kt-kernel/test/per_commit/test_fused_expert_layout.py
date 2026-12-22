"""Fused (packed) MoE expert checkpoints come in two orientations.

Qwen3.5 MoE stores ``gate_up_proj`` as [E, 2I, H] and ``down_proj`` as [E, H, I];
Qwen3-VL MoE stores them as [E, H, 2I] and [E, I, H]. Both the BF16 packed loader
and the CPU weight converter must recover the same gate/up/down for either one.
"""

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

KT_KERNEL_DIR = Path(__file__).resolve().parents[2]
E, H, I = 4, 16, 6


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Load the loader by path so the test does not need the compiled extension.
loader_mod = _load_module("_kt_loader_under_test", KT_KERNEL_DIR / "python" / "utils" / "loader.py")


def _reference():
    torch.manual_seed(0)
    gate = torch.randn(E, I, H, dtype=torch.bfloat16)
    up = torch.randn(E, I, H, dtype=torch.bfloat16)
    down = torch.randn(E, H, I, dtype=torch.bfloat16)
    return gate, up, down


def _fused(layout, gate, up, down):
    gate_up = torch.cat([gate, up], dim=1)  # [E, 2I, H]
    if layout == "qwen3_5":
        return gate_up.contiguous(), down.contiguous()
    return gate_up.transpose(1, 2).contiguous(), down.transpose(1, 2).contiguous()


LAYOUTS = ["qwen3_5", "qwen3_vl"]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_split_fused_experts(layout):
    gate, up, down = _reference()
    gate_up_f, down_f = _fused(layout, gate, up, down)
    got_gate, got_up, got_down = loader_mod.split_fused_experts(gate_up_f, down_f)
    assert torch.equal(got_gate, gate)
    assert torch.equal(got_up, up)
    assert torch.equal(got_down, down)


def test_split_fused_experts_rejects_unknown_layout():
    with pytest.raises(ValueError, match="Unrecognized fused expert layout"):
        loader_mod.split_fused_experts(torch.zeros(E, 10, 16), torch.zeros(E, 7, 3))


@pytest.mark.parametrize("layout", LAYOUTS)
def test_bf16_packed_loader(tmp_path, layout):
    gate, up, down = _reference()
    gate_up_f, down_f = _fused(layout, gate, up, down)
    save_file(
        {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up_f,
            "model.language_model.layers.0.mlp.experts.down_proj": down_f,
        },
        str(tmp_path / "model.safetensors"),
    )
    weights = loader_mod.BF16SafeTensorLoader(str(tmp_path)).load_experts("model.layers.0")
    assert len(weights["gate"]) == E
    for e in range(E):
        assert torch.equal(weights["gate"][e], gate[e])
        assert torch.equal(weights["up"][e], up[e])
        assert torch.equal(weights["down"][e], down[e])


def _load_converter(captured):
    """Import scripts/convert_cpu_weights.py with its heavy imports stubbed."""

    class FakeKTMoEWrapper:
        def __init__(self, **kwargs):
            pass

        def load_weights_from_tensors(self, gate_proj, up_proj, down_proj, physical_to_logical_map):
            captured.update(gate=gate_proj.clone(), up=up_proj.clone(), down=down_proj.clone())

    kt_kernel = types.ModuleType("kt_kernel")
    kt_kernel.KTMoEWrapper = FakeKTMoEWrapper
    kt_utils = types.ModuleType("kt_kernel.utils")
    kt_utils.loader = loader_mod
    triton = types.ModuleType("triton")
    triton.jit = lambda fn: fn
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton_language = types.ModuleType("triton.language")
    triton_language.constexpr = object
    triton.language = triton_language
    stubs = {
        "kt_kernel": kt_kernel,
        "kt_kernel.utils": kt_utils,
        "kt_kernel.utils.loader": loader_mod,
        "triton": triton,
        "triton.language": triton_language,
    }
    saved = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        return _load_module("_kt_convert_cpu_weights_under_test", KT_KERNEL_DIR / "scripts" / "convert_cpu_weights.py")
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


@pytest.mark.parametrize("layout", LAYOUTS)
def test_cpu_weight_converter_fused_layout(tmp_path, layout):
    gate, up, down = _reference()
    gate_up_f, down_f = _fused(layout, gate, up, down)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    save_file(
        {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up_f,
            "model.language_model.layers.0.mlp.experts.down_proj": down_f,
        },
        str(model_dir / "model.safetensors"),
    )
    config = {
        "text_config": {
            "num_experts": E,
            "num_experts_per_tok": 2,
            "hidden_size": H,
            "moe_intermediate_size": I,
            "num_hidden_layers": 1,
        }
    }
    (model_dir / "config.json").write_text(json.dumps(config))

    captured = {}
    convert = _load_converter(captured)
    converter = convert.OnlineQuantConverter(
        str(model_dir),
        str(tmp_path / "out"),
        convert.load_model_config(str(model_dir), "bf16"),
        input_type="bf16",
        quant_method="int4",
        merge_to_safetensor=False,
    )
    try:
        layers = converter._find_expert_layers()
        assert converter.layout == "fused"
        converter._convert_layer_experts(0, layers[0])
    finally:
        converter.close()

    assert torch.equal(captured["gate"], gate)
    assert torch.equal(captured["up"], up)
    assert torch.equal(captured["down"], down)
