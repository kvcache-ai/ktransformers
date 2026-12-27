# SPDX-License-Identifier: Apache-2.0
"""LoRA Experts adapters saved as adapter_model.bin load and round-trip intact."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
import safetensors
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")

from kt_kernel.sft.artifacts import (
    KT_ADAPTER_MANIFEST_NAME,
    load_kt_adapter_artifacts,
    save_kt_adapter_artifacts,
)
from kt_kernel.sft import lora as lora_module
from kt_kernel.sft.lora import (
    LoRAExperts,
    kt_adapt_peft_lora,
    load_lora_experts_from_adapter,
    save_lora_experts_to_adapter,
)

HIDDEN = 4
INTERMEDIATE = 3
PREFIX = "base_model.model.model.layers.0.mlp.lora_experts.0"
SECOND_PREFIX = "base_model.model.model.layers.0.mlp.lora_experts.1"
ATTENTION_KEY = "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"


def _lora_experts():
    return LoRAExperts(
        num_experts=2,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        device="cpu",
        dtype=torch.float32,
    )


def _model_and_wrapper():
    model = nn.Module()
    wrapper = SimpleNamespace(layer_idx=0, lora_experts=_lora_experts())
    model._kt_wrappers = [wrapper]
    return model, wrapper


def _set_expert_weights(wrapper, gate, up, down, expert_idx=0):
    expert = wrapper.lora_experts.experts[expert_idx]
    expert.le_gate.weight.data.fill_(gate)
    expert.le_up.weight.data.fill_(up)
    expert.le_down.weight.data.fill_(down)


def _assert_expert_weights(wrapper, gate, up, down, expert_idx=0):
    expert = wrapper.lora_experts.experts[expert_idx]
    assert torch.equal(expert.le_gate.weight, torch.full((INTERMEDIATE, HIDDEN), gate))
    assert torch.equal(expert.le_up.weight, torch.full((INTERMEDIATE, HIDDEN), up))
    assert torch.equal(expert.le_down.weight, torch.full((HIDDEN, INTERMEDIATE), down))


class _Backend:
    def __init__(self):
        self.initialized = None

    def init_lora_weights(self, **buffers):
        self.initialized = buffers


def _fused_model():
    model = nn.Module()
    model.config = SimpleNamespace(name_or_path="/models/base", _name_or_path="/models/base")
    model._kt_expert_weight_format = "bf16"
    wrapper = nn.Module()
    wrapper.layer_idx = 0
    wrapper.moe_config = SimpleNamespace(
        expert_num=1,
        intermediate_size=2,
        weight_names=("gate_proj", "up_proj", "down_proj"),
    )
    wrapper.hidden_size = 2
    wrapper._experts_attr = "experts"
    wrapper.experts = nn.ModuleList()
    wrapper._use_fused_expert_lora = True
    wrapper._fused_experts = False
    wrapper._lora_rank = 1
    wrapper._lora_alpha = 2.0
    wrapper._kt_expert_weight_format = "bf16"
    wrapper._uses_authoritative_optimizer_grads = False
    wrapper._full_weight_grad = False
    wrapper.lora_experts = _lora_experts()
    _set_expert_weights(wrapper, 11.0, 12.0, 13.0)
    wrapper.wrapper = _Backend()
    model.layers = nn.ModuleList([wrapper])
    model._kt_wrappers = [wrapper]
    return model, wrapper


def test_load_lora_experts_from_bin_adapter(tmp_path):
    model, wrapper = _model_and_wrapper()
    torch.save(
        {
            ATTENTION_KEY: torch.full((2, HIDDEN), 7.0),
            f"{PREFIX}.le_gate.weight": torch.full((INTERMEDIATE, HIDDEN), 1.0),
            f"{PREFIX}.le_up.weight": torch.full((INTERMEDIATE, HIDDEN), 2.0),
            f"{PREFIX}.le_down.weight": torch.full((HIDDEN, INTERMEDIATE), 3.0),
        },
        tmp_path / "adapter_model.bin",
    )

    load_lora_experts_from_adapter(model, str(tmp_path))

    _assert_expert_weights(wrapper, 1.0, 2.0, 3.0)


def test_load_lora_experts_prefers_safetensors_adapter(tmp_path):
    model, wrapper = _model_and_wrapper()
    torch.save(
        {
            f"{PREFIX}.le_gate.weight": torch.full((INTERMEDIATE, HIDDEN), -1.0),
            f"{PREFIX}.le_up.weight": torch.full((INTERMEDIATE, HIDDEN), -1.0),
            f"{PREFIX}.le_down.weight": torch.full((HIDDEN, INTERMEDIATE), -1.0),
        },
        tmp_path / "adapter_model.bin",
    )
    save_file(
        {
            f"{PREFIX}.le_gate.weight": torch.full((INTERMEDIATE, HIDDEN), 4.0),
            f"{PREFIX}.le_up.weight": torch.full((INTERMEDIATE, HIDDEN), 5.0),
            f"{PREFIX}.le_down.weight": torch.full((HIDDEN, INTERMEDIATE), 6.0),
        },
        str(tmp_path / "adapter_model.safetensors"),
    )

    load_lora_experts_from_adapter(model, str(tmp_path))

    _assert_expert_weights(wrapper, 4.0, 5.0, 6.0)


def test_load_lora_experts_fetches_only_matching_safetensors_tensors(tmp_path, monkeypatch):
    model, wrapper = _model_and_wrapper()
    tensors = {
        ATTENTION_KEY: torch.full((2, HIDDEN), 7.0),
        "base_model.model.model.layers.0.self_attn.v_proj.lora_B.weight": torch.full((HIDDEN, 2), 8.0),
        f"{PREFIX}.le_gate.weight": torch.full((INTERMEDIATE, HIDDEN), 1.0),
        f"{PREFIX}.le_up.weight": torch.full((INTERMEDIATE, HIDDEN), 2.0),
        f"{PREFIX}.le_down.weight": torch.full((HIDDEN, INTERMEDIATE), 3.0),
    }
    save_file(tensors, str(tmp_path / "adapter_model.safetensors"))
    accessed = []

    class _FakeSafeOpen:
        def __init__(self, path, framework="pt"):
            assert path == str(tmp_path / "adapter_model.safetensors")
            assert framework == "pt"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return list(tensors)

        def get_tensor(self, key):
            accessed.append(key)
            return tensors[key]

    monkeypatch.setattr(safetensors, "safe_open", lambda path, framework="pt": _FakeSafeOpen(path, framework))

    load_lora_experts_from_adapter(model, str(tmp_path))

    assert sorted(accessed) == [
        f"{PREFIX}.le_down.weight",
        f"{PREFIX}.le_gate.weight",
        f"{PREFIX}.le_up.weight",
    ]
    _assert_expert_weights(wrapper, 1.0, 2.0, 3.0)


def test_save_lora_experts_preserves_bin_adapter_format(tmp_path):
    model, wrapper = _model_and_wrapper()
    torch.save(
        {
            ATTENTION_KEY: torch.full((2, HIDDEN), 7.0),
            f"{PREFIX}.le_gate.weight": torch.full((INTERMEDIATE, HIDDEN), 1.0),
            f"{PREFIX}.le_up.weight": torch.full((INTERMEDIATE, HIDDEN), 2.0),
            f"{PREFIX}.le_down.weight": torch.full((HIDDEN, INTERMEDIATE), 3.0),
        },
        tmp_path / "adapter_model.bin",
    )
    _set_expert_weights(wrapper, 11.0, 12.0, 13.0)
    _set_expert_weights(wrapper, 21.0, 22.0, 23.0, expert_idx=1)

    save_lora_experts_to_adapter(model, str(tmp_path))

    assert sorted(path.name for path in tmp_path.iterdir()) == ["adapter_model.bin"]
    state = torch.load(tmp_path / "adapter_model.bin", map_location="cpu", weights_only=True)
    assert torch.equal(state[ATTENTION_KEY], torch.full((2, HIDDEN), 7.0))
    assert torch.equal(state[f"{PREFIX}.le_gate.weight"], torch.full((INTERMEDIATE, HIDDEN), 11.0))
    assert torch.equal(state[f"{PREFIX}.le_up.weight"], torch.full((INTERMEDIATE, HIDDEN), 12.0))
    assert torch.equal(state[f"{PREFIX}.le_down.weight"], torch.full((HIDDEN, INTERMEDIATE), 13.0))
    assert torch.equal(state[f"{SECOND_PREFIX}.le_gate.weight"], torch.full((INTERMEDIATE, HIDDEN), 21.0))
    assert torch.equal(state[f"{SECOND_PREFIX}.le_up.weight"], torch.full((INTERMEDIATE, HIDDEN), 22.0))
    assert torch.equal(state[f"{SECOND_PREFIX}.le_down.weight"], torch.full((HIDDEN, INTERMEDIATE), 23.0))

    restored_model, restored_wrapper = _model_and_wrapper()
    load_lora_experts_from_adapter(restored_model, str(tmp_path))
    _assert_expert_weights(restored_wrapper, 11.0, 12.0, 13.0)
    _assert_expert_weights(restored_wrapper, 21.0, 22.0, 23.0, expert_idx=1)


def test_save_lora_experts_keeps_safetensors_adapter_format(tmp_path):
    model, wrapper = _model_and_wrapper()
    save_file(
        {ATTENTION_KEY: torch.full((2, HIDDEN), 7.0)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    _set_expert_weights(wrapper, 11.0, 12.0, 13.0)

    save_lora_experts_to_adapter(model, str(tmp_path))

    assert sorted(path.name for path in tmp_path.iterdir()) == ["adapter_model.safetensors"]
    state = load_file(str(tmp_path / "adapter_model.safetensors"))
    assert torch.equal(state[ATTENTION_KEY], torch.full((2, HIDDEN), 7.0))
    assert torch.equal(state[f"{PREFIX}.le_gate.weight"], torch.full((INTERMEDIATE, HIDDEN), 11.0))


def test_kt_adapter_manifest_roundtrips_bin_standard_adapter(tmp_path, monkeypatch):
    monkeypatch.setattr(lora_module, "_distributed_rank_world_size", lambda: (0, 1))
    model, wrapper = _fused_model()
    kt_adapt_peft_lora(model)
    output = tmp_path / "adapter"
    output.mkdir()
    (output / "adapter_config.json").write_text('{"r": 1}\n', encoding="utf-8")
    torch.save(
        {ATTENTION_KEY: torch.full((2, HIDDEN), 7.0)},
        output / "adapter_model.bin",
    )

    saved = save_kt_adapter_artifacts(model, output)

    assert sorted(path.name for path in output.iterdir()) == [
        "adapter_config.json",
        "adapter_model.bin",
        "fused_expert_lora.safetensors",
        KT_ADAPTER_MANIFEST_NAME,
    ]
    standard = [
        name for name in saved.payload["artifacts"] if name in ("adapter_model.safetensors", "adapter_model.bin")
    ]
    assert standard == ["adapter_model.bin"]

    for expert in wrapper.lora_experts.experts:
        expert.le_gate.weight.data.zero_()
        expert.le_up.weight.data.zero_()
        expert.le_down.weight.data.zero_()
    loaded = load_kt_adapter_artifacts(model, output)

    assert loaded.payload == saved.payload
    _assert_expert_weights(wrapper, 11.0, 12.0, 13.0)
