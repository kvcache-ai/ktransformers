# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

_TEST_ROOT = os.path.join(os.path.dirname(__file__), "..")
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"
PACKAGE_NAME = "kt_sft_wrapper_unwrapping_under_test"
if PACKAGE_NAME not in sys.modules:
    _package = ModuleType(PACKAGE_NAME)
    _package.__path__ = [str(SFT_PATH)]
    sys.modules[PACKAGE_NAME] = _package


def _load_sft_module(filename: str):
    name = f"{PACKAGE_NAME}.{Path(filename).stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SFT_PATH / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_load_sft_module("config.py")
_load_sft_module("dist_utils.py")
_load_sft_module("arch.py")
_load_sft_module("backend.py")
_load_sft_module("weight_manifest.py")
_load_sft_module("weights.py")
profiler = _load_sft_module("profiler.py")
lora = _load_sft_module("lora.py")
artifacts = _load_sft_module("artifacts.py")


class _FakeDDP(torch.nn.Module):
    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self.module = module


class _FakeFSDP1(torch.nn.Module):
    """Emulates FSDP1's _fsdp_wrapped_module + module property + __getattr__ delegation."""

    def __init__(self, module: torch.nn.Module):
        super().__init__()
        self._fsdp_wrapped_module = module

    @property
    def module(self) -> torch.nn.Module:
        return self._fsdp_wrapped_module

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._fsdp_wrapped_module, name)


class _FakePeftContainer(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model


class _FakePeft(torch.nn.Module):
    """Emulates PeftModel's nn.Module base_model.model tree + __getattr__ delegation."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.base_model = _FakePeftContainer(model)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model.model, name)


class _FakeTRL(torch.nn.Module):
    def __init__(self, pretrained_model: torch.nn.Module):
        super().__init__()
        self.pretrained_model = pretrained_model


class _FakeMoe:
    def __init__(self):
        self.reset_calls = 0
        self.get_reset_values: list[bool] = []

    def get_profile_stats(self, reset: bool = False):
        self.get_reset_values.append(reset)
        return {
            "layer_idx": 3,
            "tp_count": 1,
            "wrapper.enabled": 1,
            "wrapper.tokens": 8,
            "wrapper.forward.total.total_ns": 1_000_000,
            "wrapper.forward.total.calls": 1,
        }

    def reset_profile_stats(self):
        self.reset_calls += 1


class _FakeBackend:
    def __init__(self, *, authoritative: bool = False):
        self._uses_authoritative_optimizer_grads = authoritative
        self._base_weights_dirty = False
        self.init_lora_calls = 0
        self.release_grad_calls = 0
        self.validate_grad_calls = 0
        self.registered_grads: dict[str, tuple[torch.nn.Parameter, torch.Tensor]] = {}
        self.lora_alpha = 16
        self.moe = _FakeMoe()

    def init_lora_weights(self, **kwargs):
        self.init_lora_calls += 1

    def register_authoritative_optimizer_grad(self, name, param, grad_buf):
        self.registered_grads[name] = (param, grad_buf)

    def release_authoritative_optimizer_grads(self):
        self.release_grad_calls += 1

    def validate_authoritative_optimizer_grad_state(self):
        self.validate_grad_calls += 1


class _FakeExperts(torch.nn.Module):
    def __init__(self):
        super().__init__()
        placeholder = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
        placeholder._kt_zero_storage = True
        placeholder._kt_original_shape = (2, 12, 4)
        self.gate_up_proj = placeholder


class _FakeKTWrapper(torch.nn.Module):
    def __init__(
        self,
        *,
        authoritative: bool = False,
        full_weight_grad: bool = False,
        with_lora_experts: bool = False,
    ):
        super().__init__()
        self._is_kt_moe_wrapper = True
        self.layer_idx = 0
        self.moe_config = SimpleNamespace(
            expert_num=2,
            hidden_size=4,
            intermediate_size=6,
            weight_names=("gate_proj", "up_proj", "down_proj"),
        )
        self.num_experts = 2
        self.hidden_size = 4
        self.intermediate_size = 6
        self.experts = _FakeExperts()
        self._experts_attr = "experts"
        self._use_fused_expert_lora = True
        self._fused_experts = True
        self._lora_rank = 2
        self._lora_alpha = 16
        self._uses_authoritative_optimizer_grads = authoritative
        self._full_weight_grad = full_weight_grad
        self._lora_pointers_dirty = False
        self._kt_expert_weight_format = "bf16"
        self.lora_experts = (
            lora.LoRAExperts(num_experts=2, hidden_size=4, intermediate_size=6, device="cpu", dtype=torch.float32)
            if with_lora_experts
            else None
        )
        self.wrapper = _FakeBackend(authoritative=authoritative)


def _build_fused_lora_base_model(
    *,
    authoritative: bool = False,
    full_weight_grad: bool = False,
    with_lora_experts: bool = False,
):
    wrapper = _FakeKTWrapper(
        authoritative=authoritative,
        full_weight_grad=full_weight_grad,
        with_lora_experts=with_lora_experts,
    )
    base_model = torch.nn.Module()
    base_model.layers = torch.nn.ModuleList([wrapper])
    base_model.config = SimpleNamespace(_name_or_path="/models/fake-moe")
    base_model._kt_wrappers = [wrapper]
    base_model._kt_expert_weight_format = "bf16"
    return base_model, wrapper, wrapper.wrapper


def _make_outer_empty_ddp(model: torch.nn.Module):
    ddp = _FakeDDP(model)
    ddp._kt_wrappers = []
    return ddp


def test_find_kt_wrappers_unwraps_ddp_fsdp_peft_trl_and_cycles():
    marker = [SimpleNamespace(layer_idx=0)]
    inner = torch.nn.Module()
    inner._kt_wrappers = marker

    candidates = [
        inner,
        _FakeDDP(inner),
        _FakeFSDP1(inner),
        _FakePeft(inner),
        _FakeTRL(inner),
        _FakeDDP(_FakePeft(inner)),
        _FakePeft(_FakeDDP(inner)),
        _FakeDDP(_FakeTRL(_FakePeft(inner))),
        _make_outer_empty_ddp(inner),
    ]
    for candidate in candidates:
        assert lora._find_kt_wrappers(candidate) is marker
        assert profiler._find_kt_wrappers(candidate) is marker
        assert artifacts._find_wrappers(candidate) == marker

    # None and leaf empty _kt_wrappers=[] return None / [].
    assert lora._find_kt_wrappers(None) is None
    assert profiler._find_kt_wrappers(None) is None
    assert artifacts._find_wrappers(None) == []

    leaf_empty = torch.nn.Module()
    leaf_empty._kt_wrappers = []
    assert lora._find_kt_wrappers(leaf_empty) is None
    assert profiler._find_kt_wrappers(leaf_empty) is None
    assert artifacts._find_wrappers(leaf_empty) == []

    # Cyclic attribute graphs must terminate cleanly.
    node_a = SimpleNamespace()
    node_b = SimpleNamespace()
    node_a.base_model = node_b
    node_b.model = node_a
    node_a.module = node_a
    node_b.pretrained_model = node_a
    assert lora._find_kt_wrappers(node_a) is None
    assert profiler._find_kt_wrappers(node_a) is None
    assert artifacts._find_wrappers(node_a) == []


@pytest.mark.parametrize(
    ("wrap_fn", "expected_placeholder_prefix"),
    [
        (_FakeDDP, "module."),
        (_FakeFSDP1, "_fsdp_wrapped_module."),
        (_FakePeft, "base_model.model."),
        (lambda m: _FakeDDP(_FakePeft(m)), "module.base_model.model."),
        (_FakeTRL, "pretrained_model."),
        (lambda m: _FakeDDP(_FakeTRL(_FakePeft(m))), "module.pretrained_model.base_model.model."),
    ],
)
def test_wrapped_models_support_lora_adaptation_placeholders_and_pointers(
    monkeypatch,
    wrap_fn,
    expected_placeholder_prefix,
):
    monkeypatch.setattr(lora, "_distributed_rank_world_size", lambda: (0, 1))
    base_model, wrapper, backend = _build_fused_lora_base_model(authoritative=True, full_weight_grad=False)

    # Pre-cache rank-local placeholder FQNs on base_model (as happens during from_pretrained)
    # to ensure __getattr__-delegating wrappers (FSDP1 / PeftModel) do not inherit unprefixed names.
    base_placeholders = lora.get_kt_rank_local_parameter_names(base_model)
    assert base_placeholders == ("layers.0.experts.gate_up_proj",)

    wrapped = wrap_fn(base_model)
    result = lora.kt_adapt_peft_lora(wrapped)
    assert result.adapted_layers == 1
    assert backend.init_lora_calls == 1
    assert result.placeholder_names == (f"{expected_placeholder_prefix}layers.0.experts.gate_up_proj",)
    # Base model cache remains intact.
    assert lora.get_kt_rank_local_parameter_names(base_model) == base_placeholders

    trainable = lora.get_kt_trainable_params(wrapped)
    lora_params = lora.get_kt_lora_params(wrapped)
    named_params = lora.get_kt_named_trainable_params(wrapped)
    assert len(trainable) == 6
    assert len(lora_params) == 6
    assert [name for name, _ in named_params] == [
        "kt.layers.0.experts.fused_lora.gate_lora_a",
        "kt.layers.0.experts.fused_lora.gate_lora_b",
        "kt.layers.0.experts.fused_lora.up_lora_a",
        "kt.layers.0.experts.fused_lora.up_lora_b",
        "kt.layers.0.experts.fused_lora.down_lora_a",
        "kt.layers.0.experts.fused_lora.down_lora_b",
    ]

    wrapper._lora_pointers_dirty = False
    lora.update_kt_lora_pointers(wrapped)
    assert wrapper._lora_pointers_dirty is True
    assert backend.release_grad_calls == 1

    # Verify get_kt_fused_lora_exclude_modules also unwraps wrapped models cleanly.
    exclude = artifacts.get_kt_fused_lora_exclude_modules(
        SimpleNamespace(kt_force_fused_expert_lora=True),
        wrapped,
    )
    assert exclude is not None
    assert f"{expected_placeholder_prefix}layers.0".replace(".", r"\.") in exclude


@pytest.mark.parametrize(
    "wrap_fn",
    [
        lambda m: _FakeDDP(_FakePeft(m)),
        _FakeFSDP1,
        _FakeTRL,
        lambda m: _FakeDDP(_FakeTRL(_FakePeft(m))),
        _make_outer_empty_ddp,
    ],
)
def test_wrapped_model_adapter_artifacts_save_and_load_roundtrip(monkeypatch, tmp_path, wrap_fn):
    monkeypatch.setattr(lora, "_distributed_rank_world_size", lambda: (0, 1))
    base_model, wrapper, _ = _build_fused_lora_base_model(authoritative=False)
    wrapped = wrap_fn(base_model)

    result = lora.kt_adapt_peft_lora(wrapped)
    assert result.adapted_layers == 1
    assert len(wrapper._fused_expert_lora_params) == 6
    with torch.no_grad():
        for idx, param in enumerate(wrapper._fused_expert_lora_params, start=1):
            param.fill_(float(idx))

    output_dir = tmp_path / "adapter"
    output_dir.mkdir()
    (output_dir / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
    save_file(
        {"base_model.model.q_proj.lora_A.weight": torch.ones((2, 4))},
        str(output_dir / "adapter_model.safetensors"),
    )

    saved_manifest = artifacts.save_kt_adapter_artifacts(wrapped, output_dir)
    assert saved_manifest is not None
    assert (output_dir / artifacts.FUSED_EXPERT_LORA_NAME).is_file()
    assert (output_dir / artifacts.KT_ADAPTER_MANIFEST_NAME).is_file()

    with torch.no_grad():
        for param in wrapper._fused_expert_lora_params:
            param.zero_()

    loaded_manifest = artifacts.load_kt_adapter_artifacts(wrapped, output_dir)
    assert loaded_manifest is not None
    for idx, param in enumerate(wrapper._fused_expert_lora_params, start=1):
        torch.testing.assert_close(param, torch.full_like(param, float(idx)))


def test_wrapped_model_lora_experts_named_params_save_load_and_sync(monkeypatch, tmp_path):
    monkeypatch.setattr(lora, "_distributed_rank_world_size", lambda: (0, 1))
    base_model, wrapper, backend = _build_fused_lora_base_model(authoritative=True, with_lora_experts=True)
    ddp_model = _FakeDDP(base_model)

    lora.kt_adapt_peft_lora(ddp_model)
    named = dict(lora.get_kt_named_trainable_params(ddp_model))
    # Registered LoRA expert params carry DDP's module.* prefix; fused params keep virtual kt.* names.
    assert "module.layers.0.lora_experts.experts.0.le_gate.weight" in named
    assert "kt.layers.0.experts.fused_lora.gate_lora_a" in named

    # Save & load lora_experts through DDP wrapper.
    with torch.no_grad():
        wrapper.lora_experts.experts[0].le_gate.weight.fill_(2.5)
    adapter_dir = tmp_path / "lora_experts_adapter"
    adapter_dir.mkdir()
    lora.save_lora_experts_to_adapter(ddp_model, str(adapter_dir))
    with torch.no_grad():
        wrapper.lora_experts.experts[0].le_gate.weight.zero_()
    lora.load_lora_experts_from_adapter(ddp_model, str(adapter_dir))
    torch.testing.assert_close(
        wrapper.lora_experts.experts[0].le_gate.weight,
        torch.full_like(wrapper.lora_experts.experts[0].le_gate.weight, 2.5),
    )

    # sync_kt_lora_gradients validates authoritative grad state through DDP wrapper.
    wrapper._kt_world_size_at_wrap = 2
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    lora.sync_kt_lora_gradients(ddp_model)
    assert backend.validate_grad_calls == 1


def test_wrapped_models_collect_and_reset_sft_profile():
    base_model, _, backend = _build_fused_lora_base_model()
    ddp_peft = _FakeDDP(_FakePeft(base_model))
    trl_model = _FakeTRL(base_model)

    profile = profiler.collect_kt_sft_profile(ddp_peft, reset=True)
    assert profile["enabled"] is True
    assert list(profile["layers"]) == [3]
    assert backend.moe.get_reset_values == [True]

    profiler.reset_kt_sft_profile(trl_model)
    assert backend.moe.reset_calls == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
