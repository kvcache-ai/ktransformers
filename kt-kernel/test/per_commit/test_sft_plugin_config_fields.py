# SPDX-License-Identifier: Apache-2.0

import importlib
import importlib.machinery
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"


class _DummyExtensionType:
    pass


class _ExtensionModule(ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _DummyExtensionType


def _make_package(name: str, path: Path) -> ModuleType:
    package = ModuleType(name)
    package.__path__ = [str(path)]
    spec = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
    spec.submodule_search_locations = [str(path)]
    package.__spec__ = spec
    return package


def _load_wrapper(monkeypatch):
    package_name = "kt_sft_plugin_fields_under_test"
    kt_kernel = _make_package("kt_kernel", PYTHON_ROOT)
    kt_kernel.__cpu_variant__ = "avx512_bf16"
    extension = _ExtensionModule("kt_kernel_ext")
    extension.__spec__ = importlib.machinery.ModuleSpec("kt_kernel_ext", loader=None)
    kt_kernel.kt_kernel_ext = extension
    monkeypatch.setitem(sys.modules, "kt_kernel", kt_kernel)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext", extension)
    monkeypatch.setitem(sys.modules, package_name, _make_package(package_name, PYTHON_ROOT))
    monkeypatch.setitem(sys.modules, f"{package_name}.sft", _make_package(f"{package_name}.sft", PYTHON_ROOT / "sft"))

    wrapper = importlib.import_module(f"{package_name}.sft.wrapper")
    config = importlib.import_module(f"{package_name}.sft.config")
    monkeypatch.setattr(config, "configure_omp_threads", lambda: 1)

    class _FakeKTransformersPlugin:
        def __init__(self, enabled, kt_config):
            self.enabled = enabled
            self.kt_config = kt_config

    accelerate = _make_package("accelerate", Path())
    accelerate_utils = _make_package("accelerate.utils", Path())
    accelerate_dataclasses = ModuleType("accelerate.utils.dataclasses")
    accelerate_dataclasses.KTransformersPlugin = _FakeKTransformersPlugin
    monkeypatch.setitem(sys.modules, "accelerate", accelerate)
    monkeypatch.setitem(sys.modules, "accelerate.utils", accelerate_utils)
    monkeypatch.setitem(sys.modules, "accelerate.utils.dataclasses", accelerate_dataclasses)
    return wrapper


def test_build_kt_plugin_from_args_forwards_int8_lora_fields(monkeypatch):
    wrapper = _load_wrapper(monkeypatch)
    model_args = SimpleNamespace(
        kt_backend="INT8",
        kt_num_threads=4,
        kt_tp_enabled=True,
        kt_threadpool_count=2,
        kt_max_cache_depth=3,
        kt_num_gpu_experts=0,
        kt_weight_path="/models/weights",
        kt_non_expert_weight_path="/models/non-expert",
        kt_expert_weight_format="int8",
        kt_weight_lifecycle="persistent",
        kt_expert_checkpoint_path=None,
        kt_skip_expert_loading=False,
        kt_share_backward_bb=True,
        kt_force_fused_expert_lora=False,
        kt_use_lora_experts=False,
        kt_lora_expert_num=None,
        kt_lora_expert_intermediate_size=None,
        kt_full_weight_storage="legacy",
        kt_shared_experts_on_cpu=True,
        model_max_length=4096,
        activation_policy={"cpu": "retain", "gpu": "recompute"},
    )
    finetuning_args = SimpleNamespace(
        finetuning_type="lora",
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.0,
    )

    plugin = wrapper._build_kt_plugin_from_args(model_args, finetuning_args)

    assert plugin.enabled is True
    cfg = plugin.kt_config
    assert cfg.kt_backend == "INT8"
    assert cfg.kt_non_expert_weight_path == "/models/non-expert"
    assert cfg.kt_skip_expert_loading is False
    assert cfg.kt_shared_experts_on_cpu is True
    assert cfg.kt_train_mode == "lora"
    assert cfg.kt_lora_rank == 8


def test_build_kt_plugin_from_args_forwards_packed_bf16_fields(monkeypatch):
    wrapper = _load_wrapper(monkeypatch)
    model_args = SimpleNamespace(
        kt_backend="auto",
        kt_num_threads=4,
        kt_tp_enabled=True,
        kt_threadpool_count=2,
        kt_max_cache_depth=3,
        kt_num_gpu_experts=0,
        kt_weight_path=None,
        kt_non_expert_weight_path=None,
        kt_expert_weight_format="bf16",
        kt_weight_lifecycle="persistent",
        kt_expert_checkpoint_path=None,
        kt_skip_expert_loading=None,
        kt_share_backward_bb=False,
        kt_force_fused_expert_lora=False,
        kt_use_lora_experts=False,
        kt_lora_expert_num=None,
        kt_lora_expert_intermediate_size=None,
        kt_full_weight_storage="packed",
        kt_shared_experts_on_cpu=True,
        model_max_length=4096,
        activation_policy={"cpu": "retain", "gpu": "recompute"},
    )
    finetuning_args = SimpleNamespace(
        finetuning_type="full",
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.0,
    )

    plugin = wrapper._build_kt_plugin_from_args(model_args, finetuning_args)

    assert plugin.enabled is True
    cfg = plugin.kt_config
    assert cfg.kt_train_mode == "full"
    assert cfg.kt_lora_rank is None
    assert cfg.kt_full_weight_storage == "packed"
    assert cfg.kt_share_backward_bb is False
    assert cfg.kt_shared_experts_on_cpu is True
