# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


def _load_amx_module():
    try:
        import kt_kernel  # noqa: F401
        from kt_kernel.sft import amx as amx_mod

        return amx_mod
    except Exception:
        pass

    python_root = Path(__file__).resolve().parents[2] / "python"
    pkg_name = "kt_sft_amx_stale_kt_under_test"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(python_root)]
    sys.modules[pkg_name] = pkg

    class _MOESFTConfig:
        pass

    fake_ext = ModuleType("kt_kernel_ext")
    fake_ext_moe = ModuleType("kt_kernel_ext.moe")
    fake_ext_moe.MOESFTConfig = _MOESFTConfig
    fake_ext.moe = fake_ext_moe
    sys.modules["kt_kernel_ext"] = fake_ext
    sys.modules["kt_kernel_ext.moe"] = fake_ext_moe

    class _StubLoader:
        def __init__(self, weight_path):
            self.weight_path = weight_path

        def load_experts(self, base_key, device="cpu"):
            raise NotImplementedError

        def close_all_handles(self):
            pass

    utils_pkg = ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(python_root / "utils")]
    sys.modules[f"{pkg_name}.utils"] = utils_pkg
    stub_loader = ModuleType(f"{pkg_name}.utils.loader")
    stub_loader.BF16SafeTensorLoader = _StubLoader
    stub_loader.MXFP4SafeTensorLoader = _StubLoader
    stub_loader.SafeTensorLoader = _StubLoader
    sys.modules[f"{pkg_name}.utils.loader"] = stub_loader

    class _StubBaseSFTMoEWrapper:
        pass

    sft_pkg = ModuleType(f"{pkg_name}.sft")
    sft_pkg.__path__ = [str(python_root / "sft")]
    sys.modules[f"{pkg_name}.sft"] = sft_pkg

    def _load_sft(name: str):
        full_name = f"{pkg_name}.sft.{name}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        spec = importlib.util.spec_from_file_location(full_name, python_root / "sft" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = mod
        spec.loader.exec_module(mod)
        return mod

    _load_sft("backend")
    stub_base = ModuleType(f"{pkg_name}.sft.base")
    stub_base.BaseSFTMoEWrapper = _StubBaseSFTMoEWrapper
    stub_base.KExpertsSFTBuffer = object
    stub_base._supports_authoritative_optimizer_grads = lambda *a, **k: False
    sys.modules[f"{pkg_name}.sft.base"] = stub_base
    _load_sft("config")
    _load_sft("weights")
    return _load_sft("amx")


amx_mod = _load_amx_module()
AMXSFTMoEWrapper = amx_mod.AMXSFTMoEWrapper


class _RecordingBF16Loader:
    calls = []

    def __init__(self, weight_path):
        self.weight_path = weight_path
        self.closed = False
        self.__class__.calls.append(self.weight_path)

    def load_experts(self, base_key, device="cpu"):
        self.__class__.calls.append(("load_experts", base_key, device))
        return {
            "gate": [torch.ones((2, 2), dtype=torch.bfloat16)],
            "up": [torch.full((2, 2), 2.0, dtype=torch.bfloat16)],
            "down": [torch.full((2, 2), 3.0, dtype=torch.bfloat16)],
        }

    def close_all_handles(self):
        self.closed = True


def _make_wrapper(tmp_path: Path, method: str):
    wrapper = AMXSFTMoEWrapper.__new__(AMXSFTMoEWrapper)
    wrapper.weight_path = str(tmp_path)
    wrapper.layer_idx = 0
    wrapper.method = method
    wrapper.gate_proj = None
    wrapper.up_proj = None
    wrapper.down_proj = None
    return wrapper


def _plant_stale_kt_file(tmp_path: Path, layer_idx: int = 0) -> Path:
    numa_dir = tmp_path / f"_layer_{layer_idx}" / "_numa_0"
    numa_dir.mkdir(parents=True, exist_ok=True)
    stale = numa_dir / "INT4_gate_0_16Byte_quant_.kt"
    stale.write_bytes(b"\x00" * 16)
    return stale


def test_bf16_sft_ignores_stale_kt_files_and_loads_safetensors(tmp_path, monkeypatch):
    _plant_stale_kt_file(tmp_path)
    _RecordingBF16Loader.calls = []
    monkeypatch.setattr(amx_mod, "BF16SafeTensorLoader", _RecordingBF16Loader)

    wrapper = _make_wrapper(tmp_path, "AMXBF16_SFT")
    wrapper._load_base_weights_from_file()

    assert getattr(wrapper, "_use_kt_direct_load", False) is False
    assert wrapper.gate_proj is not None
    assert wrapper.up_proj is not None
    assert wrapper.down_proj is not None
    assert wrapper.gate_proj.dtype == torch.bfloat16
    assert _RecordingBF16Loader.calls == [str(tmp_path), ("load_experts", "model.layers.0", "cpu")]


def test_bf16_skiplora_ignores_stale_kt_files(tmp_path, monkeypatch):
    _plant_stale_kt_file(tmp_path)
    _RecordingBF16Loader.calls = []
    monkeypatch.setattr(amx_mod, "BF16SafeTensorLoader", _RecordingBF16Loader)

    wrapper = _make_wrapper(tmp_path, "AMXBF16_SFT_SkipLoRA")
    wrapper._load_base_weights_from_file()

    assert getattr(wrapper, "_use_kt_direct_load", False) is False
    assert wrapper.gate_proj is not None


@pytest.mark.parametrize("method", ["AMXFP8_SFT", "RAWINT4_SFT"])
def test_native_checkpoint_sft_methods_reject_directory_even_with_stale_kt(tmp_path, method):
    _plant_stale_kt_file(tmp_path)
    wrapper = _make_wrapper(tmp_path, method)

    with pytest.raises(RuntimeError):
        wrapper._load_base_weights_from_file()

    assert getattr(wrapper, "_use_kt_direct_load", False) is False


@pytest.mark.parametrize("method", ["INT8_SFT", "AMXINT8_SFT"])
def test_int8_sft_uses_kt_direct_load_when_kt_files_exist(tmp_path, method):
    _plant_stale_kt_file(tmp_path)
    wrapper = _make_wrapper(tmp_path, method)

    wrapper._load_base_weights_from_file()

    assert getattr(wrapper, "_use_kt_direct_load", False) is True
    assert wrapper.gate_proj is None


def test_int8_sft_raises_when_kt_files_are_missing(tmp_path):
    wrapper = _make_wrapper(tmp_path, "INT8_SFT")

    with pytest.raises(RuntimeError, match=r"requires pre-quantized \.kt files"):
        wrapper._load_base_weights_from_file()


def test_legacy_quantized_sft_retains_kt_direct_load(tmp_path):
    _plant_stale_kt_file(tmp_path)
    wrapper = _make_wrapper(tmp_path, "AMXINT4_SFT")

    wrapper._load_base_weights_from_file()

    assert getattr(wrapper, "_use_kt_direct_load", False) is True
