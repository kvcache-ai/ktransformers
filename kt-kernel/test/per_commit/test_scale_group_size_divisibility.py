# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for scale-derived group_size divisibility validation."""

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"


class _FakeMOEConfig:
    def __init__(self, expert_num, num_experts_per_tok, hidden_size, intermediate_size, gpu_mask_ptr):
        self.expert_num = expert_num
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gpu_experts_mask = gpu_mask_ptr
        self.quant_config = SimpleNamespace(bits=0, group_size=0, zero_point=False)


def _load_amx_module(monkeypatch):
    try:
        import kt_kernel  # noqa: F401
        from kt_kernel.utils import amx as amx_mod

        return amx_mod
    except Exception:
        pass

    pkg_name = "_test_kt_pkg_scale_divisibility"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_DIR)]
    utils_pkg = types.ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(PYTHON_DIR / "utils")]
    experts_base_mod = types.ModuleType(f"{pkg_name}.experts_base")
    experts_base_mod.BaseMoEWrapper = object
    fake_ext = types.ModuleType("kt_kernel_ext")
    fake_ext.gpu_backend = None
    fake_moe = types.ModuleType("kt_kernel_ext.moe")
    fake_moe.MOEConfig = _FakeMOEConfig
    fake_ext.moe = fake_moe

    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.experts_base", experts_base_mod)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext", fake_ext)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext.moe", fake_moe)

    loader_mod = types.ModuleType(f"{pkg_name}.utils.loader")
    for sym in (
        "SafeTensorLoader",
        "CompressedSafeTensorLoader",
        "FP8SafeTensorLoader",
        "BF16SafeTensorLoader",
        "GPTQSafeTensorLoader",
        "MXFP4SafeTensorLoader",
        "NVFP4SafeTensorLoader",
        "MXFP8SafeTensorLoader",
    ):
        setattr(loader_mod, sym, type(sym, (), {}))
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.loader", loader_mod)

    amx_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils.amx", PYTHON_DIR / "utils" / "amx.py")
    assert amx_spec is not None and amx_spec.loader is not None
    amx_mod = importlib.util.module_from_spec(amx_spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.amx", amx_mod)
    amx_spec.loader.exec_module(amx_mod)
    return amx_mod


def _make_stub_wrapper(
    amx_mod,
    monkeypatch,
    *,
    method: str,
    hidden_size: int,
    scale_cols: int,
    intermediate_size: int = 64,
    scale_dtype=torch.bfloat16,
    captured: dict,
):
    class _FakeBackend:
        def __init__(self, cfg, *args):
            captured["group_size"] = cfg.quant_config.group_size
            captured["bits"] = cfg.quant_config.bits

        def load_weights_task(self, map_ptr):
            return ("load", map_ptr)

    monkeypatch.setattr(amx_mod, "AMXInt4_KGroup_MOE", _FakeBackend)
    monkeypatch.setattr(amx_mod, "AVX2RawInt4_MOE", _FakeBackend)
    monkeypatch.setattr(amx_mod, "AMXFP4_KGroup_MOE", _FakeBackend)
    monkeypatch.setattr(amx_mod, "AVX2MXFP4_MOE", _FakeBackend)
    monkeypatch.setattr(amx_mod, "AMXMXFP8_KGroup_MOE", _FakeBackend)
    monkeypatch.setattr(amx_mod, "AVX2MXFP8_MOE", _FakeBackend)
    monkeypatch.setattr(amx_mod, "_HAS_RAWINT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_RAWINT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_MXFP4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_MXFP8_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP8_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_host_has_cpu_flag", lambda *flags: True)
    monkeypatch.delenv("KT_RAWINT4_BACKEND", raising=False)
    monkeypatch.delenv("KT_MXFP4_BACKEND", raising=False)
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)

    if method == "MXFP8":
        w_dtype = torch.uint8
        w_cols = hidden_size
        w_down_cols = intermediate_size
    else:
        w_dtype = torch.uint8
        w_cols = max(1, hidden_size // 2)
        w_down_cols = max(1, intermediate_size // 2)

    class _StubLoader:
        tensor_file_map = {}

        def load_experts(self, base_key):
            return {
                "gate": [torch.zeros((intermediate_size, w_cols), dtype=w_dtype)],
                "up": [torch.zeros((intermediate_size, w_cols), dtype=w_dtype)],
                "down": [torch.zeros((hidden_size, w_down_cols), dtype=w_dtype)],
                "gate_scale": [torch.ones((intermediate_size, scale_cols), dtype=scale_dtype)],
                "up_scale": [torch.ones((intermediate_size, scale_cols), dtype=scale_dtype)],
                "down_scale": [torch.ones((hidden_size, scale_cols), dtype=scale_dtype)],
            }

        def close_all_handles(self):
            pass

    wrapper = object.__new__(amx_mod.NativeMoEWrapper)
    wrapper.method = method
    wrapper.weight_path = "unused"
    wrapper.layer_idx = 0
    wrapper.num_experts = 1
    wrapper.num_experts_per_tok = 1
    wrapper.hidden_size = hidden_size
    wrapper.moe_intermediate_size = intermediate_size
    wrapper.gpu_experts_mask = torch.zeros(1, dtype=torch.bool)
    wrapper.cpu_infer = SimpleNamespace(
        backend_=object(),
        submit=lambda task: None,
        sync=lambda: None,
    )
    wrapper.chunked_prefill_size = 8
    wrapper.swiglu_limit = 0.0
    wrapper.loader = _StubLoader()
    return wrapper


@pytest.mark.parametrize(
    ("method", "scale_dtype"),
    [
        ("RAWINT4", torch.bfloat16),
        ("MXFP4", torch.bfloat16),
        ("MXFP8", torch.uint8),
    ],
)
def test_load_weights_accepts_divisible_scale_cols_and_rejects_non_divisor(monkeypatch, method, scale_dtype):
    amx_mod = _load_amx_module(monkeypatch)

    # Control: 4096 / 128 == 32 (evenly divisible)
    captured = {}
    wrapper = _make_stub_wrapper(
        amx_mod,
        monkeypatch,
        method=method,
        hidden_size=4096,
        scale_cols=128,
        intermediate_size=64,
        scale_dtype=scale_dtype,
        captured=captured,
    )
    wrapper.load_weights(torch.arange(1, dtype=torch.int64))
    assert captured["group_size"] == 32

    # Trigger: 4096 / 100 is not an integer (4096 % 100 == 96)
    captured_bad = {}
    bad_wrapper = _make_stub_wrapper(
        amx_mod,
        monkeypatch,
        method=method,
        hidden_size=4096,
        scale_cols=100,
        intermediate_size=64,
        scale_dtype=scale_dtype,
        captured=captured_bad,
    )
    with pytest.raises(ValueError, match=rf"{method}.*4096.*100"):
        bad_wrapper.load_weights(torch.arange(1, dtype=torch.int64))
    assert captured_bad == {}


def test_load_weights_rejects_non_divisible_and_zero_scale_cols_for_nvfp4(monkeypatch):
    amx_mod = _load_amx_module(monkeypatch)

    # Non-divisor (64 % 3 != 0) must raise ValueError before NVFP4's group_size != 16 RuntimeError.
    bad_wrapper = _make_stub_wrapper(
        amx_mod,
        monkeypatch,
        method="NVFP4",
        hidden_size=64,
        scale_cols=3,
        captured={},
    )
    with pytest.raises(ValueError, match=r"NVFP4.*64.*3"):
        bad_wrapper.load_weights(torch.arange(1, dtype=torch.int64))

    # Zero scale cols must raise ValueError instead of ZeroDivisionError.
    zero_wrapper = _make_stub_wrapper(
        amx_mod,
        monkeypatch,
        method="NVFP4",
        hidden_size=64,
        scale_cols=0,
        captured={},
    )
    with pytest.raises(ValueError, match=r"NVFP4.*64.*0"):
        zero_wrapper.load_weights(torch.arange(1, dtype=torch.int64))

    # Divisible non-16 NVFP4 keeps the existing group_size != 16 RuntimeError.
    non16_wrapper = _make_stub_wrapper(
        amx_mod,
        monkeypatch,
        method="NVFP4",
        hidden_size=64,
        scale_cols=2,
        captured={},
    )
    with pytest.raises(RuntimeError, match="NVFP4 expects group_size 16, derived 32"):
        non16_wrapper.load_weights(torch.arange(1, dtype=torch.int64))


def test_validate_scale_group_size_rejects_non_2d_scales_and_non_positive_dims(monkeypatch):
    amx_mod = _load_amx_module(monkeypatch)

    with pytest.raises(ValueError, match="2D scale tensor"):
        amx_mod.NativeMoEWrapper._validate_scale_group_size(64, torch.ones((64,), dtype=torch.bfloat16), "RAWINT4")

    with pytest.raises(ValueError, match="evenly divisible"):
        amx_mod.NativeMoEWrapper._validate_scale_group_size(0, torch.ones((64, 2), dtype=torch.bfloat16), "MXFP4")

    with pytest.raises(ValueError, match="evenly divisible"):
        amx_mod.NativeMoEWrapper._validate_scale_group_size(64, torch.ones((64, 0), dtype=torch.bfloat16), "MXFP8")

    assert (
        amx_mod.NativeMoEWrapper._validate_scale_group_size(64, torch.ones((64, 4), dtype=torch.bfloat16), "RAWINT4")
        == 16
    )
