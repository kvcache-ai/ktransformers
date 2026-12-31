"""Regression tests for MXFP4 group_size-aware backend selection."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

# Register this test for CPU CI.
TEST_DIR = Path(__file__).resolve().parents[1]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
from ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="default")

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"
UTILS_DIR = PYTHON_DIR / "utils"


class _FakeMOEConfig:
    def __init__(self, expert_num, num_experts_per_tok, hidden_size, intermediate_size, gpu_mask_ptr):
        self.expert_num = expert_num
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gpu_experts_mask = gpu_mask_ptr
        self.quant_config = SimpleNamespace(bits=0, group_size=0, zero_point=False)


def _load_amx_module(monkeypatch):
    pkg_name = "_test_kt_pkg_2425"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_DIR)]
    utils_pkg = types.ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(UTILS_DIR)]
    experts_base_mod = types.ModuleType(f"{pkg_name}.experts_base")
    experts_base_mod.BaseMoEWrapper = object
    fake_ext = types.ModuleType("kt_kernel_ext")
    fake_moe = types.ModuleType("kt_kernel_ext.moe")
    fake_moe.MOEConfig = _FakeMOEConfig
    fake_ext.moe = fake_moe

    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.experts_base", experts_base_mod)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext", fake_ext)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext.moe", fake_moe)

    loader_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils.loader", UTILS_DIR / "loader.py")
    loader_mod = importlib.util.module_from_spec(loader_spec)
    assert loader_spec.loader is not None
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.loader", loader_mod)
    loader_spec.loader.exec_module(loader_mod)

    amx_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils.amx", UTILS_DIR / "amx.py")
    amx_mod = importlib.util.module_from_spec(amx_spec)
    assert amx_spec.loader is not None
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.amx", amx_mod)
    amx_spec.loader.exec_module(amx_mod)
    return amx_mod


def _configure_backends(amx_mod, monkeypatch, *, has_amx: bool = True, has_avx2: bool = True):
    amx_cls = type("_FakeAMXFP4", (), {})
    avx2_cls = type("_FakeAVX2MXFP4", (), {})
    monkeypatch.setattr(amx_mod, "AMXFP4_KGroup_MOE", amx_cls if has_amx else None)
    monkeypatch.setattr(amx_mod, "AVX2MXFP4_MOE", avx2_cls if has_avx2 else None)
    monkeypatch.setattr(amx_mod, "_HAS_MXFP4_SUPPORT", has_amx)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP4_SUPPORT", has_avx2)
    return amx_cls, avx2_cls


def test_select_mxfp4_backend_auto_routes_by_group_size(monkeypatch):
    amx_mod = _load_amx_module(monkeypatch)
    monkeypatch.delenv("KT_MXFP4_BACKEND", raising=False)
    amx_cls, avx2_cls = _configure_backends(amx_mod, monkeypatch, has_amx=True, has_avx2=True)

    assert amx_mod._select_mxfp4_backend(32) is amx_cls
    assert amx_mod._select_mxfp4_backend(None) is amx_cls
    assert amx_mod._select_mxfp4_backend(16) is avx2_cls
    assert amx_mod._select_mxfp4_backend(64) is avx2_cls
    assert amx_mod._select_mxfp4_backend(0) is avx2_cls

    monkeypatch.setenv("KT_MXFP4_BACKEND", "")
    assert amx_mod._select_mxfp4_backend(16) is avx2_cls
    assert amx_mod._select_mxfp4_backend(32) is amx_cls

    _configure_backends(amx_mod, monkeypatch, has_amx=True, has_avx2=False)
    assert amx_mod._select_mxfp4_backend(16) is None


def test_select_mxfp4_backend_forced_env(monkeypatch):
    amx_mod = _load_amx_module(monkeypatch)
    amx_cls, avx2_cls = _configure_backends(amx_mod, monkeypatch, has_amx=True, has_avx2=True)

    monkeypatch.setenv("KT_MXFP4_BACKEND", "amx")
    assert amx_mod._select_mxfp4_backend(32) is amx_cls
    assert amx_mod._select_mxfp4_backend(None) is amx_cls
    for bad_group in (0, 16, 64):
        with pytest.raises(RuntimeError, match=rf"group_size={bad_group}.*group_size=32.*KT_MXFP4_BACKEND=avx2"):
            amx_mod._select_mxfp4_backend(bad_group)

    monkeypatch.setenv("KT_MXFP4_BACKEND", "avx2")
    assert amx_mod._select_mxfp4_backend(16) is avx2_cls
    assert amx_mod._select_mxfp4_backend(32) is avx2_cls


@pytest.mark.parametrize(
    ("method", "group_size", "expected_cls"),
    [
        ("MXFP4", 16, "avx2"),
        ("MXFP4", 32, "amx"),
        ("NVFP4", 16, "avx2"),
    ],
)
def test_native_moe_wrapper_fp4_dispatch(monkeypatch, method, group_size, expected_cls):
    amx_mod = _load_amx_module(monkeypatch)
    monkeypatch.delenv("KT_MXFP4_BACKEND", raising=False)
    captured = {}

    class _FakeAMX:
        def __init__(self, cfg):
            captured["cls"] = "amx"
            captured["group_size"] = cfg.quant_config.group_size

        def load_weights_task(self, map_ptr):
            return ("load", map_ptr)

    class _FakeAVX2:
        def __init__(self, cfg):
            captured["cls"] = "avx2"
            captured["group_size"] = cfg.quant_config.group_size

        def load_weights_task(self, map_ptr):
            return ("load", map_ptr)

    monkeypatch.setattr(amx_mod, "AMXFP4_KGroup_MOE", _FakeAMX)
    monkeypatch.setattr(amx_mod, "AVX2MXFP4_MOE", _FakeAVX2)
    monkeypatch.setattr(amx_mod, "_HAS_MXFP4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP4_SUPPORT", True)

    hidden_size, intermediate_size = 64, 32
    submit_calls = []
    sync_calls = []

    class _StubLoader:
        tensor_file_map = {}

        def load_experts(self, base_key):
            return {
                "gate": [torch.zeros((intermediate_size, hidden_size // 2), dtype=torch.uint8)],
                "up": [torch.zeros((intermediate_size, hidden_size // 2), dtype=torch.uint8)],
                "down": [torch.zeros((hidden_size, intermediate_size // 2), dtype=torch.uint8)],
                "gate_scale": [torch.ones((intermediate_size, hidden_size // group_size), dtype=torch.bfloat16)],
                "up_scale": [torch.ones((intermediate_size, hidden_size // group_size), dtype=torch.bfloat16)],
                "down_scale": [torch.ones((hidden_size, intermediate_size // group_size), dtype=torch.bfloat16)],
            }

        def close_all_handles(self):
            pass

    def _make_wrapper():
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
            submit=lambda task: submit_calls.append(task),
            sync=lambda: sync_calls.append(True),
        )
        wrapper.chunked_prefill_size = 8
        wrapper.swiglu_limit = 0.0
        wrapper.loader = _StubLoader()
        return wrapper

    _make_wrapper().load_weights(torch.arange(1, dtype=torch.int64))
    assert captured == {"cls": expected_cls, "group_size": group_size}
    assert len(submit_calls) == 1
    assert len(sync_calls) == 1

    if method == "MXFP4" and group_size == 16:
        monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP4_SUPPORT", False)
        with pytest.raises(RuntimeError, match="group_size=16"):
            _make_wrapper().load_weights(torch.arange(1, dtype=torch.int64))

    if method == "NVFP4":
        monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP4_SUPPORT", True)
        monkeypatch.setenv("KT_MXFP4_BACKEND", "amx")
        with pytest.raises(RuntimeError, match=r"group_size=16.*group_size=32"):
            _make_wrapper().load_weights(torch.arange(1, dtype=torch.int64))
