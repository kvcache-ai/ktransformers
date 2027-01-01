# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for group_size-aware RAWINT4 backend selection."""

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

    pkg_name = "_test_kt_pkg_rawint4_dispatch"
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


def _configure_backends(
    amx_mod,
    monkeypatch,
    *,
    has_amx: bool = True,
    has_amx_blocked: bool = True,
    has_avxvnni: bool = True,
    host_avxvnni: bool = True,
    has_avx2: bool = True,
):
    amx_cls = type("_FakeAMXInt4KGroup", (), {})
    amx_blocked_cls = type("_FakeAMXInt4KGroupBlocked", (), {})
    avxvnni_cls = type("_FakeAVXVNNI256RawInt4", (), {})
    avx2_cls = type("_FakeAVX2RawInt4", (), {})
    monkeypatch.setattr(amx_mod, "AMXInt4_KGroup_MOE", amx_cls if has_amx else None)
    monkeypatch.setattr(amx_mod, "AMXInt4_KGroupBlocked_MOE", amx_blocked_cls if has_amx_blocked else None)
    monkeypatch.setattr(amx_mod, "AVXVNNI256RawInt4_MOE", avxvnni_cls if has_avxvnni else None)
    monkeypatch.setattr(amx_mod, "AVX2RawInt4_MOE", avx2_cls if has_avx2 else None)
    monkeypatch.setattr(amx_mod, "_HAS_RAWINT4_SUPPORT", has_amx)
    monkeypatch.setattr(amx_mod, "_HAS_RAWINT4_BLOCKED_SUPPORT", has_amx_blocked)
    monkeypatch.setattr(amx_mod, "_HAS_AVXVNNI256_RAW_INT4_SUPPORT", has_avxvnni)
    monkeypatch.setattr(amx_mod, "_HOST_HAS_AVX_VNNI", host_avxvnni)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_RAWINT4_SUPPORT", has_avx2)
    return amx_cls, amx_blocked_cls, avxvnni_cls, avx2_cls


def test_select_rawint4_backend_auto_routes_non_32_away_from_amx(monkeypatch):
    amx_mod = _load_amx_module(monkeypatch)
    monkeypatch.delenv("KT_RAWINT4_BACKEND", raising=False)
    amx_cls, _blocked_cls, avxvnni_cls, avx2_cls = _configure_backends(amx_mod, monkeypatch)

    assert amx_mod._select_rawint4_backend(32) is amx_cls
    assert amx_mod._select_rawint4_backend(None) is amx_cls
    assert amx_mod._select_rawint4_backend() is amx_cls

    # Non-32 group sizes must never dispatch to the group-32 AMX KGroup kernel.
    assert amx_mod._select_rawint4_backend(16) is avx2_cls
    assert amx_mod._select_rawint4_backend(64) is avxvnni_cls
    assert amx_mod._select_rawint4_backend(128) is avxvnni_cls
    assert amx_mod._select_rawint4_backend(512) is avx2_cls
    assert amx_mod._select_rawint4_backend(0) is avx2_cls

    # Without AVX-VNNI, non-32 group sizes fall back to AVX2.
    amx_cls, _blocked_cls, _avxvnni_cls, avx2_cls = _configure_backends(
        amx_mod, monkeypatch, host_avxvnni=False
    )
    assert amx_mod._select_rawint4_backend(32) is amx_cls
    assert amx_mod._select_rawint4_backend(16) is avx2_cls
    assert amx_mod._select_rawint4_backend(64) is avx2_cls
    assert amx_mod._select_rawint4_backend(128) is avx2_cls

    # Without AVX2 or AVX-VNNI, non-32 group sizes return None rather than wrong AMX kernel.
    amx_cls, _blocked_cls, _avxvnni_cls, _avx2_cls = _configure_backends(
        amx_mod, monkeypatch, has_avxvnni=False, has_avx2=False
    )
    assert amx_mod._select_rawint4_backend(32) is amx_cls
    assert amx_mod._select_rawint4_backend(16) is None
    assert amx_mod._select_rawint4_backend(64) is None


@pytest.mark.parametrize("env_value", ["amx", "amx_blocked", "blocked"])
@pytest.mark.parametrize("group_size", [16, 64, 128, 0])
def test_select_rawint4_backend_rejects_forced_amx_for_non_32_group_size(monkeypatch, env_value, group_size):
    amx_mod = _load_amx_module(monkeypatch)
    _configure_backends(amx_mod, monkeypatch)
    monkeypatch.setenv("KT_RAWINT4_BACKEND", env_value)

    with pytest.raises(RuntimeError, match=rf"group_size={group_size}.*group_size=32.*KT_RAWINT4_BACKEND=avx2"):
        amx_mod._select_rawint4_backend(group_size)


@pytest.mark.parametrize("env_value", ["amx", "amx_blocked", "blocked"])
@pytest.mark.parametrize("group_size", [32, None])
def test_select_rawint4_backend_accepts_forced_amx_for_32_or_none(monkeypatch, env_value, group_size):
    amx_mod = _load_amx_module(monkeypatch)
    amx_cls, amx_blocked_cls, _avxvnni_cls, _avx2_cls = _configure_backends(amx_mod, monkeypatch)
    monkeypatch.setenv("KT_RAWINT4_BACKEND", env_value)

    expected = amx_cls if env_value == "amx" else amx_blocked_cls
    assert amx_mod._select_rawint4_backend(group_size) is expected


@pytest.mark.parametrize(
    ("hidden_size", "scale_cols", "expected_group_size", "expected_backend"),
    [
        (64, 4, 16, "avx2"),
        (64, 2, 32, "amx"),
        (128, 2, 64, "avxvnni"),
    ],
)
def test_native_moe_wrapper_rawint4_load_weights_dispatches_by_group_size(
    monkeypatch, hidden_size, scale_cols, expected_group_size, expected_backend
):
    amx_mod = _load_amx_module(monkeypatch)
    monkeypatch.delenv("KT_RAWINT4_BACKEND", raising=False)
    captured = {}

    def _make_fake_backend(name, takes_borrowed=False):
        class _Backend:
            def __init__(self, cfg, *args):
                captured["backend"] = name
                captured["group_size"] = cfg.quant_config.group_size
                captured["borrowed_args"] = len(args)

            def load_weights_task(self, map_ptr):
                return ("load", map_ptr)

        return _Backend

    monkeypatch.setattr(amx_mod, "AMXInt4_KGroup_MOE", _make_fake_backend("amx"))
    monkeypatch.setattr(amx_mod, "AVXVNNI256RawInt4_MOE", _make_fake_backend("avxvnni"))
    monkeypatch.setattr(amx_mod, "AVX2RawInt4_MOE", _make_fake_backend("avx2", takes_borrowed=True))
    monkeypatch.setattr(amx_mod, "_HAS_RAWINT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVXVNNI256_RAW_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HOST_HAS_AVX_VNNI", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_RAWINT4_SUPPORT", True)

    intermediate_size = 64
    submit_calls = []
    sync_calls = []

    class _StubLoader:
        tensor_file_map = {}

        def load_experts(self, base_key):
            return {
                "gate": [torch.zeros((intermediate_size, hidden_size // 2), dtype=torch.uint8)],
                "up": [torch.zeros((intermediate_size, hidden_size // 2), dtype=torch.uint8)],
                "down": [torch.zeros((hidden_size, intermediate_size // 2), dtype=torch.uint8)],
                "gate_scale": [torch.ones((intermediate_size, scale_cols), dtype=torch.bfloat16)],
                "up_scale": [torch.ones((intermediate_size, scale_cols), dtype=torch.bfloat16)],
                "down_scale": [torch.ones((hidden_size, scale_cols), dtype=torch.bfloat16)],
            }

        def close_all_handles(self):
            pass

    wrapper = object.__new__(amx_mod.NativeMoEWrapper)
    wrapper.method = "RAWINT4"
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

    wrapper.load_weights(torch.arange(1, dtype=torch.int64))

    assert captured["backend"] == expected_backend
    assert captured["group_size"] == expected_group_size
    assert len(submit_calls) == 1
    assert len(sync_calls) == 1
    if expected_backend == "avx2":
        assert hasattr(wrapper, "gate_weights")
    else:
        assert not hasattr(wrapper, "gate_weights")
