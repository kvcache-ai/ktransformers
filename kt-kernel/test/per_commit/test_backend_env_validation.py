# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for strict KT_*_BACKEND environment variable validation."""

import importlib.util
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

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

    pkg_name = "_test_kt_pkg_backend_env"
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


def _configure_all_backends(amx_mod, monkeypatch):
    classes = {
        "gptq_packed": type("_FakeGPTQPacked", (), {}),
        "gptq_vnni": type("_FakeGPTQVNNI", (), {}),
        "gptq_avx2": type("_FakeGPTQAVX2", (), {}),
        "raw_amx": type("_FakeRawAMX", (), {}),
        "raw_blocked": type("_FakeRawBlocked", (), {}),
        "raw_vnni": type("_FakeRawVNNI", (), {}),
        "raw_avx2": type("_FakeRawAVX2", (), {}),
        "mxfp4_amx": type("_FakeMXFP4AMX", (), {}),
        "mxfp4_avx2": type("_FakeMXFP4AVX2", (), {}),
        "mxfp8_amx": type("_FakeMXFP8AMX", (), {}),
        "mxfp8_avx2": type("_FakeMXFP8AVX2", (), {}),
    }
    monkeypatch.setattr(amx_mod, "AVXVNNI256GPTQInt4Packed_MOE", classes["gptq_packed"])
    monkeypatch.setattr(amx_mod, "AVXVNNI256GPTQInt4_MOE", classes["gptq_vnni"])
    monkeypatch.setattr(amx_mod, "AVX2GPTQInt4_MOE", classes["gptq_avx2"])
    monkeypatch.setattr(amx_mod, "AMXInt4_KGroup_MOE", classes["raw_amx"])
    monkeypatch.setattr(amx_mod, "AMXInt4_KGroupBlocked_MOE", classes["raw_blocked"])
    monkeypatch.setattr(amx_mod, "AVXVNNI256RawInt4_MOE", classes["raw_vnni"])
    monkeypatch.setattr(amx_mod, "AVX2RawInt4_MOE", classes["raw_avx2"])
    monkeypatch.setattr(amx_mod, "AMXFP4_KGroup_MOE", classes["mxfp4_amx"])
    monkeypatch.setattr(amx_mod, "AVX2MXFP4_MOE", classes["mxfp4_avx2"])
    monkeypatch.setattr(amx_mod, "AMXMXFP8_KGroup_MOE", classes["mxfp8_amx"])
    monkeypatch.setattr(amx_mod, "AVX2MXFP8_MOE", classes["mxfp8_avx2"])

    monkeypatch.setattr(amx_mod, "_HAS_AVXVNNI256_PACKED_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVXVNNI256_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_RAWINT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_RAWINT4_BLOCKED_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVXVNNI256_RAW_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_RAWINT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_MXFP4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_MXFP8_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_AVX2_MXFP8_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HOST_HAS_AVX_VNNI", True)
    monkeypatch.setattr(amx_mod, "_host_has_cpu_flag", lambda *flags: True)
    return classes


@pytest.mark.parametrize(
    ("env_name", "selector_name", "args"),
    [
        ("KT_GPTQ_INT4_BACKEND", "_select_gptq_int4_backend", (128,)),
        ("KT_RAWINT4_BACKEND", "_select_rawint4_backend", (32,)),
        ("KT_MXFP4_BACKEND", "_select_mxfp4_backend", ()),
        ("KT_MXFP8_BACKEND", "_select_mxfp8_backend", ()),
    ],
)
@pytest.mark.parametrize("bad_value", ["bogus", "avx512", "amx_typo"])
def test_invalid_backend_env_raises_value_error(monkeypatch, env_name, selector_name, args, bad_value):
    amx_mod = _load_amx_module(monkeypatch)
    _configure_all_backends(amx_mod, monkeypatch)
    monkeypatch.setenv(env_name, bad_value)

    selector = getattr(amx_mod, selector_name)
    with pytest.raises(ValueError, match=rf"Invalid {env_name}={bad_value!r}"):
        selector(*args)


@pytest.mark.parametrize(
    ("env_name", "selector_name", "args"),
    [
        ("KT_GPTQ_INT4_BACKEND", "_select_gptq_int4_backend", (128,)),
        ("KT_RAWINT4_BACKEND", "_select_rawint4_backend", (32,)),
        ("KT_MXFP4_BACKEND", "_select_mxfp4_backend", ()),
        ("KT_MXFP8_BACKEND", "_select_mxfp8_backend", ()),
    ],
)
def test_invalid_backend_env_still_raises_when_no_backends_compiled(monkeypatch, env_name, selector_name, args):
    amx_mod = _load_amx_module(monkeypatch)
    monkeypatch.setenv(env_name, "bogus")

    selector = getattr(amx_mod, selector_name)
    with pytest.raises(ValueError, match=rf"Invalid {env_name}='bogus'"):
        selector(*args)


@pytest.mark.parametrize("auto_value", [None, "", "   ", "auto", "AUTO", " Auto "])
def test_unset_empty_whitespace_and_auto_use_auto_selection(monkeypatch, auto_value):
    amx_mod = _load_amx_module(monkeypatch)
    classes = _configure_all_backends(amx_mod, monkeypatch)

    for env_name in (
        "KT_GPTQ_INT4_BACKEND",
        "KT_RAWINT4_BACKEND",
        "KT_MXFP4_BACKEND",
        "KT_MXFP8_BACKEND",
    ):
        if auto_value is None:
            monkeypatch.delenv(env_name, raising=False)
        else:
            monkeypatch.setenv(env_name, auto_value)

    assert amx_mod._select_gptq_int4_backend(128) is classes["gptq_packed"]
    assert amx_mod._select_rawint4_backend(32) is classes["raw_amx"]
    assert amx_mod._select_mxfp4_backend() is classes["mxfp4_amx"]
    assert amx_mod._select_mxfp8_backend() is classes["mxfp8_amx"]


def test_valid_case_insensitive_and_padded_backend_values_select_expected_backend(monkeypatch):
    amx_mod = _load_amx_module(monkeypatch)
    classes = _configure_all_backends(amx_mod, monkeypatch)

    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", " AVX2 ")
    assert amx_mod._select_gptq_int4_backend(128) is classes["gptq_avx2"]

    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "AVXVNNI256-Packed")
    assert amx_mod._select_gptq_int4_backend(128) is classes["gptq_packed"]

    monkeypatch.setenv("KT_RAWINT4_BACKEND", " AMX_BLOCKED ")
    assert amx_mod._select_rawint4_backend(32) is classes["raw_blocked"]

    monkeypatch.setenv("KT_RAWINT4_BACKEND", "AVX2")
    assert amx_mod._select_rawint4_backend(32) is classes["raw_avx2"]

    monkeypatch.setenv("KT_MXFP4_BACKEND", " AVX2 ")
    assert amx_mod._select_mxfp4_backend() is classes["mxfp4_avx2"]

    monkeypatch.setenv("KT_MXFP8_BACKEND", " AVX2 ")
    assert amx_mod._select_mxfp8_backend() is classes["mxfp8_avx2"]
