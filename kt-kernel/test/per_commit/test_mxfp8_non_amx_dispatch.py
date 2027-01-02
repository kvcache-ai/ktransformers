# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for MXFP8 backend dispatch on non-AMX AVX-512 hosts (#2480)."""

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


def _load_amx_module(monkeypatch, cpu_variant="avx512_bf16", fp8_kernel="avx512-fp8-decode-bf16", has_amx_cls=True, has_avx2_cls=True):
    pkg_name = "_test_kt_pkg_mxfp8_dispatch"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_DIR)]
    utils_pkg = types.ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(PYTHON_DIR / "utils")]
    experts_base_mod = types.ModuleType(f"{pkg_name}.experts_base")
    experts_base_mod.BaseMoEWrapper = object

    fake_moe = types.ModuleType("kt_kernel_ext.moe")
    fake_moe.MOEConfig = _FakeMOEConfig
    if has_amx_cls:
        fake_moe.AMXMXFP8_KGroup_MOE = type("AMXMXFP8_KGroup_MOE", (), {})
    if has_avx2_cls:
        fake_moe.AVX2MXFP8_MOE = type("AVX2MXFP8_MOE", (), {})

    fake_ext = types.ModuleType("kt_kernel_ext")
    fake_ext.__cpu_variant__ = cpu_variant
    fake_ext.__fp8_kernel__ = fp8_kernel
    fake_ext.gpu_backend = None
    fake_ext.moe = fake_moe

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

    monkeypatch.setitem(sys.modules, "kt_kernel_ext", fake_ext)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext.moe", fake_moe)
    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.experts_base", experts_base_mod)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.loader", loader_mod)

    amx_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils.amx", PYTHON_DIR / "utils" / "amx.py")
    assert amx_spec is not None and amx_spec.loader is not None
    amx_mod = importlib.util.module_from_spec(amx_spec)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.amx", amx_mod)
    amx_spec.loader.exec_module(amx_mod)
    return amx_mod


def _set_host_flags(monkeypatch, amx_mod, flags):
    flag_set = set(flags)

    def fake_has_flag(*names):
        return any(name in flag_set for name in names)

    monkeypatch.setattr(amx_mod, "_host_has_cpu_flag", fake_has_flag)


def test_mxfp8_auto_and_forced_select_avx512_kernel_without_amx_flags(monkeypatch):
    """Repro for #2480: avx512_bf16 host without amx_tile/amx_bf16 must select AMXMXFP8_KGroup_MOE."""
    amx_mod = _load_amx_module(
        monkeypatch,
        cpu_variant="avx512_bf16",
        fp8_kernel="avx512-fp8-decode-bf16",
    )
    _set_host_flags(
        monkeypatch,
        amx_mod,
        {"avx512f", "avx512bw", "avx512_vnni", "avx512_vbmi", "avx512_bf16", "avx2", "fma"},
    )

    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AMXMXFP8_KGroup_MOE

    monkeypatch.setenv("KT_MXFP8_BACKEND", "amx")
    assert amx_mod._select_mxfp8_backend() is amx_mod.AMXMXFP8_KGroup_MOE

    monkeypatch.setenv("KT_MXFP8_BACKEND", "avx2")
    assert amx_mod._select_mxfp8_backend() is amx_mod.AVX2MXFP8_MOE


def test_mxfp8_selects_avx512_kernel_on_avx512_vbmi_host_without_bf16_or_amx(monkeypatch):
    amx_mod = _load_amx_module(
        monkeypatch,
        cpu_variant="avx512_vbmi",
        fp8_kernel="unsupported",
    )
    _set_host_flags(
        monkeypatch,
        amx_mod,
        {"avx512f", "avx512bw", "avx512_vnni", "avx512_vbmi", "avx2", "fma"},
    )

    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AMXMXFP8_KGroup_MOE

    monkeypatch.setenv("KT_MXFP8_BACKEND", "amx")
    assert amx_mod._select_mxfp8_backend() is amx_mod.AMXMXFP8_KGroup_MOE


def test_mxfp8_checks_bf16_when_fp8_kernel_indicates_bf16_build(monkeypatch):
    """Custom build with __AVX512BF16__ + __AVX512VBMI__ but __cpu_variant__=='avx512_vbmi' still gates on BF16."""
    amx_mod = _load_amx_module(
        monkeypatch,
        cpu_variant="avx512_vbmi",
        fp8_kernel="avx512-fp8-decode-bf16",
    )

    _set_host_flags(monkeypatch, amx_mod, {"avx512f", "avx512bw", "avx512_vbmi"})
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AVX2MXFP8_MOE
    monkeypatch.setenv("KT_MXFP8_BACKEND", "amx")
    with pytest.raises(RuntimeError, match="avx512_bf16"):
        amx_mod._select_mxfp8_backend()

    _set_host_flags(monkeypatch, amx_mod, {"avx512f", "avx512bw", "avx512_vbmi", "avx512_bf16"})
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AMXMXFP8_KGroup_MOE


def test_mxfp8_falls_back_to_avx2_when_host_lacks_required_avx512_flags(monkeypatch):
    amx_mod = _load_amx_module(
        monkeypatch,
        cpu_variant="avx512_bf16",
        fp8_kernel="avx512-fp8-decode-bf16",
    )

    # AVX-512 base without VBMI must not run VBMI permutex2var_epi8 in AMXMXFP8_KGroup_MOE.
    _set_host_flags(monkeypatch, amx_mod, {"avx512f", "avx512bw", "avx2", "fma"})
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AVX2MXFP8_MOE
    monkeypatch.setenv("KT_MXFP8_BACKEND", "amx")
    with pytest.raises(RuntimeError, match="avx512_vbmi"):
        amx_mod._select_mxfp8_backend()

    # Pure AVX2 host without AVX512F must also fall back to AVX2 in auto mode.
    _set_host_flags(monkeypatch, amx_mod, {"avx2", "fma"})
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AVX2MXFP8_MOE
    monkeypatch.setenv("KT_MXFP8_BACKEND", "amx")
    with pytest.raises(RuntimeError, match="avx512f"):
        amx_mod._select_mxfp8_backend()


def test_mxfp8_accepts_alternate_cpuinfo_flag_spellings_and_amx_host(monkeypatch):
    amx_mod = _load_amx_module(
        monkeypatch,
        cpu_variant="avx512_bf16",
        fp8_kernel="avx512-fp8-decode-bf16",
    )
    _set_host_flags(monkeypatch, amx_mod, {"avx512f", "avx512bw", "avx512vbmi", "avx512bf16"})
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod._select_mxfp8_backend() is amx_mod.AMXMXFP8_KGroup_MOE

    amx_mod_ext = _load_amx_module(
        monkeypatch,
        cpu_variant="amx",
        fp8_kernel="avx512-fp8-decode-bf16",
    )
    _set_host_flags(
        monkeypatch,
        amx_mod_ext,
        {"avx512f", "avx512bw", "avx512_vbmi", "avx512_bf16", "amx_tile", "amx_bf16"},
    )
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_mod_ext._select_mxfp8_backend() is amx_mod_ext.AMXMXFP8_KGroup_MOE


def test_mxfp8_handles_partial_compilation(monkeypatch):
    amx_only = _load_amx_module(monkeypatch, has_amx_cls=True, has_avx2_cls=False)
    _set_host_flags(monkeypatch, amx_only, {"avx512f", "avx512bw", "avx512_vbmi", "avx512_bf16"})
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert amx_only._select_mxfp8_backend() is amx_only.AMXMXFP8_KGroup_MOE

    avx2_only = _load_amx_module(monkeypatch, has_amx_cls=False, has_avx2_cls=True)
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert avx2_only._select_mxfp8_backend() is avx2_only.AVX2MXFP8_MOE
    monkeypatch.setenv("KT_MXFP8_BACKEND", "amx")
    with pytest.raises(RuntimeError, match="not compiled in"):
        avx2_only._select_mxfp8_backend()

    neither = _load_amx_module(monkeypatch, has_amx_cls=False, has_avx2_cls=False)
    monkeypatch.delenv("KT_MXFP8_BACKEND", raising=False)
    assert neither._select_mxfp8_backend() is None
