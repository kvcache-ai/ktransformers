"""Regression tests rejecting asymmetric compressed-tensors RAWINT4 zero-point tensors."""

import importlib.util
import re
import sys
import types
import weakref
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

# Register this test for CPU CI.
TEST_DIR = Path(__file__).resolve().parents[1]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
from ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="default")

PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"
UTILS_DIR = PYTHON_DIR / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))
import loader as loader_mod  # noqa: E402


def _write_rawint4_checkpoint(
    ckpt_dir: Path,
    *,
    prefix: str = "model.layers.0.mlp.experts",
    num_experts: int = 2,
    zero_point_key: str | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tensors = {}
    for eid in range(num_experts):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            base = f"{prefix}.{eid}.{proj}"
            tensors[f"{base}.weight_packed"] = torch.zeros((32, 4), dtype=torch.int32)
            tensors[f"{base}.weight_scale"] = torch.ones((32, 1), dtype=torch.bfloat16)
            tensors[f"{base}.weight_shape"] = torch.tensor([32, 32], dtype=torch.int64)
    if zero_point_key is not None:
        tensors[zero_point_key] = torch.full((32, 1), 8, dtype=torch.int32)
    save_file(tensors, str(ckpt_dir / "model.safetensors"))


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.mlp.experts",
        "language_model.model.layers.0.mlp.experts",
    ],
)
def test_compressed_loader_accepts_symmetric_rawint4(tmp_path, prefix):
    _write_rawint4_checkpoint(tmp_path, prefix=prefix)
    ckpt_loader = loader_mod.CompressedSafeTensorLoader(str(tmp_path))
    try:
        weights = ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()
    for key in ("gate", "up", "down"):
        assert len(weights[key]) == 2
        assert weights[key][0].dtype == torch.uint8
        assert tuple(weights[key][0].shape) == (32, 16)
        assert weights[f"{key}_scale"][0].dtype == torch.bfloat16
        assert tuple(weights[f"{key}_scale"][0].shape) == (32, 1)


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.mlp.experts",
        "language_model.model.layers.0.mlp.experts",
    ],
)
@pytest.mark.parametrize("proj", ["gate_proj", "up_proj", "down_proj"])
@pytest.mark.parametrize("suffix", ["weight_zero_point", "zero_point"])
def test_compressed_loader_rejects_zero_point_before_loading(tmp_path, monkeypatch, prefix, proj, suffix):
    zp_key = f"{prefix}.1.{proj}.{suffix}"
    _write_rawint4_checkpoint(tmp_path, prefix=prefix, zero_point_key=zp_key)
    ckpt_loader = loader_mod.CompressedSafeTensorLoader(str(tmp_path))
    load_calls = []
    orig_load = ckpt_loader.load_tensor

    def _recording_load(key, device="cpu"):
        load_calls.append(key)
        return orig_load(key, device)

    monkeypatch.setattr(ckpt_loader, "load_tensor", _recording_load)
    try:
        with pytest.raises(loader_mod.UnsupportedQuantizationError, match=re.escape(zp_key)):
            ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()
    assert issubclass(loader_mod.UnsupportedQuantizationError, ValueError)
    assert load_calls == []


@pytest.mark.parametrize(
    "prefix",
    [
        "model.layers.0.mlp.experts",
        "model.language_model.layers.0.mlp.experts",
    ],
)
def test_native_moe_wrapper_propagates_zero_point_error(tmp_path, monkeypatch, prefix):
    zp_key = f"{prefix}.0.gate_proj.weight_zero_point"
    _write_rawint4_checkpoint(tmp_path, prefix=prefix, zero_point_key=zp_key)

    pkg_name = "_test_kt_pkg_2422"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_DIR)]
    utils_pkg = types.ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(UTILS_DIR)]
    experts_base_mod = types.ModuleType(f"{pkg_name}.experts_base")
    experts_base_mod.BaseMoEWrapper = object
    fake_ext = types.ModuleType("kt_kernel_ext")
    fake_moe = types.ModuleType("kt_kernel_ext.moe")
    fake_moe.MOEConfig = object
    fake_ext.moe = fake_moe

    monkeypatch.setitem(sys.modules, pkg_name, pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils", utils_pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.experts_base", experts_base_mod)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext", fake_ext)
    monkeypatch.setitem(sys.modules, "kt_kernel_ext.moe", fake_moe)

    loader_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils.loader", UTILS_DIR / "loader.py")
    real_loader_mod = importlib.util.module_from_spec(loader_spec)
    assert loader_spec.loader is not None
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.loader", real_loader_mod)
    loader_spec.loader.exec_module(real_loader_mod)

    amx_spec = importlib.util.spec_from_file_location(f"{pkg_name}.utils.amx", UTILS_DIR / "amx.py")
    amx_mod = importlib.util.module_from_spec(amx_spec)
    assert amx_spec.loader is not None
    monkeypatch.setitem(sys.modules, f"{pkg_name}.utils.amx", amx_mod)
    amx_spec.loader.exec_module(amx_mod)

    loader_ref = real_loader_mod.CompressedSafeTensorLoader(str(tmp_path))
    monkeypatch.setattr(
        amx_mod.NativeMoEWrapper,
        "_native_loader_cache",
        (("RAWINT4", str(tmp_path)), weakref.ref(loader_ref)),
    )
    wrapper = object.__new__(amx_mod.NativeMoEWrapper)
    wrapper.method = "RAWINT4"
    wrapper.weight_path = str(tmp_path)
    wrapper.layer_idx = 0
    wrapper.loader = loader_ref

    with pytest.raises(real_loader_mod.UnsupportedQuantizationError, match=re.escape(zp_key)):
        wrapper.load_weights(torch.arange(2, dtype=torch.int64))
    assert wrapper.loader is None
    assert amx_mod.NativeMoEWrapper._native_loader_cache is None
    assert loader_ref.file_handle_map == {}
