"""Regression tests for GPTQ_INT4 bit-width and qweight packing validation."""

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file

# Register this test for CPU CI.
TEST_DIR = Path(__file__).resolve().parents[1]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))
from ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def utils_mods():
    """Load loader and amx under a scoped sys.modules patch to avoid poisoning shared pytest runs."""
    pkg_root = KT_KERNEL_ROOT / "python"
    utils_root = pkg_root / "utils"

    fake_quant_config = types.SimpleNamespace
    fake_moe_config_cls = type(
        "MOEConfig",
        (),
        {
            "__init__": lambda self, *args: setattr(
                self,
                "quant_config",
                fake_quant_config(bits=0, group_size=0, zero_point=False),
            )
        },
    )

    class _FakeCPUInfer:
        def __init__(self, *_args):
            self.backend_ = None

        def submit(self, _task):
            pass

        def sync(self):
            pass

    class _FakeBackend:
        def __init__(self, moe_config):
            self.moe_config = moe_config

        def load_weights_task(self, _map_ptr):
            return None

    fake_moe_mod = types.ModuleType("kt_kernel_ext.moe")
    fake_moe_mod.MOEConfig = fake_moe_config_cls
    fake_moe_mod.AVX2GPTQInt4_MOE = _FakeBackend
    fake_moe_mod.SYCLGPTQInt4_MOE = _FakeBackend

    fake_ext = types.ModuleType("kt_kernel_ext")
    fake_ext.__path__ = []
    fake_ext.CPUInfer = _FakeCPUInfer
    fake_ext.WorkerPoolConfig = types.SimpleNamespace
    fake_ext.moe = fake_moe_mod

    kt_pkg = types.ModuleType("kt_kernel")
    kt_pkg.__path__ = [str(pkg_root)]
    kt_pkg.kt_kernel_ext = fake_ext

    utils_pkg = types.ModuleType("kt_kernel.utils")
    utils_pkg.__path__ = [str(utils_root)]

    overrides = {
        "kt_kernel_ext": fake_ext,
        "kt_kernel_ext.moe": fake_moe_mod,
        "kt_kernel": kt_pkg,
        "kt_kernel.utils": utils_pkg,
    }
    with patch.dict(sys.modules, overrides):
        loaded = {}
        for mod_name, mod_path in (
            ("kt_kernel.experts_base", pkg_root / "experts_base.py"),
            ("kt_kernel.utils.loader", utils_root / "loader.py"),
            ("kt_kernel.utils.amx", utils_root / "amx.py"),
        ):
            spec = importlib.util.spec_from_file_location(mod_name, mod_path)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
            loaded[mod_name] = module
        yield loaded["kt_kernel.utils.loader"], loaded["kt_kernel.utils.amx"]


def _write_gptq_checkpoint(
    ckpt_dir: Path,
    *,
    hidden_size: int = 32,
    intermediate_size: int = 16,
    group_size: int = 16,
    pack_divisor: int = 8,
    qweight_dtype: torch.dtype = torch.int32,
    config: dict | None = None,
) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    gu_qw_shape = (hidden_size // pack_divisor, intermediate_size)
    down_qw_shape = (intermediate_size // pack_divisor, hidden_size)
    gu_sc_shape = (hidden_size // group_size, intermediate_size)
    down_sc_shape = (intermediate_size // group_size, hidden_size)
    tensors = {
        "model.layers.0.mlp.experts.0.gate_proj.qweight": torch.zeros(gu_qw_shape, dtype=qweight_dtype),
        "model.layers.0.mlp.experts.0.up_proj.qweight": torch.zeros(gu_qw_shape, dtype=qweight_dtype),
        "model.layers.0.mlp.experts.0.down_proj.qweight": torch.zeros(down_qw_shape, dtype=qweight_dtype),
        "model.layers.0.mlp.experts.0.gate_proj.scales": torch.ones(gu_sc_shape, dtype=torch.float16),
        "model.layers.0.mlp.experts.0.up_proj.scales": torch.ones(gu_sc_shape, dtype=torch.float16),
        "model.layers.0.mlp.experts.0.down_proj.scales": torch.ones(down_sc_shape, dtype=torch.float16),
    }
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    if config is not None:
        (ckpt_dir / "config.json").write_text(json.dumps(config))


def _make_wrapper(amx_mod, ckpt_dir: Path, method: str, hidden_size: int = 32, intermediate_size: int = 16):
    return amx_mod.NativeMoEWrapper(
        layer_idx=0,
        num_experts=1,
        num_experts_per_tok=1,
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        gpu_experts_mask=torch.zeros(1, dtype=torch.int32),
        cpuinfer_threads=1,
        threadpool_count=1,
        weight_path=str(ckpt_dir),
        chunked_prefill_size=32,
        method=method,
    )


def _patch_gptq_backends(amx_mod, monkeypatch):
    created = []

    class _RecordingBackend:
        def __init__(self, moe_config):
            self.moe_config = moe_config
            created.append(self)

        def load_weights_task(self, _map_ptr):
            return None

    monkeypatch.setattr(amx_mod, "_HAS_AVX2_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_HAS_SYCL_GPTQ_INT4_SUPPORT", True)
    monkeypatch.setattr(amx_mod, "_select_gptq_int4_backend", lambda _gs: _RecordingBackend)
    monkeypatch.setattr(amx_mod, "_select_sycl_int4_backend", lambda: _RecordingBackend)
    monkeypatch.setattr(amx_mod, "_preflight_sycl_device", lambda: None)
    return created


@pytest.mark.parametrize("method", ["GPTQ_INT4", "SYCL_GPTQ_INT4"])
@pytest.mark.parametrize(
    "config",
    [
        {"quantization_config": {"quant_method": "gptq", "bits": 4, "sym": True, "desc_act": False, "group_size": 16}},
        {
            "text_config": {
                "quantization_config": {
                    "quant_method": "GPTQ",
                    "bits": 4,
                    "sym": True,
                    "desc_act": False,
                    "group_size": 16,
                }
            }
        },
    ],
)
def test_gptq_int4_valid_bits4_loads_both_methods(utils_mods, tmp_path, monkeypatch, method, config):
    _loader_mod, amx_mod = utils_mods
    _write_gptq_checkpoint(tmp_path, config=config)
    created = _patch_gptq_backends(amx_mod, monkeypatch)
    wrapper = _make_wrapper(amx_mod, tmp_path, method)
    try:
        wrapper.load_weights(torch.zeros(1, dtype=torch.int64))
    finally:
        amx_mod.NativeMoEWrapper.force_release_loader()
    assert len(created) == 1
    assert created[0].moe_config.quant_config.bits == 4
    assert created[0].moe_config.quant_config.group_size == 16
    assert amx_mod.NativeMoEWrapper._native_loader_cache is None


@pytest.mark.parametrize("bad_bits", [8, 2, True, False, 4.0, "4", None])
@pytest.mark.parametrize("nested", [False, True])
def test_gptq_loader_rejects_non_4bit_metadata(utils_mods, tmp_path, bad_bits, nested):
    loader_mod, _amx_mod = utils_mods
    qc = {"quant_method": "GPTQ" if not nested else "gptq", "bits": bad_bits, "sym": True, "desc_act": False}
    cfg = (
        {"quantization_config": {}, "text_config": {"quantization_config": qc}}
        if nested
        else {"quantization_config": qc}
    )
    _write_gptq_checkpoint(tmp_path, config=cfg)
    with pytest.raises(NotImplementedError, match="Only 4-bit \\(bits=4\\) GPTQ models are supported"):
        loader_mod.GPTQSafeTensorLoader(str(tmp_path))


def test_gptq_loader_rejects_bad_metadata_before_opening_shards(utils_mods, tmp_path):
    loader_mod, _amx_mod = utils_mods
    (tmp_path / "model.safetensors").write_bytes(b"not-a-valid-safetensors-file")
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization_config": {"quant_method": "gptq", "bits": 8, "sym": True, "desc_act": False}})
    )
    with pytest.raises(NotImplementedError, match="Only 4-bit \\(bits=4\\) GPTQ models are supported"):
        loader_mod.GPTQSafeTensorLoader(str(tmp_path))


def test_gptq_loader_prefers_checkpoint_config_over_parent_and_resolves_dot(utils_mods, tmp_path, monkeypatch):
    loader_mod, _amx_mod = utils_mods
    parent_cfg = {"quantization_config": {"quant_method": "gptq", "bits": 8, "sym": True, "desc_act": False}}
    (tmp_path / "config.json").write_text(json.dumps(parent_cfg))

    child_ok = tmp_path / "child_ok"
    child_cfg = {"quantization_config": {"quant_method": "gptq", "bits": 4, "sym": True, "desc_act": False}}
    _write_gptq_checkpoint(child_ok, config=child_cfg)
    ckpt_loader = loader_mod.GPTQSafeTensorLoader(str(child_ok))
    try:
        assert ckpt_loader._detected_format == "deepseek"
    finally:
        ckpt_loader.close_all_handles()

    child_inherit = tmp_path / "child_inherit"
    _write_gptq_checkpoint(child_inherit, config=None)
    monkeypatch.chdir(child_inherit)
    with pytest.raises(NotImplementedError, match="Only 4-bit \\(bits=4\\) GPTQ models are supported"):
        loader_mod.GPTQSafeTensorLoader(".")


@pytest.mark.parametrize("method", ["GPTQ_INT4", "SYCL_GPTQ_INT4"])
@pytest.mark.parametrize(
    "config",
    [
        None,
        {"quantization_config": {"quant_method": "gptq", "sym": True, "desc_act": False}},
    ],
)
def test_gptq_8bit_packing_propagates_through_wrapper(utils_mods, tmp_path, monkeypatch, method, config):
    _loader_mod, amx_mod = utils_mods
    _write_gptq_checkpoint(tmp_path, pack_divisor=4, config=config)
    _patch_gptq_backends(amx_mod, monkeypatch)
    wrapper = _make_wrapper(amx_mod, tmp_path, method)
    with pytest.raises(NotImplementedError, match="4-bit int32 packing"):
        wrapper.load_weights(torch.zeros(1, dtype=torch.int64))
    assert amx_mod.NativeMoEWrapper._native_loader_cache is None


@pytest.mark.parametrize("method", ["GPTQ_INT4", "SYCL_GPTQ_INT4"])
@pytest.mark.parametrize("bad_dtype", [torch.int16, torch.uint8])
def test_gptq_wrong_qweight_dtype_propagates_through_wrapper(utils_mods, tmp_path, monkeypatch, method, bad_dtype):
    _loader_mod, amx_mod = utils_mods
    _write_gptq_checkpoint(tmp_path, qweight_dtype=bad_dtype, config=None)
    _patch_gptq_backends(amx_mod, monkeypatch)
    wrapper = _make_wrapper(amx_mod, tmp_path, method)
    with pytest.raises(TypeError, match="expected torch.int32"):
        wrapper.load_weights(torch.zeros(1, dtype=torch.int64))
    assert amx_mod.NativeMoEWrapper._native_loader_cache is None


def test_gptq_loader_rejects_empty_qweight(utils_mods, tmp_path):
    loader_mod, _amx_mod = utils_mods
    _write_gptq_checkpoint(tmp_path, hidden_size=0, intermediate_size=0, group_size=16, config=None)
    ckpt_loader = loader_mod.GPTQSafeTensorLoader(str(tmp_path))
    try:
        with pytest.raises(NotImplementedError, match="4-bit int32 packing"):
            ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()


def test_validate_gptq_int4_tensors_checks_shapes_dtypes_and_dims(utils_mods):
    _loader_mod, amx_mod = utils_mods
    h, i, gs = 32, 16, 16
    gu_qw = [torch.zeros((h // 8, i), dtype=torch.int32)]
    down_qw = [torch.zeros((i // 8, h), dtype=torch.int32)]
    gu_sc = [torch.ones((h // gs, i), dtype=torch.float32)]
    down_sc = [torch.ones((i // gs, h), dtype=torch.float32)]

    assert amx_mod._validate_gptq_int4_tensors(gu_qw, gu_qw, down_qw, gu_sc, gu_sc, down_sc, h, i) == gs

    with pytest.raises(ValueError, match="SYCL_GPTQ_INT4.*group_size divisible by 8"):
        amx_mod._validate_gptq_int4_tensors(
            gu_qw,
            gu_qw,
            down_qw,
            [torch.ones((h // 4, i), dtype=torch.float32)],
            [torch.ones((h // 4, i), dtype=torch.float32)],
            [torch.ones((i // 4, h), dtype=torch.float32)],
            h,
            i,
            method="SYCL_GPTQ_INT4",
        )

    with pytest.raises(ValueError, match="4-bit int32 packing"):
        amx_mod._validate_gptq_int4_tensors(
            [torch.zeros((h // 4, i), dtype=torch.int32)],
            [torch.zeros((h // 4, i), dtype=torch.int32)],
            [torch.zeros((i // 4, h), dtype=torch.int32)],
            gu_sc,
            gu_sc,
            down_sc,
            h,
            i,
        )

    with pytest.raises(ValueError, match="divisible by 8"):
        amx_mod._validate_gptq_int4_tensors(gu_qw, gu_qw, down_qw, gu_sc, gu_sc, down_sc, 30, i)

    with pytest.raises(TypeError, match="torch.int32"):
        amx_mod._validate_gptq_int4_tensors(
            [torch.zeros((h // 8, i), dtype=torch.int16)], gu_qw, down_qw, gu_sc, gu_sc, down_sc, h, i
        )

    with pytest.raises(TypeError, match="torch.float32"):
        amx_mod._validate_gptq_int4_tensors(
            gu_qw, gu_qw, down_qw, [torch.ones((h // gs, i), dtype=torch.float16)], gu_sc, down_sc, h, i
        )

    with pytest.raises(ValueError, match="expected shape"):
        amx_mod._validate_gptq_int4_tensors(
            gu_qw, gu_qw, down_qw, gu_sc, gu_sc, [torch.ones((2, h), dtype=torch.float32)], h, i
        )

    with pytest.raises(ValueError, match="matching length"):
        amx_mod._validate_gptq_int4_tensors([], [], [], [], [], [], h, i)
