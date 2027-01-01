# SPDX-License-Identifier: Apache-2.0
"""Regression tests requiring weight_scale_inv for FP8 SFT expert dequantization."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="default")

safetensors_torch = pytest.importorskip("safetensors.torch")

SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"
PACKAGE_NAME = "kt_sft_fp8_dequant_scales_under_test"
package = ModuleType(PACKAGE_NAME)
package.__path__ = [str(SFT_PATH)]
sys.modules[PACKAGE_NAME] = package


def _load_module(filename: str):
    name = f"{PACKAGE_NAME}.{Path(filename).stem}"
    spec = importlib.util.spec_from_file_location(name, SFT_PATH / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


arch = _load_module("arch.py")
_load_module("dist_utils.py")
weights = _load_module("weights.py")


def _moe_config(expert_num: int = 2, intermediate_size: int = 128):
    return arch.MOEArchConfig(
        moe_layer_attr="mlp",
        router_attr="gate",
        experts_attr="experts",
        weight_names=("gate_proj", "up_proj", "down_proj"),
        expert_num=expert_num,
        intermediate_size=intermediate_size,
        num_experts_per_tok=1,
    )


def _write_checkpoint(tmp_path: Path, *, omit_keys: tuple[str, ...] = ()):
    tensors = {}
    prefix = "model.layers.0.mlp.experts"
    for expert_idx in range(2):
        for projection, shape in (
            ("gate_proj", (128, 128)),
            ("up_proj", (128, 128)),
            ("down_proj", (128, 128)),
        ):
            weight_key = f"{prefix}.{expert_idx}.{projection}.weight"
            scale_key = f"{prefix}.{expert_idx}.{projection}.weight_scale_inv"
            tensors[weight_key] = torch.ones(shape, dtype=torch.float8_e4m3fn)
            tensors[scale_key] = torch.full((1, 1), 2.0, dtype=torch.float32)
    for key in omit_keys:
        tensors.pop(key)
    checkpoint = tmp_path / "model.safetensors"
    safetensors_torch.save_file(tensors, checkpoint)
    metadata = {"weight_map": {key: checkpoint.name for key in tensors}}
    return checkpoint, metadata


def test_dequant_fp8_experts_rejects_missing_scales():
    expert_w = [torch.ones((128, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
    with pytest.raises(ValueError, match="Missing FP8 weight_scale_inv"):
        weights._dequant_fp8_experts(expert_w, [None, None], (128, 128))


def test_dequant_fp8_experts_rejects_partial_missing_scale():
    expert_w = [torch.ones((128, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
    scale0 = torch.full((1, 1), 2.0, dtype=torch.float32)
    with pytest.raises(ValueError, match=r"\[1\]"):
        weights._dequant_fp8_experts(expert_w, [scale0, None], (128, 128))


def test_dequant_fp8_experts_rejects_scale_count_mismatch():
    expert_w = [torch.ones((128, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
    scale0 = torch.full((1, 1), 2.0, dtype=torch.float32)
    with pytest.raises(ValueError, match="scale count mismatch"):
        weights._dequant_fp8_experts(expert_w, [scale0], (128, 128))


def test_load_experts_from_checkpoint_rejects_missing_fp8_scale(tmp_path):
    missing = "model.layers.0.mlp.experts.1.down_proj.weight_scale_inv"
    checkpoint, metadata = _write_checkpoint(tmp_path, omit_keys=(missing,))
    with pytest.raises(FileNotFoundError, match="weight_scale_inv"):
        weights.load_experts_from_checkpoint_files(
            [str(checkpoint)],
            metadata,
            "model.layers",
            _moe_config(),
            layer_idx=0,
            block_size=(128, 128),
        )


def test_load_experts_from_checkpoint_dequantizes_with_scales(tmp_path):
    checkpoint, metadata = _write_checkpoint(tmp_path)
    gate_proj, up_proj, down_proj = weights.load_experts_from_checkpoint_files(
        [str(checkpoint)],
        metadata,
        "model.layers",
        _moe_config(),
        layer_idx=0,
        block_size=(128, 128),
    )
    for tensor in (gate_proj, up_proj, down_proj):
        assert tensor.dtype == torch.bfloat16
        assert tuple(tensor.shape) == (2, 128, 128)
        assert torch.all(tensor == 2.0)
