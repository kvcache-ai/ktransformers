"""Regression tests for BF16SafeTensorLoader dtype normalization and validation."""

import re
import sys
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

UTILS_DIR = Path(__file__).resolve().parents[2] / "python" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))
import loader as loader_mod  # noqa: E402


def _write_standard_checkpoint(ckpt_dir: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    tensors = {}
    for eid in range(2):
        for proj, shape in (("gate_proj", (8, 16)), ("up_proj", (8, 16)), ("down_proj", (16, 8))):
            key = f"model.layers.0.mlp.experts.{eid}.{proj}.weight"
            if dtype.is_floating_point:
                tensors[key] = torch.randn(shape, dtype=torch.float32).to(dtype)
            else:
                tensors[key] = torch.zeros(shape, dtype=dtype)
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    return tensors


def _write_packed_checkpoint(ckpt_dir: Path, dtype: torch.dtype) -> dict[str, torch.Tensor]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1)
    if dtype.is_floating_point:
        gate_up = torch.randn((2, 16, 16), dtype=torch.float32).to(dtype)
        down = torch.randn((2, 16, 8), dtype=torch.float32).to(dtype)
    else:
        gate_up = torch.zeros((2, 16, 16), dtype=dtype)
        down = torch.zeros((2, 16, 8), dtype=dtype)
    tensors = {
        "model.layers.0.mlp.experts.gate_up_proj": gate_up,
        "model.layers.0.mlp.experts.down_proj": down,
    }
    save_file(tensors, str(ckpt_dir / "model.safetensors"))
    return tensors


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_bf16_loader_normalizes_standard_experts(tmp_path, dtype):
    src = _write_standard_checkpoint(tmp_path, dtype)
    ckpt_loader = loader_mod.BF16SafeTensorLoader(str(tmp_path))
    try:
        weights = ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()
    for eid in range(2):
        for short, proj in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            actual = weights[short][eid]
            expected = src[f"model.layers.0.mlp.experts.{eid}.{proj}.weight"].to(torch.bfloat16)
            assert actual.dtype == torch.bfloat16
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_bf16_loader_normalizes_packed_experts(tmp_path, dtype):
    src = _write_packed_checkpoint(tmp_path, dtype)
    ckpt_loader = loader_mod.BF16SafeTensorLoader(str(tmp_path))
    try:
        weights = ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()
    gate_up = src["model.layers.0.mlp.experts.gate_up_proj"].to(torch.bfloat16)
    down = src["model.layers.0.mlp.experts.down_proj"].to(torch.bfloat16)
    for eid in range(2):
        for actual, expected in (
            (weights["gate"][eid], gate_up[eid, :8, :]),
            (weights["up"][eid], gate_up[eid, 8:, :]),
            (weights["down"][eid], down[eid]),
        ):
            assert actual.dtype == torch.bfloat16
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("bad_dtype", [torch.uint8, torch.int32])
def test_bf16_loader_rejects_non_float_standard_experts(tmp_path, bad_dtype):
    _write_standard_checkpoint(tmp_path, bad_dtype)
    ckpt_loader = loader_mod.BF16SafeTensorLoader(str(tmp_path))
    expected_key = "model.layers.0.mlp.experts.0.gate_proj.weight"
    try:
        with pytest.raises(TypeError, match=f"{re.escape(expected_key)}.*{re.escape(str(bad_dtype))}"):
            ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()


@pytest.mark.parametrize("bad_dtype", [torch.uint8, torch.int32])
def test_bf16_loader_rejects_non_float_packed_experts(tmp_path, bad_dtype):
    _write_packed_checkpoint(tmp_path, bad_dtype)
    ckpt_loader = loader_mod.BF16SafeTensorLoader(str(tmp_path))
    expected_key = "model.layers.0.mlp.experts.gate_up_proj"
    try:
        with pytest.raises(TypeError, match=f"{re.escape(expected_key)}.*{re.escape(str(bad_dtype))}"):
            ckpt_loader.load_experts("model.layers.0")
    finally:
        ckpt_loader.close_all_handles()
