# SPDX-License-Identifier: Apache-2.0
"""Check native FP8 scale lookup for shared and separate checkpoint shards."""

import sys
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


@pytest.mark.parametrize("split_shards", [False, True])
def test_indexed_fp8_scale(tmp_path, split_shards):
    from kt_kernel.sft.deepseek_v4 import read_native_non_expert_tensor

    weight_key = "layers.0.attn.wq_a.weight"
    scale_key = "layers.0.attn.wq_a.scale"
    weight_map = {
        weight_key: "weights.safetensors",
        scale_key: "scales.safetensors" if split_shards else "weights.safetensors",
    }
    weight = torch.ones((32, 64), dtype=torch.float8_e4m3fn)
    scale = torch.tensor([[126, 128]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    if split_shards:
        save_file({weight_key: weight}, tmp_path / weight_map[weight_key])
        save_file({scale_key: scale}, tmp_path / weight_map[scale_key])
    else:
        save_file({weight_key: weight, scale_key: scale}, tmp_path / weight_map[weight_key])
    with safe_open(tmp_path / weight_map[weight_key], framework="pt", device="cpu") as handle:
        actual = read_native_non_expert_tensor(handle, weight_key, tmp_path, weight_map, v41=True)
    expected = torch.tensor([0.5] * 32 + [2.0] * 32, dtype=torch.bfloat16).expand(32, -1)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
