# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

safetensors_torch = pytest.importorskip("safetensors.torch")


SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"
PACKAGE_NAME = "kt_sft_bf16_loader_under_test"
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


def _moe_config(expert_num=2, intermediate_size=3):
    return arch.MOEArchConfig(
        moe_layer_attr="mlp",
        router_attr="gate",
        experts_attr="experts",
        weight_names=("gate_proj", "up_proj", "down_proj"),
        expert_num=expert_num,
        intermediate_size=intermediate_size,
        num_experts_per_tok=1,
    )


def _fused_tensors():
    gate = (
        torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4).to(torch.bfloat16)
    )
    up = gate + 100
    down = (
        torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3).to(torch.bfloat16)
    )
    return gate, up, torch.cat([gate, up], dim=1), down


def test_unsharded_fused_checkpoint_is_detected_without_shard_index(tmp_path):
    gate, up, gate_up, down = _fused_tensors()
    prefix = "model.layers.0.mlp.experts"
    checkpoint = tmp_path / "model.safetensors"
    safetensors_torch.save_file(
        {f"{prefix}.gate_up_proj": gate_up, f"{prefix}.down_proj": down},
        str(checkpoint),
    )

    loaded_gate, loaded_up, loaded_down = weights.load_experts_from_checkpoint_files(
        [str(checkpoint)],
        None,
        "model.layers",
        _moe_config(),
        layer_idx=0,
    )

    torch.testing.assert_close(loaded_gate, gate)
    torch.testing.assert_close(loaded_up, up)
    torch.testing.assert_close(loaded_down, down)


def test_sharded_fused_checkpoint_still_loads_with_weight_map(tmp_path):
    gate, up, gate_up, down = _fused_tensors()
    prefix = "model.layers.0.mlp.experts"
    checkpoint = tmp_path / "model-00001-of-00001.safetensors"
    safetensors_torch.save_file(
        {f"{prefix}.gate_up_proj": gate_up, f"{prefix}.down_proj": down},
        str(checkpoint),
    )
    metadata = {
        "weight_map": {
            f"{prefix}.gate_up_proj": checkpoint.name,
            f"{prefix}.down_proj": checkpoint.name,
        }
    }

    loaded_gate, loaded_up, loaded_down = weights.load_experts_from_checkpoint_files(
        [str(checkpoint)],
        metadata,
        "model.layers",
        _moe_config(),
        layer_idx=0,
    )

    torch.testing.assert_close(loaded_gate, gate)
    torch.testing.assert_close(loaded_up, up)
    torch.testing.assert_close(loaded_down, down)


def test_unsharded_per_expert_checkpoint_still_loads(tmp_path):
    prefix = "model.layers.0.mlp.experts"
    gate = (
        torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4).to(torch.bfloat16)
    )
    up = gate + 100
    down = (
        torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3).to(torch.bfloat16)
    )
    tensors = {}
    for expert_idx in range(2):
        tensors[f"{prefix}.{expert_idx}.gate_proj.weight"] = gate[expert_idx]
        tensors[f"{prefix}.{expert_idx}.up_proj.weight"] = up[expert_idx]
        tensors[f"{prefix}.{expert_idx}.down_proj.weight"] = down[expert_idx]
    checkpoint = tmp_path / "model.safetensors"
    safetensors_torch.save_file(tensors, str(checkpoint))

    loaded_gate, loaded_up, loaded_down = weights.load_experts_from_checkpoint_files(
        [str(checkpoint)],
        None,
        "model.layers",
        _moe_config(),
        layer_idx=0,
    )

    torch.testing.assert_close(loaded_gate, gate)
    torch.testing.assert_close(loaded_up, up)
    torch.testing.assert_close(loaded_down, down)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("reversed_files", [False, True])
def test_real_multifile_order_and_index(tmp_path, fused, indexed, reversed_files):
    gate, up, gate_up, down = _fused_tensors()
    prefix = "model.layers.0.mlp.experts"
    first, second = {}, {}
    if fused:
        first[f"{prefix}.gate_up_proj"] = gate_up
        second[f"{prefix}.down_proj"] = down
    else:
        for i in range(2):
            first[f"{prefix}.{i}.gate_proj.weight"] = gate[i]
            first[f"{prefix}.{i}.up_proj.weight"] = up[i]
            second[f"{prefix}.{i}.down_proj.weight"] = down[i]
    files = [tmp_path / "first.safetensors", tmp_path / "second.safetensors"]
    safetensors_torch.save_file(first, str(files[0]))
    safetensors_torch.save_file(second, str(files[1]))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    metadata = (
        {
            "weight_map": {
                **{k: files[0].name for k in first},
                **{k: files[1].name for k in second},
            }
        }
        if indexed
        else None
    )
    if reversed_files:
        files.reverse()
    actual = weights.load_experts_from_checkpoint_files(
        [str(p) for p in files], metadata, "model.layers", _moe_config(), layer_idx=0
    )
    for got, expected in zip(actual, [gate, up, down], strict=True):
        assert got.dtype == torch.bfloat16 and got.is_contiguous()
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    assert digests == {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }


def test_missing_down_remains_an_explicit_failure(tmp_path):
    _, _, gate_up, _ = _fused_tensors()
    path = tmp_path / "model.safetensors"
    safetensors_torch.save_file(
        {"model.layers.0.mlp.experts.gate_up_proj": gate_up}, str(path)
    )
    with pytest.raises(FileNotFoundError):
        weights.load_experts_from_checkpoint_files(
            [str(path)], None, "model.layers", _moe_config(), layer_idx=0
        )
