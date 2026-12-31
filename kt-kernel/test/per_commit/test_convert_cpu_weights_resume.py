import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
MODEL_CONFIG = {
    "num_experts": 2,
    "num_experts_per_tok": 1,
    "hidden_size": 4,
    "moe_intermediate_size": 4,
    "num_hidden_layers": 5,
}


@pytest.fixture(params=["convert_cpu_weights", "convert_cpu_weights_ds4"])
def converter_cls(request):
    spec = importlib.util.spec_from_file_location(request.param, SCRIPTS_DIR / f"{request.param}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Converter(module.ConverterBase):
        """Replace the quantization kernel so that only the shard handling is tested."""

        fail_at_layer = None

        def _convert_layer_experts(self, layer_idx, expert_ids):
            if layer_idx == self.fail_at_layer:
                raise MemoryError(f"layer {layer_idx}")
            return {
                f"blk.{layer_idx}.ffn_up_exps.{expert}.numa.0.weight": torch.full((4,), layer_idx * 10 + expert)
                for expert in expert_ids
            }

    return Converter


@pytest.fixture
def model_dir(tmp_path):
    # Layer 0 is dense, layers 1-4 are MoE
    tensors = {"model.embed_tokens.weight": torch.ones(4), "model.layers.0.mlp.up_proj.weight": torch.ones(4)}
    for layer in range(1, 5):
        for expert in range(2):
            tensors[f"model.layers.{layer}.mlp.experts.{expert}.up_proj.weight"] = torch.ones(4)
    path = tmp_path / "model"
    path.mkdir()
    save_file(tensors, str(path / "model.safetensors"))
    return path


def _read_output(path: Path):
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted(path.glob("*.safetensors")):
        for key, tensor in load_file(str(shard)).items():
            assert index[key] == shard.name
            tensors[key] = tensor.tolist()
    assert tensors.keys() == index.keys()
    return index, tensors


def test_resume_keeps_layers_from_interrupted_run(converter_cls, model_dir, tmp_path):
    complete = tmp_path / "complete"
    converter_cls(str(model_dir), str(complete), MODEL_CONFIG).convert()

    resumed = tmp_path / "resumed"
    interrupted = converter_cls(str(model_dir), str(resumed), MODEL_CONFIG)
    interrupted.fail_at_layer = 3
    with pytest.raises(MemoryError):
        interrupted.convert()
    converter_cls(str(model_dir), str(resumed), MODEL_CONFIG).convert(resume_layer=3)

    assert _read_output(resumed) == _read_output(complete)


def test_resume_warns_about_layers_without_shards(converter_cls, model_dir, tmp_path, capsys):
    output = tmp_path / "output"
    converter_cls(str(model_dir), str(output), MODEL_CONFIG).convert(resume_layer=3)

    assert "for skipped layers [1, 2]" in capsys.readouterr().out
    _, tensors = _read_output(output)
    assert {key.split(".")[1] for key in tensors if "_exps." in key} == {"3", "4"}
