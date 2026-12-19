"""V4.1 checkpoint export contracts for export_dsv4_sglang_adapter; CPU only."""

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from kt_kernel.sft.artifacts import (
    FUSED_EXPERT_LORA_NAME,
    KT_ADAPTER_MANIFEST_NAME,
    _sha256_file,
)
from kt_kernel.sft.deepseek_v4 import inspect_native_checkpoint, prepare_non_expert_cache
from kt_kernel.sft.export_dsv4_sglang_adapter import export


def _build_v41_export_fixture(root: Path):
    source = root / "source"
    cache = root / "cache"
    adapter = root / "adapter"
    output = root / "output"
    source.mkdir()
    adapter.mkdir()

    hidden, inter, rank, alpha = 32, 32, 8, 16.0
    config = {
        "model_type": "deepseek_v41",
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
        "text_config": {
            "model_type": "deepseek_v41_text",
            "num_hidden_layers": 1,
            "n_routed_experts": 1,
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "engram_layer_ids": [0],
            "engram_num_embeddings": [4],
            "engram_head_dim": 32,
        },
    }
    (source / "config.json").write_text(json.dumps(config))

    tensors = {
        "layers.0.attn.wq_a.weight": torch.ones(hidden, hidden).to(torch.float8_e4m3fn),
        "layers.0.attn.wq_a.scale": torch.tensor([[0.5]]).to(torch.float8_e8m0fnu),
        "layers.0.engram.wkv.weight": torch.ones(hidden, hidden, dtype=torch.bfloat16),
        "layers.0.engram.embed.weight": torch.ones(4, 32).to(torch.float8_e4m3fn),
        "layers.0.engram.embed.scale": torch.ones(4, 1).to(torch.float8_e8m0fnu),
        "vision.patch.weight": torch.ones(4, 4, dtype=torch.bfloat16),
        "image_start": torch.ones(hidden, dtype=torch.bfloat16),
        "mtp.0.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
    }
    for proj in ("w1", "w2", "w3"):
        tensors[f"layers.0.ffn.experts.0.{proj}.weight"] = torch.zeros(
            inter, hidden // 2, dtype=torch.int8
        )
        tensors[f"layers.0.ffn.experts.0.{proj}.scale"] = torch.ones(
            inter, hidden // 32
        ).to(torch.float8_e8m0fnu)
    save_file(tensors, source / "source.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "source.safetensors" for k in tensors}})
    )

    prepare_non_expert_cache(str(source), str(cache))
    src_info = inspect_native_checkpoint(str(source))

    adapter_cfg = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "target_modules": ["q_a_proj", "wkv"],
    }
    (adapter / "adapter_config.json").write_text(json.dumps(adapter_cfg))

    std_tensors = {
        "base_model.model.model.layers.0.self_attn.q_a_proj.lora_A.weight": torch.full(
            (rank, hidden), 0.25, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.0.self_attn.q_a_proj.lora_B.weight": torch.full(
            (hidden, rank), 0.125, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.0.engram.wkv.lora_A.weight": torch.full(
            (rank, hidden), 0.25, dtype=torch.bfloat16
        ),
        "base_model.model.model.layers.0.engram.wkv.lora_B.weight": torch.full(
            (hidden, rank), 0.125, dtype=torch.bfloat16
        ),
    }
    save_file(std_tensors, adapter / "adapter_model.safetensors")

    fused_tensors = {}
    for proj in ("gate", "up", "down"):
        fused_tensors[f"layers.0.experts.{proj}_lora_a"] = torch.zeros(
            (1, rank, hidden), dtype=torch.bfloat16
        )
        fused_tensors[f"layers.0.experts.{proj}_lora_b"] = torch.zeros(
            (1, inter, rank), dtype=torch.bfloat16
        )
    save_file(fused_tensors, adapter / FUSED_EXPERT_LORA_NAME)

    artifacts = {}
    for name in ("adapter_config.json", "adapter_model.safetensors", FUSED_EXPERT_LORA_NAME):
        p = adapter / name
        artifacts[name] = {"size": p.stat().st_size, "sha256": _sha256_file(p)}
    manifest = {
        "status": "ready",
        "expert_weight_format": "mxfp4",
        "base": {"fingerprint": src_info["fingerprint"]},
        "lora": {"rank": rank, "alpha": alpha},
        "artifacts": artifacts,
    }
    (adapter / KT_ADAPTER_MANIFEST_NAME).write_text(json.dumps(manifest))

    return source, cache, adapter, output


class TestExportDSV41SglangAdapter(unittest.TestCase):
    def test_export_v41_unwraps_text_config_and_skips_v41_excludes(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, cache, adapter, output = _build_v41_export_fixture(Path(tmp))
            report = export(str(source), str(cache), str(adapter), str(output))
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["expert_exported_tensor_count"], 6)
            self.assertEqual(
                report["standard_pairs_consumed"],
                ["model.layers.0.engram.wkv", "model.layers.0.self_attn.q_a_proj"],
            )

            exported_cfg = json.loads((output / "model" / "config.json").read_text())
            self.assertEqual(exported_cfg["model_type"], "deepseek_v41")
            self.assertNotIn("quantization_config", exported_cfg)
            self.assertEqual(exported_cfg["text_config"]["num_nextn_predict_layers"], 0)
            self.assertTrue(exported_cfg["text_config"]["use_cache"])

            merged = load_file(output / "model" / "non-experts-000.safetensors")
            # Base 0.5 + (16/8) * (8 * 0.25 * 0.125) = 0.5 + 0.5 = 1.0
            self.assertTrue(
                torch.allclose(merged["layers.0.attn.wq_a.weight"].float(), torch.ones(32, 32))
            )
            # Base 1.0 + 0.5 = 1.5
            self.assertTrue(
                torch.allclose(
                    merged["layers.0.engram.wkv.weight"].float(), torch.full((32, 32), 1.5)
                )
            )
            self.assertNotIn("vision.patch.weight", merged)
            self.assertNotIn("image_start", merged)
            self.assertNotIn("layers.0.engram.embed.weight", merged)


if __name__ == "__main__":
    unittest.main()
