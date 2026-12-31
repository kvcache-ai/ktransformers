"""CPU-only coverage for shared Safetensors checkpoint indexes."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python" / "utils"))
import loader


class TestSharedSafeTensorCheckpoint(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.first = self.make_checkpoint("first", 1)
        self.second = self.make_checkpoint("second", 2)

    def make_checkpoint(self, name, value):
        root = self.root / name
        root.mkdir()
        save_file({"weight": torch.tensor([value])}, str(root / "weights.safetensors"))
        return root

    def test_single_file_keeps_its_weights_and_allows_nested_shards(self):
        save_file({"weight": torch.tensor([9])}, str(self.root / "model.safetensors"))
        nested = self.root / "checkpoint-500" / "model"
        nested.mkdir(parents=True)
        save_file({"weight": torch.tensor([5])}, str(nested / "model.safetensors"))
        save_file({"other": torch.tensor([3])}, str(self.second / "weights.safetensors"))

        checkpoint = loader.SafeTensorLoader.for_checkpoint(self.root)
        self.assertEqual(checkpoint.load_tensor("weight").item(), 9)
        self.assertEqual(checkpoint.load_tensor("other").item(), 3)
        checkpoint.close_all_handles()
        self.assertEqual(checkpoint.load_tensor("weight").item(), 9)

    def test_nested_model_does_not_change_expert_format(self):
        prefix = "model.layers.0.mlp.experts"
        weights = {f"{prefix}.0.{proj}_proj.weight": torch.ones(1, 1) for proj in ("gate", "up", "down")}
        save_file(weights, str(self.root / "model.safetensors"))
        nested = self.root / "backup"
        nested.mkdir()
        packed = {f"{prefix}.gate_up_proj": torch.zeros(1, 2, 1), f"{prefix}.down_proj": torch.zeros(1, 1, 1)}
        save_file(packed, str(nested / "model.safetensors"))

        checkpoint = loader.BF16SafeTensorLoader.for_checkpoint(self.root)
        self.assertEqual(checkpoint.load_experts("model.layers.0")["gate"][0].item(), 1)

    def test_packed_experts_can_span_root_and_nested_shards(self):
        prefix = "model.layers.0.mlp.experts"
        save_file({f"{prefix}.down_proj": torch.ones(1, 1, 1)}, str(self.root / "model.safetensors"))
        save_file({f"{prefix}.gate_up_proj": torch.ones(1, 2, 1)}, str(self.first / "weights.safetensors"))
        experts = loader.BF16SafeTensorLoader(self.root).load_experts("model.layers.0")
        self.assertEqual(experts["gate"][0].item(), 1)
        self.assertEqual(experts["down"][0].item(), 1)

    def test_index_excludes_nested_checkpoint(self):
        save_file({"weight": torch.tensor([9]), "extra": torch.tensor([3])}, str(self.root / "model.safetensors"))
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"weight": "model.safetensors"}})
        )
        with patch.object(loader, "safe_open", wraps=loader.safe_open) as opened:
            checkpoint = loader.SafeTensorLoader.for_checkpoint(self.root)
            self.assertIs(checkpoint, loader.SafeTensorLoader.for_checkpoint(self.root))
            opened.assert_not_called()
            self.assertFalse(checkpoint.has_tensor("extra"))
            self.assertEqual(checkpoint.load_tensor("weight").item(), 9)
            checkpoint.close_all_handles()
            self.assertEqual(checkpoint.load_tensor("weight").item(), 9)
            self.assertEqual(opened.call_count, 2)

    def test_index_selects_nested_shards_with_same_basename(self):
        save_file({"weight": torch.tensor([9])}, str(self.root / "model.safetensors"))
        weight_map = {"weight": "first/weights.safetensors", "other": "second/weights.safetensors"}
        save_file({"weight": torch.tensor([2]), "other": torch.tensor([3])}, str(self.second / "weights.safetensors"))
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
        checkpoint = loader.SafeTensorLoader(self.root)
        self.assertEqual(checkpoint.load_tensor("weight").item(), 1)
        self.assertEqual(checkpoint.load_tensor("other").item(), 3)

    def test_format_detection_with_experts_last_in_index(self):
        # The index can list non-expert tensors first regardless of shard order.
        other = {f"vision.{i}.weight": torch.ones(1) for i in range(2000)}
        # A dense layer can use a different FP8 scale suffix from routed experts.
        other["model.layers.0.mlp.w1.weight_scale_inv"] = torch.ones(1)
        save_file(other, str(self.root / "02.safetensors"))
        packed = {
            "model.layers.0.mlp.experts.gate_up_proj": torch.ones(1, 2, 1, dtype=torch.bfloat16),
            "model.layers.0.mlp.experts.down_proj": torch.ones(1, 1, 1, dtype=torch.bfloat16),
        }

        def mixtral(*suffixes):
            return {
                f"model.layers.0.block_sparse_moe.experts.0.{proj}.{suffix}": torch.ones(1)
                for proj in ("w1", "w2", "w3")
                for suffix in suffixes
            }

        for cls, experts in (
            (loader.BF16SafeTensorLoader, packed),
            (loader.FP8SafeTensorLoader, mixtral("weight", "weight_scale")),
            (loader.GPTQSafeTensorLoader, mixtral("qweight", "scales")),
        ):
            with self.subTest(loader=cls.__name__):
                save_file(experts, str(self.root / "01.safetensors"))
                weight_map = dict.fromkeys(other, "02.safetensors")
                weight_map.update(dict.fromkeys(experts, "01.safetensors"))
                (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
                self.assertEqual(cls(self.root).load_experts("model.layers.0")["gate"][0].item(), 1)

    def test_unindexed_nested_shards_with_same_basename(self):
        save_file({"other": torch.tensor([3])}, str(self.second / "weights.safetensors"))
        checkpoint = loader.SafeTensorLoader(self.root)
        self.assertEqual(checkpoint.load_tensor("weight").item(), 1)
        self.assertEqual(checkpoint.load_tensor("other").item(), 3)

    def test_invalid_index_does_not_fall_back_to_scanning(self):
        index = self.root / "model.safetensors.index.json"
        for weight_map in ({}, {"weight": None}, {"weight": "../weights.safetensors"}):
            with self.subTest(weight_map=weight_map):
                index.write_text(json.dumps({"weight_map": weight_map}))
                with self.assertRaises(ValueError):
                    loader.SafeTensorLoader(self.root)
        index.write_text(json.dumps({"weight_map": {"weight": "missing.safetensors"}}))
        with self.assertRaises(FileNotFoundError):
            loader.SafeTensorLoader(self.root)

    def test_isolates_distinct_checkpoints_and_reuses_resolved_alias(self):
        path = self.root / "selected"
        path.symlink_to(self.first, target_is_directory=True)
        first = loader.SafeTensorLoader.for_checkpoint(path)
        self.assertIs(first, loader.SafeTensorLoader.for_checkpoint(self.first))
        path.unlink()
        path.symlink_to(self.second, target_is_directory=True)
        second = loader.SafeTensorLoader.for_checkpoint(path)
        self.assertIsNot(first, second)
        self.assertEqual(first.load_tensor("weight").item(), 1)
        self.assertEqual(second.load_tensor("weight").item(), 2)
        self.assertIs(first, loader.SafeTensorLoader.for_checkpoint(self.first))

    def test_cache_does_not_own_unreferenced_checkpoint(self):
        first = loader.SafeTensorLoader.for_checkpoint(self.first)
        observed = weakref.ref(first)
        del first
        self.assertIsNone(observed())

    def test_parallel_requests_publish_one_index(self):
        with patch.object(loader, "safe_open", wraps=loader.safe_open) as opened:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first, second = pool.map(loader.SafeTensorLoader.for_checkpoint, [self.first, self.first])
        self.assertIs(first, second)
        self.assertEqual(opened.call_count, 1)


if __name__ == "__main__":
    unittest.main()
