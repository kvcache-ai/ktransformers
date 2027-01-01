import json
import os
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

try:
    import kt_kernel  # noqa: F401
except Exception:
    _pkg = types.ModuleType("kt_kernel")
    _pkg.__path__ = [str(Path(__file__).resolve().parents[2] / "python")]
    sys.modules["kt_kernel"] = _pkg

from kt_kernel.cli.commands import model as model_cmd


def _fake_safe_open_factory(shard_keys_by_name: dict[str, list[str]]):
    @contextmanager
    def _fake_safe_open(file_path, framework="pt", device="cpu"):
        name = Path(file_path).name
        keys = shard_keys_by_name.get(name, [])
        yield types.SimpleNamespace(keys=lambda: keys)

    return _fake_safe_open


class TestIsAmxWeightsAllShards(unittest.TestCase):
    def test_detects_amx_keys_in_first_and_fourth_shards(self):
        fake_safetensors = types.ModuleType("safetensors")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(1, 5):
                (root / f"model-0000{idx}-of-00004.safetensors").write_bytes(b"")

            # Control: .numa.0. in 1st shard
            fake_safetensors.safe_open = _fake_safe_open_factory(
                {
                    "model-00001-of-00004.safetensors": ["model.layers.0.mlp.experts.numa.0.gate"],
                }
            )
            with patch.dict(sys.modules, {"safetensors": fake_safetensors}):
                self.assertEqual(model_cmd.is_amx_weights(root), (True, 1))

            # Trigger: first 3 shards contain dense layers only; 4th shard contains .numa.0. and .numa.1.
            fake_safetensors.safe_open = _fake_safe_open_factory(
                {
                    "model-00001-of-00004.safetensors": ["model.embed_tokens.weight"],
                    "model-00002-of-00004.safetensors": ["model.layers.0.self_attn.q_proj.weight"],
                    "model-00003-of-00004.safetensors": ["model.layers.1.self_attn.q_proj.weight"],
                    "model-00004-of-00004.safetensors": [
                        "model.layers.3.mlp.experts.numa.0.gate",
                        "model.layers.3.mlp.experts.numa.1.gate",
                    ],
                }
            )
            with patch.dict(sys.modules, {"safetensors": fake_safetensors}):
                self.assertEqual(model_cmd.is_amx_weights(root), (True, 2))

            # Non-AMX shards still return (False, 0)
            fake_safetensors.safe_open = _fake_safe_open_factory(
                {
                    "model-00001-of-00004.safetensors": ["model.embed_tokens.weight"],
                    "model-00004-of-00004.safetensors": ["lm_head.weight"],
                }
            )
            with patch.dict(sys.modules, {"safetensors": fake_safetensors}):
                self.assertEqual(model_cmd.is_amx_weights(root), (False, 0))

    def test_partial_numa_index_uses_max_plus_one_and_supports_index_json(self):
        fake_safetensors = types.ModuleType("safetensors")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model-00001-of-00001.safetensors").write_bytes(b"")
            fake_safetensors.safe_open = _fake_safe_open_factory(
                {
                    "model-00001-of-00001.safetensors": ["model.layers.0.mlp.experts.numa.1.gate"],
                }
            )
            with patch.dict(sys.modules, {"safetensors": fake_safetensors}):
                self.assertEqual(model_cmd.is_amx_weights(root), (True, 2))

            # Index-backed detection without needing shard headers
            indexed_dir = root / "indexed"
            indexed_dir.mkdir()
            (indexed_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00008.safetensors",
                            "model.layers.7.mlp.experts.numa.3.up": "model-00008-of-00008.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            fake_safetensors.safe_open = _fake_safe_open_factory({})
            with patch.dict(sys.modules, {"safetensors": fake_safetensors}):
                self.assertEqual(model_cmd.is_amx_weights(indexed_dir), (True, 4))


if __name__ == "__main__":
    unittest.main()
