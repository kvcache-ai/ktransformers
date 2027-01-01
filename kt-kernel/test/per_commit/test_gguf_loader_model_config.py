"""Regression tests for GGUFLoader.get_model_config num_experts metadata fallback.

``expert_feed_forward_length`` is the MoE intermediate width, not the number of
experts. Falling back to it when ``expert_count`` is absent returned the wrong
``num_experts`` and prevented tensor-shape fallback from reading ``gate_shape[0]``.

The loader module is imported as a top-level module (its directory is added to
sys.path) so the test does not pull in the compiled kt_kernel_ext extension via
utils/__init__.py.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="default")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python", "utils"))
import loader

GGUFLoader = loader.GGUFLoader


def _stub_gguf_loader(metadata, tensor_info=None):
    obj = GGUFLoader.__new__(GGUFLoader)
    obj.metadata = dict(metadata)
    obj.tensor_info = dict(tensor_info or {})
    return obj


class TestGGUFLoaderModelConfig(unittest.TestCase):
    def test_uses_expert_count_when_present(self):
        gguf = _stub_gguf_loader(
            {
                "general.architecture": "deepseek2",
                "deepseek2.expert_count": 64,
                "deepseek2.expert_feed_forward_length": 1408,
                "deepseek2.embedding_length": 2048,
                "deepseek2.expert_used_count": 6,
            }
        )
        cfg = gguf.get_model_config()
        self.assertEqual(cfg["num_experts"], 64)
        self.assertEqual(cfg["moe_intermediate_size"], 1408)
        self.assertEqual(cfg["hidden_size"], 2048)
        self.assertEqual(cfg["num_experts_per_tok"], 6)

    def test_does_not_use_expert_feed_forward_length_as_num_experts(self):
        gguf = _stub_gguf_loader(
            {
                "general.architecture": "deepseek2",
                "deepseek2.expert_feed_forward_length": 1408,
                "deepseek2.embedding_length": 2048,
            }
        )
        cfg = gguf.get_model_config()
        self.assertIsNone(cfg["num_experts"])
        self.assertEqual(cfg["moe_intermediate_size"], 1408)
        self.assertEqual(cfg["hidden_size"], 2048)

    def test_falls_back_to_gate_tensor_shape_when_expert_count_missing(self):
        gguf = _stub_gguf_loader(
            {
                "general.architecture": "deepseek2",
                "deepseek2.expert_feed_forward_length": 1408,
                "deepseek2.embedding_length": 2048,
            },
            tensor_info={
                "blk.0.ffn_gate_exps.weight": {"shape": (32, 1408, 2048)},
            },
        )
        cfg = gguf.get_model_config()
        self.assertEqual(cfg["num_experts"], 32)
        self.assertEqual(cfg["moe_intermediate_size"], 1408)
        self.assertEqual(cfg["hidden_size"], 2048)


if __name__ == "__main__":
    unittest.main()
