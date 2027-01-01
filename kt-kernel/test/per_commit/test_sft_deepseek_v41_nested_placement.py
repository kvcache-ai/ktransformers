# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.2, suite="default")


def _load_arch_module():
    restore_torch = False
    saved_torch = sys.modules.get("torch")
    saved_torch_nn = sys.modules.get("torch.nn")
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        restore_torch = True
        fake_nn = types.ModuleType("torch.nn")

        class _Module:
            pass

        class _ModuleList(list, _Module):
            pass

        fake_nn.Module = _Module
        fake_nn.ModuleList = _ModuleList
        fake_torch = types.ModuleType("torch")
        fake_torch.Tensor = type("Tensor", (), {})
        fake_torch.nn = fake_nn
        sys.modules["torch"] = fake_torch
        sys.modules["torch.nn"] = fake_nn

    try:
        module_path = Path(__file__).resolve().parents[2] / "python" / "sft" / "arch.py"
        spec = importlib.util.spec_from_file_location("kt_sft_arch_v41_placement_test", module_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module, module.nn.Module
    finally:
        if restore_torch:
            if saved_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = saved_torch
            if saved_torch_nn is None:
                sys.modules.pop("torch.nn", None)
            else:
                sys.modules["torch.nn"] = saved_torch_nn


ARCH, BASE_MODULE = _load_arch_module()


class _TrackableModule(BASE_MODULE):
    def __init__(self, label: str, moved: list[tuple[str, str]]):
        super().__init__()
        self._label = label
        self._moved = moved

    def to(self, device):
        self._moved.append((self._label, str(device)))
        return self


def _build_v41_model(config, moved: list[tuple[str, str]], *, wrapped_multimodal: bool):
    moe = _TrackableModule("moe", moved)
    moe.gate = _TrackableModule("router", moved)
    moe.experts = [_TrackableModule("expert0", moved)]
    moe.shared_experts = _TrackableModule("shared_experts", moved)

    layer0 = _TrackableModule("layer0", moved)
    layer0.engram = _TrackableModule("layer0.engram", moved)
    layer0.self_attn = _TrackableModule("layer0.self_attn", moved)
    layer0.mlp = moe

    text_container = _TrackableModule("text_container", moved)
    text_container.rotary_emb = _TrackableModule("rotary_emb", moved)
    text_container.engram_hash_state = _TrackableModule("engram_hash_state", moved)
    text_container.embed_tokens = _TrackableModule("embed_tokens", moved)
    text_container.norm = _TrackableModule("norm", moved)
    text_container.layers = [layer0]

    if not wrapped_multimodal:
        text_container.config = config
        text_container.lm_head = _TrackableModule("lm_head", moved)
        return text_container

    outer = _TrackableModule("outer", moved)
    outer.config = config
    outer.language_model = text_container
    outer.lm_head = _TrackableModule("lm_head", moved)
    return outer


class TestDeepSeekV41NestedPlacement(unittest.TestCase):
    def test_outer_deepseek_v41_text_moves_rotary_and_engram(self):
        moved: list[tuple[str, str]] = []
        config = SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            model_type="deepseek_v41_text",
            n_routed_experts=4,
            moe_intermediate_size=16,
            num_experts_per_tok=2,
        )
        model = _build_v41_model(config, moved, wrapped_multimodal=False)

        ARCH.move_non_experts_to_gpu(model, device="cuda:0")

        self.assertIn(("rotary_emb", "cuda:0"), moved)
        self.assertIn(("engram_hash_state", "cuda:0"), moved)
        self.assertIn(("layer0.engram", "cuda:0"), moved)
        self.assertIn(("shared_experts", "cuda:0"), moved)
        self.assertNotIn(("expert0", "cuda:0"), moved)

    def test_nested_text_config_deepseek_v41_text_moves_rotary_engram_and_supports_cpu_shared_experts(self):
        moved: list[tuple[str, str]] = []
        config = SimpleNamespace(
            architectures=["DeepseekV4ForConditionalGeneration"],
            model_type="deepseek_v41",
            text_config=SimpleNamespace(
                model_type="deepseek_v41_text",
                n_routed_experts=4,
                moe_intermediate_size=16,
                num_experts_per_tok=2,
            ),
        )
        model = _build_v41_model(config, moved, wrapped_multimodal=True)

        ARCH.move_non_experts_to_gpu(model, device="cuda:1", shared_experts_on_cpu=True)

        self.assertIn(("rotary_emb", "cuda:1"), moved)
        self.assertIn(("engram_hash_state", "cuda:1"), moved)
        self.assertIn(("layer0.engram", "cuda:1"), moved)
        self.assertIn(("router", "cuda:1"), moved)
        self.assertIn(("shared_experts", "cpu"), moved)
        self.assertNotIn(("expert0", "cuda:1"), moved)

    def test_non_v41_nested_text_config_rejects_cpu_shared_experts_and_skips_v41_only_modules(self):
        moved: list[tuple[str, str]] = []
        config = SimpleNamespace(
            architectures=["Qwen3VLMoeForConditionalGeneration"],
            model_type="qwen3_vl_moe",
            text_config=SimpleNamespace(
                model_type="qwen3_vl_moe_text",
                num_experts=4,
                moe_intermediate_size=16,
                num_experts_per_tok=2,
                shared_expert_intermediate_size=16,
            ),
        )
        model = _build_v41_model(config, moved, wrapped_multimodal=True)

        with self.assertRaises(ARCH.KTAMXConfigError):
            ARCH.move_non_experts_to_gpu(model, device="cuda:0", shared_experts_on_cpu=True)

        ARCH.move_non_experts_to_gpu(model, device="cuda:0", shared_experts_on_cpu=False)
        self.assertNotIn(("rotary_emb", "cuda:0"), moved)
        self.assertNotIn(("engram_hash_state", "cuda:0"), moved)
        self.assertNotIn(("layer0.engram", "cuda:0"), moved)


if __name__ == "__main__":
    unittest.main()
