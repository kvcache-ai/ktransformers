# SPDX-License-Identifier: Apache-2.0
"""Regression tests for FP8/BF16 SafeTensorLoader scale-format order independence and VL prefix resolution."""

import os
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


def _install_optional_dependency_stubs() -> None:
    try:
        import torch  # noqa: F401
    except ModuleNotFoundError:
        sys.modules["torch"] = types.ModuleType("torch")

    try:
        from safetensors import safe_open  # noqa: F401
    except ModuleNotFoundError:
        st_mod = types.ModuleType("safetensors")
        st_mod.safe_open = lambda *args, **kwargs: None
        sys.modules["safetensors"] = st_mod

    try:
        from gguf.gguf_reader import GGUFReader  # noqa: F401
    except ModuleNotFoundError:
        gguf_pkg = types.ModuleType("gguf")
        gguf_reader_mod = types.ModuleType("gguf.gguf_reader")
        gguf_reader_mod.GGUFReader = object
        gguf_pkg.gguf_reader = gguf_reader_mod
        sys.modules["gguf"] = gguf_pkg
        sys.modules["gguf.gguf_reader"] = gguf_reader_mod


_install_optional_dependency_stubs()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "python", "utils"))
import loader  # noqa: E402

FP8SafeTensorLoader = loader.FP8SafeTensorLoader
BF16SafeTensorLoader = loader.BF16SafeTensorLoader


class _FakeTensor:
    def __init__(self, key: str, shape=(64,)):
        self.key = key
        self.shape = tuple(shape)

    def dim(self) -> int:
        return len(self.shape)

    def squeeze(self, axis: int):
        shape = list(self.shape)
        if shape[axis] == 1:
            shape.pop(axis)
        return _FakeTensor(self.key, tuple(shape))

    def contiguous(self):
        return self


def _make_fp8_loader(keys, shapes=None, scale_suffix=None, is_per_channel=None) -> FP8SafeTensorLoader:
    shapes = shapes or {}
    obj = FP8SafeTensorLoader.__new__(FP8SafeTensorLoader)
    obj.tensor_file_map = {k: "stub.safetensors" for k in keys}
    obj.file_handle_map = {}
    obj.tensor_type_map = {}
    obj.tensor_device_map = {}
    obj._detected_format = None
    obj._scale_suffix = scale_suffix
    obj._is_per_channel = bool(is_per_channel) if is_per_channel is not None else False
    obj._is_vl_model = False
    obj.load_tensor = lambda k, device="cpu": _FakeTensor(k, shapes.get(k, (64,)))
    obj._detect_format()
    return obj


def _make_bf16_loader(keys) -> BF16SafeTensorLoader:
    obj = BF16SafeTensorLoader.__new__(BF16SafeTensorLoader)
    obj.tensor_file_map = {k: "stub.safetensors" for k in keys}
    obj.file_handle_map = {}
    obj.tensor_type_map = {}
    obj.tensor_device_map = {}
    obj._detected_format = None
    obj._is_vl_model = False
    obj.load_tensor = lambda k, device="cpu": _FakeTensor(k, (64, 64))
    obj._detect_format()
    return obj


class TestFP8AndBF16LoaderDetection(unittest.TestCase):
    def test_fp8_scale_format_selection_is_independent_of_tensor_key_order(self):
        """Regression test for #2491: dual weight_scale + weight_scale_inv checkpoints."""
        w_key = "model.layers.0.mlp.experts.0.gate_proj.weight"
        inv_key = "model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"
        sc_key = "model.layers.0.mlp.experts.0.gate_proj.weight_scale"
        shapes = {inv_key: (4, 4), sc_key: (64,)}

        inv_first = _make_fp8_loader([w_key, inv_key, sc_key], shapes=shapes)
        scale_first = _make_fp8_loader([w_key, sc_key, inv_key], shapes=shapes)

        self.assertEqual(inv_first._scale_suffix, "weight_scale_inv")
        self.assertFalse(inv_first.is_per_channel())
        self.assertEqual(scale_first._scale_suffix, "weight_scale_inv")
        self.assertFalse(scale_first.is_per_channel())

    def test_fp8_vl_per_channel_rewrites_language_model_prefix(self):
        """Regression test for #2492: per-channel FP8 VL checkpoints must rewrite model.layers."""
        keys = []
        shapes = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w = f"model.language_model.layers.0.mlp.experts.0.{proj}.weight"
            s = f"model.language_model.layers.0.mlp.experts.0.{proj}.weight_scale"
            keys.extend([w, s])
            shapes[w] = (64, 64)
            shapes[s] = (64, 1)

        loader_obj = _make_fp8_loader(keys, shapes=shapes)
        self.assertTrue(loader_obj._is_vl_model)
        self.assertTrue(loader_obj.is_per_channel())
        cands = loader_obj._get_experts_prefix_candidates("model.layers.0")
        self.assertEqual(cands[0], "model.language_model.layers.0.mlp.experts")

        loaded = loader_obj.load_experts("model.layers.0")
        self.assertEqual(len(loaded["gate"]), 1)
        self.assertEqual(loaded["gate_scale"][0].shape, (64,))

    def test_bf16_non_packed_vl_rewrites_language_model_prefix(self):
        """Regression test for #2493: per-expert BF16 VL checkpoints must match packed VL fallback."""
        vision_keys = [f"model.visual.blocks.{i}.attn.qkv.weight" for i in range(1050)]
        expert_keys = [
            f"model.language_model.layers.0.mlp.experts.0.{proj}.weight"
            for proj in ("gate_proj", "up_proj", "down_proj")
        ]
        loader_obj = _make_bf16_loader(vision_keys + expert_keys)
        self.assertEqual(loader_obj._detected_format, "deepseek")
        self.assertTrue(loader_obj._is_vl_model)

        cands = loader_obj._get_experts_prefix_candidates("model.layers.0")
        self.assertEqual(cands[0], "model.language_model.layers.0.mlp.experts")

        loaded = loader_obj.load_experts("model.layers.0")
        self.assertEqual(len(loaded["gate"]), 1)
        self.assertEqual(loaded["up"][0].key, "model.language_model.layers.0.mlp.experts.0.up_proj.weight")


if __name__ == "__main__":
    unittest.main()
