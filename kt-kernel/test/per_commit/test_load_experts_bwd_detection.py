"""Regression tests for SafeTensorLoader.load_experts per-projection backward weight detection."""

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

SafeTensorLoader = loader.SafeTensorLoader


class _FakeTensor:
    def __init__(self, key: str):
        self._key = key

    def numpy(self):
        return self._key


class _StubSafeTensorLoader(SafeTensorLoader):
    def __init__(self, keys):
        self.tensor_file_map = {k: "stub.safetensors" for k in keys}
        self.file_handle_map = {}
        self.tensor_type_map = {}
        self.tensor_device_map = {}

    def load_tensor(self, key: str, device: str = "cpu"):
        assert key in self.tensor_file_map, f"unexpected key requested: {key}"
        return _FakeTensor(key)


def _expert_keys(base_key: str, projs, n_experts: int = 2, n_numa: int = 2):
    keys = []
    for proj in projs:
        for expert in range(n_experts):
            for numa in range(n_numa):
                prefix = f"{base_key}.{proj}.{expert}.numa.{numa}"
                keys.append(f"{prefix}.weight")
                keys.append(f"{prefix}.scale")
    return keys


_FWD_PROJS = ("ffn_up_exps", "ffn_gate_exps", "ffn_down_exps")


class TestLoadExpertsBackwardDetection(unittest.TestCase):
    def test_forward_only_omits_bwd_keys(self):
        stub = _StubSafeTensorLoader(_expert_keys("blk.0", _FWD_PROJS))
        result = stub.load_experts("blk.0")
        bwd_keys = sorted(k for k in result if "bwd" in k)
        self.assertEqual(bwd_keys, [])

    def test_all_bwd_projections_loaded(self):
        projs = _FWD_PROJS + ("ffn_gate_bwd_exps", "ffn_up_bwd_exps", "ffn_down_bwd_exps")
        stub = _StubSafeTensorLoader(_expert_keys("blk.0", projs, n_experts=3, n_numa=2))
        result = stub.load_experts("blk.0")
        bwd_keys = sorted(k for k in result if "bwd" in k)
        self.assertEqual(
            bwd_keys,
            ["down_bwd", "down_bwd_scale", "gate_bwd", "gate_bwd_scale", "up_bwd", "up_bwd_scale"],
        )
        for key in bwd_keys:
            self.assertEqual(len(result[key]), 2)
            for numa_group in result[key]:
                self.assertEqual(len(numa_group), 3)

    def test_up_and_down_bwd_without_gate_bwd_loaded(self):
        projs = _FWD_PROJS + ("ffn_up_bwd_exps", "ffn_down_bwd_exps")
        stub = _StubSafeTensorLoader(_expert_keys("blk.0", projs, n_experts=2, n_numa=2))
        result = stub.load_experts("blk.0")
        bwd_keys = sorted(k for k in result if "bwd" in k)
        self.assertEqual(
            bwd_keys,
            ["down_bwd", "down_bwd_scale", "up_bwd", "up_bwd_scale"],
        )
        self.assertEqual(result["up_bwd"][1][0], "blk.0.ffn_up_bwd_exps.0.numa.1.weight")
        self.assertEqual(result["down_bwd_scale"][0][1], "blk.0.ffn_down_bwd_exps.1.numa.0.scale")

    def test_single_down_bwd_projection_without_gate_bwd_loaded(self):
        projs = _FWD_PROJS + ("ffn_down_bwd_exps",)
        stub = _StubSafeTensorLoader(_expert_keys("blk.0", projs, n_experts=1, n_numa=1))
        result = stub.load_experts("blk.0")
        bwd_keys = sorted(k for k in result if "bwd" in k)
        self.assertEqual(bwd_keys, ["down_bwd", "down_bwd_scale"])


if __name__ == "__main__":
    unittest.main()
