import ast
import importlib.util
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    from ci.ci_register import register_cpu_ci
except ImportError:  # pragma: no cover - allows standalone pytest execution
    def register_cpu_ci(**kwargs):
        return None


register_cpu_ci(est_time=0.1, suite="default")

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _load_function_from_script(script_name: str, func_name: str, namespace: dict):
    source = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=script_name)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            mod = ast.Module(body=[node], type_ignores=[])
            code = compile(mod, str(SCRIPTS_DIR / script_name), "exec")
            exec(code, namespace)  # noqa: S102
            return namespace[func_name]
    raise AssertionError(f"{func_name} not found in {script_name}")


def _make_fake_numpy_and_torch():
    class FakeArray:
        def __init__(self, data: bytes, dtype: str):
            self.data = data
            self.dtype = dtype

        def copy(self):
            return FakeArray(self.data, self.dtype)

    fake_np = types.ModuleType("numpy")
    fake_np.float32 = "float32"
    fake_np.int8 = "int8"

    def frombuffer(buf: bytes, dtype: str):
        itemsize = 4 if dtype == "float32" else 1
        if len(buf) % itemsize != 0:
            raise ValueError("buffer size must be a multiple of element size")
        return FakeArray(buf, dtype)

    fake_np.frombuffer = frombuffer

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = object
    fake_torch.from_numpy = lambda arr: arr
    return fake_np, fake_torch


class TestLoadBinaryTensorDtype(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.scale_dir = Path(self.tmpdir.name) / "upscaled-moe" / "_layer_0" / "_numa_0"
        self.scale_dir.mkdir(parents=True)
        self.quant_bytes = bytes([1, 2, 3, 4, 5])
        self.scale_bytes = struct.pack("<2f", 1.5, -2.5)
        self.quant_path = self.scale_dir / "MOE_INT4_gate_0_5Byte_quant_.kt"
        self.scale_path = self.scale_dir / "MOE_INT4_gate_0_8Byte_scale_.kt"
        self.quant_path.write_bytes(self.quant_bytes)
        self.scale_path.write_bytes(self.scale_bytes)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _run_loader_checks(self, script_name: str, func_name: str, is_method: bool):
        fake_np, fake_torch = _make_fake_numpy_and_torch()
        ns = {"os": os, "np": fake_np, "torch": fake_torch}
        loader = _load_function_from_script(script_name, func_name, ns)

        def call(path: Path):
            return loader(None, str(path)) if is_method else loader(str(path))

        quant_tensor = call(self.quant_path)
        self.assertEqual(quant_tensor.dtype, "int8")
        self.assertEqual(quant_tensor.data, self.quant_bytes)

        scale_tensor = call(self.scale_path)
        self.assertEqual(scale_tensor.dtype, "float32")
        self.assertEqual(scale_tensor.data, self.scale_bytes)

    def test_merge_cpu_weights_uses_basename_for_dtype(self):
        self._run_loader_checks("merge_cpu_weights.py", "load_binary_tensor", is_method=False)

    def test_convert_cpu_weights_uses_basename_for_dtype(self):
        self._run_loader_checks("convert_cpu_weights.py", "_load_binary_tensor", is_method=True)

    def test_convert_cpu_weights_ds4_uses_basename_for_dtype(self):
        self._run_loader_checks("convert_cpu_weights_ds4.py", "_load_binary_tensor", is_method=True)

    def test_merge_cpu_weights_module_load_with_scale_parent_dir(self):
        fake_np, fake_torch = _make_fake_numpy_and_torch()
        fake_safetensors_torch = types.ModuleType("safetensors.torch")
        fake_safetensors_torch.save_file = lambda *args, **kwargs: None
        fake_safetensors = types.ModuleType("safetensors")
        fake_safetensors.torch = fake_safetensors_torch
        stubs = {
            "numpy": fake_np,
            "torch": fake_torch,
            "safetensors": fake_safetensors,
            "safetensors.torch": fake_safetensors_torch,
        }
        with patch.dict(sys.modules, stubs):
            spec = importlib.util.spec_from_file_location(
                "merge_cpu_weights_under_test", SCRIPTS_DIR / "merge_cpu_weights.py"
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            quant_tensor = mod.load_binary_tensor(str(self.quant_path))
            scale_tensor = mod.load_binary_tensor(str(self.scale_path))
            self.assertEqual(quant_tensor.dtype, "int8")
            self.assertEqual(scale_tensor.dtype, "float32")


if __name__ == "__main__":
    unittest.main()
