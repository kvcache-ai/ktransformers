import importlib.util
import json
import os
import struct
import sys
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.5, suite="default")

REPO_ROOT = Path(__file__).resolve().parents[3]
KT_SFT_UTIL = REPO_ROOT / "archive" / "kt-sft" / "ktransformers" / "util"
KT_ARCH_UTIL = REPO_ROOT / "archive" / "ktransformers" / "util"


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _write_minimal_gguf_v3(path: Path, tensor_name: str, values_f32: list[float], arch: str = "llama") -> None:
    """Write a minimal valid GGUF v3 file with 1 string KV and 1 1D F32 tensor."""
    header = bytearray(b"GGUF")
    header += struct.pack("<IQQ", 3, 1, 1)
    # KV 0: general.architecture = string (GGUF type 8)
    header += _gguf_string("general.architecture")
    header += struct.pack("<I", 8)
    header += _gguf_string(arch)
    # Tensor 0: 1D F32 (GGMLQuantizationType.F32 == 0), offset 0
    header += _gguf_string(tensor_name)
    header += struct.pack("<I", 1)
    header += struct.pack("<Q", len(values_f32))
    header += struct.pack("<I", 0)
    header += struct.pack("<Q", 0)
    # Align data section to 32 bytes
    pad = (32 - (len(header) % 32)) % 32
    header += b"\x00" * pad
    payload = struct.pack(f"<{len(values_f32)}f", *values_f32)
    path.write_bytes(bytes(header) + payload)


def _write_fake_safetensors(path: Path, tensors: dict[str, list[float]]) -> None:
    """Write a valid .safetensors file (8-byte header size + JSON header + F32 bytes)."""
    meta = {}
    body = bytearray()
    for name, vals in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        start = len(body)
        body += raw
        meta[name] = {"dtype": "F32", "shape": [len(vals)], "data_offsets": [start, len(body)]}
    header_bytes = json.dumps(meta).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(body))


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.asarray(arr)
        self.dtype = "float32"

    @property
    def shape(self):
        return self._arr.shape

    def to(self, *_args, **_kwargs):
        return self

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeTensor(self._arr.reshape(shape))

    def tolist(self):
        return self._arr.tolist()


class _FakeSafeOpenHandle:
    def __init__(self, path: str):
        raw = Path(path).read_bytes()
        header_len = struct.unpack("<Q", raw[:8])[0]
        self._meta = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
        self._body = raw[8 + header_len :]

    def keys(self):
        return list(self._meta.keys())

    def get_tensor(self, key: str):
        entry = self._meta[key]
        start, end = entry["data_offsets"]
        arr = np.frombuffer(self._body[start:end], dtype=np.float32).copy()
        return _FakeTensor(arr)


def _load_archived_custom_loader(util_dir: Path, *, simulate_npu: bool):
    """Import archived custom_loader.py in an isolated module namespace."""
    saved_modules = {
        k: sys.modules[k]
        for k in list(sys.modules)
        if k in ("torch", "torch_npu", "KTransformersOps", "safetensors", "safetensors.torch")
        or k.startswith("ktransformers")
    }
    stack = ExitStack()
    try:
        fake_torch = types.ModuleType("torch")
        fake_torch.xpu = types.SimpleNamespace(is_available=lambda: False)
        fake_torch.npu = types.SimpleNamespace(is_available=lambda: simulate_npu)
        fake_torch.float16 = "float16"
        fake_torch.float32 = "float32"
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.Tensor = _FakeTensor
        fake_torch.get_default_dtype = lambda: "float32"
        fake_torch.from_numpy = lambda arr: _FakeTensor(arr)
        fake_torch.empty = lambda shape, **_kw: _FakeTensor(np.empty(shape, dtype=np.float32))

        fake_safetensors = types.ModuleType("safetensors")
        fake_safetensors.safe_open = lambda file_path, framework="pt": _FakeSafeOpenHandle(file_path)
        fake_safetensors_torch = types.ModuleType("safetensors.torch")
        fake_safetensors_torch.save_file = lambda *_a, **_kw: None

        fake_fp8 = types.ModuleType("ktransformers.ktransformers_ext.triton.fp8gemm")
        fake_fp8.fp8_gemm = None
        fake_fp8.act_quant = None
        fake_fp8.weight_dequant = None

        fake_utils = types.ModuleType("ktransformers.util.utils")
        fake_utils.use_torch_npu = simulate_npu

        pkg_kt = types.ModuleType("ktransformers")
        pkg_util = types.ModuleType("ktransformers.util")
        pkg_ext = types.ModuleType("ktransformers.ktransformers_ext")
        pkg_tri = types.ModuleType("ktransformers.ktransformers_ext.triton")

        inject = {
            "torch": fake_torch,
            "KTransformersOps": types.ModuleType("KTransformersOps"),
            "safetensors": fake_safetensors,
            "safetensors.torch": fake_safetensors_torch,
            "ktransformers": pkg_kt,
            "ktransformers.util": pkg_util,
            "ktransformers.util.utils": fake_utils,
            "ktransformers.ktransformers_ext": pkg_ext,
            "ktransformers.ktransformers_ext.triton": pkg_tri,
            "ktransformers.ktransformers_ext.triton.fp8gemm": fake_fp8,
        }
        if simulate_npu:
            fake_torch_npu = types.ModuleType("torch_npu")
            fake_torch_npu.npu = types.SimpleNamespace(is_available=lambda: True)
            inject["torch_npu"] = fake_torch_npu
        else:
            sys.modules.pop("torch_npu", None)

        stack.enter_context(patch.dict(sys.modules, inject))

        gguf_spec = importlib.util.spec_from_file_location(
            "ktransformers.util.custom_gguf", str(util_dir / "custom_gguf.py")
        )
        assert gguf_spec is not None and gguf_spec.loader is not None
        gguf_mod = importlib.util.module_from_spec(gguf_spec)
        sys.modules["ktransformers.util.custom_gguf"] = gguf_mod
        gguf_spec.loader.exec_module(gguf_mod)

        loader_spec = importlib.util.spec_from_file_location(
            "ktransformers.util.custom_loader", str(util_dir / "custom_loader.py")
        )
        assert loader_spec is not None and loader_spec.loader is not None
        loader_mod = importlib.util.module_from_spec(loader_spec)
        sys.modules["ktransformers.util.custom_loader"] = loader_mod
        loader_spec.loader.exec_module(loader_mod)
        return loader_mod
    finally:
        stack.close()
        for k in list(sys.modules):
            if (
                k in ("torch", "torch_npu", "KTransformersOps", "safetensors", "safetensors.torch")
                or k.startswith("ktransformers")
            ) and k not in saved_modules:
                sys.modules.pop(k, None)
        sys.modules.update(saved_modules)


def _close_loader_mmaps(loader) -> None:
    for arr in getattr(loader, "file_data_map", {}).values():
        mm = getattr(arr, "_mmap", None)
        if mm is not None:
            mm.close()
    loader.file_data_map.clear()


class TestArchivedGGUFLoaderExplicitFile(unittest.TestCase):
    def test_explicit_gguf_file_overrides_sibling_safetensors_and_sibling_gguf(self):
        cases = [
            ("archive/kt-sft", KT_SFT_UTIL, False),
            ("archive/ktransformers (cpu)", KT_ARCH_UTIL, False),
            ("archive/ktransformers (npu)", KT_ARCH_UTIL, True),
        ]
        for label, util_dir, simulate_npu in cases:
            with self.subTest(variant=label), TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                target_gguf = tmp_path / "target.gguf"
                other_gguf = tmp_path / "zzz_other.gguf"
                sibling_st = tmp_path / "model.safetensors"

                _write_minimal_gguf_v3(target_gguf, "blk.0.attn_norm.weight", [1.5, -2.0, 3.25, 4.0])
                _write_minimal_gguf_v3(other_gguf, "blk.0.attn_norm.weight", [-7.0, -7.0, -7.0, -7.0])
                _write_fake_safetensors(sibling_st, {"blk.0.attn_norm.weight": [99.0, 99.0, 99.0, 99.0]})

                mod = _load_archived_custom_loader(util_dir, simulate_npu=simulate_npu)
                for build_fn in (mod.GGUFLoader, mod.ModelLoaderFactory.create_loader):
                    loader = build_fn(str(target_gguf))
                    try:
                        self.assertIsInstance(loader, mod.GGUFLoader)
                        self.assertIsNone(loader.safetensor_loader)
                        self.assertIn("blk.0.attn_norm.weight", loader.tensor_info)
                        self.assertEqual(loader.gguf_file_meta.get("general.architecture"), "llama")
                        self.assertEqual(
                            Path(loader.tensor_file_map["blk.0.attn_norm.weight"]).resolve(),
                            target_gguf.resolve(),
                        )
                        loaded = loader.load_gguf_tensor("blk.0.attn_norm.weight", device="cpu")
                        self.assertEqual(loaded.tolist(), [1.5, -2.0, 3.25, 4.0])
                    finally:
                        _close_loader_mmaps(loader)

    def test_directory_path_preserves_safetensor_fallback(self):
        for label, util_dir, simulate_npu in (
            ("archive/kt-sft", KT_SFT_UTIL, False),
            ("archive/ktransformers (npu)", KT_ARCH_UTIL, True),
        ):
            with self.subTest(variant=label), TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                _write_minimal_gguf_v3(tmp_path / "target.gguf", "blk.0.attn_norm.weight", [1.5, -2.0, 3.25, 4.0])
                _write_fake_safetensors(
                    tmp_path / "model.safetensors",
                    {"blk.0.attn_norm.weight": [99.0, 99.0, 99.0, 99.0]},
                )

                mod = _load_archived_custom_loader(util_dir, simulate_npu=simulate_npu)
                loader = mod.GGUFLoader(str(tmp_path))
                try:
                    self.assertIsNotNone(loader.safetensor_loader)
                    self.assertEqual(
                        loader.safetensor_loader.load_tensor("blk.0.attn_norm.weight").tolist(),
                        [99.0, 99.0, 99.0, 99.0],
                    )
                finally:
                    _close_loader_mmaps(loader)


if __name__ == "__main__":
    unittest.main()
