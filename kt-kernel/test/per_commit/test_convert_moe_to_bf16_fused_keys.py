import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_PATH = REPO_ROOT / "kt-kernel" / "scripts" / "convert_moe_to_bf16.py"


class _FakeDType:
    def __init__(self, name: str, np_dtype):
        self.name = name
        self.np_dtype = np.dtype(np_dtype)


class _FakeTensor:
    def __init__(self, arr, dtype: _FakeDType = None):
        if isinstance(arr, _FakeTensor):
            base = arr._arr
            dtype = dtype or arr.dtype
        else:
            base = np.asarray(arr)
        if dtype is None:
            if base.dtype == np.int32:
                dtype = _FAKE_INT32
            elif base.dtype == np.int64:
                dtype = _FAKE_INT64
            else:
                dtype = _FAKE_FLOAT32
        self.dtype = dtype
        self._arr = np.asarray(base, dtype=dtype.np_dtype)

    @property
    def shape(self):
        return self._arr.shape

    def dim(self):
        return self._arr.ndim

    def numel(self):
        return int(self._arr.size)

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return _FakeTensor(np.ascontiguousarray(self._arr), self.dtype)

    def to(self, dtype: _FakeDType):
        return _FakeTensor(self._arr.astype(dtype.np_dtype), dtype)

    def view(self, *shape):
        return _FakeTensor(self._arr.reshape(*shape), self.dtype)

    def unsqueeze(self, axis: int):
        return _FakeTensor(np.expand_dims(self._arr, axis=axis), self.dtype)

    def reshape_as(self, other: "_FakeTensor"):
        return _FakeTensor(self._arr.reshape(other.shape), self.dtype)

    def tolist(self):
        return self._arr.tolist()

    def __mul__(self, other):
        other_arr = other._arr if isinstance(other, _FakeTensor) else other
        return _FakeTensor(self._arr * other_arr, _FAKE_FLOAT32)


_FAKE_INT32 = _FakeDType("int32", np.int32)
_FAKE_INT64 = _FakeDType("int64", np.int64)
_FAKE_FLOAT32 = _FakeDType("float32", np.float32)
_FAKE_BFLOAT16 = _FakeDType("bfloat16", np.float32)


def _pack_int4_to_int32_np(values_int8: np.ndarray) -> np.ndarray:
    """Pack signed 4-bit values [-8, 7] (stored with +8 offset per nibble) into int32."""
    flat_rows = values_int8.reshape(-1, values_int8.shape[-1])
    assert flat_rows.shape[1] % 8 == 0
    nibbles = (flat_rows.astype(np.int32) + 8) & 0xF
    packed = np.zeros((flat_rows.shape[0], flat_rows.shape[1] // 8), dtype=np.uint32)
    for bit_idx in range(8):
        packed |= nibbles[:, bit_idx::8].astype(np.uint32) << (4 * bit_idx)
    out_shape = (*values_int8.shape[:-1], values_int8.shape[-1] // 8)
    return packed.view(np.int32).reshape(out_shape)


def _unpack_int4_from_int32_np(packed_arr: np.ndarray, num_bits: int, shape: tuple) -> np.ndarray:
    assert num_bits == 4
    raw = packed_arr.view(np.uint32)
    cols = shape[-1]
    flat_raw = raw.reshape(-1, raw.shape[-1])
    unpacked = np.zeros((flat_raw.shape[0], flat_raw.shape[1] * 8), dtype=np.int32)
    for bit_idx in range(8):
        unpacked[:, bit_idx::8] = (flat_raw >> (4 * bit_idx)) & 0xF
    signed = unpacked[:, :cols] - 8
    return signed.reshape(shape)


def _load_converter_with_backend():
    """Load convert_moe_to_bf16.py with real torch if present, or numpy-backed shims."""
    saved_modules = {}
    store = {}

    try:
        import torch as real_torch  # noqa: F401

        has_torch = True
    except ImportError:
        has_torch = False

    mod_names = [
        "torch",
        "safetensors",
        "safetensors.torch",
        "compressed_tensors",
        "compressed_tensors.compressors",
    ]
    for name in mod_names:
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]

    if has_torch:
        import torch as torch_mod

        def make_tensor(arr, dtype_kind: str):
            dt = {
                "int32": torch_mod.int32,
                "float32": torch_mod.float32,
                "bfloat16": torch_mod.bfloat16,
            }[dtype_kind]
            return torch_mod.tensor(arr, dtype=dt)

        def to_numpy_f32(tensor):
            return tensor.detach().cpu().to(torch_mod.float32).numpy()

        def unpack_fn(weight_packed, num_bits, shape):
            arr = weight_packed.detach().cpu().numpy().astype(np.int32)
            unpacked = _unpack_int4_from_int32_np(arr, num_bits, tuple(shape))
            return torch_mod.tensor(unpacked, dtype=torch_mod.int32)

    else:
        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = _FakeTensor
        torch_stub.int32 = _FAKE_INT32
        torch_stub.int64 = _FAKE_INT64
        torch_stub.float32 = _FAKE_FLOAT32
        torch_stub.bfloat16 = _FAKE_BFLOAT16
        torch_stub.repeat_interleave = lambda t, repeats, dim=0: _FakeTensor(
            np.repeat(t._arr, repeats=repeats, axis=dim), t.dtype
        )
        sys.modules["torch"] = torch_stub

        def make_tensor(arr, dtype_kind: str):
            dt = {
                "int32": _FAKE_INT32,
                "float32": _FAKE_FLOAT32,
                "bfloat16": _FAKE_BFLOAT16,
            }[dtype_kind]
            return _FakeTensor(arr, dtype=dt)

        def to_numpy_f32(tensor):
            return np.asarray(tensor._arr, dtype=np.float32)

        def unpack_fn(weight_packed, num_bits, shape):
            unpacked = _unpack_int4_from_int32_np(weight_packed._arr, num_bits, tuple(shape))
            return _FakeTensor(unpacked, dtype=_FAKE_INT32)

    class _FakeSafeOpen:
        def __init__(self, path: str, framework: str = "pt"):
            self._data = store[str(path)]

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def keys(self):
            return list(self._data.keys())

        def get_tensor(self, key: str):
            return self._data[key]

    def _fake_save_file(tensors: dict, output_path: str):
        store[str(output_path)] = dict(tensors)
        Path(output_path).write_bytes(b"OK")

    st_pkg = types.ModuleType("safetensors")
    st_torch = types.ModuleType("safetensors.torch")
    st_torch.safe_open = _FakeSafeOpen
    st_torch.save_file = _fake_save_file
    st_pkg.torch = st_torch
    sys.modules["safetensors"] = st_pkg
    sys.modules["safetensors.torch"] = st_torch

    ct_pkg = types.ModuleType("compressed_tensors")
    ct_comp = types.ModuleType("compressed_tensors.compressors")
    ct_comp.unpack_from_int32 = unpack_fn
    ct_pkg.compressors = ct_comp
    sys.modules["compressed_tensors"] = ct_pkg
    sys.modules["compressed_tensors.compressors"] = ct_comp

    spec = importlib.util.spec_from_file_location("_test_convert_moe_to_bf16", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module, store, make_tensor, to_numpy_f32, saved_modules, mod_names


class TestConvertMoeToBf16FusedKeys(unittest.TestCase):
    def setUp(self):
        (
            self.mod,
            self.store,
            self.make_tensor,
            self.to_numpy_f32,
            self._saved,
            self._mod_names,
        ) = _load_converter_with_backend()

    def tearDown(self):
        for name in self._mod_names:
            sys.modules.pop(name, None)
        sys.modules.update(self._saved)

    def _make_quant_triplet(self, shape: tuple, group_size: int = 8):
        rng = np.random.default_rng(42)
        int4_vals = rng.integers(-7, 8, size=shape, dtype=np.int32)
        packed_np = _pack_int4_to_int32_np(int4_vals)
        scale_shape = (*shape[:-1], shape[-1] // group_size)
        scale_np = (rng.uniform(0.25, 1.0, size=scale_shape)).astype(np.float32)
        expected = int4_vals.astype(np.float32) * np.repeat(scale_np, group_size, axis=-1)
        return (
            {
                "weight_packed": self.make_tensor(packed_np, "int32"),
                "weight_scale": self.make_tensor(scale_np, "float32"),
                "weight_shape": self.make_tensor(np.asarray(shape, dtype=np.int32), "int32"),
            },
            expected,
        )

    def test_control_per_expert_and_trigger_unindexed_fused_keys(self):
        group_size = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Control: per-expert gate_proj / up_proj / down_proj
            in_ctrl = str(root / "ctrl_in.safetensors")
            out_ctrl = str(root / "ctrl_out.safetensors")
            ctrl_tensors = {
                "model.layers.0.input_layernorm.weight": self.make_tensor(np.ones((16,), dtype=np.float32), "bfloat16"),
            }
            ctrl_expected = {}
            for proj in ("gate_proj", "up_proj", "down_proj"):
                trip, exp = self._make_quant_triplet((16, 16), group_size=group_size)
                ctrl_expected[f"model.layers.0.mlp.experts.0.{proj}.weight"] = exp
                for sfx, tensor in trip.items():
                    ctrl_tensors[f"model.layers.0.mlp.experts.0.{proj}.{sfx}"] = tensor
            self.store[in_ctrl] = ctrl_tensors

            self.mod.convert_file(in_ctrl, out_ctrl, group_size=group_size, skip_existing=False)
            saved_ctrl = self.store[out_ctrl]
            for expected_key, expected_val in ctrl_expected.items():
                self.assertIn(expected_key, saved_ctrl)
                np.testing.assert_allclose(
                    self.to_numpy_f32(saved_ctrl[expected_key]), expected_val, rtol=1e-2, atol=1e-2
                )
            self.assertFalse(any(k.endswith(("weight_packed", "weight_scale", "weight_shape")) for k in saved_ctrl))

            # Trigger A: unindexed fused experts (.mlp.experts.gate_up_proj.* and .mlp.experts.down_proj.*)
            in_fused = str(root / "fused_in.safetensors")
            out_fused = str(root / "fused_out.safetensors")
            fused_tensors = {
                "model.layers.0.mlp.shared_experts.gate_up_proj.weight_packed": self.make_tensor(
                    np.ones((4, 2), dtype=np.int32), "int32"
                ),
            }
            trip_gu, exp_gu = self._make_quant_triplet((2, 32, 16), group_size=group_size)
            trip_dn, exp_dn = self._make_quant_triplet((2, 16, 16), group_size=group_size)
            for sfx, tensor in trip_gu.items():
                fused_tensors[f"model.layers.0.mlp.experts.gate_up_proj.{sfx}"] = tensor
            for sfx, tensor in trip_dn.items():
                fused_tensors[f"model.layers.0.mlp.experts.down_proj.{sfx}"] = tensor
            self.store[in_fused] = fused_tensors

            self.mod.convert_file(in_fused, out_fused, group_size=group_size, skip_existing=False)
            saved_fused = self.store[out_fused]
            self.assertIn("model.layers.0.mlp.experts.gate_up_proj.weight", saved_fused)
            self.assertIn("model.layers.0.mlp.experts.down_proj.weight", saved_fused)
            # Shared experts stay untouched
            self.assertIn("model.layers.0.mlp.shared_experts.gate_up_proj.weight_packed", saved_fused)
            # No raw routed weight_packed / weight_scale / weight_shape left behind
            routed_leftovers = [
                k
                for k in saved_fused
                if ".mlp.experts." in k and k.endswith(("weight_packed", "weight_scale", "weight_shape"))
            ]
            self.assertEqual(routed_leftovers, [])
            np.testing.assert_allclose(
                self.to_numpy_f32(saved_fused["model.layers.0.mlp.experts.gate_up_proj.weight"]),
                exp_gu,
                rtol=1e-2,
                atol=1e-2,
            )
            np.testing.assert_allclose(
                self.to_numpy_f32(saved_fused["model.layers.0.mlp.experts.down_proj.weight"]),
                exp_dn,
                rtol=1e-2,
                atol=1e-2,
            )

    def test_trigger_indexed_per_expert_fused_gate_up_proj(self):
        group_size = 8
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_idx_fused = str(root / "idx_fused_in.safetensors")
            out_idx_fused = str(root / "idx_fused_out.safetensors")
            trip_gu, exp_gu = self._make_quant_triplet((32, 16), group_size=group_size)
            trip_dn, exp_dn = self._make_quant_triplet((16, 16), group_size=group_size)
            tensors = {}
            for sfx, tensor in trip_gu.items():
                tensors[f"model.layers.0.mlp.experts.0.gate_up_proj.{sfx}"] = tensor
            for sfx, tensor in trip_dn.items():
                tensors[f"model.layers.0.mlp.experts.0.down_proj.{sfx}"] = tensor
            self.store[in_idx_fused] = tensors

            self.mod.convert_file(in_idx_fused, out_idx_fused, group_size=group_size, skip_existing=False)
            saved = self.store[out_idx_fused]
            self.assertEqual(
                sorted(saved.keys()),
                [
                    "model.layers.0.mlp.experts.0.down_proj.weight",
                    "model.layers.0.mlp.experts.0.gate_up_proj.weight",
                ],
            )
            np.testing.assert_allclose(
                self.to_numpy_f32(saved["model.layers.0.mlp.experts.0.gate_up_proj.weight"]),
                exp_gu,
                rtol=1e-2,
                atol=1e-2,
            )
            np.testing.assert_allclose(
                self.to_numpy_f32(saved["model.layers.0.mlp.experts.0.down_proj.weight"]),
                exp_dn,
                rtol=1e-2,
                atol=1e-2,
            )


if __name__ == "__main__":
    unittest.main()
