# SPDX-License-Identifier: Apache-2.0
"""Regression tests for KExpertsCPUBuffer.get_buffer shape validation across hidden_size and top-k."""

import importlib.util
import os
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


def _load_experts_base():
    try:
        import torch as real_torch
        from kt_kernel import experts_base as real_eb

        return real_torch, real_eb, False
    except ModuleNotFoundError:
        t = types.ModuleType("torch")

        class _FakeDevice:
            def __init__(self, spec):
                self.type, _, idx = str(spec).partition(":")
                self.index = int(idx) if idx else None

            def __eq__(self, other):
                return isinstance(other, _FakeDevice) and (self.type, self.index) == (other.type, other.index)

            def __hash__(self):
                return hash((self.type, self.index))

            def __repr__(self):
                return f"device(type={self.type!r})"

        class _FakeTensor:
            def __init__(self, shape, device="cpu", dtype="bf16"):
                self.shape = tuple(shape)
                self.device = device if isinstance(device, _FakeDevice) else _FakeDevice(device)
                self.dtype = dtype

        t._C = types.SimpleNamespace()
        t.Tensor = _FakeTensor
        t.device = lambda d: d if isinstance(d, _FakeDevice) else _FakeDevice(d)
        t.bfloat16 = "bf16"
        t.float16 = "fp16"
        t.float32 = "fp32"
        t.long = "int64"
        t.int32 = "int32"
        t.bool = "bool"

        def _zeros(*shape, device="cpu", dtype="fp32", pin_memory=False):
            resolved = shape[0] if len(shape) == 1 and isinstance(shape[0], tuple) else shape
            return _FakeTensor(resolved, device=device, dtype=dtype)

        def _full(shape, val, device="cpu", dtype="fp32", pin_memory=False):
            return _FakeTensor(shape, device=device, dtype=dtype)

        t.zeros = _zeros
        t.full = _full
        sys.modules["torch"] = t

        py_dir = Path(__file__).resolve().parents[2] / "python"
        kt_pkg = types.ModuleType("kt_kernel")
        kt_pkg.__path__ = [str(py_dir)]
        kt_ext = types.ModuleType("kt_kernel.kt_kernel_ext")
        kt_pkg.kt_kernel_ext = kt_ext
        sys.modules["kt_kernel"] = kt_pkg
        sys.modules["kt_kernel.kt_kernel_ext"] = kt_ext
        sys.modules["kt_kernel_ext"] = kt_ext

        eb_path = py_dir / "experts_base.py"
        spec = importlib.util.spec_from_file_location("_kt_experts_base_test", eb_path)
        eb_mod = importlib.util.module_from_spec(spec)
        sys.modules["_kt_experts_base_test"] = eb_mod
        spec.loader.exec_module(eb_mod)
        return t, eb_mod, True


torch_mod, experts_base, _USING_STUB_TORCH = _load_experts_base()


class TestKExpertsCPUBufferShapeValidation(unittest.TestCase):
    def setUp(self):
        self._orig_zeros = torch_mod.zeros
        self._orig_full = torch_mod.full
        if not _USING_STUB_TORCH:
            real_zeros = torch_mod.zeros
            real_full = torch_mod.full
            torch_mod.zeros = lambda *a, pin_memory=False, **k: real_zeros(*a, **k)
            torch_mod.full = lambda *a, pin_memory=False, **k: real_full(*a, **k)
        experts_base.BaseMoEWrapper.set_capture_batch_sizes([])
        experts_base.BaseMoEWrapper.clear_buffer_cache()
        experts_base.KExpertsCPUBuffer._qlen_cache = {}

    def tearDown(self):
        torch_mod.zeros = self._orig_zeros
        torch_mod.full = self._orig_full
        experts_base.BaseMoEWrapper.set_capture_batch_sizes([])
        experts_base.BaseMoEWrapper.clear_buffer_cache()

    def test_switching_hidden_size_and_topk_allocates_matching_buffers(self):
        """Regression test for #2485: H=128 -> H=64 and topk=8 -> topk=4 at same batch_size."""
        cache = experts_base.KExpertsCPUBuffer

        buf_128 = cache.get_buffer(torch_mod.zeros(4, 128, device="cpu", dtype=torch_mod.bfloat16), 8)
        self.assertEqual(buf_128[0][0].shape, (4, 128))
        self.assertEqual(buf_128[1][0].shape, (4, 8))
        self.assertEqual(buf_128[-1][0].shape, (4, 128))
        # Repeat hit with identical shape reuses exact buffer set.
        self.assertIs(cache.get_buffer(torch_mod.zeros(4, 128, device="cpu", dtype=torch_mod.bfloat16), 8), buf_128)

        # Same batch_size=4, smaller hidden_size=64 must not reuse H=128 buffers.
        buf_64 = cache.get_buffer(torch_mod.zeros(4, 64, device="cpu", dtype=torch_mod.bfloat16), 8)
        self.assertIsNot(buf_64, buf_128)
        self.assertEqual(buf_64[0][0].shape, (4, 64))
        self.assertEqual(buf_64[4][0].shape, (4, 64))
        self.assertEqual(buf_64[-1][0].shape, (4, 64))

        # Same batch_size=4 and hidden_size=64, different num_experts_per_tok=4 must allocate topk=4 buffers.
        buf_64_k4 = cache.get_buffer(torch_mod.zeros(4, 64, device="cpu", dtype=torch_mod.bfloat16), 4)
        self.assertIsNot(buf_64_k4, buf_64)
        self.assertEqual(buf_64_k4[1][0].shape, (4, 4))
        self.assertEqual(buf_64_k4[2][0].shape, (4, 4))
        self.assertEqual(buf_64_k4[3][0].shape, (4, 4))

    def test_cross_device_sharing_and_capture_buffers_respect_shapes(self):
        """Cross-device CPU tensor sharing and capture_buffers retention stay isolated per shape."""
        cache = experts_base.KExpertsCPUBuffer
        experts_base.BaseMoEWrapper.set_capture_batch_sizes([4])

        cap_cpu_128 = cache.get_buffer(torch_mod.zeros(4, 128, device="cpu", dtype=torch_mod.bfloat16), 6)
        cap_meta_128 = cache.get_buffer(torch_mod.zeros(4, 128, device="meta", dtype=torch_mod.bfloat16), 6)
        self.assertTrue(all(a is b for a, b in zip(cap_cpu_128[:-1], cap_meta_128[:-1])))
        self.assertIsNot(cap_cpu_128[-1], cap_meta_128[-1])
        self.assertEqual(
            cache.capture_buffers,
            {(4, torch_mod.device("cpu")): cap_cpu_128, (4, torch_mod.device("meta")): cap_meta_128},
        )

        # Different hidden_size=64 on meta at captured batch_size=4 must NOT steal H=128 CPU tensors
        # and must keep H=128 captured sets intact.
        cap_meta_64 = cache.get_buffer(torch_mod.zeros(4, 64, device="meta", dtype=torch_mod.bfloat16), 6)
        self.assertEqual(cap_meta_64[0][0].shape, (4, 64))
        self.assertEqual(cap_meta_64[-1][0].shape, (4, 64))
        self.assertIs(
            cache.get_buffer(torch_mod.zeros(4, 128, device="meta", dtype=torch_mod.bfloat16), 6),
            cap_meta_128,
        )
        self.assertIs(
            cache.get_buffer(torch_mod.zeros(4, 64, device="meta", dtype=torch_mod.bfloat16), 6),
            cap_meta_64,
        )


if __name__ == "__main__":
    unittest.main()
