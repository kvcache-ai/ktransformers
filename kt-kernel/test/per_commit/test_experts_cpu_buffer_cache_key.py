# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for KExpertsCPUBuffer cache keying."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


def _load_experts_base():
    try:
        import kt_kernel  # noqa: F401
        from kt_kernel import experts_base

        return experts_base
    except Exception:
        pass

    path = Path(__file__).resolve().parents[2] / "python" / "experts_base.py"
    spec = importlib.util.spec_from_file_location("kt_kernel._test_experts_base_cache_key", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    fake_package = ModuleType("kt_kernel")
    fake_package.__path__ = [str(path.parent)]
    fake_package.kt_kernel_ext = SimpleNamespace()
    saved = {name: sys.modules.get(name) for name in ("kt_kernel", "kt_kernel.accel", spec.name)}
    try:
        sys.modules["kt_kernel"] = fake_package
        sys.modules.pop("kt_kernel.accel", None)
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


@pytest.fixture
def buffer_cls(monkeypatch):
    experts_base = _load_experts_base()
    cls = experts_base.KExpertsCPUBuffer
    for name in ("zeros", "full"):
        original = getattr(torch, name)

        def cpu_factory(*args, _original=original, **kwargs):
            kwargs.pop("pin_memory", None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_factory)
    monkeypatch.setattr(cls, "capture_bs", [])
    monkeypatch.setattr(cls, "capture_buffers", {})
    monkeypatch.setattr(cls, "temp_bs", 0)
    monkeypatch.setattr(cls, "temp_device", None)
    monkeypatch.setattr(cls, "temp_buffer", ())
    monkeypatch.setattr(cls, "_temp_buffers", {})
    monkeypatch.setattr(cls, "_qlen_cache", {})
    return cls


def _shares_shape_cpu_tensors(a, b):
    return len(a) == len(b) and all(x is y for x, y in zip(a[:5], b[:5]))


def test_get_buffer_separates_different_hidden_sizes_for_same_batch_size(buffer_cls):
    h128 = torch.ones((4, 128), dtype=torch.bfloat16)
    h64 = torch.full((4, 64), 2.0, dtype=torch.bfloat16)

    buf_128 = buffer_cls.get_buffer(h128, 2)
    buf_64 = buffer_cls.get_buffer(h64, 2)

    assert buf_64 is not buf_128
    assert not _shares_shape_cpu_tensors(buf_64, buf_128)
    assert buf_64[0][0].shape == (4, 64)
    assert buf_64[4][0].shape == (4, 64)
    assert buf_64[6][0].shape == (4, 64)
    # Copying into the reused buffer must succeed without shape mismatch.
    buf_64[0][0].copy_(h64)
    buf_64[4][0].copy_(h64)
    assert buffer_cls.get_buffer(h64, 2) is buf_64
    buf_128_again = buffer_cls.get_buffer(h128, 2)
    assert buf_128_again is not buf_64
    assert not _shares_shape_cpu_tensors(buf_128_again, buf_64)
    assert buf_128_again[0][0].shape == (4, 128)
    assert buf_128_again[5] is buf_64[5]  # bsz_tensor_cpu stays shared per batch_size


def test_get_buffer_separates_different_num_experts_per_tok(buffer_cls):
    h = torch.zeros((4, 64), dtype=torch.bfloat16)

    buf_k2 = buffer_cls.get_buffer(h, 2)
    buf_k6 = buffer_cls.get_buffer(h, 6)

    assert buf_k6 is not buf_k2
    assert not _shares_shape_cpu_tensors(buf_k6, buf_k2)
    assert buf_k2[1][0].shape == (4, 2)
    assert buf_k2[2][0].shape == (4, 2)
    assert buf_k2[3][0].shape == (4, 2)
    assert buf_k6[1][0].shape == (4, 6)
    assert buf_k6[2][0].shape == (4, 6)
    assert buf_k6[3][0].shape == (4, 6)


def test_get_buffer_separates_captured_shapes_for_same_batch_size(buffer_cls, monkeypatch):
    monkeypatch.setattr(buffer_cls, "capture_bs", [4])
    h128 = torch.zeros((4, 128), dtype=torch.bfloat16)
    h64 = torch.zeros((4, 64), dtype=torch.bfloat16)

    cap_128 = buffer_cls.get_buffer(h128, 2)
    cap_64 = buffer_cls.get_buffer(h64, 2)

    assert cap_128 is not cap_64
    assert len(buffer_cls.capture_buffers) == 2
    assert buffer_cls.get_buffer(h128, 2) is cap_128
    assert buffer_cls.get_buffer(h64, 2) is cap_64


def test_cross_device_cpu_sharing_requires_matching_shape(buffer_cls):
    h64_cpu = torch.zeros((4, 64), dtype=torch.bfloat16)
    h64_meta = torch.zeros((4, 64), device="meta", dtype=torch.bfloat16)
    h128_meta = torch.zeros((4, 128), device="meta", dtype=torch.bfloat16)

    buf_cpu = buffer_cls.get_buffer(h64_cpu, 2)
    buf_meta_same = buffer_cls.get_buffer(h64_meta, 2)
    assert _shares_shape_cpu_tensors(buf_cpu, buf_meta_same)
    assert buf_meta_same[6] is not buf_cpu[6]

    buf_meta_diff_h = buffer_cls.get_buffer(h128_meta, 2)
    assert not _shares_shape_cpu_tensors(buf_cpu, buf_meta_diff_h)
    assert buf_meta_diff_h[0][0].shape == (4, 128)


def test_get_buffer_separates_different_output_dtypes(buffer_cls):
    h_bf16 = torch.zeros((4, 64), dtype=torch.bfloat16)
    h_fp16 = torch.zeros((4, 64), dtype=torch.float16)

    buf_bf16 = buffer_cls.get_buffer(h_bf16, 2)
    buf_fp16 = buffer_cls.get_buffer(h_fp16, 2)

    assert buf_fp16 is not buf_bf16
    assert buf_bf16[6][0].dtype == torch.bfloat16
    assert buf_fp16[6][0].dtype == torch.float16


def test_set_capture_batch_sizes_retains_warmed_shape(buffer_cls):
    h_bf16_cpu = torch.zeros((4, 8), dtype=torch.bfloat16)
    h_bf16_meta = torch.zeros((4, 8), device="meta", dtype=torch.bfloat16)

    warmed_other = buffer_cls.get_buffer(h_bf16_meta, 2)
    warmed = buffer_cls.get_buffer(h_bf16_cpu, 2)
    buffer_cls.set_capture_batch_sizes([4])

    buffer_cls.get_buffer(torch.zeros((3, 16), dtype=torch.bfloat16), 4)
    buffer_cls.get_buffer(torch.zeros((5, 16), device="meta", dtype=torch.bfloat16), 4)

    assert buffer_cls.get_buffer(h_bf16_cpu, 2) is warmed
    assert buffer_cls.get_buffer(h_bf16_meta, 2) is warmed_other
    assert buffer_cls.capture_buffers == {
        (4, 8, 2, torch.bfloat16, torch.device("cpu")): warmed,
        (4, 8, 2, torch.bfloat16, torch.device("meta")): warmed_other,
    }
