# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for bypassing stream callbacks on CPU tensors."""

import ctypes
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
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
    spec = importlib.util.spec_from_file_location("kt_kernel._test_experts_base_cpu_bypass", path)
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


def _patch_cpu_buffer_allocation(monkeypatch, experts_base):
    for name in ("zeros", "full"):
        original = getattr(torch, name)

        def cpu_factory(*args, _original=original, **kwargs):
            kwargs.pop("pin_memory", None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_factory)
    cache = experts_base.KExpertsCPUBuffer
    monkeypatch.setattr(cache, "capture_bs", [])
    monkeypatch.setattr(cache, "capture_buffers", {})
    monkeypatch.setattr(cache, "temp_bs", 0)
    monkeypatch.setattr(cache, "temp_device", None)
    monkeypatch.setattr(cache, "temp_buffer", ())
    monkeypatch.setattr(cache, "_temp_buffers", {})
    monkeypatch.setattr(cache, "_qlen_cache", {})


class _FakeSyncCPUInfer:
    """In-memory CPUInfer that executes submitted callables on sync()."""

    def __init__(self, *, with_stream_methods: bool):
        self.events = []
        self._pending = []
        if with_stream_methods:
            self.submit_with_cuda_stream = self._forbidden_stream_call
            self.sync_with_cuda_stream = self._forbidden_stream_call

    def _forbidden_stream_call(self, *args, **kwargs):
        raise AssertionError("stream-callback path must not be invoked for CPU tensors")

    def submit(self, task):
        self.events.append("submit")
        self._pending.append(task)

    def sync(self, allow_pending=0):
        self.events.append(("sync", allow_pending))
        while len(self._pending) > allow_pending:
            fn = self._pending.pop(0)
            fn()

    def enqueue_task(self, fn):
        self._pending.append(fn)


class _FakeComputeMoE:
    """Simulates a C++ MoE forward task that accumulates into output_cpu."""

    def __init__(self, value: float = 1.5):
        self.value = value

    def forward_task(self, bsz_ptr, topk, ids_ptr, weights_ptr, input_ptr, output_ptr, incremental):
        bsz_arr = np.frombuffer((ctypes.c_int32 * 1).from_address(bsz_ptr), dtype=np.int32, count=1)
        qlen = int(bsz_arr[0])
        num_elems = qlen * 8
        out_buf = torch.from_numpy(
            np.frombuffer((ctypes.c_uint16 * num_elems).from_address(output_ptr), dtype=np.uint16, count=num_elems)
        ).view(torch.bfloat16)
        delta = torch.full((num_elems,), self.value, dtype=torch.bfloat16)

        def _run():
            if incremental:
                out_buf.add_(delta)
            else:
                out_buf.copy_(delta)

        return _run


def _make_wrapper(monkeypatch, experts_base, *, with_stream_methods: bool, max_deferred: int = 0):
    _patch_cpu_buffer_allocation(monkeypatch, experts_base)
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)
    monkeypatch.setattr(experts_base.BaseMoEWrapper, "_layer_has_pending_deferred", {})

    class _FakeCPUInferNoStream:
        pass

    class _FakeCPUInferWithStream:
        def submit_with_cuda_stream(self, *args, **kwargs):
            raise AssertionError("unexpected stream submit")

        def sync_with_cuda_stream(self, *args, **kwargs):
            raise AssertionError("unexpected stream sync")

    ext = SimpleNamespace(
        CPUInfer=_FakeCPUInferWithStream if with_stream_methods else _FakeCPUInferNoStream,
        gpu_backend="cuda" if with_stream_methods else None,
    )
    monkeypatch.setattr(experts_base, "kt_kernel_ext", ext)
    monkeypatch.setattr(experts_base, "_xpu_native_bridge", None)

    class _Wrapper(experts_base.BaseMoEWrapper):
        def __init__(self):
            self.layer_idx = 0
            self.num_experts = 8
            self.num_experts_per_tok = 2
            self.max_deferred_experts_per_token = max_deferred
            self.chunked_prefill_size = 16
            self.cpu_infer = _FakeSyncCPUInfer(with_stream_methods=with_stream_methods)
            self.moe = _FakeComputeMoE()

        def load_weights_from_tensors(self, *args, **kwargs):
            pass

        def load_weights(self, *args, **kwargs):
            pass

    return _Wrapper()


@pytest.mark.parametrize("with_stream_methods", [True, False])
def test_should_bypass_stream_callback_returns_true_for_cpu_device(monkeypatch, with_stream_methods):
    experts_base = _load_experts_base()
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)

    class _FakeCPUInferNoStream:
        pass

    class _FakeCPUInferWithStream:
        def submit_with_cuda_stream(self, *args, **kwargs):
            pass

    ext = SimpleNamespace(
        CPUInfer=_FakeCPUInferWithStream if with_stream_methods else _FakeCPUInferNoStream,
        gpu_backend="cuda" if with_stream_methods else None,
    )
    monkeypatch.setattr(experts_base, "kt_kernel_ext", ext)
    monkeypatch.setattr(experts_base, "_xpu_native_bridge", None)

    assert experts_base._should_bypass_stream_callback(torch.device("cpu")) is True
    # CUDA behavior stays unchanged when not running on an XPU-built extension.
    assert experts_base._should_bypass_stream_callback(torch.device("cuda")) is False


@pytest.mark.parametrize("with_stream_methods", [True, False])
@pytest.mark.parametrize("cuda_stream", [0, None])
def test_forward_on_cpu_tensors_uses_sync_submit_and_produces_nonzero_output(
    monkeypatch, with_stream_methods, cuda_stream
):
    experts_base = _load_experts_base()
    wrapper = _make_wrapper(monkeypatch, experts_base, with_stream_methods=with_stream_methods)

    hidden_states = torch.ones((2, 8), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

    out = wrapper.forward(hidden_states, topk_ids, topk_weights, cuda_stream)

    assert out.device.type == "cpu"
    assert torch.count_nonzero(out).item() == out.numel()
    assert torch.allclose(out.float(), torch.full((2, 8), 1.5, dtype=torch.float32))
    assert wrapper.cpu_infer.events == ["submit", ("sync", 0)]


def test_forward_on_cpu_tensors_with_deferred_experts_uses_sync_path(monkeypatch):
    experts_base = _load_experts_base()
    wrapper = _make_wrapper(monkeypatch, experts_base, with_stream_methods=True, max_deferred=1)

    hidden_states = torch.ones((2, 8), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

    out = wrapper.forward(hidden_states, topk_ids, topk_weights, 0)
    # sync(allow_pending=1) drains the immediate task and keeps 1 deferred task in flight;
    # a follow-up sync(0) drains the deferred task too.
    assert torch.allclose(out.float(), torch.full((2, 8), 1.5, dtype=torch.float32))
    assert len(wrapper.cpu_infer._pending) == 1
    wrapper.cpu_infer.sync(0)
    assert len(wrapper.cpu_infer._pending) == 0
    out_after_deferred = wrapper.copy_forward_output_to_device(hidden_states)
    assert torch.allclose(out_after_deferred.float(), torch.full((2, 8), 1.5, dtype=torch.float32))
    assert wrapper.cpu_infer.events == ["submit", "submit", ("sync", 1), ("sync", 0)]


def test_forward_on_pinned_buffers_cpu_with_deferred_uses_sync_submit(monkeypatch):
    experts_base = _load_experts_base()
    wrapper = _make_wrapper(monkeypatch, experts_base, with_stream_methods=True, max_deferred=1)

    hidden_states = torch.ones((2, 8), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.long)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)

    wrapper.copy_inputs_to_cpu_buffers(hidden_states, topk_ids, topk_weights)
    wrapper.forward_on_pinned_buffers(hidden_states, 0)
    wrapper.cpu_infer.sync(1)
    out = wrapper.copy_forward_output_to_device(hidden_states)

    assert torch.allclose(out.float(), torch.full((2, 8), 1.5, dtype=torch.float32))
    assert len(wrapper.cpu_infer._pending) == 1
    wrapper.cpu_infer.sync(0)
    assert len(wrapper.cpu_infer._pending) == 0
    assert wrapper.cpu_infer.events == ["submit", "submit", ("sync", 1), ("sync", 0)]
