# SPDX-License-Identifier: Apache-2.0
"""CPU-only regressions for inference staging-buffer lifetime."""

from contextlib import nullcontext
import gc
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import weakref

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


class _FakeCudaHiddenStates:
    """Minimal tensor-like input with a fake accelerator device for CPU-only tests."""

    def __init__(
        self,
        batch_size: int,
        hidden_size: int,
        dtype: torch.dtype = torch.bfloat16,
        device_type: str = "cuda",
    ):
        self._tensor = torch.zeros((batch_size, hidden_size), dtype=dtype)
        self.device = SimpleNamespace(type=device_type)
        self.shape = self._tensor.shape

    def numel(self) -> int:
        return self._tensor.numel()

    def view(self, *shape):
        return self._tensor.view(*shape)


@pytest.fixture
def inference_runtime(monkeypatch):
    path = Path(__file__).parents[2] / "python/experts_base.py"
    spec = importlib.util.spec_from_file_location("kt_kernel._test_inference_lifetime", path)
    module = importlib.util.module_from_spec(spec)
    fake_package = ModuleType("kt_kernel")
    fake_package.__path__ = [str(path.parent)]
    fake_package.kt_kernel_ext = SimpleNamespace()
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "kt_kernel", fake_package)
        imports.setitem(sys.modules, "kt_kernel.accel", None)
        del sys.modules["kt_kernel.accel"]
        spec.loader.exec_module(module)

    for name in ("zeros", "full"):
        original = getattr(torch, name)

        def cpu_factory(*args, _original=original, **kwargs):
            kwargs.pop("pin_memory", None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_factory)

    cls = module.KExpertsCPUBuffer
    monkeypatch.setattr(cls, "capture_bs", [])
    monkeypatch.setattr(cls, "capture_buffers", {})
    monkeypatch.setattr(cls, "temp_bs", 0)
    monkeypatch.setattr(cls, "temp_buffer", ())
    monkeypatch.setattr(cls, "_qlen_cache", {}, raising=False)
    monkeypatch.setattr(module.BaseMoEWrapper, "_layer_has_pending_deferred", {})
    monkeypatch.setattr(module.BaseMoEWrapper, "_inference_inflight", [], raising=False)

    class Stream:
        cuda_stream = 1

        def __init__(self, *args, **kwargs):
            pass

    class Event:
        def __init__(self):
            self.complete = False
            self.record_calls = 0
            self.synchronize_calls = 0

        def record(self, stream):
            assert isinstance(stream, Stream)
            self.record_calls += 1

        def query(self):
            return self.complete

        def synchronize(self):
            self.synchronize_calls += 1

    cuda_sync_calls = []
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "ExternalStream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: cuda_sync_calls.append((args, kwargs)))

    class _DummyWrapper(module.BaseMoEWrapper):
        def load_weights(self, physical_to_logical_map_cpu):
            pass

        def load_weights_from_tensors(self, *args, **kwargs):
            pass

    sync_calls = []
    submitted = []

    class CpuInfer:
        def submit_with_cuda_stream(self, stream, task):
            submitted.append((stream, task))

        def submit(self, task):
            submitted.append((None, task))

        def sync_with_cuda_stream(self, stream, allow_pending=0):
            sync_calls.append(("stream", allow_pending))

        def sync(self, allow_pending=0):
            sync_calls.append(("cpu", allow_pending))

    wrapper = object.__new__(_DummyWrapper)
    wrapper.layer_idx = 0
    wrapper.num_experts = 2
    wrapper.num_experts_per_tok = 2
    wrapper.chunked_prefill_size = 16
    wrapper.max_deferred_experts_per_token = 0
    wrapper.moe = SimpleNamespace(forward_task=lambda *args: args)
    wrapper.cpu_infer = CpuInfer()
    return module, cls, wrapper, Stream(), sync_calls, submitted, cuda_sync_calls


def _submit(wrapper, rows, stream):
    wrapper.submit_forward(
        _FakeCudaHiddenStates(rows, 4),
        torch.zeros(rows, 2, dtype=torch.long),
        torch.ones(rows, 2),
        stream,
    )


def test_inflight_staging_buffers_survive_shape_replacement_until_event(inference_runtime):
    module, cls, wrapper, stream, _, _, _ = inference_runtime
    _submit(wrapper, 2, stream)
    old_buffer = cls.temp_buffer
    input_ref = weakref.ref(old_buffer[0][0])
    weights_ref = weakref.ref(old_buffer[3][0])
    output_ref = weakref.ref(old_buffer[4][0])
    del old_buffer

    output = wrapper.sync_forward(_FakeCudaHiddenStates(2, 4), stream)
    assert output is not None
    cls.get_buffer(torch.empty((5, 4), dtype=torch.bfloat16), 2)
    gc.collect()
    assert input_ref() is not None
    assert weights_ref() is not None
    assert output_ref() is not None
    assert len(module.BaseMoEWrapper._inference_inflight) == 1
    event = module.BaseMoEWrapper._inference_inflight[0].event
    assert event is not None and event.record_calls == 1

    event.complete = True
    _submit(wrapper, 2, stream)
    gc.collect()
    assert input_ref() is None
    assert weights_ref() is None
    assert output_ref() is None


def test_clear_buffer_cache_syncs_before_dropping_inflight_buffers(inference_runtime):
    module, cls, wrapper, stream, sync_calls, _, cuda_sync_calls = inference_runtime
    _submit(wrapper, 2, stream)
    old_buffer = cls.temp_buffer
    input_ref = weakref.ref(old_buffer[0][0])
    weights_ref = weakref.ref(old_buffer[3][0])
    output_ref = weakref.ref(old_buffer[4][0])
    del old_buffer

    cls.get_buffer(torch.empty((5, 4), dtype=torch.bfloat16), 2)
    gc.collect()
    assert input_ref() is not None and weights_ref() is not None and output_ref() is not None

    module.BaseMoEWrapper.clear_buffer_cache()

    assert ("cpu", 0) in sync_calls
    assert cuda_sync_calls
    gc.collect()
    assert input_ref() is None and weights_ref() is None and output_ref() is None
    assert cls.temp_buffer == () and cls.capture_buffers == {}


def test_deferred_submissions_keep_latest_buffers_until_next_sync(inference_runtime):
    module, _, wrapper, stream, _, _, _ = inference_runtime
    wrapper.max_deferred_experts_per_token = 1
    ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    weights = torch.tensor([[0.9, 0.1], [0.8, 0.2]])

    def submit_and_sync():
        wrapper.submit_forward(_FakeCudaHiddenStates(2, 4), ids, weights, stream)
        wrapper.sync_forward(_FakeCudaHiddenStates(2, 4), stream)

    submit_and_sync()
    assert len(module.BaseMoEWrapper._inference_inflight) == 1
    assert module.BaseMoEWrapper._inference_inflight[0].event is None
    submit_and_sync()
    assert len(module.BaseMoEWrapper._inference_inflight) == 2
    first_event = module.BaseMoEWrapper._inference_inflight[0].event
    assert first_event is not None
    assert module.BaseMoEWrapper._inference_inflight[1].event is None
    first_event.complete = True
    submit_and_sync()
    assert len(module.BaseMoEWrapper._inference_inflight) == 2
    assert module.BaseMoEWrapper._inference_inflight[0].event is not None
    assert module.BaseMoEWrapper._inference_inflight[1].event is None


def test_xpu_submission_keeps_buffers_until_event(inference_runtime, monkeypatch):
    module, cls, wrapper, _, _, submitted, _ = inference_runtime
    if getattr(torch, "xpu", None) is None:
        pytest.skip("torch.xpu is not available")

    class XpuEvent:
        def __init__(self):
            self.complete = False
            self.record_calls = 0

        def record(self, stream=None):
            assert stream is None
            self.record_calls += 1

        def query(self):
            return self.complete

        def synchronize(self):
            pass

    monkeypatch.setattr(torch.xpu, "Event", XpuEvent)
    monkeypatch.setattr(module, "_should_bypass_stream_callback", lambda device: False)
    monkeypatch.setattr(module, "_xpu_stream_scope", lambda device, stream, caller: (nullcontext(), 7))

    def submit():
        wrapper.submit_forward(
            _FakeCudaHiddenStates(2, 4, device_type="xpu"),
            torch.zeros(2, 2, dtype=torch.long),
            torch.ones(2, 2),
            7,
        )

    submit()
    assert submitted[-1][0] == 7
    input_ref = weakref.ref(cls.temp_buffer[0][0])
    weights_ref = weakref.ref(cls.temp_buffer[3][0])
    wrapper.sync_forward(_FakeCudaHiddenStates(2, 4, device_type="xpu"), 7)
    cls.get_buffer(torch.empty((5, 4), dtype=torch.bfloat16), 2)
    gc.collect()
    assert input_ref() is not None and weights_ref() is not None
    assert len(module.BaseMoEWrapper._inference_inflight) == 1
    entry = module.BaseMoEWrapper._inference_inflight[0]
    assert entry.stream_key == 7 and entry.device_type == "xpu"
    event = entry.event
    assert event is not None and event.record_calls == 1
    del entry

    event.complete = True
    submit()
    gc.collect()
    assert input_ref() is None and weights_ref() is None
