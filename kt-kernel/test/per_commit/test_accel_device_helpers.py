#!/usr/bin/env python
# coding=utf-8
"""Accelerator device-helper tests for KT-Kernel.

Checks ``kt_kernel.accel`` (per-device stream-handle / synchronize / capture-state helpers) and the
XPU fallback logic in ``kt_kernel.experts_base`` without any GPU: ``torch.xpu`` is replaced by a fake
module so the dispatch logic can be verified on CPU-only CI hosts.
"""

import contextlib
import importlib.util
import logging
import os
import sys
import types
from pathlib import Path

import pytest

# Add parent directory to path for CI registration
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

# Register this test for CPU CI with estimated runtime of 30 seconds
register_cpu_ci(est_time=30, suite="default")

# Check if dependencies are available. ``except Exception`` and not ``except ImportError``: importing
# the package runs the CPU-variant probe, which raises RuntimeError when the installed extension needs
# a newer ISA than this host -- that has to degrade to a skip, not to a collection error.
try:
    import kt_kernel  # Import kt_kernel first to register kt_kernel_ext
    import torch
    from kt_kernel import accel, experts_base

    HAS_DEPS = True
except Exception as e:
    HAS_DEPS = False
    import_error = f"{type(e).__name__}: {e}"

# Value returned by the fake ``torch.xpu.current_stream().sycl_queue``.
FAKE_SYCL_QUEUE = 0x5A5A1234


def _require_deps():
    if not HAS_DEPS:
        pytest.skip(f"Dependencies not available: {import_error}")


class _FakeStream:
    def __init__(self, sycl_queue):
        self.sycl_queue = sycl_queue


def _install_fake_xpu(monkeypatch, capturing=False, capture_raises=False, current=0):
    """Replace ``torch.xpu`` with a stand-in that records what the helpers call.

    ``capturing`` is a bool (every device) or a set of device indices whose current stream records.
    Like torch's, the fake ``is_current_stream_capturing()`` only answers for the selected device.
    """
    fake = types.SimpleNamespace(calls=[], current=current)
    fake.is_available = lambda: True
    fake.current_stream = lambda *args, **kwargs: _FakeStream(FAKE_SYCL_QUEUE)
    fake.current_device = lambda: fake.current

    @contextlib.contextmanager
    def device(index):
        previous, fake.current = fake.current, index
        try:
            yield
        finally:
            fake.current = previous

    fake.device = device

    def synchronize(device=None):
        fake.calls.append(("synchronize", device))

    def is_current_stream_capturing():
        fake.calls.append(("is_current_stream_capturing",))
        if capture_raises:
            raise RuntimeError("fake torch.xpu: capture query failed")
        if isinstance(capturing, bool):
            return capturing
        return fake.current in capturing

    fake.synchronize = synchronize
    fake.is_current_stream_capturing = is_current_stream_capturing
    monkeypatch.setattr(torch, "xpu", fake, raising=False)
    return fake


def _synchronize_calls(fake):
    return [call for call in fake.calls if call[0] == "synchronize"]


class _FakeCPUInferNoStream:
    """CPUInfer of a CPU-only build: no stream-callback entry points."""


class _FakeCPUInferWithStream:
    """CPUInfer of a GPU build: has the stream-callback entry points."""

    def submit_with_cuda_stream(self, *args, **kwargs):
        raise AssertionError("submit_with_cuda_stream must not be called by these tests")

    def sync_with_cuda_stream(self, *args, **kwargs):
        raise AssertionError("sync_with_cuda_stream must not be called by these tests")


def _install_fake_ext(monkeypatch, module, gpu_backend, cpu_infer_cls):
    """Replace ``module.kt_kernel_ext`` with a stub exposing only the probed attributes."""
    ext = types.SimpleNamespace(CPUInfer=cpu_infer_cls)
    if gpu_backend is not None:
        ext.gpu_backend = gpu_backend
    monkeypatch.setattr(module, "kt_kernel_ext", ext)
    return ext


def _reset_xpu_bridge_memo(monkeypatch, module):
    """Forget the memoized ``_xpu_native_bridge_available()`` result.

    The memo may be a ``functools.lru_cache`` (``cache_clear``), a function attribute, or a module
    global following the ``_ascend_worker_degraded: Optional[bool] = None`` convention; handle all.
    """
    probe = getattr(module, "_xpu_native_bridge_available", None)
    assert probe is not None, "experts_base._xpu_native_bridge_available is missing"
    cache_clear = getattr(probe, "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    for name, value in list(vars(probe).items()):
        if value is None or isinstance(value, bool):
            monkeypatch.setattr(probe, name, None)
    for name, value in list(vars(module).items()):
        if "xpu" in name.lower() and (value is None or isinstance(value, bool)):
            monkeypatch.setattr(module, name, None)


def _load_private_experts_base(name):
    """Execute a pristine copy of experts_base.py so one-time state (warnings, memos) is fresh."""
    spec = importlib.util.spec_from_file_location(name, Path(experts_base.__file__))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(name, None)
    return module


@pytest.mark.cpu
def test_package_exports_device_helpers():
    _require_deps()
    assert kt_kernel.current_stream_handle is accel.current_stream_handle
    assert kt_kernel.synchronize_device is accel.synchronize
    assert kt_kernel.check_stream_bridge is accel.check_stream_bridge
    assert "current_stream_handle" in kt_kernel.__all__
    assert "synchronize_device" in kt_kernel.__all__
    assert "check_stream_bridge" in kt_kernel.__all__


@pytest.mark.cpu
def test_synchronize_raises_a_cpu_task_error_from_the_xpu_bridge(monkeypatch):
    """A failed bridged CPU task still releases the GPU, so synchronize() itself returns; the check after it
    must raise, once, and only for xpu."""
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)
    pending = ["the last CPU task failed"]

    def check():
        fake.calls.append(("check",))
        if pending:
            raise RuntimeError(pending.pop())

    monkeypatch.setattr(kt_kernel, "kt_kernel_ext", types.SimpleNamespace(check_xpu_stream_bridge=check))
    with pytest.raises(RuntimeError, match="the last CPU task failed"):
        accel.synchronize("xpu")
    assert [c[0] for c in fake.calls] == ["synchronize", "check"], "check after the synchronisation, not before"
    accel.synchronize("xpu")
    accel.synchronize("cpu")
    assert [c[0] for c in fake.calls] == ["synchronize", "check", "synchronize", "check"]

    # Builds without the bridge have no binding: nothing to check.
    monkeypatch.setattr(kt_kernel, "kt_kernel_ext", types.SimpleNamespace())
    accel.check_stream_bridge()
    accel.synchronize("xpu")


@pytest.mark.cpu
def test_cpu_device_helpers():
    _require_deps()
    with pytest.raises(ValueError):
        accel.current_stream_handle("cpu")
    with pytest.raises(ValueError):
        accel.current_stream_handle(torch.device("cpu"))
    with pytest.raises(ValueError):
        kt_kernel.current_stream_handle("cpu")
    assert accel.device_module(torch.device("cpu")) is None
    assert accel.synchronize(torch.device("cpu")) is None
    assert kt_kernel.synchronize_device("cpu") is None
    assert accel.is_capturing(torch.device("cpu")) is False


@pytest.mark.cpu
def test_fake_xpu_dispatch(monkeypatch):
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)

    assert accel.device_module(torch.device("xpu")) is fake
    assert accel.current_stream_handle("xpu") == FAKE_SYCL_QUEUE
    assert accel.current_stream_handle(torch.device("xpu")) == FAKE_SYCL_QUEUE
    assert kt_kernel.current_stream_handle("xpu") == FAKE_SYCL_QUEUE
    assert isinstance(accel.current_stream_handle("xpu"), int)

    accel.synchronize(torch.device("xpu"))
    assert len(_synchronize_calls(fake)) == 1
    kt_kernel.synchronize_device("xpu")
    assert len(_synchronize_calls(fake)) == 2

    assert accel.is_capturing(torch.device("xpu")) is False
    _install_fake_xpu(monkeypatch, capturing=True)
    assert accel.is_capturing(torch.device("xpu")) is True


@pytest.mark.cpu
def test_is_capturing_asks_about_the_requested_device(monkeypatch):
    """torch's capture query has no device argument; it answers for the selected device only.

    With xpu:0 selected and xpu:1 recording, a check for xpu:1 must see the capture, or the
    synchronous path would synchronize (or submit) in the middle of it.
    """
    _require_deps()
    fake = _install_fake_xpu(monkeypatch, capturing={1}, current=0)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)

    assert accel.is_capturing("xpu:1") is True
    assert accel.is_capturing(torch.device("xpu:0")) is False
    assert accel.is_capturing("xpu") is False  # no index: the selected device
    assert experts_base._xpu_is_capturing(torch.device("xpu:1")) is True
    assert experts_base._xpu_is_capturing(torch.device("xpu:0")) is False

    experts_base._wait_device(torch.device("xpu:1"))
    assert _synchronize_calls(fake) == [], "xpu:1 is recording; synchronizing it would fail the capture"
    with pytest.raises(RuntimeError, match="cannot be recorded into an XPU graph"):
        experts_base._reject_sync_path_under_capture(torch.device("xpu:1"))
    experts_base._reject_sync_path_under_capture(torch.device("xpu:0"))
    assert fake.current == 0, "the capture checks must restore the selected device"


@pytest.mark.cpu
def test_is_capturing_false_when_query_raises(monkeypatch):
    _require_deps()
    _install_fake_xpu(monkeypatch, capture_raises=True)
    assert accel.is_capturing(torch.device("xpu")) is False


@pytest.mark.cpu
def test_bypass_stream_callback_without_native_xpu_bridge(monkeypatch):
    _require_deps()
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)

    # CPU-only extension: no gpu_backend attribute, no stream-callback entry points.
    _install_fake_ext(monkeypatch, experts_base, gpu_backend=None, cpu_infer_cls=_FakeCPUInferNoStream)
    _reset_xpu_bridge_memo(monkeypatch, experts_base)
    assert experts_base._xpu_native_bridge_available() is False
    assert experts_base._should_bypass_stream_callback(torch.device("xpu")) is True
    # cuda keeps the stream-callback path.
    assert experts_base._should_bypass_stream_callback(torch.device("cuda")) is False

    # The probe is memoized: swapping the extension underneath does not change the answer...
    _install_fake_ext(monkeypatch, experts_base, gpu_backend="xpu", cpu_infer_cls=_FakeCPUInferWithStream)
    assert experts_base._should_bypass_stream_callback(torch.device("xpu")) is True
    # ...until the memo is reset.
    _reset_xpu_bridge_memo(monkeypatch, experts_base)
    assert experts_base._should_bypass_stream_callback(torch.device("xpu")) is False

    # An extension built for another GPU backend does not provide the XPU bridge either.
    _install_fake_ext(monkeypatch, experts_base, gpu_backend="cuda", cpu_infer_cls=_FakeCPUInferWithStream)
    _reset_xpu_bridge_memo(monkeypatch, experts_base)
    assert experts_base._should_bypass_stream_callback(torch.device("xpu")) is True


@pytest.mark.cpu
def test_no_bypass_with_native_xpu_bridge(monkeypatch):
    _require_deps()
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)
    _install_fake_ext(monkeypatch, experts_base, gpu_backend="xpu", cpu_infer_cls=_FakeCPUInferWithStream)
    _reset_xpu_bridge_memo(monkeypatch, experts_base)

    assert experts_base._xpu_native_bridge_available() is True
    assert experts_base._should_bypass_stream_callback(torch.device("xpu")) is False
    # An XPU build bridges the handle to a sycl::queue*, so any other device type must take the
    # synchronous path rather than have its cudaStream_t / aclrtStream reinterpreted.
    assert experts_base._should_bypass_stream_callback(torch.device("cuda")) is True

    # KT_FORCE_SYNC_SUBMIT=1 still forces the synchronous path on every device.
    monkeypatch.setenv("KT_FORCE_SYNC_SUBMIT", "1")
    assert experts_base._should_bypass_stream_callback(torch.device("xpu")) is True
    assert experts_base._should_bypass_stream_callback(torch.device("cuda")) is True


@pytest.mark.cpu
def test_bypass_warning_is_logged_once(monkeypatch, caplog):
    _require_deps()
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)
    # A pristine module copy guarantees the one-time warning has not fired yet in this process.
    module = _load_private_experts_base("kt_experts_base_xpu_warning_under_test")
    _install_fake_ext(monkeypatch, module, gpu_backend=None, cpu_infer_cls=_FakeCPUInferNoStream)

    with caplog.at_level(logging.WARNING):
        assert module._should_bypass_stream_callback(torch.device("xpu")) is True
        assert module._should_bypass_stream_callback(torch.device("xpu")) is True
        assert module._should_bypass_stream_callback(torch.device("xpu")) is True

    warnings = [r.getMessage() for r in caplog.records if "CPUINFER_USE_XPU" in r.getMessage()]
    assert len(warnings) == 1, f"expected exactly one rebuild hint, got {warnings!r}"
    assert "CPUINFER_USE_XPU=1" in warnings[0]


@pytest.mark.cpu
def test_wait_device_xpu_synchronizes_unless_capturing(monkeypatch):
    _require_deps()
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)

    fake = _install_fake_xpu(monkeypatch, capturing=False)
    experts_base._wait_device(torch.device("xpu"))
    assert len(_synchronize_calls(fake)) == 1

    # torch.xpu reports the current stream is capturing: no synchronize (it would raise mid-capture).
    fake = _install_fake_xpu(monkeypatch, capturing=True)
    experts_base._wait_device(torch.device("xpu"))
    assert _synchronize_calls(fake) == []

    # sglang's global capture flag also suppresses the synchronize.
    fake = _install_fake_xpu(monkeypatch, capturing=False)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: True)
    experts_base._wait_device(torch.device("xpu"))
    assert _synchronize_calls(fake) == []

    # A failing capture query is treated as "not capturing".
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    fake = _install_fake_xpu(monkeypatch, capture_raises=True)
    experts_base._wait_device(torch.device("xpu"))
    assert len(_synchronize_calls(fake)) == 1


class _RecordingCPUInfer:
    """CPUInfer stand-in for the synchronous path: records every CPU task it is given."""

    def __init__(self, events):
        self.events = events

    def submit(self, task):
        self.events.append(("submit", task))

    def sync(self, allow_pending=0):
        self.events.append(("sync", allow_pending))


class _FakeMoE:
    def forward_task(self, *args):
        return "cpu-moe-task"


class _FakeXpuTensor:
    """Just enough of an xpu (or, with ``device_type``, another device's) tensor for the wrapper's
    host-side bookkeeping."""

    device = None
    shape = (1, 8)

    def __init__(self, device_type="xpu", device=None):
        self.device = device if device is not None else torch.device(device_type)

    def view(self, *shape):
        return self


def _fake_cpu_buffers():
    tensors = [torch.zeros(2, 1, 8) for _ in range(5)]
    bsz = torch.zeros(2, 1, dtype=torch.int32)
    # input, immediate ids, deferred ids, weights, output, bsz, output_gpu
    return (tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], bsz, None)


def _make_recording_wrapper(monkeypatch, events):
    """A BaseMoEWrapper whose copies and CPU submissions are recorded, with no extension behind it."""

    class _Wrapper(experts_base.BaseMoEWrapper):
        def load_weights_from_tensors(self, *args, **kwargs):
            pass

        def load_weights(self, *args, **kwargs):
            pass

    monkeypatch.setattr(experts_base.BaseMoEWrapper, "_layer_has_pending_deferred", {})
    wrapper = object.__new__(_Wrapper)
    wrapper.layer_idx = 0
    wrapper.num_experts_per_tok = 1
    wrapper.max_deferred_experts_per_token = 0
    wrapper.moe = _FakeMoE()
    wrapper.cpu_infer = _RecordingCPUInfer(events)
    wrapper._check_qlen_fits_cpp_buffers = lambda hidden_states: None

    def prepare(hidden_states, topk_ids, topk_weights):
        events.append(("stage_copies",))
        return topk_ids, None, _fake_cpu_buffers(), 0, 1

    wrapper._prepare_forward_cpu_buffers = prepare
    wrapper.copy_forward_output_to_device = lambda hidden_states: events.append(("copy_output",)) or "output"
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "get_buffer", lambda *args, **kwargs: _fake_cpu_buffers())
    return wrapper


def _select_sync_path(monkeypatch, reason):
    """Make xpu take the synchronous submit/sync path: no bridge in the build, or forced."""
    if reason == "no-bridge":
        monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)
        _install_fake_ext(monkeypatch, experts_base, gpu_backend=None, cpu_infer_cls=_FakeCPUInferNoStream)
    else:
        monkeypatch.setenv("KT_FORCE_SYNC_SUBMIT", "1")
        _install_fake_ext(monkeypatch, experts_base, gpu_backend="xpu", cpu_infer_cls=_FakeCPUInferWithStream)
    _reset_xpu_bridge_memo(monkeypatch, experts_base)


@pytest.mark.cpu
@pytest.mark.parametrize("reason", ["no-bridge", "forced"])
@pytest.mark.parametrize("capture_source", ["torch", "sglang"])
def test_sync_path_is_rejected_under_xpu_capture(monkeypatch, reason, capture_source):
    """Under capture the synchronous path would submit the CPU task now, on unwritten inputs, and
    never again on replay. It must refuse before it stages a copy or submits anything."""
    _require_deps()
    _select_sync_path(monkeypatch, reason)
    _install_fake_xpu(monkeypatch, capturing=capture_source == "torch")
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: capture_source == "sglang")
    events = []
    wrapper = _make_recording_wrapper(monkeypatch, events)

    with pytest.raises(RuntimeError, match="cannot be recorded into an XPU graph"):
        wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), FAKE_SYCL_QUEUE)
    with pytest.raises(RuntimeError, match="cannot be recorded into an XPU graph"):
        wrapper.forward_on_pinned_buffers(_FakeXpuTensor(), FAKE_SYCL_QUEUE)
    assert events == []


@pytest.mark.cpu
@pytest.mark.parametrize("reason", ["no-bridge", "forced"])
def test_sync_path_submits_the_cpu_task_after_the_copies_outside_capture(monkeypatch, reason):
    _require_deps()
    _select_sync_path(monkeypatch, reason)
    fake = _install_fake_xpu(monkeypatch, capturing=False)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    fake.synchronize = lambda device=None: events.append(("synchronize",))
    wrapper = _make_recording_wrapper(monkeypatch, events)

    wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), FAKE_SYCL_QUEUE)
    assert events == [("stage_copies",), ("synchronize",), ("submit", "cpu-moe-task")]
    assert wrapper.sync_forward(_FakeXpuTensor(), FAKE_SYCL_QUEUE) == "output"
    assert events[3:] == [("sync", 0), ("copy_output",)]


@pytest.mark.cpu
@pytest.mark.parametrize("reason", ["no-bridge", "forced"])
def test_sync_path_rejects_an_xpu_stream_that_is_not_current(monkeypatch, reason):
    """The xpu fallback copies on the current stream; another caller stream would race them, and torch.xpu
    cannot make a raw sycl_queue handle current. Rejected before anything is staged or collected."""
    _require_deps()
    _select_sync_path(monkeypatch, reason)
    _install_fake_xpu(monkeypatch, capturing=False)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    wrapper = _make_recording_wrapper(monkeypatch, events)
    other = FAKE_SYCL_QUEUE + 0x40

    with pytest.raises(ValueError, match="current stream"):
        wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), other)
    with pytest.raises(ValueError, match="current stream"):
        wrapper.sync_forward(_FakeXpuTensor(), other)
    assert events == []


def _install_fake_cuda(monkeypatch, events, capturing=False):
    """Replace the torch.cuda stream API the CUDA fallback uses with one that records stream changes.

    ``capturing`` is a bool (every stream), or the handle of the one stream that records: like torch's, the
    fake ``is_current_stream_capturing()`` only answers for the current stream.
    """

    class Stream:
        def __init__(self, handle=None, device=None):
            self.handle = handle
            self.device = device if device is not None else torch.device("cuda", 0)

    class ExternalStream(Stream):
        def __init__(self, handle, device=None):
            # torch takes a null pointer as "no external stream" and hands out a pool stream instead.
            assert handle != 0, "torch.cuda.ExternalStream(0) is a pool stream, not the default stream"
            super().__init__(handle, device)

    current = {"handle": None}

    @contextlib.contextmanager
    def stream(s):
        handle = getattr(s, "handle", s)
        events.append(("enter_stream", handle))
        previous, current["handle"] = current["handle"], handle
        try:
            yield
        finally:
            current["handle"] = previous
            events.append(("leave_stream",))

    def is_current_stream_capturing():
        if isinstance(capturing, bool):
            return capturing
        return current["handle"] == capturing

    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "ExternalStream", ExternalStream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: Stream(("default", str(device)), device))
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", is_current_stream_capturing)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: events.append(("synchronize",)))


def _select_xpu_built_extension(monkeypatch):
    """An extension built for XPU: inputs on any other device must take the synchronous path."""
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)
    _install_fake_ext(monkeypatch, experts_base, gpu_backend="xpu", cpu_infer_cls=_FakeCPUInferWithStream)
    _reset_xpu_bridge_memo(monkeypatch, experts_base)


@pytest.mark.cpu
def test_reverse_backend_sync_path_runs_its_copies_on_the_given_cuda_stream(monkeypatch):
    _require_deps()
    _select_xpu_built_extension(monkeypatch)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    _install_fake_cuda(monkeypatch, events)
    wrapper = _make_recording_wrapper(monkeypatch, events)

    wrapper.submit_forward(_FakeXpuTensor("cuda"), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x1234)
    assert events == [
        ("enter_stream", 0x1234),
        ("stage_copies",),
        ("synchronize",),
        ("submit", "cpu-moe-task"),
        ("leave_stream",),
    ]
    events.clear()
    assert wrapper.sync_forward(_FakeXpuTensor("cuda"), 0x1234) == "output"
    assert events == [("enter_stream", 0x1234), ("sync", 0), ("copy_output",), ("leave_stream",)]


@pytest.mark.cpu
def test_reverse_backend_sync_path_takes_handle_0_as_the_default_stream(monkeypatch):
    """Handle 0 is the default stream (what current_stream_handle() gives outside any stream scope). Through
    torch.cuda.ExternalStream it would be a pool stream, unordered with the caller's work."""
    _require_deps()
    _select_xpu_built_extension(monkeypatch)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    _install_fake_cuda(monkeypatch, events)
    wrapper = _make_recording_wrapper(monkeypatch, events)
    default = ("default", "cuda")  # the tensors' device, as given

    wrapper.submit_forward(_FakeXpuTensor("cuda"), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0)
    assert events[0] == ("enter_stream", default) and events[-1] == ("leave_stream",), events
    events.clear()
    assert wrapper.sync_forward(_FakeXpuTensor("cuda"), 0) == "output"
    assert events == [("enter_stream", default), ("sync", 0), ("copy_output",), ("leave_stream",)]
    events.clear()
    wrapper.forward_on_pinned_buffers(_FakeXpuTensor("cuda"), 0)
    assert events[0] == ("enter_stream", default), events


@pytest.mark.cpu
@pytest.mark.parametrize("capture_source", ["torch", "sglang"])
def test_reverse_backend_sync_path_is_rejected_under_capture(monkeypatch, capture_source):
    """An XPU-built extension sends CUDA inputs down the synchronous path, which a CUDA graph would record
    once, on unwritten inputs, and never replay. It must refuse before it stages a copy or submits."""
    _require_deps()
    _select_xpu_built_extension(monkeypatch)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: capture_source == "sglang")
    events = []
    _install_fake_cuda(monkeypatch, events, capturing=capture_source == "torch")
    wrapper = _make_recording_wrapper(monkeypatch, events)

    with pytest.raises(RuntimeError, match="cannot be recorded into a cuda graph"):
        wrapper.submit_forward(_FakeXpuTensor("cuda"), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x1234)
    with pytest.raises(RuntimeError, match="XPU-built extension is given cuda inputs"):
        wrapper.forward_on_pinned_buffers(_FakeXpuTensor("cuda"), 0x1234)
    assert _work_done(events) == [], "nothing staged or submitted"


@pytest.mark.cpu
@pytest.mark.parametrize("reason", ["no-bridge", "forced"])
def test_sync_path_waits_for_the_pinned_input_copies(monkeypatch, reason):
    """forward_on_pinned_buffers() runs on buffers that copy_inputs_to_cpu_buffers() fills with nonblocking copies.
    On the xpu synchronous path both tasks read them at once, so the device must be synchronised first."""
    _require_deps()
    _select_sync_path(monkeypatch, reason)
    fake = _install_fake_xpu(monkeypatch, capturing=False)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    fake.synchronize = lambda device=None: events.append(("synchronize",))
    wrapper = _make_recording_wrapper(monkeypatch, events)
    wrapper.max_deferred_experts_per_token = 1

    wrapper.forward_on_pinned_buffers(_FakeXpuTensor(), FAKE_SYCL_QUEUE)
    assert events == [("synchronize",), ("submit", "cpu-moe-task"), ("submit", "cpu-moe-task")]


@pytest.mark.cpu
def test_reverse_backend_sync_path_waits_for_the_pinned_input_copies(monkeypatch):
    """The same for CUDA inputs given to an XPU-built extension, on the caller's stream."""
    _require_deps()
    _select_xpu_built_extension(monkeypatch)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    _install_fake_cuda(monkeypatch, events)
    wrapper = _make_recording_wrapper(monkeypatch, events)

    wrapper.forward_on_pinned_buffers(_FakeXpuTensor("cuda"), 0x1234)
    assert events == [
        ("enter_stream", 0x1234),
        ("synchronize",),
        ("leave_stream",),
        ("submit", "cpu-moe-task"),
    ]


def _work_done(events):
    """The recorded copies and CPU work, without entering and leaving streams."""
    return [e for e in events if e[0] not in ("enter_stream", "leave_stream")]


@pytest.mark.cpu
def test_reverse_backend_capture_check_asks_about_the_given_cuda_stream(monkeypatch):
    """Only the caller's stream records, and it is not current yet: the check must run after entering it."""
    _require_deps()
    _select_xpu_built_extension(monkeypatch)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    _install_fake_cuda(monkeypatch, events, capturing=0x1234)
    wrapper = _make_recording_wrapper(monkeypatch, events)

    with pytest.raises(RuntimeError, match="cannot be recorded into a cuda graph"):
        wrapper.submit_forward(_FakeXpuTensor("cuda"), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x1234)
    with pytest.raises(RuntimeError, match="cannot be recorded into a cuda graph"):
        wrapper.forward_on_pinned_buffers(_FakeXpuTensor("cuda"), 0x1234)
    assert _work_done(events) == [], "nothing staged or submitted"
    assert events == [("enter_stream", 0x1234), ("leave_stream",)] * 2

    # Another stream records: this one may be used.
    events.clear()
    _install_fake_cuda(monkeypatch, events, capturing=0x9999)
    wrapper.submit_forward(_FakeXpuTensor("cuda"), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x1234)
    assert _work_done(events) == [("stage_copies",), ("synchronize",), ("submit", "cpu-moe-task")]


def _add_fake_xpu_streams(fake, recording):
    """Give the fake torch.xpu real streams: ``torch.xpu.stream(s)`` makes ``s`` current, and only the streams
    whose ``sycl_queue`` is in ``recording`` record."""

    class Stream:
        def __init__(self, sycl_queue, device_index=0):
            self.sycl_queue = sycl_queue
            self.device = torch.device("xpu", device_index)

    fake.current_queue = FAKE_SYCL_QUEUE
    fake.Stream = Stream
    fake.current_stream = lambda *args, **kwargs: _FakeStream(fake.current_queue)

    @contextlib.contextmanager
    def stream(s):
        previous, fake.current_queue = fake.current_queue, s.sycl_queue
        try:
            yield
        finally:
            fake.current_queue = previous

    fake.stream = stream
    fake.is_current_stream_capturing = lambda: fake.current_queue in recording


@pytest.mark.cpu
@pytest.mark.parametrize("reason", ["no-bridge", "forced"])
def test_sync_path_capture_check_asks_about_the_given_xpu_stream(monkeypatch, reason):
    """A recording torch.xpu.Stream that is not current yet: the check must run after entering it."""
    _require_deps()
    _select_sync_path(monkeypatch, reason)
    fake = _install_fake_xpu(monkeypatch)
    recording = 0x7700
    _add_fake_xpu_streams(fake, recording={recording})
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    wrapper = _make_recording_wrapper(monkeypatch, events)

    with pytest.raises(RuntimeError, match="cannot be recorded into an XPU graph"):
        wrapper.submit_forward(
            _FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), fake.Stream(recording)
        )
    with pytest.raises(RuntimeError, match="cannot be recorded into an XPU graph"):
        wrapper.forward_on_pinned_buffers(_FakeXpuTensor(), fake.Stream(recording))
    assert events == []
    assert fake.current_queue == FAKE_SYCL_QUEUE, "the stream scope was left"

    # A stream that does not record is entered for the copies and the CPU task.
    fake.synchronize = lambda device=None: events.append(("synchronize", fake.current_queue))
    wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), fake.Stream(0x7800))
    assert events == [("stage_copies",), ("synchronize", 0x7800), ("submit", "cpu-moe-task")]


@pytest.mark.cpu
def test_wait_device_reports_a_failed_bridge_task_after_synchronizing(monkeypatch):
    """The synchronisation cannot fail for a CPU task that failed on the bridge, so the check must follow it,
    on every xpu synchronisation kt-kernel makes before the CPU reads what the stream produced."""
    _require_deps()
    from kt_kernel.sft import expert_runtime

    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = []
    fake = _install_fake_xpu(monkeypatch, capturing=False)
    fake.synchronize = lambda device=None: events.append("synchronize")
    monkeypatch.setattr(experts_base, "check_stream_bridge", lambda: events.append("check"))
    monkeypatch.setattr(accel, "check_stream_bridge", lambda: events.append("check"))

    experts_base._wait_device(torch.device("xpu"))
    assert events == ["synchronize", "check"]
    events.clear()
    expert_runtime.synchronize_device(torch.device("xpu"))
    assert events == ["synchronize", "check"]

    # Capturing: neither (nothing has run yet, and the synchronize would raise).
    events.clear()
    _install_fake_xpu(monkeypatch, capturing=True).synchronize = lambda device=None: events.append("synchronize")
    experts_base._wait_device(torch.device("xpu"))
    assert events == []


def _install_fake_accelerator(monkeypatch, name, capturing=(), handle_attr="npu_stream", current_handle=0x3000):
    """Replace ``torch.<name>`` with a stand-in: streams that can be made current, a capture query that, like
    torch's, answers for the selected device only, and a ``synchronize`` that records the current stream."""
    fake = types.SimpleNamespace(current=0, current_handle=current_handle, events=[])

    class Stream:
        def __init__(self, handle, device_index=0):
            setattr(self, handle_attr, handle)
            self.handle = handle
            self.device = types.SimpleNamespace(type=name, index=device_index)

    fake.Stream = Stream
    fake.current_device = lambda: fake.current
    fake.current_stream = lambda *args, **kwargs: Stream(fake.current_handle)

    @contextlib.contextmanager
    def device(index):
        previous, fake.current = fake.current, index
        try:
            yield
        finally:
            fake.current = previous

    @contextlib.contextmanager
    def stream(s):
        fake.events.append(("enter_stream", s.handle))
        previous, fake.current_handle = fake.current_handle, s.handle
        try:
            yield
        finally:
            fake.current_handle = previous
            fake.events.append(("leave_stream",))

    fake.device = device
    fake.stream = stream
    fake.is_current_stream_capturing = lambda: fake.current in capturing
    fake.synchronize = lambda device=None: fake.events.append(("synchronize", fake.current_handle))
    monkeypatch.setattr(torch, name, fake, raising=False)
    # accel.current_stream_handle() parses the device with torch.device(), which knows "npu" only with torch_npu.
    monkeypatch.setattr(experts_base, "current_stream_handle", lambda device: fake.current_handle)
    return fake


def _fake_device(device_type, index=None):
    """A ``torch.device`` for cuda, a stand-in for npu: without torch_npu, ``torch.device("npu")`` does not parse
    (and renaming torch's PrivateUse1 backend to make it parse would leak into every later test)."""
    if device_type == "npu":
        return types.SimpleNamespace(type="npu", index=index)
    return torch.device(device_type, index) if index is not None else torch.device(device_type)


@pytest.mark.cpu
@pytest.mark.parametrize("device_type", ["cuda", "npu"])
def test_wait_device_asks_whether_the_given_device_is_capturing(monkeypatch, device_type):
    """torch's capture query answers for the selected device. Device 1 records while 0 is selected: a
    synchronize there would fail the capture, so it must be skipped, and the selected device restored."""
    _require_deps()
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    fake = _install_fake_accelerator(monkeypatch, device_type, capturing={1})

    experts_base._wait_device(_fake_device(device_type, 1))
    assert fake.events == [] and fake.current == 0
    experts_base._wait_device(_fake_device(device_type, 0))
    assert fake.events == [("synchronize", 0x3000)]


def _select_xpu_bridge(monkeypatch, events, fake):
    """An XPU-built extension with the stream bridge, whose CPUInfer records the queue each call is given and
    which stream is current when it is made."""
    monkeypatch.delenv("KT_FORCE_SYNC_SUBMIT", raising=False)

    class _BridgeCPUInfer:
        def submit(self, task):
            events.append(("submit", task))

        def submit_with_cuda_stream(self, queue, task):
            events.append(("submit_with_cuda_stream", queue, fake.current_queue))

        def sync_with_cuda_stream(self, queue, allow_pending=0):
            events.append(("sync_with_cuda_stream", queue, fake.current_queue))

    _install_fake_ext(monkeypatch, experts_base, gpu_backend="xpu", cpu_infer_cls=_BridgeCPUInfer)
    _reset_xpu_bridge_memo(monkeypatch, experts_base)
    return _BridgeCPUInfer()


def _make_bridge_wrapper(monkeypatch, events, fake):
    wrapper = _make_recording_wrapper(monkeypatch, events)
    wrapper.cpu_infer = _select_xpu_bridge(monkeypatch, events, fake)

    def prepare(hidden_states, topk_ids, topk_weights):
        events.append(("stage_copies", fake.current_queue))
        return topk_ids, None, _fake_cpu_buffers(), 0, 1

    wrapper._prepare_forward_cpu_buffers = prepare
    wrapper.copy_forward_output_to_device = (
        lambda hidden_states: events.append(("copy_output", fake.current_queue)) or "output"
    )
    return wrapper


@pytest.mark.cpu
def test_bridge_path_runs_on_the_given_xpu_stream(monkeypatch):
    """The bridge orders the CPU task on the queue it is given, the copies run on the current stream: both must
    be the caller's. A torch.xpu.Stream that is not current is entered for both edges and handed over as its
    integer queue handle."""
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)
    _add_fake_xpu_streams(fake, recording=set())
    events = []
    wrapper = _make_bridge_wrapper(monkeypatch, events, fake)
    caller = 0x7800

    wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), fake.Stream(caller))
    assert events == [("stage_copies", caller), ("submit_with_cuda_stream", caller, caller)]
    events.clear()
    assert wrapper.sync_forward(_FakeXpuTensor(), fake.Stream(caller)) == "output"
    assert events == [("sync_with_cuda_stream", caller, caller), ("copy_output", caller)]
    assert fake.current_queue == FAKE_SYCL_QUEUE, "the stream scope was left"

    # The current stream's handle, or none, is used as it is.
    for stream in (FAKE_SYCL_QUEUE, None):
        events.clear()
        wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), stream)
        wrapper.sync_forward(_FakeXpuTensor(), stream)
        q = FAKE_SYCL_QUEUE
        assert events == [
            ("stage_copies", q),
            ("submit_with_cuda_stream", q, q),
            ("sync_with_cuda_stream", q, q),
            ("copy_output", q),
        ]

    # Pinned buffers are already filled, so both tasks only need the handle of the Stream they are given. The
    # immediate one goes through the queue too: a host-side submit could run before the caller's input copies
    # finish, and under capture it would run once, at capture, and never on replay.
    events.clear()
    wrapper.max_deferred_experts_per_token = 1
    wrapper.forward_on_pinned_buffers(_FakeXpuTensor(), fake.Stream(caller))
    assert events == [("submit_with_cuda_stream", caller, FAKE_SYCL_QUEUE)] * 2


@pytest.mark.cpu
def test_bridge_path_rejects_an_xpu_handle_that_is_not_current(monkeypatch):
    """torch.xpu cannot make a raw queue handle current, so the copies would run on another queue than the
    callback. Rejected before anything is staged, submitted or collected."""
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)
    _add_fake_xpu_streams(fake, recording=set())
    events = []
    wrapper = _make_bridge_wrapper(monkeypatch, events, fake)
    other = FAKE_SYCL_QUEUE + 0x40

    with pytest.raises(ValueError, match="current stream"):
        wrapper.submit_forward(_FakeXpuTensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), other)
    with pytest.raises(ValueError, match="current stream"):
        wrapper.sync_forward(_FakeXpuTensor(), other)
    assert events == []


@pytest.mark.cpu
def test_deferred_forward_on_the_bridge_takes_any_queue_handle(monkeypatch):
    """forward_on_pinned_buffers() stages nothing, so a raw handle that is not the current stream's is fine there.
    It must not be rejected halfway, after the immediate task was submitted and before the deferred one."""
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)
    _add_fake_xpu_streams(fake, recording=set())
    events = []
    wrapper = _make_bridge_wrapper(monkeypatch, events, fake)
    wrapper.max_deferred_experts_per_token = 1
    other = FAKE_SYCL_QUEUE + 0x40

    wrapper.forward_on_pinned_buffers(_FakeXpuTensor(), other)
    assert events == [("submit_with_cuda_stream", other, FAKE_SYCL_QUEUE)] * 2
    assert experts_base.BaseMoEWrapper._layer_has_pending_deferred[0] is True


@pytest.mark.cpu
def test_bridge_path_queues_the_deferred_task_while_its_ids_are_still_being_copied(monkeypatch):
    """On the bridge, both tasks run behind the caller's input copies, which may not have run when
    forward_on_pinned_buffers() returns; a fresh deferred-ID buffer still holds -1 then. The deferred task must be
    queued whenever deferral is on, not only when the IDs already read as valid on the host."""
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)
    _add_fake_xpu_streams(fake, recording=set())
    events = []
    wrapper = _make_bridge_wrapper(monkeypatch, events, fake)
    wrapper.max_deferred_experts_per_token = 1
    buffers = list(_fake_cpu_buffers())
    buffers[2] = torch.full_like(buffers[2], -1)  # the deferred IDs, before their copy has run
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "get_buffer", lambda *args, **kwargs: tuple(buffers))

    wrapper.forward_on_pinned_buffers(_FakeXpuTensor(), FAKE_SYCL_QUEUE)
    assert events == [("submit_with_cuda_stream", FAKE_SYCL_QUEUE, FAKE_SYCL_QUEUE)] * 2
    assert experts_base.BaseMoEWrapper._layer_has_pending_deferred[0] is True


def _stream_of_device(monkeypatch, path, device_index):
    """(wrapper, events, tensor factory, stream on ``device_index``) for one path that takes a Stream object."""
    device_type = "xpu" if path.startswith("xpu") else path
    events = []
    if device_type == "xpu":
        if path == "xpu-sync":
            _select_sync_path(monkeypatch, "forced")
        fake = _install_fake_xpu(monkeypatch)
        _add_fake_xpu_streams(fake, recording=set())
        stream = fake.Stream(0x7800, device_index)
    else:
        _select_xpu_built_extension(monkeypatch)
        if path == "cuda":
            _install_fake_cuda(monkeypatch, events)
            stream = torch.cuda.Stream(0x1234, device=torch.device("cuda", device_index))
        else:
            fake = _install_fake_accelerator(monkeypatch, "npu")
            events = fake.events
            stream = fake.Stream(0x3100, device_index)
    if path == "xpu-bridge":
        wrapper = _make_bridge_wrapper(monkeypatch, events, fake)
    else:
        wrapper = _make_recording_wrapper(monkeypatch, events)

    def tensor(index=None):
        return _FakeXpuTensor(device=_fake_device(device_type, index))

    return wrapper, events, tensor, stream


@pytest.mark.cpu
@pytest.mark.parametrize("path", ["xpu-bridge", "xpu-sync", "cuda", "npu"])
def test_a_stream_of_another_device_is_rejected(monkeypatch, path):
    """torch runs the copies on the tensors' device, and entering a stream of another device changes only that
    device's current stream, so the copies would not be ordered with the CPU task. Rejected before anything is
    staged or submitted; a stream of the tensors' device (not the selected one) is taken."""
    _require_deps()
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    wrapper, events, tensor, stream = _stream_of_device(monkeypatch, path, device_index=1)
    wrapper.max_deferred_experts_per_token = 1

    with pytest.raises(ValueError, match="a stream of [a-z]+:1, but the tensors are on [a-z]+:0"):
        wrapper.submit_forward(tensor(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), stream)
    with pytest.raises(ValueError, match="a stream of [a-z]+:1"):
        wrapper.sync_forward(tensor(), stream)
    with pytest.raises(ValueError, match="a stream of [a-z]+:1"):
        wrapper.forward_on_pinned_buffers(tensor(), stream)
    assert events == []

    wrapper.submit_forward(tensor(1), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), stream)
    assert any(event[0] == "stage_copies" for event in events), events


@pytest.mark.cpu
def test_each_device_gets_its_own_output_buffers(monkeypatch):
    """KExpertsCPUBuffer caches per batch size, but output_gpu lives on one device. A same-sized forward on another
    device ("meta" stands in for a second GPU) must get an output_gpu of its own, for a captured batch size too,
    and keep hitting it: a captured graph points into it. The CPU tensors stay shared: a layer's deferred experts
    write output_cpu[next_slot], and the next layer adds to it, whichever device it runs on. A forward of another
    size on one device must not replace the set of a forward still in flight on another: its sync would copy a
    new, zero output_gpu, and its CPU task would write into freed tensors."""
    _require_deps()
    for name in ("zeros", "full"):  # pinning needs an accelerator; these buffers only have to exist
        real = getattr(torch, name)
        monkeypatch.setattr(torch, name, lambda *a, _real=real, pin_memory=False, **k: _real(*a, **k))
    cache = experts_base.KExpertsCPUBuffer
    for attr, value in (
        ("capture_bs", [4]),
        ("capture_buffers", {}),
        ("temp_bs", 0),
        ("temp_device", None),
        ("temp_buffer", ()),
        ("_temp_buffers", {}),
    ):
        monkeypatch.setattr(cache, attr, value, raising=False)
    monkeypatch.setattr(cache, "_qlen_cache", {})

    def get(device, batch_size):
        return cache.get_buffer(torch.zeros(batch_size, 8, device=device), 2)

    def shares_cpu_tensors(a, b):
        return len(a) == len(b) and all(x is y for x, y in zip(a[:-1], b[:-1]))

    for batch_size in (4, 3):  # a capture batch size, then a temporary one
        first = get("cpu", batch_size)
        other = get("meta", batch_size)
        assert other[-1] is not first[-1] and all(t.device.type == "meta" for t in other[-1])
        assert all(t.device.type == "cpu" for t in first[-1])
        assert shares_cpu_tensors(first, other), batch_size
        # Layers alternating between the devices keep hitting the same sets.
        for _ in range(2):
            assert get("cpu", batch_size) is first and get("meta", batch_size) is other

    # A new temporary size on one device replaces only that device's temporary set; the captured sets stay.
    captured, captured_other = get("cpu", 4), get("meta", 4)
    temp_other = get("meta", 3)
    first = get("cpu", 5)
    assert get("meta", 3) is temp_other
    assert get("meta", 4) is captured_other and get("cpu", 4) is captured

    # Forwards of different temporary sizes interleaved across the devices each keep their own set.
    other = get("meta", 7)
    for _ in range(2):
        assert get("cpu", 5) is first and get("meta", 7) is other
    # A device moving to a size another device already has shares that device's CPU tensors.
    other = get("meta", 5)
    assert other[-1] is not first[-1] and shares_cpu_tensors(first, other)


@pytest.mark.cpu
def test_registering_a_capture_size_retains_the_sets_already_warmed_for_it(monkeypatch):
    """A batch size warmed before it is registered for capture keeps its set: get_buffer() returns it from the
    fast hit or as the device's latest set, so a capture records into it. Registering the size must retain it,
    or the next forward of another size replaces it and frees the tensors the graph points into."""
    _require_deps()
    for name in ("zeros", "full"):  # pinning needs an accelerator; these buffers only have to exist
        real = getattr(torch, name)
        monkeypatch.setattr(torch, name, lambda *a, _real=real, pin_memory=False, **k: _real(*a, **k))
    cache = experts_base.KExpertsCPUBuffer
    for attr, value in (
        ("capture_bs", []),
        ("capture_buffers", {}),
        ("temp_bs", 0),
        ("temp_device", None),
        ("temp_buffer", ()),
        ("_temp_buffers", {}),
    ):
        monkeypatch.setattr(cache, attr, value, raising=False)
    monkeypatch.setattr(cache, "_qlen_cache", {})

    def get(device, batch_size):
        return cache.get_buffer(torch.zeros(batch_size, 8, device=device), 2)

    warmed_other = get("meta", 4)  # the latest set of meta, no longer the fast hit
    warmed = get("cpu", 4)  # the fast hit
    experts_base.BaseMoEWrapper.set_capture_batch_sizes([4])
    assert get("cpu", 4) is warmed and get("meta", 4) is warmed_other  # what a capture would record into
    get("cpu", 3), get("meta", 5)  # forwards of other sizes on both devices
    assert get("cpu", 4) is warmed, "the warmed set was replaced after its size was registered"
    assert get("meta", 4) is warmed_other, "the other device's warmed set was replaced"
    assert cache.capture_buffers == {
        (4, 8, 2, torch.float32, torch.device("cpu")): warmed,
        (4, 8, 2, torch.float32, torch.device("meta")): warmed_other,
    }


@pytest.mark.cpu
def test_npu_inputs_on_an_xpu_build_run_their_copies_on_the_given_npu_stream(monkeypatch):
    """An XPU-built extension sends NPU inputs down the synchronous path, whose copies must run on the
    caller's NPU stream: a Stream is entered, the current stream's handle used as it is, and another handle
    (torch.npu has no ExternalStream here) rejected before anything is staged."""
    _require_deps()
    fake = _install_fake_accelerator(monkeypatch, "npu")
    _select_xpu_built_extension(monkeypatch)
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    events = fake.events
    wrapper = _make_recording_wrapper(monkeypatch, events)
    npu = lambda: _FakeXpuTensor(device=_fake_device("npu"))  # noqa: E731

    wrapper.submit_forward(npu(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), fake.Stream(0x3100))
    assert events == [
        ("enter_stream", 0x3100),
        ("stage_copies",),
        ("synchronize", 0x3100),
        ("submit", "cpu-moe-task"),
        ("leave_stream",),
    ]
    events.clear()
    assert wrapper.sync_forward(npu(), fake.Stream(0x3100)) == "output"
    assert events == [("enter_stream", 0x3100), ("sync", 0), ("copy_output",), ("leave_stream",)]

    events.clear()
    wrapper.submit_forward(npu(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x3000)
    assert events == [("stage_copies",), ("synchronize", 0x3000), ("submit", "cpu-moe-task")]

    events.clear()
    with pytest.raises(ValueError, match="current stream"):
        wrapper.submit_forward(npu(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x3100)
    with pytest.raises(ValueError, match="current stream"):
        wrapper.sync_forward(npu(), 0x3100)
    assert events == []

    # With an ExternalStream, a raw handle is entered through it, as for cuda.
    class ExternalStream(fake.Stream):
        def __init__(self, handle, device=None):
            super().__init__(handle)

    fake.ExternalStream = ExternalStream
    wrapper.submit_forward(npu(), torch.zeros(1, 1, dtype=torch.long), torch.ones(1, 1), 0x3100)
    assert events == [
        ("enter_stream", 0x3100),
        ("stage_copies",),
        ("synchronize", 0x3100),
        ("submit", "cpu-moe-task"),
        ("leave_stream",),
    ]


@pytest.mark.cpu
def test_wait_device_cpu_is_noop(monkeypatch):
    _require_deps()
    fake = _install_fake_xpu(monkeypatch)
    experts_base._wait_device(torch.device("cpu"))
    assert fake.calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
