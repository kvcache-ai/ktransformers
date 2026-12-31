# SPDX-License-Identifier: Apache-2.0
"""Async native tasks must outlive shared-buffer replacement."""

from contextlib import nullcontext
from functools import partial
import gc
from types import SimpleNamespace
import weakref

import pytest
import torch

from kt_kernel import experts_base
from kt_kernel.sft import base as sft_base
from kt_kernel.sft.base import BaseSFTMoEWrapper, KExpertsCPUBuffer

from ..ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

FAKE_XPU_QUEUE = 0x5A5A0001


def _has_xpu():
    return getattr(torch, "xpu", None) is not None and torch.xpu.is_available()


def _current_xpu_stream(monkeypatch):
    """A handle the xpu fallback accepts: the current stream's, real or (without an XPU) faked."""
    if _has_xpu():
        return int(torch.xpu.current_stream().sycl_queue)
    monkeypatch.setattr(experts_base, "current_stream_handle", lambda device: FAKE_XPU_QUEUE)
    return FAKE_XPU_QUEUE


@pytest.fixture
def runtime(monkeypatch):
    class Stream:
        def __init__(self, *args, **kwargs):
            pass

    class Event:
        complete = False

        def record(self, stream):
            assert isinstance(stream, Stream)

        def query(self):
            return self.complete

    arena = SimpleNamespace(latest=None)
    recorded = []

    def get_buffer(hidden, topk):
        rows, width = hidden.shape
        arena.latest = (
            [torch.zeros(rows, width, dtype=torch.bfloat16)],
            [torch.zeros(rows, topk, dtype=torch.int64)],
            [torch.zeros(rows, topk, dtype=torch.int64)],
            [torch.zeros(rows, topk)],
            [torch.zeros(rows, width, dtype=torch.bfloat16)],
            [torch.tensor([rows], dtype=torch.int32)],
            [torch.zeros(rows, width, dtype=torch.bfloat16)],
        )
        return arena.latest

    monkeypatch.setattr(KExpertsCPUBuffer, "get_buffer", get_buffer)
    # The stubbed cpu_infer below stands for a CUDA build, whatever extension is installed here.
    monkeypatch.setattr(sft_base, "_xpu_native_bridge_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "Stream", Stream)
    monkeypatch.setattr(torch.cuda, "ExternalStream", Stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: recorded.append(stream))
    wrapper = SimpleNamespace(
        layer_idx=0,
        num_experts_per_tok=2,
        _inference_inflight=[],
        _validate_forward_inputs=lambda *args: None,
        _wait_for_pending_backward_repack=lambda: None,
        _make_forward_task=lambda buffer, **kwargs: weakref.ref(buffer.bsz_tensor),
        cpu_infer=SimpleNamespace(
            submit_with_cuda_stream=lambda *args: None,
            sync_with_cuda_stream=lambda stream: None,
        ),
    )

    def submit(rows):
        BaseSFTMoEWrapper.submit_forward_inference(
            wrapper,
            torch.ones(rows, 4, dtype=torch.bfloat16),
            torch.zeros(rows, 2, dtype=torch.int64),
            torch.ones(rows, 2),
            1,
        )

    return wrapper, arena, submit, recorded


def test_inflight_cpu_scalar_survives_shape_change_until_completion(runtime):
    wrapper, arena, submit, recorded = runtime
    submit(2)
    old_scalar = weakref.ref(arena.latest[5][0])
    BaseSFTMoEWrapper.sync_forward_inference(wrapper, 1)

    submit(5)
    gc.collect()
    assert old_scalar() is not None and old_scalar().item() == 2
    first_event = wrapper._inference_inflight[0][0]
    BaseSFTMoEWrapper.sync_forward_inference(wrapper, 1)
    assert len(wrapper._inference_inflight) == 2
    assert len(recorded) == 2

    first_event.complete = True
    submit(1)
    gc.collect()
    assert old_scalar() is None
    assert len(wrapper._inference_inflight) == 1


def _use_synchronous_fallback(wrapper, device_type):
    """Route ``submit_forward_inference`` to its synchronous path, run through the real
    ``submit_forward``/``sync_forward``, so a second submit would replace the pending batch."""
    if device_type == "cpu":
        del wrapper.cpu_infer.submit_with_cuda_stream  # an extension built without the stream API
    submitted = []
    wrapper._cache_depth = 0
    wrapper._get_buffer = lambda qlen: SimpleNamespace(qlen=qlen)
    wrapper._copy_inputs_to_buffer = lambda buffer, hidden, *args: setattr(buffer, "hidden", hidden)
    wrapper._make_forward_task = lambda buffer, save_for_backward: ("forward", buffer.qlen)
    wrapper._return_output = lambda buffer, qlen, output_device: buffer.hidden
    wrapper.cpu_infer.submit = submitted.append
    wrapper.cpu_infer.sync = lambda: None
    wrapper.submit_forward = partial(BaseSFTMoEWrapper.submit_forward, wrapper)
    wrapper.sync_forward = partial(BaseSFTMoEWrapper.sync_forward, wrapper)

    def hidden(rows):
        if device_type == "xpu":
            return _xpu_hidden_states(rows, 4)
        return torch.ones(rows, 4, dtype=torch.bfloat16)

    return submitted, hidden


@pytest.mark.parametrize("path", ["stream", "xpu-fallback", "no-stream-api-fallback"])
def test_pending_submission_cannot_be_overwritten(runtime, path, monkeypatch):
    wrapper, _, submit, _ = runtime
    if path == "stream":
        submit(2)
        with pytest.raises(RuntimeError, match="already pending"):
            submit(3)
        assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, 1).shape[0] == 2
    else:
        submitted, hidden = _use_synchronous_fallback(wrapper, "xpu" if path == "xpu-fallback" else "cpu")
        stream = _current_xpu_stream(monkeypatch) if path == "xpu-fallback" else 1

        def submit_fallback(batch):
            BaseSFTMoEWrapper.submit_forward_inference(
                wrapper, batch, torch.zeros(batch.shape[0], 2, dtype=torch.int64), torch.ones(batch.shape[0], 2), stream
            )

        first = hidden(2)
        submit_fallback(first)
        with pytest.raises(RuntimeError, match="already pending"):
            submit_fallback(hidden(3))
        assert submitted == [("forward", 2)]  # the rejected batch never reached the CPU
        assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, stream) is first
    with pytest.raises(RuntimeError, match="No pending inference"):
        BaseSFTMoEWrapper.sync_forward_inference(wrapper, 1)


def test_capture_does_not_query_captured_events(runtime, monkeypatch):
    wrapper, _, submit, _ = runtime
    submit(2)
    BaseSFTMoEWrapper.sync_forward_inference(wrapper, 1)
    event = wrapper._inference_inflight[0][0]
    monkeypatch.setattr(event, "query", lambda: pytest.fail("queried a captured event"))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    submit(2)
    assert len(wrapper._inference_inflight) == 1


class _DroppableWrapper(BaseSFTMoEWrapper):
    """A real wrapper instance, so that dropping it runs the class's own finaliser; no native state."""


_DroppableWrapper.__abstractmethods__ = frozenset()


@pytest.mark.parametrize("device_type", ["xpu", "cpu"])
def test_dropping_the_wrapper_waits_for_its_pending_fallback_forward(runtime, monkeypatch, device_type):
    """The synchronous fallback returns with its CPU forward still running on tensors the wrapper keeps alive:
    the pending buffer, and the LoRA and base weights the native config points to. Dropping the wrapper before
    sync_forward_inference() has to wait for that forward while those tensors still exist."""
    namespace, _, _, _ = runtime
    # Not under test, and the first sglang import in a process can keep the frames below it alive, this wrapper's
    # caller among them (seen with an editable sglang install).
    monkeypatch.setattr(experts_base, "_sglang_is_capture_mode", lambda: False)
    wrapper = object.__new__(_DroppableWrapper)
    wrapper.__dict__.update(vars(namespace))
    _, hidden = _use_synchronous_fallback(wrapper, device_type)
    # The class's own methods instead of the helper's partials, which would hold the wrapper in a reference cycle:
    # the cycle collector clears weak references before it runs finalisers.
    del wrapper.submit_forward, wrapper.sync_forward
    lora = torch.ones(3)
    wrapper.gate_lora_a = lora
    lora_alive = weakref.ref(lora)
    del lora
    syncs = []
    wrapper.cpu_infer.sync = lambda: syncs.append(lora_alive() is not None)
    stream = _current_xpu_stream(monkeypatch) if device_type == "xpu" else 1
    BaseSFTMoEWrapper.submit_forward_inference(
        wrapper, hidden(2), torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2), stream
    )
    assert syncs == []
    del wrapper
    gc.collect()
    assert syncs == [True], "the wrapper was freed while its fallback forward was still running"
    assert lora_alive() is None


def _xpu_hidden_states(rows, width):
    """An ``xpu`` input for ``submit_forward_inference``'s device-type branch.

    That branch and the stubbed ``submit_forward`` path only read ``hidden_states.device`` and
    ``.shape``, so a stand-in with those two is enough on a host without an Intel GPU.
    """
    if getattr(torch, "xpu", None) is not None and torch.xpu.is_available():
        return torch.ones(rows, width, dtype=torch.bfloat16, device="xpu")
    return SimpleNamespace(device=torch.device("xpu"), shape=(rows, width))


def test_xpu_inference_takes_the_synchronous_fallback(runtime, monkeypatch):
    """torch.xpu has no ExternalStream/Event/record_stream, so xpu must not enter the stream path."""
    wrapper, _, _, recorded = runtime

    def forbidden(*args, **kwargs):
        pytest.fail("xpu must not touch the torch.cuda stream API")

    monkeypatch.setattr(torch.cuda, "ExternalStream", forbidden)
    monkeypatch.setattr(torch.cuda, "stream", forbidden)
    monkeypatch.setattr(torch.cuda, "Event", forbidden)

    expected = torch.full((2, 4), 3.0, dtype=torch.bfloat16)
    submitted, synced = [], []
    wrapper.submit_forward = lambda *args, **kwargs: submitted.append((args, kwargs))

    def sync_forward(output_device=None):
        synced.append(output_device)
        return expected

    wrapper.sync_forward = sync_forward
    hidden = _xpu_hidden_states(2, 4)
    stream = _current_xpu_stream(monkeypatch)

    BaseSFTMoEWrapper.submit_forward_inference(
        wrapper, hidden, torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2), stream
    )
    assert len(submitted) == 1
    assert submitted[0][0][0] is hidden
    assert submitted[0][1] == {"save_for_backward": False}
    assert wrapper._pending_inference_fallback is True
    assert not hasattr(wrapper, "_pending_inference_buffer")

    assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, stream) is expected
    assert synced == [hidden.device] and synced[0].type == "xpu"
    assert wrapper._pending_inference_fallback is False
    assert wrapper._inference_inflight == [] and recorded == []


def test_xpu_built_extension_keeps_cuda_inputs_off_the_stream_path(runtime, monkeypatch):
    """An XPU build's stream methods take a sycl::queue*; a cudaStream_t must never reach them."""
    wrapper, _, _, _ = runtime
    monkeypatch.setattr(sft_base, "_xpu_native_bridge_available", lambda: True)

    def forbidden(*args):
        pytest.fail("an XPU-built extension must not be handed a CUDA stream")

    wrapper.cpu_infer.submit_with_cuda_stream = forbidden
    wrapper.cpu_infer.sync_with_cuda_stream = forbidden
    submitted, synced = [], []
    expected = torch.full((2, 4), 5.0, dtype=torch.bfloat16)
    wrapper.submit_forward = lambda hidden, *args, **kwargs: submitted.append(hidden.shape[0])

    def sync_forward(output_device=None):
        synced.append(output_device)
        return expected

    wrapper.sync_forward = sync_forward
    cuda_input = SimpleNamespace(device=torch.device("cuda"), shape=(2, 4))

    BaseSFTMoEWrapper.submit_forward_inference(
        wrapper, cuda_input, torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2), 0x1234
    )
    assert submitted == [2] and wrapper._pending_inference_fallback is True
    assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, 0x1234) is expected
    assert synced == [torch.device("cuda")]


def test_cuda_fallback_runs_its_copies_on_the_given_stream(runtime, monkeypatch):
    """CUDA inputs on an XPU-built extension take the fallback; its copies run on the caller's CUDA stream
    (entered through torch.cuda.ExternalStream), at both ends, so they cannot race its producer or consumer."""
    wrapper, _, _, _ = runtime
    monkeypatch.setattr(sft_base, "_xpu_native_bridge_available", lambda: True)
    entered = []

    class ExternalStream(torch.cuda.Stream):
        def __init__(self, handle, device=None):
            self.handle = handle

    class Scope:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            entered.append(self.stream.handle)

        def __exit__(self, *exc):
            entered.append(None)

    monkeypatch.setattr(torch.cuda, "ExternalStream", ExternalStream)
    monkeypatch.setattr(torch.cuda, "stream", Scope)
    seen = []
    expected = torch.full((2, 4), 7.0, dtype=torch.bfloat16)
    wrapper.submit_forward = lambda hidden, *args, **kwargs: seen.append(("submit", list(entered)))

    def sync_forward(output_device=None):
        seen.append(("sync", list(entered)))
        return expected

    wrapper.sync_forward = sync_forward
    cuda_input = SimpleNamespace(device=torch.device("cuda"), shape=(2, 4))

    BaseSFTMoEWrapper.submit_forward_inference(
        wrapper, cuda_input, torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2), 0x1234
    )
    assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, 0x1234) is expected
    assert seen == [("submit", [0x1234]), ("sync", [0x1234, None, 0x1234])]
    assert entered == [0x1234, None, 0x1234, None], "each copy must run inside the stream, and leave it after"


def test_cuda_fallback_takes_handle_0_as_the_default_stream(runtime, monkeypatch):
    """Handle 0 is the device's default stream; torch.cuda.ExternalStream(0) would be a pool stream instead."""
    wrapper, _, _, _ = runtime
    monkeypatch.setattr(sft_base, "_xpu_native_bridge_available", lambda: True)
    entered = []

    def external_stream(handle, device=None):
        pytest.fail("torch.cuda.ExternalStream(0) is a pool stream, not the default stream")

    class Scope:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            entered.append(self.stream)

        def __exit__(self, *exc):
            entered.append(None)

    monkeypatch.setattr(torch.cuda, "ExternalStream", external_stream)
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device=None: ("default", str(device)))
    monkeypatch.setattr(torch.cuda, "stream", Scope)
    expected = torch.full((2, 4), 7.0, dtype=torch.bfloat16)
    wrapper.submit_forward = lambda hidden, *args, **kwargs: None
    wrapper.sync_forward = lambda output_device=None: expected
    cuda_input = SimpleNamespace(device=torch.device("cuda"), shape=(2, 4))

    BaseSFTMoEWrapper.submit_forward_inference(
        wrapper, cuda_input, torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2), 0
    )
    assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, 0) is expected
    default = ("default", "cuda")
    assert entered == [default, None, default, None], "both copies must run on the default stream"


@pytest.mark.parametrize("capture_source", ["torch", "sglang"])
@pytest.mark.parametrize("device_type", ["xpu", "cuda"])
def test_fallback_is_rejected_under_capture(runtime, monkeypatch, device_type, capture_source):
    """The synchronous fallback copies the inputs and waits for the device from the host, so under capture it would
    run once, on inputs the graph has not copied yet, and never on replay. For xpu inputs, and for every input of an
    XPU-built extension, it must refuse before anything is staged, asking about the caller's stream."""
    wrapper, _, _, _ = runtime
    capturing = {"now": True}
    monkeypatch.setattr(
        experts_base, "_sglang_is_capture_mode", lambda: capture_source == "sglang" and capturing["now"]
    )
    if device_type == "xpu":
        stream = _current_xpu_stream(monkeypatch)
        hidden = _xpu_hidden_states(2, 4)
        graph = "an XPU graph"
    else:
        for module in (sft_base, experts_base):
            monkeypatch.setattr(module, "_xpu_native_bridge_available", lambda: True)
        stream = 0x1234
        hidden = SimpleNamespace(device=torch.device("cuda"), shape=(2, 4))
        graph = "a cuda graph"
    if capture_source == "torch":
        mod = getattr(torch, device_type)
        monkeypatch.setattr(mod, "is_current_stream_capturing", lambda: capturing["now"], raising=False)
    submitted = []
    wrapper.submit_forward = lambda hidden, *args, **kwargs: submitted.append(hidden.shape[0])
    ids, weights = torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2)

    with pytest.raises(RuntimeError, match=f"SFT inference forward cannot be recorded into {graph}"):
        BaseSFTMoEWrapper.submit_forward_inference(wrapper, hidden, ids, weights, stream)
    assert submitted == [] and not getattr(wrapper, "_pending_inference_fallback", False)

    capturing["now"] = False
    BaseSFTMoEWrapper.submit_forward_inference(wrapper, hidden, ids, weights, stream)
    assert submitted == [2] and wrapper._pending_inference_fallback is True


def test_xpu_fallback_rejects_a_stream_that_is_not_current(runtime, monkeypatch):
    """The fallback copies on the current stream, so another caller stream would race those copies."""
    wrapper, _, _, _ = runtime
    current = _current_xpu_stream(monkeypatch)
    other = current + 0x40
    submitted, hidden = _use_synchronous_fallback(wrapper, "xpu")
    ids, weights = torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2)
    batch = hidden(2)

    with pytest.raises(ValueError, match="current stream"):
        BaseSFTMoEWrapper.submit_forward_inference(wrapper, batch, ids, weights, other)
    assert submitted == [] and not getattr(wrapper, "_pending_inference_fallback", False)

    BaseSFTMoEWrapper.submit_forward_inference(wrapper, batch, ids, weights, current)
    with pytest.raises(ValueError, match="current stream"):
        BaseSFTMoEWrapper.sync_forward_inference(wrapper, other)
    # The rejected sync left the forward pending, so the right stream can still collect it.
    assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, current) is batch


@pytest.mark.xpu
@pytest.mark.skipif(not _has_xpu(), reason="needs an Intel XPU")
def test_xpu_fallback_runs_its_copies_on_the_given_stream(runtime):
    """A torch.xpu.Stream is entered for the fallback's copies at both ends, then left again."""
    wrapper, _, _, _ = runtime
    submitted, hidden = _use_synchronous_fallback(wrapper, "xpu")
    side = torch.xpu.Stream()
    seen = []

    def on_current_stream(fn):
        def wrapped(*args, **kwargs):
            seen.append(torch.xpu.current_stream().sycl_queue)
            return fn(*args, **kwargs)

        return wrapped

    wrapper.submit_forward = on_current_stream(wrapper.submit_forward)
    wrapper.sync_forward = on_current_stream(wrapper.sync_forward)
    batch = hidden(2)

    BaseSFTMoEWrapper.submit_forward_inference(
        wrapper, batch, torch.zeros(2, 2, dtype=torch.int64), torch.ones(2, 2), side
    )
    assert BaseSFTMoEWrapper.sync_forward_inference(wrapper, side) is batch
    assert submitted == [("forward", 2)]
    assert seen == [side.sycl_queue, side.sycl_queue]
    assert torch.xpu.current_stream().sycl_queue != side.sycl_queue
