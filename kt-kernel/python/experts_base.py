# Base classes for MoE CPU inference operations
# SPDX-License-Identifier: Apache-2.0

"""
Base infrastructure for CPU-based MoE inference.

This module contains base classes and utilities shared across all backend implementations.
"""

from __future__ import annotations

import torch
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple
from abc import ABC, abstractmethod
import ctypes
import logging
import os

from kt_kernel import kt_kernel_ext
from kt_kernel.accel import _is_capturing_on, check_stream_bridge, current_stream_handle

logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# NPU stream-callback bypass.
#
# On Ascend NPU, `CPUInfer::submit_with_cuda_stream` calls `aclrtLaunchCallback`,
# which inserts the function into a per-stream **callback report queue**. ACL
# requires a dedicated subscriber thread (registered via `aclrtSubscribeReport`
# and continuously running `aclrtProcessReport`) to dispatch those callbacks.
#
# Without such a subscriber, queued callbacks **silently never fire**, so the
# CPU forward task never runs and `output_cpu` stays all-zero.
# `sync_with_cuda_stream` likewise schedules its sync_ via the same callback
# queue and silently completes without actually syncing anything.
#
# kt-kernel therefore starts the subscriber itself (see
# `cpu_backend/ascend_callback_worker.cpp`, entered via
# ``init_ascend_callback_worker``); ``subscribe_ascend_stream`` registers each
# stream with it, after which ``submit_with_cuda_stream`` callbacks are
# dispatched and CPU/NPU overlap works.  Set ``KT_FORCE_SYNC_SUBMIT=1`` to fall
# back to the synchronous submit/sync path for debugging.
# -----------------------------------------------------------------------------


# Memoized result of the C++ worker probe. None = not probed yet.
_ascend_worker_degraded: Optional[bool] = None


def _ascend_callback_worker_running() -> Optional[bool]:
    """Probe the C++ callback worker; None when the build predates the probe."""
    probe = getattr(kt_kernel_ext, "is_ascend_callback_worker_running", None)
    if probe is None:
        return None
    try:
        return bool(probe())
    except Exception:
        return None


def _ascend_callback_worker_degraded() -> bool:
    """True iff the ACL callback worker is known NOT to be dispatching reports.

    Probed once and memoized: the worker's state only changes at start-up and at
    interpreter shutdown, and this sits on the per-layer forward path. Builds
    without the probe are treated as healthy (backwards compatible).
    """
    global _ascend_worker_degraded
    if _ascend_worker_degraded is None:
        _ascend_worker_degraded = _ascend_callback_worker_running() is False
    return _ascend_worker_degraded


def _should_bypass_stream_callback(device: torch.device) -> bool:
    """Return True iff we must use the synchronous submit/sync path."""
    if os.environ.get("KT_FORCE_SYNC_SUBMIT", "") == "1":
        return True
    if device.type == "npu" and not _uses_external_npu_report_subscriber():
        # Without a dispatcher thread, aclrtLaunchCallback tasks never fire and
        # submit_with_cuda_stream would hang forever. Degrade to sync instead.
        if _ascend_callback_worker_degraded():
            return True
    if device.type == "xpu" and not _xpu_native_bridge_available():
        # No SYCL/Level Zero bridge in this build: submit_with_cuda_stream cannot
        # take a sycl::queue (a CUDA build would misread it as a cudaStream_t).
        _warn_xpu_sync_fallback_once()
        return True
    if device.type != "xpu" and _xpu_native_bridge_available():
        # Mirror case: an XPU-built extension would reinterpret a cudaStream_t / aclrtStream as a
        # sycl::queue*. Only reachable from a mismatched install, but the cost of the guard is nil.
        return True
    return False


def _uses_external_npu_report_subscriber() -> bool:
    return os.environ.get("KT_EXTERNAL_NPU_REPORT_SUBSCRIBER", "") == "1"


def _ensure_ascend_callback_worker() -> None:
    """Start kt-kernel ACL callback worker (idempotent)."""
    if _uses_external_npu_report_subscriber():
        return
    if not hasattr(kt_kernel_ext, "init_ascend_callback_worker"):
        return
    if getattr(_ensure_ascend_callback_worker, "_done", False):
        return
    kt_kernel_ext.init_ascend_callback_worker()
    _ensure_ascend_callback_worker._done = True  # type: ignore[attr-defined]

    global _ascend_worker_degraded
    _ascend_worker_degraded = _ascend_callback_worker_running() is False
    if _ascend_worker_degraded:
        logger.warning(
            "kt-kernel ACL callback worker failed to start (no ACL context?); "
            "falling back to the synchronous CPU-MoE submit/sync path."
        )
    if hasattr(kt_kernel_ext, "shutdown_ascend_callback_worker"):
        import atexit

        atexit.register(kt_kernel_ext.shutdown_ascend_callback_worker)


# -----------------------------------------------------------------------------
# Intel XPU stream bridge.
#
# When the extension is built with ``CPUINFER_USE_XPU=1`` (``gpu_backend == "xpu"``),
# ``submit_with_cuda_stream`` / ``sync_with_cuda_stream`` take a ``sycl::queue*``
# -- ``torch.xpu.Stream.sycl_queue`` -- and ``cpu_backend/xpu_stream_bridge.cpp``
# gives them ``cudaLaunchHostFunc`` semantics on top of SYCL / Level Zero (mode
# knob ``KT_XPU_BRIDGE``, see that file). xpu then follows the CUDA code path in
# this module unchanged: async submit, stream-ordered sync.
#
# Any other build (CPU-only, or a CUDA/ROCm/... extension loaded next to torch
# xpu) has no way to enqueue host callbacks on a sycl::queue -- a CUDA build would
# even reinterpret the handle as a cudaStream_t -- so xpu degrades to the
# synchronous submit/sync path (``_wait_device`` + ``submit`` + ``sync``), like
# ``KT_FORCE_SYNC_SUBMIT=1`` does, and warns once to rebuild with
# ``CPUINFER_USE_XPU=1``.
# -----------------------------------------------------------------------------


# Memoized result of the extension probe. None = not probed yet.
_xpu_native_bridge: Optional[bool] = None
_xpu_sync_fallback_warned: bool = False


def _xpu_native_bridge_available() -> bool:
    """True iff the loaded extension can bridge CPU-MoE tasks onto a sycl::queue.

    Probed once and memoized: the answer is fixed for the lifetime of the
    extension module and this sits on the per-layer forward path.
    """
    global _xpu_native_bridge
    if _xpu_native_bridge is None:
        _xpu_native_bridge = getattr(kt_kernel_ext, "gpu_backend", None) == "xpu" and hasattr(
            kt_kernel_ext.CPUInfer, "submit_with_cuda_stream"
        )
    return _xpu_native_bridge


def _warn_xpu_sync_fallback_once() -> None:
    """Say once why xpu is running the synchronous submit/sync path."""
    global _xpu_sync_fallback_warned
    if _xpu_sync_fallback_warned:
        return
    _xpu_sync_fallback_warned = True
    logger.warning(
        "kt-kernel extension has no Intel XPU stream bridge (gpu_backend=%r); CPU-MoE on xpu "
        "falls back to the synchronous submit/sync path (no CPU/GPU overlap). Rebuild with "
        "CPUINFER_USE_XPU=1 to enable the async stream-callback path.",
        getattr(kt_kernel_ext, "gpu_backend", None),
    )


def _sglang_is_capture_mode() -> bool:
    """True when sglang is inside ``model_capture_mode()`` (graph capture).

    kt-kernel must remain importable standalone, so the sglang dependency is
    optional and any failure is treated as "not capturing".
    """
    try:
        from sglang.srt.model_executor.runner import get_is_capture_mode

        return bool(get_is_capture_mode())
    except Exception:
        return False


def _wait_device(device: torch.device) -> None:
    """Block until pending async copies on `device`'s current stream finish.

    NOTE on graph capture: torch.{cuda,npu}.synchronize() raises during cuda /
    NPU graph capture (NPU returns ERR 107027 "stream is captured"); xpu is
    treated the same way. Skip sync while capturing; graph MoE uses
    ``_launch_host_func`` + pinned buffers (see ``kt_ep_wrapper``). The capture
    query is asked of ``device``, not of the selected device (``_is_capturing_on``).
    """
    if device.type == "npu":
        try:
            if _is_capturing_on(torch.npu, device):
                return
        except Exception:
            pass
        # Defensive fallback: torch.npu.is_current_stream_capturing() reliability
        # during torch_npu graph capture is unconfirmed; if it returns False (or
        # raises) while capturing, the synchronize() below would attempt a
        # stream sync on a captured stream and crash (107027/107030). Mirror the
        # capture detection used by kt_ep_wrapper._npu_use_graph_host_callback by
        # also consulting sglang's global capture flag, which model_capture_mode()
        # sets reliably around the whole capture loop.
        if _sglang_is_capture_mode():
            return
        torch.npu.synchronize(device)
    elif device.type == "cuda":
        try:
            if _is_capturing_on(torch.cuda, device):
                return
        except Exception:
            pass
        if _sglang_is_capture_mode():
            return
        torch.cuda.synchronize(device)
    elif device.type == "xpu":
        if _xpu_is_capturing(device):
            return
        torch.xpu.synchronize(device)
        # A CPU task that failed on the stream bridge cannot fail the stream, so the synchronisation
        # returns normally; its error comes out here, before the CPU reads what the stream produced.
        check_stream_bridge()


def _xpu_is_capturing(device: torch.device) -> bool:
    """True while ``device``'s current xpu stream, or sglang's capture loop, records a graph.

    ``device`` matters: torch only reports on the currently selected device, and the input may sit
    on another one (see ``accel._is_capturing_on``).
    """
    try:
        if _is_capturing_on(torch.xpu, device):
            return True
    except Exception:
        pass
    return _sglang_is_capture_mode()


def _device_is_capturing(device: torch.device) -> bool:
    """True while ``device``'s current stream (cuda, npu), or sglang's capture loop, records a graph."""
    mod = getattr(torch, device.type, None)
    try:
        if mod is not None and _is_capturing_on(mod, device):
            return True
    except Exception:
        pass
    return _sglang_is_capture_mode()


def _xpu_sync_path(device: torch.device) -> bool:
    """True iff a synchronous submit/sync path for ``device`` is one the XPU support added: xpu inputs, and inputs on
    another accelerator given to an XPU-built extension (see ``_should_bypass_stream_callback``). The synchronous paths
    CUDA and NPU had before (``KT_FORCE_SYNC_SUBMIT=1``, a degraded Ascend worker) are not."""
    return device.type == "xpu" or (device.type != "cpu" and _xpu_native_bridge_available())


def _sync_path_capture_graph(device: torch.device) -> Optional[str]:
    """The graph such a synchronous path for ``device`` would be recorded into now, or None.

    It asks about the current stream, so call it inside ``_fallback_stream_scope``: the stream the caller passes is
    the one that may be recording.
    """
    if not _xpu_sync_path(device):
        return None
    if device.type == "xpu":
        return "an XPU graph" if _xpu_is_capturing(device) else None
    return f"a {device.type} graph" if _device_is_capturing(device) else None


def _reject_sync_path_under_capture(device: torch.device) -> None:
    """Raise if the synchronous submit/sync path is about to be recorded into a graph.

    That path submits the CPU task from this host thread once ``_wait_device`` has seen the input
    copies finish. During capture the copies are only recorded and ``_wait_device`` returns at once,
    so the task would read inputs that have not been copied yet, and graph replays would never
    submit it again. Checked for xpu inputs, and for inputs on another accelerator given to an
    XPU-built extension (which must take this path, see ``_should_bypass_stream_callback``). The
    synchronous paths CUDA and NPU had before (``KT_FORCE_SYNC_SUBMIT=1``, a degraded Ascend
    worker) are left as they are. It asks about the current stream, so call it inside
    ``_fallback_stream_scope``: the stream the caller passes is the one that may be recording.
    """
    graph = _sync_path_capture_graph(device)
    if graph is None:
        return
    if device.type == "xpu":
        reason = "the extension has no XPU stream bridge or KT_FORCE_SYNC_SUBMIT=1"
    else:
        reason = f"an XPU-built extension is given {device.type} inputs"
    raise RuntimeError(
        f"kt-kernel: the synchronous CPU-MoE path cannot be recorded into {graph}. It submits "
        "the CPU task from the host at capture time, before the recorded input copies have run, "
        "and graph replays would not submit it again. Run this layer outside graph capture. This "
        f"path is taken when {reason}."
    )


# Reusable: entering it does nothing. Spares the bridge path a nullcontext() per call.
_NO_STREAM_SCOPE = nullcontext()


def _reject_stream_of_another_device(device, stream, caller: str) -> None:
    """A Stream object must belong to the device the tensors are on. torch runs their copies on that device's
    current stream, and entering another device's stream changes only that device's, so the copies would not be
    ordered with the CPU task the stream carries. Raises before anything is staged or submitted."""
    stream_device = getattr(stream, "device", None)
    stream_index = getattr(stream_device, "index", getattr(stream, "device_index", None))
    if stream_index is None:
        return  # every torch Stream has a device; a stand-in without one has nothing to compare
    index = device.index
    if index is None:
        index = getattr(torch, device.type).current_device()
    if stream_index != index:
        raise ValueError(
            f"kt_kernel: {caller}() was given a stream of {device.type}:{stream_index}, but the tensors are on "
            f"{device.type}:{index}. kt-kernel stages its copies on the tensors' device; pass one of its streams."
        )


def _xpu_stream_scope(device: torch.device, stream, caller: str):
    """``(context, handle)`` for running on the xpu stream a caller named.

    A ``torch.xpu.Stream`` of the tensors' device is entered and its queue handle returned. A raw ``sycl_queue``
    handle (or ``None``) must be the current stream's, and any other is rejected rather than raced: torch.xpu has
    no ``ExternalStream``, and ``get_stream_from_external()`` registers a new stream on every call.
    Raises before anything is staged. On the bridge path this runs twice per layer, so the raw-handle
    case costs well under a microsecond (see ``accel.current_stream_handle``).
    """
    if type(stream) is int:  # the usual case, checked first: SGLang passes the current queue's handle
        current = current_stream_handle(device)
        if stream == current:
            return _NO_STREAM_SCOPE, current
    else:
        stream_cls = getattr(getattr(torch, "xpu", None), "Stream", None)
        if stream_cls is not None and isinstance(stream, stream_cls):
            _reject_stream_of_another_device(device, stream, caller)
            return torch.xpu.stream(stream), int(stream.sycl_queue)
        current = current_stream_handle(device)
        if stream is None or int(stream) == current:
            return _NO_STREAM_SCOPE, current
    raise ValueError(
        f"kt_kernel: {caller}() was given xpu stream handle {int(stream):#x}, but the current stream of "
        f"{device} is {current:#x}. kt-kernel stages its copies on the current stream, and a raw queue "
        "handle cannot be made current; pass a torch.xpu.Stream (torch.xpu.get_stream_from_external() wraps "
        "a raw queue), or call it inside torch.xpu.stream(...)."
    )


def _xpu_queue_handle(device: torch.device, stream, caller: str) -> int:
    """Queue handle for a bridge call that stages nothing, so any queue of the tensors' device will do: a
    ``torch.xpu.Stream``'s own, a raw handle as it is, ``None`` the current stream's."""
    if type(stream) is int:
        return stream
    if stream is None:
        return current_stream_handle(device)
    stream_cls = getattr(getattr(torch, "xpu", None), "Stream", None)
    if stream_cls is not None and isinstance(stream, stream_cls):
        _reject_stream_of_another_device(device, stream, caller)
        return int(stream.sycl_queue)
    return int(stream)


def _stream_for_handle(mod, device: torch.device, handle: int):
    """The ``Stream`` of `mod` (``torch.cuda``, say) that a raw stream handle names.

    Handle 0 is the device's default stream. It must not go through ``ExternalStream``: torch takes a null
    pointer there as "no external stream" and hands out a stream from its pool instead, so the copies would
    run on neither the caller's stream nor the default one.
    """
    if handle == 0 and getattr(mod, "default_stream", None) is not None:
        return mod.default_stream(device)
    return mod.ExternalStream(handle, device=device)


def _foreign_stream_scope(device: torch.device, stream, caller: str):
    """Stream scope for another accelerator's stream given to an XPU-built extension (npu, say).

    Like cuda below: a ``Stream`` of the device's torch module is entered, a raw handle through its
    ``ExternalStream`` where it has one (0 as its default stream); without that, a handle must be the
    current stream's.
    """
    mod = getattr(torch, device.type, None)
    stream_cls = getattr(mod, "Stream", None)
    if stream_cls is not None and isinstance(stream, stream_cls):
        _reject_stream_of_another_device(device, stream, caller)
        return mod.stream(stream)
    external = getattr(mod, "ExternalStream", None)
    if external is not None:
        return mod.stream(_stream_for_handle(mod, device, int(stream)))
    current = current_stream_handle(device)  # ValueError for a device type without a stream handle
    if int(stream) == current:
        return nullcontext()
    raise ValueError(
        f"kt_kernel: {caller}() was given {device.type} stream handle {int(stream):#x}, but the current "
        f"stream of {device} is {current:#x}. The synchronous path stages its copies on the current stream; "
        f"pass the torch.{device.type}.Stream itself, or call it inside torch.{device.type}.stream(...)."
    )


def _fallback_stream_scope(device: torch.device, stream, caller: str):
    """Stream scope for the copies of the synchronous submit/sync fallback.

    The fallback stages its input copies and its output copy on the current stream, but the caller
    names the stream its producer and consumer run on. If the two differ, those copies race the
    caller's work, and the device synchronisation after the input copies cannot repair a copy that
    ran before its producer. So the named stream is made current for them:

    * ``cuda``: a ``torch.cuda.Stream`` of the tensors' device is entered, a raw ``cudaStream_t`` through
      ``torch.cuda.ExternalStream`` (a no-op when it already is the current stream), and handle 0 as
      ``torch.cuda.default_stream(device)``.
    * ``xpu``: see ``_xpu_stream_scope``; a handle that is not the current stream's is rejected.
    * another accelerator given to an XPU-built extension (``_foreign_stream_scope``): as for cuda,
      through that device's torch module.

    ``stream=None`` keeps the current stream, and so do the synchronous paths an NPU build has of
    its own (``KT_FORCE_SYNC_SUBMIT=1``, a degraded Ascend worker). Raises before anything is staged.
    """
    if stream is None:
        return nullcontext()
    if device.type == "cuda":
        if isinstance(stream, torch.cuda.Stream):
            _reject_stream_of_another_device(device, stream, caller)
            return torch.cuda.stream(stream)
        return torch.cuda.stream(_stream_for_handle(torch.cuda, device, int(stream)))
    if device.type == "xpu":
        return _xpu_stream_scope(device, stream, caller)[0]
    if device.type != "cpu" and _xpu_native_bridge_available():
        return _foreign_stream_scope(device, stream, caller)
    return nullcontext()


def generate_gpu_experts_masks(
    activation_freq: torch.Tensor,
    num_gpu_experts: int,
) -> torch.Tensor:
    """
    Generate GPU experts masks based on activation frequency.

    Selects the top `num_gpu_experts` experts with highest activation frequency
    across all layers to be placed on GPU.

    Args:
        activation_freq: Activation frequency table of shape (num_layers, num_experts).
                         Higher values indicate more frequently activated experts.
        num_gpu_experts: Total number of experts to place on GPU across all layers.

    Returns:
        gpu_experts_masks: Boolean mask of shape (num_layers, num_experts) on CPU.
                           True means the expert should be on GPU.

    Example:
        >>> activation_freq = torch.tensor([
        ...     [0.1, 0.5, 0.3, 0.8],  # layer 0
        ...     [0.2, 0.4, 0.9, 0.1],  # layer 1
        ... ])
        >>> masks = generate_gpu_experts_masks(activation_freq, num_gpu_experts=3)
        >>> # Top 3: layer0-expert3 (0.8), layer1-expert2 (0.9), layer0-expert1 (0.5)
        >>> masks
        tensor([[False,  True, False,  True],
                [False, False,  True, False]])
    """
    num_layers, num_experts_per_layer = activation_freq.shape
    total_experts = num_layers * num_experts_per_layer

    # Clamp num_gpu_experts to valid range
    num_gpu_experts = min(num_gpu_experts, total_experts)
    num_gpu_experts = max(num_gpu_experts, 0)

    if num_gpu_experts == 0:
        return torch.zeros(num_layers, num_experts_per_layer, dtype=torch.bool, device="cpu")

    # Flatten and find top-k indices
    flat_freq = activation_freq.view(-1).to(device="cpu")
    _, top_indices = torch.topk(flat_freq, k=num_gpu_experts, largest=True, sorted=False)

    # Create mask
    gpu_experts_masks = torch.zeros(total_experts, dtype=torch.bool, device="cpu")
    gpu_experts_masks[top_indices] = True

    # Reshape to (num_layers, num_experts)
    gpu_experts_masks = gpu_experts_masks.view(num_layers, num_experts_per_layer)

    return gpu_experts_masks


class KExpertsCPUBuffer:
    """
    CPU buffer management for expert computation.

    Manages pinned memory buffers for efficient GPU-CPU data transfer.
    """

    capture_bs: List = list()
    capture_buffers: Dict = dict()  # keyed by (batch size, device); the devices share the CPU tensors
    temp_bs: int = 0
    temp_device: Optional[torch.device] = None
    temp_buffer: tuple = tuple()
    # Each device's latest new set, as (batch size, set), as temp_buffer was for all of them. Per device, so that a
    # forward on another device, of any size, never frees a set whose own forward is still in flight. temp_* only
    # remember the last hit.
    _temp_buffers: Dict = dict()
    buffer_depth: int = 2
    # Native tasks/captured host callbacks store raw pointers to these CPU-only
    # scalars. Unlike DMA buffers, they are not covered by the pinned allocator's
    # stream events. Keep one immutable set per shape for the process lifetime;
    # replacing temp_buffer must never invalidate a queued task's qlen pointer.
    _qlen_cache: Dict[Tuple[int, int], List[torch.Tensor]] = {}

    @classmethod
    def get_buffer(cls, hidden_states: torch.Tensor, num_experts_per_tok):
        hidden_size = hidden_states.shape[-1]
        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        # The CPU tensors are cached per batch size and shared by every device: a layer's deferred experts write
        # output_cpu[next_slot], and the next layer adds its own experts to it wherever it runs. output_gpu belongs
        # to one device, so each device gets its own. Otherwise a forward of the same size on another device would
        # get its output on the wrong device, copied on a queue its drain does not order.
        cached = cls.capture_buffers.get((batch_size, device))
        if cached is not None:
            return cached
        if batch_size == cls.temp_bs and device == cls.temp_device:
            return cls.temp_buffer
        latest = cls._temp_buffers.get(device)
        if latest is not None and latest[0] == batch_size:
            cur_buffer = latest[1]
        else:
            same_size = [buf for bs, buf in cls._temp_buffers.values() if bs == batch_size]
            same_size += [buf for (bs, _), buf in cls.capture_buffers.items() if bs == batch_size]
            if same_size:
                cpu_tensors = same_size[0][:-1]
            else:
                cpu_tensors = cls._alloc_cpu_tensors(batch_size, hidden_size, num_experts_per_tok)
            output_gpu = [
                torch.zeros((batch_size, hidden_size), device=hidden_states.device, dtype=hidden_states.dtype)
                for _ in range(cls.buffer_depth)
            ]
            cur_buffer = (*cpu_tensors, output_gpu)
            if batch_size in cls.capture_bs:
                cls.capture_buffers[(batch_size, device)] = cur_buffer
            cls._temp_buffers[device] = (batch_size, cur_buffer)
        cls.temp_bs = batch_size
        cls.temp_device = device
        cls.temp_buffer = cur_buffer
        return cur_buffer

    @classmethod
    def set_capture_batch_sizes(cls, capture_bs: List[int]):
        """Register the batch sizes a graph may capture, and retain the sets already warmed for them.

        get_buffer() retains a set in capture_buffers only when it allocates one for a registered size. A set
        warmed before its size was registered stays the one get_buffer() returns for it (the temp_* fast hit, or
        the device's latest set), so it is the one a capture records into; a forward of another size would then
        replace it and free the tensors the graph points into. So it is retained here, at no cost per forward.
        temp_buffer is always the latest set of temp_device, so _temp_buffers covers it.
        """
        cls.capture_bs = capture_bs
        for device, (batch_size, buf) in cls._temp_buffers.items():
            if batch_size in capture_bs:
                cls.capture_buffers.setdefault((batch_size, device), buf)

    @classmethod
    def _alloc_cpu_tensors(cls, batch_size, hidden_size, num_experts_per_tok):
        pin_memory = True
        input_tensor_cpu = [
            torch.zeros((batch_size, hidden_size), device="cpu", pin_memory=pin_memory, dtype=torch.bfloat16)
            for _ in range(cls.buffer_depth)
        ]
        immediate_experts_ids_cpu = [
            torch.zeros((batch_size, num_experts_per_tok), device="cpu", dtype=torch.long, pin_memory=pin_memory)
            for _ in range(cls.buffer_depth)
        ]
        deferred_experts_ids_cpu = [
            torch.full((batch_size, num_experts_per_tok), -1, device="cpu", dtype=torch.long, pin_memory=pin_memory)
            for _ in range(cls.buffer_depth)
        ]
        weights_cpu = [
            torch.zeros((batch_size, num_experts_per_tok), device="cpu", dtype=torch.float32, pin_memory=pin_memory)
            for _ in range(cls.buffer_depth)
        ]
        output_cpu = [
            torch.zeros((batch_size, hidden_size), device="cpu", pin_memory=pin_memory, dtype=torch.bfloat16)
            for _ in range(cls.buffer_depth)
        ]
        qlen_key = (batch_size, cls.buffer_depth)
        if qlen_key not in cls._qlen_cache:
            cls._qlen_cache[qlen_key] = [
                torch.full((1,), batch_size, device="cpu", dtype=torch.int32, pin_memory=pin_memory)
                for _ in range(cls.buffer_depth)
            ]
        # These lengths describe allocated shapes, not mutable request metadata.
        bsz_tensor_cpu = cls._qlen_cache[qlen_key]
        return (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
        )


class _MoEBase:
    """
    Shared base class for inference and SFT MoE wrappers.

    Provides:
    - CPUInfer singleton management
    - Basic configuration validation

    This class is shared between BaseMoEWrapper (inference) and BaseSFTMoEWrapper (SFT).
    """

    _cpu_infer_instance = None

    @classmethod
    def _get_cpu_infer(
        cls,
        cpuinfer_threads: int,
        threadpool_count: int,
        numa_nodes=None,
    ):
        """
        Get or create the CPUInfer singleton instance.

        Args:
            cpuinfer_threads: Total number of CPU inference threads
            threadpool_count: Number of NUMA subpools (TP count)
            numa_nodes: Explicit list of NUMA node IDs. If None, defaults to sequential.

        Returns:
            CPUInfer singleton instance
        """
        if cls._cpu_infer_instance is None:
            try:
                if torch.npu.is_available():  # type: ignore[attr-defined]
                    _ensure_ascend_callback_worker()
            except Exception:
                pass
            # The XPU stream bridge's atexit shutdown is registered by kt_kernel/__init__.py on import.
            worker_config = kt_kernel_ext.WorkerPoolConfig()

            if numa_nodes is not None:
                if len(numa_nodes) != threadpool_count:
                    raise ValueError(
                        f"numa_nodes length ({len(numa_nodes)}) must match " f"threadpool_count ({threadpool_count})"
                    )
                subpool_numa_map = list(numa_nodes)
            else:
                subpool_numa_map = list(range(threadpool_count))
            subpool_thread_count = [
                cpuinfer_threads // threadpool_count + (1 if i < cpuinfer_threads % threadpool_count else 0)
                for i in range(threadpool_count)
            ]

            worker_config.subpool_count = threadpool_count
            worker_config.subpool_numa_map = subpool_numa_map
            worker_config.subpool_thread_count = subpool_thread_count
            cls._cpu_infer_instance = kt_kernel_ext.CPUInfer(worker_config)

        return cls._cpu_infer_instance

    @staticmethod
    def _validate_base_config(
        num_experts: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_experts_per_tok: int,
    ) -> None:
        """
        Validate basic configuration parameters.

        Raises:
            ValueError: If parameters are invalid
        """
        if num_experts <= 0:
            raise ValueError(f"num_experts must be positive, got {num_experts}")
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if moe_intermediate_size <= 0:
            raise ValueError(f"moe_intermediate_size must be positive, got {moe_intermediate_size}")
        if num_experts_per_tok <= 0:
            raise ValueError(f"num_experts_per_tok must be positive, got {num_experts_per_tok}")
        if num_experts_per_tok > num_experts:
            raise ValueError(
                f"num_experts_per_tok ({num_experts_per_tok}) cannot exceed " f"num_experts ({num_experts})"
            )


def _cuda_stream_key(cuda_stream):
    return getattr(cuda_stream, "cuda_stream", cuda_stream)


def _is_cuda_graph_capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


class _MoEForwardBufferView:
    """Retains the pinned staging buffers used by an asynchronous CPUInfer task."""

    __slots__ = (
        "input_tensor_cpu",
        "immediate_experts_ids_cpu",
        "deferred_experts_ids_cpu",
        "weights_cpu",
        "output_cpu",
        "bsz_tensor_cpu",
        "output_gpu",
    )

    def __init__(self, buffers):
        (
            self.input_tensor_cpu,
            self.immediate_experts_ids_cpu,
            self.deferred_experts_ids_cpu,
            self.weights_cpu,
            self.output_cpu,
            self.bsz_tensor_cpu,
            self.output_gpu,
        ) = buffers


class _MoEInferenceInFlight:
    """A submitted task's retained buffer view and optional completion event."""

    __slots__ = ("event", "view", "stream_key", "cpu_infer", "device_type")

    def __init__(self, view: _MoEForwardBufferView, stream_key, cpu_infer, device_type):
        self.event: Optional[object] = None
        self.view = view
        self.stream_key = stream_key
        self.cpu_infer = cpu_infer
        self.device_type = device_type


class BaseMoEWrapper(_MoEBase, ABC):
    """
    Base class for MoE CPU inference operations.
    Provides common functionality for all backend implementations.
    """

    _layer_has_pending_deferred: Dict[int, bool] = {}
    _inference_inflight: List[_MoEInferenceInFlight] = []

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        num_experts_per_tok: int,
        hidden_size: int,
        moe_intermediate_size: int,
        gpu_experts_mask: Optional[torch.Tensor],
        cpuinfer_threads: int,
        threadpool_count: int,
        weight_path: str,
        chunked_prefill_size: int,
        cpu_save: bool = False,
        max_deferred_experts_per_token: Optional[int] = None,
        method: str = "AMXINT4",
        numa_nodes: Optional[List[int]] = None,
        swiglu_limit: float = 0.0,
    ):
        """
        Initialize base MoE Wrapper.

        Args:
            layer_idx: Layer index
            num_experts: Total number of experts
            num_experts_per_tok: Number of experts per token (top-k)
            hidden_size: Hidden dimension size
            moe_intermediate_size: MoE intermediate size
            gpu_experts_mask: Boolean mask indicating which experts are on GPU.
                              Shape: [num_experts], dtype: torch.bool.
                              mask[i] = True means expert i is on GPU.
                              If None, all experts are on CPU.
            cpuinfer_threads: Number of CPU inference threads
            threadpool_count: Number of NUMA subpools
            weight_path: Path to weights
            chunked_prefill_size: Maximum prefill chunk size
            cpu_save: Whether to save weights to CPU memory
            max_deferred_experts_per_token: Number of experts per token to defer on this layer. Defaults to 0 (no defer).
            method: Backend method string
            numa_nodes: Explicit list of NUMA node IDs for subpool mapping.
                        If None, defaults to [0, 1, ..., threadpool_count-1].
        """
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size

        # Process gpu_experts_mask: convert to bool tensor on CPU, pinned memory for async copy
        # This mask is shared between C and Python (C uses uint8_t*), both can read/write it
        if gpu_experts_mask is None:
            # No GPU experts - all experts on CPU
            self.gpu_experts_mask = torch.zeros(num_experts, dtype=torch.bool, device="cpu", pin_memory=True)
        else:
            # Create a new pinned tensor and copy data into it
            self.gpu_experts_mask = torch.empty(num_experts, dtype=torch.bool, device="cpu", pin_memory=True)
            self.gpu_experts_mask.copy_(gpu_experts_mask)

        self.num_gpu_experts = int(self.gpu_experts_mask.sum().item())

        # GPU copy for mask operations in forward pass (e.g., mask_cpu_expert_ids)
        # This will be lazily initialized when needed
        self._gpu_experts_mask_gpu: Optional[torch.Tensor] = None
        self.weight_path = weight_path
        self.chunked_prefill_size = chunked_prefill_size
        self.cpu_save = cpu_save
        self.max_deferred_experts_per_token = (
            int(max_deferred_experts_per_token) if max_deferred_experts_per_token is not None else 0
        )

        BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = False
        self.method = method
        # V4-Flash 2604B SwiGLU clamp limit; 0.0 = disabled. NativeMoEWrapper
        # (MXFP4 path) reads this in load_weights() and writes it into
        # MOEConfig.swiglu_limit. Other backends ignore it (C++ act_fn skips
        # the clamp branch when limit==0). Origin: kt-sglang 耦合.
        self.swiglu_limit = float(swiglu_limit)

        # Initialize CPU inference engine (singleton via shared base class)
        self.cpu_infer = self._get_cpu_infer(cpuinfer_threads, threadpool_count, numa_nodes=numa_nodes)

        # Backend-specific initialization happens in subclasses
        self.moe = None

    @abstractmethod
    def load_weights_from_tensors(
        self,
        gate_proj: torch.Tensor,
        up_proj: torch.Tensor,
        down_proj: torch.Tensor,
        physical_to_logical_map_cpu: torch.Tensor,
    ):
        """
        Load and quantize weights from BF16/FP16 tensors (online quantization).

        Args:
            gate_proj: Gate projection weights [num_experts, intermediate_size, hidden_size]
            up_proj: Up projection weights [num_experts, intermediate_size, hidden_size]
            down_proj: Down projection weights [num_experts, hidden_size, intermediate_size]
            physical_to_logical_map_cpu: Mapping from physical to logical expert IDs
        """
        pass

    @abstractmethod
    def load_weights(self, physical_to_logical_map_cpu: torch.Tensor):
        """
        Load weights for this layer and initialize the MoE module.

        Args:
            physical_to_logical_map_cpu: Mapping from physical to logical expert IDs
        """
        pass

    def select_deferred_experts(
        self,
        expert_ids: torch.Tensor,
        expert_scores: torch.Tensor,
        protected_k: int,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        batch, topk = expert_ids.shape
        device = expert_ids.device

        protected_k = max(0, min(int(protected_k), topk))
        if protected_k == 0:
            deferred_ids = expert_ids.clone()
            immediate_ids = torch.full_like(expert_ids, -1)
            return immediate_ids, deferred_ids

        topk_result = torch.topk(expert_scores, k=protected_k, dim=-1, largest=True, sorted=False)
        protected_indices = topk_result.indices
        protected_ids = torch.gather(expert_ids, -1, protected_indices)

        protected_flag = torch.zeros((self.num_experts,), dtype=torch.int32, device=device)
        protected_flag.scatter_(0, protected_ids.reshape(-1), 1)

        protected_mask_flat = torch.gather(protected_flag, 0, expert_ids.reshape(-1)).ne(0)
        protected_mask = protected_mask_flat.view(batch, topk)

        immediate_ids = expert_ids.clone().masked_fill(~protected_mask, -1)
        deferred_ids = expert_ids.clone().masked_fill(protected_mask, -1)

        return immediate_ids, deferred_ids

    def _check_qlen_fits_cpp_buffers(self, hidden_states: torch.Tensor) -> None:
        """Fail loudly when qlen would overrun the C++ MoE output buffer.

        ``moe-tp.hpp`` sizes ``local_output_numa[i]`` by ``max_possible_qlen()`` =
        ``max(max_len, group_max_len)``, and both are set to ``chunked_prefill_size``
        (``utils/llamafile.py``). ``TP::forward`` then hands the *full* qlen to
        ``MOE::forward``, whose recursion only splits the internal scratch — the
        caller-supplied output pointer still advances across ``qlen * hidden_size``.
        So ``qlen > chunked_prefill_size`` writes past the allocation and corrupts the
        heap, surfacing later as an unrelated ``malloc(): unaligned tcache chunk``
        abort. Raise here instead, mirroring the SFT path (``sft/base.py``).
        """
        qlen = hidden_states.numel() // hidden_states.shape[-1]
        if qlen > self.chunked_prefill_size:
            raise ValueError(
                f"qlen ({qlen}) exceeds chunked_prefill_size ({self.chunked_prefill_size}); "
                "the C++ MoE output buffer is sized by chunked_prefill_size and would be "
                "overrun. Raise --chunked-prefill-size or reduce the prefill chunk."
            )

    def _prepare_forward_cpu_buffers(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], tuple, int, int]:
        """D2H copy into pinned CPU buffers; return deferred ids and buffer handles."""
        self._check_qlen_fits_cpp_buffers(hidden_states)
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            _output_gpu,
        ) = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)

        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        next_slot = (current_slot + 1) % KExpertsCPUBuffer.buffer_depth
        bsz_slot_tensor = bsz_tensor_cpu[current_slot]

        topk_ids_long = topk_ids.to(torch.long)
        if self.max_deferred_experts_per_token > 0:
            protected_k = self.num_experts_per_tok - self.max_deferred_experts_per_token
            immediate_ids, deferred_ids = self.select_deferred_experts(topk_ids_long, topk_weights, protected_k)
        else:
            immediate_ids = topk_ids_long
            deferred_ids = None

        input_tensor_cpu[current_slot].copy_(flat_hidden_states, non_blocking=True)
        weights_cpu[current_slot].copy_(topk_weights, non_blocking=True)
        immediate_experts_ids_cpu[current_slot].copy_(immediate_ids, non_blocking=True)
        if deferred_ids is not None:
            deferred_experts_ids_cpu[current_slot].copy_(deferred_ids, non_blocking=True)

        buffers = (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            _output_gpu,
        )
        return immediate_ids, deferred_ids, buffers, current_slot, next_slot

    def copy_inputs_to_cpu_buffers(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        """Copy MoE inputs to pinned CPU buffers (for NPU graph host callbacks)."""
        self._prepare_forward_cpu_buffers(hidden_states, topk_ids, topk_weights)

    @staticmethod
    def _prune_inference_inflight() -> None:
        inflight = BaseMoEWrapper._inference_inflight
        if not inflight or _is_cuda_graph_capturing():
            return
        BaseMoEWrapper._inference_inflight = [
            entry for entry in inflight if entry.event is None or not entry.event.query()
        ]

    def _track_inference_buffers(
        self,
        buffers: tuple,
        *,
        stream_key,
        device_type: str,
    ) -> _MoEInferenceInFlight:
        entry = _MoEInferenceInFlight(_MoEForwardBufferView(buffers), stream_key, self.cpu_infer, device_type)
        self._latest_inference_entry_id = id(entry)
        BaseMoEWrapper._inference_inflight.append(entry)
        return entry

    def _complete_inference_buffers(
        self,
        cuda_stream,
        *,
        completed_event: Optional[object] = None,
        allow_pending: int = 0,
        device_type: Optional[str] = None,
        match_stream_entries: bool = False,
    ) -> None:
        stream_key = _cuda_stream_key(cuda_stream) if completed_event is not None else None
        current_entry_id = getattr(self, "_latest_inference_entry_id", None) if allow_pending != 0 else None
        inflight = BaseMoEWrapper._inference_inflight
        current_index = (
            next((i for i, entry in enumerate(inflight) if id(entry) == current_entry_id), None)
            if current_entry_id is not None
            else None
        )
        retained: List[_MoEInferenceInFlight] = []
        for index, entry in enumerate(inflight):
            if allow_pending != 0 and (current_index is None or index >= current_index):
                retained.append(entry)
                continue
            same_queue = entry.cpu_infer is self.cpu_infer and entry.device_type == device_type
            if completed_event is not None:
                matched = same_queue and entry.event is None and entry.stream_key in (stream_key, None)
            else:
                matched = same_queue and entry.event is None and (match_stream_entries or entry.stream_key is None)
            if not matched:
                retained.append(entry)
            elif completed_event is not None:
                entry.event = completed_event
                retained.append(entry)
        BaseMoEWrapper._inference_inflight = retained

    @staticmethod
    def _drain_inference_inflight() -> None:
        BaseMoEWrapper._prune_inference_inflight()
        entries = list(BaseMoEWrapper._inference_inflight)
        if not entries:
            return
        for entry in entries:
            if entry.event is not None:
                entry.event.synchronize()
        pending_devices = {entry.device_type for entry in entries if entry.event is None}
        for device_type in pending_devices:
            try:
                mod = getattr(torch, device_type, None)
                if mod is not None and hasattr(mod, "is_available") and mod.is_available():
                    mod.synchronize()
            except Exception:
                pass
        synced_infer: set[int] = set()
        for entry in entries:
            cpu_infer = entry.cpu_infer
            if cpu_infer is None or id(cpu_infer) in synced_infer:
                continue
            synced_infer.add(id(cpu_infer))
            cpu_infer.sync(0)
        BaseMoEWrapper._inference_inflight.clear()

    def forward_on_pinned_buffers(
        self,
        hidden_states: torch.Tensor,
        cuda_stream,
    ) -> None:
        """Run CPU MoE on buffers already filled (sync or stream callback)."""
        self._prune_inference_inflight()
        self._check_qlen_fits_cpp_buffers(hidden_states)
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        buffers = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)
        (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            _output_gpu,
        ) = buffers

        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        next_slot = (current_slot + 1) % KExpertsCPUBuffer.buffer_depth
        bsz_slot_tensor = bsz_tensor_cpu[current_slot]

        bypass = _should_bypass_stream_callback(hidden_states.device)
        if bypass:
            # Asked of the caller's stream, the one that may be recording (see submit_forward).
            with _fallback_stream_scope(hidden_states.device, cuda_stream, "forward_on_pinned_buffers"):
                _reject_sync_path_under_capture(hidden_states.device)
                if _xpu_sync_path(hidden_states.device):
                    # The tasks below read the pinned inputs at once, and the copies copy_inputs_to_cpu_buffers()
                    # queued may still be running (an NPU host callback runs after them, so it does not wait).
                    _wait_device(hidden_states.device)
        elif hidden_states.device.type == "xpu":
            # Nothing is staged here, so only the queue handle matters. Resolved (and a Stream of another device
            # rejected) before either task is submitted, so a bad stream leaves no half-submitted forward.
            cuda_stream = _xpu_queue_handle(hidden_states.device, cuda_stream, "forward_on_pinned_buffers")
        if hidden_states.device.type == "xpu" and not bypass:
            # Both tasks run behind the input copies, which may not have run yet (and a graph records this decision
            # once), so the deferred IDs cannot be read here: queue the deferred task whenever deferral is on, as
            # _submit_forward() does.
            has_deferred = self.max_deferred_experts_per_token > 0
        else:
            has_deferred = (
                self.max_deferred_experts_per_token > 0 and (deferred_experts_ids_cpu[current_slot] >= 0).any().item()
            )
        stream_key = None
        if not bypass and (has_deferred or hidden_states.device.type == "xpu"):
            stream_key = _cuda_stream_key(cuda_stream)
        self._track_inference_buffers(
            buffers,
            stream_key=stream_key,
            device_type=hidden_states.device.type,
        )
        incremental = BaseMoEWrapper._layer_has_pending_deferred.get(self.layer_idx - 1, False)
        immediate_task = self.moe.forward_task(
            bsz_slot_tensor.data_ptr(),
            immediate_experts_ids_cpu[current_slot].size(-1),
            immediate_experts_ids_cpu[current_slot].data_ptr(),
            weights_cpu[current_slot].data_ptr(),
            input_tensor_cpu[current_slot].data_ptr(),
            output_cpu[current_slot].data_ptr(),
            incremental,
        )
        if bypass:
            self.cpu_infer.submit(immediate_task)
        else:
            # Correct + fast async path. ``submit_with_cuda_stream`` enqueues the
            # CPU-MoE via an ACL host callback whose firing is not host-observable
            # (NO_BLOCK) -> a later host-side drain can race ahead of it (empty
            # queue -> stale output_cpu read by the H2D; nondeterministic on heavy
            # prefill). Enqueue synchronously on this host thread instead (work is
            # guaranteed submitted; it still runs on the WorkerPool and overlaps the
            # GPU experts queued after). Keep subscribe_ascend_stream — that stream
            # registration is what keeps decode's host-callback dispatch fast; the
            # async submit itself is not required for it.
            if (
                hidden_states.device.type == "npu"
                and not _uses_external_npu_report_subscriber()
                and hasattr(kt_kernel_ext, "subscribe_ascend_stream")
            ):
                kt_kernel_ext.subscribe_ascend_stream(int(cuda_stream))
            if hidden_states.device.type == "xpu":
                # On the queue, like the deferred task: behind the caller's input copies, and recorded with them
                # into a graph, which a host-side submit would be neither.
                self.cpu_infer.submit_with_cuda_stream(cuda_stream, immediate_task)
            else:
                self.cpu_infer.submit(immediate_task)

        BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = False
        if has_deferred:
            deferred_task = self.moe.forward_task(
                bsz_slot_tensor.data_ptr(),
                deferred_experts_ids_cpu[current_slot].size(-1),
                deferred_experts_ids_cpu[current_slot].data_ptr(),
                weights_cpu[current_slot].data_ptr(),
                input_tensor_cpu[current_slot].data_ptr(),
                output_cpu[next_slot].data_ptr(),
                False,
            )
            if bypass:
                self.cpu_infer.submit(deferred_task)
            else:
                self.cpu_infer.submit_with_cuda_stream(cuda_stream, deferred_task)
            BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = True

    def run_pinned_forward_sync(
        self,
        hidden_states: torch.Tensor,
        cuda_stream,
    ) -> None:
        """Submit + sync CPU MoE on pre-filled buffers (NPU graph host callback).

        Called from ``aclrtLaunchCallback`` / ``_launch_host_func``; must not enqueue
        nested stream callbacks.
        """
        del cuda_stream  # unused — sync path only
        self._prune_inference_inflight()
        device_type = hidden_states.device.type
        self._check_qlen_fits_cpp_buffers(hidden_states)
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        buffers = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)
        (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            _output_gpu,
        ) = buffers

        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        next_slot = (current_slot + 1) % KExpertsCPUBuffer.buffer_depth
        bsz_slot_tensor = bsz_tensor_cpu[current_slot]

        self._track_inference_buffers(buffers, stream_key=None, device_type=device_type)
        incremental = BaseMoEWrapper._layer_has_pending_deferred.get(self.layer_idx - 1, False)
        immediate_task = self.moe.forward_task(
            bsz_slot_tensor.data_ptr(),
            immediate_experts_ids_cpu[current_slot].size(-1),
            immediate_experts_ids_cpu[current_slot].data_ptr(),
            weights_cpu[current_slot].data_ptr(),
            input_tensor_cpu[current_slot].data_ptr(),
            output_cpu[current_slot].data_ptr(),
            incremental,
        )
        self.cpu_infer.submit(immediate_task)
        BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = False
        has_deferred = (
            self.max_deferred_experts_per_token > 0 and (deferred_experts_ids_cpu[current_slot] >= 0).any().item()
        )
        if has_deferred:
            deferred_task = self.moe.forward_task(
                bsz_slot_tensor.data_ptr(),
                deferred_experts_ids_cpu[current_slot].size(-1),
                deferred_experts_ids_cpu[current_slot].data_ptr(),
                weights_cpu[current_slot].data_ptr(),
                input_tensor_cpu[current_slot].data_ptr(),
                output_cpu[next_slot].data_ptr(),
                False,
            )
            self.cpu_infer.submit(deferred_task)
            BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = True
        allow_pending = 1 if BaseMoEWrapper._layer_has_pending_deferred.get(self.layer_idx, False) else 0
        self.cpu_infer.sync(allow_pending)
        self._complete_inference_buffers(None, allow_pending=allow_pending, device_type=device_type)

    def launch_pinned_forward_direct_ascend(
        self,
        hidden_states: torch.Tensor,
        stream_handle: int,
        callback_owners: list,
    ) -> bool:
        """Capture a native Ascend callback and retain its owners in the graph's list.

        Call after the input copies on the capture stream. Keep ``callback_owners``
        alive until the graph is retired and any pending replay has completed.
        Returns ``False`` when the caller should use the Python callback.
        """
        launch = getattr(self.moe, "launch_ascend_graph_forward", None)
        if (
            hidden_states.device.type != "npu"
            or launch is None
            or self.max_deferred_experts_per_token > 0
            or BaseMoEWrapper._layer_has_pending_deferred.get(self.layer_idx - 1, False)
        ):
            return False
        self._check_qlen_fits_cpp_buffers(hidden_states)
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            _deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            _output_gpu,
        ) = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)

        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        bsz_slot_tensor = bsz_tensor_cpu[current_slot]
        ids_slot = immediate_experts_ids_cpu[current_slot]
        weights_slot = weights_cpu[current_slot]
        input_slot = input_tensor_cpu[current_slot]
        output_slot = output_cpu[current_slot]

        launch(
            stream_handle,
            bsz_slot_tensor.data_ptr(),
            ids_slot.size(-1),
            ids_slot.data_ptr(),
            weights_slot.data_ptr(),
            input_slot.data_ptr(),
            output_slot.data_ptr(),
            callback_owners,
            (bsz_slot_tensor, ids_slot, weights_slot, input_slot, output_slot, self),
        )
        BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = False
        return True

    def submit_forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        cuda_stream,
    ):
        """
        Submit forward inference task to CPU (non-blocking).

        Args:
            hidden_states: Input hidden states [batch_size, hidden_size]
            topk_ids: Top-k expert IDs [batch_size, num_experts_per_tok]
            topk_weights: Top-k expert weights [batch_size, num_experts_per_tok]
            cuda_stream: CUDA stream for synchronization
        """
        bypass = _should_bypass_stream_callback(hidden_states.device)
        if not bypass:
            if hidden_states.device.type != "xpu":
                self._submit_forward(hidden_states, topk_ids, topk_weights, cuda_stream, bypass)
                return
            # XPU stream bridge: the input copies run on the current stream and the callback on the queue
            # CPUInfer is given, so both must be the caller's stream (see _xpu_stream_scope).
            scope, queue = _xpu_stream_scope(hidden_states.device, cuda_stream, "submit_forward")
            with scope:
                self._submit_forward(hidden_states, topk_ids, topk_weights, queue, bypass)
            return
        # The caller's stream first: the capture check asks about the current stream, and the one that may
        # be recording is the one the copies will run on. Both before any copy is staged, so a rejected call
        # leaves the buffers untouched.
        with _fallback_stream_scope(hidden_states.device, cuda_stream, "submit_forward"):
            _reject_sync_path_under_capture(hidden_states.device)
            self._submit_forward(hidden_states, topk_ids, topk_weights, cuda_stream, bypass)

    def _submit_forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        cuda_stream,
        bypass: bool,
    ):
        self._prune_inference_inflight()
        _immediate_ids, deferred_ids, _buffers, current_slot, next_slot = self._prepare_forward_cpu_buffers(
            hidden_states, topk_ids, topk_weights
        )
        (
            input_tensor_cpu,
            immediate_experts_ids_cpu,
            deferred_experts_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            _output_gpu,
        ) = _buffers
        bsz_slot_tensor = bsz_tensor_cpu[current_slot]

        # NPU only: submit the CPU-MoE synchronously on this host thread.
        # ``submit_with_cuda_stream`` enqueues it via an ACL host callback whose
        # firing is not host-observable (NO_BLOCK) -> a later host-side drain can
        # race ahead of it (empty queue -> stale output_cpu read by the H2D;
        # nondeterministic on heavy prefill). The synchronous submit still runs on
        # the WorkerPool and overlaps the device experts queued after it.
        # CUDA keeps the upstream async submit_with_cuda_stream path unchanged.
        sync_submit = bypass or hidden_states.device.type == "npu"
        if sync_submit:
            # The synchronous submit reads input_tensor_cpu immediately -> the input
            # D2H queued async on the stream by _prepare_forward_cpu_buffers MUST be
            # finished first, else the CPU MoE reads a half-copied input.
            _wait_device(hidden_states.device)
        self._track_inference_buffers(
            _buffers,
            stream_key=None if sync_submit else _cuda_stream_key(cuda_stream),
            device_type=hidden_states.device.type,
        )

        incremental = BaseMoEWrapper._layer_has_pending_deferred.get(self.layer_idx - 1, False)
        immediate_task = self.moe.forward_task(
            bsz_slot_tensor.data_ptr(),
            immediate_experts_ids_cpu[current_slot].size(-1),
            immediate_experts_ids_cpu[current_slot].data_ptr(),
            weights_cpu[current_slot].data_ptr(),
            input_tensor_cpu[current_slot].data_ptr(),
            output_cpu[current_slot].data_ptr(),
            incremental,
        )
        if sync_submit:
            # Keep subscribe_ascend_stream — that stream registration is what keeps
            # decode's host-callback dispatch (sync_forward) fast; the async submit
            # itself is not required for it.
            if (
                not bypass
                and hidden_states.device.type == "npu"
                and not _uses_external_npu_report_subscriber()
                and hasattr(kt_kernel_ext, "subscribe_ascend_stream")
            ):
                kt_kernel_ext.subscribe_ascend_stream(int(cuda_stream))
            self.cpu_infer.submit(immediate_task)
        else:
            self.cpu_infer.submit_with_cuda_stream(cuda_stream, immediate_task)

        BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = False
        if deferred_ids is not None:
            if sync_submit:
                _wait_device(hidden_states.device)
            deferred_task = self.moe.forward_task(
                bsz_slot_tensor.data_ptr(),
                deferred_experts_ids_cpu[current_slot].size(-1),
                deferred_experts_ids_cpu[current_slot].data_ptr(),
                weights_cpu[current_slot].data_ptr(),
                input_tensor_cpu[current_slot].data_ptr(),
                output_cpu[next_slot].data_ptr(),
                False,
            )
            if sync_submit:
                self.cpu_infer.submit(deferred_task)
            else:
                self.cpu_infer.submit_with_cuda_stream(cuda_stream, deferred_task)
            BaseMoEWrapper._layer_has_pending_deferred[self.layer_idx] = True

    def copy_forward_output_to_device(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Copy pinned CPU output to the device tensor (CPU work already finished)."""
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        (
            _input_tensor_cpu,
            _immediate_experts_ids_cpu,
            _deferred_experts_ids_cpu,
            _weights_cpu,
            output_cpu,
            _bsz_tensor_cpu,
            output_gpu,
        ) = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)
        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        output_gpu[current_slot].copy_(output_cpu[current_slot], non_blocking=True)
        return output_gpu[current_slot]

    def sync_forward(self, hidden_states: torch.Tensor, cuda_stream) -> torch.Tensor:
        """
        Synchronize and retrieve forward inference results.

        Args:
            hidden_states: Original input hidden states (for getting buffer)
            cuda_stream: CUDA stream for synchronization

        Returns:
            output_gpu: Output tensor on GPU
        """
        self._prune_inference_inflight()
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        (
            _input_tensor_cpu,
            _immediate_experts_ids_cpu,
            _deferred_experts_ids_cpu,
            _weights_cpu,
            output_cpu,
            _bsz_tensor_cpu,
            output_gpu,
        ) = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)

        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        allow_pending = 1 if BaseMoEWrapper._layer_has_pending_deferred.get(self.layer_idx, False) else 0
        bypass = _should_bypass_stream_callback(hidden_states.device)
        device_type = hidden_states.device.type
        cuda_completion = not bypass and device_type == "cuda"
        if bypass:
            # Validated before the CPU work is collected, so a rejected stream can be retried.
            with _fallback_stream_scope(hidden_states.device, cuda_stream, "sync_forward"):
                self.cpu_infer.sync(allow_pending)
                output = self.copy_forward_output_to_device(hidden_states)
            self._complete_inference_buffers(
                cuda_stream, completed_event=None, allow_pending=allow_pending, device_type=device_type
            )
            return output
        else:
            if (
                device_type == "npu"
                and not _uses_external_npu_report_subscriber()
                and hasattr(kt_kernel_ext, "subscribe_ascend_stream")
            ):
                kt_kernel_ext.subscribe_ascend_stream(int(cuda_stream))
            if device_type == "npu":
                # ACL host callbacks do not order the following H2D copy behind
                # the WorkerPool drain.  Wait for the accelerator work that
                # overlapped CPU MoE, then drain on the host before copying the
                # completed pinned output back to the NPU.
                _wait_device(hidden_states.device)
                self.cpu_infer.sync(allow_pending)
            elif device_type == "xpu":
                # The drain barrier and the output copy behind it on the same (the caller's) stream.
                scope, queue = _xpu_stream_scope(hidden_states.device, cuda_stream, "sync_forward")
                with scope:
                    self.cpu_infer.sync_with_cuda_stream(queue, allow_pending)
                    output = self.copy_forward_output_to_device(hidden_states)
                    xpu_events = getattr(getattr(torch, "xpu", None), "Event", None)
                    completed = xpu_events() if xpu_events is not None else None
                    if completed is not None:
                        completed.record()
                    else:
                        torch.xpu.synchronize(hidden_states.device)
                    self._complete_inference_buffers(
                        queue,
                        completed_event=completed,
                        allow_pending=allow_pending,
                        device_type=device_type,
                        match_stream_entries=completed is None,
                    )
                    return output
            else:
                self.cpu_infer.sync_with_cuda_stream(cuda_stream, allow_pending)

        completed = None
        if cuda_completion:
            torch_stream = (
                cuda_stream
                if isinstance(cuda_stream, torch.cuda.Stream)
                else torch.cuda.ExternalStream(cuda_stream, device=hidden_states.device)
            )
            with torch.cuda.stream(torch_stream):
                output = self.copy_forward_output_to_device(hidden_states)
                completed = torch.cuda.Event()
                completed.record(torch_stream)
        else:
            output = self.copy_forward_output_to_device(hidden_states)
        self._complete_inference_buffers(
            cuda_stream,
            completed_event=completed,
            allow_pending=allow_pending,
            device_type=device_type,
            match_stream_entries=device_type == "npu",
        )
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        cuda_stream,
    ) -> torch.Tensor:
        """
        Execute forward inference synchronously (submit + sync).

        Args:
            hidden_states: Input hidden states [batch_size, hidden_size]
            topk_ids: Top-k expert IDs [batch_size, num_experts_per_tok]
            topk_weights: Top-k expert weights [batch_size, num_experts_per_tok]
            cuda_stream: CUDA stream for synchronization

        Returns:
            Output tensor on GPU
        """
        self.submit_forward(hidden_states, topk_ids, topk_weights, cuda_stream)
        return self.sync_forward(hidden_states, cuda_stream)

    @staticmethod
    def set_capture_batch_sizes(capture_bs: List[int]):
        """
        Set batch sizes to capture and cache buffers for.

        This allows pre-allocation of CPU buffers for specific batch sizes,
        improving performance by avoiding buffer re-allocation during inference.

        Args:
            capture_bs: List of batch sizes to capture (e.g., [1, 2, 4, 8, 16])

        Example:
            >>> BaseMoEWrapper.set_capture_batch_sizes([1, 2, 4, 8, 16])
        """
        KExpertsCPUBuffer.set_capture_batch_sizes(capture_bs)

    @staticmethod
    def get_capture_batch_sizes() -> List[int]:
        """
        Get currently configured capture batch sizes.

        Returns:
            List of batch sizes that are being captured
        """
        return KExpertsCPUBuffer.capture_bs

    @staticmethod
    def clear_buffer_cache():
        """
        Clear all cached buffers.

        This frees up memory by clearing the buffer cache. Useful when you want
        to reset the buffer state or free memory.
        """
        BaseMoEWrapper._drain_inference_inflight()
        KExpertsCPUBuffer.capture_buffers.clear()
        KExpertsCPUBuffer.temp_bs = 0
        KExpertsCPUBuffer.temp_device = None
        KExpertsCPUBuffer.temp_buffer = tuple()
        KExpertsCPUBuffer._temp_buffers = dict()
