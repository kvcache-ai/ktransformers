# Accelerator-agnostic stream helpers for the CPU-MoE stream bridge
# SPDX-License-Identifier: Apache-2.0

"""
Thin wrappers over ``torch.cuda`` / ``torch.npu`` / ``torch.xpu``.

``CPUInfer.submit_with_cuda_stream`` / ``sync_with_cuda_stream`` take the stream as a raw
integer whose meaning depends on the accelerator the extension was built for:

* ``cuda`` -- ``torch.cuda.Stream.cuda_stream`` (``cudaStream_t``). ROCm (HIP) and MACA torch
  builds also report ``device.type == "cuda"`` and alias the CUDA names.
* ``npu``  -- ``torch.npu.Stream.npu_stream`` (``aclrtStream``).
* ``xpu``  -- ``torch.xpu.Stream.sycl_queue`` (``sycl::queue*``), consumed by
  ``cpu_backend/xpu_stream_bridge.cpp``.

These helpers let callers (e.g. the SGLang integration) obtain that handle, synchronize, or
query graph-capture state without branching on the device type themselves.

torch_musa registers its own ``musa`` device type instead of posing as CUDA, so MUSA is not
covered here (nor by ``experts_base._wait_device``); such callers pass the handle themselves.
"""

from __future__ import annotations

from types import ModuleType
from typing import Optional, Union

import torch

DeviceLike = Union[torch.device, str]

# device.type -> attribute of ``torch.<type>.Stream`` holding the raw stream handle.
_STREAM_HANDLE_ATTR = {
    "cuda": "cuda_stream",
    "npu": "npu_stream",
    "xpu": "sycl_queue",
}


# The current xpu queue straight from the runtime: about 0.05 us, against about 2 us for
# ``torch.xpu.current_stream()``, which builds a Stream object. The bridge path asks on every submit and
# sync. Only used with the ``torch.xpu`` this module was imported with, not with a replacement module.
_XPU_MODULE = getattr(torch, "xpu", None)
_xpu_raw_stream = getattr(torch._C, "_xpu_getCurrentRawStream", None)
_xpu_get_device = getattr(torch._C, "_xpu_getDevice", None)


def _as_device(device: DeviceLike) -> torch.device:
    return device if isinstance(device, torch.device) else torch.device(device)


def device_module(device: DeviceLike) -> Optional[ModuleType]:
    """Return ``torch.cuda`` / ``torch.npu`` / ``torch.xpu`` for ``device``, else None.

    None for ``cpu``, for device types kt-kernel has no stream bridge for, and when the
    backend module is missing from this torch build (e.g. ``npu`` without torch_npu).
    HIP (ROCm) torch reports ``cuda`` and is served by ``torch.cuda``.
    """
    dev_type = _as_device(device).type
    if dev_type not in _STREAM_HANDLE_ATTR:
        return None
    return getattr(torch, dev_type, None)


def current_stream_handle(device: DeviceLike) -> int:
    """Raw handle of ``device``'s current stream, as taken by ``CPUInfer.*_with_cuda_stream``.

    Raises ValueError for ``cpu`` and for any device type without a stream bridge.
    """
    device = _as_device(device)
    if (
        device.type == "xpu"
        and _xpu_raw_stream is not None
        and _xpu_get_device is not None
        and torch.xpu is _XPU_MODULE
        and _XPU_MODULE.is_initialized()
    ):
        return int(_xpu_raw_stream(_xpu_get_device() if device.index is None else device.index))
    mod = device_module(device)
    if mod is None:
        raise ValueError(
            f"kt_kernel: no accelerator stream handle for device {str(device)!r}; expected one "
            f"of {sorted(_STREAM_HANDLE_ATTR)} with its torch backend module available"
        )
    stream = mod.current_stream(device)
    return int(getattr(stream, _STREAM_HANDLE_ATTR[device.type]))


def synchronize(device: DeviceLike) -> None:
    """``torch.<backend>.synchronize(device)``; a no-op for ``cpu``.

    For ``xpu`` it then raises the error of a CPU task that failed on the stream bridge
    (``check_stream_bridge()``), which the synchronisation itself cannot report.
    """
    device = _as_device(device)
    if device.type == "cpu":
        return
    mod = device_module(device)
    if mod is None:
        raise ValueError(f"kt_kernel: cannot synchronize {str(device)!r}: no torch backend module")
    mod.synchronize(device)
    if device.type == "xpu":
        check_stream_bridge()


def check_stream_bridge() -> None:
    """Raise the error of a CPU task that failed on the Intel XPU stream bridge, and clear it.

    A failed CPU task cannot fail the stream: the bridge still releases the GPU, so a device
    synchronisation returns normally and the forward's output is wrong. The bridge keeps the first
    such error and raises it from the next bridged submit or sync (on any stream), or from this
    call. Call it after synchronising and before using the output of the last forward;
    ``synchronize("xpu")`` does both. A no-op for builds without the bridge.
    """
    try:
        from kt_kernel import kt_kernel_ext
    except ImportError:
        return
    check = getattr(kt_kernel_ext, "check_xpu_stream_bridge", None)
    if check is not None:
        check()


def _is_capturing_on(mod: ModuleType, device: torch.device) -> bool:
    """``mod.is_current_stream_capturing()`` for ``device``, not for the currently selected device.

    The torch call takes no device argument: it asks about the current stream of the current
    device. An explicit index that is not the current device is queried inside ``mod.device(...)``,
    which restores the previous device on exit. The common case (no index, or the current one)
    does not switch devices.
    """
    if device.index is None or device.index == mod.current_device():
        return bool(mod.is_current_stream_capturing())
    with mod.device(device.index):
        return bool(mod.is_current_stream_capturing())


def is_capturing(device: DeviceLike) -> bool:
    """True iff ``device``'s current stream is being graph-captured; False on any failure.

    Never raises: callers use it to decide whether a ``synchronize()`` is legal right now.
    """
    try:
        device = _as_device(device)
        mod = device_module(device)
        if mod is None:
            return False
        return _is_capturing_on(mod, device)
    except Exception:
        return False


__all__ = [
    "DeviceLike",
    "device_module",
    "current_stream_handle",
    "synchronize",
    "check_stream_bridge",
    "is_capturing",
]
