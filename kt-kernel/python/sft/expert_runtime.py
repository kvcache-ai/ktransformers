# SPDX-License-Identifier: Apache-2.0
"""Host visibility and memory registration for shared expert transfers."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch


def synchronize_stream(device: torch.device) -> None:
    """Finish copies on the issuing stream before publishing or reusing host rows."""
    if device.type != "cpu":
        torch.get_device_module(device).current_stream(device).synchronize()


def synchronize_device(device: torch.device) -> None:
    """Wait for device work before CPU workers access the host buffers.

    On xpu it then raises the error of a CPU task that failed on the stream bridge, which the
    synchronisation cannot report (see ``kt_kernel.check_stream_bridge``).
    """
    if device.type != "cpu":
        torch.get_device_module(device).synchronize(device)
    if device.type == "xpu":
        from ..accel import check_stream_bridge

        check_stream_bridge()


def register_host_memory(tensor: torch.Tensor, path: Path) -> Callable[[], None] | None:
    """Register a host mapping for CUDA DMA, or leave it unregistered on other runtimes."""
    if not hasattr(torch, "cuda") or not torch.cuda.is_available():
        return None
    cudart = torch.cuda.cudart()
    ptr = tensor.data_ptr()
    err = cudart.cudaHostRegister(ptr, tensor.nbytes, 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister failed for {path}: error {int(err)}")

    def unregister() -> None:
        cudart.cudaHostUnregister(ptr)

    return unregister
