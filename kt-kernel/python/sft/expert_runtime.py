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


def register_host_memory(tensor: torch.Tensor, path: Path) -> Callable[[], None] | None:
    """Return a matching release operation for a CUDA-registered host mapping."""
    if not torch.cuda.is_available():
        return None
    cudart = torch.cuda.cudart()
    ptr = tensor.data_ptr()
    err = cudart.cudaHostRegister(ptr, tensor.nbytes, 0)
    if int(err) != 0:
        raise RuntimeError(f"cudaHostRegister failed for {path}: error {int(err)}")

    def unregister() -> None:
        cudart.cudaHostUnregister(ptr)

    return unregister
