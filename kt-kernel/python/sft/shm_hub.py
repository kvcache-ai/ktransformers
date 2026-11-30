"""Process-shared, CUDA-registered host memory for multi-rank KT SFT.

Rank 0 owns the KT CPU backend.  Tensors that peer ranks must DMA directly
(expert weights, their authoritative gradients, MoE IO rows) are allocated by
rank 0 as files under ``/dev/shm/<tag>/`` and mapped ``MAP_SHARED`` by every
rank.  Each process registers its mapping with ``cudaHostRegister`` so that
copies between any GPU and the shared memory run at full PCIe bandwidth over
that GPU's own link.

Synchronisation uses :class:`ShmSignal`: one int64 slot per rank, written only
by its owner.  All ranks perform the same ordered sequence of hub operations,
so a per-process epoch counter identifies each rendezvous without collectives.
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import torch

__all__ = ["ShmHub", "ShmSignal", "ShmRemoteError", "get_shm_hub", "shm_hub_enabled"]

_SHM_ROOT = Path(os.environ.get("KT_SHM_ROOT", "/dev/shm"))
_ERROR_TEXT_BYTES = 4096
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "int64": torch.int64,
    "int32": torch.int32,
    "uint8": torch.uint8,
}


def shm_hub_enabled() -> bool:
    return os.environ.get("KT_SHM_HUB", "0") == "1"


def _default_tag() -> str:
    tag = os.environ.get("KT_SHM_TAG")
    if tag:
        return tag
    # Workers of one torchrun/accelerate launch share the elastic agent as parent.
    port = os.environ.get("MASTER_PORT", "0")
    return f"kt-sft-{os.getppid()}-{port}"


class ShmRemoteError(RuntimeError):
    """A peer rank reported a failure through the shared signal."""


@dataclass
class _Entry:
    name: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int


class ShmHub:
    """Allocate (rank 0) or map (peers) named shared tensors."""

    def __init__(self, rank: int, world_size: int, tag: str | None = None, register_cuda: bool = True):
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.tag = tag or _default_tag()
        self.dir = _SHM_ROOT / self.tag
        self.register_cuda = register_cuda
        self._tensors: dict[str, torch.Tensor] = {}
        self._registered: list[int] = []
        if self.rank == 0:
            if self.dir.exists():
                raise RuntimeError(f"KT shm directory already exists: {self.dir}")
            self.dir.mkdir(mode=0o700, parents=False)
            atexit.register(self.cleanup)

    # ------------------------------------------------------------------ files
    def _path(self, name: str) -> Path:
        if "/" in name or name.startswith("."):
            raise ValueError(f"invalid shm tensor name: {name!r}")
        return self.dir / name

    def _manifest_path(self, name: str) -> Path:
        return self.dir / f".{name}.json"

    def allocate(self, name: str, shape, dtype: torch.dtype, *, zero: bool = False) -> torch.Tensor:
        """Rank 0 only: create a shared tensor.  Contents are uninitialised unless ``zero``."""
        if self.rank != 0:
            raise RuntimeError("only rank 0 allocates KT shm tensors")
        if name in self._tensors:
            raise RuntimeError(f"KT shm tensor {name!r} already allocated")
        shape = tuple(int(s) for s in shape)
        dtype_name = str(dtype).removeprefix("torch.")
        if dtype_name not in _DTYPES:
            raise TypeError(f"unsupported shm dtype {dtype}")
        numel = 1
        for s in shape:
            numel *= s
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        path = self._path(name)
        with open(path, "xb") as f:
            f.truncate(max(nbytes, 1))
        tensor = self._map_file(path, shape, dtype, numel)
        if zero:
            tensor.zero_()
        # Manifest is written last; its presence means the file is complete.
        tmp = self._manifest_path(name).with_suffix(".tmp")
        tmp.write_text(json.dumps({"name": name, "shape": shape, "dtype": dtype_name, "nbytes": nbytes}))
        tmp.rename(self._manifest_path(name))
        self._tensors[name] = tensor
        return tensor

    def get(self, name: str, *, timeout_s: float = 600.0) -> torch.Tensor:
        """Return a shared tensor, mapping it on first use (peers wait for rank 0)."""
        tensor = self._tensors.get(name)
        if tensor is not None:
            return tensor
        manifest = self._manifest_path(name)
        deadline = time.monotonic() + timeout_s
        while not manifest.exists():
            if time.monotonic() > deadline:
                raise TimeoutError(f"KT shm tensor {name!r} was not published by rank 0 in {timeout_s}s")
            time.sleep(0.01)
        meta = json.loads(manifest.read_text())
        dtype = _DTYPES[meta["dtype"]]
        shape = tuple(meta["shape"])
        numel = 1
        for s in shape:
            numel *= s
        tensor = self._map_file(self._path(name), shape, dtype, numel)
        self._tensors[name] = tensor
        return tensor

    def _map_file(self, path: Path, shape, dtype, numel: int) -> torch.Tensor:
        flat = torch.from_file(str(path), shared=True, size=max(numel, 1), dtype=dtype)
        tensor = flat[:numel].view(shape) if numel else flat[:0].view(shape)
        if self.register_cuda and numel and torch.cuda.is_available():
            ptr = flat.data_ptr()
            err = torch.cuda.cudart().cudaHostRegister(ptr, flat.numel() * flat.element_size(), 0)
            if int(err) != 0:
                raise RuntimeError(f"cudaHostRegister failed for {path}: error {int(err)}")
            self._registered.append(ptr)
        return tensor

    # ---------------------------------------------------------------- cleanup
    def cleanup(self) -> None:
        """Unregister local mappings; rank 0 also removes the shm directory."""
        if torch.cuda.is_available():
            cudart = torch.cuda.cudart()
            for ptr in self._registered:
                try:
                    cudart.cudaHostUnregister(ptr)
                except Exception:
                    pass
        self._registered.clear()
        self._tensors.clear()
        if self.rank == 0 and self.dir.exists() and not self.dir.is_symlink():
            shutil.rmtree(self.dir, ignore_errors=True)


class ShmSignal:
    """Single-writer epoch slots for cross-process rendezvous on shared memory.

    Each rank owns ``slots[rank]``.  ``post`` stores the next epoch for this
    rank; ``wait`` spins until the selected ranks have reached at least the same
    epoch.  A negative value means the writer failed at that epoch and will not
    post again; its message is in ``text[rank]``.  Every rank must call ``post``
    the same number of times; which ranks each rank waits for is free.
    """

    def __init__(self, hub: ShmHub, name: str):
        self.hub = hub
        self.rank = hub.rank
        self.world_size = hub.world_size
        if hub.rank == 0:
            slots = hub.allocate(f"{name}.slots", (hub.world_size,), torch.int64, zero=True)
            text = hub.allocate(f"{name}.text", (hub.world_size, _ERROR_TEXT_BYTES), torch.uint8, zero=True)
        else:
            slots = hub.get(f"{name}.slots")
            text = hub.get(f"{name}.text")
        self._slots = slots.numpy()
        self._text = text.numpy()
        self.epoch = 0

    def post(self, error: BaseException | None = None) -> int:
        self.epoch += 1
        if error is not None:
            raw = f"{type(error).__name__}: {error}".encode("utf-8", errors="replace")[: _ERROR_TEXT_BYTES - 1]
            self._text[self.rank, :] = 0
            self._text[self.rank, : len(raw)] = list(raw)
            self._slots[self.rank] = -self.epoch
        else:
            self._slots[self.rank] = self.epoch
        return self.epoch

    def wait(self, ranks=None, *, timeout_s: float = 1800.0, context: str = "") -> None:
        """Wait until ``ranks`` (default all) posted the current epoch; raise on peer failure."""
        epoch = self.epoch
        ranks = range(self.world_size) if ranks is None else ranks
        deadline = time.monotonic() + timeout_s
        spins = 0
        for r in ranks:
            while True:
                value = int(self._slots[r])
                if value < 0 and -value <= epoch:
                    # A failed writer never posts again, so any failure at or
                    # before our epoch is terminal for this rendezvous.
                    raw = bytes(self._text[r]).split(b"\0", 1)[0].decode("utf-8", errors="replace")
                    raise ShmRemoteError(f"{context} failed on rank {r} (epoch {-value}): {raw}")
                if abs(value) >= epoch:
                    # Writers that do not wait on us may already be ahead.
                    break
                spins += 1
                if spins > 2000:
                    time.sleep(50e-6)
                if time.monotonic() > deadline:
                    raise TimeoutError(f"{context}: rank {r} did not reach epoch {epoch} within {timeout_s}s")

    def rendezvous(self, error: BaseException | None = None, *, ranks=None, context: str = "") -> None:
        """post + wait; re-raises the local error after peers have been informed."""
        self.post(error)
        if error is not None:
            raise error
        self.wait(ranks, context=context)


_HUB: ShmHub | None = None


def get_shm_hub() -> ShmHub:
    """Process-wide hub, created lazily from the launcher rank/world size."""
    global _HUB
    if _HUB is None:
        from .dist_utils import _distributed_rank_world_size

        rank, world = _distributed_rank_world_size()
        _HUB = ShmHub(rank, world)
    return _HUB
