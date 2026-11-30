"""Shared-memory data path for multi-rank KT SFT MoE layers (``KT_SHM_HUB=1``).

Replaces the NCCL gather-to-GPU0 / scatter-from-GPU0 of MoE rows.  Every rank
copies its own rows directly between its GPU and the rank-0 IO buffer, which
lives in shared, CUDA-registered host memory; :class:`ShmSignal` orders the
accesses:

* inputs / grad_output: all ranks write their rows, then rendezvous (all wait all).
* outputs / grad_input: rank 0 computes, posts; peers wait for rank 0 and read.

Buffer reuse is safe because a rank posts its next write only after its
previous read completed (copies are synchronous w.r.t. the host here), and
rank 0 overwrites a shared buffer only after the next all-ranks rendezvous.
"""

from __future__ import annotations

import torch

from .shm_hub import ShmSignal, get_shm_hub

_IO_NAMES = ("input", "expert_ids", "weights", "output", "grad_output", "grad_input", "grad_weights")


class HubIO:
    def __init__(self) -> None:
        self.hub = get_shm_hub()
        self.rank = self.hub.rank
        self._signal: ShmSignal | None = None
        self._io: dict[str, torch.Tensor] = {}
        self._ckpt: dict[int, torch.Tensor] = {}

    # ----------------------------------------------------------- resources
    @property
    def signal(self) -> ShmSignal:
        if self._signal is None:
            self._signal = ShmSignal(self.hub, "sig.moe")
        return self._signal

    def ensure_io(self, wrapper, total_qlen: int) -> None:
        """Rank 0 allocates (via the backend buffer); peers map lazily."""
        if self._io:
            return
        if self.rank == 0:
            buf = wrapper._get_buffer(total_qlen)
            if not buf.shm_backed:
                raise RuntimeError("KT shm hub requires the shm-backed KExpertsSFTBuffer")
            self._io = {
                "input": buf.input_cpu,
                "expert_ids": buf.expert_ids_cpu,
                "weights": buf.weights_cpu,
                "output": buf.output_cpu,
                "grad_output": buf.grad_output_cpu,
                "grad_input": buf.grad_input_cpu,
                "grad_weights": buf.grad_weights,
            }
        else:
            self._io = {name: self.hub.get(f"io.{name}") for name in _IO_NAMES}

    def io(self, name: str) -> torch.Tensor:
        return self._io[name]

    def checkpoint_slab(self, layer_idx: int) -> torch.Tensor:
        """Per-layer CPU-expert output cache, shared so peers can replay from it."""
        slab = self._ckpt.get(layer_idx)
        if slab is None:
            name = f"ckpt.L{layer_idx}"
            if self.rank == 0:
                out = self._io["output"]
                slab = self.hub.allocate(name, tuple(out.shape), out.dtype)
            else:
                slab = self.hub.get(name)
            self._ckpt[layer_idx] = slab
        return slab

    # -------------------------------------------------------------- copies
    @staticmethod
    def write_rows(dst: torch.Tensor, rows: torch.Tensor, offset: int) -> None:
        """Copy device rows into ``dst[offset:]``; returns after the DMA completed."""
        qlen = int(rows.shape[0])
        if qlen == 0:
            return
        target = dst[offset : offset + qlen]
        target.copy_(rows.to(dtype=dst.dtype).reshape(target.shape), non_blocking=True)
        if rows.device.type == "cuda":
            torch.cuda.current_stream(rows.device).synchronize()

    @staticmethod
    def read_rows(src: torch.Tensor, offset: int, qlen: int, device: torch.device) -> torch.Tensor:
        """Copy ``src[offset:offset+qlen]`` to ``device``; returns after the DMA completed."""
        out = torch.empty((qlen, *src.shape[1:]), dtype=src.dtype, device=device)
        if qlen:
            out.copy_(src[offset : offset + qlen], non_blocking=True)
            if out.device.type == "cuda":
                torch.cuda.current_stream(out.device).synchronize()
        return out


_HUB_IO: HubIO | None = None


def get_hub_io() -> HubIO:
    global _HUB_IO
    if _HUB_IO is None:
        _HUB_IO = HubIO()
    return _HUB_IO
