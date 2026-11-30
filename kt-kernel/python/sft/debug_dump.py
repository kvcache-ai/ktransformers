"""Opt-in numerical dumps for comparing CPU-only and GPU-expert MoE layers.

``KT_DEBUG_DUMP_DIR=/path KT_DEBUG_DUMP_LAYER=L [KT_DEBUG_DUMP_EXPERTS=e1,e2]``
saves, for the first training forward/backward of layer L only:

* ``L{L}.fwd.R{rank}.pt``: this rank's MoE output rows;
* ``L{L}.bwd.R{rank}.pt``: this rank's dX rows and routing-weight grads;
* ``L{L}.dw.pt`` (rank 0): per-expert L2 norms of the three dW tensors, full dW
  of the listed experts, and the GPU placement plan if one exists.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

_done: set[tuple[int, str]] = set()


def _target(layer_idx: int, kind: str) -> Path | None:
    root = os.environ.get("KT_DEBUG_DUMP_DIR")
    if not root or os.environ.get("KT_DEBUG_DUMP_LAYER") != str(layer_idx) or (layer_idx, kind) in _done:
        return None
    _done.add((layer_idx, kind))
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    return path


def dump_forward(layer_idx: int, rank: int, rows: torch.Tensor) -> None:
    path = _target(layer_idx, "fwd")
    if path is not None:
        torch.save({"out": rows.detach().cpu()}, path / f"L{layer_idx}.fwd.R{rank}.pt")


def dump_backward(layer_idx: int, rank: int, grad_input: torch.Tensor, grad_weights: torch.Tensor) -> None:
    path = _target(layer_idx, "bwd")
    if path is not None:
        torch.save(
            {"dx": grad_input.detach().cpu(), "da": grad_weights.detach().cpu()},
            path / f"L{layer_idx}.bwd.R{rank}.pt",
        )


def dump_dw(layer_idx: int, grads: tuple[torch.Tensor, torch.Tensor, torch.Tensor], plan: torch.Tensor | None) -> None:
    path = _target(layer_idx, "dw")
    if path is None:
        return
    spec = os.environ.get("KT_DEBUG_DUMP_EXPERTS", "")
    if spec == "all":
        listed = list(range(grads[0].shape[0]))
    else:
        listed = [int(e) for e in spec.split(",") if e.strip()]
    norms = torch.stack([g.float().flatten(1).norm(dim=1).double() for g in grads])
    torch.save(
        {
            "norms": norms,  # [3, E]: gate, up, down
            "experts": listed,
            "dw": {e: tuple(g[e].clone() for g in grads) for e in listed},
            "plan": None if plan is None else plan.clone(),
        },
        path / f"L{layer_idx}.dw.pt",
    )
