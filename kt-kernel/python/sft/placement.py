"""Per-layer, per-micro-batch placement of routed experts on CPU or one GPU.

Given the global routed-row count ``M_e`` (all ranks' routes to expert e),
experts are sorted by descending M (ties: lower expert id) and a prefix of F
experts is moved to GPUs; each moved expert is assigned whole to one GPU by
longest-processing-time greedy balancing.  The CPU keeps the rest.

Cost model (seconds, calibrated per machine and per direction)::

    T_cpu(F)    = c_cpu * sum(M_e for e not in prefix)
    T_gpu_g(F)  = hot_g + q * [g used] + sum(p + c_gpu * M_e for e assigned to g)
    F*          = argmin_F max(T_cpu(F), max_g T_gpu_g(F))   (ties -> smaller F)

``hot_g`` is the cost of the GPU's static-hot experts, which are excluded from
the candidates.  F = 0 and F = all are allowed.  The result is the best
prefix, not a global optimum over arbitrary subsets.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

CPU = -1


# Reference geometry of the default coefficients (GLM-4.5-Air: H=4096, I=1408).
_REF_HIDDEN, _REF_INTERMEDIATE = 4096, 1408


@dataclass(frozen=True)
class CostModel:
    """Forward+backward seconds of one layer/micro-batch (qj5090 calibration)."""

    c_cpu: float  # per routed row on the CPU backend (all ranks' rows)
    c_gpu: float  # per routed row on one GPU
    p: float  # per expert on a GPU (weight supply not hidden by the pipeline)
    q: float  # per GPU that receives any expert (row copies, partials, sync)

    @classmethod
    def from_env(cls, hidden: int | None = None, intermediate: int | None = None) -> "CostModel":
        """Coefficients scale with expert FLOPs (H*I) and per-row bytes (H)."""
        flop = 1.0 if not (hidden and intermediate) else hidden * intermediate / (_REF_HIDDEN * _REF_INTERMEDIATE)
        row = 1.0 if not hidden else hidden / _REF_HIDDEN
        return cls(
            c_cpu=float(os.environ.get("KT_GPU_EXPERTS_C_CPU", "6.6e-6")) * flop,
            c_gpu=float(os.environ.get("KT_GPU_EXPERTS_C_GPU", "2.5e-6")) * flop,
            p=float(os.environ.get("KT_GPU_EXPERTS_P", "0.0")) * flop,
            q=float(os.environ.get("KT_GPU_EXPERTS_Q", "0.022")) * row,
        )


def _order(counts: torch.Tensor, candidates: torch.Tensor) -> list[int]:
    ids = candidates.tolist()
    m = counts.tolist()
    return sorted(ids, key=lambda e: (-m[e], e))


def _lpt(experts: list[int], counts: list[int], gpus: list[int], model: CostModel, hot: list[float]):
    load = {g: hot[g] + (model.q if hot[g] > 0 else 0.0) for g in gpus}
    used = {g: hot[g] > 0 for g in gpus}
    assign = {}
    for e in experts:  # already in descending-M order
        g = min(gpus, key=lambda x: (load[x] + (0.0 if used[x] else model.q), x))
        assign[e] = g
        load[g] += model.p + model.c_gpu * counts[e] + (0.0 if used[g] else model.q)
        used[g] = True
    return assign, load


def plan_layer(
    counts: torch.Tensor,
    num_gpus: int,
    *,
    model: CostModel | None = None,
    fixed_topk: int | None = None,
    hot_owner: dict[int, int] | None = None,
) -> torch.Tensor:
    """Return int32 [E]: CPU (-1) or the GPU rank computing expert e.

    ``counts`` is an int64 CPU tensor [E] of global routed rows.  Experts with
    zero rows stay on the CPU (they have no work).  ``hot_owner`` maps static
    hot experts to their GPU; they are always placed there.
    """
    counts = counts.to(dtype=torch.int64, device="cpu")
    E = int(counts.numel())
    plan = torch.full((E,), CPU, dtype=torch.int32)
    hot_owner = hot_owner or {}
    model = model or CostModel.from_env()
    m = counts.tolist()
    hot_cost = [0.0] * num_gpus
    for e, g in hot_owner.items():
        plan[e] = g
        if m[e] > 0:
            hot_cost[g] += model.c_gpu * m[e]
    active = torch.nonzero(counts > 0).flatten()
    candidates = [e for e in _order(counts, active) if e not in hot_owner]
    gpus = list(range(num_gpus))
    if not candidates or num_gpus == 0:
        return plan

    if fixed_topk is not None:
        chosen = candidates[: max(0, int(fixed_topk))]
        assign, _ = _lpt(chosen, m, gpus, model, hot_cost)
    else:
        # Greedy LPT over a fixed order is incremental: prefix F+1 extends F.
        remaining = sum(m[e] for e in candidates)
        used = {g: hot_cost[g] > 0 for g in gpus}
        load = {g: hot_cost[g] + (model.q if used[g] else 0.0) for g in gpus}
        best_t = max(model.c_cpu * remaining, max(load.values()))
        best_f = 0
        order_assign: list[int] = []
        for f, e in enumerate(candidates, start=1):
            g = min(gpus, key=lambda x: (load[x] + (0.0 if used[x] else model.q), x))
            order_assign.append(g)
            load[g] += model.p + model.c_gpu * m[e] + (0.0 if used[g] else model.q)
            used[g] = True
            remaining -= m[e]
            t = max(model.c_cpu * remaining, max(load.values()))
            if t < best_t:  # strict: ties keep the smaller F
                best_t, best_f = t, f
        assign = dict(zip(candidates[:best_f], order_assign[:best_f]))
    for e, g in assign.items():
        plan[e] = g
    return plan
