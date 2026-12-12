"""GPU math and weight supply for routed experts computed off the CPU backend.

An expert e with routes (token t, slot j, weight a) contributes
``Y[t] += a * E(x_t)`` with ``E(x) = W_down (silu(W_gate x) * W_up x)``.
Backward for one expert (replay + VJP, no saved GPU activations)::

    dE = a * dY[t]           da = <dY[t], E(x_t)>
    dW_down = dE^T h         dh = dE W_down
    dg = dh * u * silu'(g)   du = dh * silu(g)
    dW_gate = dg^T x         dW_up = du^T x       dx = dg W_gate + du W_up

Weights are read from the authoritative BF16 CPU parameters (shared, pinned
memory) and never owned by the GPU.  ``ExpertWeightSupply`` keeps two device
slots and prefetches the next expert on a copy stream.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class ExpertWeights:
    gate: torch.Tensor  # [I, H]
    up: torch.Tensor  # [I, H]
    down: torch.Tensor  # [H, I]


def expert_forward(x: torch.Tensor, w: ExpertWeights) -> torch.Tensor:
    """Unweighted expert output E(x) in BF16 (FP32 accumulate in the GEMMs)."""
    g = x @ w.gate.t()
    u = x @ w.up.t()
    h = (F.silu(g.float()) * u.float()).to(x.dtype)
    return h @ w.down.t()


def expert_backward(
    x: torch.Tensor,
    route_weight: torch.Tensor,
    grad_y: torch.Tensor,
    w: ExpertWeights,
    dw_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, ExpertWeights]:
    """Replay the expert and return (dx [M,H], da [M] fp32, dW scaled by ``dw_scale``)."""
    dtype = x.dtype
    g = (x @ w.gate.t()).float()
    u = (x @ w.up.t()).float()
    sig = torch.sigmoid(g)
    silu = g * sig
    h = (silu * u).to(dtype)
    y = h @ w.down.t()
    da = (grad_y.float() * y.float()).sum(dim=-1)
    de = (grad_y.float() * route_weight.float().unsqueeze(-1)).to(dtype)
    dh = (de @ w.down).float()
    dg = (dh * u * (sig * (1.0 + g * (1.0 - sig)))).to(dtype)
    du = (dh * silu).to(dtype)
    dx = dg @ w.gate + du @ w.up
    if dw_scale != 1.0:
        de_s = (de.float() * dw_scale).to(dtype)
        dg_s = (dg.float() * dw_scale).to(dtype)
        du_s = (du.float() * dw_scale).to(dtype)
    else:
        de_s, dg_s, du_s = de, dg, du
    dw = ExpertWeights(gate=dg_s.t() @ x, up=du_s.t() @ x, down=de_s.t() @ h)
    return dx, da, dw


class ExpertWeightSupply:
    """Two-slot H2D pipeline over [E, I, H] / [E, H, I] pinned CPU weights."""

    def __init__(self, device: torch.device, intermediate: int, hidden: int, dtype=torch.bfloat16):
        self.device = torch.device(device)
        self._runtime = torch.get_device_module(self.device)
        # CPU streams are synchronous and take no device argument.
        self.stream = self._runtime.Stream() if self.device.type == "cpu" else self._runtime.Stream(device=self.device)
        self.slots = [
            ExpertWeights(
                gate=torch.empty(intermediate, hidden, device=device, dtype=dtype),
                up=torch.empty(intermediate, hidden, device=device, dtype=dtype),
                down=torch.empty(hidden, intermediate, device=device, dtype=dtype),
            )
            for _ in range(2)
        ]
        self._ready = [self._runtime.Event() for _ in self.slots]
        self._free = [self._runtime.Event() for _ in self.slots]
        for ev in self._free:
            ev.record(self._runtime.current_stream(self.device))

    def iterate(self, experts: list[int], gate: torch.Tensor, up: torch.Tensor, down: torch.Tensor):
        """Yield (expert_id, ExpertWeights) with the next expert's copy in flight.

        The consumer must finish issuing work on the current stream for a slot
        before advancing; the slot is recycled once that work completes.
        """
        compute = self._runtime.current_stream(self.device)

        def issue(i: int) -> None:
            slot = i % 2
            e = experts[i]
            with self._runtime.stream(self.stream):
                self.stream.wait_event(self._free[slot])
                s = self.slots[slot]
                s.gate.copy_(gate[e], non_blocking=True)
                s.up.copy_(up[e], non_blocking=True)
                s.down.copy_(down[e], non_blocking=True)
                self._ready[slot].record(self.stream)

        if experts:
            issue(0)
        for i, e in enumerate(experts):
            if i + 1 < len(experts):
                issue(i + 1)
            slot = i % 2
            compute.wait_event(self._ready[slot])
            yield e, self.slots[slot]
            self._free[slot].record(compute)
