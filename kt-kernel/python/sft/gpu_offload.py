"""On-demand expert parallelism over shared host memory for GPUs and NPUs.

The GPU naming in the placement plan and configuration covers both devices.

Enabled by default for eligible full fine-tuning jobs. Per layer and
micro-batch, rank 0 derives a placement ``plan[e] in {-1 (CPU), g (GPU rank)}``
from the global routed-row counts, masks GPU routes out of the CPU backend
(sentinel id ``E``), and publishes the plan in shared memory.  Each GPU then
reads all ranks' input rows from the shared IO buffer, computes its experts with
weights streamed from the authoritative shared BF16 parameters, and writes a
dense BF16 partial output.  Every rank sums the CPU output and the GPU partials
for its own rows.

Backward recomputes each GPU expert (replay + VJP).  Its dx / routing-weight
partials are published like the forward output; dW stays on the GPU until rank
0's CPU backward of the layer finished (so C++ lazy gradient clearing cannot
race with it) and is then copied into the authoritative gradient (overwrite:
first micro-batch of the optimizer window). Later micro-batches stay on CPU.

Ownership is unchanged: parameters, gradients and optimizer state stay on the
CPU; GPUs only hold transient weight slots, activations and per-layer dW.
"""

from __future__ import annotations

import os

import torch

from .expert_runtime import synchronize_stream
from .gpu_experts import ExpertWeights, ExpertWeightSupply, expert_backward, expert_forward
from .hub_io import HubIO
from .placement import CPU, CostModel, plan_layer
from .shm_hub import gpu_experts_enabled as gpu_experts_enabled


def _fixed_topk(layer_idx: int) -> int | None:
    layers = os.environ.get("KT_GPU_EXPERTS_LAYERS")
    if layers and layer_idx not in {int(x) for x in layers.split(",") if x.strip()}:
        return 0  # debugging: offload only the listed layers
    v = os.environ.get("KT_GPU_EXPERTS_TOPK")
    return int(v) if v not in (None, "") else None


class GpuOffload:
    """Per-process expert worker (one device per rank)."""

    def __init__(self, hub_io: HubIO, device: torch.device, num_gpus: int):
        self.io = hub_io
        self.hub = hub_io.hub
        self.rank = hub_io.rank
        self.device = torch.device(device)
        self.num_gpus = num_gpus
        self.model: CostModel | None = None  # built from the first layer's geometry
        self._supply: ExpertWeightSupply | None = None
        self._pending_dw: dict[int, list[tuple[int, ExpertWeights]]] = {}
        self._prev_gpu_experts: dict[int, set[int]] = {}
        self._cpu_active: dict[int, set[int]] = {}
        self.stats: list[dict] = []

    # ------------------------------------------------------------ shm views
    def _tensor(self, name: str, shape=None, dtype=None) -> torch.Tensor:
        if self.rank == 0 and name not in self.hub._tensors:
            return self.hub.allocate(name, shape, dtype)
        return self.hub.get(name)

    def route_ids(self) -> torch.Tensor:
        """Unmasked expert ids of all ranks' rows (the CPU receives a masked copy)."""
        like = self.io.io("expert_ids")
        return self._tensor("route.ids", tuple(like.shape), like.dtype)

    def plan(self, layer_idx: int, num_experts: int) -> torch.Tensor:
        return self._tensor(f"plan.L{layer_idx}", (num_experts,), torch.int32)

    _PARTIAL_LIKE = {"out": "output", "dx": "grad_input", "da": "grad_weights"}

    def partial(self, kind: str, rank: int, like: torch.Tensor | None = None) -> torch.Tensor:
        """Dense per-GPU partial slab; rank 0 allocates every rank's slabs up front."""
        if self.rank == 0 and f"gpu.{kind}.R{rank}" not in self.hub._tensors:
            for k, io_name in self._PARTIAL_LIKE.items():
                src = self.io.io(io_name)
                for g in range(self.num_gpus):
                    name = f"gpu.{k}.R{g}"
                    if name not in self.hub._tensors:
                        self.hub.allocate(name, tuple(src.shape), src.dtype)
        return self.hub.get(f"gpu.{kind}.R{rank}")

    def weights(self, layer_idx: int):
        return tuple(self.hub.get(f"L{layer_idx}.{n}") for n in ("gate_proj", "up_proj", "down_proj"))

    def grads(self, layer_idx: int):
        return tuple(self.hub.get(f"L{layer_idx}.grad_{n}") for n in ("gate_proj", "up_proj", "down_proj"))

    def supply(self, intermediate: int, hidden: int) -> ExpertWeightSupply:
        if self._supply is None:
            self._supply = ExpertWeightSupply(self.device, intermediate, hidden)
        return self._supply

    # ---------------------------------------------------------------- plan
    def cpu_rows(self, layer_idx: int) -> int | None:
        for st in reversed(self.stats):
            if st["layer"] == layer_idx:
                return st["rows"] - st["gpu_rows"]
        return None

    def make_plan(
        self, layer_idx: int, total_qlen: int, num_experts: int, *, accumulating: bool = False
    ) -> torch.Tensor:
        """Rank 0: compute + publish the plan; return masked expert ids for the CPU."""
        ids = self.route_ids()[:total_qlen]
        valid = (ids >= 0) & (ids < num_experts)
        counts = torch.bincount(ids[valid], minlength=num_experts)
        if self.model is None:
            gate = self.hub.get(f"L{layer_idx}.gate_proj")
            self.model = CostModel.from_env(hidden=int(gate.shape[2]), intermediate=int(gate.shape[1]))
        # The GPU flush overwrites dW. Only the CPU can add to an open gradient window.
        topk = 0 if accumulating else _fixed_topk(layer_idx)
        plan = plan_layer(counts, self.num_gpus, model=self.model, fixed_topk=topk)
        self.plan(layer_idx, num_experts).copy_(plan)
        self.partial("out", 0)  # publish all partial slabs before peers need them
        on_gpu = torch.zeros(num_experts + 1, dtype=torch.bool)
        on_gpu[:num_experts] = plan >= 0
        safe = torch.where(valid, ids, torch.full_like(ids, num_experts))
        masked = torch.where(on_gpu[safe], torch.full_like(ids, num_experts), ids)
        cpu_counts = counts.clone()
        cpu_counts[plan >= 0] = 0
        self._cpu_active[layer_idx] = set(torch.nonzero(cpu_counts).flatten().tolist())
        self.stats.append(
            {
                "layer": layer_idx,
                "gpu_experts": int((plan >= 0).sum()),
                "gpu_rows": int(counts[plan >= 0].sum()),
                "rows": int(counts.sum()),
            }
        )
        return masked

    def gpus_with_work(self, layer_idx: int, num_experts: int) -> list[int]:
        plan = self.plan(layer_idx, num_experts)
        return sorted({int(g) for g in plan.tolist() if g >= 0})

    # ----------------------------------------------------------- row index
    def _routes(self, layer_idx: int, total_qlen: int, num_experts: int):
        """This GPU's routes grouped by expert: [(e, token_idx, slot_idx)]."""
        plan = self.plan(layer_idx, num_experts)
        # The plan is on the host. Idle ranks can skip copying and scanning all ranks' route IDs.
        if self.rank not in plan.tolist():
            return []
        plan_dev = plan.to(self.device, dtype=torch.int64)
        ids = HubIO.read_rows(self.route_ids(), 0, total_qlen, self.device)
        k = ids.shape[1]
        flat = ids.view(-1)
        valid = (flat >= 0) & (flat < num_experts)
        owner = torch.full_like(flat, CPU)
        owner[valid] = plan_dev[flat[valid]]
        sel = torch.nonzero(owner == self.rank).flatten()
        if sel.numel() == 0:
            return []
        e_of = flat[sel]
        order = torch.argsort(e_of, stable=True)
        sel, e_of = sel[order], e_of[order]
        experts, counts = torch.unique_consecutive(e_of, return_counts=True)
        out = []
        start = 0
        for e, c in zip(experts.tolist(), counts.tolist()):
            idx = sel[start : start + c]
            out.append((e, idx // k, idx % k))
            start += c
        return out

    # ------------------------------------------------------------- forward
    def forward(self, layer_idx: int, total_qlen: int, num_experts: int) -> None:
        """Compute this GPU's experts for all rows; publish dense partial output."""
        routes = self._routes(layer_idx, total_qlen, num_experts)
        if not routes:
            return 0, 0
        out_slab = self.partial("out", self.rank)
        x_all = HubIO.read_rows(self.io.io("input"), 0, total_qlen, self.device)
        w_all = HubIO.read_rows(self.io.io("weights"), 0, total_qlen, self.device)
        gate, up, down = self.weights(layer_idx)
        acc = torch.zeros(total_qlen, x_all.shape[1], device=self.device, dtype=torch.float32)
        sup = self.supply(gate.shape[1], gate.shape[2])
        by_e = {e: (t, s) for e, t, s in routes}
        for e, w in sup.iterate([r[0] for r in routes], gate, up, down):
            tok, slot = by_e[e]
            y = expert_forward(x_all[tok], w)
            acc.index_add_(0, tok, y.float() * w_all[tok, slot].float().unsqueeze(-1))
        HubIO.write_rows(out_slab, acc.to(out_slab.dtype), 0)
        return len(routes), sum(int(r[1].numel()) for r in routes)

    # ------------------------------------------------------------ backward
    def backward(self, layer_idx: int, total_qlen: int, num_experts: int, dw_scale: float) -> None:
        """Replay + VJP for this GPU's experts; publish dx / da partials, keep dW."""
        routes = self._routes(layer_idx, total_qlen, num_experts)
        self._pending_dw[layer_idx] = []
        if not routes:
            return 0, 0
        x_all = HubIO.read_rows(self.io.io("input"), 0, total_qlen, self.device)
        w_all = HubIO.read_rows(self.io.io("weights"), 0, total_qlen, self.device)
        gy_all = HubIO.read_rows(self.io.io("grad_output"), 0, total_qlen, self.device)
        gate, up, down = self.weights(layer_idx)
        dx_acc = torch.zeros(total_qlen, x_all.shape[1], device=self.device, dtype=torch.float32)
        da_acc = torch.zeros(total_qlen, w_all.shape[1], device=self.device, dtype=torch.float32)
        sup = self.supply(gate.shape[1], gate.shape[2])
        by_e = {e: (t, s) for e, t, s in routes}
        for e, w in sup.iterate([r[0] for r in routes], gate, up, down):
            tok, slot = by_e[e]
            dx, da, dw = expert_backward(x_all[tok], w_all[tok, slot], gy_all[tok], w, dw_scale=dw_scale)
            dx_acc.index_add_(0, tok, dx.float())
            da_acc[tok, slot] = da
            self._pending_dw[layer_idx].append((e, dw))
        HubIO.write_rows(self.partial("dx", self.rank), dx_acc.to(torch.bfloat16), 0)
        HubIO.write_rows(self.partial("da", self.rank), da_acc, 0)
        return len(routes), sum(int(r[1].numel()) for r in routes)

    def flush_dw(self, layer_idx: int) -> None:
        """Copy pending dW into the authoritative CPU gradients (after CPU backward)."""
        pending = self._pending_dw.pop(layer_idx, [])
        if not pending:
            return
        g_gate, g_up, g_down = self.grads(layer_idx)
        for e, dw in pending:
            g_gate[e].copy_(dw.gate, non_blocking=True)
            g_up[e].copy_(dw.up, non_blocking=True)
            g_down[e].copy_(dw.down, non_blocking=True)
        synchronize_stream(self.device)

    def clear_stale_gpu_grads(self, layer_idx: int, num_experts: int) -> None:
        """Rank 0: zero grads of experts GPU-written last window and inactive now.

        C++ only tracks CPU-active experts for its lazy clearing, so stale
        GPU-written slices are retired here (after the CPU backward finished).
        """
        cpu_active = self._cpu_active.get(layer_idx, set())
        plan = self.plan(layer_idx, num_experts).tolist()
        gpu_now = {e for e, g in enumerate(plan) if g >= 0}
        stale = self._prev_gpu_experts.get(layer_idx, set()) - gpu_now - cpu_active
        if stale:
            for t in self.grads(layer_idx):
                for e in stale:
                    t[e].zero_()
        self._prev_gpu_experts[layer_idx] = gpu_now

    # ------------------------------------------------------------- combine
    def combine_rows(self, base: torch.Tensor, kind: str, gpus: list[int], offset: int, qlen: int) -> torch.Tensor:
        """base (this rank's CPU rows, on device) + GPU partials of ``gpus`` for the same rows."""
        if not gpus:
            return base
        acc = base.float()
        for g in gpus:
            slab = self.partial(kind, g)
            acc = acc + HubIO.read_rows(slab, offset, qlen, self.device).float()
        return acc.to(base.dtype)


_OFFLOAD: GpuOffload | None = None


def get_gpu_offload(hub_io: HubIO, device: torch.device, num_gpus: int) -> GpuOffload:
    global _OFFLOAD
    if _OFFLOAD is None:
        _OFFLOAD = GpuOffload(hub_io, device, num_gpus)
    return _OFFLOAD
