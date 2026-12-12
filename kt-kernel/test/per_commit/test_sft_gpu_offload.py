# SPDX-License-Identifier: Apache-2.0
"""Run the shared-memory expert worker and its two-slot pipeline on CPU."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from ..ci.ci_register import register_cpu_ci
from kt_kernel.sft import shm_hub
from kt_kernel.sft.gpu_offload import GpuOffload
from kt_kernel.sft.hub_io import HubIO

register_cpu_ci(est_time=5, suite="default")


def test_offload_forward_backward_and_flush(tmp_path, monkeypatch):
    monkeypatch.setattr(shm_hub, "_SHM_ROOT", tmp_path)
    monkeypatch.setenv("KT_GPU_EXPERTS_TOPK", "3")
    monkeypatch.delenv("KT_GPU_EXPERTS_LAYERS", raising=False)
    hub = shm_hub.ShmHub(0, 1, register_cuda=False)
    monkeypatch.setattr(shm_hub, "_HUB", hub)
    try:
        io = HubIO()
        worker = GpuOffload(io, torch.device("cpu"), num_gpus=1)
        for name in ("input", "output", "grad_input", "grad_output"):
            io._io[name] = hub.allocate(f"io.{name}", (3, 1), torch.bfloat16)
        for name in ("weights", "grad_weights"):
            io._io[name] = hub.allocate(f"io.{name}", (3, 1), torch.float32)
        io._io["expert_ids"] = hub.allocate("io.expert_ids", (3, 1), torch.int64)

        # Three experts force the first weight slot to be reused on both passes.
        ids = torch.tensor([2, 0, 1])
        x = torch.tensor([1.0, 0.5, 2.0], requires_grad=True)
        a = torch.tensor([0.5, 0.25, 1.0], requires_grad=True)
        gate = torch.tensor([1.0, 0.5, 2.0], requires_grad=True)
        up = torch.tensor([2.0, 1.0, 0.5], requires_grad=True)
        down = torch.tensor([0.5, 2.0, 1.0], requires_grad=True)
        expected = a * F.silu(x * gate[ids]) * (x * up[ids]) * down[ids]
        expected.sum().backward()

        for name, weight in zip(("gate_proj", "up_proj", "down_proj"), (gate, up, down)):
            hub.allocate(f"L0.{name}", (3, 1, 1), torch.bfloat16).view(-1).copy_(weight.detach())
            hub.allocate(f"L0.grad_{name}", (3, 1, 1), torch.bfloat16, zero=True)
        worker.route_ids().copy_(ids[:, None])
        io.write_rows(io.io("input"), x.detach(), 0)
        io.write_rows(io.io("weights"), a.detach(), 0)
        io.io("grad_output").fill_(1)
        worker.make_plan(0, 3, 3)
        assert worker.forward(0, 3, 3) == (3, 3)
        assert worker.backward(0, 3, 3, dw_scale=0.5) == (3, 3)

        for kind, ref in (("out", expected), ("dx", x.grad), ("da", a.grad)):
            actual = worker.partial(kind, 0).flatten().float()
            torch.testing.assert_close(actual, ref, rtol=0.01, atol=0)
        assert all(torch.count_nonzero(t) == 0 for t in worker.grads(0))
        worker.flush_dw(0)
        for grad, weight in zip(worker.grads(0), (gate, up, down)):
            torch.testing.assert_close(grad.flatten().float(), 0.5 * weight.grad, rtol=0.01, atol=0)
    finally:
        hub.cleanup()


def test_shm_unregisters_only_successful_mappings(tmp_path, monkeypatch):
    monkeypatch.setattr(shm_hub, "_SHM_ROOT", tmp_path)
    cudart = Mock()
    cudart.cudaHostRegister.side_effect = [0, 1]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "cudart", lambda: cudart)
    hub = shm_hub.ShmHub(0, 1)
    try:
        slab = hub.allocate("rows", (2, 3), torch.bfloat16)
        hub.allocate("empty", (0,), torch.float32)
        cudart.cudaHostRegister.assert_called_once_with(slab.data_ptr(), 12, 0)
        with pytest.raises(RuntimeError, match="cudaHostRegister failed.*error 1"):
            hub.allocate("failed", (2,), torch.int32)
    finally:
        hub.cleanup()
    hub.cleanup()
    cudart.cudaHostUnregister.assert_called_once_with(slab.data_ptr())
