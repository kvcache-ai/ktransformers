# SPDX-License-Identifier: Apache-2.0
"""Exercise shared expert transfers and the two-slot pipeline on CPU and available NPUs."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

sys.path.pop(0)
register_cpu_ci(est_time=5, suite="default")

from kt_kernel.sft import expert_runtime, shm_hub
from kt_kernel.sft.base import BaseSFTMoEWrapper, KExpertsSFTBuffer
from kt_kernel.sft.gpu_offload import GpuOffload
from kt_kernel.sft.hub_io import HubIO


def test_cpu_sync_is_noop(monkeypatch):
    lookup = Mock()
    monkeypatch.setattr(torch, "get_device_module", lookup)
    expert_runtime.synchronize_stream(torch.device("cpu"))
    expert_runtime.synchronize_device(torch.device("cpu"))
    lookup.assert_not_called()


def test_accelerator_sync(monkeypatch):
    device = SimpleNamespace(type="npu", index=1)
    runtime = Mock()
    lookup = Mock(return_value=runtime)
    monkeypatch.setattr(torch, "get_device_module", lookup)

    expert_runtime.synchronize_stream(device)
    lookup.assert_called_once_with(device)
    runtime.current_stream.assert_called_once_with(device)
    runtime.current_stream.return_value.synchronize.assert_called_once_with()
    runtime.synchronize.assert_not_called()

    lookup.reset_mock()
    expert_runtime.synchronize_device(device)
    lookup.assert_called_once_with(device)
    runtime.synchronize.assert_called_once_with(device)


def test_host_registration_without_cuda(monkeypatch, tmp_path):
    cudart = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "cudart", cudart)
    assert expert_runtime.register_host_memory(torch.empty(1), tmp_path / "rows") is None
    cudart.assert_not_called()


def _make_buffer(qlen):
    return KExpertsSFTBuffer(
        qlen=qlen, hidden_size=1, moe_intermediate_size=1, num_experts=3, num_experts_per_tok=1, lora_rank=0
    )


@pytest.mark.parametrize("device_type", ["npu", "cuda"])
def test_cpu_worker_input_sync(device_type, monkeypatch):
    device = SimpleNamespace(type=device_type, index=1)
    runtime = Mock()
    monkeypatch.setattr(torch, "get_device_module", Mock(return_value=runtime))
    monkeypatch.delenv("KT_SHM_HUB", raising=False)
    buffer = _make_buffer(1)

    def source(value):
        return SimpleNamespace(device=device, to=torch.tensor([[value]]).to)

    wrapper = Mock(spec=BaseSFTMoEWrapper)
    BaseSFTMoEWrapper._copy_inputs_to_buffer(wrapper, buffer, source(1), source(2), source(3), 1)
    runtime.synchronize.assert_called_once_with(device)
    assert [buffer.input_cpu.item(), buffer.expert_ids_cpu.item(), buffer.weights_cpu.item()] == [1, 2, 3]

    runtime.synchronize.reset_mock()
    BaseSFTMoEWrapper._copy_grad_output_to_cpu(wrapper, buffer, source(4), 1)
    runtime.synchronize.assert_called_once_with(device)
    assert buffer.grad_output_cpu.item() == 4


@pytest.mark.parametrize("device", ["cpu", "npu"] if hasattr(torch, "npu") and torch.npu.is_available() else ["cpu"])
def test_offload_forward_backward_and_flush(device, tmp_path, monkeypatch):
    monkeypatch.setattr(shm_hub, "_SHM_ROOT", tmp_path)
    monkeypatch.setenv("KT_SHM_HUB", "1")
    monkeypatch.setenv("KT_GPU_EXPERTS_TOPK", "3")
    monkeypatch.delenv("KT_GPU_EXPERTS_LAYERS", raising=False)
    hub = shm_hub.ShmHub(0, 1, register_cuda=False)
    monkeypatch.setattr(shm_hub, "_HUB", hub)
    try:
        io = HubIO()
        worker = GpuOffload(io, torch.device(device), num_gpus=1)
        wrapper = Mock(spec=BaseSFTMoEWrapper)
        wrapper._get_buffer.side_effect = _make_buffer
        io.ensure_io(wrapper, 3)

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
        cudart.cudaHostUnregister.assert_not_called()
        with pytest.raises(RuntimeError, match="cudaHostRegister failed.*error 1"):
            hub.allocate("failed", (2,), torch.int32)
    finally:
        hub.cleanup()
    hub.cleanup()
    cudart.cudaHostUnregister.assert_called_once_with(slab.data_ptr())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
