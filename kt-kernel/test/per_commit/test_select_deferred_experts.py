# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression tests for BaseMoEWrapper.select_deferred_experts."""

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


def _load_experts_base():
    try:
        import kt_kernel  # noqa: F401
        from kt_kernel import experts_base

        return experts_base
    except Exception:
        pass

    path = Path(__file__).resolve().parents[2] / "python" / "experts_base.py"
    spec = importlib.util.spec_from_file_location("kt_kernel._test_experts_base_deferred", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    fake_package = ModuleType("kt_kernel")
    fake_package.__path__ = [str(path.parent)]
    fake_package.kt_kernel_ext = SimpleNamespace()
    saved = {name: sys.modules.get(name) for name in ("kt_kernel", "kt_kernel.accel", spec.name)}
    try:
        sys.modules["kt_kernel"] = fake_package
        sys.modules.pop("kt_kernel.accel", None)
        spec.loader.exec_module(module)
    finally:
        for name, prev in saved.items():
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
    return module


@pytest.fixture
def wrapper():
    experts_base = _load_experts_base()

    class _Wrapper(experts_base.BaseMoEWrapper):
        def __init__(self, num_experts=8, num_experts_per_tok=4, max_deferred_experts_per_token=2):
            self.num_experts = num_experts
            self.num_experts_per_tok = num_experts_per_tok
            self.max_deferred_experts_per_token = max_deferred_experts_per_token
            self.layer_idx = 0
            self.chunked_prefill_size = 16

        def load_weights_from_tensors(self, *args, **kwargs):
            pass

        def load_weights(self, *args, **kwargs):
            pass

    return _Wrapper()


def test_select_deferred_experts_isolates_protected_mask_per_token(wrapper):
    """Overlapping protected expert IDs across tokens must not reduce another token's deferred count."""
    expert_ids = torch.tensor([[0, 1, 2, 3], [2, 4, 5, 6]], dtype=torch.long)
    expert_scores = torch.tensor([[0.9, 0.8, 0.3, 0.2], [0.95, 0.85, 0.2, 0.1]], dtype=torch.float32)

    immediate_ids, deferred_ids = wrapper.select_deferred_experts(expert_ids, expert_scores, protected_k=2)

    expected_immediate = torch.tensor([[0, 1, -1, -1], [2, 4, -1, -1]], dtype=torch.long)
    expected_deferred = torch.tensor([[-1, -1, 2, 3], [-1, -1, 5, 6]], dtype=torch.long)
    assert torch.equal(immediate_ids, expected_immediate)
    assert torch.equal(deferred_ids, expected_deferred)
    assert torch.equal((immediate_ids >= 0).sum(dim=-1), torch.tensor([2, 2]))
    assert torch.equal((deferred_ids >= 0).sum(dim=-1), torch.tensor([2, 2]))


def test_select_deferred_experts_identical_expert_ids_with_reversed_scores(wrapper):
    """Tokens selecting the same expert IDs with opposite score orderings must keep exact per-token counts."""
    expert_ids = torch.tensor(
        [
            [0, 1, 2, 3],
            [0, 1, 2, 3],
            [2, 3, 0, 1],
        ],
        dtype=torch.long,
    )
    expert_scores = torch.tensor(
        [
            [0.9, 0.8, 0.1, 0.05],
            [0.05, 0.1, 0.8, 0.9],
            [0.7, 0.2, 0.6, 0.1],
        ],
        dtype=torch.float32,
    )

    immediate_ids, deferred_ids = wrapper.select_deferred_experts(expert_ids, expert_scores, protected_k=2)

    assert torch.equal((immediate_ids >= 0).sum(dim=-1), torch.tensor([2, 2, 2]))
    assert torch.equal((deferred_ids >= 0).sum(dim=-1), torch.tensor([2, 2, 2]))
    # Token 0 protects 0, 1 and defers 2, 3; token 1 protects 2, 3 and defers 0, 1.
    assert set(immediate_ids[0].tolist()) == {0, 1, -1}
    assert set(deferred_ids[0].tolist()) == {2, 3, -1}
    assert set(immediate_ids[1].tolist()) == {2, 3, -1}
    assert set(deferred_ids[1].tolist()) == {0, 1, -1}
    # Token 2 protects 2, 0 and defers 3, 1.
    assert set(immediate_ids[2].tolist()) == {2, 0, -1}
    assert set(deferred_ids[2].tolist()) == {3, 1, -1}


@pytest.mark.parametrize("dtype", [torch.int64, torch.int32])
def test_select_deferred_experts_preserves_dtype_and_boundary_protected_k(wrapper, dtype):
    expert_ids = torch.tensor([[0, 1, 2, 3], [2, 4, 5, 6]], dtype=dtype)
    expert_scores = torch.tensor([[0.9, 0.8, 0.3, 0.2], [0.95, 0.85, 0.2, 0.1]], dtype=torch.bfloat16)

    for protected_k in (0, -3):
        imm, defd = wrapper.select_deferred_experts(expert_ids, expert_scores, protected_k=protected_k)
        assert imm.dtype == dtype and defd.dtype == dtype
        assert imm.device == expert_ids.device and defd.device == expert_ids.device
        assert torch.equal(imm, torch.full_like(expert_ids, -1))
        assert torch.equal(defd, expert_ids)

    for protected_k in (4, 8):
        imm, defd = wrapper.select_deferred_experts(expert_ids, expert_scores, protected_k=protected_k)
        assert imm.dtype == dtype and defd.dtype == dtype
        assert torch.equal(imm, expert_ids)
        assert torch.equal(defd, torch.full_like(expert_ids, -1))


def test_prepare_forward_cpu_buffers_defers_exact_count_with_shared_experts(wrapper, monkeypatch):
    experts_base = _load_experts_base()
    for name in ("zeros", "full"):
        original = getattr(torch, name)

        def cpu_factory(*args, _original=original, **kwargs):
            kwargs.pop("pin_memory", None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_factory)
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "capture_bs", [])
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "capture_buffers", {})
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "temp_bs", 0)
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "temp_device", None)
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "temp_buffer", ())
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "_temp_buffers", {})
    monkeypatch.setattr(experts_base.KExpertsCPUBuffer, "_qlen_cache", {})

    hidden_states = torch.ones((2, 8), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1, 2, 3], [2, 4, 5, 6]], dtype=torch.int32)
    topk_weights = torch.tensor([[0.9, 0.8, 0.3, 0.2], [0.95, 0.85, 0.2, 0.1]], dtype=torch.float32)

    immediate_ids, deferred_ids, buffers, current_slot, _next_slot = wrapper._prepare_forward_cpu_buffers(
        hidden_states, topk_ids, topk_weights
    )
    assert immediate_ids.dtype == torch.long
    assert deferred_ids is not None
    assert torch.equal(immediate_ids, torch.tensor([[0, 1, -1, -1], [2, 4, -1, -1]], dtype=torch.long))
    assert torch.equal(deferred_ids, torch.tensor([[-1, -1, 2, 3], [-1, -1, 5, 6]], dtype=torch.long))
    assert torch.equal(buffers[1][current_slot].to(torch.long), immediate_ids)
    assert torch.equal(buffers[2][current_slot].to(torch.long), deferred_ids)
