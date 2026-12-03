# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from kt_kernel.sft.token_redistribution import ReplicatedMoEFunction, TokenRedistributionPlan, _exchange_columns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="default")


@pytest.mark.parametrize(("redistribute", "capacity"), [(False, 4096), (True, 1024)])
def test_backend_capacity_per_rank(monkeypatch, tmp_path, redistribute, capacity):
    from kt_kernel.sft import KTConfig
    from kt_kernel.sft import wrapper as wrapping

    model = torch.nn.Module()
    model.config = SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"], hidden_size=256, n_routed_experts=4,
        n_shared_experts=0, moe_intermediate_size=256, num_experts_per_tok=2,
    )
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.experts = torch.nn.ModuleList(torch.nn.Module() for _ in range(4))
    model.model.layers = torch.nn.ModuleList([layer])
    config = KTConfig(
        kt_backend="MXFP4", kt_weight_path=str(tmp_path), kt_lora_rank=8, kt_force_fused_expert_lora=True,
        kt_num_threads=4, kt_model_max_length=1024, kt_token_redistribution=redistribute,
    )
    backend = Mock()
    monkeypatch.setattr(wrapping, "KTMoEWrapper", backend)
    monkeypatch.setattr(wrapping, "KT_KERNEL_AVAILABLE", True)
    monkeypatch.setattr(wrapping, "get_mxfp4_runtime", lambda: None)
    monkeypatch.setattr(wrapping, "_distributed_rank_world_size", lambda: (0, 4))
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "new_group", lambda **kwargs: object())

    def check_local_error(error, **kwargs):
        if error is not None:
            raise error

    monkeypatch.setattr(wrapping, "_sync_rank0_wrap_error", check_local_error)
    wrapping.wrap_moe_layers_with_kt_wrapper(model, config)
    assert backend.call_args.kwargs["chunked_prefill_size"] == capacity


@pytest.mark.parametrize("rows", [0, 1, 2])
def test_mixed_columns_with_short_batches(rows):
    columns = (
        torch.arange(rows * 256, dtype=torch.bfloat16).reshape(rows, 256),
        torch.arange(rows * 2, dtype=torch.int64).reshape(rows, 2) + 257,
        torch.arange(rows * 2, dtype=torch.bfloat16).reshape(rows, 2) + 0.5,
    )
    result = _exchange_columns(lambda packed, group: packed, None, *columns)
    for original, restored in zip(columns, result, strict=True):
        torch.testing.assert_close(restored, original, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("counts", "expected", "moved"),
    [
        ([40, 8, 8, 8], (16, 16, 16, 16), 24),
        ([0, 7, 1, 5], (3, 4, 3, 3), 5),
        ([1, 0], (1, 0), 0),
    ],
)
def test_plan_moves_only_surplus(counts, expected, moved):
    plan = TokenRedistributionPlan.from_counts(counts)
    assert plan.worker_counts == expected
    assert plan.moved_rows == moved


@pytest.mark.parametrize("counts", [[], [1, -1], [1.5, 0]])
def test_rejects_invalid_counts(counts):
    with pytest.raises(ValueError, match="nonnegative token counts"):
        TokenRedistributionPlan.from_counts(counts)


def _roundtrip(rank, path):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=4)
    try:
        for counts in ([40, 8, 8, 8], [0, 7, 1, 5], [0, 0, 0, 0], [2, 2, 2, 2], [2, 0, 1, 0]):
            plan = TokenRedistributionPlan.from_counts(counts)
            source = torch.arange(counts[rank] * 2, dtype=torch.int64).reshape(-1, 2) + 1000 * rank
            dist.barrier()
            worker = plan.to_workers(source)
            assert worker.shape == (plan.worker_counts[rank], 2)
            kept = min(counts[rank], worker.shape[0])
            assert torch.equal(worker[:kept], source[:kept])
            returned = plan.to_sources(3 * worker + 1)
            assert torch.equal(returned, 3 * source + 1)
            empty = torch.empty((counts[rank], 0))
            assert plan.to_workers(empty).shape == (plan.worker_counts[rank], 0)
            scores = source.to(torch.bfloat16)
            moved = _exchange_columns(plan.to_workers, None, scores, source, scores)
            restored = _exchange_columns(plan.to_sources, None, *moved)
            assert torch.equal(restored[1], source)
            assert torch.equal(restored[2], scores)
        _check_replica_backward(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_redistribution_roundtrip(tmp_path):
    mp.spawn(_roundtrip, args=(tmp_path / "gloo-init",), nprocs=4)


def _check_replica_backward(rank):
    grad = torch.zeros(2)

    def backward(dy, optimizer_grad_scale):
        grad[int(rank != 0)] = dy.shape[0] * optimizer_grad_scale
        return dy, dy[:, :1]

    backend = SimpleNamespace(
        authoritative_optimizer_grads=[SimpleNamespace(parameter=torch.zeros(1), grad_view=grad)],
        forward=lambda x, ids, scores, **kwargs: x + 1,
        backward=backward,
        clear_checkpoint_output=lambda: None,
        release_authoritative_optimizer_grads=lambda: None,
        validate_authoritative_optimizer_grad_state=lambda: "closed",
    )
    layer = SimpleNamespace(
        layer_idx=3, _kt_replica_group=dist.group.WORLD, wrapper=backend, update_lora_pointers=lambda: None
    )
    counts = [8, 0, 0, 0]
    x = torch.zeros((1, counts[rank], 2), dtype=torch.bfloat16, requires_grad=True)
    scores = torch.ones((counts[rank], 1), requires_grad=True)
    for _ in range(2):
        y = ReplicatedMoEFunction.apply(x, scores.long(), scores, None, layer, counts, "normal", True)
        y.sum().backward()
        assert torch.equal(y, x + 1)
        assert torch.equal(x.grad, torch.ones_like(x))
        assert torch.equal(scores.grad, torch.ones_like(scores))
        if rank == 0:
            assert torch.equal(grad, torch.tensor([0.5, 1.5]))
        x.grad = scores.grad = None

    # Fail one worker after all replicas have retained a checkpoint output.
    from test_sft_checkpoint_reuse import _CacheStateHarness

    cache = _CacheStateHarness()
    backend.validate_checkpoint_cache_empty = cache.validate_checkpoint_cache_empty
    backend.cache_checkpoint_output = cache.cache_checkpoint_output
    backend.poison_checkpoint_output = cache.poison_checkpoint_output
    backend.clear_checkpoint_output = Mock(wraps=cache.clear_checkpoint_output)
    backend.release_authoritative_optimizer_grads = Mock()
    if rank == 1:
        backend.backward = Mock(side_effect=RuntimeError("injected backward failure"))
    y = ReplicatedMoEFunction.apply(x, scores.long(), scores, None, layer, counts, "cache_first_forward", True)
    assert cache.get_checkpoint_output(2).shape == (2, 2)
    with pytest.raises(RuntimeError, match="on rank 1: RuntimeError: injected backward failure"):
        y.sum().backward()
    backend.clear_checkpoint_output.assert_called_once_with()
    backend.release_authoritative_optimizer_grads.assert_called_once_with()
    assert cache._checkpoint_output_cpu is None
    assert cache._checkpoint_output_qlen == 0
    with pytest.raises(RuntimeError, match="poisoned.*injected backward failure"):
        cache.get_checkpoint_output(2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
