# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the routed-expert CPU/GPU placement used by KT_GPU_EXPERTS."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")

from kt_kernel.sft.placement import CPU, CostModel, plan_layer

# Reference coefficients (GLM-4.5-Air geometry): forward+backward seconds.
MODEL = CostModel(c_cpu=6.6e-6, c_gpu=2.5e-6, p=0.0, q=0.022)


def _check_valid(plan: torch.Tensor, counts: torch.Tensor, num_gpus: int) -> None:
    assert plan.dtype == torch.int32 and plan.shape == counts.shape
    assert bool(((plan == CPU) | ((plan >= 0) & (plan < num_gpus))).all())
    # Experts without routed rows never go to a GPU.
    assert bool((plan[counts == 0] == CPU).all())


def test_short_sequence_stays_on_cpu():
    # seq 32 x 8 ranks x top-8: ~16 rows per expert; moving weights cannot pay off.
    counts = torch.full((128,), 16, dtype=torch.int64)
    plan = plan_layer(counts, 8, model=MODEL)
    _check_valid(plan, counts, 8)
    assert bool((plan == CPU).all())


def test_long_sequence_moves_large_experts_to_gpus():
    g = torch.Generator().manual_seed(0)
    counts = torch.randint(500, 4000, (128,), generator=g, dtype=torch.int64)
    counts[:5] = 0
    plan = plan_layer(counts, 8, model=MODEL)
    _check_valid(plan, counts, 8)
    on_gpu = plan != CPU
    assert int(on_gpu.sum()) > 64
    # The GPU set is a prefix of the experts sorted by descending row count.
    order = sorted(range(128), key=lambda e: (-int(counts[e]), e))
    flags = [bool(on_gpu[e]) for e in order]
    assert flags == sorted(flags, reverse=True)
    # LPT spreads the work over all GPUs.
    assert set(plan[on_gpu].tolist()) == set(range(8))


def test_fixed_topk_and_hot_owner():
    counts = torch.arange(1, 65, dtype=torch.int64) * 100
    plan = plan_layer(counts, 4, model=MODEL, fixed_topk=10)
    _check_valid(plan, counts, 4)
    assert int((plan != CPU).sum()) == 10
    assert bool((plan[-10:] != CPU).all())

    hot = {0: 3, 1: 2}  # smallest experts pinned as static-hot
    plan = plan_layer(counts, 4, model=MODEL, hot_owner=hot)
    assert int(plan[0]) == 3 and int(plan[1]) == 2


def test_no_gpus_means_all_cpu():
    counts = torch.full((16,), 5000, dtype=torch.int64)
    assert bool((plan_layer(counts, 0, model=MODEL) == CPU).all())


def test_cost_model_scales_with_geometry(monkeypatch):
    for k in ("KT_GPU_EXPERTS_C_CPU", "KT_GPU_EXPERTS_C_GPU", "KT_GPU_EXPERTS_P", "KT_GPU_EXPERTS_Q"):
        monkeypatch.delenv(k, raising=False)
    ref = CostModel.from_env(4096, 1408)
    big = CostModel.from_env(8192, 1408)
    assert big.c_cpu == pytest.approx(2 * ref.c_cpu) and big.q == pytest.approx(2 * ref.q)
    monkeypatch.setenv("KT_GPU_EXPERTS_C_CPU", "1e-6")
    assert CostModel.from_env(4096, 1408).c_cpu == pytest.approx(1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
