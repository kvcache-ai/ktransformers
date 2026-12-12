# SPDX-License-Identifier: Apache-2.0
"""CUDA tests for kt_kernel.sft.gpu_experts against an FP64 autograd reference (one GPU)."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-a-test-1")

from kt_kernel.sft.gpu_experts import ExpertWeights, ExpertWeightSupply, expert_backward, expert_forward


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def reference(x, a, gy, w):
    x = x.double().requires_grad_()
    wg, wu, wd = (t.double().requires_grad_() for t in (w.gate, w.up, w.down))
    a = a.double().requires_grad_()
    y = (F.silu(x @ wg.t()) * (x @ wu.t())) @ wd.t()
    out = a.unsqueeze(-1) * y
    out.backward(gy.double())
    return y.detach(), x.grad, a.grad, wg.grad, wu.grad, wd.grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expert_math_and_weight_supply():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    H, I = 512, 256
    failures = []
    for M in (1, 7, 64, 333):
        x = torch.randn(M, H, device=dev).bfloat16()
        a = torch.rand(M, device=dev)
        gy = (torch.randn(M, H, device=dev) * 0.1).bfloat16()
        w = ExpertWeights(
            gate=(torch.randn(I, H, device=dev) / H**0.5).bfloat16(),
            up=(torch.randn(I, H, device=dev) / H**0.5).bfloat16(),
            down=(torch.randn(H, I, device=dev) / I**0.5).bfloat16(),
        )
        y_ref, dx_ref, da_ref, dwg_ref, dwu_ref, dwd_ref = reference(x, a, gy, w)
        y = expert_forward(x, w)
        dx, da, dw = expert_backward(x, a, gy, w, dw_scale=0.125)
        # Cancellation can shrink da without shrinking BF16 rounding error. Use the norm of
        # the unsummed terms as a floor, then check the dot against the BF16 output for scale/sign errors.
        da_scale = torch.maximum(da_ref.norm(), (gy.double() * y_ref).norm())
        # With grad_y = y, da is a sum of squares. Check each token so omissions cannot cancel or be diluted.
        _, da_energy, _ = expert_backward(x, a, y, w, dw_scale=0.125)
        energy = y.double().square().sum(dim=-1)
        errs = {
            "y": rel(y, y_ref),
            "dx": rel(dx, dx_ref),
            "da": float((da.double() - da_ref).norm() / da_scale.clamp_min(1e-30)),
            "da_from_y": rel(da, (gy.double() * y.double()).sum(dim=-1)),
            "da_energy": float(((da_energy.double() - energy).abs() / energy.clamp_min(1e-30)).max()),
            "dW_gate": rel(dw.gate, 0.125 * dwg_ref),
            "dW_up": rel(dw.up, 0.125 * dwu_ref),
            "dW_down": rel(dw.down, 0.125 * dwd_ref),
        }
        # BF16 rounding typically gives ~1e-2 relative error. Require <= so NaNs fail too.
        failures += [f"M={M} {k}={v:.3e}" for k, v in errs.items() if not v <= 2e-2]

    # supply pipeline: copies arrive intact and in order
    E = 5
    cpu = [torch.randn(E, I, H).bfloat16().pin_memory() for _ in range(2)] + [
        torch.randn(E, H, I).bfloat16().pin_memory()
    ]
    sup = ExpertWeightSupply(dev, I, H)
    order = [3, 0, 4, 1]
    for e, s in sup.iterate(order, *cpu):
        if not (
            torch.equal(s.gate.cpu(), cpu[0][e])
            and torch.equal(s.up.cpu(), cpu[1][e])
            and torch.equal(s.down.cpu(), cpu[2][e])
        ):
            failures.append(f"supply mismatch expert {e}")
    assert not failures, failures


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
