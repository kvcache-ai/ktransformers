# SPDX-License-Identifier: Apache-2.0
"""Check Qwen4 expert composition independently of the native CPU extension."""

import importlib.util
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

spec = importlib.util.spec_from_file_location("qwen4_moe", Path(__file__).parents[2] / "python" / "qwen4_moe.py")
qwen4_moe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qwen4_moe)


def test_qwen4_shared_gate_precedes_inplace_routed_experts():
    route = object()

    class Routed(nn.Module):
        def forward(self, x, topk_output):
            assert topk_output is route
            return x.mul_(2)

    layer = qwen4_moe.Qwen4Experts(Routed(), hidden_size=4, shared_intermediate_size=2).bfloat16()
    assert set(layer.state_dict()) == {
        "shared_expert.gate_proj.weight",
        "shared_expert.up_proj.weight",
        "shared_expert.down_proj.weight",
        "shared_expert_gate.weight",
    }
    x = torch.tensor([[1, 2, 3, 4], [-2, 1, 0, 2], [0, 0, 0, 0]], dtype=torch.bfloat16)
    with torch.no_grad():
        layer.shared_expert.gate_proj.weight.fill_(0.125)
        layer.shared_expert.up_proj.weight.fill_(0.25)
        layer.shared_expert.down_proj.weight.fill_(0.125)
        layer.shared_expert_gate.weight.fill_(-0.25)
        summed = x.float().sum(-1, keepdim=True) / 8
        swiglu = (F.silu(summed.bfloat16()) * (2 * summed).bfloat16()).bfloat16()
        shared = (swiglu / 4).float()
        expected = (x * 2 + (-2 * summed).sigmoid() * shared).bfloat16()
        actual = layer(x, route)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
