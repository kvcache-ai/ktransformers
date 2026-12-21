# SPDX-License-Identifier: Apache-2.0
"""Expert side of Qwen4 MoE. Routing and residual mixing belong to the caller."""

import torch
import torch.nn.functional as F
from torch import nn


class _SharedExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen4Experts(nn.Module):
    """Combine one BF16 shared expert with the existing KT routed expert module.

    The caller supplies the KT-enabled MoE layer and its routing result. This
    preserves the existing BF16 / block-FP8 loaders and CPU submission path
    without depending on the serving framework's routing types.
    """

    def __init__(self, experts: nn.Module, hidden_size: int, shared_intermediate_size: int):
        super().__init__()
        self.experts = experts
        self.shared_expert = _SharedExpert(hidden_size, shared_intermediate_size)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor, topk_output) -> torch.Tensor:
        # Routed kernels may reuse their input. Consume it on both shared paths first.
        shared = self.shared_expert(hidden_states)
        gate = F.linear(hidden_states.float(), self.shared_expert_gate.weight.float()).sigmoid()
        routed = self.experts(hidden_states, topk_output)
        return torch.addcmul(routed.float(), gate, shared.float()).to(hidden_states.dtype)
