# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

_TEST_ROOT = os.path.join(os.path.dirname(__file__), "..")
if _TEST_ROOT not in sys.path:
    sys.path.insert(0, _TEST_ROOT)
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"
PACKAGE_NAME = "kt_sft_qwen3_vl_moe_ownership_under_test"
if PACKAGE_NAME not in sys.modules:
    _package = ModuleType(PACKAGE_NAME)
    _package.__path__ = [str(SFT_PATH)]
    sys.modules[PACKAGE_NAME] = _package


def _load_sft_module(filename: str):
    name = f"{PACKAGE_NAME}.{Path(filename).stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, SFT_PATH / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_load_sft_module("config.py")
_load_sft_module("dist_utils.py")
arch = _load_sft_module("arch.py")
conv3d_compat = _load_sft_module("conv3d_compat.py")
_load_sft_module("backend.py")
_load_sft_module("weight_manifest.py")
artifacts = _load_sft_module("artifacts.py")


class _FusedExperts(torch.nn.Module):
    def __init__(
        self,
        gate_up_shape: tuple[int, int, int],
        down_shape: tuple[int, int, int],
        *,
        device: str = "meta",
        zero_storage: bool = False,
    ):
        super().__init__()
        if zero_storage:
            gate_up = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
            gate_up._kt_zero_storage = True
            gate_up._kt_original_shape = gate_up_shape
            down = torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False)
            down._kt_zero_storage = True
            down._kt_original_shape = down_shape
        else:
            gate_up = torch.nn.Parameter(torch.empty(gate_up_shape, dtype=torch.bfloat16, device=device))
            down = torch.nn.Parameter(torch.empty(down_shape, dtype=torch.bfloat16, device=device))
        self.gate_up_proj = gate_up
        self.down_proj = down


class _MoEBlock(torch.nn.Module):
    def __init__(self, experts: torch.nn.Module):
        super().__init__()
        self.experts = experts


class _Layer(torch.nn.Module):
    def __init__(self, experts: torch.nn.Module):
        super().__init__()
        self.mlp = _MoEBlock(experts)


def _build_qwen3_vl_moe_model(
    *,
    gate_up_shape: tuple[int, int, int],
    down_shape: tuple[int, int, int],
    expert_num: int = 2,
    hidden_size: int = 8,
    intermediate_size: int = 3,
    device: str = "meta",
    zero_storage: bool = False,
):
    experts = _FusedExperts(gate_up_shape, down_shape, device=device, zero_storage=zero_storage)
    language_model = torch.nn.Module()
    language_model.layers = torch.nn.ModuleList([_Layer(experts)])

    inner = torch.nn.Module()
    inner.embed_tokens = torch.nn.Linear(hidden_size, hidden_size, bias=False, device=device)
    inner.language_model = language_model

    model = torch.nn.Module()
    model.model = inner
    model.config = SimpleNamespace(
        architectures=["Qwen3VLMoeForConditionalGeneration"],
        model_type="qwen3_vl_moe",
        text_config=SimpleNamespace(
            model_type="qwen3_vl_moe_text",
            hidden_size=hidden_size,
            moe_intermediate_size=intermediate_size,
            num_experts=expert_num,
            num_experts_per_tok=1,
            num_hidden_layers=1,
        ),
    )
    return model, experts


def _build_qwen3_moe_model(
    *,
    gate_up_shape: tuple[int, int, int],
    down_shape: tuple[int, int, int],
    expert_num: int = 2,
    hidden_size: int = 8,
    intermediate_size: int = 3,
):
    experts = _FusedExperts(gate_up_shape, down_shape, device="meta")
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([_Layer(experts)])

    model = torch.nn.Module()
    model.model = inner
    model.config = SimpleNamespace(
        architectures=["Qwen3MoeForCausalLM"],
        model_type="qwen3_moe",
        hidden_size=hidden_size,
        moe_intermediate_size=intermediate_size,
        num_experts=expert_num,
        num_experts_per_tok=1,
        num_hidden_layers=1,
    )
    return model


def test_qwen3_vl_moe_claims_standard_fused_experts_and_strips_device_map():
    # Standard transformers-5.x fused layout: gate_up=(E, 2I, H), down=(E, H, I).
    model, experts = _build_qwen3_vl_moe_model(
        gate_up_shape=(2, 6, 8),
        down_shape=(2, 8, 3),
        device="meta",
    )

    assert artifacts.is_kt_supported_moe_model(model) is True
    claimed = artifacts.claim_kt_routed_expert_subtrees(model)
    assert claimed == ("model.language_model.layers.0.mlp.experts",)
    assert artifacts.is_kt_routed_expert_base_parameter(experts.gate_up_proj) is True
    assert artifacts.is_kt_routed_expert_base_parameter(experts.down_proj) is True

    device_map = {
        "model.embed_tokens": "cuda:0",
        "model.language_model.layers.0.mlp.experts": "cpu",
    }
    projected = artifacts.prepare_kt_non_expert_device_map(model, device_map)
    assert projected == {"model.embed_tokens": "cuda:0"}

    with artifacts.project_kt_routed_experts_out_of_device_map(model):
        assert experts.gate_up_proj.numel() == 0
        assert experts.down_proj.numel() == 0
    assert tuple(experts.gate_up_proj.shape) == (2, 6, 8)
    assert tuple(experts.down_proj.shape) == (2, 8, 3)

    with artifacts.hide_kt_routed_experts_from_dispatch(model):
        param_names = {name for name, _ in model.named_parameters()}
        assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in param_names
        assert "model.language_model.layers.0.mlp.experts.down_proj" not in param_names
    restored_names = {name for name, _ in model.named_parameters()}
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" in restored_names
    assert "model.language_model.layers.0.mlp.experts.down_proj" in restored_names


def test_qwen3_vl_moe_accepts_transposed_fused_layout_and_zero_storage():
    # Transformers-4.x Qwen3-VL transposed fused layout: gate_up=(E, H, 2I), down=(E, I, H).
    model, experts = _build_qwen3_vl_moe_model(
        gate_up_shape=(2, 8, 6),
        down_shape=(2, 3, 8),
        device="cpu",
    )
    moe_config = arch.get_moe_arch_config(model.config)
    canonical = conv3d_compat._canonicalize_qwen3_vl_fused_expert_weights(
        experts.gate_up_proj.data,
        experts.down_proj.data,
        moe_config,
    )
    assert canonical is not None

    assert artifacts.is_kt_supported_moe_model(model) is True
    claimed = artifacts.claim_kt_routed_expert_subtrees(model)
    assert claimed == ("model.language_model.layers.0.mlp.experts",)
    assert artifacts.is_kt_routed_expert_base_parameter(experts.gate_up_proj) is True
    assert artifacts.is_kt_routed_expert_base_parameter(experts.down_proj) is True

    # Zero-storage placeholders with transposed _kt_original_shape also pass validation.
    placeholder_model, _ = _build_qwen3_vl_moe_model(
        gate_up_shape=(2, 8, 6),
        down_shape=(2, 3, 8),
        zero_storage=True,
    )
    assert artifacts.claim_kt_routed_expert_subtrees(placeholder_model) == (
        "model.language_model.layers.0.mlp.experts",
    )


def test_transposed_fused_layout_fails_closed_for_mixed_or_other_architectures():
    # Single-tensor drift on Qwen3VLMoe (transposed gate_up + standard down) reports down_proj mismatch.
    mixed_model, _ = _build_qwen3_vl_moe_model(
        gate_up_shape=(2, 8, 6),
        down_shape=(2, 8, 3),
        device="meta",
    )
    with pytest.raises(artifacts.KTArtifactError, match=r"down_proj shape mismatch"):
        artifacts.claim_kt_routed_expert_subtrees(mixed_model)

    # Reverse single-tensor drift (standard gate_up + transposed down) also fails closed.
    reverse_mixed, _ = _build_qwen3_vl_moe_model(
        gate_up_shape=(2, 6, 8),
        down_shape=(2, 3, 8),
        device="meta",
    )
    with pytest.raises(artifacts.KTArtifactError, match=r"down_proj shape mismatch"):
        artifacts.claim_kt_routed_expert_subtrees(reverse_mixed)

    # Transposed layout must still be rejected for non-Qwen3VLMoe architectures (including Qwen3_5Moe).
    qwen3_moe = _build_qwen3_moe_model(
        gate_up_shape=(2, 8, 6),
        down_shape=(2, 3, 8),
    )
    with pytest.raises(artifacts.KTArtifactError, match="shape mismatch"):
        artifacts.claim_kt_routed_expert_subtrees(qwen3_moe)

    qwen3_5_moe, _ = _build_qwen3_vl_moe_model(
        gate_up_shape=(2, 8, 6),
        down_shape=(2, 3, 8),
        device="meta",
    )
    qwen3_5_moe.config.architectures = ["Qwen3_5MoeForConditionalGeneration"]
    qwen3_5_moe.config.model_type = "qwen3_5_moe"
    qwen3_5_moe.config.text_config.model_type = "qwen3_5_moe_text"
    with pytest.raises(artifacts.KTArtifactError, match="shape mismatch"):
        artifacts.claim_kt_routed_expert_subtrees(qwen3_5_moe)

    # Dense Qwen3-VL (non-MoE) remains unsupported.
    dense_vlm = SimpleNamespace(
        config=SimpleNamespace(
            architectures=["Qwen3VLForConditionalGeneration"],
            model_type="qwen3_vl",
        )
    )
    assert artifacts.is_kt_supported_moe_model(dense_vlm) is False
    assert artifacts.claim_kt_routed_expert_subtrees(dense_vlm) == ()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
