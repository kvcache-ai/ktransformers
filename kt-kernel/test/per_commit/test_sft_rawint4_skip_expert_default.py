# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"
PACKAGE_NAME = "kt_sft_rawint4_skip_default_under_test"


def _load_sft_modules():
    package = ModuleType(PACKAGE_NAME)
    package.__path__ = [str(SFT_PATH)]
    sys.modules[PACKAGE_NAME] = package

    def _load(submodule: str):
        full_name = f"{PACKAGE_NAME}.{submodule}"
        if full_name in sys.modules:
            return sys.modules[full_name]
        spec = importlib.util.spec_from_file_location(full_name, SFT_PATH / f"{submodule}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
        return module

    _load("backend")
    _load("weight_manifest")
    config_mod = _load("config")
    artifacts_mod = _load("artifacts")
    return config_mod, artifacts_mod


config_mod, artifacts_mod = _load_sft_modules()
KTConfig = config_mod.KTConfig
KTArtifactError = artifacts_mod.KTArtifactError
should_disable_kt_source_quantizer = artifacts_mod.should_disable_kt_source_quantizer
validate_kt_prequantized_loading_info = artifacts_mod.validate_kt_prequantized_loading_info


def _rawint4_model_config():
    quantization = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "config_groups": {
            "group_0": {
                "input_activations": None,
                "output_activations": None,
                "weights": {
                    "type": "int",
                    "num_bits": 4,
                    "strategy": "group",
                    "group_size": 32,
                    "dynamic": False,
                    "symmetric": True,
                    "actorder": None,
                    "block_structure": None,
                },
            }
        },
    }
    return SimpleNamespace(
        model_type="kimi_k25",
        quantization_config=quantization,
    )


def _supported_model():
    return SimpleNamespace(
        config=SimpleNamespace(
            architectures=["DeepseekV3ForCausalLM"],
            model_type="deepseek_v3",
            num_hidden_layers=61,
        )
    )


def _rawint4_kt_config(**overrides):
    params = {
        "kt_expert_weight_format": "rawint4",
        "kt_lora_rank": 8,
        "kt_share_backward_bb": False,
        "kt_force_fused_expert_lora": True,
    }
    params.update(overrides)
    return KTConfig(**params)


def test_should_disable_source_quantizer_defaults_none_skip_loading_to_true(monkeypatch):
    monkeypatch.delenv("ACCELERATE_KT_SKIP_EXPERT_LOADING", raising=False)
    model_config = _rawint4_model_config()

    default_cfg = _rawint4_kt_config()
    assert default_cfg.kt_skip_expert_loading is None
    assert should_disable_kt_source_quantizer(default_cfg, model_config) is True

    explicit_none_cfg = SimpleNamespace(kt_expert_weight_format="rawint4", kt_skip_expert_loading=None)
    assert should_disable_kt_source_quantizer(explicit_none_cfg, model_config) is True

    backend_none_cfg = SimpleNamespace(kt_backend="AMXINT4_KGroup", kt_skip_expert_loading=None)
    assert should_disable_kt_source_quantizer(backend_none_cfg, model_config) is True

    dict_none_cfg = {"kt_expert_weight_format": "rawint4", "kt_skip_expert_loading": None}
    assert should_disable_kt_source_quantizer(dict_none_cfg, model_config) is True

    explicit_false_cfg = _rawint4_kt_config(kt_skip_expert_loading=False)
    assert should_disable_kt_source_quantizer(explicit_false_cfg, model_config) is False


def test_should_disable_source_quantizer_validates_contract_when_skip_loading_is_none(monkeypatch):
    monkeypatch.delenv("ACCELERATE_KT_SKIP_EXPERT_LOADING", raising=False)
    default_cfg = _rawint4_kt_config()

    with pytest.raises(KTArtifactError, match="explicit quantization_config"):
        should_disable_kt_source_quantizer(
            default_cfg, _rawint4_model_config(), explicit_quantization_config={"bits": 4}
        )

    with pytest.raises(KTArtifactError, match="quantization_config"):
        should_disable_kt_source_quantizer(default_cfg, SimpleNamespace(model_type="kimi_k25"))


def test_validate_prequantized_loading_info_defaults_none_skip_loading_to_true(monkeypatch):
    monkeypatch.delenv("ACCELERATE_KT_SKIP_EXPERT_LOADING", raising=False)
    default_cfg = _rawint4_kt_config()
    model = _supported_model()

    validate_kt_prequantized_loading_info(
        default_cfg,
        SimpleNamespace(
            missing_keys=["model.layers.3.mlp.experts.gate_up_proj"],
            mismatched_keys=[],
            conversion_errors={},
            unexpected_keys=[],
            error_msgs=[],
        ),
        model,
    )

    with pytest.raises(KTArtifactError, match="exact non-expert model match"):
        validate_kt_prequantized_loading_info(
            default_cfg,
            SimpleNamespace(
                missing_keys=["model.norm.weight"],
                mismatched_keys=[],
                conversion_errors={},
                unexpected_keys=[],
                error_msgs=[],
            ),
            model,
        )

    explicit_false_cfg = _rawint4_kt_config(kt_skip_expert_loading=False)
    validate_kt_prequantized_loading_info(
        explicit_false_cfg,
        SimpleNamespace(
            missing_keys=["model.norm.weight"],
            mismatched_keys=[],
            conversion_errors={},
            unexpected_keys=[],
            error_msgs=[],
        ),
        model,
    )
