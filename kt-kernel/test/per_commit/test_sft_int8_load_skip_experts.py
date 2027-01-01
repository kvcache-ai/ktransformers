# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.1, suite="default")

SFT_PATH = Path(__file__).resolve().parents[2] / "python" / "sft"


class _KTConfigError(RuntimeError):
    pass


def _make_torch_stub() -> ModuleType:
    if "torch" in sys.modules:
        return sys.modules["torch"]
    torch_mod = ModuleType("torch")
    torch_mod.dtype = object
    torch_mod.Tensor = object
    for dt in ("bfloat16", "float16", "float32", "float64", "int64", "int32", "int16", "int8", "uint8", "bool"):
        setattr(torch_mod, dt, dt)
    nn_mod = ModuleType("torch.nn")

    class _Module:
        pass

    nn_mod.Module = _Module
    nn_mod.Parameter = object
    torch_mod.nn = nn_mod
    return torch_mod


def _load_wrapper_env():
    pkg_name = "kt_sft_int8_load_under_test"
    modules: dict[str, ModuleType] = {}

    if "torch" not in sys.modules:
        torch_mod = _make_torch_stub()
        modules["torch"] = torch_mod
        modules["torch.nn"] = torch_mod.nn

    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(SFT_PATH)]
    modules[pkg_name] = pkg

    def stub(name: str, **attrs) -> ModuleType:
        m = ModuleType(f"{pkg_name}.{name}")
        for k, v in attrs.items():
            setattr(m, k, v)
        modules[m.__name__] = m
        return m

    stub(
        "arch",
        KTAMXConfigError=_KTConfigError,
        KTAMXNotAvailableError=RuntimeError,
        _get_layers_prefix=lambda config: "model.layers",
        _get_model_container_and_layers=lambda model, purpose: (model, []),
        get_moe_arch_config=lambda config: SimpleNamespace(),
        get_moe_module=lambda layer, config: None,
        move_non_experts_to_gpu=lambda *args, **kwargs: None,
    )
    stub("layer", KTMoELayerWrapper=object, KTRoutedExpertsWrapper=object)
    stub("lora", LoRAExperts=object)
    stub("base", _supports_authoritative_optimizer_grads=lambda *args, **kwargs: False)
    stub(
        "backend",
        FP8_BACKEND="FP8",
        INT8_BACKEND="INT8",
        MXFP4_BACKEND="MXFP4",
        MXFP4_SFT_METHOD="MXFP4_SFT",
        RAWINT4_BACKEND="RAWINT4",
        RAWINT4_GROUP_SIZE=32,
        RAWINT4_SFT_METHOD="RAWINT4_SFT",
        RAWINT4_WEIGHT_LAYOUT="compressed-tensors-rawint4-g32-v1",
        get_fp8_runtime=lambda: None,
        is_arm_sft_build=lambda: False,
        get_int8_runtime=lambda: None,
        get_mxfp4_runtime=lambda: None,
        get_rawint4_checkpoint_contract=lambda config: None,
        get_rawint4_runtime=lambda: None,
    )
    stub(
        "checkpoint",
        load_full_weight_layer=lambda *args, **kwargs: None,
        resolve_full_weight_checkpoint=lambda path: None,
    )
    stub("dist_utils", _distributed_rank_world_size=lambda: (0, 1))
    stub(
        "shm_hub",
        configure_gpu_experts=lambda *args, **kwargs: None,
        gpu_experts_enabled=lambda: False,
        shm_hub_enabled=lambda: False,
    )
    stub(
        "weights",
        _clear_original_expert_weights=lambda *args, **kwargs: None,
        extract_moe_weights=lambda *args, **kwargs: None,
        load_block_fp8_experts_from_checkpoint_files=lambda *args, **kwargs: None,
        load_experts_from_checkpoint_files=lambda *args, **kwargs: None,
        load_rawint4_experts_from_checkpoint_files=lambda *args, **kwargs: None,
    )

    return pkg_name, modules


class TestLoadKtModelInt8SkipExperts(unittest.TestCase):
    def test_load_kt_model_forces_skip_expert_loading_for_all_quantized_formats(self):
        pkg_name, modules = _load_wrapper_env()
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.wrapper",
                SFT_PATH / "wrapper.py",
            )
            assert spec is not None and spec.loader is not None
            wrapper = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = wrapper
            spec.loader.exec_module(wrapper)

            checkpoint_files = ["/models/deepseek-v3/model-00001-of-00002.safetensors"]
            metadata = {"weight_map": {"model.embed_tokens.weight": checkpoint_files[0]}}
            wrapper._resolve_checkpoint_files = lambda **kwargs: (checkpoint_files, metadata)
            wrapper.wrap_moe_layers_with_kt_wrapper = lambda model, plugin: [SimpleNamespace()]

            for fmt in ("fp8", "mxfp4", "rawint4", "int8"):
                for initial_skip in (False, None):
                    with self.subTest(format=fmt, initial_skip=initial_skip):
                        cfg = SimpleNamespace(
                            kt_expert_weight_format=fmt,
                            kt_weight_path="/weights/kt_authoritative",
                            kt_checkpoint_files=None,
                            kt_sharded_metadata=None,
                            kt_skip_expert_loading=initial_skip,
                            kt_expert_checkpoint_path=None,
                            kt_use_lora_experts=False,
                            kt_full_weight_grad=False,
                            kt_train_mode="lora",
                            kt_tp_enabled=False,
                            kt_shared_experts_on_cpu=False,
                        )
                        wrapper._get_kt_config = lambda _p, _cfg=cfg: _cfg

                        captured: dict[str, object] = {}

                        class _FakeModel:
                            pass

                        class _AutoModelForCausalLM:
                            @staticmethod
                            def from_pretrained(path, **kwargs):
                                captured["path"] = path
                                captured["skip_during_load"] = cfg.kt_skip_expert_loading
                                return _FakeModel()

                        tf_mod = ModuleType("transformers")
                        tf_mod.AutoModelForCausalLM = _AutoModelForCausalLM
                        tf_int = ModuleType("transformers.integrations")
                        tf_int.__path__ = []
                        tf_kt = ModuleType("transformers.integrations.kt")
                        tf_kt.set_kt_config = lambda value: captured.setdefault("active_cfg", value)
                        tf_kt.unset_kt_config = lambda: None

                        with patch.dict(
                            sys.modules,
                            {
                                "transformers": tf_mod,
                                "transformers.integrations": tf_int,
                                "transformers.integrations.kt": tf_kt,
                            },
                        ):
                            wrapper.load_kt_model(
                                SimpleNamespace(),
                                kt_plugin=SimpleNamespace(kt_config=cfg),
                                model_name_or_path="/models/deepseek-v3",
                            )

                        self.assertIs(captured["skip_during_load"], True)
                        self.assertIs(cfg.kt_skip_expert_loading, True)
                        self.assertIs(captured["active_cfg"], cfg)

    def test_int8_with_prequantized_kt_weights_does_not_require_raw_safetensors_experts(self):
        pkg_name, modules = _load_wrapper_env()
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.wrapper",
                SFT_PATH / "wrapper.py",
            )
            assert spec is not None and spec.loader is not None
            wrapper = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = wrapper
            spec.loader.exec_module(wrapper)

            wrapper._resolve_checkpoint_files = lambda **kwargs: (None, None)
            wrapper.wrap_moe_layers_with_kt_wrapper = lambda model, plugin: [SimpleNamespace()]

            cfg = SimpleNamespace(
                kt_expert_weight_format="int8",
                kt_weight_path="/weights/int8_kt",
                kt_checkpoint_files=None,
                kt_sharded_metadata=None,
                kt_skip_expert_loading=False,
                kt_expert_checkpoint_path=None,
                kt_use_lora_experts=False,
                kt_full_weight_grad=False,
                kt_train_mode="lora",
                kt_tp_enabled=False,
                kt_shared_experts_on_cpu=False,
            )
            wrapper._get_kt_config = lambda _p: cfg
            captured: dict[str, object] = {}

            class _AutoModelForCausalLM:
                @staticmethod
                def from_pretrained(path, **kwargs):
                    captured["skip_during_load"] = cfg.kt_skip_expert_loading
                    return SimpleNamespace()

            tf_mod = ModuleType("transformers")
            tf_mod.AutoModelForCausalLM = _AutoModelForCausalLM
            tf_int = ModuleType("transformers.integrations")
            tf_int.__path__ = []
            tf_kt = ModuleType("transformers.integrations.kt")
            tf_kt.set_kt_config = lambda value: None
            tf_kt.unset_kt_config = lambda: None

            with patch.dict(
                sys.modules,
                {
                    "transformers": tf_mod,
                    "transformers.integrations": tf_int,
                    "transformers.integrations.kt": tf_kt,
                },
            ):
                wrapper.load_kt_model(
                    SimpleNamespace(),
                    kt_plugin=SimpleNamespace(kt_config=cfg),
                    model_name_or_path="/models/non_expert_cache",
                )

            self.assertIs(captured["skip_during_load"], True)


if __name__ == "__main__":
    unittest.main()
