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

PYTHON_ROOT = Path(__file__).resolve().parents[2] / "python"
SFT_ROOT = PYTHON_ROOT / "sft"


def _load_source(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _build_amx_and_experts_env():
    try:
        import torch  # noqa: F401
    except Exception:
        torch = SimpleNamespace(Tensor=object)
    pkg_name = "kt_int8_sft_guard_test_pkg"
    pkg = ModuleType(pkg_name)
    pkg.__path__ = [str(PYTHON_ROOT)]
    sft_pkg = ModuleType(f"{pkg_name}.sft")
    sft_pkg.__path__ = [str(SFT_ROOT)]
    utils_pkg = ModuleType(f"{pkg_name}.utils")
    utils_pkg.__path__ = [str(PYTHON_ROOT / "utils")]

    ext_pkg = ModuleType("kt_kernel_ext")
    ext_pkg.__path__ = []
    ext_moe = ModuleType("kt_kernel_ext.moe")

    class _FakeMOESFTConfig:
        pass

    class _FakeMoe:
        pass

    ext_moe.MOESFTConfig = _FakeMOESFTConfig
    for sym in (
        "AMXBF16_SFT_MOE",
        "AMXInt8_SFT_MOE",
        "AMXInt4_SFT_MOE",
        "AMXBF16_SFT_MOE_SkipLoRA",
        "AMXInt8_SFT_MOE_SkipLoRA",
        "AMXInt4_SFT_MOE_SkipLoRA",
        "AMXFP8_SFT_MOE",
        "MXFP4_SFT_MOE",
    ):
        setattr(ext_moe, sym, _FakeMoe)
    ext_pkg.moe = ext_moe

    loader_stub = ModuleType(f"{pkg_name}.utils.loader")
    loader_stub.BF16SafeTensorLoader = object
    loader_stub.MXFP4SafeTensorLoader = object
    loader_stub.SafeTensorLoader = object

    class _FakeBaseSFTMoEWrapper:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            self._full_weight_grad = bool(kwargs["full_weight_grad"])

    base_stub = ModuleType(f"{pkg_name}.sft.base")
    base_stub.BaseSFTMoEWrapper = _FakeBaseSFTMoEWrapper
    base_stub.KExpertsSFTBuffer = object
    base_stub._supports_authoritative_optimizer_grads = lambda *args, **kwargs: True

    weights_stub = ModuleType(f"{pkg_name}.sft.weights")
    weights_stub.BlockFP8ExpertWeights = object
    weights_stub.RAWINT4ExpertWeights = object

    config_stub = ModuleType(f"{pkg_name}.sft.config")
    config_stub.validate_packed_full_weight_storage = lambda **kwargs: "legacy"

    experts_base_stub = ModuleType(f"{pkg_name}.experts_base")
    experts_base_stub.BaseMoEWrapper = object

    utils_amx_stub = ModuleType(f"{pkg_name}.utils.amx")
    utils_amx_stub.AMXMoEWrapper = object
    utils_amx_stub.NativeMoEWrapper = object

    utils_llamafile_stub = ModuleType(f"{pkg_name}.utils.llamafile")
    utils_llamafile_stub.LlamafileMoEWrapper = object

    utils_moe_kernel_stub = ModuleType(f"{pkg_name}.utils.moe_kernel")
    utils_moe_kernel_stub.GeneralMoEWrapper = object

    modules = {
        "torch": sys.modules.get("torch", torch),
        pkg_name: pkg,
        sft_pkg.__name__: sft_pkg,
        utils_pkg.__name__: utils_pkg,
        "kt_kernel_ext": ext_pkg,
        "kt_kernel_ext.moe": ext_moe,
        loader_stub.__name__: loader_stub,
        base_stub.__name__: base_stub,
        weights_stub.__name__: weights_stub,
        config_stub.__name__: config_stub,
        experts_base_stub.__name__: experts_base_stub,
        utils_amx_stub.__name__: utils_amx_stub,
        utils_llamafile_stub.__name__: utils_llamafile_stub,
        utils_moe_kernel_stub.__name__: utils_moe_kernel_stub,
    }
    return pkg_name, modules


def _common_sft_kwargs(**overrides):
    kwargs = {
        "layer_idx": 0,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "hidden_size": 128,
        "moe_intermediate_size": 128,
        "num_gpu_experts": 0,
        "cpuinfer_threads": 4,
        "threadpool_count": 1,
        "weight_path": "/unused",
        "chunked_prefill_size": 32,
        "lora_rank": 8,
        "lora_alpha": 16.0,
        "lora_dropout": 0.0,
        "max_cache_depth": 1,
        "method": "INT8_SFT",
        "group_size": 128,
        "zero_point": False,
        "full_weight_grad": False,
    }
    kwargs.update(overrides)
    return kwargs


class TestSftInt8FullWeightGradGuard(unittest.TestCase):
    def test_direct_sft_factory_and_wrapper_reject_int8_full_weight_grad(self):
        pkg_name, modules = _build_amx_and_experts_env()
        with patch.dict(sys.modules, modules):
            _load_source(f"{pkg_name}.sft.backend", SFT_ROOT / "backend.py")
            amx = _load_source(f"{pkg_name}.sft.amx", SFT_ROOT / "amx.py")
            experts = _load_source(f"{pkg_name}.experts", PYTHON_ROOT / "experts.py")

            for method in ("INT8_SFT", "AMXINT8_SFT", "AMXINT8_SFT_SkipLoRA"):
                with self.subTest(method=method, full_weight_grad=False):
                    wrapper = experts.KTMoEWrapper(
                        **_common_sft_kwargs(
                            mode="sft",
                            gpu_experts_mask=None,
                            method=method,
                            full_weight_grad=False,
                        )
                    )
                    self.assertEqual(wrapper.method, method)
                    self.assertFalse(wrapper._full_weight_grad)

                with self.subTest(method=method, full_weight_grad=True):
                    with self.assertRaisesRegex(ValueError, "frozen-base LoRA only"):
                        experts.KTMoEWrapper(
                            **_common_sft_kwargs(
                                mode="sft",
                                gpu_experts_mask=None,
                                method=method,
                                full_weight_grad=True,
                            )
                        )
                    with self.assertRaisesRegex(ValueError, "frozen-base LoRA only"):
                        amx.AMXSFTMoEWrapper(**_common_sft_kwargs(method=method, full_weight_grad=True))


if __name__ == "__main__":
    unittest.main()
