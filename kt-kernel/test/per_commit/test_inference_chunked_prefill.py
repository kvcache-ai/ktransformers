# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks that inference guards and native buffer sizes agree."""

import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")


@pytest.fixture
def wrappers(monkeypatch):
    # Import the real factory and wrappers without loading a compiled extension or checkpoints.
    package = ModuleType("_kt_prefill_test")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "python")]
    ext = ModuleType("kt_kernel_ext")
    ext.moe = ModuleType("kt_kernel_ext.moe")
    ext.moe.MOEConfig = lambda *args: SimpleNamespace(quant_config=SimpleNamespace())
    for name in ("MOE", "AMXInt4_MOE", "Int8_KERNEL_MOE", "AVX2GPTQInt4_MOE", "SYCLGPTQInt4_MOE"):
        setattr(ext.moe, name, lambda config: Mock(config=config))
    ext.kvcache = SimpleNamespace(ggml_type=SimpleNamespace(BF16=0))
    loaders = Mock()
    loaders.GGUFLoader.return_value.get_undequanted_tensor_and_ggml_type.return_value = (torch.empty(1), 0)
    loaders.GPTQSafeTensorLoader.return_value.load_experts.return_value = {
        key: [torch.empty(1, 1)] for key in ("gate", "up", "down", "gate_scale", "up_scale", "down_scale")
    }
    with patch.dict(
        sys.modules,
        {
            package.__name__: package,
            f"{package.__name__}.utils.loader": loaders,
            "kt_kernel": SimpleNamespace(kt_kernel_ext=ext),
            "kt_kernel_ext": ext,
            "kt_kernel_ext.moe": ext.moe,
            "kt_kernel_ext.kvcache": ext.kvcache,
        },
    ):
        experts = importlib.import_module(f"{package.__name__}.experts")
        amx = importlib.import_module(f"{package.__name__}.utils.amx")

    monkeypatch.setattr(experts.BaseMoEWrapper, "_get_cpu_infer", Mock())
    npu_probe = Mock(return_value=None)
    monkeypatch.setattr(amx, "_vnni_npu_requested", npu_probe)
    monkeypatch.setattr(amx, "_xmx_npu_requested", npu_probe)
    monkeypatch.setattr(amx, "_preflight_sycl_device", lambda: None)
    monkeypatch.setattr(amx, "_select_sycl_int4_backend", lambda: ext.moe.SYCLGPTQInt4_MOE)
    monkeypatch.setenv("KT_GPTQ_INT4_BACKEND", "avx2")
    monkeypatch.delenv("KT_GPTQ_DROP_CACHE", raising=False)

    # CPU-only PyTorch builds have no pinned allocator.
    for name in ("zeros", "full"):
        original = getattr(torch, name)

        def cpu_factory(*args, _original=original, **kwargs):
            kwargs.pop("pin_memory", None)
            return _original(*args, **kwargs)

        monkeypatch.setattr(torch, name, cpu_factory)
    return experts.KTMoEWrapper, npu_probe


@pytest.mark.parametrize("method", ["LLAMAFILE", "AMXINT4", "MOE_INT8", "GPTQ_INT4", "SYCL_GPTQ_INT4"])
@pytest.mark.parametrize("chunk, expected", [(-1, 2048), (0, 2048), (512, 512)])
def test_inference_chunked_prefill(wrappers, tmp_path, method, chunk, expected):
    factory, npu_probe = wrappers
    wrapper = factory(
        layer_idx=0,
        num_experts=1,
        num_experts_per_tok=1,
        hidden_size=4,
        moe_intermediate_size=256,
        gpu_experts_mask=None,
        cpuinfer_threads=1,
        threadpool_count=1,
        weight_path=str(tmp_path),
        chunked_prefill_size=chunk,
        method=method,
    )
    assert wrapper.chunked_prefill_size == expected
    if method in ("GPTQ_INT4", "SYCL_GPTQ_INT4"):
        npu_probe.assert_called_once_with(str(tmp_path), (1, 1, 4, 256, expected, 1), None)

    wrapper.load_weights(torch.tensor([0], dtype=torch.int32))
    assert wrapper.moe.config.max_len == expected
    if method == "LLAMAFILE":
        assert wrapper.moe.config.group_max_len == expected

    def forward(qlen):
        hidden = torch.empty(qlen, 4, dtype=torch.bfloat16)
        ids = torch.zeros(qlen, 1, dtype=torch.long)
        return wrapper.forward(hidden, ids, torch.ones(qlen, 1), cuda_stream=0)

    assert forward(1).shape == (1, 4)
    assert forward(expected).shape == (expected, 4)
    with pytest.raises(ValueError, match=rf"qlen \({expected + 1}\) exceeds chunked_prefill_size \({expected}\)"):
        forward(expected + 1)
    assert wrapper.moe.forward_task.call_count == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
