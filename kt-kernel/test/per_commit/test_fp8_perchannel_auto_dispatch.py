"""Regression tests for auto-detected per-channel FP8 dispatch in NativeMoEWrapper."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

AMX_PATH = Path(__file__).resolve().parents[2] / "python" / "utils" / "amx.py"


class _FakeTensor:
    def __init__(self, dtype: str = "float32", shape: tuple[int, ...] = (128,)):
        self.dtype = dtype
        self.shape = shape

    def data_ptr(self) -> int:
        return 1

    def to(self, dtype: str) -> _FakeTensor:
        return _FakeTensor(dtype, self.shape)

    def contiguous(self) -> _FakeTensor:
        return self


class _FakeQuantConfig:
    def __init__(self):
        self.bits = None
        self.group_size = None
        self.zero_point = None
        self.per_channel = False


class _FakeMOEConfig:
    def __init__(self, *args, **kwargs):
        self.quant_config = _FakeQuantConfig()
        self.pool = None
        self.max_len = None
        self.swiglu_limit = 0.0
        self.gate_projs = None
        self.up_projs = None
        self.down_projs = None
        self.gate_scales = None
        self.up_scales = None
        self.down_scales = None


class _FakeBackend:
    def __init__(self, name: str):
        self.name = name
        self.configs: list[_FakeMOEConfig] = []

    def __call__(self, config: _FakeMOEConfig):
        self.configs.append(config)
        return SimpleNamespace(name=self.name, config=config, load_weights_task=lambda _: None)


class _FakeLoader:
    def __init__(self, per_channel: bool):
        self._per_channel = per_channel

    def is_per_channel(self) -> bool:
        return self._per_channel

    def load_experts(self, base_key: str):
        scale_shape = (128,) if self._per_channel else (1, 1)
        return {
            "gate": [_FakeTensor("float8_e4m3fn", (128, 128))],
            "up": [_FakeTensor("float8_e4m3fn", (128, 128))],
            "down": [_FakeTensor("float8_e4m3fn", (128, 128))],
            "gate_scale": [_FakeTensor("float32", scale_shape)],
            "up_scale": [_FakeTensor("float32", scale_shape)],
            "down_scale": [_FakeTensor("float32", scale_shape)],
        }

    def close_all_handles(self):
        pass


def _compile_load_weights(
    *,
    has_fp8_support: bool = True,
    has_fp8_perchannel_support: bool = True,
):
    tree = ast.parse(AMX_PATH.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "NativeMoEWrapper"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "load_weights"
    )
    fn = copy.deepcopy(method)
    fn.name = "load_weights"
    module = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                fn,
            ],
            type_ignores=[],
        )
    )
    amx_fp8 = _FakeBackend("AMXFP8_MOE")
    avx2_fp8 = _FakeBackend("AVX2FP8_MOE")
    amx_pc = _FakeBackend("AMXFP8PerChannel_MOE")
    fake_torch = SimpleNamespace(
        float32="float32",
        bfloat16="bfloat16",
        uint8="uint8",
        int32="int32",
    )
    fake_cls = SimpleNamespace(_native_loader_cache=None)
    ns = {
        "torch": fake_torch,
        "os": SimpleNamespace(getenv=lambda *_: None),
        "NativeMoEWrapper": fake_cls,
        "GeneralMOEConfig": _FakeMOEConfig,
        "MOEConfig": _FakeMOEConfig,
        "QuantConfig": _FakeQuantConfig,
        "cpuinfer_ext": SimpleNamespace(moe=SimpleNamespace(MOEConfig=_FakeMOEConfig)),
        "_HAS_FP8_SUPPORT": has_fp8_support,
        "_HAS_FP8_PERCHANNEL_SUPPORT": has_fp8_perchannel_support,
        "AMXFP8_MOE": amx_fp8,
        "AVX2FP8_MOE": avx2_fp8,
        "AMXFP8PerChannel_MOE": amx_pc if has_fp8_perchannel_support else None,
        "print": lambda *args, **kwargs: None,
    }
    exec(compile(module, str(AMX_PATH), "exec"), ns)  # noqa: S102
    return ns["load_weights"], amx_fp8, avx2_fp8, amx_pc


def _make_wrapper(per_channel: bool, swiglu_limit: float = 0.0):
    return SimpleNamespace(
        method="FP8",
        loader=_FakeLoader(per_channel),
        weight_path="/tmp/fake-model",
        layer_idx=0,
        num_experts=1,
        num_experts_per_tok=1,
        hidden_size=128,
        moe_intermediate_size=128,
        gpu_experts_mask=_FakeTensor("int64", (1,)),
        cpu_infer=SimpleNamespace(
            backend_=object(),
            submit_with_cuda_stream=None,
            submit=lambda _: None,
            sync=lambda: None,
        ),
        chunked_prefill_size=128,
        threadpool_count=1,
        swiglu_limit=swiglu_limit,
        moe=None,
    )


def test_fp8_method_dispatches_per_channel_loader_to_per_channel_backend():
    load_weights, amx_fp8, avx2_fp8, amx_pc = _compile_load_weights(
        has_fp8_support=True, has_fp8_perchannel_support=True
    )
    wrapper = _make_wrapper(per_channel=True)

    load_weights(wrapper, _FakeTensor("int64", (1,)))

    assert wrapper.moe.name == "AMXFP8PerChannel_MOE"
    assert len(amx_pc.configs) == 1
    assert amx_pc.configs[0].quant_config.bits == 8
    assert amx_pc.configs[0].quant_config.per_channel is True
    assert amx_pc.configs[0].quant_config.zero_point is False
    assert amx_pc.configs[0].quant_config.group_size is None
    assert amx_fp8.configs == []
    assert avx2_fp8.configs == []


def test_fp8_method_rejects_per_channel_loader_when_backend_unavailable():
    load_weights, amx_fp8, avx2_fp8, amx_pc = _compile_load_weights(
        has_fp8_support=True, has_fp8_perchannel_support=False
    )
    wrapper = _make_wrapper(per_channel=True)

    with pytest.raises(RuntimeError, match="FP8_PERCHANNEL backend is not available"):
        load_weights(wrapper, _FakeTensor("int64", (1,)))

    assert amx_fp8.configs == []
    assert avx2_fp8.configs == []
    assert amx_pc.configs == []


def test_fp8_method_rejects_swiglu_limit_for_per_channel_loader():
    load_weights, amx_fp8, avx2_fp8, amx_pc = _compile_load_weights(
        has_fp8_support=True, has_fp8_perchannel_support=True
    )
    wrapper = _make_wrapper(per_channel=True, swiglu_limit=7.0)

    with pytest.raises(ValueError, match="per-channel"):
        load_weights(wrapper, _FakeTensor("int64", (1,)))

    assert amx_fp8.configs == []
    assert avx2_fp8.configs == []
    assert amx_pc.configs == []


@pytest.mark.parametrize(
    ("has_fp8_support", "expected_name"),
    [(True, "AMXFP8_MOE"), (False, "AVX2FP8_MOE")],
)
def test_fp8_method_keeps_blockwise_dispatch(has_fp8_support: bool, expected_name: str):
    load_weights, amx_fp8, avx2_fp8, amx_pc = _compile_load_weights(
        has_fp8_support=has_fp8_support, has_fp8_perchannel_support=True
    )
    wrapper = _make_wrapper(per_channel=False)

    load_weights(wrapper, _FakeTensor("int64", (1,)))

    assert wrapper.moe.name == expected_name
    target = amx_fp8 if has_fp8_support else avx2_fp8
    assert len(target.configs) == 1
    assert target.configs[0].quant_config.group_size == 128
    assert target.configs[0].quant_config.per_channel is False
    assert amx_pc.configs == []
