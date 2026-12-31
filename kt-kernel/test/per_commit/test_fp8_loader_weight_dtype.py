"""Regression tests for FP8SafeTensorLoader expert weight dtype validation."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

LOADER_PATH = Path(__file__).resolve().parents[2] / "python" / "utils" / "loader.py"


class _FakeTensor:
    def __init__(self, dtype: str, shape: tuple[int, ...] = (128, 128)):
        self.dtype = dtype
        self.shape = shape

    def dim(self) -> int:
        return len(self.shape)

    def squeeze(self, dim: int) -> _FakeTensor:
        new_shape = list(self.shape)
        if new_shape[dim] == 1:
            new_shape.pop(dim)
        return _FakeTensor(self.dtype, tuple(new_shape))

    def contiguous(self) -> _FakeTensor:
        return self


def _compile_load_experts(fake_torch: SimpleNamespace):
    tree = ast.parse(LOADER_PATH.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "FP8SafeTensorLoader"
    )
    method = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "load_experts"
    )
    fn = copy.deepcopy(method)
    fn.name = "load_experts"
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
    ns = {"torch": fake_torch}
    exec(compile(module, str(LOADER_PATH), "exec"), ns)  # noqa: S102
    return ns["load_experts"]


class _FakeFP8Loader:
    def __init__(
        self,
        tensors: dict[str, _FakeTensor],
        scale_suffix: str = "weight_scale_inv",
        is_per_channel: bool = False,
    ):
        self._tensors = tensors
        self._scale_suffix = scale_suffix
        self._is_per_channel = is_per_channel

    def _get_experts_prefix_candidates(self, base_key: str) -> list[str]:
        return [f"{base_key}.mlp.experts"]

    def _get_proj_names(self) -> tuple[str, str, str]:
        return ("gate_proj", "up_proj", "down_proj")

    def has_tensor(self, key: str) -> bool:
        return key in self._tensors

    def load_tensor(self, key: str, device: str = "cpu") -> _FakeTensor:
        return self._tensors[key]


def _make_tensors(
    weight_dtypes: tuple[str, str, str],
    scale_suffix: str = "weight_scale_inv",
    scale_shape: tuple[int, ...] = (1, 1),
) -> dict[str, _FakeTensor]:
    prefix = "model.layers.0.mlp.experts.0"
    projs = ("gate_proj", "up_proj", "down_proj")
    tensors: dict[str, _FakeTensor] = {}
    for proj, dtype in zip(projs, weight_dtypes):
        tensors[f"{prefix}.{proj}.weight"] = _FakeTensor(dtype, (128, 128))
        tensors[f"{prefix}.{proj}.{scale_suffix}"] = _FakeTensor("float32", scale_shape)
    return tensors


@pytest.mark.parametrize(
    ("weight_dtype", "scale_suffix", "scale_shape", "is_per_channel"),
    [
        ("float8_e4m3fn", "weight_scale_inv", (1, 1), False),
        ("uint8", "weight_scale_inv", (1, 1), False),
        ("float8_e4m3fn", "weight_scale", (128, 1), True),
        ("uint8", "weight_scale", (128,), True),
    ],
)
def test_fp8_loader_accepts_fp8_and_uint8_weights(
    weight_dtype: str,
    scale_suffix: str,
    scale_shape: tuple[int, ...],
    is_per_channel: bool,
):
    fake_torch = SimpleNamespace(uint8="uint8", float8_e4m3fn="float8_e4m3fn")
    load_experts = _compile_load_experts(fake_torch)
    loader = _FakeFP8Loader(
        _make_tensors((weight_dtype, weight_dtype, weight_dtype), scale_suffix, scale_shape),
        scale_suffix=scale_suffix,
        is_per_channel=is_per_channel,
    )

    result = load_experts(loader, "model.layers.0")
    assert [t.dtype for t in result["gate"]] == [weight_dtype]
    assert [t.dtype for t in result["up"]] == [weight_dtype]
    assert [t.dtype for t in result["down"]] == [weight_dtype]
    if is_per_channel:
        assert result["gate_scale"][0].shape == (128,)


@pytest.mark.parametrize("bad_proj_idx", [0, 1, 2])
@pytest.mark.parametrize("bad_dtype", ["float16", "bfloat16", "float32", "int8"])
def test_fp8_loader_rejects_non_fp8_weight_dtypes(bad_proj_idx: int, bad_dtype: str):
    fake_torch = SimpleNamespace(uint8="uint8", float8_e4m3fn="float8_e4m3fn")
    load_experts = _compile_load_experts(fake_torch)
    dtypes = ["float8_e4m3fn", "float8_e4m3fn", "float8_e4m3fn"]
    dtypes[bad_proj_idx] = bad_dtype
    projs = ("gate_proj", "up_proj", "down_proj")
    loader = _FakeFP8Loader(_make_tensors((dtypes[0], dtypes[1], dtypes[2])))

    with pytest.raises(TypeError, match=rf"{projs[bad_proj_idx]}\.weight.*{bad_dtype}"):
        load_experts(loader, "model.layers.0")
