# SPDX-License-Identifier: Apache-2.0
"""Regression tests for .kt filename parsing and fail-closed weight comparison."""

import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="default")

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/compare_weights.py"
spec = importlib.util.spec_from_file_location("compare_weights_test", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _write_kt(root: Path, layer: int, numa: int, filename: str, data: bytes) -> None:
    folder = root / f"_layer_{layer}" / f"_numa_{numa}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / filename).write_bytes(data)


def _make_tree(
    root: Path,
    prefix: str,
    quant: bytes,
    scale: float,
    *,
    projs=("down", "gate", "up"),
    bwd: bool = False,
    numa: int = 0,
) -> None:
    suffix = "_bwd" if bwd else ""
    scale_bytes = struct.pack("<f", scale)
    for proj in projs:
        _write_kt(root, 0, numa, f"{prefix}_{proj}{suffix}_0_{len(quant)}Byte_quant_.kt", quant)
        _write_kt(root, 0, numa, f"{prefix}_{proj}{suffix}_0_{len(scale_bytes)}Byte_scale_.kt", scale_bytes)


def test_load_kt_weights_parses_moe_and_backward_files(tmp_path):
    root = tmp_path / "kt"
    quant = b"\x01\x02\x03\x04"
    scale = struct.pack("<f", 0.5)
    _write_kt(root, 2, 1, "MOE_INT8_gate_0_4Byte_quant_.kt", quant)
    _write_kt(root, 2, 1, "MOE_INT8_gate_0_4Byte_scale_.kt", scale)
    _write_kt(root, 2, 1, "MOE_INT8_down_1_4Byte_quant_.kt", quant)
    _write_kt(root, 2, 1, "INT4_down_bwd_1_4Byte_quant_.kt", quant)
    _write_kt(root, 2, 1, "INT4_down_bwd_1_4Byte_scale_.kt", scale)
    _write_kt(root, 2, 1, "INT8_up_0_4Byte_quant_.kt", quant)

    weights = module.load_kt_weights(str(root))

    assert sorted(weights) == [
        "blk.2.ffn_down_bwd_exps.1.numa.1.scale",
        "blk.2.ffn_down_bwd_exps.1.numa.1.weight",
        "blk.2.ffn_down_exps.1.numa.1.weight",
        "blk.2.ffn_gate_exps.0.numa.1.scale",
        "blk.2.ffn_gate_exps.0.numa.1.weight",
        "blk.2.ffn_up_exps.0.numa.1.weight",
    ]
    weight = weights["blk.2.ffn_gate_exps.0.numa.1.weight"]
    assert weight.dtype == np.int8
    assert weight.tolist() == [1, 2, 3, 4]
    assert weights["blk.2.ffn_gate_exps.0.numa.1.scale"].dtype == np.float32
    assert weights["blk.2.ffn_down_bwd_exps.1.numa.1.weight"].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize("prefix", ["INT4", "INT8", "MOE_INT4", "MOE_INT8"])
def test_compare_kt_weights_detects_value_mismatch(tmp_path, prefix):
    left = tmp_path / "left"
    right = tmp_path / "right"
    _make_tree(left, prefix, b"\x01\x02\x03\x04", 0.5)
    _make_tree(right, prefix, b"\x01\x02\x03\x09", 0.25)

    left_weights = module.load_kt_weights(str(left))
    right_weights = module.load_kt_weights(str(right))

    match, diffs = module.compare_weights(left_weights, module.load_kt_weights(str(left)))
    assert match is True
    assert diffs == {}

    match, diffs = module.compare_weights(left_weights, right_weights)
    assert match is False
    for proj in ("down", "gate", "up"):
        assert diffs[f"blk.0.ffn_{proj}_exps.0.weight"]["status"] == "value_mismatch"
        assert diffs[f"blk.0.ffn_{proj}_exps.0.scale"]["status"] == "value_mismatch"


def test_compare_moe_kt_concatenates_numa_and_detects_mismatch(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    for root in (left, right):
        _write_kt(root, 0, 0, "MOE_INT4_gate_0_4Byte_quant_.kt", b"\x01\x02\x03\x04")
        _write_kt(root, 0, 1, "MOE_INT4_gate_0_4Byte_quant_.kt", b"\x05\x06\x07\x08")
    _write_kt(right, 0, 1, "MOE_INT4_gate_0_4Byte_quant_.kt", b"\x05\x06\x07\x09")

    left_weights = module.load_kt_weights(str(left))
    assert sorted(left_weights) == [
        "blk.0.ffn_gate_exps.0.numa.0.weight",
        "blk.0.ffn_gate_exps.0.numa.1.weight",
    ]
    match, diffs = module.compare_weights(left_weights, module.load_kt_weights(str(right)))

    assert match is False
    assert diffs["blk.0.ffn_gate_exps.0.weight"]["status"] == "value_mismatch"
    assert diffs["blk.0.ffn_gate_exps.0.weight"]["max_diff"] == 1.0


def test_compare_backward_projection_mismatch(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    _make_tree(left, "INT8", b"\x01\x02\x03\x04", 0.5, projs=("gate",), bwd=True)
    _make_tree(right, "INT8", b"\x09\x08\x07\x06", 0.75, projs=("gate",), bwd=True)

    match, diffs = module.compare_weights(module.load_kt_weights(str(left)), module.load_kt_weights(str(right)))

    assert match is False
    assert diffs["blk.0.ffn_gate_bwd_exps.0.weight"]["status"] == "value_mismatch"
    assert diffs["blk.0.ffn_gate_bwd_exps.0.scale"]["status"] == "value_mismatch"


def test_cross_format_safetensors_kt_matches_and_detects_changes(tmp_path):
    from safetensors.numpy import save_file

    safetensor_dir = tmp_path / "safetensors"
    safetensor_dir.mkdir()
    save_file(
        {
            "blk.0.ffn_down_exps.0.weight": np.frombuffer(b"\x01\x02\x03\x04", dtype=np.int8),
            "blk.0.ffn_down_exps.0.scale": np.array([0.5], dtype=np.float32),
        },
        str(safetensor_dir / "model.safetensors"),
    )
    safetensor_weights = module.load_safetensor_weights(str(safetensor_dir))

    same_kt = tmp_path / "same_kt"
    _make_tree(same_kt, "MOE_INT4", b"\x01\x02\x03\x04", 0.5, projs=("down",))
    match, diffs = module.compare_weights(safetensor_weights, module.load_kt_weights(str(same_kt)))
    assert match is True
    assert diffs == {}

    changed_kt = tmp_path / "changed_kt"
    _make_tree(changed_kt, "MOE_INT4", b"\x01\x02\x03\x05", 0.5, projs=("down",))
    match, diffs = module.compare_weights(safetensor_weights, module.load_kt_weights(str(changed_kt)))
    assert match is False
    assert diffs["blk.0.ffn_down_exps.0.weight"]["status"] == "value_mismatch"


def test_unrecognized_kt_filename_fails_loudly(tmp_path):
    bad = tmp_path / "bad"
    _write_kt(bad, 0, 0, "INT4_down_0_4Byte_quant.kt", b"\x01\x02\x03\x04")

    with pytest.raises(ValueError, match="Unsupported .kt weight filename"):
        module.load_kt_weights(str(bad))


def test_main_reports_unrecognized_kt_file(tmp_path, monkeypatch, capsys):
    for name in ("left", "right"):
        _write_kt(tmp_path / name, 0, 0, "weights.kt", b"\x01")
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_weights.py", "--path1", str(tmp_path / "left"), "--path2", str(tmp_path / "right")],
    )

    assert module.main() == 1
    output = capsys.readouterr().out
    assert "Unsupported .kt weight filename" in output
    assert "All weights match!" not in output


def test_compare_rejects_empty_weight_sets():
    match, diffs = module.compare_weights({}, {})

    assert match is False
    assert diffs == {"__comparison__": {"status": "no_comparable_weights"}}


def test_compare_rejects_unparseable_keys():
    weights = {"blk.0.ffn_down_exps.bad.weight": np.arange(4, dtype=np.int8)}

    with pytest.raises(ValueError, match="Unsupported weight key format"):
        module.compare_weights(weights, {})


def test_quant_dtype_ignores_scale_in_directory_name(tmp_path):
    root = tmp_path / "scale_dataset"
    _write_kt(root, 0, 0, "INT4_down_0_4Byte_quant_.kt", b"\x00\x00\x80\x3f")

    tensor = module.load_kt_weights(str(root))["blk.0.ffn_down_exps.0.numa.0.weight"]

    assert tensor.dtype == np.int8
    assert tensor.tolist() == [0, 0, -128, 63]
