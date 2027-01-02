# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for shared UE8M0->FP32 conversion across AVX-512, AVX2, and scalar tiers."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]
OPERATORS_DIR = KT_KERNEL_ROOT / "operators"


def _compile_and_run_ue8m0(tmp_path: Path, label: str, extra_flags: list[str]) -> None:
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++ compiler")
    binary = tmp_path / f"test_ue8m0_{label}"
    cmd = [
        compiler,
        "-std=c++20",
        "-O3",
        *extra_flags,
        "-I",
        str(OPERATORS_DIR),
        str(Path(__file__).with_suffix(".cpp")),
        "-o",
        str(binary),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        if "unrecognized" in res.stderr or "not supported" in res.stderr:
            pytest.skip(f"compiler does not support flags {extra_flags}: {res.stderr}")
        raise AssertionError(f"Compilation failed for {label}:\n{res.stderr}")
    subprocess.run([str(binary)], check=True)


def test_ue8m0_avx512_tier(tmp_path):
    _compile_and_run_ue8m0(tmp_path, "avx512f", ["-mavx512f", "-mno-avx512bw", "-mno-avx512vl"])


def test_ue8m0_avx2_tier(tmp_path):
    _compile_and_run_ue8m0(tmp_path, "avx2", ["-mavx2", "-mno-avx512f"])


def test_ue8m0_scalar_tier(tmp_path):
    _compile_and_run_ue8m0(tmp_path, "scalar", ["-mno-avx2", "-mno-avx512f"])


def test_both_mxfp8_headers_use_shared_helper():
    amx_src = (OPERATORS_DIR / "amx" / "mxfp8-moe.hpp").read_text(encoding="utf-8")
    avx2_src = (OPERATORS_DIR / "avx2" / "mxfp8-moe.hpp").read_text(encoding="utf-8")
    for name, src in (("amx/mxfp8-moe.hpp", amx_src), ("avx2/mxfp8-moe.hpp", avx2_src)):
        assert '#include "../ue8m0.hpp"' in src, f"{name} must include shared ue8m0.hpp"
        assert "kt_ue8m0::convert_ue8m0_to_fp32(dst, src, count);" in src, (
            f"{name} must delegate convert_ue8m0_to_fp32 to kt_ue8m0::convert_ue8m0_to_fp32"
        )
