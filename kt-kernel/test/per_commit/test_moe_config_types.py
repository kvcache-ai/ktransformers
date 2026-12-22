"""Compile the real GeneralMOEConfig header and exercise its llamafile type guard."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="default")


def test_moe_config_type_defaults_and_validation(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++20 compiler")
    root = Path(__file__).resolve().parents[2]
    if not (root.parent / "third_party" / "llama.cpp" / "ggml.h").is_file():
        pytest.skip("requires the third_party/llama.cpp submodule")
    binary = tmp_path / "moe_config_types"
    result = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-I",
            str(root / "operators"),
            "-I",
            str(root.parent / "third_party" / "llama.cpp"),
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        if "numa.h" in result.stderr or "hwloc.h" in result.stderr:
            pytest.skip(
                "requires libnuma and hwloc headers to include operators/common.hpp"
            )
        pytest.fail(result.stderr)
    subprocess.run([str(binary)], check=True)
