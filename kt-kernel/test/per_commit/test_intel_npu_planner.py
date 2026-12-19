"""Exercise scheduling invariants without the NPU SDK, device or a loaded KT extension."""

from pathlib import Path
import shutil
import subprocess

import pytest


def test_intel_npu_planner(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++20 compiler")
    root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "planner"
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-I",
            str(root / "operators" / "intel_npu"),
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)
