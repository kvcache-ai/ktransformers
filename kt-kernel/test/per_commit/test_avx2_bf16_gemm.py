# SPDX-License-Identifier: Apache-2.0
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="default")

KT_KERNEL_DIR = Path(__file__).resolve().parents[2]
CPP_TEST_SRC = Path(__file__).with_name("test_avx2_bf16_gemm.cpp")
GEMM_HEADER = KT_KERNEL_DIR / "operators" / "avx2" / "avx2_bf16_gemm.hpp"

GGML_STUB_HEADER = """\
#pragma once
#include <cstdint>
#include <cstring>

typedef uint16_t ggml_bf16_t;

static inline float GGML_BF16_TO_FP32(ggml_bf16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static inline ggml_bf16_t GGML_FP32_TO_BF16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<ggml_bf16_t>(u >> 16);
}
"""


def _write_stub(tmp_path: Path) -> Path:
    stub_dir = tmp_path / "stubs"
    llama_dir = stub_dir / "llama.cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)
    (llama_dir / "ggml.h").write_text(GGML_STUB_HEADER, encoding="utf-8")
    return stub_dir


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64"), reason="AVX2 test requires x86_64")
def test_avx2_bf16_gemm_correctness_guards_and_mt(tmp_path: Path):
    stub_dir = _write_stub(tmp_path)
    bin_path = tmp_path / "test_avx2_bf16_gemm"

    cmd = [
        "g++",
        "-O3",
        "-mavx2",
        "-mfma",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-I",
        str(KT_KERNEL_DIR),
        "-isystem",
        str(stub_dir),
        str(CPP_TEST_SRC),
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compilation failed:\n{res.stderr}"

    run = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert run.returncode == 0, f"Test failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    assert "PASS: test_avx2_bf16_gemm" in run.stdout


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64"), reason="AVX2 test requires x86_64")
def test_avx2_bf16_gemm_zero_zmm_and_zero_spills(tmp_path: Path):
    stub_dir = _write_stub(tmp_path)
    obj_path = tmp_path / "gemm_isa.o"

    cmd = [
        "g++",
        "-O3",
        "-mavx2",
        "-mfma",
        "-std=c++20",
        "-c",
        "-I",
        str(KT_KERNEL_DIR),
        "-isystem",
        str(stub_dir),
        str(CPP_TEST_SRC),
        "-o",
        str(obj_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Object compilation failed:\n{res.stderr}"

    dis = subprocess.run(["objdump", "-d", str(obj_path)], capture_output=True, text=True)
    assert dis.returncode == 0, f"objdump failed:\n{dis.stderr}"

    zmm_matches = re.findall(r"\bzmm[0-9]+\b", dis.stdout)
    assert not zmm_matches, f"Forbidden ZMM register usage in AVX2 kernel: {zmm_matches[:10]}"

    # Verify each specialized microkernel compiles with zero YMM stack spills.
    for sym in (
        "gemm_bf16_micro_1x8",
        "gemm_bf16_micro_2x4",
        "gemm_bf16_micro_3x3",
        "gemm_bf16_micro_4x2",
        "gemm_bf16_micro_5x2",
    ):
        m = re.search(rf"^[0-9a-f]+ <[^>]*{sym}[^>]*>:\n(.*?)(?:\n\n|\Z)", dis.stdout, re.MULTILINE | re.DOTALL)
        assert m is not None, f"Symbol {sym} not found in objdump output"
        spills = re.findall(r"vmov[au]p[sd][^\n]*\(%r[bs]p\)", m.group(1))
        assert not spills, f"YMM stack spills detected in {sym}: {spills}"


@pytest.mark.skipif(platform.machine() not in ("x86_64", "AMD64"), reason="AVX2 test requires x86_64")
def test_avx2_bf16_gemm_asan_ubsan(tmp_path: Path):
    stub_dir = _write_stub(tmp_path)
    bin_path = tmp_path / "test_avx2_bf16_gemm_san"

    cmd = [
        "g++",
        "-O2",
        "-g",
        "-mavx2",
        "-mfma",
        "-std=c++20",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        "-I",
        str(KT_KERNEL_DIR),
        "-isystem",
        str(stub_dir),
        str(CPP_TEST_SRC),
        "-o",
        str(bin_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Sanitizer compilation failed:\n{res.stderr}"

    env = os.environ.copy()
    env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env)
    assert run.returncode == 0, f"Sanitizer run failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}"
    assert "PASS: test_avx2_bf16_gemm" in run.stdout
