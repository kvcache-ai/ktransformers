# SPDX-License-Identifier: Apache-2.0
import os
import re
import subprocess
from pathlib import Path

from test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="default")

REPO_ROOT = Path(__file__).resolve().parents[3]
KT_KERNEL_DIR = REPO_ROOT / "kt-kernel"
TEST_CPP = Path(__file__).resolve().parent / "test_moe_kernel_int8_int4.cpp"

GGML_STUB = r"""#pragma once
#include <cstdint>
#include <cstring>

typedef uint16_t ggml_fp16_t;
struct ggml_bf16_t {
  uint16_t bits;
};

static inline float ggml_fp16_to_fp32(ggml_fp16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000U) << 16;
  uint32_t exp  = (h >> 10) & 0x1FU;
  uint32_t mant = h & 0x03FFU;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400U) == 0) {
        mant <<= 1;
        exp--;
      }
      mant &= 0x03FFU;
      bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}
"""

ISA_PROBE_CPP = r"""
#include "operators/moe_kernel/la/kernel.hpp"

void probe_ba_bf16(moe_kernel::GemmKernelInt8::BufferA &ba, int m, ggml_bf16_t *s) {
  ba.from_mat(m, s, 0, 1);
}
void probe_ba_fp16(moe_kernel::GemmKernelInt8::BufferA &ba, int m, ggml_fp16_t *s) {
  ba.from_mat(m, s, 0, 1);
}
void probe_ba_fp32(moe_kernel::GemmKernelInt8::BufferA &ba, int m, float *s) {
  ba.from_mat(m, s);
}
void probe_ba_deq(moe_kernel::GemmKernelInt8::BufferA &ba, int m, float *d) {
  ba.to_mat(m, d, 0, 1);
}
void probe_bb_int8_rm(moe_kernel::GemmKernelInt8::BufferB &bb, float *s, int ld, int ith, int nth) {
  bb.from_mat_row_major(s, ld, ith, nth);
}
void probe_bb_int4_bf16(moe_kernel::GemmKernelInt4::BufferB &bb, ggml_bf16_t *s, int ith, int nth) {
  bb.from_mat(s, ith, nth, -1, true);
}
void probe_bb_int4_fp32(moe_kernel::GemmKernelInt4::BufferB &bb, float *s, int ith, int nth) {
  bb.from_mat(s, ith, nth, -1, true);
}
void probe_scale_i8(float *c, int ldc, moe_kernel::GemmKernelInt8::BufferA *ba,
                    moe_kernel::GemmKernelInt8::BufferB *bb, int32_t *bc,
                    int ms, int me, int ns, int ne, bool rm) {
  moe_kernel::GemmKernelInt8::apply_scale(c, ldc, ba, bb, bc, ms, me, ns, ne, rm);
}
"""


def _write_stubs(stub_dir: Path) -> None:
    llama_dir = stub_dir / "llama.cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)
    (llama_dir / "ggml.h").write_text(GGML_STUB)


def _run_sanitizer_build(tmp_path: Path, label: str, extra_flags: list[str]) -> None:
    stub_dir = tmp_path / f"stub_{label}"
    _write_stubs(stub_dir)
    binary = tmp_path / f"test_{label}"
    cmd = [
        "g++",
        "-std=c++17",
        "-O2",
        "-g",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        *extra_flags,
        f"-I{KT_KERNEL_DIR}",
        f"-I{stub_dir}",
        str(TEST_CPP),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    res = subprocess.run([str(binary)], check=True, capture_output=True, text=True, env=env)
    assert "PASS: test_moe_kernel_int8_int4" in res.stdout


def test_avx512_avx2_scalar_functional_and_sanitizers(tmp_path: Path) -> None:
    _run_sanitizer_build(
        tmp_path,
        "avx512",
        ["-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl", "-mfma", "-mf16c"],
    )
    _run_sanitizer_build(
        tmp_path,
        "avx2",
        ["-mavx2", "-mfma", "-mf16c", "-mno-avx512f"],
    )
    _run_sanitizer_build(
        tmp_path,
        "scalar",
        ["-mno-avx2", "-mno-avx512f"],
    )


def test_isa_and_zero_spills(tmp_path: Path) -> None:
    stub_dir = tmp_path / "stub_isa"
    _write_stubs(stub_dir)
    probe_src = tmp_path / "isa_probe.cpp"
    probe_src.write_text(ISA_PROBE_CPP)

    avx512_obj = tmp_path / "probe_avx512.o"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-mavx512f",
            "-mavx512bw",
            "-mavx512dq",
            "-mavx512vl",
            "-mfma",
            "-mf16c",
            f"-I{KT_KERNEL_DIR}",
            f"-I{stub_dir}",
            "-c",
            str(probe_src),
            "-o",
            str(avx512_obj),
        ],
        check=True,
    )
    disasm_512 = subprocess.run(["objdump", "-d", str(avx512_obj)], check=True, capture_output=True, text=True).stdout
    assert "%zmm" in disasm_512, "AVX-512 build must emit ZMM instructions"
    assert "vpgather" not in disasm_512, "AVX-512 build must not contain vpgather instructions"
    zmm_spills = re.findall(r"vmov(?:ap|up|dq)[sd]?\s+[^\n]*%zmm[^\n]*\(%(?:rsp|rbp)\)", disasm_512)
    assert not zmm_spills, f"Found ZMM stack spills in AVX-512 disassembly: {zmm_spills}"

    avx2_obj = tmp_path / "probe_avx2.o"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-mavx2",
            "-mfma",
            "-mf16c",
            f"-I{KT_KERNEL_DIR}",
            f"-I{stub_dir}",
            "-c",
            str(probe_src),
            "-o",
            str(avx2_obj),
        ],
        check=True,
    )
    disasm_256 = subprocess.run(["objdump", "-d", str(avx2_obj)], check=True, capture_output=True, text=True).stdout
    assert "%zmm" not in disasm_256, "AVX2 build must not emit %zmm instructions"
    assert "vpgather" not in disasm_256, "AVX2 build must not contain vpgather instructions"
