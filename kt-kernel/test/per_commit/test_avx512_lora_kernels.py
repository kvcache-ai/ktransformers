# SPDX-License-Identifier: Apache-2.0
"""Per-commit correctness, zero-spill ISA, and ASan+UBSan test for AVX-512 BF16 LoRA kernels."""

import os
import re
import subprocess
from pathlib import Path

from test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="default")

KT_KERNEL_DIR = Path(__file__).resolve().parents[2]
CPP_TEST = KT_KERNEL_DIR / "test" / "per_commit" / "test_avx512_lora_kernels.cpp"
HEADER_REL = "operators/amx/la/avx_kernels.hpp"

AVX512_FLAGS = ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512bf16", "-mfma"]


def _write_minimal_ggml_stub(stub_dir: Path) -> Path:
    llama_dir = stub_dir / "llama.cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)
    stub_h = llama_dir / "ggml-impl.h"
    stub_h.write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <cstring>\n"
        "typedef uint16_t ggml_bf16_t;\n"
        "static inline float GGML_BF16_TO_FP32(ggml_bf16_t v) {\n"
        "  uint32_t u = static_cast<uint32_t>(v) << 16;\n"
        "  float f; std::memcpy(&f, &u, sizeof(f)); return f;\n"
        "}\n"
        "static inline ggml_bf16_t GGML_FP32_TO_BF16(float f) {\n"
        "  uint32_t u; std::memcpy(&u, &f, sizeof(u));\n"
        "  u += 0x7FFFu + ((u >> 16) & 1u);\n"
        "  return static_cast<ggml_bf16_t>(u >> 16);\n"
        "}\n",
        encoding="utf-8",
    )
    return stub_dir


def test_avx512_lora_kernels_correctness_and_guards(tmp_path: Path) -> None:
    stub_dir = _write_minimal_ggml_stub(tmp_path / "stubs")
    bin_path = tmp_path / "test_avx512_lora_kernels"
    cmd = [
        "g++",
        "-O3",
        "-std=c++20",
        "-Wall",
        "-Wextra",
        "-Werror",
        *AVX512_FLAGS,
        f"-I{KT_KERNEL_DIR}",
        f"-I{stub_dir}",
        str(CPP_TEST),
        "-o",
        str(bin_path),
    ]
    subprocess.run(cmd, check=True)
    res = subprocess.run([str(bin_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PASS test_avx512_lora_kernels" in res.stdout


def test_avx512_lora_kernels_zero_spills_and_no_dq_objdump(tmp_path: Path) -> None:
    stub_dir = _write_minimal_ggml_stub(tmp_path / "stubs")
    driver_cpp = tmp_path / "driver.cpp"
    driver_cpp.write_text(
        "#define CPUINFER_BACKEND_H\n"
        "#include <immintrin.h>\n"
        '#include "operators/amx/la/avx_kernels.hpp"\n'
        "void instantiate_all(const ggml_bf16_t* a, const ggml_bf16_t* w, const ggml_bf16_t* wt,\n"
        "                     const float* f, float* o1, float* o2, float* o3, ggml_bf16_t* ob) {\n"
        "  avx::lora_bf16_matmul_t4r4(a, w, o1, 64, 2048, 16);\n"
        "  avx::lora_bf16_matmul_t4r4(a, w, o1, 1, 2048, 16);\n"
        "  avx::lora_bf16_matmul_t4r4(a, w, o1, 2, 2048, 16);\n"
        "  avx::lora_bf16_matmul_t4r4(a, w, o1, 3, 2048, 16);\n"
        "  avx::lora_fp32_bf16_fused_add(f, w, ob, 64, 16, 2048, 0.5f);\n"
        "  avx::lora_fp32_bf16_fused_add(f, w, ob, 1, 16, 2048, 0.5f);\n"
        "  avx::lora_fp32_bf16_fused_add(f, w, ob, 2, 16, 2048, 0.5f);\n"
        "  avx::lora_fp32_bf16_fused_add_wt(f, wt, ob, 64, 16, 2048, 0.5f);\n"
        "  avx::lora_fp32_bf16_fused_add_transposed(f, wt, ob, 64, 16, 2048, 0.5f);\n"
        "  avx::lora_backward_matmul_transposed(a, w, o1, 64, 2048, 16);\n"
        "  avx::lora_backward_du_rank8_matmat(f, w, o2, 64, 2048);\n"
        "  avx::lora_backward_du_rank8_matmat(f, w, o2, 1, 2048);\n"
        "  avx::lora_backward_dx_rank8_matmat(o1, w, o3, 64, 2048, 0.5f);\n"
        "  avx::lora_backward_dx_rank8_matmat(o1, w, o3, 1, 2048, 0.5f);\n"
        "  avx::lora_backward_da_rank8_matmat(a, nullptr, o1, o2, 64, 2048, 0.5f, true);\n"
        "  avx::lora_backward_db_rank8_matmat(o1, f, o2, 64, 2048, 0.5f, true);\n"
        "  avx::lora_backward_db_rank8_matmat_bf16(o1, a, o2, 64, 2048, 0.5f, true);\n"
        "}\n",
        encoding="utf-8",
    )
    obj_path = tmp_path / "driver.o"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++20",
            "-c",
            *AVX512_FLAGS,
            f"-I{KT_KERNEL_DIR}",
            f"-I{stub_dir}",
            str(driver_cpp),
            "-o",
            str(obj_path),
        ],
        check=True,
    )
    dis = subprocess.run(["objdump", "-d", str(obj_path)], check=True, capture_output=True, text=True).stdout

    # Ensure zero AVX-512DQ-only instructions (must compile with pure AVX-512F/BW/VL/BF16).
    assert "vextractf32x8" not in dis, "Found AVX-512DQ-only vextractf32x8 instruction"

    # Verify zero ZMM stack spills on hot micro-kernels.
    spill_re = re.compile(r"vmov(?:aps|ups|apd|upd)\s+%zmm[0-9]+,.*%rsp")
    zero_spill_targets = (
        "lora_bf16_gemm_tile",
        "lora_bf16_gemm_1x8",
        "lora_fused_add_wt_8x32",
        "lora_fused_add_wt_panel64",
        "lora_backward_du_rank8_matmat",
        "lora_backward_dx_rank8_matmat",
        "lora_backward_da_rank8_matmat",
        "lora_backward_db_rank8_impl",
    )
    fn_spills: dict[str, int] = {}
    cur_fn = ""
    for line in dis.splitlines():
        if re.match(r"^000000000000[0-9a-f]+ <.+>:", line):
            cur_fn = line.split("<", 1)[1].split(">", 1)[0]
            fn_spills.setdefault(cur_fn, 0)
        elif cur_fn and spill_re.search(line):
            fn_spills[cur_fn] += 1

    checked = 0
    for fn, spills in fn_spills.items():
        if any(t in fn for t in zero_spill_targets):
            checked += 1
            assert spills == 0, f"Detected {spills} ZMM stack spills in {fn}"
    assert checked >= 10, f"Expected at least 10 checked zero-spill symbols, found {checked}"


def test_avx512_lora_kernels_asan_ubsan(tmp_path: Path) -> None:
    stub_dir = _write_minimal_ggml_stub(tmp_path / "stubs")
    bin_path = tmp_path / "test_avx512_lora_kernels_san"
    cmd = [
        "g++",
        "-O2",
        "-g",
        "-std=c++20",
        "-fsanitize=address,undefined",
        "-fno-omit-frame-pointer",
        *AVX512_FLAGS,
        f"-I{KT_KERNEL_DIR}",
        f"-I{stub_dir}",
        str(CPP_TEST),
        "-o",
        str(bin_path),
    ]
    subprocess.run(cmd, check=True)
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    res = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env)
    assert res.returncode == 0, f"stdout:\n{res.stdout}\nstderr:\n{res.stderr}"
    assert "PASS test_avx512_lora_kernels" in res.stdout
