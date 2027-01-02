# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for AMX / AVX-512 VNNI SmallKGroup signed INT4 MoE kernels."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="default")

KT_ROOT = Path(__file__).resolve().parents[2]


def _read_cpu_flags() -> set[str]:
    try:
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return set()
    flags: set[str] = set()
    for line in info.splitlines():
        if line.startswith("flags"):
            _, _, rhs = line.partition(":")
            flags.update(rhs.split())
            break
    return flags


def _write_minimal_stubs(stub_dir: Path) -> None:
    (stub_dir / "llama.cpp").mkdir(parents=True, exist_ok=True)
    (stub_dir / "llamafile").mkdir(parents=True, exist_ok=True)
    (stub_dir / "hwloc.h").write_text(
        "#pragma once\n"
        "typedef int hwloc_topology_t;\n"
        "struct hwloc_obj { int* nodeset; };\n"
        "typedef struct hwloc_obj* hwloc_obj_t;\n"
        "#define HWLOC_OBJ_NUMANODE 0\n"
        "#define HWLOC_MEMBIND_BIND 0\n"
        "#define HWLOC_MEMBIND_THREAD 0\n"
        "#define HWLOC_MEMBIND_STRICT 0\n"
        "#define HWLOC_MEMBIND_BYNODESET 0\n"
        "static inline int hwloc_topology_init(hwloc_topology_t*) { return 0; }\n"
        "static inline int hwloc_topology_load(hwloc_topology_t) { return 0; }\n"
        "static inline void hwloc_topology_destroy(hwloc_topology_t) {}\n"
        "static inline hwloc_obj_t hwloc_get_obj_by_type(hwloc_topology_t, int, unsigned) { return nullptr; }\n"
        "static inline int hwloc_set_membind(hwloc_topology_t, const void*, int, int) { return 0; }\n"
    )
    (stub_dir / "numa.h").write_text(
        "#pragma once\n"
        "struct bitmask { int dummy; };\n"
        "static inline int numa_node_of_cpu(int) { return 0; }\n"
        "static inline int numa_num_configured_nodes(void) { return 1; }\n"
        "static inline bitmask* numa_bitmask_alloc(unsigned) { static bitmask m{0}; return &m; }\n"
        "static inline void numa_bitmask_setbit(bitmask*, unsigned) {}\n"
        "static inline void numa_bind(bitmask*) {}\n"
        "static inline void numa_bitmask_free(bitmask*) {}\n"
    )
    (stub_dir / "ggml.h").write_text(
        "#pragma once\n"
        "#include <algorithm>\n"
        "#include <cmath>\n"
        "#include <cstdint>\n"
        "#include <cstring>\n"
        "typedef uint16_t ggml_bf16_t;\n"
        "typedef uint16_t ggml_fp16_t;\n"
        "typedef uint16_t ggml_half;\n"
        "enum ggml_type {\n"
        "  GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8,\n"
        "  GGML_TYPE_Q4_K = 12, GGML_TYPE_Q8_K = 15, GGML_TYPE_BF16 = 30, GGML_TYPE_MXFP4 = 39\n"
        "};\n"
        "struct block_q4_0 { ggml_half d; uint8_t qs[16]; };\n"
        "struct block_q4_K { ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qs[128]; };\n"
        "struct block_q8_0 { ggml_half d; int8_t qs[32]; };\n"
        "struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };\n"
        "struct ggml_init_params { size_t mem_size; void* mem_buffer; bool no_alloc; };\n"
        "static inline void* ggml_init(ggml_init_params) { return nullptr; }\n"
        "static inline float ggml_bf16_to_fp32(ggml_bf16_t h) {\n"
        "  uint32_t b = static_cast<uint32_t>(h) << 16;\n"
        "  float f; std::memcpy(&f, &b, 4); return f;\n"
        "}\n"
        "static inline ggml_bf16_t ggml_fp32_to_bf16(float f) {\n"
        "  uint32_t b; std::memcpy(&b, &f, 4);\n"
        "  uint32_t r = 0x7FFFu + ((b >> 16) & 1u);\n"
        "  return static_cast<ggml_bf16_t>((b + r) >> 16);\n"
        "}\n"
        "static inline void ggml_bf16_to_fp32_row(const ggml_bf16_t* src, float* dst, int64_t n) {\n"
        "  for (int64_t i = 0; i < n; ++i) dst[i] = ggml_bf16_to_fp32(src[i]);\n"
        "}\n"
        "#define MAX(a, b) ((a) > (b) ? (a) : (b))\n"
        "#define MIN(a, b) ((a) < (b) ? (a) : (b))\n"
        "#define QK4_0 32\n"
        "#define QK8_0 32\n"
        "#define QK_K 256\n"
        "#define K_SCALE_SIZE 12\n"
        "#define GGML_BF16_TO_FP32(x) ggml_bf16_to_fp32(x)\n"
        "#define GGML_FP32_TO_BF16(x) ggml_fp32_to_bf16(x)\n"
        "#define GGML_FP32_TO_FP16(x) ((ggml_fp16_t)(0))\n"
    )
    (stub_dir / "llama.cpp" / "ggml.h").write_text('#include "../ggml.h"\n')
    (stub_dir / "llama.cpp" / "ggml-impl.h").write_text(
        "#pragma once\n"
        '#include "ggml.h"\n'
        "static inline float ggml_compute_fp16_to_fp32(ggml_fp16_t h) {\n"
        "  uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;\n"
        "  uint32_t exp = (h >> 10) & 0x1Fu;\n"
        "  uint32_t mant = h & 0x3FFu;\n"
        "  uint32_t f = sign | ((exp + 112u) << 23) | (mant << 13);\n"
        "  float out; std::memcpy(&out, &f, 4); return out;\n"
        "}\n"
        "#define GGML_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)\n"
    )
    (stub_dir / "llama.cpp" / "ggml-quants.h").write_text(
        "#pragma once\n"
        '#include "ggml.h"\n'
        "static inline void quantize_row_q8_0(const float*, block_q8_0*, int64_t) {}\n"
        "static inline void quantize_row_q8_K(const float*, block_q8_K*, int64_t) {}\n"
        "static inline void dequantize_row_q4_0(const block_q4_0*, float*, int64_t) {}\n"
        "static inline void dequantize_row_q4_K(const block_q4_K*, float*, int64_t) {}\n"
        "static inline void ggml_vec_dot_q4_0_q8_0(int, float*, size_t, const void*, size_t, const void*, size_t, int) {}\n"
        "static inline void ggml_vec_dot_q4_K_q8_K(int, float*, size_t, const void*, size_t, const void*, size_t, int) {}\n"
    )
    (stub_dir / "llamafile" / "sgemm.h").write_text(
        "#pragma once\n"
        "static inline bool llamafile_sgemm(int, int, int, const void*, int, const void*, int, void*, int, int, int, int, int, int) {\n"
        "  return false;\n"
        "}\n"
    )
    (stub_dir / "shm_stub.cpp").write_text(
        '#include "cpu_backend/shared_mem_buffer.h"\n'
        "SharedMemBuffer::SharedMemBuffer() = default;\n"
        "SharedMemBuffer::~SharedMemBuffer() = default;\n"
    )


def test_amx_small_kgroup_int4_correctness_and_isa(tmp_path: Path) -> None:
    if shutil.which("g++") is None:
        pytest.skip("g++ not found")

    cpu_flags = _read_cpu_flags()
    has_vnni = "avx512_vnni" in cpu_flags or "avx512vnni" in cpu_flags
    if not ({"avx512f", "avx512bw"}.issubset(cpu_flags) and has_vnni):
        pytest.skip("requires AVX-512F + AVX-512BW + AVX-512VNNI")

    stub_dir = tmp_path / "stubs"
    _write_minimal_stubs(stub_dir)

    extra_flags: list[str] = []
    for cpu_name, cc_flag in (
        ("avx512dq", "-mavx512dq"),
        ("avx512vl", "-mavx512vl"),
        ("avx512_bf16", "-mavx512bf16"),
        ("avx512bf16", "-mavx512bf16"),
        ("amx_tile", "-mamx-tile"),
        ("amx_int8", "-mamx-int8"),
        ("amx_bf16", "-mamx-bf16"),
    ):
        if cpu_name in cpu_flags and cc_flag not in extra_flags:
            extra_flags.append(cc_flag)

    exe = tmp_path / "test_amx_small_kgroup_int4"
    cmd = [
        "g++",
        "-O3",
        "-mavx512f",
        "-mavx512bw",
        "-mavx512vnni",
        *extra_flags,
        "-std=c++20",
        "-I",
        str(KT_ROOT),
        "-isystem",
        str(stub_dir),
        str(KT_ROOT / "test/per_commit/test_amx_small_kgroup_int4.cpp"),
        str(stub_dir / "shm_stub.cpp"),
        "-o",
        str(exe),
    ]
    subprocess.run(cmd, check=True)

    if {"amx_tile", "amx_int8"}.issubset(cpu_flags):
        disasm = subprocess.check_output(["objdump", "-d", str(exe)], text=True)
        assert "tdpbssd" in disasm, "Expected AMX tdpbssd instruction in AMX small-kgroup kernel"

    # Test both AMX-enabled and forced AVX-512 VNNI fallback paths.
    for amx_flag in ("1", "0"):
        env = os.environ.copy()
        env["KT_K2_INT4_KGROUP_AMX"] = amx_flag
        res = subprocess.run([str(exe), "1", "1", "1"], env=env, check=True, capture_output=True, text=True)
        assert "PASS: test_amx_small_kgroup_int4" in res.stdout
