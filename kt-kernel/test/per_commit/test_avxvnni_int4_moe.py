# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for AVX-VNNI-256 RAWINT4 and GPTQ-Int4 MoE kernels."""

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="default")


def _cpu_supports_avxvnni() -> bool:
    try:
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    flags = set()
    for line in info.splitlines():
        if line.startswith("flags"):
            flags.update(line.split(":", 1)[1].split())
            break
    return {"avx2", "avx_vnni", "fma"}.issubset(flags)


def test_avxvnni_int4_moe_correctness_and_isa(tmp_path):
    compiler = shutil.which("g++") or shutil.which("c++")
    if not compiler:
        pytest.skip("requires a C++20 compiler")
    if not _cpu_supports_avxvnni():
        pytest.skip("requires CPU with avx2, avx_vnni, and fma")

    kt_root = Path(__file__).resolve().parents[2]
    cpp_src = Path(__file__).with_suffix(".cpp")
    binary = tmp_path / "test_avxvnni_int4_moe"

    # Minimal header fallbacks so the standalone kernel test builds cleanly even
    # without system hwloc/numa/llama.cpp headers installed.
    stubs = tmp_path / "stubs"
    (stubs / "llama.cpp").mkdir(parents=True)
    (stubs / "hwloc.h").write_text(
        """#pragma once
struct hwloc_obj_s { void* nodeset; };
using hwloc_topology_t = void*;
using hwloc_cpuset_t = void*;
using hwloc_obj_t = hwloc_obj_s*;
enum hwloc_obj_type_t { HWLOC_OBJ_NUMANODE };
enum hwloc_membind_policy_t { HWLOC_MEMBIND_BIND = 1 };
enum { HWLOC_MEMBIND_THREAD = 2, HWLOC_MEMBIND_STRICT = 4, HWLOC_MEMBIND_BYNODESET = 8 };
static inline void hwloc_topology_init(hwloc_topology_t*) {}
static inline void hwloc_topology_load(hwloc_topology_t) {}
static inline void hwloc_topology_destroy(hwloc_topology_t) {}
static inline hwloc_obj_t hwloc_get_obj_by_type(hwloc_topology_t, hwloc_obj_type_t, unsigned) {
  static hwloc_obj_s dummy{nullptr};
  return &dummy;
}
static inline int hwloc_set_membind(hwloc_topology_t, hwloc_cpuset_t, hwloc_membind_policy_t, int) { return 0; }
""",
        encoding="utf-8",
    )
    (stubs / "numa.h").write_text(
        """#pragma once
struct bitmask { int dummy; };
static inline int numa_node_of_cpu(int) { return 0; }
static inline int numa_num_configured_nodes(void) { return 1; }
static inline bitmask* numa_bitmask_alloc(unsigned) { static bitmask m{0}; return &m; }
static inline void numa_bitmask_setbit(bitmask*, unsigned) {}
static inline void numa_bind(bitmask*) {}
static inline void numa_bitmask_free(bitmask*) {}
""",
        encoding="utf-8",
    )
    ggml_stub = """#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
typedef uint16_t ggml_bf16_t;
typedef uint16_t ggml_fp16_t;
typedef uint16_t ggml_half;
enum ggml_type {
  GGML_TYPE_F32 = 0, GGML_TYPE_F16 = 1, GGML_TYPE_Q4_0 = 2, GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q4_K = 12, GGML_TYPE_Q8_K = 15, GGML_TYPE_BF16 = 30, GGML_TYPE_MXFP4 = 39
};
struct block_q4_0 { ggml_half d; uint8_t qs[16]; };
struct block_q4_K { ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q8_0 { ggml_half d; int8_t qs[32]; };
struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };
struct ggml_init_params { size_t mem_size; void* mem_buffer; bool no_alloc; };
static inline void* ggml_init(ggml_init_params) { return nullptr; }
static inline float ggml_bf16_to_fp32(ggml_bf16_t h) {
  uint32_t b = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}
static inline ggml_bf16_t ggml_fp32_to_bf16(float f) {
  uint32_t b;
  std::memcpy(&b, &f, 4);
  uint32_t r = 0x7FFFu + ((b >> 16) & 1u);
  return static_cast<ggml_bf16_t>((b + r) >> 16);
}
static inline void ggml_bf16_to_fp32_row(const ggml_bf16_t* src, float* dst, int64_t n) {
  for (int64_t i = 0; i < n; ++i) dst[i] = ggml_bf16_to_fp32(src[i]);
}
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define QK4_0 32
#define QK8_0 32
#define QK_K 256
#define K_SCALE_SIZE 12
#define GGML_BF16_TO_FP32(x) ggml_bf16_to_fp32(x)
#define GGML_FP32_TO_BF16(x) ggml_fp32_to_bf16(x)
#define GGML_FP32_TO_FP16(x) ((ggml_fp16_t)(0))
"""
    (stubs / "ggml.h").write_text(ggml_stub, encoding="utf-8")
    (stubs / "llama.cpp" / "ggml.h").write_text(ggml_stub, encoding="utf-8")
    shm_stub = tmp_path / "shm_stub.cpp"
    shm_stub.write_text(
        '#include "cpu_backend/shared_mem_buffer.h"\n'
        "SharedMemBuffer::SharedMemBuffer() = default;\n"
        "SharedMemBuffer::~SharedMemBuffer() = default;\n",
        encoding="utf-8",
    )

    subprocess.run(
        [
            compiler,
            "-O3",
            "-mavx2",
            "-mfma",
            "-std=c++20",
            "-I",
            str(kt_root),
            "-isystem",
            str(stubs),
            str(cpp_src),
            str(shm_stub),
            "-o",
            str(binary),
        ],
        check=True,
    )

    # Ensure AVX2/AVX-VNNI-256 codegen never emits 512-bit ZMM instructions.
    objdump = shutil.which("objdump")
    if objdump:
        dis = subprocess.run([objdump, "-d", str(binary)], capture_output=True, text=True, check=True)
        zmm_hits = re.findall(r"%zmm[0-9]+", dis.stdout)
        assert not zmm_hits, f"Unexpected 512-bit ZMM register usage in AVX-VNNI-256 kernel: {zmm_hits[:5]}"

    subprocess.run([str(binary), "1", "1", "1"], check=True)
