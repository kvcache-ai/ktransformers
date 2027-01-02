# SPDX-License-Identifier: Apache-2.0
"""CPU regression test compiling real operators/amx/fp4-moe.hpp under ASan+UBSan for hidden_size > K_BLOCK."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]

_STUB_GGML_H = """\
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
typedef uint16_t ggml_bf16_t;
typedef uint16_t ggml_fp16_t;
typedef uint16_t ggml_half;
enum ggml_type {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q8_K = 15,
  GGML_TYPE_BF16 = 30,
  GGML_TYPE_MXFP4 = 39
};
struct block_q4_0 { ggml_half d; uint8_t qs[16]; };
struct block_q4_K { ggml_half d; ggml_half dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct block_q8_0 { ggml_half d; int8_t qs[32]; };
struct block_q8_K { float d; int8_t qs[256]; int16_t bsums[16]; };
struct ggml_init_params { size_t mem_size; void* mem_buffer; bool no_alloc; };
static inline void* ggml_init(ggml_init_params) { return nullptr; }
static inline float ggml_bf16_to_fp32(ggml_bf16_t h) {
  uint32_t b = static_cast<uint32_t>(h) << 16;
  float f; std::memcpy(&f, &b, 4); return f;
}
static inline ggml_bf16_t ggml_fp32_to_bf16(float f) {
  uint32_t b; std::memcpy(&b, &f, 4);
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

_STUB_GGML_IMPL_H = """\
#pragma once
#include "ggml.h"
static inline float ggml_compute_fp16_to_fp32(ggml_fp16_t h) {
  uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t f = sign | ((exp + 112u) << 23) | (mant << 13);
  float out;
  std::memcpy(&out, &f, 4);
  return out;
}
#define GGML_FP16_TO_FP32(x) ggml_compute_fp16_to_fp32(x)
"""

_STUB_HWLOC_H = """\
#pragma once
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
"""

_STUB_NUMA_H = """\
#pragma once
struct bitmask { int dummy; };
static inline int numa_node_of_cpu(int) { return 0; }
static inline int numa_num_configured_nodes(void) { return 1; }
static inline bitmask* numa_bitmask_alloc(unsigned) { static bitmask m{0}; return &m; }
static inline void numa_bitmask_setbit(bitmask*, unsigned) {}
static inline void numa_bind(bitmask*) {}
static inline void numa_bitmask_free(bitmask*) {}
"""

_STUB_SHMEM_CPP = """\
#include "cpu_backend/shared_mem_buffer.h"
#include <cstdlib>
void MemoryRequest::append_function(std::function<void(void*)> f, size_t s) {
  funcs.push_back(std::move(f));
  sizes.push_back(s);
}
size_t MemoryRequest::total_size() {
  size_t t = 0;
  for (size_t s : sizes) t += s;
  return t;
}
void MemoryRequest::update_base_ptr(void* base) {
  uint8_t* p = static_cast<uint8_t*>(base);
  for (size_t i = 0; i < funcs.size(); ++i) {
    funcs[i](p);
    p += sizes[i];
  }
}
SharedMemBuffer::SharedMemBuffer() : buffer(nullptr), size(0) {}
SharedMemBuffer::~SharedMemBuffer() = default;
void SharedMemBuffer::alloc(void*, MemoryRequest req) {
  buffer = std::malloc(req.total_size());
  req.update_base_ptr(buffer);
}
void SharedMemBuffer::dealloc(void*) {}
void SharedMemBufferNuma::alloc(int, void*, MemoryRequest req) {
  req.update_base_ptr(std::malloc(req.total_size()));
}
void SharedMemBufferNuma::dealloc(int, void*) {}
"""


def test_mxfp4_amx_large_k_scratch_asan(tmp_path):
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        pytest.skip("AVX-512 x86_64 test")
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("requires g++")

    # Minimal self-contained stubs for llama.cpp / hwloc / numa when absent in CI
    stub_dir = tmp_path / "stubs"
    (stub_dir / "llama.cpp").mkdir(parents=True)
    (stub_dir / "llamafile").mkdir(parents=True)
    (stub_dir / "ggml.h").write_text(_STUB_GGML_H, encoding="utf-8")
    (stub_dir / "llama.cpp" / "ggml.h").write_text(_STUB_GGML_H, encoding="utf-8")
    (stub_dir / "llama.cpp" / "ggml-impl.h").write_text(_STUB_GGML_IMPL_H, encoding="utf-8")
    (stub_dir / "llama.cpp" / "ggml-quants.h").write_text('#pragma once\n#include "ggml.h"\n', encoding="utf-8")
    (stub_dir / "llamafile" / "sgemm.h").write_text("#pragma once\n", encoding="utf-8")
    (stub_dir / "hwloc.h").write_text(_STUB_HWLOC_H, encoding="utf-8")
    (stub_dir / "numa.h").write_text(_STUB_NUMA_H, encoding="utf-8")
    shmem_cpp = tmp_path / "shmem_stub.cpp"
    shmem_cpp.write_text(_STUB_SHMEM_CPP, encoding="utf-8")

    binary = tmp_path / "test_mxfp4_large_k_scratch"
    compile_cmd = [
        compiler,
        "-std=c++20",
        "-O2",
        "-g",
        "-DNDEBUG",
        "-fsanitize=address,undefined",
        "-mavx512f",
        "-mavx512bw",
        "-mavx512bf16",
        "-mavx512vl",
        "-mfma",
        "-I",
        str(stub_dir),
        "-I",
        str(KT_KERNEL_ROOT),
        "-I",
        str(KT_KERNEL_ROOT / "operators"),
        "-I",
        str(KT_KERNEL_ROOT / "operators" / "amx"),
        "-I",
        str(KT_KERNEL_ROOT / "cpu_backend"),
        str(Path(__file__).with_suffix(".cpp")),
        str(shmem_cpp),
        "-o",
        str(binary),
    ]
    res = subprocess.run(compile_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise AssertionError(f"Compilation failed:\n{res.stderr}")

    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=0"
    subprocess.run([str(binary)], check=True, env=env)
