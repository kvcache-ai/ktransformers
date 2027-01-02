# SPDX-License-Identifier: Apache-2.0
"""Bit-exactness, ASan/UBSan, and zero-spill regression tests for BF16 dWeight kernels."""

from pathlib import Path
import shutil
import subprocess
import sys

try:
    import pytest
except ImportError:  # pragma: no cover - standalone python3 fallback
    class _PytestFallback:
        @staticmethod
        def skip(msg: str = "") -> None:
            raise RuntimeError(msg or "skipped")

        class mark:
            @staticmethod
            def parametrize(argnames, argvalues):
                def _decorator(fn):
                    return fn

                return _decorator

    pytest = _PytestFallback()  # type: ignore[assignment]

TEST_DIR = Path(__file__).resolve().parents[1]
if str(TEST_DIR) not in sys.path:
    sys.path.insert(0, str(TEST_DIR))

try:
    from ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=15, suite="default")
except Exception:
    pass


_STUBS = {
    "hwloc.h": """#pragma once
typedef void* hwloc_topology_t;
typedef void* hwloc_nodeset_t;
typedef int hwloc_obj_type_t;
struct hwloc_obj { hwloc_nodeset_t nodeset; };
typedef struct hwloc_obj* hwloc_obj_t;
enum { HWLOC_OBJ_NUMANODE = 0 };
enum { HWLOC_MEMBIND_BIND = 1, HWLOC_MEMBIND_THREAD = 2, HWLOC_MEMBIND_STRICT = 4, HWLOC_MEMBIND_BYNODESET = 8 };
static inline int hwloc_topology_init(hwloc_topology_t* t) { *t = nullptr; return 0; }
static inline int hwloc_topology_load(hwloc_topology_t) { return 0; }
static inline void hwloc_topology_destroy(hwloc_topology_t) {}
static inline hwloc_obj_t hwloc_get_obj_by_type(hwloc_topology_t, hwloc_obj_type_t, int) { return nullptr; }
static inline int hwloc_set_membind(hwloc_topology_t, hwloc_nodeset_t, int, int) { return 0; }
""",
    "numa.h": """#pragma once
#include <stdlib.h>
struct bitmask { int dummy; };
static inline int numa_num_configured_nodes(void) { return 1; }
static inline struct bitmask* numa_bitmask_alloc(int) { return (struct bitmask*)calloc(1, sizeof(struct bitmask)); }
static inline void numa_bitmask_setbit(struct bitmask*, int) {}
static inline void numa_bitmask_free(struct bitmask* m) { free(m); }
static inline int numa_bitmask_weight(const struct bitmask*) { return 0; }
static inline struct bitmask* numa_get_interleave_mask(void) { return nullptr; }
static inline int numa_run_on_node_mask(struct bitmask*) { return 0; }
static inline void numa_bind(struct bitmask*) {}
static inline int numa_node_of_cpu(int) { return 0; }
""",
    "ggml.h": """#ifndef GGML_H
#define GGML_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef uint16_t ggml_fp16_t;
typedef uint16_t ggml_half;
typedef struct { uint16_t bits; } ggml_bf16_t;
typedef uint8_t ggml_fp8_t;
enum ggml_type {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q8_K = 15,
  GGML_TYPE_BF16 = 30,
};
struct ggml_context;
struct ggml_init_params { size_t mem_size; void* mem_buffer; bool no_alloc; };
struct ggml_tensor {};
static inline struct ggml_context* ggml_init(struct ggml_init_params p) { (void)p; static int dummy; return (struct ggml_context*)&dummy; }
static inline void ggml_free(struct ggml_context*) {}
static inline float ggml_bf16_to_fp32(ggml_bf16_t x) {
  uint32_t u = (uint32_t)x.bits << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
static inline ggml_bf16_t ggml_fp32_to_bf16(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  ggml_bf16_t r;
  r.bits = (uint16_t)(u >> 16);
  return r;
}
static inline float ggml_fp16_to_fp32(ggml_fp16_t);
static inline ggml_fp16_t ggml_fp32_to_fp16(float);
static inline void ggml_bf16_to_fp32_row(const ggml_bf16_t*, float*, int64_t) {}
static inline void ggml_fp16_to_fp32_row(const ggml_fp16_t*, float*, int64_t) {}
static inline void ggml_fp32_to_bf16_row(const float*, ggml_bf16_t*, int64_t) {}
#ifdef __cplusplus
}
#endif
#endif
""",
    "ggml-impl.h": """#ifndef GGML_IMPL_H
#define GGML_IMPL_H
#pragma once
#include "ggml.h"
#include <immintrin.h>
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
static inline float GGML_FP16_TO_FP32(ggml_fp16_t x) { return _cvtsh_ss(x); }
static inline ggml_fp16_t GGML_FP32_TO_FP16(float x) { return _cvtss_sh(x, 0); }
static inline float GGML_BF16_TO_FP32(ggml_bf16_t x) { return ggml_bf16_to_fp32(x); }
static inline ggml_bf16_t GGML_FP32_TO_BF16(float x) { return ggml_fp32_to_bf16(x); }
#endif
""",
    "ggml-quants.h": """#ifndef GGML_QUANTS_H
#define GGML_QUANTS_H
#pragma once
#include "ggml-impl.h"
#define QK4_0 32
#define QK8_0 32
#define QK_K 256
#define K_SCALE_SIZE 12
typedef struct { ggml_fp16_t d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
typedef struct { ggml_fp16_t d; int8_t qs[QK8_0]; } block_q8_0;
typedef struct { ggml_fp16_t d; ggml_fp16_t dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qs[QK_K / 2]; } block_q4_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; } block_q8_K;
static inline void dequantize_row_q4_0(const block_q4_0* x, float* y, int64_t k) {
  float d = GGML_FP16_TO_FP32(x->d);
  for (int i = 0; i < 16; ++i) {
    y[i] = ((x->qs[i] & 0xF) - 8) * d;
    y[i + 16] = ((x->qs[i] >> 4) - 8) * d;
  }
  (void)k;
}
static inline void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t k) {
  float d = GGML_FP16_TO_FP32(x->d);
  for (int i = 0; i < 32; ++i) y[i] = x->qs[i] * d;
  (void)k;
}
#endif
""",
    "llama.cpp/ggml.h": """#ifndef GGML_H
#define GGML_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef uint16_t ggml_fp16_t;
typedef uint16_t ggml_half;
typedef struct { uint16_t bits; } ggml_bf16_t;
typedef uint8_t ggml_fp8_t;
enum ggml_type {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8,
  GGML_TYPE_Q4_K = 12,
  GGML_TYPE_Q8_K = 15,
  GGML_TYPE_BF16 = 30,
};
struct ggml_context;
struct ggml_init_params { size_t mem_size; void* mem_buffer; bool no_alloc; };
struct ggml_tensor {};
static inline struct ggml_context* ggml_init(struct ggml_init_params p) { (void)p; static int dummy; return (struct ggml_context*)&dummy; }
static inline void ggml_free(struct ggml_context*) {}
static inline float ggml_bf16_to_fp32(ggml_bf16_t x) {
  uint32_t u = (uint32_t)x.bits << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
static inline ggml_bf16_t ggml_fp32_to_bf16(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  ggml_bf16_t r;
  r.bits = (uint16_t)(u >> 16);
  return r;
}
static inline float ggml_fp16_to_fp32(ggml_fp16_t);
static inline ggml_fp16_t ggml_fp32_to_fp16(float);
static inline void ggml_bf16_to_fp32_row(const ggml_bf16_t*, float*, int64_t) {}
static inline void ggml_fp16_to_fp32_row(const ggml_fp16_t*, float*, int64_t) {}
static inline void ggml_fp32_to_bf16_row(const float*, ggml_bf16_t*, int64_t) {}
#ifdef __cplusplus
}
#endif
#endif
""",
    "llama.cpp/ggml-impl.h": """#ifndef GGML_IMPL_H
#define GGML_IMPL_H
#pragma once
#include "ggml.h"
#include <immintrin.h>
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
static inline float GGML_FP16_TO_FP32(ggml_fp16_t x) { return _cvtsh_ss(x); }
static inline ggml_fp16_t GGML_FP32_TO_FP16(float x) { return _cvtss_sh(x, 0); }
static inline float GGML_BF16_TO_FP32(ggml_bf16_t x) { return ggml_bf16_to_fp32(x); }
static inline ggml_bf16_t GGML_FP32_TO_BF16(float x) { return ggml_fp32_to_bf16(x); }
#endif
""",
    "llama.cpp/ggml-quants.h": """#ifndef GGML_QUANTS_H
#define GGML_QUANTS_H
#pragma once
#include "ggml-impl.h"
#define QK4_0 32
#define QK8_0 32
#define QK_K 256
#define K_SCALE_SIZE 12
typedef struct { ggml_fp16_t d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
typedef struct { ggml_fp16_t d; int8_t qs[QK8_0]; } block_q8_0;
typedef struct { ggml_fp16_t d; ggml_fp16_t dmin; uint8_t scales[K_SCALE_SIZE]; uint8_t qs[QK_K / 2]; } block_q4_K;
typedef struct { float d; int8_t qs[QK_K]; int16_t bsums[QK_K / 16]; } block_q8_K;
static inline void dequantize_row_q4_0(const block_q4_0* x, float* y, int64_t k) {
  float d = GGML_FP16_TO_FP32(x->d);
  for (int i = 0; i < 16; ++i) {
    y[i] = ((x->qs[i] & 0xF) - 8) * d;
    y[i + 16] = ((x->qs[i] >> 4) - 8) * d;
  }
  (void)k;
}
static inline void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t k) {
  float d = GGML_FP16_TO_FP32(x->d);
  for (int i = 0; i < 32; ++i) y[i] = x->qs[i] * d;
  (void)k;
}
#endif
""",
    "llamafile/sgemm.h": "#pragma once\n",
}


def _write_stubs(stub_dir: Path) -> None:
    for rel, content in _STUBS.items():
        path = stub_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)


def _cpu_supports_avx512_amx() -> bool:
    try:
        flags = Path("/proc/cpuinfo").read_text()
    except OSError:
        return False
    return all(f in flags for f in ("avx512f", "avx512bw", "avx512vl", "avx512_bf16", "amx_tile", "amx_bf16"))


@pytest.mark.parametrize("sanitized", [False, True])
def test_bf16_dweight_roofline(tmp_path: Path, sanitized: bool):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("requires a C++20 compiler")
    if not _cpu_supports_avx512_amx():
        pytest.skip("requires AVX-512BF16 + AMX-BF16 hardware")

    root = Path(__file__).resolve().parents[2]
    stub_dir = tmp_path / "stubs"
    _write_stubs(stub_dir)
    binary = tmp_path / ("bf16_dweight_asan" if sanitized else "bf16_dweight_opt")

    cmd = [
        compiler,
        "-std=c++20",
        "-O3",
        "-DHAVE_AMX",
        "-mavx512f",
        "-mavx512bw",
        "-mavx512vl",
        "-mavx512bf16",
        "-mamx-tile",
        "-mamx-bf16",
        "-Wno-reorder",
        "-Wno-sign-compare",
        "-Wno-ignored-attributes",
    ]
    if sanitized:
        cmd += ["-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    cmd += [
        "-I",
        str(stub_dir),
        "-I",
        str(root),
        str(Path(__file__).with_suffix(".cpp")),
        str(root / "cpu_backend" / "shared_mem_buffer.cpp"),
        "-o",
        str(binary),
    ]
    subprocess.run(cmd, check=True)
    subprocess.run([str(binary)], check=True)


def test_bf16_dweight_no_zmm_spills(tmp_path: Path):
    compiler = shutil.which("c++") or shutil.which("g++")
    objdump = shutil.which("objdump")
    if not compiler or not objdump:
        pytest.skip("requires C++20 compiler and objdump")

    root = Path(__file__).resolve().parents[2]
    stub_dir = tmp_path / "stubs"
    _write_stubs(stub_dir)
    binary = tmp_path / "bf16_dweight_spill_check"
    harness = tmp_path / "spill_harness.cpp"
    harness.write_text(
        """// SPDX-License-Identifier: Apache-2.0
#include "operators/amx/la/bf16_dweight.hpp"
void force_emit(amx::BF16DWeightKernel::BufferA& a, amx::BF16DWeightKernel::BufferB& b,
                const ggml_bf16_t* s, int st, int sc, int rc, int rt,
                float* c, ggml_bf16_t* d, int n, int k) {
  amx::BF16DWeightKernel::pack_a_transposed(a, s, st, sc, rc, rt, 0);
  amx::BF16DWeightKernel::pack_b_transposed(b, s, st, sc, rc, rt, 0);
  amx::BF16DWeightKernel::store_bf16(c, d, st, rc, sc, true, 0.5f);
  amx::BF16DWeightKernel::store_bf16_packed_tile(c, d, n, k, 0, 0, true, 0.5f);
}
int main() { return 0; }
"""
    )
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O3",
            "-DHAVE_AMX",
            "-mavx512f",
            "-mavx512bw",
            "-mavx512vl",
            "-mavx512bf16",
            "-mamx-tile",
            "-mamx-bf16",
            "-Wno-reorder",
            "-Wno-sign-compare",
            "-Wno-ignored-attributes",
            "-I",
            str(stub_dir),
            "-I",
            str(root),
            str(harness),
            str(root / "cpu_backend" / "shared_mem_buffer.cpp"),
            "-o",
            str(binary),
        ],
        check=True,
    )
    asm = subprocess.check_output([objdump, "-d", str(binary)], text=True)
    targets = (
        "pack_a_transposed",
        "pack_a_transposed_full_tile",
        "pack_b_transposed",
        "pack_b_transposed_full_tile",
        "pack_b_transposed_tail_tile",
        "store_bf16",
        "store_bf16_packed_tile",
    )
    for fn in targets:
        in_fn = False
        spills = 0
        for line in asm.splitlines():
            if f"<" in line and fn in line and line.rstrip().endswith(">:"):
                in_fn = True
                continue
            if in_fn:
                if not line.strip():
                    in_fn = False
                    continue
                if ("%zmm" in line) and ("%rsp" in line):
                    spills += 1
        assert spills == 0, f"unexpected ZMM stack spills in {fn}: {spills}"
