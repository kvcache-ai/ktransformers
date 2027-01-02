# SPDX-License-Identifier: Apache-2.0
"""Per-commit correctness, guard-byte, ISA, and ASan+UBSan tests for FP8 MoE weight unpack."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=25, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]
TEST_CPP = Path(__file__).resolve().with_suffix(".cpp")

ISA_CONFIGS = [
    (
        "avx512_vbmi",
        ["-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512dq", "-mavx512vbmi"],
    ),
    (
        "avx512_base",
        ["-mavx512f", "-mavx512bw", "-mavx512vl"],
    ),
]


def _write_stubs(stub_dir: Path) -> None:
    """Create minimal self-contained stubs for hwloc, numa, and ggml.h."""
    (stub_dir / "llama.cpp").mkdir(parents=True, exist_ok=True)

    (stub_dir / "hwloc.h").write_text(
        """\
#pragma once
typedef void* hwloc_topology_t;
typedef void* hwloc_nodeset_t;
typedef int hwloc_obj_type_t;
struct hwloc_obj { hwloc_nodeset_t nodeset; };
typedef struct hwloc_obj* hwloc_obj_t;
enum { HWLOC_OBJ_NUMANODE = 0 };
enum {
  HWLOC_MEMBIND_BIND = 1,
  HWLOC_MEMBIND_THREAD = 2,
  HWLOC_MEMBIND_STRICT = 4,
  HWLOC_MEMBIND_BYNODESET = 8,
};
static inline int hwloc_topology_init(hwloc_topology_t* t) { *t = nullptr; return 0; }
static inline int hwloc_topology_load(hwloc_topology_t) { return 0; }
static inline void hwloc_topology_destroy(hwloc_topology_t) {}
static inline hwloc_obj_t hwloc_get_obj_by_type(hwloc_topology_t, hwloc_obj_type_t, int) { return nullptr; }
static inline int hwloc_set_membind(hwloc_topology_t, hwloc_nodeset_t, int, int) { return 0; }
""",
        encoding="utf-8",
    )

    (stub_dir / "numa.h").write_text(
        """\
#pragma once
#include <stdlib.h>
struct bitmask { int dummy; };
static inline int numa_num_configured_nodes(void) { return 1; }
static inline struct bitmask* numa_bitmask_alloc(int) {
  return (struct bitmask*)calloc(1, sizeof(struct bitmask));
}
static inline void numa_bitmask_setbit(struct bitmask*, int) {}
static inline void numa_bitmask_free(struct bitmask* m) { free(m); }
static inline int numa_bitmask_weight(const struct bitmask*) { return 0; }
static inline struct bitmask* numa_get_interleave_mask(void) { return nullptr; }
static inline int numa_run_on_node_mask(struct bitmask*) { return 0; }
static inline void numa_bind(struct bitmask*) {}
static inline int numa_node_of_cpu(int) { return 0; }
""",
        encoding="utf-8",
    )

    ggml_stub = """\
#pragma once
#include <stddef.h>
#include <stdint.h>
typedef uint16_t ggml_fp16_t;
typedef uint16_t ggml_half;
typedef uint16_t ggml_bf16_t;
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
static inline struct ggml_context* ggml_init(struct ggml_init_params) { return nullptr; }
static inline void ggml_free(struct ggml_context*) {}
static inline float ggml_bf16_to_fp32(ggml_bf16_t x) {
  uint32_t u = (uint32_t)x << 16;
  float f;
  __builtin_memcpy(&f, &u, 4);
  return f;
}
static inline ggml_bf16_t ggml_fp32_to_bf16(float f) {
  uint32_t u;
  __builtin_memcpy(&u, &f, 4);
  return (ggml_bf16_t)(u >> 16);
}
static inline float ggml_fp16_to_fp32(ggml_fp16_t) { return 0.0f; }
static inline ggml_fp16_t ggml_fp32_to_fp16(float) { return 0; }
static inline void ggml_bf16_to_fp32_row(const ggml_bf16_t*, float*, int64_t) {}
static inline void ggml_fp16_to_fp32_row(const ggml_fp16_t*, float*, int64_t) {}
static inline void ggml_fp32_to_bf16_row(const float*, ggml_bf16_t*, int64_t) {}
"""
    ggml_impl_stub = """\
#pragma once
#include "ggml.h"
#include <string.h>
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
static inline float GGML_FP16_TO_FP32(ggml_fp16_t x) { return ggml_fp16_to_fp32(x); }
static inline ggml_fp16_t GGML_FP32_TO_FP16(float x) { return ggml_fp32_to_fp16(x); }
static inline float GGML_BF16_TO_FP32(ggml_bf16_t x) { return ggml_bf16_to_fp32(x); }
static inline ggml_bf16_t GGML_FP32_TO_BF16(float x) { return ggml_fp32_to_bf16(x); }
"""
    ggml_quants_stub = """\
#pragma once
#include "ggml.h"
#define QK4_0 32
#define QK8_0 32
#define QK_K 256
#define K_SCALE_SIZE 12
typedef struct { ggml_fp16_t d; uint8_t qs[QK4_0 / 2]; } block_q4_0;
typedef struct { ggml_fp16_t d; int8_t qs[QK8_0]; } block_q8_0;
typedef struct {
  ggml_fp16_t d;
  ggml_fp16_t dmin;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qs[QK_K / 2];
} block_q4_K;
typedef struct {
  float d;
  int8_t qs[QK_K];
  int16_t bsums[QK_K / 16];
} block_q8_K;
"""
    (stub_dir / "llamafile").mkdir(parents=True, exist_ok=True)
    (stub_dir / "llamafile" / "sgemm.h").write_text("#pragma once\n", encoding="utf-8")
    (stub_dir / "llama.cpp" / "ggml.h").write_text(ggml_stub, encoding="utf-8")
    (stub_dir / "llama.cpp" / "ggml-impl.h").write_text(ggml_impl_stub, encoding="utf-8")
    (stub_dir / "llama.cpp" / "ggml-quants.h").write_text(ggml_quants_stub, encoding="utf-8")
    (stub_dir / "ggml.h").write_text(ggml_stub, encoding="utf-8")


def _compile(tmp_path: Path, name: str, extra_flags: list[str], opt_flags: list[str]) -> Path:
    stub_dir = tmp_path / f"stubs_{name}"
    _write_stubs(stub_dir)
    out_bin = tmp_path / f"test_{name}"
    cmd = [
        "g++",
        "-std=c++20",
        *opt_flags,
        *extra_flags,
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unused-parameter",
        "-Wno-reorder",
        "-Wno-sign-compare",
        "-Wno-ignored-attributes",
        "-Wno-unused-variable",
        "-Wno-unused-local-typedefs",
        "-Wno-unused-function",
        "-I",
        str(stub_dir),
        "-I",
        str(KT_KERNEL_ROOT),
        str(TEST_CPP),
        str(KT_KERNEL_ROOT / "cpu_backend" / "shared_mem_buffer.cpp"),
        "-o",
        str(out_bin),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, f"Compilation failed ({name}):\n{res.stderr}"
    return out_bin


def test_amx_fp8_moe_unpack_correctness_and_guards(tmp_path: Path) -> None:
    for name, flags in ISA_CONFIGS:
        bin_path = _compile(tmp_path, name, flags, ["-O3"])
        res = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert res.returncode == 0, f"{name} failed:\n{res.stdout}\n{res.stderr}"
        assert "PASS test_amx_fp8_moe_unpack" in res.stdout


def test_amx_fp8_moe_unpack_isa_no_gather_no_spills(tmp_path: Path) -> None:
    spill_re = re.compile(r"vmovdq[au](?:32|64)\b[^\n]*%rsp")
    for name, flags in ISA_CONFIGS:
        bin_path = _compile(tmp_path, name, flags, ["-O3"])
        dis = subprocess.run(["objdump", "-d", str(bin_path)], capture_output=True, text=True, check=True).stdout
        gathers = [ln for ln in dis.splitlines() if "vpgather" in ln or "vgather" in ln]
        assert not gathers, f"{name} still contains gather instructions:\n" + "\n".join(gathers[:10])

        for sym in ("sym_unpack_nk_fp8", "sym_unpack_4nk_fp8", "sym_unpack_nk_fp8_pc", "sym_unpack_4nk_fp8_pc"):
            m = re.search(rf"<[^>\n]*{sym}[^>\n]*>:\n(.*?)(?:\n\n|\Z)", dis, re.S)
            assert m is not None, f"Missing symbol {sym} in {name}"
            body = m.group(1)
            spills = [ln for ln in body.splitlines() if spill_re.search(ln)]
            assert not spills, f"Unexpected ZMM stack spills in {name}:{sym}:\n" + "\n".join(spills[:10])


def test_amx_fp8_moe_unpack_asan_ubsan(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
    env["UBSAN_OPTIONS"] = "print_stacktrace=1:halt_on_error=1"
    for name, flags in ISA_CONFIGS:
        bin_path = _compile(
            tmp_path,
            f"san_{name}",
            flags,
            ["-O2", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"],
        )
        res = subprocess.run([str(bin_path)], capture_output=True, text=True, env=env)
        assert res.returncode == 0, f"Sanitizer failed ({name}):\n{res.stdout}\n{res.stderr}"
        assert "PASS test_amx_fp8_moe_unpack" in res.stdout
