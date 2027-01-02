# SPDX-License-Identifier: Apache-2.0
"""Accuracy, ASan/UBSan, guard-byte, and I/O round-trip tests for kvcache_utils and kvcache_load_dump."""

from pathlib import Path
import re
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

    register_cpu_ci(est_time=20, suite="default")
except Exception:
    pass


def _cpu_flags() -> set[str]:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                return set(line.split(":")[1].split())
    except OSError:
        pass
    return set()


def _write_inline_stubs(stub_dir: Path) -> None:
    llama_dir = stub_dir / "llama.cpp"
    llama_dir.mkdir(parents=True, exist_ok=True)
    (stub_dir / "numa.h").write_text(
        """#pragma once
#include <cstdlib>
struct bitmask { int dummy; };
static inline int numa_num_configured_nodes() { return 1; }
static inline bitmask* numa_bitmask_alloc(int) { return (bitmask*)std::calloc(1, sizeof(bitmask)); }
static inline void numa_bitmask_setbit(bitmask*, int) {}
static inline void numa_bitmask_free(bitmask* p) { std::free(p); }
static inline bitmask* numa_get_interleave_mask() { return nullptr; }
static inline int numa_bitmask_weight(const bitmask*) { return 0; }
static inline void numa_bind(bitmask*) {}
static inline void numa_run_on_node_mask(bitmask*) {}
"""
    )
    (stub_dir / "hwloc.h").write_text(
        """#pragma once
enum hwloc_obj_type_t { HWLOC_OBJ_NUMANODE };
typedef int hwloc_nodeset_t;
struct hwloc_obj { hwloc_nodeset_t nodeset; };
typedef hwloc_obj* hwloc_obj_t;
struct hwloc_topology_t { int dummy; };
#define HWLOC_MEMBIND_BIND 1
#define HWLOC_MEMBIND_THREAD 2
#define HWLOC_MEMBIND_STRICT 4
#define HWLOC_MEMBIND_BYNODESET 8
static inline void hwloc_topology_init(hwloc_topology_t*) {}
static inline void hwloc_topology_load(hwloc_topology_t) {}
static inline hwloc_obj_t hwloc_get_obj_by_type(hwloc_topology_t, hwloc_obj_type_t, int) { return nullptr; }
static inline void hwloc_topology_destroy(hwloc_topology_t) {}
static inline int hwloc_set_membind(hwloc_topology_t, hwloc_nodeset_t, int, int) { return 0; }
"""
    )
    (llama_dir / "ggml.h").write_text(
        """#pragma once
#include <cstdint>
#include <cstring>
#include <cmath>
#if defined(__F16C__)
#include <immintrin.h>
static inline float _kv_fp16_to_fp32(uint16_t h) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}
static inline uint16_t _kv_fp32_to_fp16(float f) {
  return static_cast<uint16_t>(_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), 0), 0));
}
#else
static inline float _kv_fp16_to_fp32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0) { m <<= 1; e--; }
      m &= 0x03FFu;
      bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}
static inline uint16_t _kv_fp32_to_fp16(float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFu;
  if (exp <= 0) return sign;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  uint16_t res = static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(mant >> 13));
  return res;
}
#endif
typedef uint16_t ggml_fp16_t;
typedef enum {
  GGML_TYPE_F32 = 0,
  GGML_TYPE_F16 = 1,
  GGML_TYPE_Q4_0 = 2,
  GGML_TYPE_Q8_0 = 8,
} ggml_type;
#define GGML_FP16_TO_FP32(x) _kv_fp16_to_fp32(x)
#define GGML_FP32_TO_FP16(x) _kv_fp32_to_fp16(x)
"""
    )
    (llama_dir / "ggml-common.h").write_text(
        """#pragma once
#include "ggml.h"
#define QK4_0 32
#define QK8_0 32
typedef struct {
  ggml_fp16_t d;
  uint8_t qs[QK4_0 / 2];
} block_q4_0;
typedef struct {
  ggml_fp16_t d;
  int8_t qs[QK8_0];
} block_q8_0;
"""
    )
    (llama_dir / "ggml-quants.h").write_text(
        """#pragma once
#include "ggml-common.h"
void dequantize_row_q4_0(const block_q4_0* x, float* y, int64_t k);
void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t k);
void quantize_row_q4_0(const float* x, block_q4_0* y, int64_t k);
void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t k);
void ggml_vec_dot_f16(int n, float* s, size_t vx, const ggml_fp16_t* x, size_t vy, const ggml_fp16_t* y, int nrc);
"""
    )
    (llama_dir / "ggml-impl.h").write_text(
        """#pragma once
#include "ggml.h"
#include <algorithm>
#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#endif
"""
    )


def _run_variant(
    compiler: str,
    root: Path,
    src: Path,
    stub_dir: Path,
    tmp_path: Path,
    tag: str,
    extra_flags: list[str],
    check_avx512_disasm: bool = False,
) -> None:
    binary = tmp_path / f"test_kvcache_utils_io_{tag}"
    inc_flags = ["-I", str(root), "-I", str(stub_dir), "-I", str(stub_dir / "llama.cpp")]
    kv_utils = root / "operators" / "kvcache" / "kvcache_utils.cpp"
    kv_io = root / "operators" / "kvcache" / "kvcache_load_dump.cpp"
    subprocess.run(
        [compiler, "-std=c++20", *extra_flags, *inc_flags, str(src), str(kv_utils), str(kv_io), "-o", str(binary)],
        check=True,
    )
    out = subprocess.check_output([str(binary), str(tmp_path)], text=True)
    assert "ALL PASSED" in out

    if check_avx512_disasm:
        objdump = shutil.which("objdump")
        if objdump:
            obj_path = tmp_path / f"kvcache_utils_{tag}.o"
            subprocess.run(
                [compiler, "-std=c++20", *extra_flags, *inc_flags, "-c", str(kv_utils), "-o", str(obj_path)],
                check=True,
            )
            disasm = subprocess.check_output([objdump, "-d", "-C", str(obj_path)], text=True)
            in_scale = False
            has_zmm_mul = False
            zmm_spills = 0
            for line in disasm.splitlines():
                if re.match(r"^[0-9a-f]{16} <.+>:$", line):
                    in_scale = "ggml_vec_scale_f32" in line
                elif in_scale:
                    if "vmulps" in line and "%zmm" in line:
                        has_zmm_mul = True
                    if re.search(r"zmm.*%rsp|%rsp.*zmm", line):
                        zmm_spills += 1
            assert has_zmm_mul, "Expected AVX-512 vmulps in ggml_vec_scale_f32"
            assert zmm_spills == 0, f"Unexpected ZMM spills ({zmm_spills}) in ggml_vec_scale_f32"


def test_kvcache_utils_io_roofline(tmp_path: Path):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++20 compiler")

    flags = _cpu_flags()
    root = Path(__file__).resolve().parents[2]
    src = Path(__file__).resolve().with_name("test_kvcache_utils_io.cpp")
    stub_dir = tmp_path / "stubs"
    _write_inline_stubs(stub_dir)

    if {"avx512f", "avx512dq", "avx512bw", "avx512vl", "f16c"}.issubset(flags):
        _run_variant(
            compiler,
            root,
            src,
            stub_dir,
            tmp_path,
            tag="avx512",
            extra_flags=["-O3", "-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mf16c"],
            check_avx512_disasm=True,
        )

    if {"avx2", "fma", "f16c"}.issubset(flags):
        _run_variant(
            compiler,
            root,
            src,
            stub_dir,
            tmp_path,
            tag="avx2",
            extra_flags=["-O3", "-mavx2", "-mfma", "-mf16c"],
        )

    # Pure scalar fallback path
    _run_variant(
        compiler,
        root,
        src,
        stub_dir,
        tmp_path,
        tag="scalar",
        extra_flags=["-O3"],
    )

    # ASan + UBSan verification
    san_flags = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
    if {"avx512f", "avx512dq", "avx512bw", "avx512vl", "f16c"}.issubset(flags):
        san_flags += ["-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mf16c"]
    try:
        _run_variant(
            compiler,
            root,
            src,
            stub_dir,
            tmp_path,
            tag="asan_ubsan",
            extra_flags=san_flags,
        )
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 0 and exc.stderr and b"ASan runtime" in exc.stderr:
            pytest.skip("ASan runtime unavailable in container")
        raise
