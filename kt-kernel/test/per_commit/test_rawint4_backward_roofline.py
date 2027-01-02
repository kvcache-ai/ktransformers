# SPDX-License-Identifier: Apache-2.0
"""Accuracy, ASan/UBSan, tail-guard, and zero-spill regression tests for rawint4 backward kernels."""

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


def _cpu_has_avx512_bf16() -> bool:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                flags = set(line.split(":")[1].split())
                return {"avx512f", "avx512bw", "avx512vl", "avx512dq", "avx512_bf16"}.issubset(flags)
    except OSError:
        pass
    return False


def _base_flags() -> list[str]:
    return [
        "-std=c++20",
        "-O3",
        "-mavx512f",
        "-mavx512dq",
        "-mavx512bw",
        "-mavx512vl",
        "-mavx512bf16",
        "-mamx-tile",
        "-mamx-bf16",
    ]


def test_rawint4_backward_roofline(tmp_path: Path):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++20 compiler")
    if not _cpu_has_avx512_bf16():
        pytest.skip("requires AVX-512 BF16 CPU")

    root = Path(__file__).resolve().parents[2]
    src = Path(__file__).resolve().with_name("test_rawint4_backward_roofline.cpp")
    binary = tmp_path / "test_rawint4_backward_roofline"
    subprocess.run(
        [
            compiler,
            *_base_flags(),
            "-I",
            str(root),
            str(src),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([str(binary)], check=True)


def test_rawint4_backward_roofline_sanitized(tmp_path: Path):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++20 compiler")
    if not _cpu_has_avx512_bf16():
        pytest.skip("requires AVX-512 BF16 CPU")

    root = Path(__file__).resolve().parents[2]
    src = Path(__file__).resolve().with_name("test_rawint4_backward_roofline.cpp")
    binary = tmp_path / "test_rawint4_backward_roofline_asan"
    subprocess.run(
        [
            compiler,
            *_base_flags(),
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-I",
            str(root),
            str(src),
            "-o",
            str(binary),
        ],
        check=True,
    )
    env = dict(**__import__("os").environ)
    env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
    subprocess.run([str(binary)], check=True, env=env)


def test_rawint4_backward_no_zmm_spills(tmp_path: Path):
    compiler = shutil.which("c++") or shutil.which("g++")
    objdump = shutil.which("objdump")
    if not compiler or not objdump:
        pytest.skip("requires C++20 compiler and objdump")

    root = Path(__file__).resolve().parents[2]
    binary = tmp_path / "rawint4_backward_spill_check"
    harness = tmp_path / "spill_harness.cpp"
    harness.write_text(
        """// SPDX-License-Identifier: Apache-2.0
#include "operators/amx/la/rawint4_backward.hpp"

static void dummy_decode(int, int, __m512bh& lo, __m512bh& hi) {
  lo = reinterpret_cast<__m512bh>(_mm512_set1_epi16(0x3f80));
  hi = reinterpret_cast<__m512bh>(_mm512_set1_epi16(0x3f80));
}

void force_emit(const float* g, const float* u, uint16_t* p, size_t sz,
                const uint16_t* in, const uint16_t* panel, int m, int k, int n,
                int begin, int width, const int* r2t, float* out) {
  rawint4::pack_gate_up_coeff(g, u, p, sz);
  rawint4::vector_matmul(in, panel, m, k, n, begin, width, r2t, out, dummy_decode, 128);
  rawint4::vector_matmul(in, static_cast<const uint16_t*>(nullptr), m, k, n, begin, width, r2t, out, dummy_decode);
  rawint4::tile_matmul(in, panel, m, k, n, begin, width, r2t, out, 128);
}

int main() { return 0; }
"""
    )
    subprocess.run(
        [
            compiler,
            *_base_flags(),
            "-I",
            str(root),
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
    )
    asm = subprocess.check_output([objdump, "-d", "-C", str(binary)], text=True)
    checked = 0
    total_spills = 0
    in_target = False
    for line in asm.splitlines():
        if "<" in line and line.rstrip().endswith(">:"):
            in_target = (
                "rawint4::vector_matmul_rows" in line
                or "rawint4::tile_matmul" in line
                or "force_emit" in line
            )
            if in_target:
                checked += 1
            continue
        if in_target:
            if not line.strip():
                in_target = False
                continue
            if "%zmm" in line and "%rsp" in line:
                total_spills += 1
    assert checked > 0, "expected rawint4 kernel symbols in disassembly"
    assert total_spills == 0, f"unexpected ZMM stack spills in rawint4 kernels: {total_spills}"


def test_rawint4_backward_header_no_avx512_bf16_compile(tmp_path: Path):
    compiler = shutil.which("c++") or shutil.which("g++")
    if not compiler:
        pytest.skip("requires C++20 compiler")

    root = Path(__file__).resolve().parents[2]
    harness = tmp_path / "no_bf16_compile.cpp"
    harness.write_text(
        """// SPDX-License-Identifier: Apache-2.0
#include "operators/amx/la/rawint4_backward.hpp"
int main() { return 0; }
"""
    )
    subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-O2",
            "-mavx2",
            "-I",
            str(root),
            str(harness),
            "-o",
            str(tmp_path / "no_bf16_bin"),
        ],
        check=True,
    )


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        test_rawint4_backward_roofline(p)
        test_rawint4_backward_roofline_sanitized(p)
        test_rawint4_backward_no_zmm_spills(p)
        test_rawint4_backward_header_no_avx512_bf16_compile(p)
    print("ALL_RAWINT4_BACKWARD_TESTS_PASSED")
