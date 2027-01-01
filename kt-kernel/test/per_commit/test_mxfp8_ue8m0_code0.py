import os
import re
import shutil
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0.5, suite="default")

KT_KERNEL_ROOT = Path(__file__).resolve().parents[2]
AMX_MXFP8_HEADER = KT_KERNEL_ROOT / "operators" / "amx" / "mxfp8-moe.hpp"
AVX2_MXFP8_HEADER = KT_KERNEL_ROOT / "operators" / "avx2" / "mxfp8-moe.hpp"


def _extract_cpp_function(source: str, func_name: str) -> str:
    match = re.search(rf"static\s+inline\s+void\s+{re.escape(func_name)}\s*\(", source)
    if match is None:
        raise AssertionError(f"Could not find {func_name} in header")
    start = match.start()
    brace_open = source.find("{", match.end())
    if brace_open < 0:
        raise AssertionError(f"Missing opening brace for {func_name}")
    depth = 0
    for idx in range(brace_open, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : idx + 1]
    raise AssertionError(f"Unclosed function body for {func_name}")


def _normalize_ws(code: str) -> str:
    return re.sub(r"\s+", " ", code).strip()


class TestMxfp8Ue8m0Code0(unittest.TestCase):
    def test_amx_and_avx2_convert_ue8m0_to_fp32_stay_in_sync_with_code0_subnormal(self):
        amx_fn = _extract_cpp_function(AMX_MXFP8_HEADER.read_text(encoding="utf-8"), "convert_ue8m0_to_fp32")
        avx2_fn = _extract_cpp_function(AVX2_MXFP8_HEADER.read_text(encoding="utf-8"), "convert_ue8m0_to_fp32")

        self.assertEqual(_normalize_ws(amx_fn), _normalize_ws(avx2_fn))
        self.assertIn("0x00400000", amx_fn)
        self.assertIn("_mm256_cmpeq_epi32", amx_fn)

        # Verify IEEE-754 FP32 bit representation 0x00400000 equals OCP UE8M0 2^-127
        # and bits 23..30 are 0 so fast_fp32_to_ue8m0 round-trips code 0 -> 0.
        val = struct.unpack("<f", struct.pack("<I", 0x00400000))[0]
        self.assertEqual(val, 2.0**-127)
        self.assertEqual((0x00400000 >> 23) & 0xFF, 0)

    def test_native_avx2_convert_ue8m0_to_fp32_and_roundtrip(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if cxx is None:
            return

        amx_fn = _extract_cpp_function(AMX_MXFP8_HEADER.read_text(encoding="utf-8"), "convert_ue8m0_to_fp32")
        avx2_fn = _extract_cpp_function(AVX2_MXFP8_HEADER.read_text(encoding="utf-8"), "convert_ue8m0_to_fp32")
        avx2_rev_fn = _extract_cpp_function(AVX2_MXFP8_HEADER.read_text(encoding="utf-8"), "fast_fp32_to_ue8m0")

        harness = f"""
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

namespace amx_impl {{
{amx_fn}
}}

namespace avx2_impl {{
{avx2_fn}
{avx2_rev_fn}
}}

int main() {{
  _MM_SET_FLUSH_ZERO_MODE(_MM_FLUSH_ZERO_OFF);
  _MM_SET_DENORMALS_ZERO_MODE(_MM_DENORMALS_ZERO_OFF);

  const size_t sizes[] = {{1, 7, 8, 9, 15, 16, 256, 263}};
  for (size_t count : sizes) {{
    std::vector<uint8_t> src(count);
    for (size_t i = 0; i < count; ++i) {{
      src[i] = static_cast<uint8_t>(i & 0xFF);
    }}
    std::vector<float> dst_amx(count, -1.0f);
    std::vector<float> dst_avx2(count, -1.0f);
    amx_impl::convert_ue8m0_to_fp32(dst_amx.data(), src.data(), count);
    avx2_impl::convert_ue8m0_to_fp32(dst_avx2.data(), src.data(), count);

    for (size_t i = 0; i < count; ++i) {{
      uint32_t expected = src[i] == 0 ? 0x00400000u : (static_cast<uint32_t>(src[i]) << 23);
      uint32_t got_amx = 0, got_avx2 = 0;
      std::memcpy(&got_amx, &dst_amx[i], sizeof(uint32_t));
      std::memcpy(&got_avx2, &dst_avx2[i], sizeof(uint32_t));
      if (got_amx != expected || got_avx2 != expected) {{
        return 10 + static_cast<int>(i & 0x3F);
      }}
    }}

    std::vector<uint8_t> roundtrip(count, 0xAA);
    avx2_impl::fast_fp32_to_ue8m0(roundtrip.data(), dst_avx2.data(), count);
    if (roundtrip != src) {{
      return 90;
    }}
  }}

  // Explicitly test single code-0 at each lane 0..7 in an 8-element vector.
  for (size_t lane = 0; lane < 8; ++lane) {{
    uint8_t src[8] = {{127, 127, 127, 127, 127, 127, 127, 127}};
    src[lane] = 0;
    float dst[8];
    amx_impl::convert_ue8m0_to_fp32(dst, src, 8);
    for (size_t j = 0; j < 8; ++j) {{
      uint32_t got = 0;
      std::memcpy(&got, &dst[j], sizeof(uint32_t));
      uint32_t exp_bits = (j == lane) ? 0x00400000u : (127u << 23);
      if (got != exp_bits) return 100 + static_cast<int>(lane);
    }}
  }}
  return 0;
}}
"""
        with TemporaryDirectory() as tmp:
            src_path = Path(tmp) / "harness.cpp"
            exe_path = Path(tmp) / ("harness.exe" if os.name == "nt" else "harness")
            src_path.write_text(harness, encoding="utf-8")
            comp = subprocess.run(
                [cxx, "-std=c++17", "-O2", "-mavx2", str(src_path), "-o", str(exe_path)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(comp.returncode, 0, msg=comp.stderr)
            run = subprocess.run([str(exe_path)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=run.stderr)


if __name__ == "__main__":
    unittest.main()
