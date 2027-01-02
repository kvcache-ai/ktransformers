// SPDX-License-Identifier: Apache-2.0
// Standalone C++20 unit test for kt_ue8m0::convert_ue8m0_to_fp32 across all 256 codes,
// unaligned lengths, single-lane zero isolation, and FP32->UE8M0 exponent round-trip.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "ue8m0.hpp"

static uint32_t expected_bits(uint8_t code) {
  return code == 0 ? 0x00400000u : (static_cast<uint32_t>(code) << 23);
}

static void check_buffer(const uint8_t* src, const float* dst, size_t count, const char* ctx) {
  for (size_t i = 0; i < count; ++i) {
    uint32_t got = 0;
    std::memcpy(&got, dst + i, sizeof(float));
    const uint32_t exp = expected_bits(src[i]);
    if (got != exp) {
      std::fprintf(stderr, "FAIL [%s] idx=%zu code=%u got=0x%08x exp=0x%08x\n", ctx, i, src[i], got, exp);
      std::exit(1);
    }
    const uint8_t roundtrip = static_cast<uint8_t>((got >> 23) & 0xFFu);
    if (roundtrip != src[i]) {
      std::fprintf(stderr, "FAIL [%s] roundtrip idx=%zu code=%u got=%u\n", ctx, i, src[i], roundtrip);
      std::exit(1);
    }
  }
}

int main() {
  // 1. Exhaustive bit-exact check for all 256 UE8M0 codes (0..255) + IEEE-754 numeric check.
  {
    std::vector<uint8_t> src(256);
    std::vector<float> dst(256, -1.0f);
    for (int c = 0; c < 256; ++c) src[c] = static_cast<uint8_t>(c);
    kt_ue8m0::convert_ue8m0_to_fp32(dst.data(), src.data(), src.size());
    check_buffer(src.data(), dst.data(), src.size(), "all_256_codes");

    // Verify code 0 produces exact FP32 subnormal 2^-127 (bits 0x00400000, not 0.0f).
    uint32_t b0 = 0;
    std::memcpy(&b0, dst.data(), sizeof(float));
    if (b0 != 0x00400000u) {
      std::fprintf(stderr, "FAIL code 0 bits: got=0x%08x exp=0x00400000\n", b0);
      return 1;
    }
    for (int c = 0; c < 255; ++c) {
      const float ref_val = std::ldexp(1.0f, c - 127);
      uint32_t ref_bits = 0;
      std::memcpy(&ref_bits, &ref_val, sizeof(float));
      uint32_t got_bits = 0;
      std::memcpy(&got_bits, dst.data() + c, sizeof(float));
      if (got_bits != ref_bits) {
        std::fprintf(stderr, "FAIL ldexp mismatch code=%d got=0x%08x ref=0x%08x\n", c, got_bits, ref_bits);
        return 1;
      }
    }
    if (!std::isinf(dst[255]) || std::signbit(dst[255])) {
      std::fprintf(stderr, "FAIL code 255 expected +inf, got=%f\n", dst[255]);
      return 1;
    }
  }

  // 2. All lengths 0..301 with unaligned source/destination offsets.
  {
    std::vector<uint8_t> src_buf(320);
    std::vector<float> dst_buf(320, 0.0f);
    for (size_t len = 0; len <= 301; ++len) {
      for (size_t off : {size_t(0), size_t(1), size_t(3), size_t(7)}) {
        for (size_t i = 0; i < len; ++i) {
          src_buf[off + i] = static_cast<uint8_t>((i * 37 + len * 13 + off) & 0xFF);
        }
        std::fill(dst_buf.begin() + off, dst_buf.begin() + off + len + 8, -123.0f);
        kt_ue8m0::convert_ue8m0_to_fp32(dst_buf.data() + off, src_buf.data() + off, len);
        check_buffer(src_buf.data() + off, dst_buf.data() + off, len, "unaligned_lengths");
        // Guard bytes after output must remain untouched.
        for (size_t g = 0; g < 8; ++g) {
          if (dst_buf[off + len + g] != -123.0f) {
            std::fprintf(stderr, "FAIL guard overwrite len=%zu off=%zu guard=%zu\n", len, off, g);
            return 1;
          }
        }
      }
    }
  }

  // 3. Single-lane code==0 isolation across every position in a 64-element block.
  {
    std::vector<uint8_t> src(64, 127);
    std::vector<float> dst(64, 0.0f);
    for (size_t pos = 0; pos < 64; ++pos) {
      std::fill(src.begin(), src.end(), static_cast<uint8_t>(127));
      src[pos] = 0;
      kt_ue8m0::convert_ue8m0_to_fp32(dst.data(), src.data(), src.size());
      check_buffer(src.data(), dst.data(), src.size(), "single_lane_zero");
    }
  }

  const char* tier =
#if defined(__AVX512F__)
      "AVX512F";
#elif defined(__AVX2__)
      "AVX2";
#else
      "SCALAR";
#endif
  std::printf("PASS test_mxfp8_ue8m0_conversion [%s]\n", tier);
  return 0;
}
