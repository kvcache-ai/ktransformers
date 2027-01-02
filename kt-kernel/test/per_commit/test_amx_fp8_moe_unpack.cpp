// SPDX-License-Identifier: Apache-2.0
//
// Standalone per-commit correctness, guard-byte, and ISA verification test for
// AMX_FP8_MOE_TP and AMX_FP8_PERCHANNEL_MOE_TP weight unpack kernels.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "operators/amx/fp8-moe.hpp"
#include "operators/amx/fp8-perchannel-moe.hpp"

namespace {

void ref_unpack_nk_block(const uint8_t* src, uint8_t* dst, size_t dst_row_stride) {
  static constexpr int row_map[8] = {0, 16, 4, 20, 8, 24, 12, 28};
  const uint64_t* src64 = reinterpret_cast<const uint64_t*>(src);
  for (int packed_i = 0; packed_i < 8; packed_i++) {
    const int base_row = row_map[packed_i];
    for (int r = 0; r < 4; r++) {
      uint8_t* row_dst = dst + (size_t)(base_row + r) * dst_row_stride;
      const int shift = r * 16;
      for (int j = 0; j < 16; j++) {
        const uint16_t v = static_cast<uint16_t>(src64[8 * j + packed_i] >> shift);
        std::memcpy(row_dst + (size_t)j * 2, &v, sizeof(v));
      }
    }
  }
}

void ref_unpack_4nk_blocks(const uint8_t* src[4], uint8_t* dst, size_t dst_row_stride) {
  for (int b = 0; b < 4; b++) {
    ref_unpack_nk_block(src[b], dst + (size_t)b * 32, dst_row_stride);
  }
}

void fill_pattern(std::vector<uint8_t>& buf, uint32_t seed) {
  uint32_t x = seed;
  for (size_t i = 0; i < buf.size(); i++) {
    x = x * 1664525u + 1013904223u;
    buf[i] = static_cast<uint8_t>((x >> 16) ^ (i * 131u + 17u));
  }
}

template <typename Unpack1Fn, typename Unpack4Fn>
void verify_operator_unpack(const char* label, Unpack1Fn unpack1, Unpack4Fn unpack4) {
  constexpr uint8_t kGuard = 0xA5;
  constexpr size_t kPad = 64;

  const uint8_t edge_patterns[6] = {0x00, 0xFF, 0x7F, 0x80, 0x55, 0xAA};
  const size_t strides[6] = {32, 37, 64, 128, 141, 256};

  for (uint8_t pat : edge_patterns) {
    std::vector<uint8_t> src(4 * 1024);
    fill_pattern(src, 0x12345678u + pat);
    // Inject adversarial edge bytes into qword boundaries.
    for (size_t i = 0; i < 1024; i += 17) {
      src[i] = pat;
    }

    for (size_t stride : strides) {
      const size_t required = (stride >= 128) ? (32 * stride) : (31 * stride + 128);
      const size_t buf_bytes = kPad + required + kPad;
      std::vector<uint8_t> dst_ref(buf_bytes, kGuard);
      std::vector<uint8_t> dst_opt(buf_bytes, kGuard);

      ref_unpack_nk_block(src.data(), dst_ref.data() + kPad, stride);
      unpack1(src.data(), dst_opt.data() + kPad, stride);

      for (int r = 0; r < 32; r++) {
        const size_t row_off = kPad + (size_t)r * stride;
        for (size_t c = 0; c < 32; c++) {
          if (dst_ref[row_off + c] != dst_opt[row_off + c]) {
            std::fprintf(stderr, "FAIL %s unpack_nk_block pat=0x%02x stride=%zu r=%d c=%zu ref=%u opt=%u\n", label,
                         pat, stride, r, c, dst_ref[row_off + c], dst_opt[row_off + c]);
            std::exit(1);
          }
        }
        for (size_t c = 32; c < stride; c++) {
          if (dst_opt[row_off + c] != kGuard) {
            std::fprintf(stderr, "FAIL %s unpack_nk_block tail guard corrupted stride=%zu r=%d c=%zu\n", label, stride,
                         r, c);
            std::exit(1);
          }
        }
      }
      for (size_t i = 0; i < kPad; i++) {
        if (dst_opt[i] != kGuard || dst_opt[buf_bytes - kPad + i] != kGuard) {
          std::fprintf(stderr, "FAIL %s unpack_nk_block outer guard corrupted stride=%zu idx=%zu\n", label, stride, i);
          std::exit(1);
        }
      }

      // 4-block unpack + guard verification.
      std::fill(dst_ref.begin(), dst_ref.end(), kGuard);
      std::fill(dst_opt.begin(), dst_opt.end(), kGuard);
      const uint8_t* ptrs[4] = {src.data(), src.data() + 1024, src.data() + 2048, src.data() + 3072};
      ref_unpack_4nk_blocks(ptrs, dst_ref.data() + kPad, stride);
      unpack4(ptrs, dst_opt.data() + kPad, stride);

      for (int r = 0; r < 32; r++) {
        const size_t row_off = kPad + (size_t)r * stride;
        for (size_t c = 0; c < 128; c++) {
          if (dst_ref[row_off + c] != dst_opt[row_off + c]) {
            std::fprintf(stderr, "FAIL %s unpack_4nk_blocks pat=0x%02x stride=%zu r=%d c=%zu ref=%u opt=%u\n", label,
                         pat, stride, r, c, dst_ref[row_off + c], dst_opt[row_off + c]);
            std::exit(1);
          }
        }
        for (size_t c = 128; c < stride; c++) {
          if (dst_opt[row_off + c] != kGuard) {
            std::fprintf(stderr, "FAIL %s unpack_4nk_blocks tail guard corrupted stride=%zu r=%d c=%zu\n", label,
                         stride, r, c);
            std::exit(1);
          }
        }
      }
      for (size_t i = 0; i < kPad; i++) {
        if (dst_opt[i] != kGuard || dst_opt[buf_bytes - kPad + i] != kGuard) {
          std::fprintf(stderr, "FAIL %s unpack_4nk_blocks outer guard corrupted stride=%zu idx=%zu\n", label, stride,
                       i);
          std::exit(1);
        }
      }
    }
  }

  // Mixed 4-block + remainder 1-block matrix reconstruction (32 x 224).
  constexpr size_t kMatK = 224;
  std::vector<uint8_t> src_mat(32 * kMatK);
  fill_pattern(src_mat, 0x9E3779B9u);
  std::vector<uint8_t> dst_ref(32 * kMatK, 0);
  std::vector<uint8_t> dst_opt(32 * kMatK, 0);

  int k = 0;
  for (; k + 128 <= static_cast<int>(kMatK); k += 128) {
    const uint8_t* p[4] = {src_mat.data() + k, src_mat.data() + k + 32, src_mat.data() + k + 64,
                           src_mat.data() + k + 96};
    ref_unpack_4nk_blocks(p, dst_ref.data() + k, kMatK);
    unpack4(p, dst_opt.data() + k, kMatK);
  }
  for (; k < static_cast<int>(kMatK); k += 32) {
    ref_unpack_nk_block(src_mat.data() + k, dst_ref.data() + k, kMatK);
    unpack1(src_mat.data() + k, dst_opt.data() + k, kMatK);
  }
  if (dst_ref != dst_opt) {
    std::fprintf(stderr, "FAIL %s mixed 32x224 matrix mismatch\n", label);
    std::exit(1);
  }

  // fast_memcpy edge-size test.
  const size_t copy_sizes[9] = {0, 1, 7, 63, 64, 65, 127, 128, 257};
  std::vector<uint8_t> cs(300), cd(300, 0);
  fill_pattern(cs, 0xCAFEBABEu);
  using UnpackT = decltype(&AMX_FP8_MOE_TP<>::unpack_nk_block);
  (void)sizeof(UnpackT);
  AMX_FP8_MOE_TP<>::fast_memcpy(cd.data(), cs.data(), 257);
  if (std::memcmp(cd.data(), cs.data(), 257) != 0) {
    std::fprintf(stderr, "FAIL %s fast_memcpy mismatch\n", label);
    std::exit(1);
  }
  for (size_t sz : copy_sizes) {
    std::fill(cd.begin(), cd.end(), 0xCC);
    AMX_FP8_PERCHANNEL_MOE_TP<>::fast_memcpy(cd.data(), cs.data(), sz);
    if (sz > 0 && std::memcmp(cd.data(), cs.data(), sz) != 0) {
      std::fprintf(stderr, "FAIL %s perchannel fast_memcpy mismatch sz=%zu\n", label, sz);
      std::exit(1);
    }
    if (cd[sz] != 0xCC) {
      std::fprintf(stderr, "FAIL %s perchannel fast_memcpy overrun sz=%zu\n", label, sz);
      std::exit(1);
    }
  }
}

}  // namespace

__attribute__((noinline)) void sym_unpack_nk_fp8(const uint8_t* __restrict src, uint8_t* __restrict dst,
                                                 size_t dst_row_stride) {
  AMX_FP8_MOE_TP<>::unpack_nk_block(src, dst, dst_row_stride);
}

__attribute__((noinline)) void sym_unpack_4nk_fp8(const uint8_t* __restrict src[4], uint8_t* __restrict dst,
                                                  size_t dst_row_stride) {
  AMX_FP8_MOE_TP<>::unpack_4nk_blocks(src, dst, dst_row_stride);
}

__attribute__((noinline)) void sym_unpack_nk_fp8_pc(const uint8_t* __restrict src, uint8_t* __restrict dst,
                                                    size_t dst_row_stride) {
  AMX_FP8_PERCHANNEL_MOE_TP<>::unpack_nk_block(src, dst, dst_row_stride);
}

__attribute__((noinline)) void sym_unpack_4nk_fp8_pc(const uint8_t* __restrict src[4], uint8_t* __restrict dst,
                                                     size_t dst_row_stride) {
  AMX_FP8_PERCHANNEL_MOE_TP<>::unpack_4nk_blocks(src, dst, dst_row_stride);
}

int main() {
  verify_operator_unpack(
      "AMX_FP8_MOE_TP", [](const uint8_t* s, uint8_t* d, size_t st) { sym_unpack_nk_fp8(s, d, st); },
      [](const uint8_t* s[4], uint8_t* d, size_t st) { sym_unpack_4nk_fp8(s, d, st); });

  verify_operator_unpack(
      "AMX_FP8_PERCHANNEL_MOE_TP", [](const uint8_t* s, uint8_t* d, size_t st) { sym_unpack_nk_fp8_pc(s, d, st); },
      [](const uint8_t* s[4], uint8_t* d, size_t st) { sym_unpack_4nk_fp8_pc(s, d, st); });

  std::printf("PASS test_amx_fp8_moe_unpack\n");
  return 0;
}
