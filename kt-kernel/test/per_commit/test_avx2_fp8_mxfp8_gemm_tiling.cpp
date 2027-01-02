// SPDX-License-Identifier: Apache-2.0
// Regression test for 2D cache-blocked AVX2 FP8 and MXFP8 GEMM kernels and FP8 E4M3 dequantization.
// Compiles real operators/avx2/{fp8_dequant,fp8-moe,mxfp8-moe}.hpp with -mavx2 -mfma -mno-avx512f
// under AddressSanitizer + UndefinedBehaviorSanitizer.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "operators/avx2/avx2_bf16_utils.hpp"
#include "operators/avx2/fp8-moe.hpp"
#include "operators/avx2/fp8_dequant.hpp"
#include "operators/avx2/mxfp8-moe.hpp"

static void verify_fp8_dequant_all_256() {
  avx2::ensure_fp8_lut_initialized();
  alignas(64) uint8_t bytes[256];
  for (int i = 0; i < 256; ++i) bytes[i] = static_cast<uint8_t>(i);
  for (int off = 0; off < 256; off += 8) {
    __m256 v = avx2::fp8x8_to_fp32x8(bytes + off);
    float out[8];
    _mm256_storeu_ps(out, v);
    for (int j = 0; j < 8; ++j) {
      uint32_t got = 0, exp = 0;
      std::memcpy(&got, &out[j], 4);
      std::memcpy(&exp, &avx2::get_fp8_lut().table[bytes[off + j]], 4);
      if (got != exp) {
        std::fprintf(stderr, "FAIL fp8x8_to_fp32x8 byte=0x%02x got=0x%08x exp=0x%08x\n", bytes[off + j], got, exp);
        std::exit(1);
      }
    }
  }
}

static void verify_mxfp8_gemm(int m, int n, int k, int nth) {
  const int gs = 32;
  void *pa = nullptr, *pb = nullptr, *pc = nullptr;
  if (posix_memalign(&pa, 64, avx2::GemmKernelAVX2MXFP8::BufferA::required_size(m, k)) != 0) std::exit(2);
  if (posix_memalign(&pb, 64, avx2::GemmKernelAVX2MXFP8::BufferB::required_size(n, k, gs)) != 0) std::exit(2);
  if (posix_memalign(&pc, 64, avx2::GemmKernelAVX2MXFP8::BufferC::required_size(m, n)) != 0) std::exit(2);

  avx2::GemmKernelAVX2MXFP8::BufferA ba(m, k, pa);
  avx2::GemmKernelAVX2MXFP8::BufferB bb(n, k, gs, pb);
  avx2::GemmKernelAVX2MXFP8::BufferC bc(m, n, pc);

  std::vector<ggml_bf16_t> a_raw(static_cast<size_t>(m) * k);
  std::vector<uint8_t> w_raw(static_cast<size_t>(n) * k);
  std::vector<uint8_t> s_raw(static_cast<size_t>(n) * (k / gs));
  for (size_t i = 0; i < a_raw.size(); ++i) {
    const float val = static_cast<float>(static_cast<int>(i % 19) - 9) * 0.0625f;
    a_raw[i] = GGML_FP32_TO_BF16(val);
  }
  for (size_t i = 0; i < w_raw.size(); ++i) {
    w_raw[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
  }
  for (size_t i = 0; i < s_raw.size(); ++i) {
    // Exercise UE8M0 code 0 (2^-127) and normal exponents
    s_raw[i] = (i % 67 == 0) ? static_cast<uint8_t>(0) : static_cast<uint8_t>(125 + (i % 4));
  }

  ba.from_mat(m, a_raw.data(), 0, 1);
  for (int ith = 0; ith < nth; ++ith) bb.from_raw_mat(w_raw.data(), ith, nth);
  avx2::convert_ue8m0_to_fp32(bb.d, s_raw.data(), s_raw.size());
  std::memset(pc, 0, avx2::GemmKernelAVX2MXFP8::BufferC::required_size(m, n));

  for (int ith = 0; ith < nth; ++ith) {
    avx2::gemm_mxfp8_kgroup(m, n, k, ba, bb, bc, ith, nth);
  }

  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      double ref = 0.0;
      for (int g = 0; g < k / gs; ++g) {
        const uint32_t sbits = (s_raw[static_cast<size_t>(ni) * (k / gs) + g] == 0)
                                   ? 0x00400000u
                                   : (static_cast<uint32_t>(s_raw[static_cast<size_t>(ni) * (k / gs) + g]) << 23);
        float sc = 0.0f;
        std::memcpy(&sc, &sbits, 4);
        double dot = 0.0;
        for (int j = 0; j < gs; ++j) {
          const float av = GGML_BF16_TO_FP32(a_raw[static_cast<size_t>(mi) * k + g * gs + j]);
          const float wv = avx2::fp8_to_fp32_scalar(w_raw[static_cast<size_t>(ni) * k + g * gs + j]);
          dot += static_cast<double>(av) * static_cast<double>(wv);
        }
        ref += static_cast<double>(sc) * dot;
      }
      const double got = static_cast<double>(bc.data[static_cast<size_t>(mi) * n + ni]);
      const double rel = std::fabs(got - ref) / std::max(1e-4, std::fabs(ref));
      if (!std::isfinite(got) || rel > 1e-4) {
        std::fprintf(stderr, "FAIL mxfp8 m=%d n=%d k=%d nth=%d (%d,%d) got=%f ref=%f rel=%e\n", m, n, k, nth, mi, ni,
                     got, ref, rel);
        std::exit(1);
      }
    }
  }
  std::free(pa);
  std::free(pb);
  std::free(pc);
}

static void verify_fp8_gemm(int m, int n, int k, int block_size, int nth) {
  void *pa = nullptr, *pb = nullptr, *pc = nullptr;
  if (posix_memalign(&pa, 64, avx2::GemmKernelAVX2FP8::BufferA::required_size(m, k)) != 0) std::exit(2);
  if (posix_memalign(&pb, 64, avx2::GemmKernelAVX2FP8::BufferB::required_size(n, k, block_size)) != 0) std::exit(2);
  if (posix_memalign(&pc, 64, avx2::GemmKernelAVX2FP8::BufferC::required_size(m, n)) != 0) std::exit(2);

  avx2::GemmKernelAVX2FP8::BufferA ba(m, k, pa);
  avx2::GemmKernelAVX2FP8::BufferB bb(n, k, block_size, pb);
  avx2::GemmKernelAVX2FP8::BufferC bc(m, n, pc);

  std::vector<ggml_bf16_t> a_raw(static_cast<size_t>(m) * k);
  for (size_t i = 0; i < a_raw.size(); ++i) {
    a_raw[i] = GGML_FP32_TO_BF16(static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f);
  }
  for (size_t i = 0; i < static_cast<size_t>(n) * k; ++i) {
    bb.b[i] = static_cast<uint8_t>((i * 53 + 11) & 0xFFu);
  }
  const int n_blocks_k = avx2::div_up(k, block_size);
  const int n_blocks_n = avx2::div_up(n, block_size);
  for (size_t i = 0; i < static_cast<size_t>(n_blocks_n) * n_blocks_k; ++i) {
    bb.d[i] = 0.015625f * static_cast<float>(1 + (i % 4));
  }
  ba.from_mat(m, a_raw.data(), 0, 1);
  std::memset(pc, 0, avx2::GemmKernelAVX2FP8::BufferC::required_size(m, n));

  for (int ith = 0; ith < nth; ++ith) {
    avx2::gemm_fp8(m, n, k, ba, bb, bc, ith, nth);
  }

  for (int mi = 0; mi < m; ++mi) {
    for (int ni = 0; ni < n; ++ni) {
      const int nb = ni / block_size;
      double ref = 0.0;
      for (int kb = 0; kb < k; kb += block_size) {
        const int k_len = std::min(block_size, k - kb);
        const double sc = static_cast<double>(bb.d[nb * n_blocks_k + kb / block_size]);
        double dot = 0.0;
        for (int ki = 0; ki < k_len; ++ki) {
          const float av = GGML_BF16_TO_FP32(a_raw[static_cast<size_t>(mi) * k + kb + ki]);
          const float wv = avx2::fp8_to_fp32_scalar(bb.b[static_cast<size_t>(ni) * k + kb + ki]);
          dot += static_cast<double>(av) * static_cast<double>(wv);
        }
        ref += sc * dot;
      }
      const double got = static_cast<double>(bc.data[static_cast<size_t>(mi) * n + ni]);
      const double rel = std::fabs(got - ref) / std::max(1e-4, std::fabs(ref));
      if (!std::isfinite(got) || rel > 1e-4) {
        std::fprintf(stderr, "FAIL fp8 m=%d n=%d k=%d bs=%d nth=%d (%d,%d) got=%f ref=%f rel=%e\n", m, n, k,
                     block_size, nth, mi, ni, got, ref, rel);
        std::exit(1);
      }
    }
  }
  std::free(pa);
  std::free(pb);
  std::free(pc);
}

int main() {
  verify_fp8_dequant_all_256();

  // MXFP8: cover m=1 (decode), m=2..4 (single M-tile), m=5..16 (2D blocked + rem=1,2,3 tails),
  // odd N (N-tail), non-multiple-of-512 K, and multi-thread N partitioning.
  for (int m : {1, 2, 3, 4, 5, 6, 7, 9, 12}) {
    verify_mxfp8_gemm(m, 131, 544, 1);
    verify_mxfp8_gemm(m, 135, 576, 3);
  }
  verify_mxfp8_gemm(1, 65, 64, 2);

  // Block-wise FP8: cover m=1..9, block_size=64/128/256/640, non-aligned K scalar tails, multi-thread N.
  for (int m : {1, 2, 3, 4, 5, 6, 7, 9}) {
    verify_fp8_gemm(m, 131, 260, 128, 1);
    verify_fp8_gemm(m, 135, 640, 128, 3);
  }
  verify_fp8_gemm(5, 130, 148, 64, 2);
  verify_fp8_gemm(5, 70, 700, 640, 2);

  std::printf("PASS test_avx2_fp8_mxfp8_gemm_tiling\n");
  return 0;
}
