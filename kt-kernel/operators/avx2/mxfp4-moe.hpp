/**
 * @Description  : AVX2 MXFP4 MoE operator for DeepSeek V4 native inference
 * SPDX-License-Identifier: Apache-2.0
 *
 * MXFP4 stores FP4 E2M1 weights nibble-packed (2 values per byte), plus
 * per-group-32 FP32 scales. This AVX2 backend dequantizes FP4→FP32 via SSSE3
 * PSHUFB lookup tables, then accumulates with BF16 activations using
 * _mm256_fmadd_ps. No AVX-512 required.
 *
 * FP4 E2M1 values: {0, ±0.5, ±1.0, ±1.5, ±2.0, ±3.0, ±4.0, ±6.0}
 **/
#ifndef CPUINFER_OPERATOR_AVX2_MXFP4_MOE_H
#define CPUINFER_OPERATOR_AVX2_MXFP4_MOE_H

#include <immintrin.h>
#include <tmmintrin.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "avx2_bf16_gemm.hpp"
#include "avx2_bf16_utils.hpp"
#include "moe_base.hpp"

namespace avx2 {

// ============================================================================
// AVX2 MXFP4 GemmKernel
// Weights: FP4 E2M1 nibble-packed, per-group-32 FP32 scales
// Activations: BF16; Output: FP32
// ============================================================================
struct GemmKernelAVX2MXFP4 {
  using dt = uint8_t;
  using output_t = float;
  static constexpr int M_STEP = 1;
  static constexpr int N_STEP = 8;
  static constexpr int K_STEP = 32;
  static constexpr int N_BLOCK = 64;
  static constexpr int K_BLOCK = 128;
  static constexpr double ELEMENT_SIZE = 0.5;

  static void config() {}
  static int recommended_nth(int n) { return std::max(1, div_up(n, N_BLOCK)); }
  static std::pair<int, int> split_range_n(int n, int ith, int nth) { return split_range(n, ith, nth); }
  static std::string name() { return "AVX2_MXFP4"; }

  // FP4 E2M1 → BF16 lookup tables (low byte and high byte of BF16)
  // Identical to amx/fp4-moe.hpp GemmKernel224MXFP4SmallKGroup LUTs
  alignas(16) static constexpr uint8_t fp4_bf16_lo[16] = {0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0,
                                                          0x00, 0x00, 0x80, 0xC0, 0x00, 0x40, 0x80, 0xC0};
  alignas(16) static constexpr uint8_t fp4_bf16_hi[16] = {0x00, 0x3F, 0x3F, 0x3F, 0x40, 0x40, 0x40, 0x40,
                                                          0x80, 0xBF, 0xBF, 0xBF, 0xC0, 0xC0, 0xC0, 0xC0};

  // Dequantize 4 packed bytes (= 8 FP4 E2M1 nibbles) → 8 FP32 values.
  //
  // Nibble order: packed[j] = {lo_nib = column 2j, hi_nib = column 2j+1}
  // Output order: columns 0, 1, 2, ..., 7 (sequential).
  //
  // Algorithm: SSSE3 PSHUFB table lookup → 8 BF16 values → BF16-to-FP32
  // (zero-extend uint16 to uint32, shift left 16).
  __attribute__((always_inline)) static inline __m256 fp4x8_to_fp32(const uint8_t* packed, __m128i lut_lo,
                                                                    __m128i lut_hi) {
    int32_t raw;
    std::memcpy(&raw, packed, 4);
    __m128i data = _mm_cvtsi32_si128(raw);
    __m128i lo_mask = _mm_set1_epi8(0x0F);

    // Extract lo nibbles (bits 0-3) and hi nibbles (bits 4-7)
    __m128i lo_nib = _mm_and_si128(data, lo_mask);
    __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(data, 4), lo_mask);

    // PSHUFB: BF16 byte lookup for each set of nibbles
    __m128i lo_bf16 = _mm_unpacklo_epi8(_mm_shuffle_epi8(lut_lo, lo_nib),
                                        _mm_shuffle_epi8(lut_hi, lo_nib));  // 4 BF16: cols {0,2,4,6}
    __m128i hi_bf16 = _mm_unpacklo_epi8(_mm_shuffle_epi8(lut_lo, hi_nib),
                                        _mm_shuffle_epi8(lut_hi, hi_nib));  // 4 BF16: cols {1,3,5,7}

    // Interleave: {col0,col1,col2,...,col7} in sequential order
    __m128i bf16_8 = _mm_unpacklo_epi16(lo_bf16, hi_bf16);  // 8 × BF16 in 128 bits

    // BF16 → FP32: zero-extend u16 → u32, then shift left 16
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bf16_8), 16));
  }

  // Scalar dequant of a single nibble index (for tail handling)
  static inline float fp4_scalar(uint8_t nib) {
    const uint32_t bf16_bits = (uint32_t)fp4_bf16_lo[nib] | ((uint32_t)fp4_bf16_hi[nib] << 8);
    const uint32_t fp32_bits = bf16_bits << 16;
    float result;
    std::memcpy(&result, &fp32_bits, sizeof(float));
    return result;
  }

  // ---- Buffer types --------------------------------------------------------

  // Decode emission order of the 256-bit PSHUFB group decode in gemm_mxfp4:
  // activations are stored pre-permuted so the inner loops pair weights and
  // activations with plain loads.
  static constexpr int kGroupPerm[32] = {0,  2,  4,  6,  1,  3,  5,  7,  8,  10, 12, 14, 9,  11, 13, 15,
                                         16, 18, 20, 22, 17, 19, 21, 23, 24, 26, 28, 30, 25, 27, 29, 31};

  struct BufferA {
    ggml_bf16_t* data = nullptr;
    // Pre-permuted FP32 copy of the same rows (null when k % 32 != 0). Filled
    // once per expert by from_mat. Previously every gemm_mxfp4 call — one per
    // 64-row weight slice, 36-80 per expert in prefill — redid this conversion
    // for the whole m x k block, which was ~40% of such a task.
    float* perm = nullptr;
    // Rows the pre-permuted copy holds. Filled by from_mat only for prefill-
    // sized inputs: writing and reading it for the 1-8 rows of a decode step
    // cost 13-30% of single-stream decode (Qwen3.8-Flash-Next 36.4 -> 31.7
    // tok/s, DeepSeek V4.1-Flash 34 -> 24), while the gemm's own per-thread
    // scratch stays hot in cache at those sizes.
    int perm_m = 0;
    static constexpr int kPermMinRows = 16;
    size_t max_m = 0, k = 0;

    BufferA() = default;
    BufferA(size_t m, size_t k_, int /*group_size*/, void* ptr) : max_m(m), k(k_) { set_data(ptr); }

    static size_t required_size(size_t m, size_t k, int /*group_size*/) {
      return m * k * (sizeof(ggml_bf16_t) + sizeof(float));
    }
    void set_data(void* ptr) {
      data = (ggml_bf16_t*)ptr;
      perm = (k % 32 == 0) ? (float*)((uint8_t*)ptr + max_m * k * sizeof(ggml_bf16_t)) : nullptr;
    }

    void from_mat(int m, const ggml_bf16_t* src, int ith, int nth) {
      int m_start = 0, m_end = m;
      if (!(ith == 0 && nth == 1)) {
        auto r = split_range(m, ith, nth);
        m_start = r.first;
        m_end = r.second;
      }
      std::memcpy(data + (size_t)m_start * k, src + (size_t)m_start * k,
                  (size_t)(m_end - m_start) * k * sizeof(ggml_bf16_t));
      if (perm == nullptr || m < kPermMinRows) {
        perm_m = 0;
        return;
      }
      perm_m = m;
      const int groups = (int)(k / 32);
      for (int mi = m_start; mi < m_end; mi++) {
        const ggml_bf16_t* a_row = src + (size_t)mi * k;
        float* p_row = perm + (size_t)mi * k;
        for (int g = 0; g < groups; g++) {
          const int base = g * 32;
          float* dst = p_row + base;
          for (int j = 0; j < 32; j++) dst[j] = GGML_BF16_TO_FP32(a_row[base + kGroupPerm[j]]);
        }
      }
    }
  };

  struct BufferB {
    uint8_t* b = nullptr;  // nibble-packed FP4 (may be nullptr in scale-only mode)
    float* d = nullptr;    // FP32 group scales
    uint8_t* e = nullptr;  // 1-byte E8M0 exponent copy of d for decode fast path

    bool build_e8m0() {
      if (e != nullptr) return true;
      if (d == nullptr) return false;
      const size_t cnt = (size_t)n * k_group_count;
      uint8_t* buf = (uint8_t*)std::aligned_alloc(64, (cnt + 63) & ~(size_t)63);
      if (buf == nullptr) return false;
      for (size_t i = 0; i < cnt; i++) {
        uint32_t bits;
        std::memcpy(&bits, &d[i], sizeof(bits));
        const uint32_t ex = bits >> 23;
        if ((bits & 0x807FFFFFu) != 0 || ex == 0 || ex == 255) {
          std::free(buf);
          return false;
        }
        buf[i] = (uint8_t)ex;
      }
      e = buf;
      return true;
    }
    int n = 0, k = 0, k_group_size = 0, k_group_count = 0;

    BufferB() = default;

    // Full allocation: b and d packed into a single aligned block.
    BufferB(int n_, int k_, int k_group_size_, void* ptr)
        : b((uint8_t*)ptr), n(n_), k(k_), k_group_size(k_group_size_) {
      if (k_group_size <= 0 || k % k_group_size != 0 || k % 8 != 0)
        throw std::runtime_error("MXFP4 AVX2 requires k % group_size == 0 and k % 8 == 0");
      k_group_count = k / k_group_size;
      d = (float*)((uint8_t*)ptr + (size_t)n * k / 2);
    }

    // Scale-only: b is set externally from mmap'd safetensor data.
    BufferB(int n_, int k_, int k_group_size_, void* scale_ptr, std::nullptr_t)
        : b(nullptr), n(n_), k(k_), k_group_size(k_group_size_) {
      if (k_group_size <= 0 || k % k_group_size != 0 || k % 8 != 0)
        throw std::runtime_error("MXFP4 AVX2 requires k % group_size == 0 and k % 8 == 0");
      k_group_count = k / k_group_size;
      d = (float*)scale_ptr;
    }

    static size_t required_size(size_t n, size_t k, int k_group_size) {
      return n * k / 2 + n * (k / k_group_size) * sizeof(float);
    }
    static size_t required_size_scale_only(size_t n, size_t k, int k_group_size) {
      return n * (k / k_group_size) * sizeof(float);
    }

    void from_raw_mat(const uint8_t* proj, int ith, int nth) {
      if (b == nullptr) return;
      auto [n_start, n_end] = split_range(n, ith, nth);
      const size_t row_bytes = (size_t)k / 2;
      std::memcpy(b + n_start * row_bytes, proj + n_start * row_bytes, (size_t)(n_end - n_start) * row_bytes);
    }
  };

  struct BufferC {
    float* data = nullptr;
    size_t max_m = 0, n = 0;

    BufferC() = default;
    BufferC(size_t m, size_t n_, void* ptr) : data((float*)ptr), max_m(m), n(n_) {}

    static size_t required_size(size_t m, size_t n) { return m * n * sizeof(float); }
    void set_data(void* ptr) { data = (float*)ptr; }

    void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
      auto [n_start, n_end] = split_range((int)n, ith, nth);
      for (int mi = 0; mi < m; mi++) {
        float* src_row = data + (size_t)mi * n;
        ggml_bf16_t* dst_row = dst + (size_t)mi * n;
        int j = n_start;
        for (; j + 8 <= n_end; j += 8) store_fp32_to_bf16(dst_row + j, _mm256_loadu_ps(src_row + j));
        for (; j < n_end; j++) dst_row[j] = GGML_FP32_TO_BF16(src_row[j]);
      }
    }
  };
};

// ============================================================================
// Compute: M tokens × N output neurons, K inner dimension, group_size scale
//
// N-outer loop: each weight row loaded once and shared across M tokens.
// 4-token M-blocking for prefill: weight decode amortized over 4 activations.
// ============================================================================
static inline __m256 kt_mxfp4_scale(const float* b_scales, const uint8_t* b_exp, int g) {
  if (b_exp == nullptr) return _mm256_broadcast_ss(&b_scales[g]);
  return _mm256_castsi256_ps(_mm256_set1_epi32((int)b_exp[g] << 23));
}

static void gemm_mxfp4(int m, int n, int k, GemmKernelAVX2MXFP4::BufferA& a, GemmKernelAVX2MXFP4::BufferB& b,
                       GemmKernelAVX2MXFP4::BufferC& c, int ith, int nth) {
  // H3: Check weight buffer is not null
  if (b.b == nullptr) {
    throw std::runtime_error("gemm_mxfp4: weight buffer (b.b) is null");
  }
  auto [n_start, n_end] = split_range(n, ith, nth);
  const int group_count = b.k_group_count;
  const int group_size = b.k_group_size;
  const size_t row_bytes = (size_t)k / 2;

  const __m128i lut_lo = _mm_load_si128((const __m128i*)GemmKernelAVX2MXFP4::fp4_bf16_lo);
  const __m128i lut_hi = _mm_load_si128((const __m128i*)GemmKernelAVX2MXFP4::fp4_bf16_hi);

  // --------------------------------------------------------------------------
  // Fast path (decode AND prefill): one whole 32-value k-group is decoded per
  // iteration with 256-bit PSHUFB.  The decode naturally emits values in a
  // fixed in-lane permutation; rather than reordering the weights (extra
  // shuffle uops on Zen2's two shuffle pipes, which is exactly what limits
  // the generic path), every activation row is converted to FP32 once in that
  // same permuted order, so the inner loops pair weights and activations with
  // plain loads and FMAs.  unpack(zero, u16) fuses the BF16→FP32 widen and
  // <<16 into a single shuffle.  Tokens are processed in blocks of 4 so each
  // decoded group is amortized over 4 accumulators (16 ymm live: 4 weights +
  // 4 group accumulators + 4 totals + LUTs); the remainder uses the
  // single-row loop.  Very large per-expert batches fall back to the generic
  // path to bound the per-thread FP32 staging buffer.
  // --------------------------------------------------------------------------
  if (group_size == 32 && (k % 32) == 0 && (a.perm != nullptr || (size_t)m * (size_t)k <= (size_t)(4 << 20))) {
    // Decode emission order within each 32-value group (see w0..w3 below).
    const int* kPerm = GemmKernelAVX2MXFP4::kGroupPerm;
    static thread_local std::vector<float> a_perm_storage;
    const float* a_perm = (a.perm != nullptr && a.perm_m >= m) ? a.perm : nullptr;
    if (a_perm == nullptr) {
      if (a_perm_storage.size() < (size_t)m * k) a_perm_storage.resize((size_t)m * k);
      float* tmp = a_perm_storage.data();
      for (int mi = 0; mi < m; mi++) {
        const ggml_bf16_t* a_row = a.data + (size_t)mi * a.k;
        float* p_row = tmp + (size_t)mi * k;
        for (int g = 0; g < group_count; g++) {
          const int base = g * 32;
          float* dst = p_row + base;
          for (int j = 0; j < 32; j++) dst[j] = GGML_BF16_TO_FP32(a_row[base + kPerm[j]]);
        }
      }
      a_perm = tmp;
    }

    const __m256i lut_lo256 = _mm256_broadcastsi128_si256(lut_lo);
    const __m256i lut_hi256 = _mm256_broadcastsi128_si256(lut_hi);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i nib_mask = _mm_set1_epi8(0x0F);

// Decode one 32-value k-group at b_row+g*16 into w0..w3:
// w0: cols {0,2,4,6 | 1,3,5,7};  w1: {8,10,12,14 | 9,11,13,15}
// w2: {16,...,22 | 17,...,23};   w3: {24,...,30 | 25,...,31}
#define KT_MXFP4_DECODE_GROUP(b_row, g)                                              \
  const __m128i raw = _mm_loadu_si128((const __m128i*)((b_row) + (size_t)(g) * 16)); \
  const __m128i lo = _mm_and_si128(raw, nib_mask);                                   \
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask);                \
  const __m256i v = _mm256_set_m128i(hi, lo);                                        \
  const __m256i bl = _mm256_shuffle_epi8(lut_lo256, v);                              \
  const __m256i bh = _mm256_shuffle_epi8(lut_hi256, v);                              \
  const __m256i u16a = _mm256_unpacklo_epi8(bl, bh);                                 \
  const __m256i u16b = _mm256_unpackhi_epi8(bl, bh);                                 \
  const __m256 w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16a));       \
  const __m256 w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16a));       \
  const __m256 w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16b));       \
  const __m256 w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16b))

    // KT_MXFP4_REM_ROWS=0 runs the remaining 2-3 rows one at a time, as before
    static const bool kRemRows = [] {
      const char* v = std::getenv("KT_MXFP4_REM_ROWS");
      return v ? std::atoi(v) != 0 : true;
    }();
    auto rem_rows = [&](auto nr_const, int mi0, int ni, const uint8_t* b_row, const float* b_scales, const uint8_t* b_exp) {
      constexpr int NR = decltype(nr_const)::value;
      __m256 ta[NR], tb[NR];
#pragma GCC unroll 3
      for (int r = 0; r < NR; r++) ta[r] = tb[r] = _mm256_setzero_ps();
      for (int g = 0; g < group_count; g++) {
        KT_MXFP4_DECODE_GROUP(b_row, g);
        const __m256 sv = kt_mxfp4_scale(b_scales, b_exp, g);
#pragma GCC unroll 3
        for (int r = 0; r < NR; r++) {
          const float* ap = a_perm + (size_t)(mi0 + r) * k + (size_t)g * 32;
          __m256 gacc = _mm256_mul_ps(_mm256_loadu_ps(ap), w0);
          gacc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 8), w1, gacc);
          gacc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 16), w2, gacc);
          gacc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 24), w3, gacc);
          if (g & 1)
            tb[r] = _mm256_fmadd_ps(gacc, sv, tb[r]);
          else
            ta[r] = _mm256_fmadd_ps(gacc, sv, ta[r]);
        }
      }
#pragma GCC unroll 3
      for (int r = 0; r < NR; r++) c.data[(size_t)(mi0 + r) * n + ni] = hsum_avx2(_mm256_add_ps(ta[r], tb[r]));
    };

    for (int ni = n_start; ni < n_end; ni++) {
      const uint8_t* b_row = b.b + (size_t)ni * row_bytes;
      const float* b_scales = b.d + (size_t)ni * group_count;
      const uint8_t* b_exp = b.e != nullptr ? b.e + (size_t)ni * group_count : nullptr;
      if (ni + 1 < n_end) {
        const char* nr = (const char*)(b.b + (size_t)(ni + 1) * row_bytes);
        _mm_prefetch(nr, _MM_HINT_T0);
        _mm_prefetch(nr + 64, _MM_HINT_T0);
        _mm_prefetch(nr + 128, _MM_HINT_T0);
        _mm_prefetch(nr + 192, _MM_HINT_T0);
      }

      // 4-token blocked path: each decoded group feeds 4 accumulators.
      int mi = 0;
      for (; mi + 4 <= m; mi += 4) {
        const float* p0 = a_perm + (size_t)(mi + 0) * k;
        const float* p1 = a_perm + (size_t)(mi + 1) * k;
        const float* p2 = a_perm + (size_t)(mi + 2) * k;
        const float* p3 = a_perm + (size_t)(mi + 3) * k;
        __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
        __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();

        for (int g = 0; g < group_count; g++) {
          const int base = g * 32;
          KT_MXFP4_DECODE_GROUP(b_row, g);

          __m256 g0 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base), w0);
          __m256 g1 = _mm256_mul_ps(_mm256_loadu_ps(p1 + base), w0);
          __m256 g2 = _mm256_mul_ps(_mm256_loadu_ps(p2 + base), w0);
          __m256 g3 = _mm256_mul_ps(_mm256_loadu_ps(p3 + base), w0);
          g0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 8), w1, g0);
          g1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 8), w1, g1);
          g2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 8), w1, g2);
          g3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 8), w1, g3);
          g0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 16), w2, g0);
          g1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 16), w2, g1);
          g2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 16), w2, g2);
          g3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 16), w2, g3);
          g0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 24), w3, g0);
          g1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 24), w3, g1);
          g2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 24), w3, g2);
          g3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 24), w3, g3);

          const __m256 sv = kt_mxfp4_scale(b_scales, b_exp, g);
          tot0 = _mm256_fmadd_ps(g0, sv, tot0);
          tot1 = _mm256_fmadd_ps(g1, sv, tot1);
          tot2 = _mm256_fmadd_ps(g2, sv, tot2);
          tot3 = _mm256_fmadd_ps(g3, sv, tot3);
        }
        c.data[(size_t)(mi + 0) * n + ni] = hsum_avx2(tot0);
        c.data[(size_t)(mi + 1) * n + ni] = hsum_avx2(tot1);
        c.data[(size_t)(mi + 2) * n + ni] = hsum_avx2(tot2);
        c.data[(size_t)(mi + 3) * n + ni] = hsum_avx2(tot3);
      }

      // 2 or 3 remaining rows (m = 2, 3, 6, 7: a small decode batch or a speculative
      // verify): each group decoded once for all of them, the single-row arithmetic
      // per row, so the outputs are those of the loop below, bit for bit.
      if (kRemRows && m - mi >= 2) {
        if (m - mi == 2)
          rem_rows(std::integral_constant<int, 2>{}, mi, ni, b_row, b_scales, b_exp);
        else
          rem_rows(std::integral_constant<int, 3>{}, mi, ni, b_row, b_scales, b_exp);
        mi = m;
      }

      // Single-row remainder (also the whole decode path when m == 1).
      for (; mi < m; mi++) {
        const float* ap_row = a_perm + (size_t)mi * k;
        __m256 total0 = _mm256_setzero_ps();
        __m256 total1 = _mm256_setzero_ps();
        for (int g = 0; g < group_count; g++) {
          const float* ap = ap_row + g * 32;
          KT_MXFP4_DECODE_GROUP(b_row, g);

          __m256 gacc = _mm256_mul_ps(_mm256_loadu_ps(ap), w0);
          gacc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 8), w1, gacc);
          gacc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 16), w2, gacc);
          gacc = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 24), w3, gacc);

          const __m256 sv = kt_mxfp4_scale(b_scales, b_exp, g);
          if (g & 1)
            total1 = _mm256_fmadd_ps(gacc, sv, total1);
          else
            total0 = _mm256_fmadd_ps(gacc, sv, total0);
        }
        c.data[(size_t)mi * n + ni] = hsum_avx2(_mm256_add_ps(total0, total1));
      }
    }
#undef KT_MXFP4_DECODE_GROUP
    return;
  }

  // --------------------------------------------------------------------------
  // group_size == 16 fast path (NVFP4-style layouts: E2M1 nibbles with a scale
  // every 16 values).  The 32-value block decode above is reused unchanged: a
  // 16-byte load spans exactly TWO consecutive 16-value groups, and the decode
  // emits w0/w1 entirely from group 2b and w2/w3 entirely from group 2b+1, so
  // the only difference from the group-32 path is that each half of the block
  // is folded with its own scale.  The activation pre-permutation is identical
  // because kPerm never crosses the 16-value halves (indices 0-15 stay in the
  // first half, 16-31 in the second).
  // --------------------------------------------------------------------------
  if (group_size == 16 && (k % 32) == 0 && (a.perm != nullptr || (size_t)m * (size_t)k <= (size_t)(4 << 20))) {
    const int* kPerm = GemmKernelAVX2MXFP4::kGroupPerm;
    static thread_local std::vector<float> a_perm_storage;
    const int block_count = k / 32;  // 32-value decode blocks; 2 groups each
    const float* a_perm = (a.perm != nullptr && a.perm_m >= m) ? a.perm : nullptr;
    if (a_perm == nullptr) {
      if (a_perm_storage.size() < (size_t)m * k) a_perm_storage.resize((size_t)m * k);
      float* tmp = a_perm_storage.data();
      for (int mi = 0; mi < m; mi++) {
        const ggml_bf16_t* a_row = a.data + (size_t)mi * a.k;
        float* p_row = tmp + (size_t)mi * k;
        for (int blk = 0; blk < block_count; blk++) {
          const int base = blk * 32;
          float* dst = p_row + base;
          for (int j = 0; j < 32; j++) dst[j] = GGML_BF16_TO_FP32(a_row[base + kPerm[j]]);
        }
      }
      a_perm = tmp;
    }

    const __m256i lut_lo256 = _mm256_broadcastsi128_si256(lut_lo);
    const __m256i lut_hi256 = _mm256_broadcastsi128_si256(lut_hi);
    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i nib_mask = _mm_set1_epi8(0x0F);

// Same decode as the group-32 path; here w0/w1 = group 2*blk, w2/w3 = 2*blk+1.
#define KT_MXFP4_DECODE_GROUP(b_row, g)                                              \
  const __m128i raw = _mm_loadu_si128((const __m128i*)((b_row) + (size_t)(g) * 16)); \
  const __m128i lo = _mm_and_si128(raw, nib_mask);                                   \
  const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask);                \
  const __m256i v = _mm256_set_m128i(hi, lo);                                        \
  const __m256i bl = _mm256_shuffle_epi8(lut_lo256, v);                              \
  const __m256i bh = _mm256_shuffle_epi8(lut_hi256, v);                              \
  const __m256i u16a = _mm256_unpacklo_epi8(bl, bh);                                 \
  const __m256i u16b = _mm256_unpackhi_epi8(bl, bh);                                 \
  const __m256 w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16a));       \
  const __m256 w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16a));       \
  const __m256 w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16b));       \
  const __m256 w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16b))

    for (int ni = n_start; ni < n_end; ni++) {
      const uint8_t* b_row = b.b + (size_t)ni * row_bytes;
      const float* b_scales = b.d + (size_t)ni * group_count;
      if (ni + 1 < n_end) {
        const char* nr = (const char*)(b.b + (size_t)(ni + 1) * row_bytes);
        _mm_prefetch(nr, _MM_HINT_T0);
        _mm_prefetch(nr + 64, _MM_HINT_T0);
        _mm_prefetch(nr + 128, _MM_HINT_T0);
        _mm_prefetch(nr + 192, _MM_HINT_T0);
      }

      // 4-token blocked path: per block, each half folds with its own scale.
      int mi = 0;
      for (; mi + 4 <= m; mi += 4) {
        const float* p0 = a_perm + (size_t)(mi + 0) * k;
        const float* p1 = a_perm + (size_t)(mi + 1) * k;
        const float* p2 = a_perm + (size_t)(mi + 2) * k;
        const float* p3 = a_perm + (size_t)(mi + 3) * k;
        __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
        __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();

        for (int blk = 0; blk < block_count; blk++) {
          const int base = blk * 32;
          KT_MXFP4_DECODE_GROUP(b_row, blk);
          const __m256 sa = _mm256_broadcast_ss(&b_scales[2 * blk]);
          const __m256 sb = _mm256_broadcast_ss(&b_scales[2 * blk + 1]);

          __m256 h0 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base), w0);
          __m256 h1 = _mm256_mul_ps(_mm256_loadu_ps(p1 + base), w0);
          __m256 h2 = _mm256_mul_ps(_mm256_loadu_ps(p2 + base), w0);
          __m256 h3 = _mm256_mul_ps(_mm256_loadu_ps(p3 + base), w0);
          h0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 8), w1, h0);
          h1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 8), w1, h1);
          h2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 8), w1, h2);
          h3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 8), w1, h3);
          tot0 = _mm256_fmadd_ps(h0, sa, tot0);
          tot1 = _mm256_fmadd_ps(h1, sa, tot1);
          tot2 = _mm256_fmadd_ps(h2, sa, tot2);
          tot3 = _mm256_fmadd_ps(h3, sa, tot3);

          h0 = _mm256_mul_ps(_mm256_loadu_ps(p0 + base + 16), w2);
          h1 = _mm256_mul_ps(_mm256_loadu_ps(p1 + base + 16), w2);
          h2 = _mm256_mul_ps(_mm256_loadu_ps(p2 + base + 16), w2);
          h3 = _mm256_mul_ps(_mm256_loadu_ps(p3 + base + 16), w2);
          h0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + base + 24), w3, h0);
          h1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + base + 24), w3, h1);
          h2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + base + 24), w3, h2);
          h3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + base + 24), w3, h3);
          tot0 = _mm256_fmadd_ps(h0, sb, tot0);
          tot1 = _mm256_fmadd_ps(h1, sb, tot1);
          tot2 = _mm256_fmadd_ps(h2, sb, tot2);
          tot3 = _mm256_fmadd_ps(h3, sb, tot3);
        }
        c.data[(size_t)(mi + 0) * n + ni] = hsum_avx2(tot0);
        c.data[(size_t)(mi + 1) * n + ni] = hsum_avx2(tot1);
        c.data[(size_t)(mi + 2) * n + ni] = hsum_avx2(tot2);
        c.data[(size_t)(mi + 3) * n + ni] = hsum_avx2(tot3);
      }

      // Single-row remainder (also the whole decode path when m == 1).  The two
      // half-scales per block go to their own accumulators; group-16 folds a
      // scale for each 16-value half, which is twice the group-32 rate, and at
      // m==1 (no token blocking to amortize the decode) that scale work is the
      // path's floor -- roughly 1.4x the group-32 single-row cost.  It is a
      // property of the format's scale density, not the accumulator count: a
      // four-way split by block parity was measured and made no difference.
      for (; mi < m; mi++) {
        const float* ap_row = a_perm + (size_t)mi * k;
        __m256 total0 = _mm256_setzero_ps();
        __m256 total1 = _mm256_setzero_ps();
        for (int blk = 0; blk < block_count; blk++) {
          const float* ap = ap_row + blk * 32;
          KT_MXFP4_DECODE_GROUP(b_row, blk);

          __m256 ha = _mm256_mul_ps(_mm256_loadu_ps(ap), w0);
          ha = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 8), w1, ha);
          __m256 hb = _mm256_mul_ps(_mm256_loadu_ps(ap + 16), w2);
          hb = _mm256_fmadd_ps(_mm256_loadu_ps(ap + 24), w3, hb);

          total0 = _mm256_fmadd_ps(ha, _mm256_broadcast_ss(&b_scales[2 * blk]), total0);
          total1 = _mm256_fmadd_ps(hb, _mm256_broadcast_ss(&b_scales[2 * blk + 1]), total1);
        }
        c.data[(size_t)mi * n + ni] = hsum_avx2(_mm256_add_ps(total0, total1));
      }
    }
#undef KT_MXFP4_DECODE_GROUP
    return;
  }

  for (int ni = n_start; ni < n_end; ni++) {
    const uint8_t* b_row = b.b + (size_t)ni * row_bytes;
    const float* b_scales = b.d + (size_t)ni * group_count;

    if (ni + 1 < n_end) {
      _mm_prefetch((const char*)(b.b + (size_t)(ni + 1) * row_bytes), _MM_HINT_T0);
      _mm_prefetch((const char*)(b.b + (size_t)(ni + 1) * row_bytes + 64), _MM_HINT_T0);
      _mm_prefetch((const char*)(b.b + (size_t)(ni + 1) * row_bytes + 128), _MM_HINT_T0);
      _mm_prefetch((const char*)(b.b + (size_t)(ni + 1) * row_bytes + 192), _MM_HINT_T0);
    }

    // 4-token blocked path: decode weight once, fmadd into 4 token accumulators
    int mi = 0;
    for (; mi + 4 <= m; mi += 4) {
      const ggml_bf16_t* a0 = a.data + (size_t)(mi + 0) * a.k;
      const ggml_bf16_t* a1 = a.data + (size_t)(mi + 1) * a.k;
      const ggml_bf16_t* a2 = a.data + (size_t)(mi + 2) * a.k;
      const ggml_bf16_t* a3 = a.data + (size_t)(mi + 3) * a.k;
      __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
      __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();

      for (int g = 0; g < group_count; g++) {
        const int k_base = g * group_size;
        __m256 g0 = _mm256_setzero_ps(), g1 = _mm256_setzero_ps();
        __m256 g2 = _mm256_setzero_ps(), g3 = _mm256_setzero_ps();

        int ki = 0;
        for (; ki + 32 <= group_size; ki += 32) {
          const uint8_t* w = b_row + (k_base + ki) / 2;
          __m256 wv0 = GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 0, lut_lo, lut_hi);
          __m256 wv1 = GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 4, lut_lo, lut_hi);
          __m256 wv2 = GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 8, lut_lo, lut_hi);
          __m256 wv3 = GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 12, lut_lo, lut_hi);

          g0 = _mm256_fmadd_ps(load_bf16_to_fp32(a0 + k_base + ki), wv0, g0);
          g0 = _mm256_fmadd_ps(load_bf16_to_fp32(a0 + k_base + ki + 8), wv1, g0);
          g0 = _mm256_fmadd_ps(load_bf16_to_fp32(a0 + k_base + ki + 16), wv2, g0);
          g0 = _mm256_fmadd_ps(load_bf16_to_fp32(a0 + k_base + ki + 24), wv3, g0);

          g1 = _mm256_fmadd_ps(load_bf16_to_fp32(a1 + k_base + ki), wv0, g1);
          g1 = _mm256_fmadd_ps(load_bf16_to_fp32(a1 + k_base + ki + 8), wv1, g1);
          g1 = _mm256_fmadd_ps(load_bf16_to_fp32(a1 + k_base + ki + 16), wv2, g1);
          g1 = _mm256_fmadd_ps(load_bf16_to_fp32(a1 + k_base + ki + 24), wv3, g1);

          g2 = _mm256_fmadd_ps(load_bf16_to_fp32(a2 + k_base + ki), wv0, g2);
          g2 = _mm256_fmadd_ps(load_bf16_to_fp32(a2 + k_base + ki + 8), wv1, g2);
          g2 = _mm256_fmadd_ps(load_bf16_to_fp32(a2 + k_base + ki + 16), wv2, g2);
          g2 = _mm256_fmadd_ps(load_bf16_to_fp32(a2 + k_base + ki + 24), wv3, g2);

          g3 = _mm256_fmadd_ps(load_bf16_to_fp32(a3 + k_base + ki), wv0, g3);
          g3 = _mm256_fmadd_ps(load_bf16_to_fp32(a3 + k_base + ki + 8), wv1, g3);
          g3 = _mm256_fmadd_ps(load_bf16_to_fp32(a3 + k_base + ki + 16), wv2, g3);
          g3 = _mm256_fmadd_ps(load_bf16_to_fp32(a3 + k_base + ki + 24), wv3, g3);
        }
        for (; ki + 8 <= group_size; ki += 8) {
          const uint8_t* w = b_row + (k_base + ki) / 2;
          __m256 wv = GemmKernelAVX2MXFP4::fp4x8_to_fp32(w, lut_lo, lut_hi);
          g0 = _mm256_fmadd_ps(load_bf16_to_fp32(a0 + k_base + ki), wv, g0);
          g1 = _mm256_fmadd_ps(load_bf16_to_fp32(a1 + k_base + ki), wv, g1);
          g2 = _mm256_fmadd_ps(load_bf16_to_fp32(a2 + k_base + ki), wv, g2);
          g3 = _mm256_fmadd_ps(load_bf16_to_fp32(a3 + k_base + ki), wv, g3);
        }

        __m256 sv = _mm256_broadcast_ss(&b_scales[g]);
        tot0 = _mm256_fmadd_ps(g0, sv, tot0);
        tot1 = _mm256_fmadd_ps(g1, sv, tot1);
        tot2 = _mm256_fmadd_ps(g2, sv, tot2);
        tot3 = _mm256_fmadd_ps(g3, sv, tot3);
      }
      c.data[(size_t)(mi + 0) * n + ni] = hsum_avx2(tot0);
      c.data[(size_t)(mi + 1) * n + ni] = hsum_avx2(tot1);
      c.data[(size_t)(mi + 2) * n + ni] = hsum_avx2(tot2);
      c.data[(size_t)(mi + 3) * n + ni] = hsum_avx2(tot3);
    }

    // M-tail: single token fallback
    for (; mi < m; mi++) {
      const ggml_bf16_t* a_row = a.data + (size_t)mi * a.k;
      __m256 total_acc = _mm256_setzero_ps();
      float scalar_tail = 0.0f;

      for (int g = 0; g < group_count; g++) {
        const float scale = b_scales[g];
        const int k_base = g * group_size;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

        int ki = 0;
        for (; ki + 32 <= group_size; ki += 32) {
          const uint8_t* w = b_row + (k_base + ki) / 2;
          acc0 = _mm256_fmadd_ps(load_bf16_to_fp32(a_row + k_base + ki),
                                 GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 0, lut_lo, lut_hi), acc0);
          acc1 = _mm256_fmadd_ps(load_bf16_to_fp32(a_row + k_base + ki + 8),
                                 GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 4, lut_lo, lut_hi), acc1);
          acc2 = _mm256_fmadd_ps(load_bf16_to_fp32(a_row + k_base + ki + 16),
                                 GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 8, lut_lo, lut_hi), acc2);
          acc3 = _mm256_fmadd_ps(load_bf16_to_fp32(a_row + k_base + ki + 24),
                                 GemmKernelAVX2MXFP4::fp4x8_to_fp32(w + 12, lut_lo, lut_hi), acc3);
        }
        __m256 g_acc = _mm256_add_ps(_mm256_add_ps(acc0, acc2), _mm256_add_ps(acc1, acc3));

        for (; ki + 8 <= group_size; ki += 8) {
          const uint8_t* w = b_row + (k_base + ki) / 2;
          g_acc = _mm256_fmadd_ps(load_bf16_to_fp32(a_row + k_base + ki),
                                  GemmKernelAVX2MXFP4::fp4x8_to_fp32(w, lut_lo, lut_hi), g_acc);
        }

        total_acc = _mm256_fmadd_ps(g_acc, _mm256_broadcast_ss(&scale), total_acc);

        for (; ki < group_size; ki++) {
          const int pos = k_base + ki;
          const uint8_t packed = b_row[pos / 2];
          const uint8_t nib = (pos & 1) ? (packed >> 4) : (packed & 0x0F);
          scalar_tail += GGML_BF16_TO_FP32(a_row[pos]) * GemmKernelAVX2MXFP4::fp4_scalar(nib) * scale;
        }
      }

      c.data[(size_t)mi * n + ni] = hsum_avx2(total_acc) + scalar_tail;
    }
  }
}

}  // namespace avx2

// ============================================================================
// CRTP MoE wrapper — mirrors AVX2_RAW_INT4_MOE_TP
// ============================================================================
template <class T = avx2::GemmKernelAVX2MXFP4>
class AVX2_MXFP4_MOE_TP : public AVX2_MOE_BASE<T, AVX2_MXFP4_MOE_TP<T>> {
  using Base = AVX2_MOE_BASE<T, AVX2_MXFP4_MOE_TP<T>>;
 protected:  // re-exported for the SFT subclass (operators/avx2/sft_mxfp4-moe.hpp)
  using Base::config_;
  using Base::down_ba_;
  using Base::down_bb_;
  using Base::down_bc_;
  using Base::gate_bb_;
  using Base::gate_bc_;
  using Base::gate_up_ba_;
  using Base::m_local_num_;
  using Base::tp_part_idx;
  using Base::up_bb_;
  using Base::up_bc_;

 public:
  using typename Base::input_t;
  using typename Base::output_t;

  AVX2_MXFP4_MOE_TP() = default;
  AVX2_MXFP4_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0) : Base(config, tp_part_idx_) {}

  void derived_init() {
    if (config_.quant_config.group_size == 0 || config_.quant_config.zero_point)
      throw std::runtime_error("MXFP4 AVX2 MoE requires KGroup FP4 without zero point");
    printf("Created AVX2_MXFP4_MOE_TP %d at numa %d (group_size=%d)\n", tp_part_idx, numa_node_of_cpu(sched_getcpu()),
           config_.quant_config.group_size);
  }

  size_t buffer_a_required_size_impl(size_t m, size_t k) const {
    return T::BufferA::required_size(m, k, config_.quant_config.group_size);
  }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    // Always allocate full buffer (weights + scales) for both per-expert and flat-buffer modes.
    // Per-expert mode used to only allocate scales and point b into mmap, but that caused
    // use-after-free when Python releases the mmap after load_weights().
    return T::BufferB::required_size(n, k, config_.quant_config.group_size);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return T::BufferC::required_size(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename T::BufferA>(m, k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferB> make_buffer_b_impl(size_t n, size_t k, void* data) const {
    // Always create full BufferB with owned weight buffer for both modes.
    return std::make_shared<typename T::BufferB>((int)n, (int)k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferC> make_buffer_c_impl(size_t m, size_t n, void* data) const {
    return std::make_shared<typename T::BufferC>(m, n, data);
  }

  void do_gate_up_gemm(bool do_up, int expert_idx, int ith, int nth, int) {
    int m = m_local_num_[expert_idx];
    auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
    auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];
    avx2::gemm_mxfp4(m, config_.intermediate_size, config_.hidden_size, *gate_up_ba_[expert_idx], *bb, *bc, ith, nth);
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int) {
    int m = m_local_num_[expert_idx];
    avx2::gemm_mxfp4(m, config_.hidden_size, config_.intermediate_size, *down_ba_[expert_idx], *down_bb_[expert_idx],
                     *down_bc_[expert_idx], ith, nth);
  }

  void decode_gate_up_activation(int activated_experts, int qlen) {
    auto pool = config_.pool->get_subpool(tp_part_idx);
    constexpr size_t M_STEP = T::M_STEP;
    auto align64 = [](size_t v) { return (v + 63) & (~(size_t)63); };
    size_t max_m = (qlen + M_STEP - 1) / M_STEP * M_STEP;
    void* gate_bc_pool_ptr = this->gate_bc_pool_;
    void* up_bc_pool_ptr = this->up_bc_pool_;
    for (int i = 0; i < activated_experts; i++) {
      int expert_idx = this->m_expert_id_map_[i];
      gate_bc_[expert_idx]->max_m = max_m;
      gate_bc_[expert_idx]->set_data(gate_bc_pool_ptr);
      gate_bc_pool_ptr =
          (void*)((uintptr_t)gate_bc_pool_ptr + align64(this->buffer_c_required_size(max_m, config_.intermediate_size)));
      if (config_.is_gated) {
        up_bc_[expert_idx]->max_m = max_m;
        up_bc_[expert_idx]->set_data(up_bc_pool_ptr);
        up_bc_pool_ptr =
            (void*)((uintptr_t)up_bc_pool_ptr + align64(this->buffer_c_required_size(max_m, config_.intermediate_size)));
      }
    }

    int nth = T::recommended_nth(config_.intermediate_size);
    if (!config_.is_gated && qlen == 1) {
      for (int i = 0; i < activated_experts; i++) {
        down_ba_[this->m_expert_id_map_[i]]->perm_m = 0;
      }
      const float swiglu_limit = config_.swiglu_limit;
      pool->do_work_stealing_job(
          nth * activated_experts, [](int) { T::config(); },
          [this, nth, swiglu_limit](int task_id) {
            int expert_idx = this->m_expert_id_map_[task_id / nth];
            int ith = task_id % nth;
            avx2::gemm_mxfp4(1, config_.intermediate_size, config_.hidden_size, *gate_up_ba_[expert_idx],
                             *gate_bb_[expert_idx], *gate_bc_[expert_idx], ith, nth);
            auto [n_start, n_end] = T::split_range_n(config_.intermediate_size, ith, nth);
            const float* c_ptr = gate_bc_[expert_idx]->data;
            ggml_bf16_t* dst_bf16 = down_ba_[expert_idx]->data;
            for (int j = n_start; j < n_end; j++) {
              float x = GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(c_ptr[j]));
              if (swiglu_limit > 0.0f) {
                x = swiglu_limit * std::tanh(x / swiglu_limit);
                x = GGML_BF16_TO_FP32(GGML_FP32_TO_BF16(x));
              }
              float y = x > 0.0f ? (x * x) : 0.0f;
              dst_bf16[j] = GGML_FP32_TO_BF16(y);
            }
          },
          nullptr);
      return;
    }

    // Gated or qlen > 1 fallback: identical to moe_base.hpp
    const int proj_count = config_.is_gated ? 2 : 1;
    pool->do_work_stealing_job(
        nth * activated_experts * proj_count, [](int) { T::config(); },
        [this, nth, qlen, proj_count](int task_id2) {
          int task_id = (proj_count == 2) ? (task_id2 / 2) : task_id2;
          bool do_up = (proj_count == 2) ? ((task_id2 % 2) != 0) : false;
          int expert_idx = this->m_expert_id_map_[task_id / nth];
          int ith = task_id % nth;
          do_gate_up_gemm(do_up, expert_idx, ith, nth, qlen);
          if (do_up) {
            up_bc_[expert_idx]->to_mat(qlen, this->m_local_up_output_ptr_[expert_idx], ith, nth);
          } else {
            gate_bc_[expert_idx]->to_mat(qlen, this->m_local_gate_output_ptr_[expert_idx], ith, nth);
          }
        },
        nullptr);
    this->apply_activation(activated_experts, nth, qlen);
    pool->do_work_stealing_job(
        activated_experts, nullptr,
        [this, qlen](int task_id) {
          int expert_idx = this->m_expert_id_map_[task_id];
          down_ba_[expert_idx]->from_mat(qlen, this->m_local_gate_output_ptr_[expert_idx], 0, 1);
        },
        nullptr);
  }

  void load_weights() {
    int group_size = config_.quant_config.group_size;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config_.physical_to_logical_map;
    auto pool = config_.pool->get_subpool(tp_part_idx);

    const bool use_per_expert = !config_.gate_projs.empty();
    if (!use_per_expert && config_.gate_proj == nullptr)
      throw std::runtime_error("MXFP4 AVX2 MoE requires weight pointers");
    if (!use_per_expert && config_.gate_scale == nullptr)
      throw std::runtime_error("MXFP4 AVX2 MoE requires scale pointers");

    if (use_per_expert) {
      // C1: Per-expert mode with TP > 1 must use TP_MOE wrapper which has full_intermediate_size.
      // Direct use of AVX2_MXFP4_MOE_TP with tp_part_idx > 0 in per-expert mode is not supported
      // because we cannot compute correct offsets without knowing full_intermediate_size.
      if (tp_part_idx > 0) {
        throw std::runtime_error(
            "AVX2_MXFP4_MOE_TP::load_weights() per-expert mode with tp_part_idx > 0 is not supported. "
            "Use TP_MOE<AVX2_MXFP4_MOE_TP> wrapper for multi-TP scenarios.");
      }

      // Copy weights from mmap into owned buffers (aligned with AMX behavior).
      // Previously used direct pointers into mmap, but Python releases mmap after load_weights(),
      // causing use-after-free. Now we memcpy to decouple from mmap lifecycle.
      pool->do_work_stealing_job(
          config_.expert_num, nullptr,
          [this, physical_to_logical_map](int expert_idx) {
            if (expert_idx < 0 || expert_idx >= config_.expert_num || gate_bb_[expert_idx] == nullptr) return;
            uint64_t lid = expert_map(physical_to_logical_map, expert_idx);
            // H1 & H2: Validate source pointers and lid bounds
            if (lid >= config_.gate_projs[0].size()) {
              throw std::runtime_error("load_weights: lid " + std::to_string(lid) +
                                       " out of bounds (size=" + std::to_string(config_.gate_projs[0].size()) + ")");
            }
            if (config_.gate_projs[0][lid] == nullptr ||
                (config_.is_gated && config_.up_projs[0][lid] == nullptr) ||
                config_.down_projs[0][lid] == nullptr) {
              throw std::runtime_error("load_weights: null weight pointer for expert " + std::to_string(lid));
            }
            // tp_part_idx == 0 guaranteed here, so offset is 0. Copy full expert weights.
            gate_bb_[expert_idx]->from_raw_mat((const uint8_t*)config_.gate_projs[0][lid], 0, 1);
            if (config_.is_gated) {
              up_bb_[expert_idx]->from_raw_mat((const uint8_t*)config_.up_projs[0][lid], 0, 1);
            }
            down_bb_[expert_idx]->from_raw_mat((const uint8_t*)config_.down_projs[0][lid], 0, 1);
          },
          nullptr);

      pool->do_work_stealing_job(
          config_.expert_num, nullptr,
          [this, physical_to_logical_map, group_size](int task_id) {
            uint64_t expert_idx = task_id;
            if (expert_idx >= (uint64_t)config_.expert_num || gate_bb_[expert_idx] == nullptr) return;
            uint64_t lid = expert_map(physical_to_logical_map, expert_idx);
            // H2: Bounds check (already validated in weight loading, but be safe)
            if (lid >= config_.gate_scales[0].size()) return;
            if (config_.gate_scales[0][lid] == nullptr ||
                (config_.is_gated && config_.up_scales[0][lid] == nullptr) ||
                config_.down_scales[0][lid] == nullptr)
              return;
            size_t scale_elem_count = ((size_t)config_.hidden_size * config_.intermediate_size) / group_size;
            // tp_part_idx == 0 guaranteed here, so offset is 0
            convert_or_copy(gate_bb_[expert_idx]->d, (const ggml_bf16_t*)config_.gate_scales[0][lid], scale_elem_count);
            if (config_.is_gated) {
              convert_or_copy(up_bb_[expert_idx]->d, (const ggml_bf16_t*)config_.up_scales[0][lid], scale_elem_count);
            }
            convert_or_copy(down_bb_[expert_idx]->d, (const ggml_bf16_t*)config_.down_scales[0][lid], scale_elem_count);
          },
          nullptr);
    } else {
      // Flat-buffer mode: copy TP-sliced weights, convert BF16 scales → FP32.
      int nth_gate = T::recommended_nth(config_.intermediate_size);
      pool->do_work_stealing_job(
          nth_gate * config_.expert_num, nullptr,
          [this, nth_gate, physical_to_logical_map](int task_id) {
            uint64_t expert_idx = task_id / nth_gate;
            if (config_.should_skip_expert(expert_idx)) return;
            uint64_t lid = expert_map(physical_to_logical_map, expert_idx);
            int ith = task_id % nth_gate;
            size_t weight_offset = ((size_t)lid * config_.intermediate_size * config_.hidden_size) / 2;
            gate_bb_[expert_idx]->from_raw_mat((const uint8_t*)config_.gate_proj + weight_offset, ith, nth_gate);
            up_bb_[expert_idx]->from_raw_mat((const uint8_t*)config_.up_proj + weight_offset, ith, nth_gate);
          },
          nullptr);

      int nth_down = T::recommended_nth(config_.hidden_size);
      pool->do_work_stealing_job(
          nth_down * config_.expert_num, nullptr,
          [this, nth_down, physical_to_logical_map](int task_id) {
            uint64_t expert_idx = task_id / nth_down;
            if (config_.should_skip_expert(expert_idx)) return;
            uint64_t lid = expert_map(physical_to_logical_map, expert_idx);
            int ith = task_id % nth_down;
            size_t weight_offset = ((size_t)lid * config_.hidden_size * config_.intermediate_size) / 2;
            down_bb_[expert_idx]->from_raw_mat((const uint8_t*)config_.down_proj + weight_offset, ith, nth_down);
          },
          nullptr);

      pool->do_work_stealing_job(
          config_.expert_num, nullptr,
          [this, physical_to_logical_map, group_size](int task_id) {
            uint64_t expert_idx = task_id;
            if (config_.should_skip_expert(expert_idx)) return;
            uint64_t lid = expert_map(physical_to_logical_map, expert_idx);
            size_t scale_elem_count = ((size_t)config_.hidden_size * config_.intermediate_size) / group_size;
            convert_or_copy(gate_bb_[expert_idx]->d, (ggml_bf16_t*)config_.gate_scale + lid * scale_elem_count,
                            scale_elem_count);
            convert_or_copy(up_bb_[expert_idx]->d, (ggml_bf16_t*)config_.up_scale + lid * scale_elem_count,
                            scale_elem_count);
            convert_or_copy(down_bb_[expert_idx]->d, (ggml_bf16_t*)config_.down_scale + lid * scale_elem_count,
                            scale_elem_count);
          },
          nullptr);
    }
  }

  static inline void fp32_to_bf16(ggml_bf16_t* dst, const float* src, size_t count) {
    convert_or_copy(dst, src, count);
  }

  void write_weights_to_buffer(int gpu_tp_count, int cpu_tp_count, int expert_id, const GeneralMOEConfig& full_config,
                               const std::vector<uintptr_t>& w13_weight_ptrs,
                               const std::vector<uintptr_t>& w13_scale_ptrs,
                               const std::vector<uintptr_t>& w2_weight_ptrs,
                               const std::vector<uintptr_t>& w2_scale_ptrs) const {
    if (expert_id < 0 || expert_id >= config_.expert_num || gate_bb_[expert_id] == nullptr ||
        up_bb_[expert_id] == nullptr || down_bb_[expert_id] == nullptr)
      throw std::runtime_error("MXFP4 AVX2 write_weights_to_buffer: invalid expert");

    const int group_size = config_.quant_config.group_size;
    auto pool = config_.pool->get_subpool(tp_part_idx);

    size_t cpu_tp_weight_bytes = (size_t)config_.intermediate_size * config_.hidden_size / 2;
    size_t cpu_tp_scale_elem_count = (size_t)config_.intermediate_size * config_.hidden_size / group_size;
    size_t gpu_tp_weight_bytes = (size_t)full_config.intermediate_size * full_config.hidden_size / gpu_tp_count / 2;
    size_t gpu_tp_scale_elem_count =
        (size_t)full_config.intermediate_size * full_config.hidden_size / gpu_tp_count / group_size;

    if (cpu_tp_count >= gpu_tp_count) {
      int target_gpu_tp = tp_part_idx / (cpu_tp_count / gpu_tp_count);
      int local_idx = tp_part_idx % (cpu_tp_count / gpu_tp_count);
      uint8_t* w13_wdst = (uint8_t*)w13_weight_ptrs[target_gpu_tp];
      ggml_bf16_t* w13_sdst = (ggml_bf16_t*)w13_scale_ptrs[target_gpu_tp];
      uint8_t* w2_wdst = (uint8_t*)w2_weight_ptrs[target_gpu_tp];
      ggml_bf16_t* w2_sdst = (ggml_bf16_t*)w2_scale_ptrs[target_gpu_tp];
      size_t w_off = (size_t)local_idx * cpu_tp_weight_bytes;
      size_t s_off = (size_t)local_idx * cpu_tp_scale_elem_count;

      constexpr int NWT = 8;
      int ndt = std::min(std::max(1, config_.hidden_size / 128), 32);
      size_t wchunk = ((cpu_tp_weight_bytes + NWT - 1) / NWT + 63) & ~63ULL;
      pool->do_work_stealing_job(
          NWT * 2 + ndt + 2, nullptr,
          [=, this](int tid) {
            if (tid < NWT) {
              size_t s = (size_t)tid * wchunk, e = std::min(s + wchunk, cpu_tp_weight_bytes);
              if (s < e) std::memcpy(w13_wdst + w_off + s, gate_bb_[expert_id]->b + s, e - s);
            } else if (tid < NWT * 2) {
              size_t s = (size_t)(tid - NWT) * wchunk, e = std::min(s + wchunk, cpu_tp_weight_bytes);
              if (s < e) std::memcpy(w13_wdst + w_off + gpu_tp_weight_bytes + s, up_bb_[expert_id]->b + s, e - s);
            } else if (tid < NWT * 2 + ndt) {
              size_t cols_per = (config_.hidden_size + ndt - 1) / ndt;
              size_t cs = (size_t)(tid - NWT * 2) * cols_per;
              size_t ce = std::min(cs + cols_per, (size_t)config_.hidden_size);
              size_t wpc = config_.intermediate_size >> 1;
              size_t spc = config_.intermediate_size / group_size;
              size_t gws = (full_config.intermediate_size / gpu_tp_count) >> 1;
              size_t gss = (full_config.intermediate_size / gpu_tp_count) / group_size;
              size_t gwo = (size_t)local_idx * wpc, gso = (size_t)local_idx * spc;
              for (size_t col = cs; col < ce; col++) {
                std::memcpy(w2_wdst + col * gws + gwo, down_bb_[expert_id]->b + col * wpc, wpc);
                fp32_to_bf16(w2_sdst + col * gss + gso, down_bb_[expert_id]->d + col * spc, spc);
              }
            } else if (tid == NWT * 2 + ndt) {
              fp32_to_bf16(w13_sdst + s_off, gate_bb_[expert_id]->d, cpu_tp_scale_elem_count);
            } else {
              fp32_to_bf16(w13_sdst + s_off + gpu_tp_scale_elem_count, up_bb_[expert_id]->d, cpu_tp_scale_elem_count);
            }
          },
          nullptr);
    } else {
      // cpu_tp_count < gpu_tp_count: one CPU partition feeds multiple GPU TPs
      int gpu_per_cpu = gpu_tp_count / cpu_tp_count;
      int start_gtp = tp_part_idx * gpu_per_cpu;
      size_t dw = cpu_tp_weight_bytes / gpu_per_cpu;
      size_t ds = cpu_tp_scale_elem_count / gpu_per_cpu;
      constexpr int NWT = 8;
      int ndt = std::min(std::max(1, config_.hidden_size / 128), 32);
      size_t wchunk = ((dw + NWT - 1) / NWT + 63) & ~63ULL;
      int tpg = NWT * 2 + ndt + 2;
      pool->do_work_stealing_job(
          tpg * gpu_per_cpu, nullptr,
          [=, this, &w13_weight_ptrs, &w13_scale_ptrs, &w2_weight_ptrs, &w2_scale_ptrs](int task_id) {
            int lg = task_id / tpg;
            int tt = task_id % tpg;
            int gtp = start_gtp + lg;
            uint8_t* w13_wdst = (uint8_t*)w13_weight_ptrs[gtp];
            ggml_bf16_t* w13_sdst = (ggml_bf16_t*)w13_scale_ptrs[gtp];
            uint8_t* w2_wdst = (uint8_t*)w2_weight_ptrs[gtp];
            ggml_bf16_t* w2_sdst = (ggml_bf16_t*)w2_scale_ptrs[gtp];
            size_t cow = (size_t)lg * dw, cos = (size_t)lg * ds;
            if (tt < NWT) {
              size_t s = (size_t)tt * wchunk, e = std::min(s + wchunk, dw);
              if (s < e) std::memcpy(w13_wdst + s, gate_bb_[expert_id]->b + cow + s, e - s);
            } else if (tt < NWT * 2) {
              size_t s = (size_t)(tt - NWT) * wchunk, e = std::min(s + wchunk, dw);
              if (s < e) std::memcpy(w13_wdst + gpu_tp_weight_bytes + s, up_bb_[expert_id]->b + cow + s, e - s);
            } else if (tt < NWT * 2 + ndt) {
              size_t cols_per = (config_.hidden_size + ndt - 1) / ndt;
              size_t cs = (size_t)(tt - NWT * 2) * cols_per;
              size_t ce = std::min(cs + cols_per, (size_t)config_.hidden_size);
              size_t wgc = (config_.intermediate_size / gpu_per_cpu) >> 1;
              size_t sgc = (config_.intermediate_size / gpu_per_cpu) / group_size;
              for (size_t col = cs; col < ce; col++) {
                size_t cwoff = col * config_.intermediate_size / 2 + lg * dw / config_.hidden_size;
                size_t csoff = col * (config_.intermediate_size / group_size) + lg * ds / config_.hidden_size;
                std::memcpy(w2_wdst + col * wgc, down_bb_[expert_id]->b + cwoff, wgc);
                fp32_to_bf16(w2_sdst + col * sgc, down_bb_[expert_id]->d + csoff, sgc);
              }
            } else if (tt == NWT * 2 + ndt) {
              fp32_to_bf16(w13_sdst, gate_bb_[expert_id]->d + cos, ds);
            } else {
              fp32_to_bf16(w13_sdst + gpu_tp_scale_elem_count, up_bb_[expert_id]->d + cos, ds);
            }
          },
          nullptr);
    }
  }
};

// TP_MOE specialization (boilerplate, identical to rawint4 pattern)
template <typename K>
class TP_MOE<AVX2_MXFP4_MOE_TP<K>> : public TP_MOE<AVX2_MOE_BASE<K, AVX2_MXFP4_MOE_TP<K>>> {
  std::vector<void*> tp_owned_down_bufs_;
  std::vector<void*> tp_owned_gate_bufs_;
  std::vector<void*> tp_owned_up_bufs_;

 public:
  using Base = TP_MOE<AVX2_MOE_BASE<K, AVX2_MXFP4_MOE_TP<K>>>;
  using Base::Base;

  ~TP_MOE() {
    for (void* p : tp_owned_down_bufs_)
      if (p) std::free(p);
    for (void* p : tp_owned_gate_bufs_)
      if (p) std::free(p);
    for (void* p : tp_owned_up_bufs_)
      if (p) std::free(p);
  }

  void load_weights() override {
    auto& config = this->config;
    auto& tps = this->tps;
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;
    bool use_per_expert = !config.gate_projs.empty();
    if (config.gate_projs.empty() && config.gate_scale == nullptr)
      throw std::runtime_error("MXFP4 AVX2 MoE only supports packed FP4 with KGroup scales");

    if (use_per_expert) {
      int group_size = config.quant_config.group_size;
      int full_interm = config.intermediate_size;

      // Allocate per-partition repack buffers for all projections.
      // Previously gate/up used direct mmap pointers, causing use-after-free when Python
      // releases mmap. Now we memcpy all weights to decouple from mmap lifecycle (aligned with AMX).
      tp_owned_down_bufs_.resize(this->tp_count, nullptr);
      tp_owned_gate_bufs_.resize(this->tp_count, nullptr);
      tp_owned_up_bufs_.resize(this->tp_count, nullptr);
      pool->dispense_backend()->do_numa_job([&, this](int i) {
        auto* tp = tps[i].get();
        auto& tpc = tp->config_;
        tpc.physical_to_logical_map = config.physical_to_logical_map;
        int per_tp_interm = tpc.intermediate_size;
        if (per_tp_interm % 2 != 0)
          throw std::runtime_error("MXFP4 TP: per_tp_interm must be even for nibble-aligned addressing, got " +
                                   std::to_string(per_tp_interm));
        // gate/up: [intermediate × hidden] = [N × K], TP slices along N → contiguous rows
        size_t gate_up_wt_per_expert = (size_t)per_tp_interm * tpc.hidden_size / 2;
        size_t gate_up_alloc = ((size_t)tpc.expert_num * gate_up_wt_per_expert + 63) & ~(size_t)63;
        uint8_t* gate_buf = (uint8_t*)std::aligned_alloc(64, gate_up_alloc);
        uint8_t* up_buf = config.is_gated ? (uint8_t*)std::aligned_alloc(64, gate_up_alloc) : nullptr;
        if (!gate_buf || (config.is_gated && !up_buf))
          throw std::runtime_error("aligned_alloc failed for MXFP4 gate/up_buf");
        tp_owned_gate_bufs_[i] = gate_buf;
        tp_owned_up_bufs_[i] = up_buf;
        // down: [hidden × intermediate], TP slices along K → non-contiguous
        size_t down_wt_per_expert = (size_t)tpc.hidden_size * per_tp_interm / 2;
        size_t alloc_size = ((size_t)tpc.expert_num * down_wt_per_expert + 63) & ~(size_t)63;
        uint8_t* down_buf = (uint8_t*)std::aligned_alloc(64, alloc_size);
        if (!down_buf) throw std::runtime_error("aligned_alloc failed for MXFP4 down_buf");
        tp_owned_down_bufs_[i] = down_buf;

        auto subpool = pool->get_subpool(i);
        subpool->do_work_stealing_job(
            tpc.expert_num, nullptr,
            [&, i, per_tp_interm, full_interm, gate_buf, up_buf, down_buf, gate_up_wt_per_expert,
             down_wt_per_expert](int eid) {
              if (tpc.should_skip_expert(eid)) return;
              uint64_t lid = expert_map(physical_to_logical_map, eid);

              // H1 & H2: Validate source pointers and lid bounds
              if (lid >= config.gate_projs[0].size()) {
                throw std::runtime_error("TP_MOE load_weights: lid " + std::to_string(lid) +
                                         " out of bounds (size=" + std::to_string(config.gate_projs[0].size()) + ")");
              }
              if (config.gate_projs[0][lid] == nullptr ||
                  (config.is_gated && config.up_projs[0][lid] == nullptr) ||
                  config.down_projs[0][lid] == nullptr) {
                throw std::runtime_error("TP_MOE load_weights: null weight pointer for expert " + std::to_string(lid));
              }

              // gate/up weights: N-split, contiguous rows → memcpy TP slice into owned buffer
              // Each TP partition handles per_tp_interm rows starting at row i*per_tp_interm
              size_t n_byte_off = (size_t)i * per_tp_interm * tpc.hidden_size / 2;
              uint8_t* dst_gate = gate_buf + (size_t)eid * gate_up_wt_per_expert;
              std::memcpy(dst_gate, (const uint8_t*)config.gate_projs[0][lid] + n_byte_off, gate_up_wt_per_expert);
              tp->gate_bb_[eid]->b = dst_gate;
              if (config.is_gated) {
                uint8_t* dst_up = up_buf + (size_t)eid * gate_up_wt_per_expert;
                std::memcpy(dst_up, (const uint8_t*)config.up_projs[0][lid] + n_byte_off, gate_up_wt_per_expert);
                tp->up_bb_[eid]->b = dst_up;
              }

              // gate/up scales: contiguous → convert BF16→FP32
              size_t scale_count = (size_t)(tpc.hidden_size / group_size) * per_tp_interm;
              size_t scale_off = (size_t)i * per_tp_interm * (tpc.hidden_size / group_size);
              if (config.gate_scales[0][lid] == nullptr ||
                  (config.is_gated && config.up_scales[0][lid] == nullptr)) {
                throw std::runtime_error("TP_MOE load_weights: null scale pointer for expert " + std::to_string(lid));
              }
              convert_or_copy(tp->gate_bb_[eid]->d, (const ggml_bf16_t*)config.gate_scales[0][lid] + scale_off,
                              scale_count);
              if (config.is_gated) {
                convert_or_copy(tp->up_bb_[eid]->d, (const ggml_bf16_t*)config.up_scales[0][lid] + scale_off,
                                scale_count);
              }

              // down weights: K-split, non-contiguous → per-row memcpy into repack buf
              uint8_t* src_down = (uint8_t*)config.down_projs[0][lid];
              uint8_t* dst_down = down_buf + (size_t)eid * down_wt_per_expert;
              for (int row = 0; row < tpc.hidden_size; row++) {
                std::memcpy(dst_down + (size_t)row * per_tp_interm / 2,
                            src_down + (size_t)row * full_interm / 2 + (size_t)i * per_tp_interm / 2,
                            per_tp_interm / 2);
              }
              tp->down_bb_[eid]->b = dst_down;

              // down scales: K-split, non-contiguous → per-row convert
              if (config.down_scales[0][lid] == nullptr) {
                throw std::runtime_error("TP_MOE load_weights: null down_scale pointer for expert " +
                                         std::to_string(lid));
              }
              int full_interm_groups = full_interm / group_size;
              int per_tp_groups = per_tp_interm / group_size;
              const ggml_bf16_t* src_ds = (const ggml_bf16_t*)config.down_scales[0][lid];
              float* dst_ds = tp->down_bb_[eid]->d;
              for (int row = 0; row < tpc.hidden_size; row++) {
                convert_or_copy(dst_ds + (size_t)row * per_tp_groups,
                                src_ds + (size_t)row * full_interm_groups + (size_t)i * per_tp_groups, per_tp_groups);
              }
            },
            nullptr);
      });
    } else {
      int group_size = config.quant_config.group_size;
      pool->dispense_backend()->do_numa_job([&, this](int i) {
        auto& tpc = tps[i]->config_;
        if (tpc.intermediate_size % 2 != 0)
          throw std::runtime_error(
              "MXFP4 TP flat-buffer: intermediate_size must be even for nibble-aligned addressing, got " +
              std::to_string(tpc.intermediate_size));
        size_t weight_elem_count = (size_t)tpc.intermediate_size * tpc.hidden_size;
        size_t scales_elem_count = ((size_t)tpc.hidden_size / group_size) * tpc.intermediate_size;
        tpc.gate_proj = new uint8_t[(tpc.expert_num * weight_elem_count) / 2];
        tpc.up_proj = new uint8_t[(tpc.expert_num * weight_elem_count) / 2];
        tpc.down_proj = new uint8_t[(tpc.expert_num * weight_elem_count) / 2];
        tpc.gate_scale = new ggml_bf16_t[tpc.expert_num * scales_elem_count];
        tpc.up_scale = new ggml_bf16_t[tpc.expert_num * scales_elem_count];
        tpc.down_scale = new ggml_bf16_t[tpc.expert_num * scales_elem_count];
      });

      // Fill the TP-sliced flat buffers from full-model data, then load.
      // TP slicing is along the intermediate dimension. gate/up are
      // [intermediate × hidden] with intermediate as outer (N) dim — contiguous
      // memcpy slice works. down is [hidden × intermediate] with intermediate
      // as inner (K) dim — must loop per hidden row.
      pool->dispense_backend()->do_numa_job([&, this](int i) {
        auto& tpc = tps[i]->config_;
        size_t weight_elem_count = (size_t)tpc.intermediate_size * tpc.hidden_size;
        size_t scales_elem_count = ((size_t)tpc.hidden_size / group_size) * tpc.intermediate_size;
        size_t n_per_tp = tpc.intermediate_size;
        size_t hidden_groups_per_row = (size_t)tpc.hidden_size / group_size;
        size_t interm_groups_per_row = (size_t)tpc.intermediate_size / group_size;
        size_t full_interm_groups_per_row = (size_t)config.intermediate_size / group_size;
        pool->get_subpool(i)->do_work_stealing_job(
            tpc.expert_num, nullptr,
            [&, i](int eid) {
              uint64_t lid = expert_map(physical_to_logical_map, eid);
              uint8_t* src_gate = (uint8_t*)config.gate_proj +
                                  (lid * (size_t)config.intermediate_size + i * n_per_tp) * config.hidden_size / 2;
              uint8_t* src_up = (uint8_t*)config.up_proj +
                                (lid * (size_t)config.intermediate_size + i * n_per_tp) * config.hidden_size / 2;
              std::memcpy((uint8_t*)tpc.gate_proj + eid * weight_elem_count / 2, src_gate, weight_elem_count / 2);
              std::memcpy((uint8_t*)tpc.up_proj + eid * weight_elem_count / 2, src_up, weight_elem_count / 2);
              ggml_bf16_t* src_gate_scale =
                  (ggml_bf16_t*)config.gate_scale +
                  (lid * (size_t)config.intermediate_size + i * n_per_tp) * hidden_groups_per_row;
              ggml_bf16_t* src_up_scale =
                  (ggml_bf16_t*)config.up_scale +
                  (lid * (size_t)config.intermediate_size + i * n_per_tp) * hidden_groups_per_row;
              std::memcpy((ggml_bf16_t*)tpc.gate_scale + eid * scales_elem_count, src_gate_scale,
                          scales_elem_count * sizeof(ggml_bf16_t));
              std::memcpy((ggml_bf16_t*)tpc.up_scale + eid * scales_elem_count, src_up_scale,
                          scales_elem_count * sizeof(ggml_bf16_t));
              uint8_t* src_down =
                  (uint8_t*)config.down_proj + lid * (size_t)config.hidden_size * config.intermediate_size / 2;
              ggml_bf16_t* src_down_scale =
                  (ggml_bf16_t*)config.down_scale + lid * (size_t)config.hidden_size * full_interm_groups_per_row;
              for (size_t col = 0; col < (size_t)tpc.hidden_size; col++) {
                std::memcpy((uint8_t*)tpc.down_proj + eid * weight_elem_count / 2 + col * n_per_tp / 2,
                            src_down + (col * config.intermediate_size + i * n_per_tp) / 2, n_per_tp / 2);
                std::memcpy((ggml_bf16_t*)tpc.down_scale + eid * scales_elem_count + col * interm_groups_per_row,
                            src_down_scale + col * full_interm_groups_per_row + i * interm_groups_per_row,
                            interm_groups_per_row * sizeof(ggml_bf16_t));
              }
            },
            nullptr);
      });

      DO_TPS_LOAD_WEIGHTS(pool);

      pool->dispense_backend()->do_numa_job([&, this](int i) {
        auto& tpc = tps[i]->config_;
        delete[] (uint8_t*)tpc.gate_proj;
        delete[] (uint8_t*)tpc.up_proj;
        delete[] (uint8_t*)tpc.down_proj;
        delete[] (ggml_bf16_t*)tpc.gate_scale;
        delete[] (ggml_bf16_t*)tpc.up_scale;
        delete[] (ggml_bf16_t*)tpc.down_scale;
      });
    }

    static const bool kt_e8m0 = [] {
      const char* v = std::getenv("KT_MXFP4_E8M0");
      return !(v != nullptr && v[0] == '0');
    }();
    if (kt_e8m0) {
      std::atomic<long> built{0}, kept{0};
      auto kt_pool = this->config.pool;
      kt_pool->dispense_backend()->do_numa_job([&, this](int i) {
        auto* tp = this->tps[i].get();
        auto& tpc = tp->config_;
        kt_pool->get_subpool(i)->do_work_stealing_job(
            tpc.expert_num, nullptr,
            [&, tp](int eid) {
              if (tpc.should_skip_expert(eid)) return;
              for (auto* bb : {tp->gate_bb_[eid].get(), tp->up_bb_[eid].get(), tp->down_bb_[eid].get()}) {
                if (bb == nullptr || bb->b == nullptr) continue;
                if (bb->build_e8m0()) built++; else kept++;
              }
            },
            nullptr);
      });
      std::printf("[kt-mxfp4] E8M0 scale copies: %ld built, %ld left on FP32\n", built.load(), kept.load());
      std::fflush(stdout);
    }
    this->weights_loaded = true;
  }

  void write_weight_scale_to_buffer(int gpu_tp_count, int expert_id, const std::vector<uintptr_t>& w13_weight_ptrs,
                                    const std::vector<uintptr_t>& w13_scale_ptrs,
                                    const std::vector<uintptr_t>& w2_weight_ptrs,
                                    const std::vector<uintptr_t>& w2_scale_ptrs) {
    if (!this->weights_loaded) throw std::runtime_error("Not Loaded");
    if ((int)w13_weight_ptrs.size() != gpu_tp_count || (int)w13_scale_ptrs.size() != gpu_tp_count ||
        (int)w2_weight_ptrs.size() != gpu_tp_count || (int)w2_scale_ptrs.size() != gpu_tp_count) {
      throw std::runtime_error("Pointer arrays size must match gpu_tp_count");
    }
    this->config.pool->dispense_backend()->do_numa_job([&, this](int i) {
      this->tps[i]->write_weights_to_buffer(gpu_tp_count, this->tp_count, expert_id, this->config, w13_weight_ptrs,
                                            w13_scale_ptrs, w2_weight_ptrs, w2_scale_ptrs);
    });
  }
};

#endif  // CPUINFER_OPERATOR_AVX2_MXFP4_MOE_H
