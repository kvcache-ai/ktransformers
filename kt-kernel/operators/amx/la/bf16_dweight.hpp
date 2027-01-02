#ifndef AMX_BF16_DWEIGHT_HPP
#define AMX_BF16_DWEIGHT_HPP

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if !defined(KT_ARM_SFT)
#include <immintrin.h>
#endif

#include "amx_kernels.hpp"
#include "amx_raw_kernels.hpp"

namespace amx {

struct BF16DWeightTimings {
  uint64_t pack_a_ns = 0;
  uint64_t pack_a_calls = 0;
  uint64_t pack_b_ns = 0;
  uint64_t pack_b_calls = 0;
  uint64_t panel_input_ns = 0;
  uint64_t panel_input_calls = 0;
  uint64_t panel_grad_output_ns = 0;
  uint64_t panel_grad_output_calls = 0;
  uint64_t kernel_gate_up_ns = 0;
  uint64_t kernel_gate_up_calls = 0;
  uint64_t kernel_down_ns = 0;
  uint64_t kernel_down_calls = 0;
  uint64_t store_ns = 0;
  uint64_t store_calls = 0;

  void reset() { *this = {}; }
};

inline BF16DWeightTimings& bf16_dweight_timings() {
  static thread_local BF16DWeightTimings timings;
  return timings;
}

class BF16DWeightScratch {
 public:
  using Kernel = GemmKernel224BF16;
  static constexpr int M_STEP = Kernel::M_STEP;
  static constexpr int N_STEP = Kernel::N_STEP;

  BF16DWeightScratch() = default;
  BF16DWeightScratch(const BF16DWeightScratch&) = delete;
  BF16DWeightScratch& operator=(const BF16DWeightScratch&) = delete;

  ~BF16DWeightScratch() {
    std::free(a0_);
    std::free(a1_);
    std::free(b_);
  }

  void ensure(int padded_k) {
    if (padded_k <= capacity_k_) return;
    const size_t a_elements = static_cast<size_t>(M_STEP) * padded_k;
    const size_t b_elements = static_cast<size_t>(N_STEP) * padded_k;
    resize(a0_, a_elements);
    resize(a1_, a_elements);
    resize(b_, b_elements);
    capacity_k_ = padded_k;
  }

  ggml_bf16_t* a0() { return a0_; }
  ggml_bf16_t* a1() { return a1_; }
  ggml_bf16_t* b() { return b_; }
  float* c0() { return c0_; }
  float* c1() { return c1_; }

 private:
  static void resize(ggml_bf16_t*& buffer, size_t elements) {
    void* replacement = nullptr;
    if (posix_memalign(&replacement, 64, elements * sizeof(ggml_bf16_t)) != 0 || replacement == nullptr) {
      throw std::runtime_error("failed to allocate BF16 dWeight scratch");
    }
    std::free(buffer);
    buffer = static_cast<ggml_bf16_t*>(replacement);
  }

  int capacity_k_ = 0;
  ggml_bf16_t* a0_ = nullptr;
  ggml_bf16_t* a1_ = nullptr;
  ggml_bf16_t* b_ = nullptr;
  alignas(64) float c0_[M_STEP * N_STEP];
  alignas(64) float c1_[M_STEP * N_STEP];
};

inline BF16DWeightScratch& bf16_dweight_scratch() {
  static thread_local BF16DWeightScratch scratch;
  return scratch;
}

class BF16DWeightKernel {
 public:
  using Kernel = GemmKernel224BF16;
  using BufferA = Kernel::BufferA;
  using BufferB = Kernel::BufferB;
  static constexpr int M_STEP = Kernel::M_STEP;
  static constexpr int N_STEP = Kernel::N_STEP;
  static constexpr int K_STEP = Kernel::K_STEP;

  static int padded_k(int routes) { return std::max(K_STEP, (routes + K_STEP - 1) / K_STEP * K_STEP); }

  static void configure_worker() { Kernel::config(); }

 private:
  template <int ROWS>
  static inline __attribute__((always_inline)) void multiply_avx_rows(
      int padded_k, float* destination, BufferA& a, BufferB& b, int m_begin, int n_begin, int row_offset) {
    static_assert(ROWS > 0 && ROWS <= M_STEP);
    __m512 accum_lo[ROWS];
    __m512 accum_hi[ROWS];

#pragma GCC unroll 12
    for (int row = 0; row < ROWS; ++row) {
      accum_lo[row] = _mm512_setzero_ps();
      accum_hi[row] = _mm512_setzero_ps();
    }

    for (int k_begin = 0; k_begin < padded_k; k_begin += K_STEP) {
      const auto* a_pairs = reinterpret_cast<const int32_t*>(a.get_submat(a.max_m, padded_k, m_begin, k_begin));
      const auto* b_vectors = reinterpret_cast<const __m512bh*>(b.get_submat(b.n, padded_k, n_begin, k_begin));

      for (int k_pair = 0; k_pair < K_STEP / 2; ++k_pair) {
        const __m512bh b_lo = b_vectors[k_pair];
        const __m512bh b_hi = b_vectors[Kernel::TILE_N + k_pair];
#pragma GCC unroll 12
        for (int row = 0; row < ROWS; ++row) {
          const __m512bh a_pair =
              reinterpret_cast<__m512bh>(_mm512_set1_epi32(a_pairs[(row_offset + row) * (K_STEP / 2) + k_pair]));
          accum_lo[row] = _mm512_dpbf16_ps(accum_lo[row], a_pair, b_lo);
          accum_hi[row] = _mm512_dpbf16_ps(accum_hi[row], a_pair, b_hi);
        }
      }
    }

#pragma GCC unroll 12
    for (int row = 0; row < ROWS; ++row) {
      _mm512_store_ps(destination + (row_offset + row) * N_STEP, accum_lo[row]);
      _mm512_store_ps(destination + (row_offset + row) * N_STEP + Kernel::TILE_N, accum_hi[row]);
    }
  }

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(KT_ARM_SFT)
  // Transpose 8 contiguous 32-BF16 route rows (r[0..7]) into 32 rows x 8 routes at tile (+ kk_offset).
  // Uses only 8 ZMMs + 4 scratch ZMMs (zero ZMM spills, minimal port-5 pressure).
  static inline __attribute__((always_inline)) void transpose_8x32_bf16_store(
      const __m512i r_in[8], ggml_bf16_t* tile, int kk_offset) {
    __m512i r[8];
#pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) r[i] = r_in[i];

    // Stage 1: 16-bit interleave within adjacent route pairs -> 32-bit pairs.
#pragma GCC unroll 4
    for (int i = 0; i < 8; i += 2) {
      const __m512i a = r[i];
      const __m512i b = r[i + 1];
      r[i] = _mm512_unpacklo_epi16(a, b);
      r[i + 1] = _mm512_unpackhi_epi16(a, b);
    }

    // Stage 2: 32-bit interleave within route quads -> 64-bit chunks.
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
      const __m512i a0 = r[i];
      const __m512i a1 = r[i + 1];
      const __m512i a2 = r[i + 2];
      const __m512i a3 = r[i + 3];
      r[i] = _mm512_unpacklo_epi32(a0, a2);
      r[i + 2] = _mm512_unpackhi_epi32(a0, a2);
      r[i + 1] = _mm512_unpacklo_epi32(a1, a3);
      r[i + 3] = _mm512_unpackhi_epi32(a1, a3);
    }

    // Stage 3: 64-bit interleave within route octets -> each 128b lane is 8 contiguous routes for 1 col.
#pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
      const __m512i a = r[i];
      const __m512i b = r[i + 4];
      r[i] = _mm512_unpacklo_epi64(a, b);
      r[i + 4] = _mm512_unpackhi_epi64(a, b);
    }

    // Stage 4: 4x4 transpose of 128-bit lanes -> 8 ZMMs where each 128b lane is 8 contiguous routes
    // and lanes 0..3 of each ZMM hold 4 contiguous output rows.
    const __m512i s0 = _mm512_shuffle_i64x2(r[0], r[1], 0x44);
    const __m512i s1 = _mm512_shuffle_i64x2(r[0], r[1], 0xEE);
    const __m512i s2 = _mm512_shuffle_i64x2(r[2], r[3], 0x44);
    const __m512i s3 = _mm512_shuffle_i64x2(r[2], r[3], 0xEE);
    const __m512i s4 = _mm512_shuffle_i64x2(r[4], r[5], 0x44);
    const __m512i s5 = _mm512_shuffle_i64x2(r[4], r[5], 0xEE);
    const __m512i s6 = _mm512_shuffle_i64x2(r[6], r[7], 0x44);
    const __m512i s7 = _mm512_shuffle_i64x2(r[6], r[7], 0xEE);

    const __m512i t0 = _mm512_shuffle_i64x2(s0, s4, 0x88);
    const __m512i t2 = _mm512_shuffle_i64x2(s2, s6, 0x88);
    const __m512i t1 = _mm512_shuffle_i64x2(s0, s4, 0xDD);
    const __m512i t3 = _mm512_shuffle_i64x2(s2, s6, 0xDD);
    const __m512i t4 = _mm512_shuffle_i64x2(s1, s5, 0x88);
    const __m512i t6 = _mm512_shuffle_i64x2(s3, s7, 0x88);
    const __m512i t5 = _mm512_shuffle_i64x2(s1, s5, 0xDD);
    const __m512i t7 = _mm512_shuffle_i64x2(s3, s7, 0xDD);

    const __m512i o0 = _mm512_shuffle_i64x2(t0, t2, 0x88);  // rows 0..3
    const __m512i o1 = _mm512_shuffle_i64x2(t0, t2, 0xDD);  // rows 4..7
    const __m512i o2 = _mm512_shuffle_i64x2(t1, t3, 0x88);  // rows 8..11
    const __m512i o3 = _mm512_shuffle_i64x2(t1, t3, 0xDD);  // rows 12..15
    const __m512i o4 = _mm512_shuffle_i64x2(t4, t6, 0x88);  // rows 16..19
    const __m512i o5 = _mm512_shuffle_i64x2(t4, t6, 0xDD);  // rows 20..23
    const __m512i o6 = _mm512_shuffle_i64x2(t5, t7, 0x88);  // rows 24..27
    const __m512i o7 = _mm512_shuffle_i64x2(t5, t7, 0xDD);  // rows 28..31

    auto store_vec = [&](__m512i v, int base_row) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(tile + (base_row + 0) * K_STEP + kk_offset),
                       _mm512_castsi512_si128(v));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(tile + (base_row + 1) * K_STEP + kk_offset),
                       _mm512_extracti32x4_epi32(v, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(tile + (base_row + 2) * K_STEP + kk_offset),
                       _mm512_extracti32x4_epi32(v, 2));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(tile + (base_row + 3) * K_STEP + kk_offset),
                       _mm512_extracti32x4_epi32(v, 3));
    };

    store_vec(o0, 0);
    store_vec(o1, 4);
    store_vec(o2, 8);
    store_vec(o3, 12);
    store_vec(o4, 16);
    store_vec(o5, 20);
    store_vec(o6, 24);
    store_vec(o7, 28);
  }

  // Transpose 32 contiguous 32-BF16 route rows directly into 32 rows x 32 routes via two 16x16 32-bit
  // transposes (cols 0..15, then cols 16..31), issuing full 64-byte stores with zero ZMM spills.
  __attribute__((noinline)) static void pack_a_transposed_full_tile(ggml_bf16_t* tile, const ggml_bf16_t* source,
                                                                    int source_stride, int source_column) {
    for (int half = 0; half < 2; ++half) {
      const int col = half * 16;
      __m512i v[16];
#pragma GCC unroll 16
      for (int p = 0; p < 16; ++p) {
        const ggml_bf16_t* base = source + static_cast<size_t>(2 * p) * source_stride + source_column + col;
        const __m256i lo = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base));
        const __m256i hi = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + source_stride));
        v[p] = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
      }
      __m512i v1[16];
      v1[0] = _mm512_unpacklo_epi32(v[0], v[1]);
      v1[1] = _mm512_unpackhi_epi32(v[0], v[1]);
      v1[2] = _mm512_unpacklo_epi32(v[2], v[3]);
      v1[3] = _mm512_unpackhi_epi32(v[2], v[3]);
      v1[4] = _mm512_unpacklo_epi32(v[4], v[5]);
      v1[5] = _mm512_unpackhi_epi32(v[4], v[5]);
      v1[6] = _mm512_unpacklo_epi32(v[6], v[7]);
      v1[7] = _mm512_unpackhi_epi32(v[6], v[7]);
      v1[8] = _mm512_unpacklo_epi32(v[8], v[9]);
      v1[9] = _mm512_unpackhi_epi32(v[8], v[9]);
      v1[10] = _mm512_unpacklo_epi32(v[10], v[11]);
      v1[11] = _mm512_unpackhi_epi32(v[10], v[11]);
      v1[12] = _mm512_unpacklo_epi32(v[12], v[13]);
      v1[13] = _mm512_unpackhi_epi32(v[12], v[13]);
      v1[14] = _mm512_unpacklo_epi32(v[14], v[15]);
      v1[15] = _mm512_unpackhi_epi32(v[14], v[15]);

      v[0] = _mm512_unpacklo_epi64(v1[0], v1[2]);
      v[1] = _mm512_unpackhi_epi64(v1[0], v1[2]);
      v[2] = _mm512_unpacklo_epi64(v1[1], v1[3]);
      v[3] = _mm512_unpackhi_epi64(v1[1], v1[3]);
      v[4] = _mm512_unpacklo_epi64(v1[4], v1[6]);
      v[5] = _mm512_unpackhi_epi64(v1[4], v1[6]);
      v[6] = _mm512_unpacklo_epi64(v1[5], v1[7]);
      v[7] = _mm512_unpackhi_epi64(v1[5], v1[7]);
      v[8] = _mm512_unpacklo_epi64(v1[8], v1[10]);
      v[9] = _mm512_unpackhi_epi64(v1[8], v1[10]);
      v[10] = _mm512_unpacklo_epi64(v1[9], v1[11]);
      v[11] = _mm512_unpackhi_epi64(v1[9], v1[11]);
      v[12] = _mm512_unpacklo_epi64(v1[12], v1[14]);
      v[13] = _mm512_unpackhi_epi64(v1[12], v1[14]);
      v[14] = _mm512_unpacklo_epi64(v1[13], v1[15]);
      v[15] = _mm512_unpackhi_epi64(v1[13], v1[15]);

      // v[j], v[j+4], v[j+8], v[j+12] (j=0..3) hold cols (2j, 2j+1) and (2j+8, 2j+9) across routes 0..31.
      alignas(64) static constexpr uint16_t kIdxC0[32] = {
          0,  8,  2,  10, 4,  12, 6,  14, 16, 24, 18, 26, 20, 28, 22, 30,
          32, 40, 34, 42, 36, 44, 38, 46, 48, 56, 50, 58, 52, 60, 54, 62};
      alignas(64) static constexpr uint16_t kIdxC1[32] = {
          1,  9,  3,  11, 5,  13, 7,  15, 17, 25, 19, 27, 21, 29, 23, 31,
          33, 41, 35, 43, 37, 45, 39, 47, 49, 57, 51, 59, 53, 61, 55, 63};
      const __m512i idx_c0 = _mm512_load_si512(kIdxC0);
      const __m512i idx_c1 = _mm512_load_si512(kIdxC1);
      ggml_bf16_t* dst_col = tile + col * K_STEP;
#pragma GCC unroll 4
      for (int j = 0; j < 4; ++j) {
        const __m512i lo_0 = _mm512_shuffle_i32x4(v[j], v[j + 4], 0x88);
        const __m512i hi_0 = _mm512_shuffle_i32x4(v[j + 8], v[j + 12], 0x88);
        const __m512i lo_1 = _mm512_shuffle_i32x4(v[j], v[j + 4], 0xDD);
        const __m512i hi_1 = _mm512_shuffle_i32x4(v[j + 8], v[j + 12], 0xDD);
        _mm512_storeu_si512(dst_col + (2 * j + 0) * K_STEP, _mm512_permutex2var_epi16(lo_0, idx_c0, hi_0));
        _mm512_storeu_si512(dst_col + (2 * j + 1) * K_STEP, _mm512_permutex2var_epi16(lo_0, idx_c1, hi_0));
        _mm512_storeu_si512(dst_col + (2 * j + 8) * K_STEP, _mm512_permutex2var_epi16(lo_1, idx_c0, hi_1));
        _mm512_storeu_si512(dst_col + (2 * j + 9) * K_STEP, _mm512_permutex2var_epi16(lo_1, idx_c1, hi_1));
      }
    }
  }

  // Pack 16 contiguous 32-BF16 routes (k = 0..15) directly into 8 VNNI vectors for cols 0..15 (dst_lo[0..7])
  // and 8 VNNI vectors for cols 16..31 (dst_hi[0..7]) in a single pass with zero spills.
  static inline __attribute__((always_inline)) void transpose_16routes_to_vnni_both(
      const __m512i r[16], __m512i* dst_lo, __m512i* dst_hi) {
    const __m512i idx_lo =
        _mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23);
    const __m512i idx_hi =
        _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31);
#pragma GCC unroll 8
    for (int p = 0; p < 8; ++p) {
      const __m512i a = _mm512_unpacklo_epi16(r[2 * p], r[2 * p + 1]);
      const __m512i b = _mm512_unpackhi_epi16(r[2 * p], r[2 * p + 1]);
      dst_lo[p] = _mm512_permutex2var_epi32(a, idx_lo, b);
      dst_hi[p] = _mm512_permutex2var_epi32(a, idx_hi, b);
    }
  }

  static inline __attribute__((always_inline)) void pack_b_transposed_16routes(
      __m512i* dst_lo, __m512i* dst_hi, const ggml_bf16_t* source, int source_stride, int source_column,
      __mmask32 row_mask, int valid_k) {
    __m512i r[16];
    if (valid_k >= 16) {
#pragma GCC unroll 16
      for (int i = 0; i < 16; ++i) {
        r[i] = _mm512_maskz_loadu_epi16(row_mask, source + static_cast<size_t>(i) * source_stride + source_column);
      }
    } else {
      const uint32_t valid_bits = (1u << valid_k) - 1u;
#pragma GCC unroll 16
      for (int i = 0; i < 16; ++i) {
        const __mmask32 m = (valid_bits & (1u << i)) ? row_mask : __mmask32(0u);
        r[i] = _mm512_maskz_loadu_epi16(
            m, source + static_cast<size_t>(i < valid_k ? i : 0) * source_stride + source_column);
      }
    }
    transpose_16routes_to_vnni_both(r, dst_lo, dst_hi);
  }

  __attribute__((noinline)) static void pack_b_transposed_full_tile(ggml_bf16_t* tile, const ggml_bf16_t* source,
                                                                    int source_stride, int source_column) {
    __m512i* dst_lo = reinterpret_cast<__m512i*>(tile);
    __m512i* dst_hi = reinterpret_cast<__m512i*>(tile + Kernel::TILE_N * K_STEP);
    __m512i r[16];
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
      r[i] = _mm512_loadu_si512(source + static_cast<size_t>(i) * source_stride + source_column);
    }
    transpose_16routes_to_vnni_both(r, dst_lo, dst_hi);
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
      r[i] = _mm512_loadu_si512(source + static_cast<size_t>(16 + i) * source_stride + source_column);
    }
    transpose_16routes_to_vnni_both(r, dst_lo + 8, dst_hi + 8);
  }

  __attribute__((noinline)) static void pack_b_transposed_tail_tile(ggml_bf16_t* tile, const ggml_bf16_t* source,
                                                                    int source_stride, int source_column, int row_count,
                                                                    int valid_k) {
    const __mmask32 row_mask =
        (row_count >= N_STEP) ? __mmask32(0xFFFFFFFFu) : static_cast<__mmask32>((1u << row_count) - 1u);
    __m512i* dst_lo = reinterpret_cast<__m512i*>(tile);
    __m512i* dst_hi = reinterpret_cast<__m512i*>(tile + Kernel::TILE_N * K_STEP);
    pack_b_transposed_16routes(dst_lo, dst_hi, source, source_stride, source_column, row_mask, std::min(valid_k, 16));
    if (valid_k > 16) {
      pack_b_transposed_16routes(dst_lo + 8, dst_hi + 8, source + static_cast<size_t>(16) * source_stride,
                                 source_stride, source_column, row_mask, valid_k - 16);
    } else {
      const __m512i zero = _mm512_setzero_si512();
      for (int i = 8; i < 16; ++i) {
        _mm512_storeu_si512(dst_lo + i, zero);
        _mm512_storeu_si512(dst_hi + i, zero);
      }
    }
  }
#endif

 public:
  static void pack_a_transposed(BufferA& destination, const ggml_bf16_t* source, int source_stride, int source_column,
                                int row_count, int routes, int destination_row = 0) {
    assert(destination_row >= 0 && destination_row + row_count <= destination.max_m);
    assert(destination_row % M_STEP == 0 && row_count <= M_STEP);
    const int k = destination.k;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(KT_ARM_SFT)
    const bool full_rows = (row_count == M_STEP);
    const __mmask32 row_mask =
        full_rows ? __mmask32(0xFFFFFFFFu) : static_cast<__mmask32>((1u << row_count) - 1u);
    for (int k_begin = 0; k_begin < k; k_begin += K_STEP) {
      ggml_bf16_t* tile = destination.get_submat(destination.max_m, k, destination_row, k_begin);
      const int valid_k = std::min(K_STEP, routes - k_begin);
      if (valid_k <= 0) {
        std::memset(tile, 0, M_STEP * K_STEP * sizeof(ggml_bf16_t));
        continue;
      }
      if (!full_rows) {
        std::memset(tile + row_count * K_STEP, 0, (M_STEP - row_count) * K_STEP * sizeof(ggml_bf16_t));
      }

      int kk = 0;
      if (full_rows && source_column + M_STEP <= source_stride) {
        if (valid_k == K_STEP) {
          pack_a_transposed_full_tile(tile, source + static_cast<size_t>(k_begin) * source_stride, source_stride,
                                      source_column);
          continue;
        }
        for (; kk + 8 <= valid_k; kk += 8) {
          __m512i r[8];
          const ggml_bf16_t* base = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
#pragma GCC unroll 8
          for (int i = 0; i < 8; ++i) {
            r[i] = _mm512_loadu_si512(base + static_cast<size_t>(i) * source_stride);
          }
          transpose_8x32_bf16_store(r, tile, kk);
        }
      } else {
        for (; kk + 8 <= valid_k; kk += 8) {
          __m512i r[8];
          const ggml_bf16_t* base = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
#pragma GCC unroll 8
          for (int i = 0; i < 8; ++i) {
            r[i] = _mm512_maskz_loadu_epi16(row_mask, base + static_cast<size_t>(i) * source_stride);
          }
          transpose_8x32_bf16_store(r, tile, kk);
        }
      }
      if (kk < K_STEP) {
        for (int row = 0; row < row_count; ++row) {
          std::memset(tile + row * K_STEP + kk, 0, (K_STEP - kk) * sizeof(ggml_bf16_t));
        }
        const ggml_bf16_t* base = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
        for (int i = 0; i < valid_k - kk; ++i) {
          const ggml_bf16_t* row_ptr = base + static_cast<size_t>(i) * source_stride;
          for (int row = 0; row < row_count; ++row) {
            tile[row * K_STEP + kk + i] = row_ptr[row];
          }
        }
      }
    }
#elif defined(__AVX2__) && !defined(KT_ARM_SFT)
    const bool full_rows = (row_count == M_STEP);
    for (int k_begin = 0; k_begin < k; k_begin += K_STEP) {
      ggml_bf16_t* tile = destination.get_submat(destination.max_m, k, destination_row, k_begin);
      const int valid_k = std::min(K_STEP, routes - k_begin);
      if (valid_k <= 0) {
        std::memset(tile, 0, M_STEP * K_STEP * sizeof(ggml_bf16_t));
        continue;
      }
      if (!full_rows) {
        std::memset(tile + row_count * K_STEP, 0, (M_STEP - row_count) * K_STEP * sizeof(ggml_bf16_t));
      }
      if (valid_k < K_STEP) {
        for (int row = 0; row < row_count; ++row) {
          std::memset(tile + row * K_STEP + valid_k, 0, (K_STEP - valid_k) * sizeof(ggml_bf16_t));
        }
      }
      int kk = 0;
      if (full_rows && source_column + M_STEP <= source_stride) {
        for (; kk + 4 <= valid_k; kk += 4) {
          const ggml_bf16_t* base = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
          for (int half = 0; half < 2; ++half) {
            const int col_off = half * 16;
            __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 0 * source_stride + col_off));
            __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 1 * source_stride + col_off));
            __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 2 * source_stride + col_off));
            __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(base + 3 * source_stride + col_off));
            __m256i t0 = _mm256_unpacklo_epi16(r0, r1);
            __m256i t1 = _mm256_unpackhi_epi16(r0, r1);
            __m256i t2 = _mm256_unpacklo_epi16(r2, r3);
            __m256i t3 = _mm256_unpackhi_epi16(r2, r3);
            __m256i u0 = _mm256_unpacklo_epi32(t0, t2);
            __m256i u1 = _mm256_unpackhi_epi32(t0, t2);
            __m256i u2 = _mm256_unpacklo_epi32(t1, t3);
            __m256i u3 = _mm256_unpackhi_epi32(t1, t3);
            uint64_t p0 = static_cast<uint64_t>(_mm256_extract_epi64(u0, 0));
            uint64_t p1 = static_cast<uint64_t>(_mm256_extract_epi64(u0, 2));
            uint64_t p2 = static_cast<uint64_t>(_mm256_extract_epi64(u1, 0));
            uint64_t p3 = static_cast<uint64_t>(_mm256_extract_epi64(u1, 2));
            uint64_t p4 = static_cast<uint64_t>(_mm256_extract_epi64(u0, 1));
            uint64_t p5 = static_cast<uint64_t>(_mm256_extract_epi64(u0, 3));
            uint64_t p6 = static_cast<uint64_t>(_mm256_extract_epi64(u1, 1));
            uint64_t p7 = static_cast<uint64_t>(_mm256_extract_epi64(u1, 3));
            uint64_t q0 = static_cast<uint64_t>(_mm256_extract_epi64(u2, 0));
            uint64_t q1 = static_cast<uint64_t>(_mm256_extract_epi64(u2, 2));
            uint64_t q2 = static_cast<uint64_t>(_mm256_extract_epi64(u3, 0));
            uint64_t q3 = static_cast<uint64_t>(_mm256_extract_epi64(u3, 2));
            uint64_t q4 = static_cast<uint64_t>(_mm256_extract_epi64(u2, 1));
            uint64_t q5 = static_cast<uint64_t>(_mm256_extract_epi64(u2, 3));
            uint64_t q6 = static_cast<uint64_t>(_mm256_extract_epi64(u3, 1));
            uint64_t q7 = static_cast<uint64_t>(_mm256_extract_epi64(u3, 3));
            auto store_pair = [&](int row_idx, uint64_t lo64, uint64_t hi64) {
              uint16_t* dst_u16 = reinterpret_cast<uint16_t*>(tile + row_idx * K_STEP + kk);
              dst_u16[0] = static_cast<uint16_t>(lo64);
              dst_u16[1] = static_cast<uint16_t>(lo64 >> 16);
              dst_u16[2] = static_cast<uint16_t>(hi64);
              dst_u16[3] = static_cast<uint16_t>(hi64 >> 16);
            };
            store_pair(col_off + 0, p0, p1);
            store_pair(col_off + 1, p2, p3);
            store_pair(col_off + 2, p4, p5);
            store_pair(col_off + 3, p6, p7);
            store_pair(col_off + 4, q0, q1);
            store_pair(col_off + 5, q2, q3);
            store_pair(col_off + 6, q4, q5);
            store_pair(col_off + 7, q6, q7);
          }
        }
      }
      for (; kk < valid_k; ++kk) {
        const ggml_bf16_t* row_ptr = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
        for (int row = 0; row < row_count; ++row) {
          tile[row * K_STEP + kk] = row_ptr[row];
        }
      }
    }
#else
    for (int k_begin = 0; k_begin < k; k_begin += K_STEP) {
      ggml_bf16_t* tile = destination.get_submat(destination.max_m, k, destination_row, k_begin);
      std::memset(tile, 0, M_STEP * K_STEP * sizeof(ggml_bf16_t));
      const int valid_k = std::min(K_STEP, routes - k_begin);
      if (valid_k <= 0) continue;
      for (int kk = 0; kk < valid_k; ++kk) {
        const ggml_bf16_t* row_ptr = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
        for (int row = 0; row < row_count; ++row) {
          tile[row * K_STEP + kk] = row_ptr[row];
        }
      }
    }
#endif
  }

  static void pack_b_transposed(BufferB& destination, const ggml_bf16_t* source, int source_stride, int source_column,
                                int row_count, int routes, int destination_row = 0) {
    assert(destination_row >= 0 && destination_row + row_count <= destination.n);
    assert(destination_row % N_STEP == 0 && row_count <= N_STEP);
    const int k = destination.k;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && !defined(KT_ARM_SFT)
    const bool can_fast_load = (row_count == N_STEP) && (source_column + N_STEP <= source_stride);
    for (int k_begin = 0; k_begin < k; k_begin += K_STEP) {
      ggml_bf16_t* tile = destination.get_submat(destination.n, k, destination_row, k_begin);
      const int valid_k = std::min(K_STEP, routes - k_begin);
      if (valid_k <= 0) {
        std::memset(tile, 0, N_STEP * K_STEP * sizeof(ggml_bf16_t));
        continue;
      }
      if (valid_k == K_STEP && can_fast_load) {
        pack_b_transposed_full_tile(tile, source + static_cast<size_t>(k_begin) * source_stride, source_stride,
                                    source_column);
      } else {
        pack_b_transposed_tail_tile(tile, source + static_cast<size_t>(k_begin) * source_stride, source_stride,
                                    source_column, row_count, valid_k);
      }
    }
#else
    for (int k_begin = 0; k_begin < k; k_begin += K_STEP) {
      ggml_bf16_t* tile = destination.get_submat(destination.n, k, destination_row, k_begin);
      std::memset(tile, 0, N_STEP * K_STEP * sizeof(ggml_bf16_t));
      const int valid_k = std::min(K_STEP, routes - k_begin);
      if (valid_k > 0) {
        for (int kk = 0; kk < valid_k; ++kk) {
          const ggml_bf16_t* row_ptr = source + static_cast<size_t>(k_begin + kk) * source_stride + source_column;
          for (int row = 0; row < row_count; ++row) {
            tile[row * K_STEP + kk] = row_ptr[row];
          }
        }
      }
      transpose_16x16_32bit(reinterpret_cast<__m512i*>(tile));
      transpose_16x16_32bit(reinterpret_cast<__m512i*>(tile + Kernel::TILE_N * K_STEP));
    }
#endif
  }

  static void multiply(int padded_k, float* destination, BufferA& a, BufferB& b, int m_begin = 0, int n_begin = 0) {
    assert(m_begin >= 0 && m_begin + M_STEP <= a.max_m);
    assert(n_begin >= 0 && n_begin + N_STEP <= b.n);
    assert(m_begin % M_STEP == 0 && n_begin % N_STEP == 0);
    if constexpr (AMX_AVAILABLE) {
      Kernel::clean_c();
      for (int k_block_begin = 0; k_block_begin < padded_k; k_block_begin += Kernel::K_BLOCK) {
        const int k_block_end = std::min(k_block_begin + Kernel::K_BLOCK, padded_k);
        for (int k_begin = k_block_begin; k_begin < k_block_end; k_begin += K_STEP) {
          Kernel::load_a(a.get_submat(a.max_m, padded_k, m_begin, k_begin), K_STEP * sizeof(ggml_bf16_t));
          Kernel::load_b(b.get_submat(b.n, padded_k, n_begin, k_begin), K_STEP * sizeof(ggml_bf16_t));
          Kernel::run_tile();
        }
      }
      Kernel::store_c(destination, N_STEP * sizeof(float));
    } else {
      // Keep the complete 32x32 FP32 output tile in registers. The generic forward
      // kernel spans all 32 rows at once and spills its 64 accumulators on AVX512.
      multiply_avx_rows<12>(padded_k, destination, a, b, m_begin, n_begin, 0);
      multiply_avx_rows<12>(padded_k, destination, a, b, m_begin, n_begin, 12);
      multiply_avx_rows<8>(padded_k, destination, a, b, m_begin, n_begin, 24);
    }
  }

  static void store_bf16(const float* source, ggml_bf16_t* destination, int destination_stride, int row_count,
                         int column_count, bool accumulate = false, float scale = 1.0f) {
#if defined(__AVX512F__) && !defined(KT_ARM_SFT)
    if (column_count <= 0 || row_count <= 0) return;
    const __m512 scale_vector = _mm512_set1_ps(scale);
#if defined(__AVX512BF16__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i neg_zero_bf16 = _mm512_set1_epi16(static_cast<short>(0x8000));
    const __m512i zero_i = _mm512_setzero_si512();
    if (column_count == N_STEP) {
      const __m256i neg_zero_256 = _mm512_castsi512_si256(neg_zero_bf16);
      const __m256i zero_256 = _mm256_setzero_si256();
      for (int row = 0; row < row_count; ++row) {
        const float* src_row = source + row * N_STEP;
        ggml_bf16_t* dst_row = destination + static_cast<size_t>(row) * destination_stride;
        __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src_row), scale_vector);
        __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(src_row + 16), scale_vector);
        if (accumulate) {
          const __m512 old_lo = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_row))),
                                16));
          const __m512 old_hi = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_row + 16))),
                                16));
          lo = _mm512_add_ps(lo, old_lo);
          hi = _mm512_add_ps(hi, old_hi);
        }
        __m256i lo_bh = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(lo));
        __m256i hi_bh = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(hi));
        lo_bh = _mm256_mask_mov_epi16(lo_bh, _mm256_cmpeq_epi16_mask(lo_bh, neg_zero_256), zero_256);
        hi_bh = _mm256_mask_mov_epi16(hi_bh, _mm256_cmpeq_epi16_mask(hi_bh, neg_zero_256), zero_256);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row), lo_bh);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + 16), hi_bh);
      }
    } else if (column_count > 16) {
      const __mmask16 hi_mask = static_cast<__mmask16>((1u << (column_count - 16)) - 1u);
      const __mmask32 store_mask = static_cast<__mmask32>((1u << column_count) - 1u);
      for (int row = 0; row < row_count; ++row) {
        const float* src_row = source + row * N_STEP;
        ggml_bf16_t* dst_row = destination + static_cast<size_t>(row) * destination_stride;
        __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src_row), scale_vector);
        __m512 hi = _mm512_mul_ps(_mm512_maskz_loadu_ps(hi_mask, src_row + 16), scale_vector);
        if (accumulate) {
          const __m512 old_lo = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_row))),
                                16));
          const __m512 old_hi = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(hi_mask, dst_row + 16)), 16));
          lo = _mm512_add_ps(lo, old_lo);
          hi = _mm512_add_ps(hi, old_hi);
        }
        const __m256i lo_bh = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(lo));
        const __m256i hi_bh = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(hi));
        __m512i packed = _mm512_inserti64x4(_mm512_castsi256_si512(lo_bh), hi_bh, 1);
        const __mmask32 nz = _mm512_cmpeq_epi16_mask(packed, neg_zero_bf16);
        _mm512_mask_storeu_epi16(dst_row, store_mask, _mm512_mask_mov_epi16(packed, nz, zero_i));
      }
    } else {
      const __mmask16 lo_mask = static_cast<__mmask16>((1u << column_count) - 1u);
      const __m256i neg_zero_256 = _mm512_castsi512_si256(neg_zero_bf16);
      const __m256i zero_256 = _mm256_setzero_si256();
      for (int row = 0; row < row_count; ++row) {
        const float* src_row = source + row * N_STEP;
        ggml_bf16_t* dst_row = destination + static_cast<size_t>(row) * destination_stride;
        __m512 lo = _mm512_mul_ps(_mm512_maskz_loadu_ps(lo_mask, src_row), scale_vector);
        if (accumulate) {
          const __m512 old_lo = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(lo_mask, dst_row)), 16));
          lo = _mm512_add_ps(lo, old_lo);
        }
        __m256i packed = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(lo));
        const __mmask16 nz = _mm256_cmpeq_epi16_mask(packed, neg_zero_256);
        _mm256_mask_storeu_epi16(dst_row, lo_mask, _mm256_mask_mov_epi16(packed, nz, zero_256));
      }
    }
#else
    for (int row = 0; row < row_count; ++row) {
      const float* src_row = source + row * N_STEP;
      ggml_bf16_t* dst_row = destination + static_cast<size_t>(row) * destination_stride;
      if (column_count == N_STEP) {
        __m512 lo = _mm512_mul_ps(_mm512_loadu_ps(src_row), scale_vector);
        __m512 hi = _mm512_mul_ps(_mm512_loadu_ps(src_row + 16), scale_vector);
        if (accumulate) {
          const __m512 old_lo = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_row))),
                                16));
          const __m512 old_hi = _mm512_castsi512_ps(
              _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst_row + 16))),
                                16));
          lo = _mm512_add_ps(lo, old_lo);
          hi = _mm512_add_ps(hi, old_hi);
        }
        const __m512i i0 = _mm512_castps_si512(lo);
        const __m512i i1 = _mm512_castps_si512(hi);
        const __m512i one = _mm512_set1_epi32(1);
        const __m512i bias = _mm512_set1_epi32(0x7FFF);
        const __m512i r0 = _mm512_srli_epi32(
            _mm512_add_epi32(i0, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(i0, 16), one))), 16);
        const __m512i r1 = _mm512_srli_epi32(
            _mm512_add_epi32(i1, _mm512_add_epi32(bias, _mm512_and_si512(_mm512_srli_epi32(i1, 16), one))), 16);
        const __m512i packed =
            _mm512_permutexvar_epi64(_mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7), _mm512_packus_epi32(r0, r1));
        _mm512_storeu_si512(dst_row, packed);
      } else {
        for (int column = 0; column < column_count; ++column) {
          float value = src_row[column] * scale;
          if (accumulate) value += GGML_BF16_TO_FP32(dst_row[column]);
          dst_row[column] = GGML_FP32_TO_BF16(value);
        }
      }
    }
#endif
#else
    for (int row = 0; row < row_count; ++row) {
      const float* src_row = source + row * N_STEP;
      ggml_bf16_t* dst_row = destination + static_cast<size_t>(row) * destination_stride;
      for (int column = 0; column < column_count; ++column) {
        float value = src_row[column] * scale;
        if (accumulate) value += GGML_BF16_TO_FP32(dst_row[column]);
        dst_row[column] = GGML_FP32_TO_BF16(value);
      }
    }
#endif
  }

  static void store_bf16_packed_tile(const float* source, ggml_bf16_t* packed_expert_base, int n, int k, int n_begin,
                                     int k_begin, bool accumulate = false, float scale = 1.0f) {
    using BB = Kernel::BufferB;
    static_assert(M_STEP == BB::N_STEP && N_STEP == BB::K_STEP && N_STEP == 32,
                  "store_bf16_packed_tile requires 32x32 BF16 tiles");
    assert(n % BB::N_STEP == 0 && k % BB::K_STEP == 0);
    assert(n_begin % BB::N_STEP == 0 && k_begin % BB::K_STEP == 0);
    const int n_block_begin = (n_begin / BB::N_BLOCK) * BB::N_BLOCK;
    const int n_within = n_begin - n_block_begin;
    const int n_block_size = std::min(BB::N_BLOCK, n - n_block_begin);
    const int k_block_begin = (k_begin / BB::K_BLOCK) * BB::K_BLOCK;
    const int k_within = k_begin - k_block_begin;
    const int k_block_size = std::min(BB::K_BLOCK, k - k_block_begin);
    ggml_bf16_t* tile_dst = packed_expert_base + static_cast<size_t>(n_block_begin) * k +
                            static_cast<size_t>(k_block_begin) * n_block_size +
                            static_cast<size_t>(n_within) * k_block_size + static_cast<size_t>(k_within) * BB::N_STEP;

#if defined(__AVX512F__) && defined(__AVX512BF16__) && !defined(KT_ARM_SFT)
    const __m512 scale_v = _mm512_set1_ps(scale);
    const __m512i mask_hi16 = _mm512_set1_epi32(static_cast<int>(0xFFFF0000u));
    __m512i* dst_lo = reinterpret_cast<__m512i*>(tile_dst);
    __m512i* dst_hi = reinterpret_cast<__m512i*>(tile_dst + BB::TILE_N * BB::K_STEP);

    for (int k_pair = 0; k_pair < 16; ++k_pair) {
      const float* src0 = source + (2 * k_pair) * N_STEP;
      const float* src1 = src0 + N_STEP;

      __m512 a0_lo = _mm512_mul_ps(_mm512_loadu_ps(src0), scale_v);
      __m512 a1_lo = _mm512_mul_ps(_mm512_loadu_ps(src1), scale_v);
      __m512 a0_hi = _mm512_mul_ps(_mm512_loadu_ps(src0 + 16), scale_v);
      __m512 a1_hi = _mm512_mul_ps(_mm512_loadu_ps(src1 + 16), scale_v);

      if (accumulate) {
        const __m512i old_lo = _mm512_loadu_si512(dst_lo + k_pair);
        a0_lo = _mm512_add_ps(a0_lo, _mm512_castsi512_ps(_mm512_slli_epi32(old_lo, 16)));
        a1_lo = _mm512_add_ps(a1_lo, _mm512_castsi512_ps(_mm512_and_si512(old_lo, mask_hi16)));

        const __m512i old_hi = _mm512_loadu_si512(dst_hi + k_pair);
        a0_hi = _mm512_add_ps(a0_hi, _mm512_castsi512_ps(_mm512_slli_epi32(old_hi, 16)));
        a1_hi = _mm512_add_ps(a1_hi, _mm512_castsi512_ps(_mm512_and_si512(old_hi, mask_hi16)));
      }

      const __m512i p0 = _mm512_inserti64x4(
          _mm512_castsi256_si512(reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(a0_lo))),
          reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(a0_hi)), 1);
      const __m512i p1 = _mm512_inserti64x4(
          _mm512_castsi256_si512(reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(a1_lo))),
          reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(a1_hi)), 1);
      const __m512i lo_u = _mm512_unpacklo_epi16(p0, p1);
      const __m512i hi_u = _mm512_unpackhi_epi16(p0, p1);
      const __m512i t0 = _mm512_shuffle_i64x2(lo_u, hi_u, 0x88);
      const __m512i t1 = _mm512_shuffle_i64x2(lo_u, hi_u, 0xDD);
      _mm512_storeu_si512(dst_lo + k_pair, _mm512_shuffle_i64x2(t0, t1, 0x88));
      _mm512_storeu_si512(dst_hi + k_pair, _mm512_shuffle_i64x2(t0, t1, 0xDD));
    }
#else
    alignas(64) ggml_bf16_t tile[M_STEP * N_STEP];
    if (accumulate) {
      std::memcpy(tile, tile_dst, sizeof(tile));
      transpose_16x16_32bit(reinterpret_cast<__m512i*>(tile));
      transpose_16x16_32bit(reinterpret_cast<__m512i*>(tile + BB::TILE_N * BB::K_STEP));
    }

    store_bf16(source, tile, N_STEP, M_STEP, N_STEP, accumulate, scale);

    transpose_16x16_32bit(reinterpret_cast<__m512i*>(tile));
    transpose_16x16_32bit(reinterpret_cast<__m512i*>(tile + BB::TILE_N * BB::K_STEP));
    std::memcpy(tile_dst, tile, sizeof(tile));
#endif
  }
};

}  // namespace amx

#endif  // AMX_BF16_DWEIGHT_HPP
