/**
 * @Description  : AVX2 BF16 GEMM kernel with trivial Buffer abstractions
 * @Author       : Claude
 * @Date         : 2026-03-18
 * @Version      : 1.0.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 *
 * Unlike AMX kernels that use packed tile layouts (BufferB with 16x16 transpose),
 * the AVX2 kernel uses row-major storage for all buffers.
 * BufferA/B/C are thin wrappers over raw memory with trivial from_mat/to_mat.
 *
 * GEMM: C[m,n] = sum_k A[m,k] * B[n,k]
 *   A: [M, K] row-major BF16 (input activations)
 *   B: [N, K] row-major BF16 (weights, each row is one output neuron)
 *   C: [M, N] row-major FP32 (output)
 **/
#ifndef CPUINFER_OPERATOR_AVX2_BF16_GEMM_H
#define CPUINFER_OPERATOR_AVX2_BF16_GEMM_H

#include <immintrin.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <memory>
#include <tuple>

#include "avx2_bf16_utils.hpp"

namespace avx2 {

// Split range [0, total) among nth threads, return [start, end) for thread ith
static inline std::pair<int, int> split_range(int total, int ith, int nth) {
  int per = total / nth;
  int rem = total % nth;
  int start = ith * per + std::min(ith, rem);
  int end = start + per + (ith < rem ? 1 : 0);
  return {start, end};
}

struct GemmKernelAVX2BF16 {
  using dt = ggml_bf16_t;
  using output_t = float;
  static constexpr int M_STEP = 1;      // No M-direction padding needed (vs AMX 16)
  static constexpr int N_STEP = 8;      // 8-wide FP32 AVX2 (vs AMX 32)
  static constexpr int K_STEP = 8;      // Process 8 K elements at a time
  static constexpr int N_BLOCK = 64;    // N blocking for cache
  static constexpr int K_BLOCK = 256;   // K blocking for cache
  static constexpr double ELEMENT_SIZE = 2.0;  // BF16 = 2 bytes

  // No AMX tile configuration needed
  static void config() {}

  // Thread count for N-dimension parallelism
  // Must return >= 1 to avoid division by zero in moe_base task dispatch
  static int recommended_nth(int n) {
    return std::max(1, n / N_STEP);
  }

  // Split N range for multi-threaded GEMM
  static std::pair<int, int> split_range_n(int n, int ith, int nth) {
    return split_range(n, ith, nth);
  }

  // ========================================================================
  // BufferA: Input activations [M, K] row-major BF16
  // from_mat() = memcpy (no packing needed for AVX2)
  // ========================================================================
  struct BufferA {
    ggml_bf16_t* data = nullptr;
    size_t max_m = 0;
    size_t k = 0;

    BufferA() = default;
    BufferA(size_t m, size_t k_, void* ptr) : max_m(m), k(k_), data((ggml_bf16_t*)ptr) {}

    static size_t required_size(size_t m, size_t k) {
      return m * k * sizeof(ggml_bf16_t);
    }

    void set_data(void* ptr) { data = (ggml_bf16_t*)ptr; }

    // Copy input rows into buffer (trivial memcpy)
    void from_mat(int m, const ggml_bf16_t* src, int ith, int nth) {
      if (ith == 0 && nth == 1) {
        std::memcpy(data, src, (size_t)m * k * sizeof(ggml_bf16_t));
      } else {
        // Multi-threaded: split by rows
        auto [m_start, m_end] = split_range(m, ith, nth);
        std::memcpy(data + m_start * k, src + m_start * k,
                    (size_t)(m_end - m_start) * k * sizeof(ggml_bf16_t));
      }
    }
  };

  // ========================================================================
  // BufferB: Weight matrix [N, K] row-major BF16
  // from_mat() = memcpy (no transpose/packing needed)
  // ========================================================================
  struct BufferB {
    ggml_bf16_t* b = nullptr;
    size_t n = 0;
    size_t k = 0;

    BufferB() = default;
    BufferB(size_t n_, size_t k_, void* ptr) : n(n_), k(k_), b((ggml_bf16_t*)ptr) {}

    static size_t required_size(size_t n, size_t k) {
      return n * k * sizeof(ggml_bf16_t);
    }

    // Copy weight data (multi-threaded by N dimension)
    void from_mat(const ggml_bf16_t* src, int ith, int nth) {
      auto [n_start, n_end] = split_range((int)n, ith, nth);
      std::memcpy(b + n_start * k, src + n_start * k,
                  (size_t)(n_end - n_start) * k * sizeof(ggml_bf16_t));
    }
  };

  // ========================================================================
  // BufferC: Output matrix [M, N] row-major FP32
  // to_mat() converts FP32 -> BF16 and writes out
  // ========================================================================
  struct BufferC {
    float* data = nullptr;
    size_t max_m = 0;
    size_t n = 0;

    BufferC() = default;
    BufferC(size_t m, size_t n_, void* ptr) : max_m(m), n(n_), data((float*)ptr) {}

    static size_t required_size(size_t m, size_t n) {
      return m * n * sizeof(float);
    }

    void set_data(void* ptr) { data = (float*)ptr; }

    // Convert FP32 output to BF16 and write to destination
    void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
      auto [n_start, n_end] = split_range_n((int)n, ith, nth);
      for (int mi = 0; mi < m; mi++) {
        float* src_row = data + mi * n;
        ggml_bf16_t* dst_row = dst + mi * n;
        int j = n_start;
        for (; j + 8 <= n_end; j += 8) {
          __m256 v = _mm256_loadu_ps(src_row + j);
          store_fp32_to_bf16(dst_row + j, v);
        }
        // Scalar tail
        for (; j < n_end; j++) {
          dst_row[j] = GGML_FP32_TO_BF16(src_row[j]);
        }
      }
    }
  };
};

// ============================================================================
// AVX2 BF16 GEMM functions
// C[m,n] = sum_k A[m,k] * B[n,k]
// ============================================================================

// ============================================================================
// Register-blocked zero-spill AVX2 BF16 micro-kernels (MR rows of A x NR rows of B)
//
// Key properties:
//   1. Strict AVX2/FMA ISA (zero YMM->ZMM EVEX promotions, zero %zmm).
//   2. BF16->FP32 via one 256-bit load + two vpunpck{l,h}wd(0, v), giving 16
//      floats for 3 uops instead of 2x(vmovdqu + vpmovzxwd + vpslld) = 6 uops.
//      A and B undergo the same in-lane permutation and are horizontally summed.
//   3. Streaming A conversion (one av YMM live at a time) keeps peak live YMM
//      count <= 16 across every tile (1x8, 1x4, 2x4, 3x3, 4x2, 5x2), eliminating
//      the stack spills in the previous MR=4,NR=2 implementation (~+19% on m=4).
//   4. Vectorized 8-element tail for k % 16 >= 8 plus scalar tail for k % 8.
// ============================================================================

// Helper: unpack 8 BF16 elements (16 bytes) into one __m256 FP32 vector.
static inline __m256 load_bf16x8_to_fp32(const ggml_bf16_t* p) {
  __m128i v16 = _mm_loadu_si128((const __m128i*)p);
  return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16));
}

// 1x8 decode micro-kernel: 8 accumulators + z + va + av = 12 YMMs (0 spills).
// Reuses each unpacked A vector across 8 B rows (8x less A unpack work).
__attribute__((noinline)) static void gemm_bf16_micro_1x8(int k, const ggml_bf16_t* __restrict A,
                                                          const ggml_bf16_t* __restrict B, size_t ldb,
                                                          float* __restrict C, size_t ldc) {
  __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
  __m256 c4 = _mm256_setzero_ps(), c5 = _mm256_setzero_ps(), c6 = _mm256_setzero_ps(), c7 = _mm256_setzero_ps();
  const __m256i z = _mm256_setzero_si256();
  const ggml_bf16_t* r0 = B + 0 * ldb;
  const ggml_bf16_t* r1 = B + 1 * ldb;
  const ggml_bf16_t* r2 = B + 2 * ldb;
  const ggml_bf16_t* r3 = B + 3 * ldb;
  const ggml_bf16_t* r4 = B + 4 * ldb;
  const ggml_bf16_t* r5 = B + 5 * ldb;
  const ggml_bf16_t* r6 = B + 6 * ldb;
  const ggml_bf16_t* r7 = B + 7 * ldb;

  int ki = 0;
  for (; ki + 16 <= k; ki += 16) {
    __m256i va = _mm256_loadu_si256((const __m256i*)(A + ki));
    __m256 al = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, va));
    c0 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r0 + ki)))), c0);
    c1 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r1 + ki)))), c1);
    c2 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r2 + ki)))), c2);
    c3 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r3 + ki)))), c3);
    c4 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r4 + ki)))), c4);
    c5 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r5 + ki)))), c5);
    c6 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r6 + ki)))), c6);
    c7 = _mm256_fmadd_ps(al, _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(r7 + ki)))), c7);

    __m256 ah = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, va));
    c0 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r0 + ki)))), c0);
    c1 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r1 + ki)))), c1);
    c2 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r2 + ki)))), c2);
    c3 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r3 + ki)))), c3);
    c4 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r4 + ki)))), c4);
    c5 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r5 + ki)))), c5);
    c6 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r6 + ki)))), c6);
    c7 = _mm256_fmadd_ps(ah, _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(r7 + ki)))), c7);
  }

  if (ki + 8 <= k) {
    __m256 av = load_bf16x8_to_fp32(A + ki);
    c0 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r0 + ki), c0);
    c1 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r1 + ki), c1);
    c2 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r2 + ki), c2);
    c3 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r3 + ki), c3);
    c4 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r4 + ki), c4);
    c5 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r5 + ki), c5);
    c6 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r6 + ki), c6);
    c7 = _mm256_fmadd_ps(av, load_bf16x8_to_fp32(r7 + ki), c7);
    ki += 8;
  }

  float s0 = hsum_avx2(c0), s1 = hsum_avx2(c1), s2 = hsum_avx2(c2), s3 = hsum_avx2(c3);
  float s4 = hsum_avx2(c4), s5 = hsum_avx2(c5), s6 = hsum_avx2(c6), s7 = hsum_avx2(c7);
  for (; ki < k; ki++) {
    float av = GGML_BF16_TO_FP32(A[ki]);
    s0 += av * GGML_BF16_TO_FP32(r0[ki]);
    s1 += av * GGML_BF16_TO_FP32(r1[ki]);
    s2 += av * GGML_BF16_TO_FP32(r2[ki]);
    s3 += av * GGML_BF16_TO_FP32(r3[ki]);
    s4 += av * GGML_BF16_TO_FP32(r4[ki]);
    s5 += av * GGML_BF16_TO_FP32(r5[ki]);
    s6 += av * GGML_BF16_TO_FP32(r6[ki]);
    s7 += av * GGML_BF16_TO_FP32(r7[ki]);
  }
  C[0 * ldc] = s0;
  C[1 * ldc] = s1;
  C[2 * ldc] = s2;
  C[3 * ldc] = s3;
  C[4 * ldc] = s4;
  C[5 * ldc] = s5;
  C[6 * ldc] = s6;
  C[7 * ldc] = s7;
}

// 2x4 small-batch decode micro-kernel: 8 acc + z + 4 br + 2 al/ah + 1 bv = 16 YMMs (0 spills).
// Streams B once for both A rows (2x weight bandwidth reduction).
__attribute__((noinline)) static void gemm_bf16_micro_2x4(int k, const ggml_bf16_t* __restrict A, size_t lda,
                                                          const ggml_bf16_t* __restrict B, size_t ldb,
                                                          float* __restrict C, size_t ldc) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps(), c03 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps(), c13 = _mm256_setzero_ps();
  const __m256i z = _mm256_setzero_si256();
  const ggml_bf16_t* a0 = A + 0 * lda;
  const ggml_bf16_t* a1 = A + 1 * lda;
  const ggml_bf16_t* b0 = B + 0 * ldb;
  const ggml_bf16_t* b1 = B + 1 * ldb;
  const ggml_bf16_t* b2 = B + 2 * ldb;
  const ggml_bf16_t* b3 = B + 3 * ldb;

  int ki = 0;
  for (; ki + 16 <= k; ki += 16) {
    __m256i br0 = _mm256_loadu_si256((const __m256i*)(b0 + ki));
    __m256i br1 = _mm256_loadu_si256((const __m256i*)(b1 + ki));
    __m256i br2 = _mm256_loadu_si256((const __m256i*)(b2 + ki));
    __m256i br3 = _mm256_loadu_si256((const __m256i*)(b3 + ki));
    {
      __m256 al0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki))));
      __m256 al1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki))));
      __m256 bv;
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br0));
      c00 = _mm256_fmadd_ps(al0, bv, c00);
      c10 = _mm256_fmadd_ps(al1, bv, c10);
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br1));
      c01 = _mm256_fmadd_ps(al0, bv, c01);
      c11 = _mm256_fmadd_ps(al1, bv, c11);
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br2));
      c02 = _mm256_fmadd_ps(al0, bv, c02);
      c12 = _mm256_fmadd_ps(al1, bv, c12);
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br3));
      c03 = _mm256_fmadd_ps(al0, bv, c03);
      c13 = _mm256_fmadd_ps(al1, bv, c13);
    }
    {
      __m256 ah0 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki))));
      __m256 ah1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki))));
      __m256 bv;
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br0));
      c00 = _mm256_fmadd_ps(ah0, bv, c00);
      c10 = _mm256_fmadd_ps(ah1, bv, c10);
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br1));
      c01 = _mm256_fmadd_ps(ah0, bv, c01);
      c11 = _mm256_fmadd_ps(ah1, bv, c11);
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br2));
      c02 = _mm256_fmadd_ps(ah0, bv, c02);
      c12 = _mm256_fmadd_ps(ah1, bv, c12);
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br3));
      c03 = _mm256_fmadd_ps(ah0, bv, c03);
      c13 = _mm256_fmadd_ps(ah1, bv, c13);
    }
  }

  if (ki + 8 <= k) {
    __m256 av0 = load_bf16x8_to_fp32(a0 + ki);
    __m256 av1 = load_bf16x8_to_fp32(a1 + ki);
    __m256 bv;
    bv = load_bf16x8_to_fp32(b0 + ki); c00 = _mm256_fmadd_ps(av0, bv, c00); c10 = _mm256_fmadd_ps(av1, bv, c10);
    bv = load_bf16x8_to_fp32(b1 + ki); c01 = _mm256_fmadd_ps(av0, bv, c01); c11 = _mm256_fmadd_ps(av1, bv, c11);
    bv = load_bf16x8_to_fp32(b2 + ki); c02 = _mm256_fmadd_ps(av0, bv, c02); c12 = _mm256_fmadd_ps(av1, bv, c12);
    bv = load_bf16x8_to_fp32(b3 + ki); c03 = _mm256_fmadd_ps(av0, bv, c03); c13 = _mm256_fmadd_ps(av1, bv, c13);
    ki += 8;
  }

  float s00 = hsum_avx2(c00), s01 = hsum_avx2(c01), s02 = hsum_avx2(c02), s03 = hsum_avx2(c03);
  float s10 = hsum_avx2(c10), s11 = hsum_avx2(c11), s12 = hsum_avx2(c12), s13 = hsum_avx2(c13);
  for (; ki < k; ki++) {
    float av0 = GGML_BF16_TO_FP32(a0[ki]), av1 = GGML_BF16_TO_FP32(a1[ki]);
    float bv0 = GGML_BF16_TO_FP32(b0[ki]), bv1 = GGML_BF16_TO_FP32(b1[ki]);
    float bv2 = GGML_BF16_TO_FP32(b2[ki]), bv3 = GGML_BF16_TO_FP32(b3[ki]);
    s00 += av0 * bv0; s01 += av0 * bv1; s02 += av0 * bv2; s03 += av0 * bv3;
    s10 += av1 * bv0; s11 += av1 * bv1; s12 += av1 * bv2; s13 += av1 * bv3;
  }
  C[0 * ldc + 0] = s00; C[0 * ldc + 1] = s01; C[0 * ldc + 2] = s02; C[0 * ldc + 3] = s03;
  C[1 * ldc + 0] = s10; C[1 * ldc + 1] = s11; C[1 * ldc + 2] = s12; C[1 * ldc + 3] = s13;
}

// 3x3 square micro-kernel: 9 acc + z + 3 br + 1 bv + 1 av = 15 YMMs (0 spills).
// Optimal for m=3 and m=6 (replaces 3x(1x2) and 4x2+2x(1x2)).
__attribute__((noinline)) static void gemm_bf16_micro_3x3(int k, const ggml_bf16_t* __restrict A, size_t lda,
                                                          const ggml_bf16_t* __restrict B, size_t ldb,
                                                          float* __restrict C, size_t ldc) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps(), c02 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps(), c12 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps(), c22 = _mm256_setzero_ps();
  const __m256i z = _mm256_setzero_si256();
  const ggml_bf16_t* a0 = A + 0 * lda;
  const ggml_bf16_t* a1 = A + 1 * lda;
  const ggml_bf16_t* a2 = A + 2 * lda;
  const ggml_bf16_t* b0 = B + 0 * ldb;
  const ggml_bf16_t* b1 = B + 1 * ldb;
  const ggml_bf16_t* b2 = B + 2 * ldb;

  int ki = 0;
  for (; ki + 16 <= k; ki += 16) {
    __m256i br0 = _mm256_loadu_si256((const __m256i*)(b0 + ki));
    __m256i br1 = _mm256_loadu_si256((const __m256i*)(b1 + ki));
    __m256i br2 = _mm256_loadu_si256((const __m256i*)(b2 + ki));
    {
      __m256 bv;
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br0));
      c00 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki)))), bv, c00);
      c10 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki)))), bv, c10);
      c20 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki)))), bv, c20);
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br1));
      c01 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki)))), bv, c01);
      c11 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki)))), bv, c11);
      c21 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki)))), bv, c21);
      bv = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br2));
      c02 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki)))), bv, c02);
      c12 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki)))), bv, c12);
      c22 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki)))), bv, c22);
    }
    {
      __m256 bv;
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br0));
      c00 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki)))), bv, c00);
      c10 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki)))), bv, c10);
      c20 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki)))), bv, c20);
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br1));
      c01 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki)))), bv, c01);
      c11 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki)))), bv, c11);
      c21 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki)))), bv, c21);
      bv = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br2));
      c02 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki)))), bv, c02);
      c12 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki)))), bv, c12);
      c22 = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki)))), bv, c22);
    }
  }

  if (ki + 8 <= k) {
    __m256 av0 = load_bf16x8_to_fp32(a0 + ki);
    __m256 av1 = load_bf16x8_to_fp32(a1 + ki);
    __m256 av2 = load_bf16x8_to_fp32(a2 + ki);
    __m256 bv;
    bv = load_bf16x8_to_fp32(b0 + ki); c00 = _mm256_fmadd_ps(av0, bv, c00); c10 = _mm256_fmadd_ps(av1, bv, c10); c20 = _mm256_fmadd_ps(av2, bv, c20);
    bv = load_bf16x8_to_fp32(b1 + ki); c01 = _mm256_fmadd_ps(av0, bv, c01); c11 = _mm256_fmadd_ps(av1, bv, c11); c21 = _mm256_fmadd_ps(av2, bv, c21);
    bv = load_bf16x8_to_fp32(b2 + ki); c02 = _mm256_fmadd_ps(av0, bv, c02); c12 = _mm256_fmadd_ps(av1, bv, c12); c22 = _mm256_fmadd_ps(av2, bv, c22);
    ki += 8;
  }

  float s00 = hsum_avx2(c00), s01 = hsum_avx2(c01), s02 = hsum_avx2(c02);
  float s10 = hsum_avx2(c10), s11 = hsum_avx2(c11), s12 = hsum_avx2(c12);
  float s20 = hsum_avx2(c20), s21 = hsum_avx2(c21), s22 = hsum_avx2(c22);
  for (; ki < k; ki++) {
    float av0 = GGML_BF16_TO_FP32(a0[ki]), av1 = GGML_BF16_TO_FP32(a1[ki]), av2 = GGML_BF16_TO_FP32(a2[ki]);
    float bv0 = GGML_BF16_TO_FP32(b0[ki]), bv1 = GGML_BF16_TO_FP32(b1[ki]), bv2 = GGML_BF16_TO_FP32(b2[ki]);
    s00 += av0 * bv0; s01 += av0 * bv1; s02 += av0 * bv2;
    s10 += av1 * bv0; s11 += av1 * bv1; s12 += av1 * bv2;
    s20 += av2 * bv0; s21 += av2 * bv1; s22 += av2 * bv2;
  }
  C[0 * ldc + 0] = s00; C[0 * ldc + 1] = s01; C[0 * ldc + 2] = s02;
  C[1 * ldc + 0] = s10; C[1 * ldc + 1] = s11; C[1 * ldc + 2] = s12;
  C[2 * ldc + 0] = s20; C[2 * ldc + 1] = s21; C[2 * ldc + 2] = s22;
}

// 4x2 zero-spill streaming micro-kernel: 8 acc + z + 2 br + 2 bv + 1 av = 14 YMMs (0 spills).
__attribute__((noinline)) static void gemm_bf16_micro_4x2(int k, const ggml_bf16_t* __restrict A, size_t lda,
                                                          const ggml_bf16_t* __restrict B, size_t ldb,
                                                          float* __restrict C, size_t ldc) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  const __m256i z = _mm256_setzero_si256();
  const ggml_bf16_t* a0 = A + 0 * lda;
  const ggml_bf16_t* a1 = A + 1 * lda;
  const ggml_bf16_t* a2 = A + 2 * lda;
  const ggml_bf16_t* a3 = A + 3 * lda;
  const ggml_bf16_t* b0 = B + 0 * ldb;
  const ggml_bf16_t* b1 = B + 1 * ldb;

  int ki = 0;
  for (; ki + 16 <= k; ki += 16) {
    __m256i br0 = _mm256_loadu_si256((const __m256i*)(b0 + ki));
    __m256i br1 = _mm256_loadu_si256((const __m256i*)(b1 + ki));
    {
      __m256 bv0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br0));
      __m256 bv1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br1));
      __m256 av;
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki))));
      c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki))));
      c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki))));
      c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a3 + ki))));
      c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
    }
    {
      __m256 bv0 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br0));
      __m256 bv1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br1));
      __m256 av;
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki))));
      c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki))));
      c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki))));
      c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a3 + ki))));
      c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
    }
  }

  if (ki + 8 <= k) {
    __m256 bv0 = load_bf16x8_to_fp32(b0 + ki);
    __m256 bv1 = load_bf16x8_to_fp32(b1 + ki);
    __m256 av;
    av = load_bf16x8_to_fp32(a0 + ki); c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
    av = load_bf16x8_to_fp32(a1 + ki); c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
    av = load_bf16x8_to_fp32(a2 + ki); c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
    av = load_bf16x8_to_fp32(a3 + ki); c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
    ki += 8;
  }

  float s00 = hsum_avx2(c00), s01 = hsum_avx2(c01);
  float s10 = hsum_avx2(c10), s11 = hsum_avx2(c11);
  float s20 = hsum_avx2(c20), s21 = hsum_avx2(c21);
  float s30 = hsum_avx2(c30), s31 = hsum_avx2(c31);
  for (; ki < k; ki++) {
    float av0 = GGML_BF16_TO_FP32(a0[ki]), av1 = GGML_BF16_TO_FP32(a1[ki]);
    float av2 = GGML_BF16_TO_FP32(a2[ki]), av3 = GGML_BF16_TO_FP32(a3[ki]);
    float bv0 = GGML_BF16_TO_FP32(b0[ki]), bv1 = GGML_BF16_TO_FP32(b1[ki]);
    s00 += av0 * bv0; s01 += av0 * bv1;
    s10 += av1 * bv0; s11 += av1 * bv1;
    s20 += av2 * bv0; s21 += av2 * bv1;
    s30 += av3 * bv0; s31 += av3 * bv1;
  }
  C[0 * ldc + 0] = s00; C[0 * ldc + 1] = s01;
  C[1 * ldc + 0] = s10; C[1 * ldc + 1] = s11;
  C[2 * ldc + 0] = s20; C[2 * ldc + 1] = s21;
  C[3 * ldc + 0] = s30; C[3 * ldc + 1] = s31;
}

// 5x2 rectangular micro-kernel: 10 acc + z + 2 br + 2 bv + 1 av = 16 YMMs (0 spills).
// Eliminates the 4x2+1x2 double B pass on m=5, 7(5+2), 9(5+4), 11(5+4+2), 13(5+4+4).
__attribute__((noinline)) static void gemm_bf16_micro_5x2(int k, const ggml_bf16_t* __restrict A, size_t lda,
                                                          const ggml_bf16_t* __restrict B, size_t ldb,
                                                          float* __restrict C, size_t ldc) {
  __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
  __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
  __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
  __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
  __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
  const __m256i z = _mm256_setzero_si256();
  const ggml_bf16_t* a0 = A + 0 * lda;
  const ggml_bf16_t* a1 = A + 1 * lda;
  const ggml_bf16_t* a2 = A + 2 * lda;
  const ggml_bf16_t* a3 = A + 3 * lda;
  const ggml_bf16_t* a4 = A + 4 * lda;
  const ggml_bf16_t* b0 = B + 0 * ldb;
  const ggml_bf16_t* b1 = B + 1 * ldb;

  int ki = 0;
  for (; ki + 16 <= k; ki += 16) {
    __m256i br0 = _mm256_loadu_si256((const __m256i*)(b0 + ki));
    __m256i br1 = _mm256_loadu_si256((const __m256i*)(b1 + ki));
    {
      __m256 bv0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br0));
      __m256 bv1 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br1));
      __m256 av;
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki))));
      c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki))));
      c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki))));
      c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a3 + ki))));
      c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
      av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(a4 + ki))));
      c40 = _mm256_fmadd_ps(av, bv0, c40); c41 = _mm256_fmadd_ps(av, bv1, c41);
    }
    {
      __m256 bv0 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br0));
      __m256 bv1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br1));
      __m256 av;
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a0 + ki))));
      c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a1 + ki))));
      c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a2 + ki))));
      c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a3 + ki))));
      c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
      av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(a4 + ki))));
      c40 = _mm256_fmadd_ps(av, bv0, c40); c41 = _mm256_fmadd_ps(av, bv1, c41);
    }
  }

  if (ki + 8 <= k) {
    __m256 bv0 = load_bf16x8_to_fp32(b0 + ki);
    __m256 bv1 = load_bf16x8_to_fp32(b1 + ki);
    __m256 av;
    av = load_bf16x8_to_fp32(a0 + ki); c00 = _mm256_fmadd_ps(av, bv0, c00); c01 = _mm256_fmadd_ps(av, bv1, c01);
    av = load_bf16x8_to_fp32(a1 + ki); c10 = _mm256_fmadd_ps(av, bv0, c10); c11 = _mm256_fmadd_ps(av, bv1, c11);
    av = load_bf16x8_to_fp32(a2 + ki); c20 = _mm256_fmadd_ps(av, bv0, c20); c21 = _mm256_fmadd_ps(av, bv1, c21);
    av = load_bf16x8_to_fp32(a3 + ki); c30 = _mm256_fmadd_ps(av, bv0, c30); c31 = _mm256_fmadd_ps(av, bv1, c31);
    av = load_bf16x8_to_fp32(a4 + ki); c40 = _mm256_fmadd_ps(av, bv0, c40); c41 = _mm256_fmadd_ps(av, bv1, c41);
    ki += 8;
  }

  float s00 = hsum_avx2(c00), s01 = hsum_avx2(c01);
  float s10 = hsum_avx2(c10), s11 = hsum_avx2(c11);
  float s20 = hsum_avx2(c20), s21 = hsum_avx2(c21);
  float s30 = hsum_avx2(c30), s31 = hsum_avx2(c31);
  float s40 = hsum_avx2(c40), s41 = hsum_avx2(c41);
  for (; ki < k; ki++) {
    float av0 = GGML_BF16_TO_FP32(a0[ki]), av1 = GGML_BF16_TO_FP32(a1[ki]), av2 = GGML_BF16_TO_FP32(a2[ki]);
    float av3 = GGML_BF16_TO_FP32(a3[ki]), av4 = GGML_BF16_TO_FP32(a4[ki]);
    float bv0 = GGML_BF16_TO_FP32(b0[ki]), bv1 = GGML_BF16_TO_FP32(b1[ki]);
    s00 += av0 * bv0; s01 += av0 * bv1;
    s10 += av1 * bv0; s11 += av1 * bv1;
    s20 += av2 * bv0; s21 += av2 * bv1;
    s30 += av3 * bv0; s31 += av3 * bv1;
    s40 += av4 * bv0; s41 += av4 * bv1;
  }
  C[0 * ldc + 0] = s00; C[0 * ldc + 1] = s01;
  C[1 * ldc + 0] = s10; C[1 * ldc + 1] = s11;
  C[2 * ldc + 0] = s20; C[2 * ldc + 1] = s21;
  C[3 * ldc + 0] = s30; C[3 * ldc + 1] = s31;
  C[4 * ldc + 0] = s40; C[4 * ldc + 1] = s41;
}

// Streaming zero-spill generic micro-kernel (MR rows of A x NR rows of B).
// Holds only br[NR] (NR <= 2) and one av YMM at a time, avoiding the
// MR*NR + MR + NR register-pressure spills of holding ar[MR] and av[MR] live.
template <int MR, int NR>
static inline void gemm_bf16_micro(int k, const ggml_bf16_t* __restrict A, size_t lda, const ggml_bf16_t* __restrict B,
                                   size_t ldb, float* __restrict C, size_t ldc) {
  __m256 acc[MR][NR];
  for (int x = 0; x < MR; x++)
    for (int y = 0; y < NR; y++) acc[x][y] = _mm256_setzero_ps();

  const __m256i z = _mm256_setzero_si256();
  int ki = 0;
  for (; ki + 16 <= k; ki += 16) {
    __m256i br[NR];
    for (int y = 0; y < NR; y++) br[y] = _mm256_loadu_si256((const __m256i*)(B + (size_t)y * ldb + ki));
    {
      __m256 bv[NR];
      for (int y = 0; y < NR; y++) bv[y] = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, br[y]));
      for (int x = 0; x < MR; x++) {
        __m256 av = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, _mm256_loadu_si256((const __m256i*)(A + (size_t)x * lda + ki))));
        for (int y = 0; y < NR; y++) acc[x][y] = _mm256_fmadd_ps(av, bv[y], acc[x][y]);
      }
    }
    {
      __m256 bv[NR];
      for (int y = 0; y < NR; y++) bv[y] = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, br[y]));
      for (int x = 0; x < MR; x++) {
        __m256 av = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, _mm256_loadu_si256((const __m256i*)(A + (size_t)x * lda + ki))));
        for (int y = 0; y < NR; y++) acc[x][y] = _mm256_fmadd_ps(av, bv[y], acc[x][y]);
      }
    }
  }

  if (ki + 8 <= k) {
    __m256 bv[NR];
    for (int y = 0; y < NR; y++) bv[y] = load_bf16x8_to_fp32(B + (size_t)y * ldb + ki);
    for (int x = 0; x < MR; x++) {
      __m256 av = load_bf16x8_to_fp32(A + (size_t)x * lda + ki);
      for (int y = 0; y < NR; y++) acc[x][y] = _mm256_fmadd_ps(av, bv[y], acc[x][y]);
    }
    ki += 8;
  }

  for (int x = 0; x < MR; x++)
    for (int y = 0; y < NR; y++) {
      float sum = hsum_avx2(acc[x][y]);
      for (int t = ki; t < k; t++)
        sum += GGML_BF16_TO_FP32(A[(size_t)x * lda + t]) * GGML_BF16_TO_FP32(B[(size_t)y * ldb + t]);
      C[(size_t)x * ldc + y] = sum;
    }
}

// Blocked path for m >= 3 (specialized m=3 and m=6 3x3 paths + general 4x2/5x2).
// n is the outer loop so each B tile is streamed once and reused across all A rows.
static inline void gemm_bf16_blocked(int m, int k, const ggml_bf16_t* A, size_t lda, const ggml_bf16_t* B, size_t ldb,
                                     float* C, size_t ldc, int n_start, int n_end) {
  if (m == 3) {
    int ni = n_start;
    for (; ni + 3 <= n_end; ni += 3)
      gemm_bf16_micro_3x3(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
    for (; ni + 2 <= n_end; ni += 2)
      gemm_bf16_micro<3, 2>(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
    for (; ni < n_end; ni++)
      gemm_bf16_micro<3, 1>(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
    return;
  }

  if (m == 6) {
    int ni = n_start;
    for (; ni + 3 <= n_end; ni += 3) {
      gemm_bf16_micro_3x3(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
      gemm_bf16_micro_3x3(k, A + 3 * lda, lda, B + (size_t)ni * ldb, ldb, C + 3 * ldc + ni, ldc);
    }
    for (; ni + 2 <= n_end; ni += 2) {
      gemm_bf16_micro<3, 2>(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
      gemm_bf16_micro<3, 2>(k, A + 3 * lda, lda, B + (size_t)ni * ldb, ldb, C + 3 * ldc + ni, ldc);
    }
    for (; ni < n_end; ni++) {
      gemm_bf16_micro<3, 1>(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
      gemm_bf16_micro<3, 1>(k, A + 3 * lda, lda, B + (size_t)ni * ldb, ldb, C + 3 * ldc + ni, ldc);
    }
    return;
  }

  constexpr int MR = 4, NR = 2;

  auto m_block = [&](int ni, int nr) {
    int mi = 0;
    if (nr == NR) {
      // Peel one 5x2 tile when m % 4 is odd (5, 7->5+2, 9->5+4, 11->5+4+2, 13->5+4+4)
      // so the remainder is always a clean multiple of 4 plus an optional 2x2 tail.
      if ((m & 3) == 1 || (m & 3) == 3) {
        gemm_bf16_micro_5x2(k, A, lda, B + (size_t)ni * ldb, ldb, C + ni, ldc);
        mi += 5;
      }
      for (; mi + MR <= m; mi += MR)
        gemm_bf16_micro_4x2(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
      if (m - mi == 3)
        gemm_bf16_micro<3, NR>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
      else if (m - mi == 2)
        gemm_bf16_micro<2, NR>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
      else if (m - mi == 1)
        gemm_bf16_micro<1, NR>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
    } else {
      for (; mi + MR <= m; mi += MR)
        gemm_bf16_micro<MR, 1>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
      if (m - mi == 3)
        gemm_bf16_micro<3, 1>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
      else if (m - mi == 2)
        gemm_bf16_micro<2, 1>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
      else if (m - mi == 1)
        gemm_bf16_micro<1, 1>(k, A + (size_t)mi * lda, lda, B + (size_t)ni * ldb, ldb, C + (size_t)mi * ldc + ni, ldc);
    }
  };

  int ni = n_start;
  for (; ni + NR <= n_end; ni += NR) m_block(ni, NR);
  for (; ni < n_end; ni++) m_block(ni, 1);
}

// General GEMM (works for both vec_mul m=1 and mat_mul m>1)
static inline void gemm_bf16(
    int m, int n, int k,
    GemmKernelAVX2BF16::BufferA& a,
    GemmKernelAVX2BF16::BufferB& b,
    GemmKernelAVX2BF16::BufferC& c,
    int ith, int nth) {
  auto [n_start, n_end] = split_range(n, ith, nth);
  if (n_start >= n_end || m <= 0) return;

  if (m == 1) {
    int ni = n_start;
    for (; ni + 8 <= n_end; ni += 8)
      gemm_bf16_micro_1x8(k, a.data, b.b + (size_t)ni * k, (size_t)k, c.data + ni, 1);
    for (; ni + 4 <= n_end; ni += 4)
      gemm_bf16_micro<1, 4>(k, a.data, a.k, b.b + (size_t)ni * k, (size_t)k, c.data + ni, 1);
    for (; ni + 2 <= n_end; ni += 2)
      gemm_bf16_micro<1, 2>(k, a.data, a.k, b.b + (size_t)ni * k, (size_t)k, c.data + ni, 1);
    for (; ni < n_end; ni++)
      gemm_bf16_micro<1, 1>(k, a.data, a.k, b.b + (size_t)ni * k, (size_t)k, c.data + ni, (size_t)n);
    return;
  }

  if (m == 2) {
    int ni = n_start;
    for (; ni + 4 <= n_end; ni += 4)
      gemm_bf16_micro_2x4(k, a.data, a.k, b.b + (size_t)ni * k, (size_t)k, c.data + ni, (size_t)n);
    for (; ni + 2 <= n_end; ni += 2)
      gemm_bf16_micro<2, 2>(k, a.data, a.k, b.b + (size_t)ni * k, (size_t)k, c.data + ni, (size_t)n);
    for (; ni < n_end; ni++)
      gemm_bf16_micro<2, 1>(k, a.data, a.k, b.b + (size_t)ni * k, (size_t)k, c.data + ni, (size_t)n);
    return;
  }

  gemm_bf16_blocked(m, k, a.data, a.k, b.b, (size_t)k, c.data, (size_t)n, n_start, n_end);
}

// vec_mul: dispatch to gemm_bf16
static inline void vec_mul(
    int m, int n, int k,
    std::shared_ptr<GemmKernelAVX2BF16::BufferA>& a,
    std::shared_ptr<GemmKernelAVX2BF16::BufferB>& b,
    std::shared_ptr<GemmKernelAVX2BF16::BufferC>& c,
    int ith, int nth) {
  gemm_bf16(m, n, k, *a, *b, *c, ith, nth);
}

// mat_mul: dispatch to gemm_bf16
static inline void mat_mul(
    int m, int n, int k,
    std::shared_ptr<GemmKernelAVX2BF16::BufferA>& a,
    std::shared_ptr<GemmKernelAVX2BF16::BufferB>& b,
    std::shared_ptr<GemmKernelAVX2BF16::BufferC>& c,
    int ith, int nth) {
  gemm_bf16(m, n, k, *a, *b, *c, ith, nth);
}

}  // namespace avx2

#endif  // CPUINFER_OPERATOR_AVX2_BF16_GEMM_H
