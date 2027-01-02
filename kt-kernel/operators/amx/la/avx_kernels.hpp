#ifndef AVX_KERNELS_HPP
#define AVX_KERNELS_HPP

#if defined(KT_ARM_SFT)
#include "operators/arm/simd_compat.hpp"
#else
#include <immintrin.h>
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

#include "../../../cpu_backend/worker_pool.h"
#include "llama.cpp/ggml-impl.h"
#include "utils.hpp"

namespace avx {

// Enable/disable kernel tracing (can be controlled at compile time)
#ifndef AVX_KERNEL_TRACE_ENABLED
#define AVX_KERNEL_TRACE_ENABLED 0
#endif

// ============================================================================
// AVX512 BF16 LoRA Kernels
//
// Optimized kernels for LoRA computations using AVX512 with native BF16 support.
// These kernels use token-blocking and rank-blocking to maximize arithmetic
// intensity and reduce memory bandwidth pressure.
//
// Key optimizations:
// 1. Native _mm512_dpbf16_ps for BF16 dot-accumulate (no BF16->FP32 conversion)
// 2. Token-blocking: process multiple tokens per weight load
// 3. Rank-blocking: process multiple ranks in parallel
// ============================================================================

// ============================================================================
// Shared AVX-512F/BW/BF16 low-level SIMD building blocks (zero AVX-512DQ dep,
// SIMDe-compatible under KT_ARM_SFT).
// ============================================================================

inline __m512 load_bf16x16_as_fp32(const ggml_bf16_t* ptr) {
  const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(packed), 16));
}

static inline __m256 avx512_hi256_ps(__m512 v) {
  return _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
}

// Load 32 contiguous BF16 values (64 bytes) into two FP32 ZMMs with 1 load + 2 shuffles
// (2x fewer loads and 2x fewer Port-5 shuffles than 2x load_bf16x16_as_fp32).
// Note: in-lane order matches pack_fp32x32_to_bf16 for zero-overhead RMW pairs.
static inline void unpack_bf16x32_to_fp32(const ggml_bf16_t* __restrict ptr, __m512& lo, __m512& hi) {
  const __m512i raw = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(ptr));
  const __m512i zero = _mm512_setzero_si512();
  lo = _mm512_castsi512_ps(_mm512_unpacklo_epi16(zero, raw));
  hi = _mm512_castsi512_ps(_mm512_unpackhi_epi16(zero, raw));
}

static inline void pack_fp32x32_to_bf16(ggml_bf16_t* __restrict ptr, __m512 lo, __m512 hi) {
  const __m256i b_lo = (__m256i)_mm512_cvtneps_pbh(lo);
  const __m256i b_hi = (__m256i)_mm512_cvtneps_pbh(hi);
  const __m512i idx = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
  const __m512i packed =
      _mm512_permutex2var_epi64(_mm512_castsi256_si512(b_lo), idx, _mm512_castsi256_si512(b_hi));
  _mm512_storeu_si512(reinterpret_cast<__m512i*>(ptr), packed);
}

// Parallel horizontal reduction of 4 ZMM accumulators -> 4 floats in __m128.
static inline __m128 reduce_add_4x512_to_128(__m512 r0, __m512 r1, __m512 r2, __m512 r3) {
  __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(r0), avx512_hi256_ps(r0));
  __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(r1), avx512_hi256_ps(r1));
  __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(r2), avx512_hi256_ps(r2));
  __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(r3), avx512_hi256_ps(r3));
  __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
  return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

// Parallel horizontal reduction of 8 ZMM accumulators -> 8 floats in __m256.
static inline __m256 reduce_add_8x512_to_256(__m512 r0, __m512 r1, __m512 r2, __m512 r3,
                                             __m512 r4, __m512 r5, __m512 r6, __m512 r7) {
  __m256 a0 = _mm256_add_ps(_mm512_castps512_ps256(r0), avx512_hi256_ps(r0));
  __m256 a1 = _mm256_add_ps(_mm512_castps512_ps256(r1), avx512_hi256_ps(r1));
  __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(r2), avx512_hi256_ps(r2));
  __m256 a3 = _mm256_add_ps(_mm512_castps512_ps256(r3), avx512_hi256_ps(r3));
  __m256 a4 = _mm256_add_ps(_mm512_castps512_ps256(r4), avx512_hi256_ps(r4));
  __m256 a5 = _mm256_add_ps(_mm512_castps512_ps256(r5), avx512_hi256_ps(r5));
  __m256 a6 = _mm256_add_ps(_mm512_castps512_ps256(r6), avx512_hi256_ps(r6));
  __m256 a7 = _mm256_add_ps(_mm512_castps512_ps256(r7), avx512_hi256_ps(r7));
  __m256 lo = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));
  __m256 hi = _mm256_hadd_ps(_mm256_hadd_ps(a4, a5), _mm256_hadd_ps(a6, a7));
  __m128 lo4 = _mm_add_ps(_mm256_castps256_ps128(lo), _mm256_extractf128_ps(lo, 1));
  __m128 hi4 = _mm_add_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps(hi, 1));
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo4), hi4, 1);
}

// ============================================================================
// Zero-spill BF16 x BF16 -> FP32 GEMM micro-kernels using _mm512_dpbf16_ps
// ============================================================================

// 1x8 decode micro-kernel: 8 accs + 2 a + 1 w = 11 ZMMs (0 spills), 2x K-unroll.
static inline void lora_bf16_gemm_1x8(const ggml_bf16_t* __restrict inp, const ggml_bf16_t* __restrict weight,
                                      float* __restrict out, int k_dim, int rank) {
  int r = 0;
  for (; r + 8 <= rank; r += 8) {
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
    __m512 c4 = _mm512_setzero_ps(), c5 = _mm512_setzero_ps(), c6 = _mm512_setzero_ps(), c7 = _mm512_setzero_ps();
    const ggml_bf16_t* w0 = weight + static_cast<size_t>(r + 0) * k_dim;
    const ggml_bf16_t* w1 = weight + static_cast<size_t>(r + 1) * k_dim;
    const ggml_bf16_t* w2 = weight + static_cast<size_t>(r + 2) * k_dim;
    const ggml_bf16_t* w3 = weight + static_cast<size_t>(r + 3) * k_dim;
    const ggml_bf16_t* w4 = weight + static_cast<size_t>(r + 4) * k_dim;
    const ggml_bf16_t* w5 = weight + static_cast<size_t>(r + 5) * k_dim;
    const ggml_bf16_t* w6 = weight + static_cast<size_t>(r + 6) * k_dim;
    const ggml_bf16_t* w7 = weight + static_cast<size_t>(r + 7) * k_dim;
    int k = 0;
    for (; k + 64 <= k_dim; k += 64) {
      __m512bh a0 = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + k));
      __m512bh a1 = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + k + 32));
      c0 = _mm512_dpbf16_ps(c0, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0 + k)));
      c1 = _mm512_dpbf16_ps(c1, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1 + k)));
      c2 = _mm512_dpbf16_ps(c2, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w2 + k)));
      c3 = _mm512_dpbf16_ps(c3, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w3 + k)));
      c4 = _mm512_dpbf16_ps(c4, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w4 + k)));
      c5 = _mm512_dpbf16_ps(c5, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w5 + k)));
      c6 = _mm512_dpbf16_ps(c6, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w6 + k)));
      c7 = _mm512_dpbf16_ps(c7, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w7 + k)));
      c0 = _mm512_dpbf16_ps(c0, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0 + k + 32)));
      c1 = _mm512_dpbf16_ps(c1, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1 + k + 32)));
      c2 = _mm512_dpbf16_ps(c2, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w2 + k + 32)));
      c3 = _mm512_dpbf16_ps(c3, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w3 + k + 32)));
      c4 = _mm512_dpbf16_ps(c4, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w4 + k + 32)));
      c5 = _mm512_dpbf16_ps(c5, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w5 + k + 32)));
      c6 = _mm512_dpbf16_ps(c6, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w6 + k + 32)));
      c7 = _mm512_dpbf16_ps(c7, a1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w7 + k + 32)));
    }
    for (; k + 32 <= k_dim; k += 32) {
      __m512bh a0 = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + k));
      c0 = _mm512_dpbf16_ps(c0, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w0 + k)));
      c1 = _mm512_dpbf16_ps(c1, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w1 + k)));
      c2 = _mm512_dpbf16_ps(c2, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w2 + k)));
      c3 = _mm512_dpbf16_ps(c3, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w3 + k)));
      c4 = _mm512_dpbf16_ps(c4, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w4 + k)));
      c5 = _mm512_dpbf16_ps(c5, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w5 + k)));
      c6 = _mm512_dpbf16_ps(c6, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w6 + k)));
      c7 = _mm512_dpbf16_ps(c7, a0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(w7 + k)));
    }
    float s0 = _mm512_reduce_add_ps(c0), s1 = _mm512_reduce_add_ps(c1);
    float s2 = _mm512_reduce_add_ps(c2), s3 = _mm512_reduce_add_ps(c3);
    float s4 = _mm512_reduce_add_ps(c4), s5 = _mm512_reduce_add_ps(c5);
    float s6 = _mm512_reduce_add_ps(c6), s7 = _mm512_reduce_add_ps(c7);
    if (k < k_dim) {
      const __mmask32 m = static_cast<__mmask32>((1u << (k_dim - k)) - 1u);
      __m512bh a0 = (__m512bh)_mm512_maskz_loadu_epi16(m, inp + k);
      s0 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w0 + k)));
      s1 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w1 + k)));
      s2 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w2 + k)));
      s3 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w3 + k)));
      s4 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w4 + k)));
      s5 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w5 + k)));
      s6 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w6 + k)));
      s7 += _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), a0, (__m512bh)_mm512_maskz_loadu_epi16(m, w7 + k)));
    }
    out[r + 0] = s0; out[r + 1] = s1; out[r + 2] = s2; out[r + 3] = s3;
    out[r + 4] = s4; out[r + 5] = s5; out[r + 6] = s6; out[r + 7] = s7;
  }
  for (; r < rank; r++) {
    const ggml_bf16_t* wr = weight + static_cast<size_t>(r) * k_dim;
    __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 64 <= k_dim; k += 64) {
      c0 = _mm512_dpbf16_ps(c0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + k)),
                            (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + k)));
      c1 = _mm512_dpbf16_ps(c1, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + k + 32)),
                            (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + k + 32)));
    }
    for (; k + 32 <= k_dim; k += 32) {
      c0 = _mm512_dpbf16_ps(c0, (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + k)),
                            (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(wr + k)));
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(c0, c1));
    for (; k < k_dim; k++) sum += GGML_BF16_TO_FP32(inp[k]) * GGML_BF16_TO_FP32(wr[k]);
    out[r] = sum;
  }
}

template <int MR, int NR>
__attribute__((noinline)) static void lora_bf16_gemm_tile(int k_dim, const ggml_bf16_t* __restrict inp,
                                                          const ggml_bf16_t* __restrict weight, float* __restrict out,
                                                          int rank) {
  __m512 acc[MR][NR];
  for (int t = 0; t < MR; t++)
    for (int j = 0; j < NR; j++) acc[t][j] = _mm512_setzero_ps();

  int k = 0;
  if constexpr (MR == 4 && NR == 4) {
    for (; k + 64 <= k_dim; k += 64) {
      __m512bh a0[MR], a1[MR];
      for (int t = 0; t < MR; t++) {
        const ggml_bf16_t* ip = inp + static_cast<size_t>(t) * k_dim + k;
        a0[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ip));
        a1[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(ip + 32));
      }
      for (int j = 0; j < NR; j++) {
        const ggml_bf16_t* wp = weight + static_cast<size_t>(j) * k_dim + k;
        __m512bh w0 = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp));
        __m512bh w1 = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp + 32));
        for (int t = 0; t < MR; t++) {
          acc[t][j] = _mm512_dpbf16_ps(acc[t][j], a0[t], w0);
          acc[t][j] = _mm512_dpbf16_ps(acc[t][j], a1[t], w1);
        }
      }
    }
  }
  for (; k + 32 <= k_dim; k += 32) {
    __m512bh av[MR];
    for (int t = 0; t < MR; t++)
      av[t] = (__m512bh)_mm512_loadu_si512(reinterpret_cast<const __m512i*>(inp + static_cast<size_t>(t) * k_dim + k));
    for (int j = 0; j < NR; j++) {
      __m512bh wv = (__m512bh)_mm512_loadu_si512(
          reinterpret_cast<const __m512i*>(weight + static_cast<size_t>(j) * k_dim + k));
      for (int t = 0; t < MR; t++) acc[t][j] = _mm512_dpbf16_ps(acc[t][j], av[t], wv);
    }
  }

  for (int t = 0; t < MR; t++) {
    if constexpr (NR == 4) {
      _mm_storeu_ps(out + static_cast<size_t>(t) * rank,
                    reduce_add_4x512_to_128(acc[t][0], acc[t][1], acc[t][2], acc[t][3]));
    } else if constexpr (NR == 6) {
      __m128 s0 = reduce_add_4x512_to_128(acc[t][0], acc[t][1], acc[t][2], acc[t][3]);
      _mm_storeu_ps(out + static_cast<size_t>(t) * rank, s0);
      out[static_cast<size_t>(t) * rank + 4] = _mm512_reduce_add_ps(acc[t][4]);
      out[static_cast<size_t>(t) * rank + 5] = _mm512_reduce_add_ps(acc[t][5]);
    } else {
      for (int j = 0; j < NR; j++) out[static_cast<size_t>(t) * rank + j] = _mm512_reduce_add_ps(acc[t][j]);
    }
  }

  if (k < k_dim) {
    const __mmask32 m = static_cast<__mmask32>((1u << (k_dim - k)) - 1u);
    __m512bh av[MR];
    for (int t = 0; t < MR; t++)
      av[t] = (__m512bh)_mm512_maskz_loadu_epi16(m, inp + static_cast<size_t>(t) * k_dim + k);
    for (int j = 0; j < NR; j++) {
      __m512bh wv = (__m512bh)_mm512_maskz_loadu_epi16(m, weight + static_cast<size_t>(j) * k_dim + k);
      for (int t = 0; t < MR; t++) {
        out[static_cast<size_t>(t) * rank + j] +=
            _mm512_reduce_add_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), av[t], wv));
      }
    }
  }
}

template <int MR>
static inline void lora_bf16_gemm_m_rows(const ggml_bf16_t* __restrict input, const ggml_bf16_t* __restrict weight,
                                         float* __restrict output, int k_dim, int rank) {
  int r = 0;
  if constexpr (MR == 1) {
    lora_bf16_gemm_1x8(input, weight, output, k_dim, rank);
    return;
  } else if constexpr (MR == 2 || MR == 3) {
    for (; r + 6 <= rank; r += 6)
      lora_bf16_gemm_tile<MR, 6>(k_dim, input, weight + static_cast<size_t>(r) * k_dim, output + r, rank);
    for (; r + 4 <= rank; r += 4)
      lora_bf16_gemm_tile<MR, 4>(k_dim, input, weight + static_cast<size_t>(r) * k_dim, output + r, rank);
  } else {
    for (; r + 4 <= rank; r += 4)
      lora_bf16_gemm_tile<MR, 4>(k_dim, input, weight + static_cast<size_t>(r) * k_dim, output + r, rank);
  }
  for (; r + 2 <= rank; r += 2)
    lora_bf16_gemm_tile<MR, 2>(k_dim, input, weight + static_cast<size_t>(r) * k_dim, output + r, rank);
  for (; r < rank; r++)
    lora_bf16_gemm_tile<MR, 1>(k_dim, input, weight + static_cast<size_t>(r) * k_dim, output + r, rank);
}

/**
 * @brief BF16 input × BF16 weight → FP32 output matmul
 *
 * Computes: output[t, r] = sum_k(input[t, k] * weight[r, k])
 *
 * Uses native _mm512_dpbf16_ps with shape-specialized tiling:
 *   T=1: 1x8 (2x K-unroll), T=2: 2x6, T=3: 3x6, T>=4: 4x6 (24 accs).
 *
 * @param input   Input tensor [num_tokens, k_dim] in BF16
 * @param weight  Weight tensor [rank, k_dim] in BF16
 * @param output  Output tensor [num_tokens, rank] in FP32
 * @param num_tokens Number of tokens to process
 * @param k_dim   Inner dimension (hidden size)
 * @param rank    LoRA rank (output dimension)
 */
inline void lora_bf16_matmul_t4r4(const ggml_bf16_t* __restrict input, const ggml_bf16_t* __restrict weight,
                                  float* __restrict output, int num_tokens, int k_dim, int rank) {
  if (num_tokens <= 0 || rank <= 0) return;
  if (k_dim <= 0) {
    std::memset(output, 0, static_cast<size_t>(num_tokens) * rank * sizeof(float));
    return;
  }
  if (num_tokens == 1) {
    lora_bf16_gemm_m_rows<1>(input, weight, output, k_dim, rank);
    return;
  }
  if (num_tokens == 2) {
    lora_bf16_gemm_m_rows<2>(input, weight, output, k_dim, rank);
    return;
  }
  if (num_tokens == 3) {
    lora_bf16_gemm_m_rows<3>(input, weight, output, k_dim, rank);
    return;
  }
  int t = 0;
  for (; t + 4 <= num_tokens; t += 4) {
    lora_bf16_gemm_m_rows<4>(input + static_cast<size_t>(t) * k_dim, weight,
                             output + static_cast<size_t>(t) * rank, k_dim, rank);
  }
  if (num_tokens - t == 3) {
    lora_bf16_gemm_m_rows<3>(input + static_cast<size_t>(t) * k_dim, weight,
                             output + static_cast<size_t>(t) * rank, k_dim, rank);
  } else if (num_tokens - t == 2) {
    lora_bf16_gemm_m_rows<2>(input + static_cast<size_t>(t) * k_dim, weight,
                             output + static_cast<size_t>(t) * rank, k_dim, rank);
  } else if (num_tokens - t == 1) {
    lora_bf16_gemm_m_rows<1>(input + static_cast<size_t>(t) * k_dim, weight,
                             output + static_cast<size_t>(t) * rank, k_dim, rank);
  }
}

static inline void lora_fused_add_rmw8(ggml_bf16_t* __restrict out_ptr, __m256 scale_vec,
                                       __m512 c0, __m512 c1, __m512 c2, __m512 c3,
                                       __m512 c4, __m512 c5, __m512 c6, __m512 c7) {
  __m256 sum = _mm256_mul_ps(reduce_add_8x512_to_256(c0, c1, c2, c3, c4, c5, c6, c7), scale_vec);
  __m256 ov = _mm256_castsi256_ps(
      _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(out_ptr))), 16));
  _mm_storeu_si128(reinterpret_cast<__m128i*>(out_ptr), (__m128i)_mm256_cvtneps_pbh(_mm256_add_ps(ov, sum)));
}

template <int MR>
__attribute__((noinline)) static void lora_fused_add_m_rows(const float* __restrict inter,
                                                            const ggml_bf16_t* __restrict weight,
                                                            ggml_bf16_t* __restrict output, int rank, int output_dim,
                                                            float scale) {
  const __m256 scale256 = _mm256_set1_ps(scale);
  const int rank_tail = rank & 15;
  const __mmask16 tail_mask = rank_tail ? static_cast<__mmask16>((1u << rank_tail) - 1u) : 0;

  int i = 0;
  for (; i + 8 <= output_dim; i += 8) {
    __m512 acc[MR][8];
    for (int tt = 0; tt < MR; tt++)
      for (int j = 0; j < 8; j++) acc[tt][j] = _mm512_setzero_ps();
    const ggml_bf16_t* w0 = weight + static_cast<size_t>(i + 0) * rank;
    const ggml_bf16_t* w1 = weight + static_cast<size_t>(i + 1) * rank;
    const ggml_bf16_t* w2 = weight + static_cast<size_t>(i + 2) * rank;
    const ggml_bf16_t* w3 = weight + static_cast<size_t>(i + 3) * rank;
    const ggml_bf16_t* w4 = weight + static_cast<size_t>(i + 4) * rank;
    const ggml_bf16_t* w5 = weight + static_cast<size_t>(i + 5) * rank;
    const ggml_bf16_t* w6 = weight + static_cast<size_t>(i + 6) * rank;
    const ggml_bf16_t* w7 = weight + static_cast<size_t>(i + 7) * rank;

    int r = 0;
    for (; r + 16 <= rank; r += 16) {
      __m512 iv[MR];
      for (int tt = 0; tt < MR; tt++) iv[tt] = _mm512_loadu_ps(inter + static_cast<size_t>(tt) * rank + r);
      __m512 wv;
      wv = load_bf16x16_as_fp32(w0 + r); for (int tt = 0; tt < MR; tt++) acc[tt][0] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][0]);
      wv = load_bf16x16_as_fp32(w1 + r); for (int tt = 0; tt < MR; tt++) acc[tt][1] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][1]);
      wv = load_bf16x16_as_fp32(w2 + r); for (int tt = 0; tt < MR; tt++) acc[tt][2] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][2]);
      wv = load_bf16x16_as_fp32(w3 + r); for (int tt = 0; tt < MR; tt++) acc[tt][3] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][3]);
      wv = load_bf16x16_as_fp32(w4 + r); for (int tt = 0; tt < MR; tt++) acc[tt][4] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][4]);
      wv = load_bf16x16_as_fp32(w5 + r); for (int tt = 0; tt < MR; tt++) acc[tt][5] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][5]);
      wv = load_bf16x16_as_fp32(w6 + r); for (int tt = 0; tt < MR; tt++) acc[tt][6] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][6]);
      wv = load_bf16x16_as_fp32(w7 + r); for (int tt = 0; tt < MR; tt++) acc[tt][7] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][7]);
    }
    if (tail_mask) {
      __m512 iv[MR];
      for (int tt = 0; tt < MR; tt++)
        iv[tt] = _mm512_maskz_loadu_ps(tail_mask, inter + static_cast<size_t>(tt) * rank + r);
      auto lw = [&](const ggml_bf16_t* pwr) {
        return _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, pwr + r)), 16));
      };
      __m512 wv;
      wv = lw(w0); for (int tt = 0; tt < MR; tt++) acc[tt][0] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][0]);
      wv = lw(w1); for (int tt = 0; tt < MR; tt++) acc[tt][1] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][1]);
      wv = lw(w2); for (int tt = 0; tt < MR; tt++) acc[tt][2] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][2]);
      wv = lw(w3); for (int tt = 0; tt < MR; tt++) acc[tt][3] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][3]);
      wv = lw(w4); for (int tt = 0; tt < MR; tt++) acc[tt][4] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][4]);
      wv = lw(w5); for (int tt = 0; tt < MR; tt++) acc[tt][5] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][5]);
      wv = lw(w6); for (int tt = 0; tt < MR; tt++) acc[tt][6] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][6]);
      wv = lw(w7); for (int tt = 0; tt < MR; tt++) acc[tt][7] = _mm512_fmadd_ps(iv[tt], wv, acc[tt][7]);
    }
    for (int tt = 0; tt < MR; tt++) {
      lora_fused_add_rmw8(output + static_cast<size_t>(tt) * output_dim + i, scale256,
                          acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3],
                          acc[tt][4], acc[tt][5], acc[tt][6], acc[tt][7]);
    }
  }

  // Remainder outputs (< 8): 4-wide parallel reduction + masked BF16 store
  for (; i < output_dim; i += 4) {
    const int rem = std::min(4, output_dim - i);
    const __mmask8 omask = static_cast<__mmask8>((1u << rem) - 1u);
    __m512 acc[MR][4];
    for (int tt = 0; tt < MR; tt++)
      for (int j = 0; j < 4; j++) acc[tt][j] = _mm512_setzero_ps();
    for (int j = 0; j < rem; j++) {
      const ggml_bf16_t* wj = weight + static_cast<size_t>(i + j) * rank;
      int r = 0;
      for (; r + 16 <= rank; r += 16) {
        __m512 wv = load_bf16x16_as_fp32(wj + r);
        for (int tt = 0; tt < MR; tt++)
          acc[tt][j] = _mm512_fmadd_ps(_mm512_loadu_ps(inter + static_cast<size_t>(tt) * rank + r), wv, acc[tt][j]);
      }
      if (tail_mask) {
        __m512 wv = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, wj + r)), 16));
        for (int tt = 0; tt < MR; tt++)
          acc[tt][j] = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(tail_mask, inter + static_cast<size_t>(tt) * rank + r),
                                       wv, acc[tt][j]);
      }
    }
    for (int tt = 0; tt < MR; tt++) {
      __m256 s256 = _mm256_castps128_ps256(
          _mm_mul_ps(reduce_add_4x512_to_128(acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3]), _mm_set1_ps(scale)));
      ggml_bf16_t* op = output + static_cast<size_t>(tt) * output_dim + i;
      __m256 ov = _mm256_castsi256_ps(
          _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_maskz_loadu_epi16(omask, op)), 16));
      _mm_mask_storeu_epi16(op, omask, (__m128i)_mm256_cvtneps_pbh(_mm256_add_ps(ov, s256)));
    }
  }
}

/**
 * @brief FP32 intermediate × BF16 weight → BF16 output with scale and add
 *
 * Computes: output[t, i] += scale * sum_r(intermediate[t, r] * weight[i, r])
 *
 * Eliminates the 24 ZMM stack spills of the baseline 4x8 kernel by using
 * shape-specialized zero-spill tiles (T=1: 1x8, T=2: 2x8, T>=3: 3x8 -> <=28 ZMMs)
 * with parallel 8-way tree reductions instead of 32 scalar reductions, and removes
 * the T<4 scalar fallback.
 */
inline void lora_fp32_bf16_fused_add(const float* __restrict intermediate, const ggml_bf16_t* __restrict weight,
                                     ggml_bf16_t* __restrict output, int num_tokens, int rank, int output_dim,
                                     float scale) {
  if (num_tokens <= 0 || output_dim <= 0 || rank <= 0) return;
  int t = 0;
  for (; t + 3 <= num_tokens; t += 3) {
    lora_fused_add_m_rows<3>(intermediate + static_cast<size_t>(t) * rank, weight,
                             output + static_cast<size_t>(t) * output_dim, rank, output_dim, scale);
  }
  if (num_tokens - t == 2) {
    lora_fused_add_m_rows<2>(intermediate + static_cast<size_t>(t) * rank, weight,
                             output + static_cast<size_t>(t) * output_dim, rank, output_dim, scale);
  } else if (num_tokens - t == 1) {
    lora_fused_add_m_rows<1>(intermediate + static_cast<size_t>(t) * rank, weight,
                             output + static_cast<size_t>(t) * output_dim, rank, output_dim, scale);
  }

#if AVX_KERNEL_TRACE_ENABLED
  char args_buf[128];
  snprintf(args_buf, sizeof(args_buf), "{\"T\":%d,\"R\":%d,\"O\":%d}", num_tokens, rank, output_dim);
#endif
}

// ============================================================================
// Zero-spill FP32 intermediate x transposed BF16 weight [rank, output_dim]
// Uses 64-byte vpunpck{l,h}wd loads (2x fewer loads & shuffles) + vpermt2q
// epilogue across T=1..5 (panel64) and T>=6 (6x32).
// ============================================================================

template <int MR>
__attribute__((noinline)) static void lora_fused_add_wt_panel64(const float* __restrict inter,
                                                                const ggml_bf16_t* __restrict weight,
                                                                ggml_bf16_t* __restrict output, int rank,
                                                                int main_dim, int output_dim, float scale) {
  const __m512 scale_v = _mm512_set1_ps(scale);
  int i = 0;
  for (; i + 64 <= main_dim; i += 64) {
    __m512 al[MR][4];
    for (int tt = 0; tt < MR; tt++)
      for (int j = 0; j < 4; j++) al[tt][j] = _mm512_setzero_ps();
    #pragma GCC unroll 1
    for (int r = 0; r < rank; r++) {
      __m512 v[MR];
      for (int tt = 0; tt < MR; tt++) v[tt] = _mm512_set1_ps(inter[static_cast<size_t>(tt) * rank + r]);
      const ggml_bf16_t* wp = weight + static_cast<size_t>(r) * output_dim + i;
      __m512 w0, w1, w2, w3;
      unpack_bf16x32_to_fp32(wp + 0, w0, w1);
      unpack_bf16x32_to_fp32(wp + 32, w2, w3);
      for (int tt = 0; tt < MR; tt++) {
        al[tt][0] = _mm512_fmadd_ps(v[tt], w0, al[tt][0]);
        al[tt][1] = _mm512_fmadd_ps(v[tt], w1, al[tt][1]);
        al[tt][2] = _mm512_fmadd_ps(v[tt], w2, al[tt][2]);
        al[tt][3] = _mm512_fmadd_ps(v[tt], w3, al[tt][3]);
      }
    }
    for (int tt = 0; tt < MR; tt++) {
      ggml_bf16_t* op = output + static_cast<size_t>(tt) * output_dim + i;
      __m512 ol, oh;
      unpack_bf16x32_to_fp32(op + 0, ol, oh);
      pack_fp32x32_to_bf16(op + 0, _mm512_fmadd_ps(scale_v, al[tt][0], ol), _mm512_fmadd_ps(scale_v, al[tt][1], oh));
      unpack_bf16x32_to_fp32(op + 32, ol, oh);
      pack_fp32x32_to_bf16(op + 32, _mm512_fmadd_ps(scale_v, al[tt][2], ol), _mm512_fmadd_ps(scale_v, al[tt][3], oh));
    }
  }
  for (; i + 32 <= main_dim; i += 32) {
    __m512 al[MR], ah[MR];
    for (int tt = 0; tt < MR; tt++) {
      al[tt] = _mm512_setzero_ps();
      ah[tt] = _mm512_setzero_ps();
    }
    #pragma GCC unroll 1
    for (int r = 0; r < rank; r++) {
      __m512 wl, wh;
      unpack_bf16x32_to_fp32(weight + static_cast<size_t>(r) * output_dim + i, wl, wh);
      for (int tt = 0; tt < MR; tt++) {
        __m512 v = _mm512_set1_ps(inter[static_cast<size_t>(tt) * rank + r]);
        al[tt] = _mm512_fmadd_ps(v, wl, al[tt]);
        ah[tt] = _mm512_fmadd_ps(v, wh, ah[tt]);
      }
    }
    for (int tt = 0; tt < MR; tt++) {
      ggml_bf16_t* op = output + static_cast<size_t>(tt) * output_dim + i;
      __m512 ol, oh;
      unpack_bf16x32_to_fp32(op, ol, oh);
      pack_fp32x32_to_bf16(op, _mm512_fmadd_ps(scale_v, al[tt], ol), _mm512_fmadd_ps(scale_v, ah[tt], oh));
    }
  }
  for (; i + 16 <= main_dim; i += 16) {
    __m512 a[MR];
    for (int tt = 0; tt < MR; tt++) a[tt] = _mm512_setzero_ps();
    #pragma GCC unroll 1
    for (int r = 0; r < rank; r++) {
      __m512 wv = load_bf16x16_as_fp32(weight + static_cast<size_t>(r) * output_dim + i);
      for (int tt = 0; tt < MR; tt++)
        a[tt] = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(tt) * rank + r]), wv, a[tt]);
    }
    for (int tt = 0; tt < MR; tt++) {
      ggml_bf16_t* op = output + static_cast<size_t>(tt) * output_dim + i;
      __m512 ov = load_bf16x16_as_fp32(op);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(op),
                          (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(scale_v, a[tt], ov)));
    }
  }
}

__attribute__((noinline)) static int lora_fused_add_wt_m_rows_small(const float* __restrict inter,
                                                                    const ggml_bf16_t* __restrict weight,
                                                                    ggml_bf16_t* __restrict output, int num_tokens,
                                                                    int rank, int main_dim, int output_dim, float scale);

__attribute__((noinline)) static int lora_fused_add_wt_8x32(const float* __restrict inter,
                                                            const ggml_bf16_t* __restrict weight,
                                                            ggml_bf16_t* __restrict output, int num_tokens, int rank,
                                                            int main_dim, int output_dim, float scale) {
  const __m512 scale_v = _mm512_set1_ps(scale);
  int t = 0;
  for (; t + 8 <= num_tokens; t += 8) {
    int i = 0;
    for (; i + 32 <= main_dim; i += 32) {
      __m512 al[8], ah[8];
      for (int k = 0; k < 8; k++) {
        al[k] = _mm512_setzero_ps();
        ah[k] = _mm512_setzero_ps();
      }
      int r = 0;
      for (; r + 4 <= rank; r += 4) {
        for (int u = 0; u < 4; u++) {
          __m512 wl, wh;
          unpack_bf16x32_to_fp32(weight + static_cast<size_t>(r + u) * output_dim + i, wl, wh);
          for (int k = 0; k < 8; k++) {
            __m512 v = _mm512_set1_ps(inter[static_cast<size_t>(t + k) * rank + r + u]);
            al[k] = _mm512_fmadd_ps(v, wl, al[k]);
            ah[k] = _mm512_fmadd_ps(v, wh, ah[k]);
          }
        }
      }
      for (; r < rank; r++) {
        __m512 wl, wh;
        unpack_bf16x32_to_fp32(weight + static_cast<size_t>(r) * output_dim + i, wl, wh);
        for (int k = 0; k < 8; k++) {
          __m512 v = _mm512_set1_ps(inter[static_cast<size_t>(t + k) * rank + r]);
          al[k] = _mm512_fmadd_ps(v, wl, al[k]);
          ah[k] = _mm512_fmadd_ps(v, wh, ah[k]);
        }
      }
      __m512 ol, oh;
      for (int k = 0; k < 8; k++) {
        ggml_bf16_t* op = output + static_cast<size_t>(t + k) * output_dim + i;
        unpack_bf16x32_to_fp32(op, ol, oh);
        pack_fp32x32_to_bf16(op, _mm512_fmadd_ps(scale_v, al[k], ol), _mm512_fmadd_ps(scale_v, ah[k], oh));
      }
    }
    for (; i + 16 <= main_dim; i += 16) {
      __m512 a[8];
      for (int k = 0; k < 8; k++) a[k] = _mm512_setzero_ps();
      for (int r = 0; r < rank; r++) {
        __m512 wv = load_bf16x16_as_fp32(weight + static_cast<size_t>(r) * output_dim + i);
        for (int k = 0; k < 8; k++)
          a[k] = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(t + k) * rank + r]), wv, a[k]);
      }
      for (int k = 0; k < 8; k++) {
        ggml_bf16_t* op = output + static_cast<size_t>(t + k) * output_dim + i;
        __m512 ov = load_bf16x16_as_fp32(op);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op),
                            (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(scale_v, a[k], ov)));
      }
    }
  }
  return t;
}

__attribute__((noinline)) static int lora_fused_add_wt_m_rows_small(const float* __restrict inter,
                                                                    const ggml_bf16_t* __restrict weight,
                                                                    ggml_bf16_t* __restrict output, int num_tokens,
                                                                    int rank, int main_dim, int output_dim,
                                                                    float scale) {
  const __m512 scale_v = _mm512_set1_ps(scale);
  int t = 0;
  for (; t + 6 <= num_tokens; t += 6) {
    const float* in0 = inter + static_cast<size_t>(t + 0) * rank;
    const float* in1 = inter + static_cast<size_t>(t + 1) * rank;
    const float* in2 = inter + static_cast<size_t>(t + 2) * rank;
    const float* in3 = inter + static_cast<size_t>(t + 3) * rank;
    const float* in4 = inter + static_cast<size_t>(t + 4) * rank;
    const float* in5 = inter + static_cast<size_t>(t + 5) * rank;
    int i = 0;
    for (; i + 32 <= main_dim; i += 32) {
      __m512 al0 = _mm512_setzero_ps(), ah0 = _mm512_setzero_ps();
      __m512 al1 = _mm512_setzero_ps(), ah1 = _mm512_setzero_ps();
      __m512 al2 = _mm512_setzero_ps(), ah2 = _mm512_setzero_ps();
      __m512 al3 = _mm512_setzero_ps(), ah3 = _mm512_setzero_ps();
      __m512 al4 = _mm512_setzero_ps(), ah4 = _mm512_setzero_ps();
      __m512 al5 = _mm512_setzero_ps(), ah5 = _mm512_setzero_ps();
      int r = 0;
      for (; r + 4 <= rank; r += 4) {
        for (int u = 0; u < 4; u++) {
          __m512 v0 = _mm512_set1_ps(in0[r + u]), v1 = _mm512_set1_ps(in1[r + u]);
          __m512 v2 = _mm512_set1_ps(in2[r + u]), v3 = _mm512_set1_ps(in3[r + u]);
          __m512 v4 = _mm512_set1_ps(in4[r + u]), v5 = _mm512_set1_ps(in5[r + u]);
          __m512 wl, wh;
          unpack_bf16x32_to_fp32(weight + static_cast<size_t>(r + u) * output_dim + i, wl, wh);
          al0 = _mm512_fmadd_ps(v0, wl, al0); ah0 = _mm512_fmadd_ps(v0, wh, ah0);
          al1 = _mm512_fmadd_ps(v1, wl, al1); ah1 = _mm512_fmadd_ps(v1, wh, ah1);
          al2 = _mm512_fmadd_ps(v2, wl, al2); ah2 = _mm512_fmadd_ps(v2, wh, ah2);
          al3 = _mm512_fmadd_ps(v3, wl, al3); ah3 = _mm512_fmadd_ps(v3, wh, ah3);
          al4 = _mm512_fmadd_ps(v4, wl, al4); ah4 = _mm512_fmadd_ps(v4, wh, ah4);
          al5 = _mm512_fmadd_ps(v5, wl, al5); ah5 = _mm512_fmadd_ps(v5, wh, ah5);
        }
      }
      for (; r < rank; r++) {
        __m512 v0 = _mm512_set1_ps(in0[r]), v1 = _mm512_set1_ps(in1[r]), v2 = _mm512_set1_ps(in2[r]);
        __m512 v3 = _mm512_set1_ps(in3[r]), v4 = _mm512_set1_ps(in4[r]), v5 = _mm512_set1_ps(in5[r]);
        __m512 wl, wh;
        unpack_bf16x32_to_fp32(weight + static_cast<size_t>(r) * output_dim + i, wl, wh);
        al0 = _mm512_fmadd_ps(v0, wl, al0); ah0 = _mm512_fmadd_ps(v0, wh, ah0);
        al1 = _mm512_fmadd_ps(v1, wl, al1); ah1 = _mm512_fmadd_ps(v1, wh, ah1);
        al2 = _mm512_fmadd_ps(v2, wl, al2); ah2 = _mm512_fmadd_ps(v2, wh, ah2);
        al3 = _mm512_fmadd_ps(v3, wl, al3); ah3 = _mm512_fmadd_ps(v3, wh, ah3);
        al4 = _mm512_fmadd_ps(v4, wl, al4); ah4 = _mm512_fmadd_ps(v4, wh, ah4);
        al5 = _mm512_fmadd_ps(v5, wl, al5); ah5 = _mm512_fmadd_ps(v5, wh, ah5);
      }
      __m512 ol, oh;
      ggml_bf16_t* o0 = output + static_cast<size_t>(t + 0) * output_dim + i;
      ggml_bf16_t* o1 = output + static_cast<size_t>(t + 1) * output_dim + i;
      ggml_bf16_t* o2 = output + static_cast<size_t>(t + 2) * output_dim + i;
      ggml_bf16_t* o3 = output + static_cast<size_t>(t + 3) * output_dim + i;
      ggml_bf16_t* o4 = output + static_cast<size_t>(t + 4) * output_dim + i;
      ggml_bf16_t* o5 = output + static_cast<size_t>(t + 5) * output_dim + i;
      unpack_bf16x32_to_fp32(o0, ol, oh); pack_fp32x32_to_bf16(o0, _mm512_fmadd_ps(scale_v, al0, ol), _mm512_fmadd_ps(scale_v, ah0, oh));
      unpack_bf16x32_to_fp32(o1, ol, oh); pack_fp32x32_to_bf16(o1, _mm512_fmadd_ps(scale_v, al1, ol), _mm512_fmadd_ps(scale_v, ah1, oh));
      unpack_bf16x32_to_fp32(o2, ol, oh); pack_fp32x32_to_bf16(o2, _mm512_fmadd_ps(scale_v, al2, ol), _mm512_fmadd_ps(scale_v, ah2, oh));
      unpack_bf16x32_to_fp32(o3, ol, oh); pack_fp32x32_to_bf16(o3, _mm512_fmadd_ps(scale_v, al3, ol), _mm512_fmadd_ps(scale_v, ah3, oh));
      unpack_bf16x32_to_fp32(o4, ol, oh); pack_fp32x32_to_bf16(o4, _mm512_fmadd_ps(scale_v, al4, ol), _mm512_fmadd_ps(scale_v, ah4, oh));
      unpack_bf16x32_to_fp32(o5, ol, oh); pack_fp32x32_to_bf16(o5, _mm512_fmadd_ps(scale_v, al5, ol), _mm512_fmadd_ps(scale_v, ah5, oh));
    }
    for (; i + 16 <= main_dim; i += 16) {
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps();
      __m512 a3 = _mm512_setzero_ps(), a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
      for (int r = 0; r < rank; r++) {
        __m512 wv = load_bf16x16_as_fp32(weight + static_cast<size_t>(r) * output_dim + i);
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(in0[r]), wv, a0);
        a1 = _mm512_fmadd_ps(_mm512_set1_ps(in1[r]), wv, a1);
        a2 = _mm512_fmadd_ps(_mm512_set1_ps(in2[r]), wv, a2);
        a3 = _mm512_fmadd_ps(_mm512_set1_ps(in3[r]), wv, a3);
        a4 = _mm512_fmadd_ps(_mm512_set1_ps(in4[r]), wv, a4);
        a5 = _mm512_fmadd_ps(_mm512_set1_ps(in5[r]), wv, a5);
      }
      auto ep16 = [&](ggml_bf16_t* op, __m512 acc) {
        __m512 ov = load_bf16x16_as_fp32(op);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(op), (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(scale_v, acc, ov)));
      };
      ep16(output + static_cast<size_t>(t + 0) * output_dim + i, a0);
      ep16(output + static_cast<size_t>(t + 1) * output_dim + i, a1);
      ep16(output + static_cast<size_t>(t + 2) * output_dim + i, a2);
      ep16(output + static_cast<size_t>(t + 3) * output_dim + i, a3);
      ep16(output + static_cast<size_t>(t + 4) * output_dim + i, a4);
      ep16(output + static_cast<size_t>(t + 5) * output_dim + i, a5);
    }
  }

  while (t < num_tokens) {
    const int rem = num_tokens - t;
    const float* ir = inter + static_cast<size_t>(t) * rank;
    ggml_bf16_t* orow = output + static_cast<size_t>(t) * output_dim;
    if (rem >= 4) {
      lora_fused_add_wt_panel64<4>(ir, weight, orow, rank, main_dim, output_dim, scale);
      t += 4;
    } else if (rem == 3) {
      lora_fused_add_wt_panel64<3>(ir, weight, orow, rank, main_dim, output_dim, scale);
      t += 3;
    } else if (rem == 2) {
      lora_fused_add_wt_panel64<2>(ir, weight, orow, rank, main_dim, output_dim, scale);
      t += 2;
    } else {
      lora_fused_add_wt_panel64<1>(ir, weight, orow, rank, main_dim, output_dim, scale);
      t += 1;
    }
  }
  return t;
}

static inline void lora_fused_add_wt_m_rows(const float* __restrict inter, const ggml_bf16_t* __restrict weight,
                                            ggml_bf16_t* __restrict output, int num_tokens, int rank, int output_dim,
                                            float scale) {
  const int output_tail = output_dim & 15;
  const __mmask16 output_tail_mask = output_tail ? static_cast<__mmask16>((1u << output_tail) - 1u) : 0;
  const int main_dim = output_dim - output_tail;
  const __m512 scale_v = _mm512_set1_ps(scale);

  if (main_dim > 0) {
    int t = (num_tokens >= 8)
                ? lora_fused_add_wt_8x32(inter, weight, output, num_tokens, rank, main_dim, output_dim, scale)
                : lora_fused_add_wt_m_rows_small(inter, weight, output, num_tokens, rank, main_dim, output_dim, scale);
    while (t < num_tokens) {
      const int rem = num_tokens - t;
      const float* ir = inter + static_cast<size_t>(t) * rank;
      ggml_bf16_t* orow = output + static_cast<size_t>(t) * output_dim;
      if (rem >= 4) {
        lora_fused_add_wt_panel64<4>(ir, weight, orow, rank, main_dim, output_dim, scale);
        t += 4;
      } else if (rem == 3) {
        lora_fused_add_wt_panel64<3>(ir, weight, orow, rank, main_dim, output_dim, scale);
        t += 3;
      } else if (rem == 2) {
        lora_fused_add_wt_panel64<2>(ir, weight, orow, rank, main_dim, output_dim, scale);
        t += 2;
      } else {
        lora_fused_add_wt_panel64<1>(ir, weight, orow, rank, main_dim, output_dim, scale);
        t += 1;
      }
    }
  }

  // Masked output tail (< 16) for all tokens (zero scalar fallback)
  if (output_tail_mask) {
    const int i = main_dim;
    int tt = 0;
    for (; tt + 4 <= num_tokens; tt += 4) {
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
      for (int r = 0; r < rank; r++) {
        __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(output_tail_mask, weight + static_cast<size_t>(r) * output_dim + i)), 16));
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(tt + 0) * rank + r]), wv, a0);
        a1 = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(tt + 1) * rank + r]), wv, a1);
        a2 = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(tt + 2) * rank + r]), wv, a2);
        a3 = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(tt + 3) * rank + r]), wv, a3);
      }
      for (int k = 0; k < 4; k++) {
        __m512 acc = (k == 0) ? a0 : (k == 1 ? a1 : (k == 2 ? a2 : a3));
        ggml_bf16_t* op = output + static_cast<size_t>(tt + k) * output_dim + i;
        __m512 ov = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(output_tail_mask, op)), 16));
        _mm256_mask_storeu_epi16(op, output_tail_mask, (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(scale_v, acc, ov)));
      }
    }
    for (; tt < num_tokens; tt++) {
      __m512 a0 = _mm512_setzero_ps();
      for (int r = 0; r < rank; r++) {
        __m512 wv = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(output_tail_mask, weight + static_cast<size_t>(r) * output_dim + i)), 16));
        a0 = _mm512_fmadd_ps(_mm512_set1_ps(inter[static_cast<size_t>(tt) * rank + r]), wv, a0);
      }
      ggml_bf16_t* op = output + static_cast<size_t>(tt) * output_dim + i;
      __m512 ov = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(output_tail_mask, op)), 16));
      _mm256_mask_storeu_epi16(op, output_tail_mask, (__m256i)_mm512_cvtneps_pbh(_mm512_fmadd_ps(scale_v, a0, ov)));
    }
  }
}

/**
 * @brief FP32 intermediate × BF16 weight (transposed layout) → BF16 output with scale and add
 *
 * Computes: output[t, i] += scale * sum_r(intermediate[t, r] * weight[r, i])
 */
inline void lora_fp32_bf16_fused_add_wt(const float* __restrict intermediate, const ggml_bf16_t* __restrict weight,
                                        ggml_bf16_t* __restrict output, int num_tokens, int rank, int output_dim,
                                        float scale) {
  if (num_tokens <= 0 || output_dim <= 0 || rank <= 0) return;
  lora_fused_add_wt_m_rows(intermediate, weight, output, num_tokens, rank, output_dim, scale);
#if AVX_KERNEL_TRACE_ENABLED
  char args_buf[128];
  snprintf(args_buf, sizeof(args_buf), "{\"T\":%d,\"R\":%d,\"O\":%d}", num_tokens, rank, output_dim);
#endif
}

// ============================================================================
// AVX-512 In-Register Transpose Kernels (4x4, 8x8, 16x16)
// ============================================================================

/**
 * @brief Transpose 4x4 BF16 block in-register
 */
inline void transpose_4x4_bf16(const ggml_bf16_t* src, int src_stride, ggml_bf16_t* dst, int dst_stride) {
  __m128i r0 = _mm_loadl_epi64((__m128i*)(src + 0 * src_stride));
  __m128i r1 = _mm_loadl_epi64((__m128i*)(src + 1 * src_stride));
  __m128i r2 = _mm_loadl_epi64((__m128i*)(src + 2 * src_stride));
  __m128i r3 = _mm_loadl_epi64((__m128i*)(src + 3 * src_stride));

  __m128i t0 = _mm_unpacklo_epi16(r0, r1);
  __m128i t1 = _mm_unpacklo_epi16(r2, r3);

  __m128i s0 = _mm_unpacklo_epi32(t0, t1);
  __m128i s1 = _mm_unpackhi_epi32(t0, t1);

  _mm_storel_epi64((__m128i*)(dst + 0 * dst_stride), s0);
  _mm_storel_epi64((__m128i*)(dst + 1 * dst_stride), _mm_srli_si128(s0, 8));
  _mm_storel_epi64((__m128i*)(dst + 2 * dst_stride), s1);
  _mm_storel_epi64((__m128i*)(dst + 3 * dst_stride), _mm_srli_si128(s1, 8));
}

/**
 * @brief Transpose 8x8 BF16 block in-register using SSE
 */
inline void transpose_8x8_bf16(const ggml_bf16_t* src, int src_stride, ggml_bf16_t* dst, int dst_stride) {
  __m128i r0 = _mm_loadu_si128((__m128i*)(src + 0 * src_stride));
  __m128i r1 = _mm_loadu_si128((__m128i*)(src + 1 * src_stride));
  __m128i r2 = _mm_loadu_si128((__m128i*)(src + 2 * src_stride));
  __m128i r3 = _mm_loadu_si128((__m128i*)(src + 3 * src_stride));
  __m128i r4 = _mm_loadu_si128((__m128i*)(src + 4 * src_stride));
  __m128i r5 = _mm_loadu_si128((__m128i*)(src + 5 * src_stride));
  __m128i r6 = _mm_loadu_si128((__m128i*)(src + 6 * src_stride));
  __m128i r7 = _mm_loadu_si128((__m128i*)(src + 7 * src_stride));

  // Step 1: Interleave 16-bit
  __m128i t0 = _mm_unpacklo_epi16(r0, r1);
  __m128i t1 = _mm_unpackhi_epi16(r0, r1);
  __m128i t2 = _mm_unpacklo_epi16(r2, r3);
  __m128i t3 = _mm_unpackhi_epi16(r2, r3);
  __m128i t4 = _mm_unpacklo_epi16(r4, r5);
  __m128i t5 = _mm_unpackhi_epi16(r4, r5);
  __m128i t6 = _mm_unpacklo_epi16(r6, r7);
  __m128i t7 = _mm_unpackhi_epi16(r6, r7);

  // Step 2: Interleave 32-bit
  r0 = _mm_unpacklo_epi32(t0, t2);
  r1 = _mm_unpackhi_epi32(t0, t2);
  r2 = _mm_unpacklo_epi32(t1, t3);
  r3 = _mm_unpackhi_epi32(t1, t3);
  r4 = _mm_unpacklo_epi32(t4, t6);
  r5 = _mm_unpackhi_epi32(t4, t6);
  r6 = _mm_unpacklo_epi32(t5, t7);
  r7 = _mm_unpackhi_epi32(t5, t7);

  // Step 3: Interleave 64-bit
  t0 = _mm_unpacklo_epi64(r0, r4);
  t1 = _mm_unpackhi_epi64(r0, r4);
  t2 = _mm_unpacklo_epi64(r1, r5);
  t3 = _mm_unpackhi_epi64(r1, r5);
  t4 = _mm_unpacklo_epi64(r2, r6);
  t5 = _mm_unpackhi_epi64(r2, r6);
  t6 = _mm_unpacklo_epi64(r3, r7);
  t7 = _mm_unpackhi_epi64(r3, r7);

  _mm_storeu_si128((__m128i*)(dst + 0 * dst_stride), t0);
  _mm_storeu_si128((__m128i*)(dst + 1 * dst_stride), t1);
  _mm_storeu_si128((__m128i*)(dst + 2 * dst_stride), t2);
  _mm_storeu_si128((__m128i*)(dst + 3 * dst_stride), t3);
  _mm_storeu_si128((__m128i*)(dst + 4 * dst_stride), t4);
  _mm_storeu_si128((__m128i*)(dst + 5 * dst_stride), t5);
  _mm_storeu_si128((__m128i*)(dst + 6 * dst_stride), t6);
  _mm_storeu_si128((__m128i*)(dst + 7 * dst_stride), t7);
}

/**
 * @brief Transpose 16x16 BF16 block in-register using AVX2
 */
inline void transpose_16x16_bf16(const ggml_bf16_t* src, int src_stride, ggml_bf16_t* dst, int dst_stride) {
  __m256i r0 = _mm256_loadu_si256((__m256i*)(src + 0 * src_stride));
  __m256i r1 = _mm256_loadu_si256((__m256i*)(src + 1 * src_stride));
  __m256i r2 = _mm256_loadu_si256((__m256i*)(src + 2 * src_stride));
  __m256i r3 = _mm256_loadu_si256((__m256i*)(src + 3 * src_stride));
  __m256i r4 = _mm256_loadu_si256((__m256i*)(src + 4 * src_stride));
  __m256i r5 = _mm256_loadu_si256((__m256i*)(src + 5 * src_stride));
  __m256i r6 = _mm256_loadu_si256((__m256i*)(src + 6 * src_stride));
  __m256i r7 = _mm256_loadu_si256((__m256i*)(src + 7 * src_stride));
  __m256i r8 = _mm256_loadu_si256((__m256i*)(src + 8 * src_stride));
  __m256i r9 = _mm256_loadu_si256((__m256i*)(src + 9 * src_stride));
  __m256i r10 = _mm256_loadu_si256((__m256i*)(src + 10 * src_stride));
  __m256i r11 = _mm256_loadu_si256((__m256i*)(src + 11 * src_stride));
  __m256i r12 = _mm256_loadu_si256((__m256i*)(src + 12 * src_stride));
  __m256i r13 = _mm256_loadu_si256((__m256i*)(src + 13 * src_stride));
  __m256i r14 = _mm256_loadu_si256((__m256i*)(src + 14 * src_stride));
  __m256i r15 = _mm256_loadu_si256((__m256i*)(src + 15 * src_stride));

  // Step 1: Interleave 16-bit
  __m256i t0 = _mm256_unpacklo_epi16(r0, r1);
  __m256i t1 = _mm256_unpackhi_epi16(r0, r1);
  __m256i t2 = _mm256_unpacklo_epi16(r2, r3);
  __m256i t3 = _mm256_unpackhi_epi16(r2, r3);
  __m256i t4 = _mm256_unpacklo_epi16(r4, r5);
  __m256i t5 = _mm256_unpackhi_epi16(r4, r5);
  __m256i t6 = _mm256_unpacklo_epi16(r6, r7);
  __m256i t7 = _mm256_unpackhi_epi16(r6, r7);
  __m256i t8 = _mm256_unpacklo_epi16(r8, r9);
  __m256i t9 = _mm256_unpackhi_epi16(r8, r9);
  __m256i t10 = _mm256_unpacklo_epi16(r10, r11);
  __m256i t11 = _mm256_unpackhi_epi16(r10, r11);
  __m256i t12 = _mm256_unpacklo_epi16(r12, r13);
  __m256i t13 = _mm256_unpackhi_epi16(r12, r13);
  __m256i t14 = _mm256_unpacklo_epi16(r14, r15);
  __m256i t15 = _mm256_unpackhi_epi16(r14, r15);

  // Step 2: Interleave 32-bit
  r0 = _mm256_unpacklo_epi32(t0, t2);
  r1 = _mm256_unpackhi_epi32(t0, t2);
  r2 = _mm256_unpacklo_epi32(t1, t3);
  r3 = _mm256_unpackhi_epi32(t1, t3);
  r4 = _mm256_unpacklo_epi32(t4, t6);
  r5 = _mm256_unpackhi_epi32(t4, t6);
  r6 = _mm256_unpacklo_epi32(t5, t7);
  r7 = _mm256_unpackhi_epi32(t5, t7);
  r8 = _mm256_unpacklo_epi32(t8, t10);
  r9 = _mm256_unpackhi_epi32(t8, t10);
  r10 = _mm256_unpacklo_epi32(t9, t11);
  r11 = _mm256_unpackhi_epi32(t9, t11);
  r12 = _mm256_unpacklo_epi32(t12, t14);
  r13 = _mm256_unpackhi_epi32(t12, t14);
  r14 = _mm256_unpacklo_epi32(t13, t15);
  r15 = _mm256_unpackhi_epi32(t13, t15);

  // Step 3: Interleave 64-bit
  t0 = _mm256_unpacklo_epi64(r0, r4);
  t1 = _mm256_unpackhi_epi64(r0, r4);
  t2 = _mm256_unpacklo_epi64(r1, r5);
  t3 = _mm256_unpackhi_epi64(r1, r5);
  t4 = _mm256_unpacklo_epi64(r2, r6);
  t5 = _mm256_unpackhi_epi64(r2, r6);
  t6 = _mm256_unpacklo_epi64(r3, r7);
  t7 = _mm256_unpackhi_epi64(r3, r7);
  t8 = _mm256_unpacklo_epi64(r8, r12);
  t9 = _mm256_unpackhi_epi64(r8, r12);
  t10 = _mm256_unpacklo_epi64(r9, r13);
  t11 = _mm256_unpackhi_epi64(r9, r13);
  t12 = _mm256_unpacklo_epi64(r10, r14);
  t13 = _mm256_unpackhi_epi64(r10, r14);
  t14 = _mm256_unpacklo_epi64(r11, r15);
  t15 = _mm256_unpackhi_epi64(r11, r15);

  // Step 4: Permute 128-bit lanes
  r0 = _mm256_permute2x128_si256(t0, t8, 0x20);
  r8 = _mm256_permute2x128_si256(t0, t8, 0x31);
  r1 = _mm256_permute2x128_si256(t1, t9, 0x20);
  r9 = _mm256_permute2x128_si256(t1, t9, 0x31);
  r2 = _mm256_permute2x128_si256(t2, t10, 0x20);
  r10 = _mm256_permute2x128_si256(t2, t10, 0x31);
  r3 = _mm256_permute2x128_si256(t3, t11, 0x20);
  r11 = _mm256_permute2x128_si256(t3, t11, 0x31);
  r4 = _mm256_permute2x128_si256(t4, t12, 0x20);
  r12 = _mm256_permute2x128_si256(t4, t12, 0x31);
  r5 = _mm256_permute2x128_si256(t5, t13, 0x20);
  r13 = _mm256_permute2x128_si256(t5, t13, 0x31);
  r6 = _mm256_permute2x128_si256(t6, t14, 0x20);
  r14 = _mm256_permute2x128_si256(t6, t14, 0x31);
  r7 = _mm256_permute2x128_si256(t7, t15, 0x20);
  r15 = _mm256_permute2x128_si256(t7, t15, 0x31);

  _mm256_storeu_si256((__m256i*)(dst + 0 * dst_stride), r0);
  _mm256_storeu_si256((__m256i*)(dst + 1 * dst_stride), r1);
  _mm256_storeu_si256((__m256i*)(dst + 2 * dst_stride), r2);
  _mm256_storeu_si256((__m256i*)(dst + 3 * dst_stride), r3);
  _mm256_storeu_si256((__m256i*)(dst + 4 * dst_stride), r4);
  _mm256_storeu_si256((__m256i*)(dst + 5 * dst_stride), r5);
  _mm256_storeu_si256((__m256i*)(dst + 6 * dst_stride), r6);
  _mm256_storeu_si256((__m256i*)(dst + 7 * dst_stride), r7);
  _mm256_storeu_si256((__m256i*)(dst + 8 * dst_stride), r8);
  _mm256_storeu_si256((__m256i*)(dst + 9 * dst_stride), r9);
  _mm256_storeu_si256((__m256i*)(dst + 10 * dst_stride), r10);
  _mm256_storeu_si256((__m256i*)(dst + 11 * dst_stride), r11);
  _mm256_storeu_si256((__m256i*)(dst + 12 * dst_stride), r12);
  _mm256_storeu_si256((__m256i*)(dst + 13 * dst_stride), r13);
  _mm256_storeu_si256((__m256i*)(dst + 14 * dst_stride), r14);
  _mm256_storeu_si256((__m256i*)(dst + 15 * dst_stride), r15);
}

/**
 * @brief Transpose LoRA B weight from [output_dim][rank] to [rank][output_dim]
 *
 * Uses AVX2/SSE in-register transpose kernels (16x16, 8x8, 4x4) for high performance.
 * Achieves 2-6x speedup over naive implementation.
 *
 * @param src     Source weight [output_dim][rank]
 * @param dst     Destination weight [rank][output_dim]
 * @param output_dim Output dimension
 * @param rank    LoRA rank
 */
inline void transpose_lora_weight(const ggml_bf16_t* __restrict src, ggml_bf16_t* __restrict dst, int output_dim,
                                  int rank) {
  int r = 0;

  // Process 16x16 blocks
  for (; r + 16 <= rank; r += 16) {
    int i = 0;
    for (; i + 16 <= output_dim; i += 16) {
      transpose_16x16_bf16(src + i * rank + r, rank, dst + r * output_dim + i, output_dim);
    }
    // 8x8 for remainder columns
    for (; i + 8 <= output_dim; i += 8) {
      transpose_8x8_bf16(src + i * rank + r, rank, dst + r * output_dim + i, output_dim);
      transpose_8x8_bf16(src + i * rank + r + 8, rank, dst + (r + 8) * output_dim + i, output_dim);
    }
    // 4x4 for remainder columns
    for (; i + 4 <= output_dim; i += 4) {
      transpose_4x4_bf16(src + i * rank + r, rank, dst + r * output_dim + i, output_dim);
      transpose_4x4_bf16(src + i * rank + r + 4, rank, dst + (r + 4) * output_dim + i, output_dim);
      transpose_4x4_bf16(src + i * rank + r + 8, rank, dst + (r + 8) * output_dim + i, output_dim);
      transpose_4x4_bf16(src + i * rank + r + 12, rank, dst + (r + 12) * output_dim + i, output_dim);
    }
    // Scalar remainder
    for (; i < output_dim; i++) {
      for (int rr = 0; rr < 16; rr++) {
        dst[(r + rr) * output_dim + i] = src[i * rank + (r + rr)];
      }
    }
  }

  // Process 8x8 blocks for remaining rows
  for (; r + 8 <= rank; r += 8) {
    int i = 0;
    for (; i + 8 <= output_dim; i += 8) {
      transpose_8x8_bf16(src + i * rank + r, rank, dst + r * output_dim + i, output_dim);
    }
    for (; i + 4 <= output_dim; i += 4) {
      transpose_4x4_bf16(src + i * rank + r, rank, dst + r * output_dim + i, output_dim);
      transpose_4x4_bf16(src + i * rank + r + 4, rank, dst + (r + 4) * output_dim + i, output_dim);
    }
    for (; i < output_dim; i++) {
      for (int rr = 0; rr < 8; rr++) {
        dst[(r + rr) * output_dim + i] = src[i * rank + (r + rr)];
      }
    }
  }

  // Process 4x4 blocks for remaining rows
  for (; r + 4 <= rank; r += 4) {
    int i = 0;
    for (; i + 4 <= output_dim; i += 4) {
      transpose_4x4_bf16(src + i * rank + r, rank, dst + r * output_dim + i, output_dim);
    }
    for (; i < output_dim; i++) {
      for (int rr = 0; rr < 4; rr++) {
        dst[(r + rr) * output_dim + i] = src[i * rank + (r + rr)];
      }
    }
  }

  // Scalar remainder rows
  for (; r < rank; r++) {
    for (int i = 0; i < output_dim; i++) {
      dst[r * output_dim + i] = src[i * rank + r];
    }
  }
}

/**
 * @brief Fused LoRA add with pre-transposed weight [rank, output_dim]
 *
 * Computes: output[t, i] += scale * sum_r(intermediate[t, r] * weight_t[r, i])
 */
inline void lora_fp32_bf16_fused_add_transposed(const float* __restrict intermediate,
                                                const ggml_bf16_t* __restrict weight_t, ggml_bf16_t* __restrict output,
                                                int num_tokens, int rank, int output_dim, float scale) {
  if (num_tokens <= 0 || output_dim <= 0 || rank <= 0) return;
  lora_fused_add_wt_m_rows(intermediate, weight_t, output, num_tokens, rank, output_dim, scale);
#if AVX_KERNEL_TRACE_ENABLED
  char args_buf[128];
  snprintf(args_buf, sizeof(args_buf), "{\"T\":%d,\"R\":%d,\"O\":%d}", num_tokens, rank, output_dim);
#endif
}

/**
 * @brief Optimized matmul for backward: grad @ lora_B_transposed -> result
 *
 * Computes result[t, r] = sum_h grad[t, h] * lora_B_t[r, h]
 * Delegates to the zero-spill _mm512_dpbf16_ps BF16 GEMM engine (1x8 / 2x6 / 3x6 / 4x4).
 */
inline void lora_backward_matmul_transposed(const ggml_bf16_t* __restrict grad, const ggml_bf16_t* __restrict lora_b_t,
                                            float* __restrict result, int num_tokens, int hidden, int rank) {
  if (num_tokens <= 0 || rank <= 0) return;
  if (hidden <= 0) {
    std::memset(result, 0, static_cast<size_t>(num_tokens) * rank * sizeof(float));
    return;
  }
  lora_bf16_matmul_t4r4(grad, lora_b_t, result, num_tokens, hidden, rank);
#if AVX_KERNEL_TRACE_ENABLED
  char args_buf[128];
  snprintf(args_buf, sizeof(args_buf), "{\"T\":%d,\"H\":%d,\"R\":%d}", num_tokens, hidden, rank);
#endif
}

inline void store_optimizer_gradient_bf16(ggml_bf16_t* dst, const float* src, size_t count, bool accumulate,
                                          float scale) {
  size_t i = 0;
#if (defined(__AVX512BF16__) || defined(KT_ARM_SFT))
  const __m512 scale_v = _mm512_set1_ps(scale);
  for (; i + 15 < count; i += 16) {
    __m512 value = _mm512_mul_ps(_mm512_loadu_ps(src + i), scale_v);
    if (accumulate) value = _mm512_add_ps(value, load_bf16x16_as_fp32(dst + i));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), (__m256i)_mm512_cvtneps_pbh(value));
  }
#endif
  for (; i < count; ++i) {
    float value = src[i] * scale;
    if (accumulate) value += GGML_BF16_TO_FP32(dst[i]);
    dst[i] = GGML_FP32_TO_BF16(value);
  }
}

// ============================================================================
// In-register 8x8 FP32 transpose helpers for rank-8 backward dA / dB
// ============================================================================

static inline void transpose_8x8_ps(__m256 v0, __m256 v1, __m256 v2, __m256 v3,
                                    __m256 v4, __m256 v5, __m256 v6, __m256 v7, __m256 o[8]) {
  __m256 t0 = _mm256_unpacklo_ps(v0, v1), t1 = _mm256_unpackhi_ps(v0, v1);
  __m256 t2 = _mm256_unpacklo_ps(v2, v3), t3 = _mm256_unpackhi_ps(v2, v3);
  __m256 t4 = _mm256_unpacklo_ps(v4, v5), t5 = _mm256_unpackhi_ps(v4, v5);
  __m256 t6 = _mm256_unpacklo_ps(v6, v7), t7 = _mm256_unpackhi_ps(v6, v7);
  __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
  __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
  __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
  __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
  o[0] = _mm256_permute2f128_ps(s0, s4, 0x20); o[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
  o[1] = _mm256_permute2f128_ps(s1, s5, 0x20); o[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  o[2] = _mm256_permute2f128_ps(s2, s6, 0x20); o[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
  o[3] = _mm256_permute2f128_ps(s3, s7, 0x20); o[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Convert 8 ZMMs (16 outputs per rank) -> 16 YMMs (8 ranks per output).
static inline void transpose_8x16_rank_to_out(const __m512 r[8], __m256 d[16]) {
  transpose_8x8_ps(_mm512_castps512_ps256(r[0]), _mm512_castps512_ps256(r[1]),
                   _mm512_castps512_ps256(r[2]), _mm512_castps512_ps256(r[3]),
                   _mm512_castps512_ps256(r[4]), _mm512_castps512_ps256(r[5]),
                   _mm512_castps512_ps256(r[6]), _mm512_castps512_ps256(r[7]), d);
  transpose_8x8_ps(avx512_hi256_ps(r[0]), avx512_hi256_ps(r[1]),
                   avx512_hi256_ps(r[2]), avx512_hi256_ps(r[3]),
                   avx512_hi256_ps(r[4]), avx512_hi256_ps(r[5]),
                   avx512_hi256_ps(r[6]), avx512_hi256_ps(r[7]), d + 8);
}

// Convert 16 YMMs (8 ranks per output) -> 8 ZMMs (16 outputs per rank), pure AVX-512F.
static inline void transpose_8x16_out_to_rank(const __m256 d[16], __m512 r[8]) {
  __m256 lo[8], hi[8];
  transpose_8x8_ps(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7], lo);
  transpose_8x8_ps(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15], hi);
  for (int k = 0; k < 8; k++) {
    __m512 vlo = _mm512_castps256_ps512(lo[k]);
    r[k] = _mm512_castpd_ps(_mm512_insertf64x4(_mm512_castps_pd(vlo), _mm256_castps_pd(hi[k]), 1));
  }
}

// ============================================================================
// Rank-8 LoRA backward microkernels
// ============================================================================

// du_rank8: K-blocked (KBLK=256) 4x(4+4) for T>=4 + zero-spill 3x8/2x8/1x8 + parallel reductions + masked tail
inline void lora_backward_du_rank8_matmat(const float* __restrict grad, const ggml_bf16_t* __restrict lora_b_t,
                                          float* __restrict du, int num_tokens, int output_dim) {
  if (num_tokens <= 0) return;
  if (output_dim <= 0) {
    std::memset(du, 0, static_cast<size_t>(num_tokens) * 8 * sizeof(float));
    return;
  }
  const __mmask16 tail_mask = (output_dim & 15) ? static_cast<__mmask16>((1u << (output_dim & 15)) - 1u) : 0;

  int t = 0;
  if (num_tokens >= 4) {
    constexpr int KBLK = 256;
    const int t4_end = num_tokens & ~3;
    const int k_full_end = output_dim & ~15;
    for (int kb = 0; kb < k_full_end; kb += KBLK) {
      const int kend = std::min(kb + KBLK, k_full_end);
      for (int tb = 0; tb < t4_end; tb += 4) {
        for (int rb = 0; rb < 8; rb += 4) {
          __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
          __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
          __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
          __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
          for (int n = kb; n < kend; n += 16) {
            const __m512 g0 = _mm512_loadu_ps(grad + static_cast<size_t>(tb + 0) * output_dim + n);
            const __m512 g1 = _mm512_loadu_ps(grad + static_cast<size_t>(tb + 1) * output_dim + n);
            const __m512 g2 = _mm512_loadu_ps(grad + static_cast<size_t>(tb + 2) * output_dim + n);
            const __m512 g3 = _mm512_loadu_ps(grad + static_cast<size_t>(tb + 3) * output_dim + n);
            __m512 b;
            b = load_bf16x16_as_fp32(lora_b_t + static_cast<size_t>(rb + 0) * output_dim + n);
            a00 = _mm512_fmadd_ps(g0, b, a00); a10 = _mm512_fmadd_ps(g1, b, a10);
            a20 = _mm512_fmadd_ps(g2, b, a20); a30 = _mm512_fmadd_ps(g3, b, a30);
            b = load_bf16x16_as_fp32(lora_b_t + static_cast<size_t>(rb + 1) * output_dim + n);
            a01 = _mm512_fmadd_ps(g0, b, a01); a11 = _mm512_fmadd_ps(g1, b, a11);
            a21 = _mm512_fmadd_ps(g2, b, a21); a31 = _mm512_fmadd_ps(g3, b, a31);
            b = load_bf16x16_as_fp32(lora_b_t + static_cast<size_t>(rb + 2) * output_dim + n);
            a02 = _mm512_fmadd_ps(g0, b, a02); a12 = _mm512_fmadd_ps(g1, b, a12);
            a22 = _mm512_fmadd_ps(g2, b, a22); a32 = _mm512_fmadd_ps(g3, b, a32);
            b = load_bf16x16_as_fp32(lora_b_t + static_cast<size_t>(rb + 3) * output_dim + n);
            a03 = _mm512_fmadd_ps(g0, b, a03); a13 = _mm512_fmadd_ps(g1, b, a13);
            a23 = _mm512_fmadd_ps(g2, b, a23); a33 = _mm512_fmadd_ps(g3, b, a33);
          }
          auto add4 = [&](int tt, __m512 r0, __m512 r1, __m512 r2, __m512 r3) {
            float* dp = du + static_cast<size_t>(tb + tt) * 8 + rb;
            __m128 s = reduce_add_4x512_to_128(r0, r1, r2, r3);
            if (kb == 0) _mm_storeu_ps(dp, s);
            else _mm_storeu_ps(dp, _mm_add_ps(_mm_loadu_ps(dp), s));
          };
          add4(0, a00, a01, a02, a03);
          add4(1, a10, a11, a12, a13);
          add4(2, a20, a21, a22, a23);
          add4(3, a30, a31, a32, a33);
        }
      }
    }
    t = t4_end;
    if (tail_mask) {
      const int n = k_full_end;
      for (int tb = 0; tb < t4_end; tb += 4) {
        for (int rb = 0; rb < 8; rb += 4) {
          __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
          __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
          __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
          __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
          const __m512 g0 = _mm512_maskz_loadu_ps(tail_mask, grad + static_cast<size_t>(tb + 0) * output_dim + n);
          const __m512 g1 = _mm512_maskz_loadu_ps(tail_mask, grad + static_cast<size_t>(tb + 1) * output_dim + n);
          const __m512 g2 = _mm512_maskz_loadu_ps(tail_mask, grad + static_cast<size_t>(tb + 2) * output_dim + n);
          const __m512 g3 = _mm512_maskz_loadu_ps(tail_mask, grad + static_cast<size_t>(tb + 3) * output_dim + n);
          __m512 b;
          b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_b_t + static_cast<size_t>(rb + 0) * output_dim + n)), 16));
          a00 = _mm512_fmadd_ps(g0, b, a00); a10 = _mm512_fmadd_ps(g1, b, a10); a20 = _mm512_fmadd_ps(g2, b, a20); a30 = _mm512_fmadd_ps(g3, b, a30);
          b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_b_t + static_cast<size_t>(rb + 1) * output_dim + n)), 16));
          a01 = _mm512_fmadd_ps(g0, b, a01); a11 = _mm512_fmadd_ps(g1, b, a11); a21 = _mm512_fmadd_ps(g2, b, a21); a31 = _mm512_fmadd_ps(g3, b, a31);
          b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_b_t + static_cast<size_t>(rb + 2) * output_dim + n)), 16));
          a02 = _mm512_fmadd_ps(g0, b, a02); a12 = _mm512_fmadd_ps(g1, b, a12); a22 = _mm512_fmadd_ps(g2, b, a22); a32 = _mm512_fmadd_ps(g3, b, a32);
          b = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_b_t + static_cast<size_t>(rb + 3) * output_dim + n)), 16));
          a03 = _mm512_fmadd_ps(g0, b, a03); a13 = _mm512_fmadd_ps(g1, b, a13); a23 = _mm512_fmadd_ps(g2, b, a23); a33 = _mm512_fmadd_ps(g3, b, a33);
          auto add4 = [&](int tt, __m512 r0, __m512 r1, __m512 r2, __m512 r3) {
            float* dp = du + static_cast<size_t>(tb + tt) * 8 + rb;
            __m128 s = reduce_add_4x512_to_128(r0, r1, r2, r3);
            if (k_full_end == 0) _mm_storeu_ps(dp, s);
            else _mm_storeu_ps(dp, _mm_add_ps(_mm_loadu_ps(dp), s));
          };
          add4(0, a00, a01, a02, a03);
          add4(1, a10, a11, a12, a13);
          add4(2, a20, a21, a22, a23);
          add4(3, a30, a31, a32, a33);
        }
      }
    }
  }

  auto run_mr = [&](int t_base, auto tag) __attribute__((always_inline)) {
    constexpr int MR = decltype(tag)::value;
    __m512 acc[MR][8];
    for (int tt = 0; tt < MR; tt++)
      for (int r = 0; r < 8; r++) acc[tt][r] = _mm512_setzero_ps();
    int n = 0;
    for (; n + 16 <= output_dim; n += 16) {
      __m512 g[MR];
      for (int tt = 0; tt < MR; tt++) g[tt] = _mm512_loadu_ps(grad + static_cast<size_t>(t_base + tt) * output_dim + n);
      for (int r = 0; r < 8; r++) {
        const __m512 b = load_bf16x16_as_fp32(lora_b_t + static_cast<size_t>(r) * output_dim + n);
        for (int tt = 0; tt < MR; tt++) acc[tt][r] = _mm512_fmadd_ps(g[tt], b, acc[tt][r]);
      }
    }
    if (tail_mask) {
      __m512 g[MR];
      for (int tt = 0; tt < MR; tt++)
        g[tt] = _mm512_maskz_loadu_ps(tail_mask, grad + static_cast<size_t>(t_base + tt) * output_dim + n);
      for (int r = 0; r < 8; r++) {
        const __m512 b = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_b_t + static_cast<size_t>(r) * output_dim + n)),
            16));
        for (int tt = 0; tt < MR; tt++) acc[tt][r] = _mm512_fmadd_ps(g[tt], b, acc[tt][r]);
      }
    }
    for (int tt = 0; tt < MR; tt++) {
      __m256 s = reduce_add_8x512_to_256(acc[tt][0], acc[tt][1], acc[tt][2], acc[tt][3], acc[tt][4], acc[tt][5],
                                         acc[tt][6], acc[tt][7]);
      _mm256_storeu_ps(du + static_cast<size_t>(t_base + tt) * 8, s);
    }
  };

  for (; t + 3 <= num_tokens; t += 3) run_mr(t, std::integral_constant<int, 3>{});
  if (num_tokens - t == 2) run_mr(t, std::integral_constant<int, 2>{});
  else if (num_tokens - t == 1) run_mr(t, std::integral_constant<int, 1>{});
}

template <int MR>
__attribute__((noinline)) static void lora_backward_dx_rank8_small(const float* __restrict du,
                                                                   const ggml_bf16_t* __restrict lora_a,
                                                                   float* __restrict dx, int t_base, int input_dim,
                                                                   float scale, __mmask16 tail_mask) {
  const int k_full = input_dim & ~15;
  float sd[MR][8];
  for (int tt = 0; tt < MR; tt++) {
    const float* dt = du + static_cast<size_t>(t_base + tt) * 8;
    for (int r = 0; r < 8; r++) sd[tt][r] = dt[r] * scale;
  }
  int k = 0;
  for (; k < k_full; k += 16) {
    __m512 acc[MR];
    for (int tt = 0; tt < MR; tt++) acc[tt] = _mm512_setzero_ps();
    for (int r = 0; r < 8; r++) {
      const __m512 a = load_bf16x16_as_fp32(lora_a + static_cast<size_t>(r) * input_dim + k);
      for (int tt = 0; tt < MR; tt++) acc[tt] = _mm512_fmadd_ps(_mm512_set1_ps(sd[tt][r]), a, acc[tt]);
    }
    for (int tt = 0; tt < MR; tt++) {
      float* op = dx + static_cast<size_t>(t_base + tt) * input_dim + k;
      _mm512_storeu_ps(op, _mm512_add_ps(acc[tt], _mm512_loadu_ps(op)));
    }
  }
  if (tail_mask) {
    __m512 acc[MR];
    for (int tt = 0; tt < MR; tt++) acc[tt] = _mm512_setzero_ps();
    for (int r = 0; r < 8; r++) {
      const __m512 a0 = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_a + static_cast<size_t>(r) * input_dim + k)),
          16));
      for (int tt = 0; tt < MR; tt++) acc[tt] = _mm512_fmadd_ps(_mm512_set1_ps(sd[tt][r]), a0, acc[tt]);
    }
    for (int tt = 0; tt < MR; tt++) {
      float* op = dx + static_cast<size_t>(t_base + tt) * input_dim + k;
      __m512 cur = _mm512_maskz_loadu_ps(tail_mask, op);
      _mm512_mask_storeu_ps(op, tail_mask, _mm512_add_ps(acc[tt], cur));
    }
  }
}

// dx_rank8: T_BLOCK=4 (4x16 zero-spill) + 3x16/2x16/1x16 + masked tail
inline void lora_backward_dx_rank8_matmat(const float* __restrict du, const ggml_bf16_t* __restrict lora_a,
                                          float* __restrict dx, int num_tokens, int input_dim, float scale) {
  if (num_tokens <= 0 || input_dim <= 0) return;
  const int k_full = input_dim & ~15;
  const __mmask16 tail_mask = (input_dim & 15) ? static_cast<__mmask16>((1u << (input_dim & 15)) - 1u) : 0;

  int t = 0;
  for (; t + 4 <= num_tokens; t += 4) {
    const float* d0 = du + static_cast<size_t>(t + 0) * 8;
    const float* d1 = du + static_cast<size_t>(t + 1) * 8;
    const float* d2 = du + static_cast<size_t>(t + 2) * 8;
    const float* d3 = du + static_cast<size_t>(t + 3) * 8;
    float* o0 = dx + static_cast<size_t>(t + 0) * input_dim;
    float* o1 = dx + static_cast<size_t>(t + 1) * input_dim;
    float* o2 = dx + static_cast<size_t>(t + 2) * input_dim;
    float* o3 = dx + static_cast<size_t>(t + 3) * input_dim;
    int k = 0;
    for (; k < k_full; k += 16) {
      __m512 out0 = _mm512_loadu_ps(o0 + k);
      __m512 out1 = _mm512_loadu_ps(o1 + k);
      __m512 out2 = _mm512_loadu_ps(o2 + k);
      __m512 out3 = _mm512_loadu_ps(o3 + k);
      for (int r = 0; r < 8; r++) {
        const __m512 a = load_bf16x16_as_fp32(lora_a + static_cast<size_t>(r) * input_dim + k);
        out0 = _mm512_fmadd_ps(_mm512_set1_ps(d0[r] * scale), a, out0);
        out1 = _mm512_fmadd_ps(_mm512_set1_ps(d1[r] * scale), a, out1);
        out2 = _mm512_fmadd_ps(_mm512_set1_ps(d2[r] * scale), a, out2);
        out3 = _mm512_fmadd_ps(_mm512_set1_ps(d3[r] * scale), a, out3);
      }
      _mm512_storeu_ps(o0 + k, out0);
      _mm512_storeu_ps(o1 + k, out1);
      _mm512_storeu_ps(o2 + k, out2);
      _mm512_storeu_ps(o3 + k, out3);
    }
    if (tail_mask) {
      const __m512 scale_v = _mm512_set1_ps(scale);
      __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
      for (int r = 0; r < 8; r++) {
        const __m512 a = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(tail_mask, lora_a + static_cast<size_t>(r) * input_dim + k)),
            16));
        c0 = _mm512_fmadd_ps(_mm512_set1_ps(d0[r]), a, c0);
        c1 = _mm512_fmadd_ps(_mm512_set1_ps(d1[r]), a, c1);
        c2 = _mm512_fmadd_ps(_mm512_set1_ps(d2[r]), a, c2);
        c3 = _mm512_fmadd_ps(_mm512_set1_ps(d3[r]), a, c3);
      }
      _mm512_mask_storeu_ps(o0 + k, tail_mask, _mm512_fmadd_ps(scale_v, c0, _mm512_maskz_loadu_ps(tail_mask, o0 + k)));
      _mm512_mask_storeu_ps(o1 + k, tail_mask, _mm512_fmadd_ps(scale_v, c1, _mm512_maskz_loadu_ps(tail_mask, o1 + k)));
      _mm512_mask_storeu_ps(o2 + k, tail_mask, _mm512_fmadd_ps(scale_v, c2, _mm512_maskz_loadu_ps(tail_mask, o2 + k)));
      _mm512_mask_storeu_ps(o3 + k, tail_mask, _mm512_fmadd_ps(scale_v, c3, _mm512_maskz_loadu_ps(tail_mask, o3 + k)));
    }
  }

  if (num_tokens - t == 3) lora_backward_dx_rank8_small<3>(du, lora_a, dx, t, input_dim, scale, tail_mask);
  else if (num_tokens - t == 2) lora_backward_dx_rank8_small<2>(du, lora_a, dx, t, input_dim, scale, tail_mask);
  else if (num_tokens - t == 1) lora_backward_dx_rank8_small<1>(du, lora_a, dx, t, input_dim, scale, tail_mask);
}

// Column-owned LoRA dX. Each caller owns [col_begin, col_end), so routed rows
// can be accumulated directly into token-order dX without an expert-route
// scratch tensor or atomics.
inline void lora_backward_dx_rank8_columns_indexed(
    const float* __restrict du, const ggml_bf16_t* __restrict lora_a, const int* __restrict row_indices,
    float* __restrict dx, int num_tokens, int input_dim, int col_begin, int col_end, float scale) {
  if (num_tokens <= 0 || col_begin >= col_end) return;
  const __m512 scale_v = _mm512_set1_ps(scale);
  for (int t = 0; t < num_tokens; t++) {
    float* out = dx + static_cast<size_t>(row_indices[t]) * input_dim;
    const float* dut = du + static_cast<size_t>(t) * 8;
    int k = col_begin;
    for (; k + 31 < col_end; k += 32) {
      __m512 v0 = _mm512_setzero_ps();
      __m512 v1 = _mm512_setzero_ps();
      for (int r = 0; r < 8; r++) {
        const __m512 s = _mm512_set1_ps(dut[r]);
        v0 = _mm512_fmadd_ps(s, load_bf16x16_as_fp32(lora_a + static_cast<size_t>(r) * input_dim + k), v0);
        v1 = _mm512_fmadd_ps(s, load_bf16x16_as_fp32(lora_a + static_cast<size_t>(r) * input_dim + k + 16), v1);
      }
      _mm512_storeu_ps(out + k, _mm512_fmadd_ps(scale_v, v0, _mm512_loadu_ps(out + k)));
      _mm512_storeu_ps(out + k + 16, _mm512_fmadd_ps(scale_v, v1, _mm512_loadu_ps(out + k + 16)));
    }
    for (; k < col_end; k += 16) {
      const int rem = std::min(16, col_end - k);
      const __mmask16 mask = rem == 16 ? static_cast<__mmask16>(0xffff) : static_cast<__mmask16>((1u << rem) - 1u);
      __m512 value = _mm512_setzero_ps();
      for (int r = 0; r < 8; r++) {
        const __m512 a = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, lora_a + static_cast<size_t>(r) * input_dim + k)), 16));
        value = _mm512_fmadd_ps(_mm512_set1_ps(dut[r]), a, value);
      }
      _mm512_mask_storeu_ps(out + k, mask, _mm512_fmadd_ps(scale_v, value, _mm512_maskz_loadu_ps(mask, out + k)));
    }
  }
}

// da_rank8: K_STEP=32 (16 accs + 2 x + 1 du = 19 ZMMs, 0 spills, 2x fewer du*scale broadcasts)
inline void lora_backward_da_rank8_matmat(const ggml_bf16_t* __restrict input, const int* __restrict row_indices,
                                          const float* __restrict du, float* __restrict da, int num_tokens,
                                          int input_dim, float scale, bool accumulate = true) {
  if (input_dim <= 0) return;
  int k = 0;
  for (; k + 32 <= input_dim; k += 32) {
    __m512 al[8], ah[8];
    for (int r = 0; r < 8; r++) {
      if (accumulate) {
        al[r] = _mm512_loadu_ps(da + static_cast<size_t>(r) * input_dim + k);
        ah[r] = _mm512_loadu_ps(da + static_cast<size_t>(r) * input_dim + k + 16);
      } else {
        al[r] = _mm512_setzero_ps();
        ah[r] = _mm512_setzero_ps();
      }
    }
    for (int t = 0; t < num_tokens; t++) {
      const int source_row = row_indices == nullptr ? t : row_indices[t];
      const ggml_bf16_t* xptr = input + static_cast<size_t>(source_row) * input_dim + k;
      const __m512 x0 = load_bf16x16_as_fp32(xptr);
      const __m512 x1 = load_bf16x16_as_fp32(xptr + 16);
      const float* dut = du + static_cast<size_t>(t) * 8;
      for (int r = 0; r < 8; r++) {
        const __m512 s = _mm512_set1_ps(dut[r] * scale);
        al[r] = _mm512_fmadd_ps(s, x0, al[r]);
        ah[r] = _mm512_fmadd_ps(s, x1, ah[r]);
      }
    }
    for (int r = 0; r < 8; r++) {
      _mm512_storeu_ps(da + static_cast<size_t>(r) * input_dim + k, al[r]);
      _mm512_storeu_ps(da + static_cast<size_t>(r) * input_dim + k + 16, ah[r]);
    }
  }
  for (; k < input_dim; k += 16) {
    const int width = std::min(16, input_dim - k);
    const __mmask16 mask = width == 16 ? static_cast<__mmask16>(0xffff) : static_cast<__mmask16>((1u << width) - 1u);
    __m512 acc[8];
    for (int r = 0; r < 8; r++) {
      acc[r] = accumulate ? _mm512_maskz_loadu_ps(mask, da + static_cast<size_t>(r) * input_dim + k)
                          : _mm512_setzero_ps();
    }
    for (int t = 0; t < num_tokens; t++) {
      const int source_row = row_indices == nullptr ? t : row_indices[t];
      const __m512 x = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, input + static_cast<size_t>(source_row) * input_dim + k)), 16));
      const float* dut = du + static_cast<size_t>(t) * 8;
      for (int r = 0; r < 8; r++) acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(dut[r] * scale), x, acc[r]);
    }
    for (int r = 0; r < 8; r++) _mm512_mask_storeu_ps(da + static_cast<size_t>(r) * input_dim + k, mask, acc[r]);
  }
}

// db_rank8 & db_rank8_bf16: zero-spill T_BLOCK=2 (16 accs) + in-register 8x16 transpose (zero stack lanes[8][16])
template <typename GradT>
static inline void lora_backward_db_rank8_impl(const float* __restrict u, const GradT* __restrict grad,
                                               float* __restrict db, int num_tokens, int output_dim, float scale,
                                               bool accumulate) {
  if (output_dim <= 0) return;
  constexpr bool kGradBf16 = std::is_same<GradT, ggml_bf16_t>::value;
  for (int n = 0; n < output_dim; n += 16) {
    const int width = std::min(16, output_dim - n);
    const __mmask16 mask = width == 16 ? static_cast<__mmask16>(0xffff) : static_cast<__mmask16>((1u << width) - 1u);
    __m512 a0[8], a1[8];
    if (accumulate && width == 16) {
      __m256 d[16];
      for (int i = 0; i < 16; i++) d[i] = _mm256_loadu_ps(db + static_cast<size_t>(n + i) * 8);
      transpose_8x16_out_to_rank(d, a0);
      for (int r = 0; r < 8; r++) a1[r] = _mm512_setzero_ps();
    } else {
      for (int r = 0; r < 8; r++) {
        a0[r] = _mm512_setzero_ps();
        a1[r] = _mm512_setzero_ps();
      }
    }

    if (width == 16) {
      int t = 0;
      for (; t + 2 <= num_tokens; t += 2) {
        __m512 g0, g1;
        if constexpr (kGradBf16) {
          g0 = load_bf16x16_as_fp32(grad + static_cast<size_t>(t + 0) * output_dim + n);
          g1 = load_bf16x16_as_fp32(grad + static_cast<size_t>(t + 1) * output_dim + n);
        } else {
          g0 = _mm512_loadu_ps(grad + static_cast<size_t>(t + 0) * output_dim + n);
          g1 = _mm512_loadu_ps(grad + static_cast<size_t>(t + 1) * output_dim + n);
        }
        const float* u0 = u + static_cast<size_t>(t + 0) * 8;
        const float* u1 = u + static_cast<size_t>(t + 1) * 8;
        for (int r = 0; r < 8; r++) {
          a0[r] = _mm512_fmadd_ps(_mm512_set1_ps(u0[r] * scale), g0, a0[r]);
          a1[r] = _mm512_fmadd_ps(_mm512_set1_ps(u1[r] * scale), g1, a1[r]);
        }
      }
      if (t < num_tokens) {
        __m512 g0;
        if constexpr (kGradBf16) {
          g0 = load_bf16x16_as_fp32(grad + static_cast<size_t>(t) * output_dim + n);
        } else {
          g0 = _mm512_loadu_ps(grad + static_cast<size_t>(t) * output_dim + n);
        }
        const float* u0 = u + static_cast<size_t>(t) * 8;
        for (int r = 0; r < 8; r++) a0[r] = _mm512_fmadd_ps(_mm512_set1_ps(u0[r] * scale), g0, a0[r]);
      }
      for (int r = 0; r < 8; r++) a0[r] = _mm512_add_ps(a0[r], a1[r]);
      __m256 d[16];
      transpose_8x16_rank_to_out(a0, d);
      for (int i = 0; i < 16; i++) _mm256_storeu_ps(db + static_cast<size_t>(n + i) * 8, d[i]);
    } else {
      for (int t = 0; t < num_tokens; t++) {
        __m512 g0;
        if constexpr (kGradBf16) {
          g0 = _mm512_castsi512_ps(_mm512_slli_epi32(
              _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(mask, grad + static_cast<size_t>(t) * output_dim + n)), 16));
        } else {
          g0 = _mm512_maskz_loadu_ps(mask, grad + static_cast<size_t>(t) * output_dim + n);
        }
        const float* u0 = u + static_cast<size_t>(t) * 8;
        for (int r = 0; r < 8; r++) a0[r] = _mm512_fmadd_ps(_mm512_set1_ps(u0[r] * scale), g0, a0[r]);
      }
      __m256 d[16];
      transpose_8x16_rank_to_out(a0, d);
      if (accumulate) {
        for (int i = 0; i < width; i++)
          _mm256_storeu_ps(db + static_cast<size_t>(n + i) * 8,
                           _mm256_add_ps(_mm256_loadu_ps(db + static_cast<size_t>(n + i) * 8), d[i]));
      } else {
        for (int i = 0; i < width; i++) _mm256_storeu_ps(db + static_cast<size_t>(n + i) * 8, d[i]);
      }
    }
  }
}

inline void lora_backward_db_rank8_matmat(const float* __restrict u, const float* __restrict grad,
                                          float* __restrict db, int num_tokens, int output_dim, float scale,
                                          bool accumulate = true) {
  lora_backward_db_rank8_impl<float>(u, grad, db, num_tokens, output_dim, scale, accumulate);
}

inline void lora_backward_db_rank8_matmat_bf16(const float* __restrict u, const ggml_bf16_t* __restrict grad,
                                               float* __restrict db, int num_tokens, int output_dim, float scale,
                                               bool accumulate = true) {
  lora_backward_db_rank8_impl<ggml_bf16_t>(u, grad, db, num_tokens, output_dim, scale, accumulate);
}

}  // namespace avx

#endif  // AVX_KERNELS_HPP
