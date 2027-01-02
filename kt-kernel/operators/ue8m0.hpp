// SPDX-License-Identifier: Apache-2.0
// Shared OCP UE8M0 -> FP32 scale decoding helpers for MXFP8 MoE kernels.
#ifndef CPUINFER_OPERATOR_UE8M0_H
#define CPUINFER_OPERATOR_UE8M0_H

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace kt_ue8m0 {

// Convert an OCP UE8M0 scale byte to its IEEE-754 FP32 bit pattern.
//   code == 0      -> 2^(-127), FP32 subnormal bit pattern 0x00400000
//   code in [1..255] -> 2^(code - 127), FP32 bit pattern (code << 23)
// Bits 23..30 remain 0 for code == 0, so exponent extraction round-trips bit-exactly.
static inline uint32_t ue8m0_byte_to_fp32_bits_scalar(uint8_t code) noexcept {
  const uint32_t shifted = static_cast<uint32_t>(code) << 23;
  return shifted ? shifted : 0x00400000u;
}

static inline void convert_ue8m0_to_fp32(float* __restrict dst,
                                         const uint8_t* __restrict src,
                                         size_t count) noexcept {
  size_t i = 0;

#if defined(__AVX512F__)
  // 16-wide AVX-512F path (4x unrolled = 64 elements/iter).
  // GCC folds mask_mov(code0, nz, slli(d, 23)) into merge-masked `vpslld zmm{k}, zmm, 23`.
  const __m512i code0 = _mm512_set1_epi32(0x00400000);
  for (; i + 64 <= count; i += 64) {
    const __m512i d0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    const __m512i d1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 16)));
    const __m512i d2 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 32)));
    const __m512i d3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i + 48)));
    const __mmask16 nz0 = _mm512_test_epi32_mask(d0, d0);
    const __mmask16 nz1 = _mm512_test_epi32_mask(d1, d1);
    const __mmask16 nz2 = _mm512_test_epi32_mask(d2, d2);
    const __mmask16 nz3 = _mm512_test_epi32_mask(d3, d3);
    const __m512i o0 = _mm512_mask_mov_epi32(code0, nz0, _mm512_slli_epi32(d0, 23));
    const __m512i o1 = _mm512_mask_mov_epi32(code0, nz1, _mm512_slli_epi32(d1, 23));
    const __m512i o2 = _mm512_mask_mov_epi32(code0, nz2, _mm512_slli_epi32(d2, 23));
    const __m512i o3 = _mm512_mask_mov_epi32(code0, nz3, _mm512_slli_epi32(d3, 23));
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(o0));
    _mm512_storeu_ps(dst + i + 16, _mm512_castsi512_ps(o1));
    _mm512_storeu_ps(dst + i + 32, _mm512_castsi512_ps(o2));
    _mm512_storeu_ps(dst + i + 48, _mm512_castsi512_ps(o3));
  }
  for (; i + 16 <= count; i += 16) {
    const __m512i d = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    const __mmask16 nz = _mm512_test_epi32_mask(d, d);
    const __m512i out = _mm512_mask_mov_epi32(code0, nz, _mm512_slli_epi32(d, 23));
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(out));
  }
#elif defined(__AVX2__)
  // 8-wide AVX2 path (4x unrolled = 32 elements/iter).
  // Identity: max(2 * code, 1) << 22 maps 0 -> 0x00400000 and c >= 1 -> (c << 23)
  // using 3 single-uop integer ALU ops with zero mask-register overhead.
  const __m256i one = _mm256_set1_epi32(1);
  for (; i + 32 <= count; i += 32) {
    __m256i d0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i)));
    __m256i d1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i + 8)));
    __m256i d2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i + 16)));
    __m256i d3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i + 24)));
    d0 = _mm256_add_epi32(d0, d0);
    d1 = _mm256_add_epi32(d1, d1);
    d2 = _mm256_add_epi32(d2, d2);
    d3 = _mm256_add_epi32(d3, d3);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epu32(d0, one), 22)));
    _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epu32(d1, one), 22)));
    _mm256_storeu_ps(dst + i + 16, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epu32(d2, one), 22)));
    _mm256_storeu_ps(dst + i + 24, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epu32(d3, one), 22)));
  }
  for (; i + 8 <= count; i += 8) {
    __m256i d0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i)));
    d0 = _mm256_add_epi32(d0, d0);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_max_epu32(d0, one), 22)));
  }
#endif

  for (; i < count; ++i) {
    const uint32_t bits = ue8m0_byte_to_fp32_bits_scalar(src[i]);
    std::memcpy(dst + i, &bits, sizeof(float));
  }
}

}  // namespace kt_ue8m0

#endif  // CPUINFER_OPERATOR_UE8M0_H
