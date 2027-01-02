#ifndef CPUINFER_OPERATOR_KERNEL_LA_HPP
#define CPUINFER_OPERATOR_KERNEL_LA_HPP

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

#include "../api/common.h"
#include "../mat_kernel/batch_gemm_api.hpp"
#include "llama.cpp/ggml.h"
static const size_t MAX_Nth_B = 1024, MAX_N_B = 1024, MAX_K_B = 10240;
namespace moe_kernel {
template <typename T>
T *offset_pointer(T *ptr, size_t byte_offset) {
  return reinterpret_cast<T *>(reinterpret_cast<char *>(ptr) + byte_offset);
}

inline float bf16_to_fp32(ggml_bf16_t src) {
  uint16_t src_u16 = 0;
  std::memcpy(&src_u16, &src, sizeof(src_u16));
  uint32_t packed = static_cast<uint32_t>(src_u16) << 16;
  float out = 0.0f;
  std::memcpy(&out, &packed, sizeof(out));
  return out;
}

inline float fp16_to_fp32(ggml_fp16_t src) { return ggml_fp16_to_fp32(src); }

namespace detail {

static inline void store_scale_safe(float *dst, float val) {
  if ((reinterpret_cast<uintptr_t>(dst) & (alignof(float) - 1)) == 0) {
    *dst = val;
  } else {
    std::memcpy(dst, &val, sizeof(val));
  }
}

static inline float load_scale_safe(const float *src) {
  if ((reinterpret_cast<uintptr_t>(src) & (alignof(float) - 1)) == 0) {
    return *src;
  }
  float val = 0.0f;
  std::memcpy(&val, src, sizeof(val));
  return val;
}

static inline float safe_reciprocal(float scale) {
  if (scale > 0.0f) {
    float inv = 1.0f / scale;
    if (std::isfinite(inv)) {
      return inv;
    }
  }
  return 0.0f;
}

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)

static inline float reduce_max_u16_as_bf16_fp32(__m512i vmax) {
  __m256i v256 = _mm256_max_epu16(_mm512_castsi512_si256(vmax), _mm512_extracti64x4_epi64(vmax, 1));
  __m128i v128 = _mm_max_epu16(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1));
  v128 = _mm_max_epu16(v128, _mm_srli_si128(v128, 8));
  v128 = _mm_max_epu16(v128, _mm_srli_si128(v128, 4));
  uint32_t pair = static_cast<uint32_t>(_mm_cvtsi128_si32(v128));
  uint16_t lo = static_cast<uint16_t>(pair & 0xFFFFU);
  uint16_t hi = static_cast<uint16_t>(pair >> 16);
  uint16_t max_u16 = lo > hi ? lo : hi;
  uint32_t bits = static_cast<uint32_t>(max_u16) << 16;
  float amax = 0.0f;
  std::memcpy(&amax, &bits, sizeof(amax));
  return amax;
}

static inline float bf16_row_amax_avx512(const ggml_bf16_t *src_row, int k) {
  const __m512i mask_7fff = _mm512_set1_epi16(0x7FFF);
  const __m512i max_finite = _mm512_set1_epi16(0x7F80);
  __m512i vmax = _mm512_setzero_si512();
  int j = 0;
  for (; j + 32 <= k; j += 32) {
    __m512i v = _mm512_loadu_si512(src_row + j);
    __m512i vabs = _mm512_and_si512(v, mask_7fff);
    __mmask32 valid = _mm512_cmple_epu16_mask(vabs, max_finite);
    vmax = _mm512_mask_max_epu16(vmax, valid, vmax, vabs);
  }
  if (j < k) {
    __mmask32 tm = static_cast<__mmask32>((1ULL << (k - j)) - 1ULL);
    __m512i v = _mm512_maskz_loadu_epi16(tm, src_row + j);
    __m512i vabs = _mm512_and_si512(v, mask_7fff);
    __mmask32 valid = _mm512_mask_cmple_epu16_mask(tm, vabs, max_finite);
    vmax = _mm512_mask_max_epu16(vmax, valid, vmax, vabs);
  }
  return reduce_max_u16_as_bf16_fp32(vmax);
}

static inline float fp16_row_amax_avx512(const ggml_fp16_t *src_row, int k) {
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  __m512 vmax = _mm512_setzero_ps();
  int j = 0;
  for (; j + 16 <= k; j += 16) {
    __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src_row + j));
    __m512 vf = _mm512_cvtph_ps(vh);
    __m512 vabs = _mm512_andnot_ps(sign_mask, vf);
    __mmask16 finite = _mm512_cmp_ps_mask(vf, vf, _CMP_ORD_Q);
    vmax = _mm512_mask_max_ps(vmax, finite, vmax, vabs);
  }
  if (j < k) {
    __mmask16 tm = static_cast<__mmask16>((1U << (k - j)) - 1U);
    __m256i vh = _mm256_maskz_loadu_epi16(tm, src_row + j);
    __m512 vf = _mm512_maskz_cvtph_ps(tm, vh);
    __m512 vabs = _mm512_andnot_ps(sign_mask, vf);
    __mmask16 finite = _mm512_mask_cmp_ps_mask(tm, vf, vf, _CMP_ORD_Q);
    vmax = _mm512_mask_max_ps(vmax, finite, vmax, vabs);
  }
  return _mm512_reduce_max_ps(vmax);
}

static inline float fp32_row_amax_avx512(const float *src_row, int k) {
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  __m512 vmax0 = _mm512_setzero_ps();
  __m512 vmax1 = _mm512_setzero_ps();
  int j = 0;
  for (; j + 32 <= k; j += 32) {
    __m512 vf0 = _mm512_loadu_ps(src_row + j);
    __m512 vf1 = _mm512_loadu_ps(src_row + j + 16);
    __m512 vabs0 = _mm512_andnot_ps(sign_mask, vf0);
    __m512 vabs1 = _mm512_andnot_ps(sign_mask, vf1);
    __mmask16 fin0 = _mm512_cmp_ps_mask(vf0, vf0, _CMP_ORD_Q);
    __mmask16 fin1 = _mm512_cmp_ps_mask(vf1, vf1, _CMP_ORD_Q);
    vmax0 = _mm512_mask_max_ps(vmax0, fin0, vmax0, vabs0);
    vmax1 = _mm512_mask_max_ps(vmax1, fin1, vmax1, vabs1);
  }
  for (; j + 16 <= k; j += 16) {
    __m512 vf = _mm512_loadu_ps(src_row + j);
    __m512 vabs = _mm512_andnot_ps(sign_mask, vf);
    __mmask16 fin = _mm512_cmp_ps_mask(vf, vf, _CMP_ORD_Q);
    vmax0 = _mm512_mask_max_ps(vmax0, fin, vmax0, vabs);
  }
  vmax0 = _mm512_max_ps(vmax0, vmax1);
  if (j < k) {
    __mmask16 tm = static_cast<__mmask16>((1U << (k - j)) - 1U);
    __m512 vf = _mm512_maskz_loadu_ps(tm, src_row + j);
    __m512 vabs = _mm512_andnot_ps(sign_mask, vf);
    __mmask16 fin = _mm512_mask_cmp_ps_mask(tm, vf, vf, _CMP_ORD_Q);
    vmax0 = _mm512_mask_max_ps(vmax0, fin, vmax0, vabs);
  }
  return _mm512_reduce_max_ps(vmax0);
}

static inline __m512i quantize_fp32_16_to_i32_avx512(__m512 vf, __m512 vinv_scale) {
  return _mm512_cvtps_epi32(_mm512_mul_ps(vf, vinv_scale));
}

static inline __m128i quantize_fp32_16_to_i8_avx512(__m512 vf, __m512 vinv_scale) {
  return _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(vf, vinv_scale)));
}

static inline void quantize_bf16_row_with_inv_avx512(const ggml_bf16_t *src_row, int8_t *dst_row, int k,
                                                     __m512 vinv) {
  int j = 0;
  for (; j + 32 <= k; j += 32) {
    __m512i v32 = _mm512_loadu_si512(src_row + j);
    __m512 vf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v32)), 16));
    __m512 vf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v32, 1)), 16));
    __m128i q0 = quantize_fp32_16_to_i8_avx512(vf0, vinv);
    __m128i q1 = quantize_fp32_16_to_i8_avx512(vf1, vinv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j), q0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j + 16), q1);
  }
  for (; j + 16 <= k; j += 16) {
    __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src_row + j));
    __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
    __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j), q);
  }
  if (j < k) {
    __mmask16 tm = static_cast<__mmask16>((1U << (k - j)) - 1U);
    __m256i v16 = _mm256_maskz_loadu_epi16(tm, src_row + j);
    __m512 vf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
    __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
    _mm_mask_storeu_epi8(dst_row + j, tm, q);
  }
}

static inline void quantize_bf16_row_avx512(const ggml_bf16_t *src_row, int8_t *dst_row, int k, float *scale_out) {
  const float amax = bf16_row_amax_avx512(src_row, k);
  const float scale = amax / 127.0f;
  store_scale_safe(scale_out, scale);
  quantize_bf16_row_with_inv_avx512(src_row, dst_row, k, _mm512_set1_ps(safe_reciprocal(scale)));
}

static inline void quantize_fp16_row_avx512(const ggml_fp16_t *src_row, int8_t *dst_row, int k, float *scale_out) {
  const float amax = fp16_row_amax_avx512(src_row, k);
  const float scale = amax / 127.0f;
  store_scale_safe(scale_out, scale);
  const __m512 vinv = _mm512_set1_ps(safe_reciprocal(scale));
  int j = 0;
  for (; j + 32 <= k; j += 32) {
    __m512i v32 = _mm512_loadu_si512(src_row + j);
    __m512 vf0 = _mm512_cvtph_ps(_mm512_castsi512_si256(v32));
    __m512 vf1 = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(v32, 1));
    __m128i q0 = quantize_fp32_16_to_i8_avx512(vf0, vinv);
    __m128i q1 = quantize_fp32_16_to_i8_avx512(vf1, vinv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j), q0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j + 16), q1);
  }
  for (; j + 16 <= k; j += 16) {
    __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src_row + j));
    __m512 vf = _mm512_cvtph_ps(vh);
    __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j), q);
  }
  if (j < k) {
    __mmask16 tm = static_cast<__mmask16>((1U << (k - j)) - 1U);
    __m256i vh = _mm256_maskz_loadu_epi16(tm, src_row + j);
    __m512 vf = _mm512_cvtph_ps(vh);
    __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
    _mm_mask_storeu_epi8(dst_row + j, tm, q);
  }
}

static inline void quantize_fp32_row_with_inv_avx512(const float *src_row, int8_t *dst_row, int k, __m512 vinv) {
  int j = 0;
  for (; j + 32 <= k; j += 32) {
    __m512 vf0 = _mm512_loadu_ps(src_row + j);
    __m512 vf1 = _mm512_loadu_ps(src_row + j + 16);
    __m128i q0 = quantize_fp32_16_to_i8_avx512(vf0, vinv);
    __m128i q1 = quantize_fp32_16_to_i8_avx512(vf1, vinv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j), q0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j + 16), q1);
  }
  for (; j + 16 <= k; j += 16) {
    __m512 vf = _mm512_loadu_ps(src_row + j);
    __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_row + j), q);
  }
  if (j < k) {
    __mmask16 tm = static_cast<__mmask16>((1U << (k - j)) - 1U);
    __m512 vf = _mm512_maskz_loadu_ps(tm, src_row + j);
    __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
    _mm_mask_storeu_epi8(dst_row + j, tm, q);
  }
}

static inline void quantize_fp32_row_avx512(const float *src_row, int8_t *dst_row, int k, float *scale_out) {
  const float amax = fp32_row_amax_avx512(src_row, k);
  const float scale = amax / 127.0f;
  store_scale_safe(scale_out, scale);
  quantize_fp32_row_with_inv_avx512(src_row, dst_row, k, _mm512_set1_ps(safe_reciprocal(scale)));
}

static inline __m128i pack_int4_16_from_i32_avx512(__m512i q0, __m512i q1) {
  const __m512i mask_0f = _mm512_set1_epi32(0x0F);
  __m512i hi = _mm512_slli_epi32(_mm512_and_si512(q0, mask_0f), 4);
  __m512i lo = _mm512_and_si512(q1, mask_0f);
  return _mm512_cvtusepi32_epi8(_mm512_or_si512(hi, lo));
}

static inline void quantize_int4_fp32_row_avx512(const float *src_row, int8_t *dst_row_base, int k, int pack_size_n,
                                                 int pack_size_k, float *scale_out) {
  const float amax = fp32_row_amax_avx512(src_row, k);
  const float scale = amax / 112.0f;
  store_scale_safe(scale_out, scale);
  const float scale_16 = scale * 16.0f;
  const float inv_16 = safe_reciprocal(scale_16);
  const __m512 vinv = _mm512_set1_ps(inv_16);
  const size_t tile_stride = static_cast<size_t>(pack_size_n) * static_cast<size_t>(pack_size_k);
  const int k_pair = pack_size_k * 2;
  int k_start = 0;
  for (; k_start + k_pair <= k; k_start += k_pair) {
    __m512 f0_lo = _mm512_loadu_ps(src_row + k_start);
    __m512 f0_hi = _mm512_loadu_ps(src_row + k_start + 16);
    __m512 f1_lo = _mm512_loadu_ps(src_row + k_start + pack_size_k);
    __m512 f1_hi = _mm512_loadu_ps(src_row + k_start + pack_size_k + 16);
    __m512i q0_lo = quantize_fp32_16_to_i32_avx512(f0_lo, vinv);
    __m512i q0_hi = quantize_fp32_16_to_i32_avx512(f0_hi, vinv);
    __m512i q1_lo = quantize_fp32_16_to_i32_avx512(f1_lo, vinv);
    __m512i q1_hi = quantize_fp32_16_to_i32_avx512(f1_hi, vinv);
    __m128i pk_lo = pack_int4_16_from_i32_avx512(q0_lo, q1_lo);
    __m128i pk_hi = pack_int4_16_from_i32_avx512(q0_hi, q1_hi);
    int8_t *dst_block = dst_row_base + static_cast<size_t>(k_start / k_pair) * tile_stride;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_block), pk_lo);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_block + 16), pk_hi);
  }
  if (k_start < k) {
    for (int j = 0; j < pack_size_k && k_start + j < k; j++) {
      float f0 = src_row[k_start + j];
      float f1 = (k_start + j + pack_size_k < k) ? src_row[k_start + j + pack_size_k] : 0.0f;
      int8_t b0 = static_cast<int8_t>(std::nearbyintf(f0 * inv_16) * 16.0f);
      int8_t b1 = static_cast<int8_t>(std::nearbyintf(f1 * inv_16) * 16.0f);
      dst_row_base[static_cast<size_t>(k_start / k_pair) * tile_stride + j] =
          static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
    }
  }
}

static inline void quantize_int4_bf16_row_avx512(const ggml_bf16_t *src_row, int8_t *dst_row_base, int k, int pack_size_n,
                                                 int pack_size_k, float *scale_out) {
  const float amax = bf16_row_amax_avx512(src_row, k);
  const float scale = amax / 112.0f;
  store_scale_safe(scale_out, scale);
  const float scale_16 = scale * 16.0f;
  const float inv_16 = safe_reciprocal(scale_16);
  const __m512 vinv = _mm512_set1_ps(inv_16);
  const size_t tile_stride = static_cast<size_t>(pack_size_n) * static_cast<size_t>(pack_size_k);
  const int k_pair = pack_size_k * 2;
  int k_start = 0;
  for (; k_start + k_pair <= k; k_start += k_pair) {
    __m512i v0_32 = _mm512_loadu_si512(src_row + k_start);
    __m512i v1_32 = _mm512_loadu_si512(src_row + k_start + pack_size_k);
    __m512 f0_lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v0_32)), 16));
    __m512 f0_hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v0_32, 1)), 16));
    __m512 f1_lo = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(v1_32)), 16));
    __m512 f1_hi = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(v1_32, 1)), 16));
    __m512i q0_lo = quantize_fp32_16_to_i32_avx512(f0_lo, vinv);
    __m512i q0_hi = quantize_fp32_16_to_i32_avx512(f0_hi, vinv);
    __m512i q1_lo = quantize_fp32_16_to_i32_avx512(f1_lo, vinv);
    __m512i q1_hi = quantize_fp32_16_to_i32_avx512(f1_hi, vinv);
    __m128i pk_lo = pack_int4_16_from_i32_avx512(q0_lo, q1_lo);
    __m128i pk_hi = pack_int4_16_from_i32_avx512(q0_hi, q1_hi);
    int8_t *dst_block = dst_row_base + static_cast<size_t>(k_start / k_pair) * tile_stride;
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_block), pk_lo);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(dst_block + 16), pk_hi);
  }
  if (k_start < k) {
    for (int j = 0; j < pack_size_k && k_start + j < k; j++) {
      float f0 = bf16_to_fp32(src_row[k_start + j]);
      float f1 = (k_start + j + pack_size_k < k) ? bf16_to_fp32(src_row[k_start + j + pack_size_k]) : 0.0f;
      int8_t b0 = static_cast<int8_t>(std::nearbyintf(f0 * inv_16) * 16.0f);
      int8_t b1 = static_cast<int8_t>(std::nearbyintf(f1 * inv_16) * 16.0f);
      dst_row_base[static_cast<size_t>(k_start / k_pair) * tile_stride + j] =
          static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
    }
  }
}

static inline void dequantize_i8_row_avx512(const int8_t *src_row, float scale, float *dst_row, int k) {
  const __m512 vscale = _mm512_set1_ps(scale);
  int j = 0;
  for (; j + 32 <= k; j += 32) {
    __m512 vf0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j))));
    __m512 vf1 =
        _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j + 16))));
    _mm512_storeu_ps(dst_row + j, _mm512_mul_ps(vf0, vscale));
    _mm512_storeu_ps(dst_row + j + 16, _mm512_mul_ps(vf1, vscale));
  }
  for (; j + 16 <= k; j += 16) {
    __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j))));
    _mm512_storeu_ps(dst_row + j, _mm512_mul_ps(vf, vscale));
  }
  if (j < k) {
    __mmask16 tm = static_cast<__mmask16>((1U << (k - j)) - 1U);
    __m128i vi = _mm_maskz_loadu_epi8(tm, src_row + j);
    __m512 vf = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(vi));
    _mm512_mask_storeu_ps(dst_row + j, tm, _mm512_mul_ps(vf, vscale));
  }
}

static inline void transpose_16x16_bytes(const __m128i r[16], __m128i c[16]) {
  __m128i t0 = _mm_unpacklo_epi8(r[0], r[1]);
  __m128i t1 = _mm_unpackhi_epi8(r[0], r[1]);
  __m128i t2 = _mm_unpacklo_epi8(r[2], r[3]);
  __m128i t3 = _mm_unpackhi_epi8(r[2], r[3]);
  __m128i t4 = _mm_unpacklo_epi8(r[4], r[5]);
  __m128i t5 = _mm_unpackhi_epi8(r[4], r[5]);
  __m128i t6 = _mm_unpacklo_epi8(r[6], r[7]);
  __m128i t7 = _mm_unpackhi_epi8(r[6], r[7]);
  __m128i t8 = _mm_unpacklo_epi8(r[8], r[9]);
  __m128i t9 = _mm_unpackhi_epi8(r[8], r[9]);
  __m128i t10 = _mm_unpacklo_epi8(r[10], r[11]);
  __m128i t11 = _mm_unpackhi_epi8(r[10], r[11]);
  __m128i t12 = _mm_unpacklo_epi8(r[12], r[13]);
  __m128i t13 = _mm_unpackhi_epi8(r[12], r[13]);
  __m128i t14 = _mm_unpacklo_epi8(r[14], r[15]);
  __m128i t15 = _mm_unpackhi_epi8(r[14], r[15]);

  __m128i u0 = _mm_unpacklo_epi16(t0, t2);
  __m128i u1 = _mm_unpackhi_epi16(t0, t2);
  __m128i u2 = _mm_unpacklo_epi16(t1, t3);
  __m128i u3 = _mm_unpackhi_epi16(t1, t3);
  __m128i u4 = _mm_unpacklo_epi16(t4, t6);
  __m128i u5 = _mm_unpackhi_epi16(t4, t6);
  __m128i u6 = _mm_unpacklo_epi16(t5, t7);
  __m128i u7 = _mm_unpackhi_epi16(t5, t7);
  __m128i u8 = _mm_unpacklo_epi16(t8, t10);
  __m128i u9 = _mm_unpackhi_epi16(t8, t10);
  __m128i u10 = _mm_unpacklo_epi16(t9, t11);
  __m128i u11 = _mm_unpackhi_epi16(t9, t11);
  __m128i u12 = _mm_unpacklo_epi16(t12, t14);
  __m128i u13 = _mm_unpackhi_epi16(t12, t14);
  __m128i u14 = _mm_unpacklo_epi16(t13, t15);
  __m128i u15 = _mm_unpackhi_epi16(t13, t15);

  __m128i v0 = _mm_unpacklo_epi32(u0, u4);
  __m128i v1 = _mm_unpackhi_epi32(u0, u4);
  __m128i v2 = _mm_unpacklo_epi32(u1, u5);
  __m128i v3 = _mm_unpackhi_epi32(u1, u5);
  __m128i v4 = _mm_unpacklo_epi32(u2, u6);
  __m128i v5 = _mm_unpackhi_epi32(u2, u6);
  __m128i v6 = _mm_unpacklo_epi32(u3, u7);
  __m128i v7 = _mm_unpackhi_epi32(u3, u7);
  __m128i v8 = _mm_unpacklo_epi32(u8, u12);
  __m128i v9 = _mm_unpackhi_epi32(u8, u12);
  __m128i v10 = _mm_unpacklo_epi32(u9, u13);
  __m128i v11 = _mm_unpackhi_epi32(u9, u13);
  __m128i v12 = _mm_unpacklo_epi32(u10, u14);
  __m128i v13 = _mm_unpackhi_epi32(u10, u14);
  __m128i v14 = _mm_unpacklo_epi32(u11, u15);
  __m128i v15 = _mm_unpackhi_epi32(u11, u15);

  c[0] = _mm_unpacklo_epi64(v0, v8);
  c[1] = _mm_unpackhi_epi64(v0, v8);
  c[2] = _mm_unpacklo_epi64(v1, v9);
  c[3] = _mm_unpackhi_epi64(v1, v9);
  c[4] = _mm_unpacklo_epi64(v2, v10);
  c[5] = _mm_unpackhi_epi64(v2, v10);
  c[6] = _mm_unpacklo_epi64(v3, v11);
  c[7] = _mm_unpackhi_epi64(v3, v11);
  c[8] = _mm_unpacklo_epi64(v4, v12);
  c[9] = _mm_unpackhi_epi64(v4, v12);
  c[10] = _mm_unpacklo_epi64(v5, v13);
  c[11] = _mm_unpackhi_epi64(v5, v13);
  c[12] = _mm_unpacklo_epi64(v6, v14);
  c[13] = _mm_unpackhi_epi64(v6, v14);
  c[14] = _mm_unpacklo_epi64(v7, v15);
  c[15] = _mm_unpackhi_epi64(v7, v15);
}

static inline void transpose_16x16_bytes_store(const __m128i r[16], int8_t *b_base, int col, int j0, int k) {
  __m128i c[16];
  transpose_16x16_bytes(r, c);
  for (int m = 0; m < 16; m++) {
    _mm_storeu_si128(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + m) * k + j0), c[m]);
  }
}

static inline void quantize_fp32_row_major_block_avx512(const float *src, int ld, int8_t *b_base, float *d_base,
                                                        int col, int k) {
  const __m512 sign_mask = _mm512_set1_ps(-0.0f);
  __m512 vmax0 = _mm512_setzero_ps();
  __m512 vmax1 = _mm512_setzero_ps();
  int j = 0;
  for (; j + 2 <= k; j += 2) {
    __m512 vf0 = _mm512_loadu_ps(src + static_cast<size_t>(j) * ld + col);
    __m512 vf1 = _mm512_loadu_ps(src + static_cast<size_t>(j + 1) * ld + col);
    __m512 vabs0 = _mm512_andnot_ps(sign_mask, vf0);
    __m512 vabs1 = _mm512_andnot_ps(sign_mask, vf1);
    __mmask16 fin0 = _mm512_cmp_ps_mask(vf0, vf0, _CMP_ORD_Q);
    __mmask16 fin1 = _mm512_cmp_ps_mask(vf1, vf1, _CMP_ORD_Q);
    vmax0 = _mm512_mask_max_ps(vmax0, fin0, vmax0, vabs0);
    vmax1 = _mm512_mask_max_ps(vmax1, fin1, vmax1, vabs1);
  }
  if (j < k) {
    __m512 vf = _mm512_loadu_ps(src + static_cast<size_t>(j) * ld + col);
    __m512 vabs = _mm512_andnot_ps(sign_mask, vf);
    __mmask16 fin = _mm512_cmp_ps_mask(vf, vf, _CMP_ORD_Q);
    vmax0 = _mm512_mask_max_ps(vmax0, fin, vmax0, vabs);
  }
  __m512 vmax = _mm512_max_ps(vmax0, vmax1);
  const __m512 v127 = _mm512_set1_ps(127.0f);
  const __m512 v1 = _mm512_set1_ps(1.0f);
  const __m512 vinf = _mm512_set1_ps(INFINITY);
  __m512 vscale = _mm512_div_ps(vmax, v127);
  _mm512_storeu_ps(d_base + col, vscale);
  __mmask16 pos_mask = _mm512_cmp_ps_mask(vscale, _mm512_setzero_ps(), _CMP_GT_OQ);
  __m512 vinv = _mm512_maskz_div_ps(pos_mask, v1, vscale);
  __mmask16 fin_mask = _mm512_cmp_ps_mask(vinv, vinf, _CMP_LT_OQ);
  vinv = _mm512_maskz_mov_ps(fin_mask, vinv);

  int j0 = 0;
  for (; j0 + 16 <= k; j0 += 16) {
    __m128i rows[16];
    for (int r = 0; r < 16; r++) {
      __m512 vf = _mm512_loadu_ps(src + static_cast<size_t>(j0 + r) * ld + col);
      rows[r] = quantize_fp32_16_to_i8_avx512(vf, vinv);
    }
    transpose_16x16_bytes_store(rows, b_base, col, j0, k);
  }
  if (j0 < k) {
    const int rem = k - j0;
    alignas(64) int8_t tail_buf[16][16];
    for (int r = 0; r < rem; r++) {
      __m512 vf = _mm512_loadu_ps(src + static_cast<size_t>(j0 + r) * ld + col);
      __m128i q = quantize_fp32_16_to_i8_avx512(vf, vinv);
      _mm_store_si128(reinterpret_cast<__m128i *>(tail_buf[r]), q);
    }
    for (int r = rem; r < 16; r++) {
      std::memset(tail_buf[r], 0, 16);
    }
    __m128i rows[16], cols[16];
    for (int r = 0; r < 16; r++) {
      rows[r] = _mm_load_si128(reinterpret_cast<const __m128i *>(tail_buf[r]));
    }
    transpose_16x16_bytes(rows, cols);
    for (int m = 0; m < 16; m++) {
      std::memcpy(b_base + static_cast<size_t>(col + m) * k + j0, &cols[m], static_cast<size_t>(rem));
    }
  }
}

template <typename BCPtrT>
static inline void apply_scale_2d_avx512(float *__restrict__ c, int ldc, const float *__restrict__ scale_a,
                                         const float *__restrict__ scale_b, BCPtrT bc, int m_start, int m_end,
                                         int n_start, int n_end, bool if_row_major, long long c_row_idx_offset,
                                         long long c_col_idx_offset) {
  if (m_start >= m_end || n_start >= n_end) {
    return;
  }
  const size_t stride = static_cast<size_t>(ldc);
  if (if_row_major) {
    const int n_len = n_end - n_start;
    const float *__restrict__ sb_base = scale_b + n_start;
    for (int r = m_start; r < m_end; r++) {
      const __m512 va = _mm512_set1_ps(load_scale_safe(scale_a + r));
      const size_t row0 = static_cast<size_t>(static_cast<long long>(r) + c_row_idx_offset) * stride +
                          static_cast<size_t>(static_cast<long long>(n_start) + c_col_idx_offset);
      float *__restrict__ c0 = c + row0;
      const int32_t *__restrict__ b0 = bc + row0;
      int j = 0;
      for (; j + 64 <= n_len; j += 64) {
        __m512 s0 = _mm512_mul_ps(va, _mm512_loadu_ps(sb_base + j));
        __m512 s1 = _mm512_mul_ps(va, _mm512_loadu_ps(sb_base + j + 16));
        __m512 s2 = _mm512_mul_ps(va, _mm512_loadu_ps(sb_base + j + 32));
        __m512 s3 = _mm512_mul_ps(va, _mm512_loadu_ps(sb_base + j + 48));
        _mm512_storeu_ps(c0 + j, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + j)), s0));
        _mm512_storeu_ps(c0 + j + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + j + 16)), s1));
        _mm512_storeu_ps(c0 + j + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + j + 32)), s2));
        _mm512_storeu_ps(c0 + j + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + j + 48)), s3));
      }
      for (; j + 16 <= n_len; j += 16) {
        __m512 s0 = _mm512_mul_ps(va, _mm512_loadu_ps(sb_base + j));
        _mm512_storeu_ps(c0 + j, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + j)), s0));
      }
      if (j < n_len) {
        __mmask16 tm = static_cast<__mmask16>((1U << (n_len - j)) - 1U);
        __m512 s0 = _mm512_mul_ps(va, _mm512_maskz_loadu_ps(tm, sb_base + j));
        _mm512_mask_storeu_ps(
            c0 + j, tm, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(tm, b0 + j)), s0));
      }
    }
  } else {
    const int m_len = m_end - m_start;
    const float *__restrict__ sa_base = scale_a + m_start;
    for (int col = n_start; col < n_end; col++) {
      const __m512 vb = _mm512_set1_ps(load_scale_safe(scale_b + col));
      const size_t col0 = static_cast<size_t>(static_cast<long long>(col) + c_col_idx_offset) * stride +
                          static_cast<size_t>(static_cast<long long>(m_start) + c_row_idx_offset);
      float *__restrict__ c0 = c + col0;
      const int32_t *__restrict__ b0 = bc + col0;
      int r = 0;
      for (; r + 64 <= m_len; r += 64) {
        __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(sa_base + r), vb);
        __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(sa_base + r + 16), vb);
        __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(sa_base + r + 32), vb);
        __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(sa_base + r + 48), vb);
        _mm512_storeu_ps(c0 + r, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + r)), s0));
        _mm512_storeu_ps(c0 + r + 16, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + r + 16)), s1));
        _mm512_storeu_ps(c0 + r + 32, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + r + 32)), s2));
        _mm512_storeu_ps(c0 + r + 48, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + r + 48)), s3));
      }
      for (; r + 16 <= m_len; r += 16) {
        __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(sa_base + r), vb);
        _mm512_storeu_ps(c0 + r, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_loadu_si512(b0 + r)), s0));
      }
      if (r < m_len) {
        __mmask16 tm = static_cast<__mmask16>((1U << (m_len - r)) - 1U);
        __m512 s0 = _mm512_mul_ps(_mm512_maskz_loadu_ps(tm, sa_base + r), vb);
        _mm512_mask_storeu_ps(
            c0 + r, tm, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(tm, b0 + r)), s0));
      }
    }
  }
}

#elif defined(__AVX2__) && defined(__FMA__)

static inline __m128i pack_i32_to_i8_avx2(__m256i v) {
  __m256i v16 = _mm256_packs_epi32(v, v);
  __m256i v16_perm = _mm256_permute4x64_epi64(v16, 0xD8);
  return _mm_packs_epi16(_mm256_castsi256_si128(v16_perm), _mm256_castsi256_si128(v16_perm));
}

static inline __m128i quantize_fp32_8_to_i8_avx2(__m256 vf, __m256 vinv) {
  return pack_i32_to_i8_avx2(_mm256_cvtps_epi32(_mm256_mul_ps(vf, vinv)));
}

static inline __m256i pack_int4_32_avx2(__m128i b0_0, __m128i b0_1, __m128i b0_2, __m128i b0_3, __m128i b1_0,
                                        __m128i b1_1, __m128i b1_2, __m128i b1_3) {
  const __m256i mask_0f = _mm256_set1_epi8(0x0F);
  __m256i b0 = _mm256_set_m128i(_mm_unpacklo_epi64(b0_2, b0_3), _mm_unpacklo_epi64(b0_0, b0_1));
  __m256i b1 = _mm256_set_m128i(_mm_unpacklo_epi64(b1_2, b1_3), _mm_unpacklo_epi64(b1_0, b1_1));
  return _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(b0, mask_0f), 4), _mm256_and_si256(b1, mask_0f));
}

static inline uint16_t u16_row_amax_bits_avx2(const uint16_t *src_row, int k, int nan_threshold) {
  const __m256i mask_abs = _mm256_set1_epi32(0x7FFF);
  const __m256i v_thr = _mm256_set1_epi32(nan_threshold);
  __m256i vmax0 = _mm256_setzero_si256();
  __m256i vmax1 = _mm256_setzero_si256();
  int j = 0;
  for (; j + 16 <= k; j += 16) {
    __m256i a0 = _mm256_and_si256(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j))), mask_abs);
    __m256i a1 = _mm256_and_si256(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j + 8))), mask_abs);
    __m256i ok0 = _mm256_cmpgt_epi32(v_thr, a0);
    __m256i ok1 = _mm256_cmpgt_epi32(v_thr, a1);
    vmax0 = _mm256_blendv_epi8(vmax0, _mm256_max_epi32(vmax0, a0), ok0);
    vmax1 = _mm256_blendv_epi8(vmax1, _mm256_max_epi32(vmax1, a1), ok1);
  }
  for (; j + 8 <= k; j += 8) {
    __m256i a0 = _mm256_and_si256(
        _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j))), mask_abs);
    __m256i ok0 = _mm256_cmpgt_epi32(v_thr, a0);
    vmax0 = _mm256_blendv_epi8(vmax0, _mm256_max_epi32(vmax0, a0), ok0);
  }
  __m256i vmax = _mm256_max_epi32(vmax0, vmax1);
  __m128i m = _mm_max_epi32(_mm256_castsi256_si128(vmax), _mm256_extracti128_si256(vmax, 1));
  m = _mm_max_epi32(m, _mm_srli_si128(m, 8));
  m = _mm_max_epi32(m, _mm_srli_si128(m, 4));
  uint16_t max_u16 = static_cast<uint16_t>(_mm_cvtsi128_si32(m));
  for (; j < k; j++) {
    uint16_t v = static_cast<uint16_t>(src_row[j] & 0x7FFFU);
    if (v < nan_threshold && v > max_u16) {
      max_u16 = v;
    }
  }
  return max_u16;
}

static inline float bf16_row_amax_avx2(const ggml_bf16_t *src_row, int k) {
  uint16_t max_u16 = u16_row_amax_bits_avx2(reinterpret_cast<const uint16_t *>(src_row), k, 0x7F81);
  uint32_t bits = static_cast<uint32_t>(max_u16) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

static inline float fp16_row_amax_avx2(const ggml_fp16_t *src_row, int k) {
  uint16_t max_u16 = u16_row_amax_bits_avx2(reinterpret_cast<const uint16_t *>(src_row), k, 0x7C01);
  return fp16_to_fp32(max_u16);
}

static inline float fp32_row_amax_avx2(const float *src_row, int k) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  __m256 vmax0 = _mm256_setzero_ps();
  __m256 vmax1 = _mm256_setzero_ps();
  int j = 0;
  for (; j + 16 <= k; j += 16) {
    __m256 vf0 = _mm256_loadu_ps(src_row + j);
    __m256 vf1 = _mm256_loadu_ps(src_row + j + 8);
    __m256 fin0 = _mm256_cmp_ps(vf0, vf0, _CMP_ORD_Q);
    __m256 fin1 = _mm256_cmp_ps(vf1, vf1, _CMP_ORD_Q);
    vmax0 = _mm256_blendv_ps(vmax0, _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, vf0)), fin0);
    vmax1 = _mm256_blendv_ps(vmax1, _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, vf1)), fin1);
  }
  for (; j + 8 <= k; j += 8) {
    __m256 vf = _mm256_loadu_ps(src_row + j);
    __m256 fin = _mm256_cmp_ps(vf, vf, _CMP_ORD_Q);
    vmax0 = _mm256_blendv_ps(vmax0, _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, vf)), fin);
  }
  vmax0 = _mm256_max_ps(vmax0, vmax1);
  __m128 lo = _mm256_castps256_ps128(vmax0);
  __m128 hi = _mm256_extractf128_ps(vmax0, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_movehl_ps(m, m));
  m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
  float amax = _mm_cvtss_f32(m);
  for (; j < k; j++) {
    float f = std::fabs(src_row[j]);
    if (f > amax) {
      amax = f;
    }
  }
  return amax;
}

static inline void quantize_bf16_row_with_inv_avx2(const ggml_bf16_t *src_row, int8_t *dst_row, int k, float inv) {
  const __m256 vinv = _mm256_set1_ps(inv);
  int j = 0;
  for (; j + 16 <= k; j += 16) {
    __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j));
    __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j + 8));
    __m256 vf0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
    __m256 vf1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j), quantize_fp32_8_to_i8_avx2(vf0, vinv));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j + 8), quantize_fp32_8_to_i8_avx2(vf1, vinv));
  }
  for (; j + 8 <= k; j += 8) {
    __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j));
    __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j), quantize_fp32_8_to_i8_avx2(vf, vinv));
  }
  for (; j < k; j++) {
    dst_row[j] = static_cast<int8_t>(std::nearbyintf(bf16_to_fp32(src_row[j]) * inv));
  }
}

static inline void quantize_bf16_row_avx2(const ggml_bf16_t *src_row, int8_t *dst_row, int k, float *scale_out) {
  const float amax = bf16_row_amax_avx2(src_row, k);
  const float scale = amax / 127.0f;
  store_scale_safe(scale_out, scale);
  quantize_bf16_row_with_inv_avx2(src_row, dst_row, k, safe_reciprocal(scale));
}

static inline void quantize_fp16_row_avx2(const ggml_fp16_t *src_row, int8_t *dst_row, int k, float *scale_out) {
  const float amax = fp16_row_amax_avx2(src_row, k);
  const float scale = amax / 127.0f;
  store_scale_safe(scale_out, scale);
  const float inv = safe_reciprocal(scale);
#if defined(__F16C__)
  const __m256 vinv = _mm256_set1_ps(inv);
  int j = 0;
  for (; j + 16 <= k; j += 16) {
    __m128i h0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j));
    __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j + 8));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j), quantize_fp32_8_to_i8_avx2(_mm256_cvtph_ps(h0), vinv));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j + 8),
                     quantize_fp32_8_to_i8_avx2(_mm256_cvtph_ps(h1), vinv));
  }
  for (; j + 8 <= k; j += 8) {
    __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(src_row + j));
    __m256 vf = _mm256_cvtph_ps(h8);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j), quantize_fp32_8_to_i8_avx2(vf, vinv));
  }
  for (; j < k; j++) {
    dst_row[j] = static_cast<int8_t>(std::nearbyintf(fp16_to_fp32(src_row[j]) * inv));
  }
#else
  for (int j = 0; j < k; j++) {
    dst_row[j] = static_cast<int8_t>(std::nearbyintf(fp16_to_fp32(src_row[j]) * inv));
  }
#endif
}

static inline void quantize_fp32_row_with_inv_avx2(const float *src_row, int8_t *dst_row, int k, float inv) {
  const __m256 vinv = _mm256_set1_ps(inv);
  int j = 0;
  for (; j + 16 <= k; j += 16) {
    __m256 vf0 = _mm256_loadu_ps(src_row + j);
    __m256 vf1 = _mm256_loadu_ps(src_row + j + 8);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j), quantize_fp32_8_to_i8_avx2(vf0, vinv));
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j + 8), quantize_fp32_8_to_i8_avx2(vf1, vinv));
  }
  for (; j + 8 <= k; j += 8) {
    __m256 vf = _mm256_loadu_ps(src_row + j);
    _mm_storel_epi64(reinterpret_cast<__m128i *>(dst_row + j), quantize_fp32_8_to_i8_avx2(vf, vinv));
  }
  for (; j < k; j++) {
    dst_row[j] = static_cast<int8_t>(std::nearbyintf(src_row[j] * inv));
  }
}

static inline void quantize_fp32_row_avx2(const float *src_row, int8_t *dst_row, int k, float *scale_out) {
  const float amax = fp32_row_amax_avx2(src_row, k);
  const float scale = amax / 127.0f;
  store_scale_safe(scale_out, scale);
  quantize_fp32_row_with_inv_avx2(src_row, dst_row, k, safe_reciprocal(scale));
}

static inline void quantize_int4_fp32_row_avx2(const float *src_row, int8_t *dst_row_base, int k, int pack_size_n,
                                               int pack_size_k, float *scale_out) {
  const float amax = fp32_row_amax_avx2(src_row, k);
  const float scale = amax / 112.0f;
  store_scale_safe(scale_out, scale);
  const float inv_16 = safe_reciprocal(scale * 16.0f);
  const __m256 vinv = _mm256_set1_ps(inv_16);
  const size_t tile_stride = static_cast<size_t>(pack_size_n) * static_cast<size_t>(pack_size_k);
  const int k_pair = pack_size_k * 2;
  int k_start = 0;
  for (; k_start + k_pair <= k; k_start += k_pair) {
    __m128i b0_0 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start), vinv);
    __m128i b0_1 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + 8), vinv);
    __m128i b0_2 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + 16), vinv);
    __m128i b0_3 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + 24), vinv);
    __m128i b1_0 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + pack_size_k), vinv);
    __m128i b1_1 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + pack_size_k + 8), vinv);
    __m128i b1_2 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + pack_size_k + 16), vinv);
    __m128i b1_3 = quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(src_row + k_start + pack_size_k + 24), vinv);
    __m256i packed = pack_int4_32_avx2(b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3);
    int8_t *dst_block = dst_row_base + static_cast<size_t>(k_start / k_pair) * tile_stride;
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_block), packed);
  }
  if (k_start < k) {
    for (int j = 0; j < pack_size_k && k_start + j < k; j++) {
      float f0 = src_row[k_start + j];
      float f1 = (k_start + j + pack_size_k < k) ? src_row[k_start + j + pack_size_k] : 0.0f;
      int8_t b0 = static_cast<int8_t>(std::nearbyintf(f0 * inv_16) * 16.0f);
      int8_t b1 = static_cast<int8_t>(std::nearbyintf(f1 * inv_16) * 16.0f);
      dst_row_base[static_cast<size_t>(k_start / k_pair) * tile_stride + j] =
          static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
    }
  }
}

static inline void quantize_int4_bf16_row_avx2(const ggml_bf16_t *src_row, int8_t *dst_row_base, int k, int pack_size_n,
                                               int pack_size_k, float *scale_out) {
  const float amax = bf16_row_amax_avx2(src_row, k);
  const float scale = amax / 112.0f;
  store_scale_safe(scale_out, scale);
  const float inv_16 = safe_reciprocal(scale * 16.0f);
  const __m256 vinv = _mm256_set1_ps(inv_16);
  const size_t tile_stride = static_cast<size_t>(pack_size_n) * static_cast<size_t>(pack_size_k);
  const int k_pair = pack_size_k * 2;
  auto quant8_bf16 = [&](const ggml_bf16_t *p) -> __m128i {
    __m128i h8 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p));
    __m256 vf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h8), 16));
    return quantize_fp32_8_to_i8_avx2(vf, vinv);
  };
  int k_start = 0;
  for (; k_start + k_pair <= k; k_start += k_pair) {
    __m128i b0_0 = quant8_bf16(src_row + k_start);
    __m128i b0_1 = quant8_bf16(src_row + k_start + 8);
    __m128i b0_2 = quant8_bf16(src_row + k_start + 16);
    __m128i b0_3 = quant8_bf16(src_row + k_start + 24);
    __m128i b1_0 = quant8_bf16(src_row + k_start + pack_size_k);
    __m128i b1_1 = quant8_bf16(src_row + k_start + pack_size_k + 8);
    __m128i b1_2 = quant8_bf16(src_row + k_start + pack_size_k + 16);
    __m128i b1_3 = quant8_bf16(src_row + k_start + pack_size_k + 24);
    __m256i packed = pack_int4_32_avx2(b0_0, b0_1, b0_2, b0_3, b1_0, b1_1, b1_2, b1_3);
    int8_t *dst_block = dst_row_base + static_cast<size_t>(k_start / k_pair) * tile_stride;
    _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_block), packed);
  }
  if (k_start < k) {
    for (int j = 0; j < pack_size_k && k_start + j < k; j++) {
      float f0 = bf16_to_fp32(src_row[k_start + j]);
      float f1 = (k_start + j + pack_size_k < k) ? bf16_to_fp32(src_row[k_start + j + pack_size_k]) : 0.0f;
      int8_t b0 = static_cast<int8_t>(std::nearbyintf(f0 * inv_16) * 16.0f);
      int8_t b1 = static_cast<int8_t>(std::nearbyintf(f1 * inv_16) * 16.0f);
      dst_row_base[static_cast<size_t>(k_start / k_pair) * tile_stride + j] =
          static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
    }
  }
}

static inline void dequantize_i8_row_avx2(const int8_t *src_row, float scale, float *dst_row, int k) {
  const __m256 vscale = _mm256_set1_ps(scale);
  int j = 0;
  for (; j + 8 <= k; j += 8) {
    __m256 vf = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(src_row + j))));
    _mm256_storeu_ps(dst_row + j, _mm256_mul_ps(vf, vscale));
  }
  for (; j < k; j++) {
    dst_row[j] = static_cast<float>(src_row[j]) * scale;
  }
}

static inline void quantize_fp32_row_major_block_avx2(const float *src, int ld, int8_t *b_base, float *d_base, int col,
                                                      int k) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  __m256 vmax0 = _mm256_setzero_ps();
  __m256 vmax1 = _mm256_setzero_ps();
  int j = 0;
  for (; j + 2 <= k; j += 2) {
    __m256 vf0 = _mm256_loadu_ps(src + static_cast<size_t>(j) * ld + col);
    __m256 vf1 = _mm256_loadu_ps(src + static_cast<size_t>(j + 1) * ld + col);
    __m256 vabs0 = _mm256_andnot_ps(sign_mask, vf0);
    __m256 vabs1 = _mm256_andnot_ps(sign_mask, vf1);
    __m256 fin0 = _mm256_cmp_ps(vf0, vf0, _CMP_ORD_Q);
    __m256 fin1 = _mm256_cmp_ps(vf1, vf1, _CMP_ORD_Q);
    vmax0 = _mm256_blendv_ps(vmax0, _mm256_max_ps(vmax0, vabs0), fin0);
    vmax1 = _mm256_blendv_ps(vmax1, _mm256_max_ps(vmax1, vabs1), fin1);
  }
  if (j < k) {
    __m256 vf = _mm256_loadu_ps(src + static_cast<size_t>(j) * ld + col);
    __m256 vabs = _mm256_andnot_ps(sign_mask, vf);
    __m256 fin = _mm256_cmp_ps(vf, vf, _CMP_ORD_Q);
    vmax0 = _mm256_blendv_ps(vmax0, _mm256_max_ps(vmax0, vabs), fin);
  }
  __m256 vmax = _mm256_max_ps(vmax0, vmax1);
  __m256 vscale = _mm256_div_ps(vmax, _mm256_set1_ps(127.0f));
  _mm256_storeu_ps(d_base + col, vscale);
  alignas(32) float scale_arr[8];
  alignas(32) float inv_arr[8];
  _mm256_store_ps(scale_arr, vscale);
  for (int m = 0; m < 8; m++) {
    inv_arr[m] = safe_reciprocal(scale_arr[m]);
  }
  __m256 vinv = _mm256_load_ps(inv_arr);

  auto quant8 = [&](const float *p) -> __m128i {
    return quantize_fp32_8_to_i8_avx2(_mm256_loadu_ps(p), vinv);
  };
  int j0 = 0;
  for (; j0 + 16 <= k; j0 += 16) {
    for (int half_blk = 0; half_blk < 2; half_blk++) {
      const int jb = j0 + half_blk * 8;
      __m128i r0 = quant8(src + static_cast<size_t>(jb + 0) * ld + col);
      __m128i r1 = quant8(src + static_cast<size_t>(jb + 1) * ld + col);
      __m128i r2 = quant8(src + static_cast<size_t>(jb + 2) * ld + col);
      __m128i r3 = quant8(src + static_cast<size_t>(jb + 3) * ld + col);
      __m128i r4 = quant8(src + static_cast<size_t>(jb + 4) * ld + col);
      __m128i r5 = quant8(src + static_cast<size_t>(jb + 5) * ld + col);
      __m128i r6 = quant8(src + static_cast<size_t>(jb + 6) * ld + col);
      __m128i r7 = quant8(src + static_cast<size_t>(jb + 7) * ld + col);

      __m128i t0 = _mm_unpacklo_epi8(r0, r1);
      __m128i t1 = _mm_unpackhi_epi8(r0, r1);
      __m128i t2 = _mm_unpacklo_epi8(r2, r3);
      __m128i t3 = _mm_unpackhi_epi8(r2, r3);
      __m128i t4 = _mm_unpacklo_epi8(r4, r5);
      __m128i t5 = _mm_unpackhi_epi8(r4, r5);
      __m128i t6 = _mm_unpacklo_epi8(r6, r7);
      __m128i t7 = _mm_unpackhi_epi8(r6, r7);

      __m128i u0 = _mm_unpacklo_epi16(t0, t2);
      __m128i u1 = _mm_unpackhi_epi16(t0, t2);
      __m128i u2 = _mm_unpacklo_epi16(t1, t3);
      __m128i u3 = _mm_unpackhi_epi16(t1, t3);
      __m128i u4 = _mm_unpacklo_epi16(t4, t6);
      __m128i u5 = _mm_unpackhi_epi16(t4, t6);
      __m128i u6 = _mm_unpacklo_epi16(t5, t7);
      __m128i u7 = _mm_unpackhi_epi16(t5, t7);

      __m128i v0 = _mm_unpacklo_epi32(u0, u4);  // [col+0 (64b), col+1 (64b)]
      __m128i v1 = _mm_unpackhi_epi32(u0, u4);  // [col+2 (64b), col+3 (64b)]
      __m128i v2 = _mm_unpacklo_epi32(u1, u5);  // [col+4 (64b), col+5 (64b)]
      __m128i v3 = _mm_unpackhi_epi32(u1, u5);  // [col+6 (64b), col+7 (64b)]

      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 0) * k + jb), v0);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 1) * k + jb),
                       _mm_unpackhi_epi64(v0, v0));
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 2) * k + jb), v1);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 3) * k + jb),
                       _mm_unpackhi_epi64(v1, v1));
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 4) * k + jb), v2);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 5) * k + jb),
                       _mm_unpackhi_epi64(v2, v2));
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 6) * k + jb), v3);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(b_base + static_cast<size_t>(col + 7) * k + jb),
                       _mm_unpackhi_epi64(v3, v3));
    }
  }
  if (j0 < k) {
    const int rem = k - j0;
    alignas(64) int8_t tail_buf[16][16];
    for (int r = 0; r < rem; r++) {
      __m128i q = quant8(src + static_cast<size_t>(j0 + r) * ld + col);
      _mm_storel_epi64(reinterpret_cast<__m128i *>(tail_buf[r] + 0), q);
    }
    for (int m = 0; m < 8; m++) {
      int8_t *dst = b_base + static_cast<size_t>(col + m) * k + j0;
      for (int r = 0; r < rem; r++) {
        dst[r] = tail_buf[r][m];
      }
    }
  }
}

template <typename BCPtrT>
static inline void apply_scale_2d_avx2(float *__restrict__ c, int ldc, const float *__restrict__ scale_a,
                                       const float *__restrict__ scale_b, BCPtrT bc, int m_start, int m_end,
                                       int n_start, int n_end, bool if_row_major, long long c_row_idx_offset,
                                       long long c_col_idx_offset) {
  if (m_start >= m_end || n_start >= n_end) {
    return;
  }
  const size_t stride = static_cast<size_t>(ldc);
  if (if_row_major) {
    const int n_len = n_end - n_start;
    const float *__restrict__ sb_base = scale_b + n_start;
    for (int r = m_start; r < m_end; r++) {
      const float sa = load_scale_safe(scale_a + r);
      const __m256 va = _mm256_set1_ps(sa);
      const size_t row0 = static_cast<size_t>(static_cast<long long>(r) + c_row_idx_offset) * stride +
                          static_cast<size_t>(static_cast<long long>(n_start) + c_col_idx_offset);
      float *__restrict__ c0 = c + row0;
      const int32_t *__restrict__ b0 = bc + row0;
      int j = 0;
      for (; j + 32 <= n_len; j += 32) {
        __m256 s0 = _mm256_mul_ps(va, _mm256_loadu_ps(sb_base + j));
        __m256 s1 = _mm256_mul_ps(va, _mm256_loadu_ps(sb_base + j + 8));
        __m256 s2 = _mm256_mul_ps(va, _mm256_loadu_ps(sb_base + j + 16));
        __m256 s3 = _mm256_mul_ps(va, _mm256_loadu_ps(sb_base + j + 24));
        _mm256_storeu_ps(c0 + j, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + j))), s0));
        _mm256_storeu_ps(c0 + j + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + j + 8))), s1));
        _mm256_storeu_ps(c0 + j + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + j + 16))), s2));
        _mm256_storeu_ps(c0 + j + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + j + 24))), s3));
      }
      for (; j + 8 <= n_len; j += 8) {
        __m256 vs = _mm256_mul_ps(va, _mm256_loadu_ps(sb_base + j));
        __m256 vf = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + j)));
        _mm256_storeu_ps(c0 + j, _mm256_mul_ps(vf, vs));
      }
      for (; j < n_len; j++) {
        c0[j] = (sa * load_scale_safe(sb_base + j)) * static_cast<float>(b0[j]);
      }
    }
  } else {
    const int m_len = m_end - m_start;
    const float *__restrict__ sa_base = scale_a + m_start;
    for (int col = n_start; col < n_end; col++) {
      const float sb_val = load_scale_safe(scale_b + col);
      const __m256 vb = _mm256_set1_ps(sb_val);
      const size_t col0 = static_cast<size_t>(static_cast<long long>(col) + c_col_idx_offset) * stride +
                          static_cast<size_t>(static_cast<long long>(m_start) + c_row_idx_offset);
      float *__restrict__ c0 = c + col0;
      const int32_t *__restrict__ b0 = bc + col0;
      int r = 0;
      for (; r + 32 <= m_len; r += 32) {
        __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(sa_base + r), vb);
        __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(sa_base + r + 8), vb);
        __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(sa_base + r + 16), vb);
        __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(sa_base + r + 24), vb);
        _mm256_storeu_ps(c0 + r, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + r))), s0));
        _mm256_storeu_ps(c0 + r + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + r + 8))), s1));
        _mm256_storeu_ps(c0 + r + 16, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + r + 16))), s2));
        _mm256_storeu_ps(c0 + r + 24, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + r + 24))), s3));
      }
      for (; r + 8 <= m_len; r += 8) {
        __m256 vs = _mm256_mul_ps(_mm256_loadu_ps(sa_base + r), vb);
        __m256 vf = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(b0 + r)));
        _mm256_storeu_ps(c0 + r, _mm256_mul_ps(vf, vs));
      }
      for (; r < m_len; r++) {
        c0[r] = (load_scale_safe(sa_base + r) * sb_val) * static_cast<float>(b0[r]);
      }
    }
  }
}

#endif

template <typename BCPtrT>
static inline void apply_scale_2d(float *c, int ldc, const float *scale_a, const float *scale_b, BCPtrT bc,
                                  int m_start, int m_end, int n_start, int n_end, bool if_row_major = true,
                                  long long c_row_idx_offset = 0, long long c_col_idx_offset = 0) {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
  apply_scale_2d_avx512(c, ldc, scale_a, scale_b, bc, m_start, m_end, n_start, n_end, if_row_major, c_row_idx_offset,
                        c_col_idx_offset);
#elif defined(__AVX2__) && defined(__FMA__)
  apply_scale_2d_avx2(c, ldc, scale_a, scale_b, bc, m_start, m_end, n_start, n_end, if_row_major, c_row_idx_offset,
                      c_col_idx_offset);
#else
  if (if_row_major) {
    for (int r = m_start; r < m_end; r++) {
      const float sa = load_scale_safe(scale_a + r);
      const size_t row0 = static_cast<size_t>(static_cast<long long>(r) + c_row_idx_offset) * static_cast<size_t>(ldc) +
                          static_cast<size_t>(static_cast<long long>(n_start) + c_col_idx_offset);
      for (int col = n_start; col < n_end; col++) {
        const size_t idx = row0 + static_cast<size_t>(col - n_start);
        c[idx] = (sa * load_scale_safe(scale_b + col)) * static_cast<float>(bc[idx]);
      }
    }
  } else {
    for (int col = n_start; col < n_end; col++) {
      const float sb = load_scale_safe(scale_b + col);
      const size_t col0 =
          static_cast<size_t>(static_cast<long long>(col) + c_col_idx_offset) * static_cast<size_t>(ldc) +
          static_cast<size_t>(static_cast<long long>(m_start) + c_row_idx_offset);
      for (int r = m_start; r < m_end; r++) {
        const size_t idx = col0 + static_cast<size_t>(r - m_start);
        c[idx] = (load_scale_safe(scale_a + r) * sb) * static_cast<float>(bc[idx]);
      }
    }
  }
#endif
}

}  // namespace detail

template <typename K>
struct BufferAImpl {
  int8_t *a;
  float *d;
  int max_m, k;
  bool if_pack = false;

  static constexpr int M_STEP = K::M_STEP;
  static constexpr int K_STEP = K::K_STEP;
  // K_BLOCK is runtime-configurable via kernel tiling; expose as function to avoid constexpr requirements
  static inline int K_BLOCK() { return K::K_BLOCK; }
  static constexpr int PACK_SIZE_M = K::PACK_SIZE_M;
  static constexpr int PACK_SIZE_K = K::PACK_SIZE_K;

  static size_t required_size(int max_m, int k) { return sizeof(int8_t) * max_m * k + sizeof(float) * max_m; }

  BufferAImpl(int max_m, int k, void *ptr, bool if_pack = false) : max_m(max_m), k(k), if_pack(if_pack) {
    set_data(ptr);
  }

  BufferAImpl(int max_m, int k, bool if_pack = false) : max_m(max_m), k(k), if_pack(if_pack) {
    if (max_m % M_STEP != 0 || k % K_STEP != 0) {
      throw std::runtime_error("max_m and k must be multiples of M_STEP and K_STEP respectively");
    }
  }

  void set_data(void *ptr) {
    a = reinterpret_cast<int8_t *>(ptr);
    d = reinterpret_cast<float *>(a + max_m * k);
  }

  size_t required_size() const { return sizeof(int8_t) * max_m * k + sizeof(float) * max_m; }

  BufferAImpl<K> offset_row(size_t row_begin, size_t row_block) {
    auto buffera = BufferAImpl<K>(row_block, k, a + row_begin * k, if_pack);
    buffera.d = d + row_begin;
    return buffera;
  }

  // 将输入的 A 矩阵转换成 int8_t 的形式，
  // 这里的 A 矩阵是 m * k 的矩阵，存储在 a 中, 是行主序的 (row major)
  void from_mat(int m, ggml_bf16_t *src, int ith, int mth) {
    auto [m_start, m_end] = K::split_range_m(m, ith, mth);
    int m_block_begin = m_start;
    int m_block_size = m_end - m_block_begin;
    if (m_block_size < 0) {
      throw std::runtime_error("m_block_size is negative, this should not happen");
    }
    if (m_block_size == 0 || k == 0) {
      return;
    }
    if (if_pack) {
      throw std::runtime_error("Packing is deprecated in this function");
    }
    for (int m_begin = 0; m_begin < m_block_size; m_begin += M_STEP) {
      for (int i = 0; i < M_STEP && m_begin + i < m_block_size; i++) {
        const int row = m_block_begin + m_begin + i;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        detail::quantize_bf16_row_avx512(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k,
                                         d + row);
#elif defined(__AVX2__) && defined(__FMA__)
        detail::quantize_bf16_row_avx2(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k, d + row);
#else
        float amax = 0;
        for (int j = 0; j < k; j++) {
          float f = bf16_to_fp32(src[static_cast<size_t>(row) * k + j]);
          f = f < 0 ? -f : f;
          if (f > amax) {
            amax = f;
          }
        }
        const float scale = amax / ((1 << 7) - 1);
        detail::store_scale_safe(d + row, scale);
        const float inv = detail::safe_reciprocal(scale);
        for (int j = 0; j < k; j++) {
          float f = bf16_to_fp32(src[static_cast<size_t>(row) * k + j]);
          a[static_cast<size_t>(row) * k + j] = static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
        }
#endif
      }
    }
  }

  void from_mat(int m, ggml_fp16_t *src, int ith, int mth) {
    auto [m_start, m_end] = K::split_range_m(m, ith, mth);
    int m_block_begin = m_start;
    int m_block_size = m_end - m_block_begin;
    if (m_block_size < 0) {
      throw std::runtime_error("m_block_size is negative, this should not happen");
    }
    if (m_block_size == 0 || k == 0) {
      return;
    }
    if (if_pack) {
      throw std::runtime_error("Packing is deprecated in this function");
    }
    for (int m_begin = 0; m_begin < m_block_size; m_begin += M_STEP) {
      for (int i = 0; i < M_STEP && m_begin + i < m_block_size; i++) {
        const int row = m_block_begin + m_begin + i;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        detail::quantize_fp16_row_avx512(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k,
                                         d + row);
#elif defined(__AVX2__) && defined(__FMA__)
        detail::quantize_fp16_row_avx2(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k, d + row);
#else
        float amax = 0;
        for (int j = 0; j < k; j++) {
          float f = fp16_to_fp32(src[static_cast<size_t>(row) * k + j]);
          f = f < 0 ? -f : f;
          if (f > amax) {
            amax = f;
          }
        }
        const float scale = amax / ((1 << 7) - 1);
        detail::store_scale_safe(d + row, scale);
        const float inv = detail::safe_reciprocal(scale);
        for (int j = 0; j < k; j++) {
          float f = fp16_to_fp32(src[static_cast<size_t>(row) * k + j]);
          a[static_cast<size_t>(row) * k + j] = static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
        }
#endif
      }
    }
  }

  // 这里是针对 gate_output 作为 fp32 的形式，量化到 int8_t 的形式
  // 这里的 A 矩阵是 m * n (intermediate_size) 的矩阵，存储在 a 中, 是行主序的 (row major)
  void from_mat(int m, float *src, int ith, int mth) {
    assert(m <= max_m);
    auto [m_start, m_end] = K::split_range_m(m, ith, mth);
    int m_block_begin = m_start;
    int m_block_size = m_end - m_block_begin;
    if (m_block_size <= 0 || k <= 0) {
      return;
    }
    if (if_pack) {
      throw std::runtime_error("Packing is deprecated in this function");
    }
    for (int m_begin = 0; m_begin < m_block_size; m_begin += M_STEP) {
      for (int i = 0; i < M_STEP && m_begin + i < m_block_size; i++) {
        const int row = m_block_begin + m_begin + i;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        detail::quantize_fp32_row_avx512(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k,
                                         d + row);
#elif defined(__AVX2__) && defined(__FMA__)
        detail::quantize_fp32_row_avx2(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k, d + row);
#else
        float amax = 0;
        for (int j = 0; j < k; j++) {
          float f = src[static_cast<size_t>(row) * k + j];
          f = f < 0 ? -f : f;
          if (f > amax) {
            amax = f;
          }
        }
        const float scale = amax / ((1 << 7) - 1);
        detail::store_scale_safe(d + row, scale);
        const float inv = detail::safe_reciprocal(scale);
        for (int j = 0; j < k; j++) {
          float f = src[static_cast<size_t>(row) * k + j];
          a[static_cast<size_t>(row) * k + j] = static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
        }
#endif
      }
    }
  }

  void from_mat(int m, float *src) {
    if (m <= 0 || k <= 0) {
      return;
    }
    for (int m_begin = 0; m_begin < m; m_begin += M_STEP) {
      for (int i = 0; i < M_STEP && m_begin + i < m; i++) {
        const int row = m_begin + i;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        detail::quantize_fp32_row_avx512(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k,
                                         d + row);
#elif defined(__AVX2__) && defined(__FMA__)
        detail::quantize_fp32_row_avx2(src + static_cast<size_t>(row) * k, a + static_cast<size_t>(row) * k, k, d + row);
#else
        float amax = 0;
        for (int j = 0; j < k; j++) {
          float f = src[static_cast<size_t>(row) * k + j];
          f = f < 0 ? -f : f;
          if (f > amax) {
            amax = f;
          }
        }
        const float scale = amax / ((1 << 7) - 1);
        detail::store_scale_safe(d + row, scale);
        const float inv = detail::safe_reciprocal(scale);
        for (int j = 0; j < k; j++) {
          float f = src[static_cast<size_t>(row) * k + j];
          a[static_cast<size_t>(row) * k + j] = static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
        }
#endif
      }
    }
  }

  // 反量化
  void to_mat(int m, float *dst, int ith, int mth) {
    auto [m_start, m_end] = K::split_range_m(m, ith, mth);
    int m_block_begin = m_start;
    int m_block_size = m_end - m_block_begin;
    if (m_block_size <= 0 || k <= 0) {
      return;
    }
    for (int m_begin = 0; m_begin < m_block_size; m_begin += M_STEP) {
      for (int i = 0; i < M_STEP && m_begin + i < m_block_size; i++) {
        const int row = m_block_begin + m_begin + i;
        const float scale = detail::load_scale_safe(d + row);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
        detail::dequantize_i8_row_avx512(a + static_cast<size_t>(row) * k, scale, dst + static_cast<size_t>(row) * k,
                                         k);
#elif defined(__AVX2__) && defined(__FMA__)
        detail::dequantize_i8_row_avx2(a + static_cast<size_t>(row) * k, scale, dst + static_cast<size_t>(row) * k, k);
#else
        for (int j = 0; j < k; j++) {
          float f = static_cast<float>(a[static_cast<size_t>(row) * k + j]);
          f *= scale;
          dst[static_cast<size_t>(row) * k + j] = f;
        }
#endif
      }
    }
  }

  float *get_scale(int m, int m_begin) { return d + m_begin; }
};

template <typename K>
struct BufferCImpl {
  int32_t *c;
  int max_m, n;
  bool if_row_major;

  static constexpr int M_STEP = K::M_STEP;
  static constexpr int N_STEP = K::N_STEP;
  // N_BLOCK is runtime-configurable via kernel tiling; expose as function to avoid constexpr requirements
  static inline int N_BLOCK() { return K::N_BLOCK; }

  static size_t required_size(int max_m, int n) { return sizeof(int32_t) * max_m * n; }

  BufferCImpl(int max_m, int n, void *ptr, bool if_row_major = false) : max_m(max_m), n(n), if_row_major(if_row_major) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    assert(max_m % M_STEP == 0);
    assert(n % N_STEP == 0);
    c = reinterpret_cast<int *>(ptr);
  }

  BufferCImpl(int max_m, int n, bool if_row_major = false) : max_m(max_m), n(n), if_row_major(if_row_major) {}

  void set_data(void *ptr) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    c = reinterpret_cast<int32_t *>(ptr);
  }
  size_t required_size() const { return sizeof(int32_t) * max_m * n; }

  // void to_mat(int m, float **dst, int ith, int nth) {
  //   *dst = c + ith * N_BLOCK;
  // }
};

struct GemmKernelInt8 {
  using dt = int8_t;
  using output_t = int32_t;
  static constexpr double ELEMENT_SIZE = 1;
  static const int TILE_M = 16;
  static const int TILE_K = 64;
  static const int TILE_N = 16;
  static const int VNNI_BLK = 4;

  // static const int M_STEP = TILE_M * 2;
  // static const int N_STEP = TILE_N * 2;
  // static const int K_STEP = TILE_K;
  static const int M_STEP = 1;
  static const int N_STEP = 1;
  static const int K_STEP = 1;

  // static inline const int N_BLOCK = 1024;
  // Make tiling params runtime-configurable (modifiable via Python bindings)
  static inline int N_BLOCK_UP_GATE = 32;
  static inline int N_BLOCK_DOWN = 64;
  static inline int N_BLOCK_UP_GATE_PREFI = 32;
  static inline int N_BLOCK_DOWN_PREFI = 64;
  static inline int N_BLOCK = 64;
  static inline int M_BLOCK = 320;
  // static inline const int N_BLOCK = 32;
  static inline int K_BLOCK = 7168;

  // Setter/getter for runtime tiling configuration
  static void set_tiling(int n_block_up_gate, int n_block_down, int n_block, int m_block, int k_block,
                         int n_block_up_gate_prefi, int n_block_down_prefi) {
    N_BLOCK_UP_GATE = n_block_up_gate;
    N_BLOCK_DOWN = n_block_down;
    N_BLOCK = n_block;
    M_BLOCK = m_block;
    K_BLOCK = k_block;
    N_BLOCK_UP_GATE_PREFI = n_block_up_gate_prefi;
    N_BLOCK_DOWN_PREFI = n_block_down_prefi;
  }
  static std::tuple<int, int, int, int, int, int, int> get_tiling() {
    return std::make_tuple(N_BLOCK_UP_GATE, N_BLOCK_DOWN, N_BLOCK, M_BLOCK, K_BLOCK, N_BLOCK_UP_GATE_PREFI,
                           N_BLOCK_DOWN_PREFI);
  }

  static inline const int PACK_SIZE_N = 8;
  static inline const int PACK_SIZE_M = 8;
  static inline const int PACK_SIZE_K = 32;

  static std::string name() { return "MOE_INT8"; }
  static int recommended_nth(int n) { return (n + N_BLOCK - 1) / N_BLOCK; }
  // type_: d for decode, p for prefill
  static int recommended_nth_down(int n, char type_ = 'd') {
    if (type_ == 'p') {
      if (n % N_BLOCK_DOWN_PREFI != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_DOWN_PREFI in prefill");
      }
      return n / N_BLOCK_DOWN_PREFI;
    } else {
      if (n % N_BLOCK_DOWN != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_DOWN in decode");
      }
      return n / N_BLOCK_DOWN;
    }
  }

  static int recommended_nth_up_gate(int n, char type_ = 'd') {
    if (type_ == 'p') {
      if (n % N_BLOCK_UP_GATE_PREFI != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_UP_GATE_PREFI in prefill");
      }
      return n / N_BLOCK_UP_GATE_PREFI;
    } else {
      if (n % N_BLOCK_UP_GATE != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_UP_GATE in decode");
      }
      return n / N_BLOCK_UP_GATE;
    }
  }

  static int recommended_mth(int m) { return (m + M_BLOCK - 1) / M_BLOCK; }

  static std::pair<int, int> split_range_n(int n, int ith, int nth, int block_size = N_BLOCK) {
    int n_start = block_size * ith;
    int n_end = std::min(n, block_size * (ith + 1));
    return {n_start, n_end};
  }

  static std::pair<int, int> split_range_m(int m, int ith, int mth = 0) {
    int m_start = M_BLOCK * ith;
    int m_end = std::min(m, M_BLOCK * (ith + 1));
    return {m_start, m_end};
  }

  static std::pair<int, int> split_range_n_block(int n, int ith, int nth, int block) {
    int n_start = block * ith;
    int n_end = std::min(n, block * (ith + 1));
    return {n_start, n_end};
  }

  using BufferA = BufferAImpl<GemmKernelInt8>;
  using BufferC = BufferCImpl<GemmKernelInt8>;

  struct BufferB {
    int8_t *b = nullptr;
    std::vector<int8_t *> b_pack;  // b_pack[i] -> the ith block (the ith packed matrix of B)
    size_t reorder_B_size = 0;
    size_t nth_B = 0;             // number of blocks of B
    size_t block_size = N_BLOCK;  // size of each block of B
    float *d = nullptr;
    int n, k;
    static constexpr bool SCALE = true;
    bool if_pack = false;
    // n for normal, u for up_gate, d for down
    static size_t required_size(int n, int k, bool if_pack = false, char mat_type = 'n', bool plain = true) {
      int nth, n_block;
      if (if_pack && !plain) {
        switch (mat_type) {
          case 'n':
            nth = recommended_nth(n);
            n_block = N_BLOCK;
            break;
          case 'u':
            nth = recommended_nth_up_gate(n);
            n_block = N_BLOCK_UP_GATE;
            break;
          case 'd':
            nth = recommended_nth_down(n);
            n_block = N_BLOCK_DOWN;
            break;
          default:
            throw std::invalid_argument("Invalid mat_type");
        }
        size_t reorder_B_size = get_reorder_B_size(KernelCblasRowMajor, KernelCblasNoTrans, k, n_block);
        return sizeof(int8_t) * nth * reorder_B_size + sizeof(float) * n;
      } else {
        return sizeof(int8_t) * n * k + sizeof(float) * n;
      }
    }
    BufferB(int n, int k, bool if_pack = false, char mat_type = 'n', bool plain = true) : n(n), k(k), if_pack(if_pack) {
      int nth, n_block;
      if (if_pack && !plain) {
        switch (mat_type) {
          case 'n':
            nth = recommended_nth(n);
            n_block = N_BLOCK;
            break;
          case 'u':
            nth = recommended_nth_up_gate(n);
            n_block = N_BLOCK_UP_GATE;
            break;
          case 'd':
            nth = recommended_nth_down(n);
            n_block = N_BLOCK_DOWN;
            break;
          default:
            throw std::invalid_argument("Invalid mat_type");
        }
        reorder_B_size = get_reorder_B_size(KernelCblasRowMajor, KernelCblasNoTrans, k, n_block);
        nth_B = nth;
        block_size = n_block;
        b_pack.resize(nth);
      }
      if (n % N_STEP != 0 || k % K_STEP != 0) {
        throw std::runtime_error("n and k must be multiples of N_STEP and K_STEP respectively");
      }
    }
    BufferB(int n, int k, void *ptr, bool if_pack = false, char mat_type = 'n', bool plain = true)
        : BufferB(n, k, if_pack, mat_type, plain) {
      set_data(ptr, plain);
      // printf("mat_type:%c,nth_B:%zu,b_pack_ptr[0]:%p,d_ptr:%p,ptr:%p\n", mat_type, nth_B, b_pack[0], d, ptr);
    }
    void set_data(void *ptr, bool plain = true) {
      if (if_pack && !plain) {
        for (size_t i = 0; i < nth_B; i++) {
          b_pack[i] = reinterpret_cast<int8_t *>(ptr) + i * reorder_B_size;
        }
        d = reinterpret_cast<float *>((int8_t *)ptr + nth_B * reorder_B_size);
      } else {
        b = reinterpret_cast<int8_t *>(ptr);
        d = reinterpret_cast<float *>(b + n * k);
      }
    }
    size_t required_size() const { return sizeof(int8_t) * n * k + sizeof(float) * n; }
    BufferB offset_col(size_t col_begin, size_t col_block) {
      auto bufferb = BufferB(col_block, k, b + col_begin * k, if_pack);
      bufferb.d = d + col_begin;
      return bufferb;
    }
    // B 矩阵是 K * N 的矩阵，存储在 b 中, 是列主序的 (column major)
    void from_mat(ggml_bf16_t *src, int ith, int nth, int n_new = -1, bool if_pack = false,
                  bool plain = true) {  // CHECK: nth has no usage
      if (n_new > 0) {
        n = n_new;  // 如果 n_new 大于 0，则使用 n_new
      }
      const bool do_pack = if_pack || this->if_pack;
      std::vector<int8_t> b_t_vec;
      int8_t *b_t = nullptr;
      if (do_pack && !plain) {
        b_t_vec.resize(static_cast<size_t>(n) * k);
        b_t = b_t_vec.data();
      }
      auto [n_start, n_end] = split_range_n(n, ith, nth, block_size);
      int n_block_begin = n_start;
      int n_block_size = n_end - n_block_begin;
      if (n_block_size > 0 && k > 0) {
        for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
          for (int i = 0; i < N_STEP && n_begin + i < n_block_size; i++) {
            const int row = n_block_begin + n_begin + i;
            const ggml_bf16_t *src_row = src + static_cast<size_t>(row) * k;
            int8_t *dst_base = nullptr;
            if (do_pack && plain) {
              const size_t split_n = static_cast<size_t>(row) / PACK_SIZE_N;
              const size_t n_idx = static_cast<size_t>(row) % PACK_SIZE_N;
              dst_base = b + static_cast<size_t>(n_block_begin) * k + split_n * PACK_SIZE_N * k + n_idx * PACK_SIZE_K;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
              const float amax = detail::bf16_row_amax_avx512(src_row, k);
              const float scale = amax / 127.0f;
              detail::store_scale_safe(d + row, scale);
              const __m512 vinv = _mm512_set1_ps(detail::safe_reciprocal(scale));
              for (int k0 = 0; k0 < k; k0 += PACK_SIZE_K) {
                const int chunk = std::min(PACK_SIZE_K, k - k0);
                int8_t *dst_blk = dst_base + static_cast<size_t>(k0 / PACK_SIZE_K) * (PACK_SIZE_N * PACK_SIZE_K);
                detail::quantize_bf16_row_with_inv_avx512(src_row + k0, dst_blk, chunk, vinv);
              }
#elif defined(__AVX2__) && defined(__FMA__)
              const float amax = detail::bf16_row_amax_avx2(src_row, k);
              const float scale = amax / 127.0f;
              detail::store_scale_safe(d + row, scale);
              const float inv = detail::safe_reciprocal(scale);
              for (int k0 = 0; k0 < k; k0 += PACK_SIZE_K) {
                const int chunk = std::min(PACK_SIZE_K, k - k0);
                int8_t *dst_blk = dst_base + static_cast<size_t>(k0 / PACK_SIZE_K) * (PACK_SIZE_N * PACK_SIZE_K);
                detail::quantize_bf16_row_with_inv_avx2(src_row + k0, dst_blk, chunk, inv);
              }
#else
              float amax = 0;
              for (int j = 0; j < k; j++) {
                float f = bf16_to_fp32(src_row[j]);
                f = f < 0 ? -f : f;
                if (f > amax) {
                  amax = f;
                }
              }
              const float scale = amax / ((1 << 7) - 1);
              detail::store_scale_safe(d + row, scale);
              const float inv = detail::safe_reciprocal(scale);
              for (int j = 0; j < k; j++) {
                float f = bf16_to_fp32(src_row[j]);
                size_t split_k = j / PACK_SIZE_K;
                size_t k_idx = j % PACK_SIZE_K;
                dst_base[split_k * PACK_SIZE_N * PACK_SIZE_K + k_idx] =
                    static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
              }
#endif
            } else {
              dst_base = (do_pack && !plain) ? (b_t + static_cast<size_t>(n_begin + i) * k)
                                             : (b + static_cast<size_t>(row) * k);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
              detail::quantize_bf16_row_avx512(src_row, dst_base, k, d + row);
#elif defined(__AVX2__) && defined(__FMA__)
              detail::quantize_bf16_row_avx2(src_row, dst_base, k, d + row);
#else
              float amax = 0;
              for (int j = 0; j < k; j++) {
                float f = bf16_to_fp32(src_row[j]);
                f = f < 0 ? -f : f;
                if (f > amax) {
                  amax = f;
                }
              }
              const float scale = amax / ((1 << 7) - 1);
              detail::store_scale_safe(d + row, scale);
              const float inv = detail::safe_reciprocal(scale);
              for (int j = 0; j < k; j++) {
                float f = bf16_to_fp32(src_row[j]);
                dst_base[j] = static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
              }
#endif
            }
          }
        }
      }
      if (do_pack && !plain) {
        reorder_B_gemm(KernelCblasColMajor, KernelCblasNoTrans, k, n_block_size, k, b_t, b_pack[ith]);
      }
    }

    void from_mat(float *src, int ith, int nth, int n_new = -1, bool if_pack = false) {  // CHECK: nth has no usage
      if (n_new > 0) {
        n = n_new;  // 如果 n_new 大于 0，则使用 n_new
      }
      auto [n_start, n_end] = split_range_n(n, ith, nth);
      int n_block_begin = n_start;
      int n_block_size = n_end - n_block_begin;
      if (n_block_size <= 0 || k <= 0) {
        return;
      }
      const bool do_pack = if_pack || this->if_pack;
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < N_STEP && n_begin + i < n_block_size; i++) {
          const int row = n_block_begin + n_begin + i;
          const float *src_row = src + static_cast<size_t>(row) * k;
          if (do_pack) {
            const size_t split_n = static_cast<size_t>(row) / PACK_SIZE_N;
            const size_t n_idx = static_cast<size_t>(row) % PACK_SIZE_N;
            int8_t *dst_base = b + static_cast<size_t>(n_block_begin) * k + split_n * PACK_SIZE_N * k + n_idx * PACK_SIZE_K;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            const float amax = detail::fp32_row_amax_avx512(src_row, k);
            const float scale = amax / 127.0f;
            detail::store_scale_safe(d + row, scale);
            const __m512 vinv = _mm512_set1_ps(detail::safe_reciprocal(scale));
            for (int k0 = 0; k0 < k; k0 += PACK_SIZE_K) {
              const int chunk = std::min(PACK_SIZE_K, k - k0);
              int8_t *dst_blk = dst_base + static_cast<size_t>(k0 / PACK_SIZE_K) * (PACK_SIZE_N * PACK_SIZE_K);
              detail::quantize_fp32_row_with_inv_avx512(src_row + k0, dst_blk, chunk, vinv);
            }
#elif defined(__AVX2__) && defined(__FMA__)
            const float amax = detail::fp32_row_amax_avx2(src_row, k);
            const float scale = amax / 127.0f;
            detail::store_scale_safe(d + row, scale);
            const float inv = detail::safe_reciprocal(scale);
            for (int k0 = 0; k0 < k; k0 += PACK_SIZE_K) {
              const int chunk = std::min(PACK_SIZE_K, k - k0);
              int8_t *dst_blk = dst_base + static_cast<size_t>(k0 / PACK_SIZE_K) * (PACK_SIZE_N * PACK_SIZE_K);
              detail::quantize_fp32_row_with_inv_avx2(src_row + k0, dst_blk, chunk, inv);
            }
#else
            float amax = 0;
            for (int j = 0; j < k; j++) {
              float f = src_row[j];
              f = f < 0 ? -f : f;
              if (f > amax) {
                amax = f;
              }
            }
            const float scale = amax / ((1 << 7) - 1);
            detail::store_scale_safe(d + row, scale);
            const float inv = detail::safe_reciprocal(scale);
            for (int j = 0; j < k; j++) {
              float f = src_row[j];
              size_t split_k = j / PACK_SIZE_K;
              size_t k_idx = j % PACK_SIZE_K;
              dst_base[split_k * PACK_SIZE_N * PACK_SIZE_K + k_idx] =
                  static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
            }
#endif
          } else {
            int8_t *dst_row = b + static_cast<size_t>(row) * k;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
            detail::quantize_fp32_row_avx512(src_row, dst_row, k, d + row);
#elif defined(__AVX2__) && defined(__FMA__)
            detail::quantize_fp32_row_avx2(src_row, dst_row, k, d + row);
#else
            float amax = 0;
            for (int j = 0; j < k; j++) {
              float f = src_row[j];
              f = f < 0 ? -f : f;
              if (f > amax) {
                amax = f;
              }
            }
            const float scale = amax / ((1 << 7) - 1);
            detail::store_scale_safe(d + row, scale);
            const float inv = detail::safe_reciprocal(scale);
            for (int j = 0; j < k; j++) {
              float f = src_row[j];
              dst_row[j] = static_cast<int8_t>(std::nearbyintf(scale > 0.0f ? f * inv : 0.0f));
            }
#endif
          }
        }
      }
    }

    void from_mat_row_major(float *src, int ld, int ith, int nth, int n_new = -1) {  // CHECK: nth has no usage
      if (n_new > 0) {
        n = n_new;  // 如果 n_new 大于 0，则使用 n_new
      }
      auto [n_start, n_end] = split_range_n(n, ith, nth);
      int n_block_begin = n_start;
      int n_block_size = n_end - n_block_begin;
      if (n_block_size <= 0 || k <= 0) {
        return;
      }
      const int n_block_end = n_block_begin + n_block_size;
      int col = n_block_begin;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
      for (; col + 16 <= n_block_end; col += 16) {
        detail::quantize_fp32_row_major_block_avx512(src, ld, b, d, col, k);
      }
#elif defined(__AVX2__) && defined(__FMA__)
      for (; col + 8 <= n_block_end; col += 8) {
        detail::quantize_fp32_row_major_block_avx2(src, ld, b, d, col, k);
      }
#endif
      for (; col < n_block_end; col++) {
        float amax = 0;
        for (int j = 0; j < k; j++) {
          float f = src[static_cast<size_t>(j) * ld + col];
          f = f < 0 ? -f : f;
          if (f > amax) {
            amax = f;
          }
        }
        const float scale = amax / ((1 << 7) - 1);
        detail::store_scale_safe(d + col, scale);
        const float inv = detail::safe_reciprocal(scale);
        int8_t *dst_row = b + static_cast<size_t>(col) * k;
        for (int j = 0; j < k; j++) {
          float f = src[static_cast<size_t>(j) * ld + col];
          dst_row[j] = static_cast<int8_t>(std::nearbyintf(f * inv));
        }
      }
    }

    // 将内容解量化为 float
    void to_mat(float *dst, int ith, int nth, int n_new = -1) {
      if (n_new > 0) {
        n = n_new;  // 如果 n_new 大于 0，则使用 n_new
      }
      auto [n_start, n_end] = split_range_n(n, ith, nth);
      int n_block_begin = n_start;
      int n_block_size = n_end - n_block_begin;
      if (n_block_size <= 0 || k <= 0) {
        return;
      }
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < N_STEP && n_begin + i < n_block_size; i++) {
          const int row = n_block_begin + n_begin + i;
          const float scale = detail::load_scale_safe(d + row);
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
          detail::dequantize_i8_row_avx512(b + static_cast<size_t>(row) * k, scale, dst + static_cast<size_t>(row) * k,
                                           k);
#elif defined(__AVX2__) && defined(__FMA__)
          detail::dequantize_i8_row_avx2(b + static_cast<size_t>(row) * k, scale, dst + static_cast<size_t>(row) * k,
                                         k);
#else
          for (int j = 0; j < k; j++) {
            int8_t b_val = b[static_cast<size_t>(row) * k + j];
            dst[static_cast<size_t>(row) * k + j] = static_cast<float>(b_val) * scale;
          }
#endif
        }
      }
    }

    float *get_scale(int n, int n_begin) { return d + n_begin; }
  };
  /* 将 buffer A 转为 buffer B, [m,k](row major) -> [k,n](column major) (n = m)
    而量化部分没变化，直接 buffer A 的 d = buffer B 的 d，校验 m 和 n 以及 k是否相等，才能转换
  */
  static void convert_buffer_a_to_buffer_b(BufferA *ba, BufferB *bb) {
    if (bb->n != ba->max_m || bb->k != ba->k || bb->if_pack != ba->if_pack) {
      throw std::runtime_error(
          "BufferA and BufferB dimensions do not match for conversion, or they are not the same pack.");
    }
    bb->b = ba->a;
    bb->d = ba->d;
  }

  static void convert_buffer_b_to_buffer_a(BufferB *bb, BufferA *ba) {
    if (ba->max_m != bb->n || ba->k != bb->k || ba->if_pack != bb->if_pack) {
      throw std::runtime_error(
          "BufferB and BufferA dimensions do not match for conversion, or they are not the same pack.");
    }
    ba->a = bb->b;
    ba->d = bb->d;
  }
  // 改变当前 C 的 view
  static void change_view(BufferC *c_src, BufferC *c_dst) {
    if (c_src->max_m != c_dst->n || c_src->n != c_dst->max_m || c_src->if_row_major == c_dst->if_row_major) {
      throw std::runtime_error("C buffer size mismatch or they are the same major");
    }
    c_dst->c = c_src->c;
  }
  // 此函数作用是，对 int32结果的 c 矩阵应用 A和 B 矩阵的scale（反量化）
  // 这里的 c 矩阵是 m * n 的矩阵，存储在 c 中, 是行主序的 (row major)
  // A 矩阵是 m * k 的矩阵，按照行量化，其 scale 是 d 是 m 维度的，对应每一行的量化系数
  // B 矩阵是 k * n 的矩阵，按照列量化，其 scale 是 d 是 n 维度的，对应每一列的量化系数
  // C 的第 i 行第 j 列的缩放值就是 A 的第 i 行的缩放值 * B 的第 j 列的缩放值
  static void apply_scale(int m, int n, float *c, BufferA *ba, BufferB *bb, BufferC *bc) {
    detail::apply_scale_2d(c, n, ba->d, bb->d, bc->c, 0, m, 0, n, true, 0, 0);
  }

  // 对第二个维度分块的 apply scale
  static void apply_scale(int m, int n, float *c, BufferA *ba, BufferB *bb, BufferC *bc, int ith, int nth, int block,
                          int jth = -1) {
    auto [n_start, n_end] = split_range_n_block(n, ith, nth, block);
    int m_start = 0, m_end = m;
    if (jth != -1) {
      auto tmp = split_range_m(m, jth);
      m_start = tmp.first;
      m_end = tmp.second;
    }
    detail::apply_scale_2d(c, n, ba->d, bb->d, bc->c, m_start, m_end, n_start, n_end, true, 0, 0);
  }

  // 两个维度均有分块的 apply scale
  // C 矩阵区分是 row major 还是 column major
  static void apply_scale(float *c, int ldc, BufferA *ba, BufferB *bb, BufferC *bc, int m_start, int m_end, int n_start,
                          int n_end, bool if_row_major = true, long long c_row_idx_offset = 0,
                          long long c_col_idx_offset = 0) {
    detail::apply_scale_2d(c, ldc, ba->d, bb->d, bc->c, m_start, m_end, n_start, n_end, if_row_major, c_row_idx_offset,
                           c_col_idx_offset);
  }

  // 两个维度均有分块的 apply scale
  // C 矩阵区分是 row major 还是 column major
  static void apply_scale(float *c, int ldc, BufferA *ba, BufferB *bb, int32_t *bc, int m_start, int m_end, int n_start,
                          int n_end, bool if_row_major = true, long long c_row_idx_offset = 0,
                          long long c_col_idx_offset = 0) {
    detail::apply_scale_2d(c, ldc, ba->d, bb->d, bc, m_start, m_end, n_start, n_end, if_row_major, c_row_idx_offset,
                           c_col_idx_offset);
  }
};

struct GemmKernelInt4 {
  using dt = int4_2_t;
  using output_t = int32_t;
  static constexpr double ELEMENT_SIZE = 0.5;
  static const int TILE_M = 16;
  static const int TILE_K = 64;
  static const int TILE_N = 16;
  static const int VNNI_BLK = 4;

  // static const int M_STEP = TILE_M * 2;
  // static const int N_STEP = TILE_N * 2;
  // static const int K_STEP = TILE_K;
  static const int M_STEP = 1;
  static const int N_STEP = 1;
  static const int K_STEP = 1;

  // static inline const int N_BLOCK = 1024;
  // Make tiling params runtime-configurable (modifiable via Python bindings)
  static inline int N_BLOCK_UP_GATE = 256;
  static inline int N_BLOCK_DOWN = 1024;
  static inline int N_BLOCK_UP_GATE_PREFI = 256;
  static inline int N_BLOCK_DOWN_PREFI = 1024;
  static inline int N_BLOCK = 64;
  static inline int M_BLOCK = 320;
  // static inline const int N_BLOCK = 32;
  static inline int K_BLOCK = 7168;

  // Setter/getter for runtime tiling configuration
  static void set_tiling(int n_block_up_gate, int n_block_down, int n_block, int m_block, int k_block,
                         int n_block_up_gate_prefi, int n_block_down_prefi) {
    N_BLOCK_UP_GATE = n_block_up_gate;
    N_BLOCK_DOWN = n_block_down;
    N_BLOCK = n_block;
    M_BLOCK = m_block;
    K_BLOCK = k_block;
    N_BLOCK_UP_GATE_PREFI = n_block_up_gate_prefi;
    N_BLOCK_DOWN_PREFI = n_block_down_prefi;
  }
  static std::tuple<int, int, int, int, int, int, int> get_tiling() {
    return std::make_tuple(N_BLOCK_UP_GATE, N_BLOCK_DOWN, N_BLOCK, M_BLOCK, K_BLOCK, N_BLOCK_UP_GATE_PREFI,
                           N_BLOCK_DOWN_PREFI);
  }

  static inline const int PACK_SIZE_N = 8;
  static inline const int PACK_SIZE_K = 32;
  static inline const int PACK_SIZE_M = 8;

  static std::string name() { return "MOE_INT4"; }
  static int recommended_nth(int n) { return (n + N_BLOCK - 1) / N_BLOCK; }

  static int recommended_nth_down(int n, char type_ = 'd') {
    if (type_ == 'p') {
      if (n % N_BLOCK_DOWN_PREFI != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_DOWN_PREFI in prefill");
      }
      return n / N_BLOCK_DOWN_PREFI;
    } else {
      if (n % N_BLOCK_DOWN != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_DOWN in decode");
      }
      return n / N_BLOCK_DOWN;
    }
  }
  static int recommended_mth(int m) { return (m + M_BLOCK - 1) / M_BLOCK; }

  static int recommended_nth_up_gate(int n, char type_ = 'd') {
    if (type_ == 'p') {
      if (n % N_BLOCK_UP_GATE_PREFI != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_UP_GATE_PREFI in prefill");
      }
      return n / N_BLOCK_UP_GATE_PREFI;
    } else {
      if (n % N_BLOCK_UP_GATE != 0) {
        throw std::invalid_argument("n must be multiple of N_BLOCK_UP_GATE in decode");
      }
      return n / N_BLOCK_UP_GATE;
    }
  }

  static std::pair<int, int> split_range_n(int n, int ith, int nth) {
    int n_start = N_BLOCK * ith;
    int n_end = std::min(n, N_BLOCK * (ith + 1));
    return {n_start, n_end};
  }
  static std::pair<int, int> split_range_m(int m, int ith, int mth) {
    int n_start = M_BLOCK * ith;
    int n_end = std::min(m, M_BLOCK * (ith + 1));
    return {n_start, n_end};
  }

  static std::pair<int, int> split_range_n_block(int n, int ith, int nth, int block) {
    int n_start = block * ith;
    int n_end = std::min(n, block * (ith + 1));
    return {n_start, n_end};
  }

  using BufferA = BufferAImpl<GemmKernelInt4>;
  using BufferC = BufferCImpl<GemmKernelInt4>;

  struct BufferB {
    dt *b;
    float *d;
    int n, k;
    std::vector<int8_t *> b_pack;  // b_pack[i] -> the ith block (the ith packed matrix of B)
    static constexpr bool SCALE = true;
    bool if_pack = false;

    // static size_t required_size(int n, int k) { return sizeof(int8_t) * n * k / 2 + sizeof(float) * n; }
    static size_t required_size(int n, int k, bool if_pack = false, char mat_type = 'n', bool plain = true) {
      int nth, n_block;
      if (if_pack && !plain) {
        switch (mat_type) {
          case 'n':
            nth = recommended_nth(n);
            n_block = N_BLOCK;
            break;
          case 'u':
            nth = recommended_nth_up_gate(n);
            n_block = N_BLOCK_UP_GATE;
            break;
          case 'd':
            nth = recommended_nth_down(n);
            n_block = N_BLOCK_DOWN;
            break;
          default:
            throw std::invalid_argument("Invalid mat_type");
        }
        size_t reorder_B_size = get_reorder_B_size(KernelCblasRowMajor, KernelCblasNoTrans, k, n_block);
        return sizeof(int8_t) * nth * reorder_B_size + sizeof(float) * n;
      } else {
        return sizeof(int8_t) * n * k / 2 + sizeof(float) * n;
      }
    }

    // BufferB(int n, int k, void *ptr, bool if_pack = false) : n(n), k(k), if_pack(if_pack) {
    //   b = reinterpret_cast<dt *>(ptr);
    //   d = reinterpret_cast<float *>(moe_kernel::offset_pointer(b, n * k / 2));
    // }
    BufferB(int n, int k, bool if_pack = false, char mat_type = 'n', bool plain = true) : n(n), k(k), if_pack(if_pack) {
      if (n % N_STEP != 0 || k % K_STEP != 0) {
        throw std::runtime_error("n and k must be multiples of N_STEP and K_STEP respectively");
      }
    }
    BufferB(int n, int k, void *ptr, bool if_pack = false, char mat_type = 'n', bool plain = true)
        : BufferB(n, k, if_pack, mat_type, plain) {
      set_data(ptr, plain);
    }
    void set_data(void *ptr, bool plain = true) {
      b = reinterpret_cast<dt *>(ptr);
      d = reinterpret_cast<float *>(moe_kernel::offset_pointer(b, n * k / 2));
    }
    size_t required_size() const { return sizeof(int8_t) * n * k / 2 + sizeof(float) * n; }
    BufferB offset_col(size_t col_begin, size_t col_block) {
      auto bufferb = BufferB(col_block, k, moe_kernel::offset_pointer(b, (col_begin * k) / 2), if_pack);
      bufferb.d = d + col_begin;
      return bufferb;
    }
    // B 矩阵是 K * N 的矩阵，存储在 b 中, 是列主序的 (column major)
    void from_mat(ggml_bf16_t *src, int ith, int nth, int n_new = -1, bool if_pack = false,
                  bool plain = true) {  // CHECK: nth has no usage
      (void)plain;
      if (!if_pack && !this->if_pack) throw std::runtime_error("from mat for buffer should be packed");
      if (n_new > 0) {
        n = n_new;  // 如果 n_new 大于 0，则使用 n_new
      }
      auto [n_start, n_end] = split_range_n(n, ith, nth);
      int n_block_begin = n_start;
      int n_block_size = n_end - n_block_begin;
      if (n_block_size <= 0 || k <= 0) {
        return;
      }
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < N_STEP && n_begin + i < n_block_size; i++) {
          const int row = n_block_begin + n_begin + i;
          const size_t split_n = static_cast<size_t>(row) / PACK_SIZE_N;
          const size_t n_idx = static_cast<size_t>(row) % PACK_SIZE_N;
          const ggml_bf16_t *src_row = src + static_cast<size_t>(row) * k;
          int8_t *b_bytes = reinterpret_cast<int8_t *>(b);
          int8_t *dst_row_base = b_bytes + static_cast<size_t>(n_block_begin) * k / 2 + split_n * PACK_SIZE_N * k / 2 +
                                 n_idx * PACK_SIZE_K;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
          detail::quantize_int4_bf16_row_avx512(src_row, dst_row_base, k, PACK_SIZE_N, PACK_SIZE_K, d + row);
#elif defined(__AVX2__) && defined(__FMA__)
          detail::quantize_int4_bf16_row_avx2(src_row, dst_row_base, k, PACK_SIZE_N, PACK_SIZE_K, d + row);
#else
          float amax = 0;
          for (int j = 0; j < k; j++) {
            float f = bf16_to_fp32(src_row[j]);
            f = f < 0 ? -f : f;
            if (f > amax) {
              amax = f;
            }
          }
          const float scale = amax / 112.0f;
          detail::store_scale_safe(d + row, scale);
          const float inv_16 = detail::safe_reciprocal(scale * 16.0f);
          const size_t tile_stride = static_cast<size_t>(PACK_SIZE_N) * static_cast<size_t>(PACK_SIZE_K);
          for (int k_start = 0; k_start < k; k_start += (PACK_SIZE_K * 2)) {
            const size_t blk_off = static_cast<size_t>(dst_row_base - b_bytes) +
                                   static_cast<size_t>(k_start / (PACK_SIZE_K * 2)) * tile_stride;
            for (int j = 0; j < PACK_SIZE_K && k_start + j < k; j++) {
              float f0 = bf16_to_fp32(src_row[k_start + j]);
              float f1 = (k_start + j + PACK_SIZE_K < k) ? bf16_to_fp32(src_row[k_start + j + PACK_SIZE_K]) : 0.0f;
              int8_t b0 = static_cast<int8_t>(std::nearbyintf(f0 * inv_16) * 16.0f);
              int8_t b1 = static_cast<int8_t>(std::nearbyintf(f1 * inv_16) * 16.0f);
              b_bytes[blk_off + j] = static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
            }
          }
#endif
        }
      }
    }

    void from_mat(float *src, int ith, int nth, int n_new = -1, bool if_pack = false) {  // CHECK: nth has no usage
      if (!if_pack && !this->if_pack) throw std::runtime_error("from mat for buffer should be packed");
      if (n_new > 0) {
        n = n_new;  // 如果 n_new 大于 0，则使用 n_new
      }
      auto [n_start, n_end] = split_range_n(n, ith, nth);
      int n_block_begin = n_start;
      int n_block_size = n_end - n_block_begin;
      if (n_block_size <= 0 || k <= 0) {
        return;
      }
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < N_STEP && n_begin + i < n_block_size; i++) {
          const int row = n_block_begin + n_begin + i;
          const size_t split_n = static_cast<size_t>(row) / PACK_SIZE_N;
          const size_t n_idx = static_cast<size_t>(row) % PACK_SIZE_N;
          const float *src_row = src + static_cast<size_t>(row) * k;
          int8_t *b_bytes = reinterpret_cast<int8_t *>(b);
          int8_t *dst_row_base = b_bytes + static_cast<size_t>(n_block_begin) * k / 2 + split_n * PACK_SIZE_N * k / 2 +
                                 n_idx * PACK_SIZE_K;
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
          detail::quantize_int4_fp32_row_avx512(src_row, dst_row_base, k, PACK_SIZE_N, PACK_SIZE_K, d + row);
#elif defined(__AVX2__) && defined(__FMA__)
          detail::quantize_int4_fp32_row_avx2(src_row, dst_row_base, k, PACK_SIZE_N, PACK_SIZE_K, d + row);
#else
          float amax = 0;
          for (int j = 0; j < k; j++) {
            float f = src_row[j];
            f = f < 0 ? -f : f;
            if (f > amax) {
              amax = f;
            }
          }
          const float scale = amax / 112.0f;
          detail::store_scale_safe(d + row, scale);
          const float inv_16 = detail::safe_reciprocal(scale * 16.0f);
          const size_t tile_stride = static_cast<size_t>(PACK_SIZE_N) * static_cast<size_t>(PACK_SIZE_K);
          for (int k_start = 0; k_start < k; k_start += (PACK_SIZE_K * 2)) {
            const size_t blk_off = static_cast<size_t>(dst_row_base - b_bytes) +
                                   static_cast<size_t>(k_start / (PACK_SIZE_K * 2)) * tile_stride;
            for (int j = 0; j < PACK_SIZE_K && k_start + j < k; j++) {
              float f0 = src_row[k_start + j];
              float f1 = (k_start + j + PACK_SIZE_K < k) ? src_row[k_start + j + PACK_SIZE_K] : 0.0f;
              int8_t b0 = static_cast<int8_t>(std::nearbyintf(f0 * inv_16) * 16.0f);
              int8_t b1 = static_cast<int8_t>(std::nearbyintf(f1 * inv_16) * 16.0f);
              b_bytes[blk_off + j] = static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
            }
          }
#endif
        }
      }
    }

    float *get_scale(int n, int n_begin) { return d + n_begin; }
  };
  /* 将 buffer A 转为 buffer B, [m,k](row major) -> [k,n](column major) (n = m)
    而量化部分没变化，直接 buffer A 的 d = buffer B 的 d，校验 m 和 n 以及 k是否相等，才能转换
  */
  static void convert_buffer_a_to_buffer_b(BufferA *ba, BufferB *bb) {
    if (bb->n != ba->max_m || bb->k != ba->k || bb->if_pack != ba->if_pack) {
      throw std::runtime_error(
          "BufferA and BufferB dimensions do not match for conversion, or they are not the same pack.");
    }
    throw std::runtime_error("int4 not support convert");
    // bb->b = ba->a;
    // bb->d = ba->d;
  }

  static void convert_buffer_b_to_buffer_a(BufferB *bb, BufferA *ba) {
    if (ba->max_m != bb->n || ba->k != bb->k || ba->if_pack != bb->if_pack) {
      throw std::runtime_error(
          "BufferB and BufferA dimensions do not match for conversion, or they are not the same pack.");
    }
    throw std::runtime_error("int4 not support convert");

    // ba->a = bb->b;
    // ba->d = bb->d;
  }
  // 改变当前 C 的 view
  static void change_view(BufferC *c_src, BufferC *c_dst) {
    if (c_src->max_m != c_dst->n || c_src->n != c_dst->max_m || c_src->if_row_major == c_dst->if_row_major) {
      throw std::runtime_error("C buffer size mismatch or they are the same major");
    }
    throw std::runtime_error("int4 not support convert");

    // c_dst->c = c_src->c;
  }
  // 此函数作用是，对 int32结果的 c 矩阵应用 A和 B 矩阵的scale（反量化）
  // 这里的 c 矩阵是 m * n 的矩阵，存储在 c 中, 是行主序的 (row major)
  // A 矩阵是 m * k 的矩阵，按照行量化，其 scale 是 d 是 m 维度的，对应每一行的量化系数
  // B 矩阵是 k * n 的矩阵，按照列量化，其 scale 是 d 是 n 维度的，对应每一列的量化系数
  // C 的第 i 行第 j 列的缩放值就是 A 的第 i 行的缩放值 * B 的第 j 列的缩放值
  static void apply_scale(int m, int n, float *c, BufferA *ba, BufferB *bb, BufferC *bc) {
    detail::apply_scale_2d(c, n, ba->d, bb->d, bc->c, 0, m, 0, n, true, 0, 0);
  }
  // 对第二个维度分块的 apply scale
  static void apply_scale(int m, int n, float *c, BufferA *ba, BufferB *bb, BufferC *bc, int ith, int nth, int block) {
    auto [n_start, n_end] = split_range_n_block(n, ith, nth, block);
    detail::apply_scale_2d(c, n, ba->d, bb->d, bc->c, 0, m, n_start, n_end, true, 0, 0);
  }
  // 两个维度均有分块的 apply scale
  // C 矩阵区分是 row major 还是 column major
  static void apply_scale(float *c, int ldc, BufferA *ba, BufferB *bb, BufferC *bc, int m_start, int m_end, int n_start,
                          int n_end, bool if_row_major = true, long long c_row_idx_offset = 0,
                          long long c_col_idx_offset = 0) {
    detail::apply_scale_2d(c, ldc, ba->d, bb->d, bc->c, m_start, m_end, n_start, n_end, if_row_major, c_row_idx_offset,
                           c_col_idx_offset);
  }

  // 两个维度均有分块的 apply scale
  // C 矩阵区分是 row major 还是 column major
  static void apply_scale(float *c, int ldc, BufferA *ba, BufferB *bb, int32_t *bc, int m_start, int m_end, int n_start,
                          int n_end, bool if_row_major = true, long long c_row_idx_offset = 0,
                          long long c_col_idx_offset = 0) {
    detail::apply_scale_2d(c, ldc, ba->d, bb->d, bc, m_start, m_end, n_start, n_end, if_row_major, c_row_idx_offset,
                           c_col_idx_offset);
  }
};

}  // namespace moe_kernel

#endif