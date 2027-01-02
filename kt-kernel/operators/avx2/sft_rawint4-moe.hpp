/**
 * @file sft_rawint4-moe.hpp
 * @brief AVX2 tier of the signed group-32 RAWINT4 routed-expert LoRA SFT part
 *        (frozen packed-int4 base, LoRA on gate/up/down), the per-NUMA class
 *        behind TP_MOE_SFT<...> on machines without AMX (Zen 2/3, older Xeons).
 *
 * Mirrors the semantics of the AMX part in operators/amx/sft-k2-moe.hpp
 * (AMX_K2_SFT_MOE_TP) for the RAWINT4 backend: base projections through the
 * AVX2 RAWINT4 GEMM of rawint4-moe.hpp, LoRA added before the optional
 * SwiGLU clamp, base dX straight from the packed weights (no transposed
 * copy), authoritative LoRA gradients written in the layouts TP_MOE_SFT
 * expects (bf16 slices for gate/up B and down A, sparse FP32 partials for
 * gate/up A and down B).
 *
 * Structure follows the AVX2 MXFP4 SFT part in sft_mxfp4-moe.hpp; the small
 * dense kernels live in namespace sft_rawint4 so this header can coexist
 * with sft_mxfp4-moe.hpp in one translation unit.
 *
 * SPDX-License-Identifier: Apache-2.0
 */
#ifndef CPUINFER_OPERATOR_AVX2_SFT_RAW_INT4_MOE_H
#define CPUINFER_OPERATOR_AVX2_SFT_RAW_INT4_MOE_H

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../cpu_backend/worker_pool.h"
#include "../common.hpp"
#include "../sft_profile.hpp"
#include "avx2_bf16_utils.hpp"
#include "rawint4-moe.hpp"

namespace avx2 {
namespace sft_rawint4 {

// ---------------------------------------------------------------------------
// Small dense kernels (FP32 accumulate) used by the LoRA path and the glue.
// All take an (ith, nth) split of their leading output dimension so they run
// under the worker pool.
// ---------------------------------------------------------------------------

// Exact IEEE-754 upper/lower 16-bit LUTs for signed int4 (nibble - 8) in [-8, +7].
alignas(64) static constexpr uint8_t kRawInt4Lo16[16] = {
    0x00, 0xE0, 0xC0, 0xA0, 0x80, 0x40, 0x00, 0x80, 0x00, 0x80, 0x00, 0x40, 0x80, 0xA0, 0xC0, 0xE0};
alignas(64) static constexpr uint8_t kRawInt4Hi16[16] = {
    0xC1, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xC0, 0xBF, 0x00, 0x3F, 0x40, 0x40, 0x40, 0x40, 0x40, 0x40};

// Exact in-register AVX2 un-permute for the 32-lane vpshufb decode layout.
static inline __attribute__((always_inline)) void store_kperm32_avx2(float* __restrict dst, __m256 w0, __m256 w1,
                                                                     __m256 w2, __m256 w3) {
  const __m256 lo02 = _mm256_unpacklo_ps(w0, w2);
  const __m256 hi02 = _mm256_unpackhi_ps(w0, w2);
  const __m256 lo13 = _mm256_unpacklo_ps(w1, w3);
  const __m256 hi13 = _mm256_unpackhi_ps(w1, w3);
  const __m256 p0 = _mm256_shuffle_ps(lo02, hi02, 0x88);
  const __m256 p1 = _mm256_shuffle_ps(lo02, hi02, 0xDD);
  const __m256 p2 = _mm256_shuffle_ps(lo13, hi13, 0x88);
  const __m256 p3 = _mm256_shuffle_ps(lo13, hi13, 0xDD);
  const __m256i pidx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  _mm256_storeu_ps(dst + 0, _mm256_permutevar8x32_ps(p0, pidx));
  _mm256_storeu_ps(dst + 8, _mm256_permutevar8x32_ps(p2, pidx));
  _mm256_storeu_ps(dst + 16, _mm256_permutevar8x32_ps(p1, pidx));
  _mm256_storeu_ps(dst + 24, _mm256_permutevar8x32_ps(p3, pidx));
}

__attribute__((noinline, target("avx2,fma,f16c"))) static inline void decode_panel_split16(
    int nc, int nb, int g, int group_count, size_t row_bytes, const uint8_t* __restrict wb,
    const float* __restrict wd, float* __restrict wp0, float* __restrict wp1) {
  const __m256i zero256 = _mm256_setzero_si256();
  const __m128i nib_mask = _mm_set1_epi8(0x0F);
  const size_t g_off = (size_t)g * 16;
  const __m256i lut_lo256 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kRawInt4Lo16));
  const __m256i lut_hi256 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kRawInt4Hi16));
  const __m256i pidx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const uint8_t* bp = wb + (size_t)nb * row_bytes + g_off;
  const float* dp = wd + (size_t)nb * group_count + g;
  for (int r = 0; r < nc; r++, bp += row_bytes, dp += group_count) {
    const __m256 sc = _mm256_set1_ps(dp[0]);
    const __m128i raw = _mm_loadu_si128((const __m128i*)bp);
    const __m256i v = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask), _mm_and_si128(raw, nib_mask));
    const __m256i bl = _mm256_shuffle_epi8(lut_lo256, v);
    const __m256i bh = _mm256_shuffle_epi8(lut_hi256, v);
    const __m256i u16a = _mm256_unpacklo_epi8(bl, bh);
    const __m256i u16b = _mm256_unpackhi_epi8(bl, bh);
    const __m256 w0 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16a)), sc);
    const __m256 w1 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16a)), sc);
    const __m256 w2 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16b)), sc);
    const __m256 w3 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16b)), sc);
    const __m256 lo02 = _mm256_unpacklo_ps(w0, w2), hi02 = _mm256_unpackhi_ps(w0, w2);
    const __m256 lo13 = _mm256_unpacklo_ps(w1, w3), hi13 = _mm256_unpackhi_ps(w1, w3);
    const __m256 p0 = _mm256_shuffle_ps(lo02, hi02, 0x88), p1 = _mm256_shuffle_ps(lo02, hi02, 0xDD);
    const __m256 p2 = _mm256_shuffle_ps(lo13, hi13, 0x88), p3 = _mm256_shuffle_ps(lo13, hi13, 0xDD);
    _mm256_storeu_ps(wp0 + (size_t)r * 16 + 0, _mm256_permutevar8x32_ps(p0, pidx));
    _mm256_storeu_ps(wp0 + (size_t)r * 16 + 8, _mm256_permutevar8x32_ps(p2, pidx));
    _mm256_storeu_ps(wp1 + (size_t)r * 16 + 0, _mm256_permutevar8x32_ps(p1, pidx));
    _mm256_storeu_ps(wp1 + (size_t)r * 16 + 8, _mm256_permutevar8x32_ps(p3, pidx));
  }
}

template <bool Accum>
__attribute__((noinline, target("avx2,fma,f16c"))) static void gemm_panel_8x16(int nc, int n, int ldx,
                                                                               const float* __restrict dy,
                                                                               const float* __restrict wp,
                                                                               float* __restrict dx) {
  __m256 a00 = Accum ? _mm256_loadu_ps(dx + 0 * ldx + 0) : _mm256_setzero_ps();
  __m256 a01 = Accum ? _mm256_loadu_ps(dx + 0 * ldx + 8) : _mm256_setzero_ps();
  __m256 a10 = Accum ? _mm256_loadu_ps(dx + 1 * ldx + 0) : _mm256_setzero_ps();
  __m256 a11 = Accum ? _mm256_loadu_ps(dx + 1 * ldx + 8) : _mm256_setzero_ps();
  __m256 a20 = Accum ? _mm256_loadu_ps(dx + 2 * ldx + 0) : _mm256_setzero_ps();
  __m256 a21 = Accum ? _mm256_loadu_ps(dx + 2 * ldx + 8) : _mm256_setzero_ps();
  __m256 a30 = Accum ? _mm256_loadu_ps(dx + 3 * ldx + 0) : _mm256_setzero_ps();
  __m256 a31 = Accum ? _mm256_loadu_ps(dx + 3 * ldx + 8) : _mm256_setzero_ps();
  __m256 a40 = Accum ? _mm256_loadu_ps(dx + 4 * ldx + 0) : _mm256_setzero_ps();
  __m256 a41 = Accum ? _mm256_loadu_ps(dx + 4 * ldx + 8) : _mm256_setzero_ps();
  __m256 a50 = Accum ? _mm256_loadu_ps(dx + 5 * ldx + 0) : _mm256_setzero_ps();
  __m256 a51 = Accum ? _mm256_loadu_ps(dx + 5 * ldx + 8) : _mm256_setzero_ps();
  __m256 a60 = Accum ? _mm256_loadu_ps(dx + 6 * ldx + 0) : _mm256_setzero_ps();
  __m256 a61 = Accum ? _mm256_loadu_ps(dx + 6 * ldx + 8) : _mm256_setzero_ps();
  __m256 a70 = Accum ? _mm256_loadu_ps(dx + 7 * ldx + 0) : _mm256_setzero_ps();
  __m256 a71 = Accum ? _mm256_loadu_ps(dx + 7 * ldx + 8) : _mm256_setzero_ps();
  const float* y0 = dy + 0 * n;
  const float* y1 = dy + 1 * n;
  const float* y2 = dy + 2 * n;
  const float* y3 = dy + 3 * n;
  const float* y4 = dy + 4 * n;
  const float* y5 = dy + 5 * n;
  const float* y6 = dy + 6 * n;
  const float* y7 = dy + 7 * n;
  for (int r = 0; r < nc; r++) {
    const __m256 w0 = _mm256_load_ps(wp + (size_t)r * 16 + 0);
    const __m256 w1 = _mm256_load_ps(wp + (size_t)r * 16 + 8);
    __m256 c;
    c = _mm256_broadcast_ss(y0 + r); a00 = _mm256_fmadd_ps(c, w0, a00); a01 = _mm256_fmadd_ps(c, w1, a01);
    c = _mm256_broadcast_ss(y1 + r); a10 = _mm256_fmadd_ps(c, w0, a10); a11 = _mm256_fmadd_ps(c, w1, a11);
    c = _mm256_broadcast_ss(y2 + r); a20 = _mm256_fmadd_ps(c, w0, a20); a21 = _mm256_fmadd_ps(c, w1, a21);
    c = _mm256_broadcast_ss(y3 + r); a30 = _mm256_fmadd_ps(c, w0, a30); a31 = _mm256_fmadd_ps(c, w1, a31);
    c = _mm256_broadcast_ss(y4 + r); a40 = _mm256_fmadd_ps(c, w0, a40); a41 = _mm256_fmadd_ps(c, w1, a41);
    c = _mm256_broadcast_ss(y5 + r); a50 = _mm256_fmadd_ps(c, w0, a50); a51 = _mm256_fmadd_ps(c, w1, a51);
    c = _mm256_broadcast_ss(y6 + r); a60 = _mm256_fmadd_ps(c, w0, a60); a61 = _mm256_fmadd_ps(c, w1, a61);
    c = _mm256_broadcast_ss(y7 + r); a70 = _mm256_fmadd_ps(c, w0, a70); a71 = _mm256_fmadd_ps(c, w1, a71);
  }
  _mm256_storeu_ps(dx + 0 * ldx + 0, a00); _mm256_storeu_ps(dx + 0 * ldx + 8, a01);
  _mm256_storeu_ps(dx + 1 * ldx + 0, a10); _mm256_storeu_ps(dx + 1 * ldx + 8, a11);
  _mm256_storeu_ps(dx + 2 * ldx + 0, a20); _mm256_storeu_ps(dx + 2 * ldx + 8, a21);
  _mm256_storeu_ps(dx + 3 * ldx + 0, a30); _mm256_storeu_ps(dx + 3 * ldx + 8, a31);
  _mm256_storeu_ps(dx + 4 * ldx + 0, a40); _mm256_storeu_ps(dx + 4 * ldx + 8, a41);
  _mm256_storeu_ps(dx + 5 * ldx + 0, a50); _mm256_storeu_ps(dx + 5 * ldx + 8, a51);
  _mm256_storeu_ps(dx + 6 * ldx + 0, a60); _mm256_storeu_ps(dx + 6 * ldx + 8, a61);
  _mm256_storeu_ps(dx + 7 * ldx + 0, a70); _mm256_storeu_ps(dx + 7 * ldx + 8, a71);
}

template <bool Accum>
__attribute__((noinline, target("avx2,fma,f16c"))) static void gemm_panel_4x16(int nc, int n, int ldx,
                                                                               const float* __restrict dy,
                                                                               const float* __restrict wp,
                                                                               float* __restrict dx) {
  __m256 a00 = Accum ? _mm256_loadu_ps(dx + 0 * ldx + 0) : _mm256_setzero_ps();
  __m256 a01 = Accum ? _mm256_loadu_ps(dx + 0 * ldx + 8) : _mm256_setzero_ps();
  __m256 a10 = Accum ? _mm256_loadu_ps(dx + 1 * ldx + 0) : _mm256_setzero_ps();
  __m256 a11 = Accum ? _mm256_loadu_ps(dx + 1 * ldx + 8) : _mm256_setzero_ps();
  __m256 a20 = Accum ? _mm256_loadu_ps(dx + 2 * ldx + 0) : _mm256_setzero_ps();
  __m256 a21 = Accum ? _mm256_loadu_ps(dx + 2 * ldx + 8) : _mm256_setzero_ps();
  __m256 a30 = Accum ? _mm256_loadu_ps(dx + 3 * ldx + 0) : _mm256_setzero_ps();
  __m256 a31 = Accum ? _mm256_loadu_ps(dx + 3 * ldx + 8) : _mm256_setzero_ps();
  const float* y0 = dy + 0 * n;
  const float* y1 = dy + 1 * n;
  const float* y2 = dy + 2 * n;
  const float* y3 = dy + 3 * n;
  for (int r = 0; r < nc; r++) {
    const __m256 w0 = _mm256_load_ps(wp + (size_t)r * 16 + 0);
    const __m256 w1 = _mm256_load_ps(wp + (size_t)r * 16 + 8);
    __m256 c;
    c = _mm256_broadcast_ss(y0 + r); a00 = _mm256_fmadd_ps(c, w0, a00); a01 = _mm256_fmadd_ps(c, w1, a01);
    c = _mm256_broadcast_ss(y1 + r); a10 = _mm256_fmadd_ps(c, w0, a10); a11 = _mm256_fmadd_ps(c, w1, a11);
    c = _mm256_broadcast_ss(y2 + r); a20 = _mm256_fmadd_ps(c, w0, a20); a21 = _mm256_fmadd_ps(c, w1, a21);
    c = _mm256_broadcast_ss(y3 + r); a30 = _mm256_fmadd_ps(c, w0, a30); a31 = _mm256_fmadd_ps(c, w1, a31);
  }
  _mm256_storeu_ps(dx + 0 * ldx + 0, a00); _mm256_storeu_ps(dx + 0 * ldx + 8, a01);
  _mm256_storeu_ps(dx + 1 * ldx + 0, a10); _mm256_storeu_ps(dx + 1 * ldx + 8, a11);
  _mm256_storeu_ps(dx + 2 * ldx + 0, a20); _mm256_storeu_ps(dx + 2 * ldx + 8, a21);
  _mm256_storeu_ps(dx + 3 * ldx + 0, a30); _mm256_storeu_ps(dx + 3 * ldx + 8, a31);
}

template <bool Accum>
__attribute__((noinline, target("avx2,fma,f16c"))) static void gemm_panel_2x16(int nc, int n, int ldx,
                                                                               const float* __restrict dy,
                                                                               const float* __restrict wp,
                                                                               float* __restrict dx) {
  __m256 a00 = Accum ? _mm256_loadu_ps(dx + 0 * ldx + 0) : _mm256_setzero_ps();
  __m256 a01 = Accum ? _mm256_loadu_ps(dx + 0 * ldx + 8) : _mm256_setzero_ps();
  __m256 a10 = Accum ? _mm256_loadu_ps(dx + 1 * ldx + 0) : _mm256_setzero_ps();
  __m256 a11 = Accum ? _mm256_loadu_ps(dx + 1 * ldx + 8) : _mm256_setzero_ps();
  const float* y0 = dy;
  const float* y1 = dy + n;
  for (int r = 0; r < nc; r++) {
    const __m256 w0 = _mm256_load_ps(wp + (size_t)r * 16 + 0);
    const __m256 w1 = _mm256_load_ps(wp + (size_t)r * 16 + 8);
    __m256 c0 = _mm256_broadcast_ss(y0 + r), c1 = _mm256_broadcast_ss(y1 + r);
    a00 = _mm256_fmadd_ps(c0, w0, a00); a01 = _mm256_fmadd_ps(c0, w1, a01);
    a10 = _mm256_fmadd_ps(c1, w0, a10); a11 = _mm256_fmadd_ps(c1, w1, a11);
  }
  _mm256_storeu_ps(dx + 0 * ldx + 0, a00); _mm256_storeu_ps(dx + 0 * ldx + 8, a01);
  _mm256_storeu_ps(dx + 1 * ldx + 0, a10); _mm256_storeu_ps(dx + 1 * ldx + 8, a11);
}

template <bool Accum>
__attribute__((noinline, target("avx2,fma,f16c"))) static void gemm_panel_1x16(int nc, const float* __restrict dy,
                                                                               const float* __restrict wp,
                                                                               float* __restrict dx) {
  __m256 a0 = Accum ? _mm256_loadu_ps(dx + 0) : _mm256_setzero_ps();
  __m256 a1 = Accum ? _mm256_loadu_ps(dx + 8) : _mm256_setzero_ps();
  for (int r = 0; r < nc; r++) {
    __m256 c = _mm256_broadcast_ss(dy + r);
    a0 = _mm256_fmadd_ps(c, _mm256_load_ps(wp + (size_t)r * 16 + 0), a0);
    a1 = _mm256_fmadd_ps(c, _mm256_load_ps(wp + (size_t)r * 16 + 8), a1);
  }
  _mm256_storeu_ps(dx + 0, a0);
  _mm256_storeu_ps(dx + 8, a1);
}

template <bool Accum>
__attribute__((noinline, target("avx2,fma,f16c"))) static void sft_dx_direct_m1_g2(
    int n, int k, const float* __restrict dy, const uint8_t* __restrict wb, const float* __restrict wd,
    float* __restrict dx, int g0, int g1) {
  const int group_count = k / 32;
  const size_t row_bytes = (size_t)k / 2;
  const __m256i zero256 = _mm256_setzero_si256();
  const __m128i nib_mask = _mm_set1_epi8(0x0F);
  const __m256i lut_lo256 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kRawInt4Lo16));
  const __m256i lut_hi256 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kRawInt4Hi16));
  auto dec_fma = [&](const __m128i raw, float c_scalar, __m256& x0, __m256& x1, __m256& x2, __m256& x3) {
    const __m256i v =
        _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask), _mm_and_si128(raw, nib_mask));
    const __m256i bl = _mm256_shuffle_epi8(lut_lo256, v);
    const __m256i bh = _mm256_shuffle_epi8(lut_hi256, v);
    const __m256i u16a = _mm256_unpacklo_epi8(bl, bh), u16b = _mm256_unpackhi_epi8(bl, bh);
    const __m256 c = _mm256_set1_ps(c_scalar);
    x0 = _mm256_fmadd_ps(c, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16a)), x0);
    x1 = _mm256_fmadd_ps(c, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16a)), x1);
    x2 = _mm256_fmadd_ps(c, _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16b)), x2);
    x3 = _mm256_fmadd_ps(c, _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16b)), x3);
  };
  auto store_row = [&](float* dst, __m256 v0, __m256 v1, __m256 v2, __m256 v3) {
    if constexpr (Accum) {
      alignas(32) float tmp[32];
      store_kperm32_avx2(tmp, v0, v1, v2, v3);
      for (int q = 0; q < 32; q += 8)
        _mm256_storeu_ps(dst + q, _mm256_add_ps(_mm256_loadu_ps(dst + q), _mm256_load_ps(tmp + q)));
    } else {
      store_kperm32_avx2(dst, v0, v1, v2, v3);
    }
  };
  int g = g0;
  for (; g + 2 <= g1; g += 2) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps(), b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
    const uint8_t* bp = wb + (size_t)g * 16;
    const float* dp = wd + g;
    for (int ni = 0; ni < n; ni++, bp += row_bytes, dp += group_count) {
      if (ni + 4 < n) _mm_prefetch((const char*)(bp + 4 * row_bytes), _MM_HINT_T0);
      const float y = dy[ni];
      const __m256i r01 = _mm256_loadu_si256((const __m256i*)bp);
      dec_fma(_mm256_castsi256_si128(r01), y * dp[0], a0, a1, a2, a3);
      dec_fma(_mm256_extracti128_si256(r01, 1), y * dp[1], b0, b1, b2, b3);
    }
    store_row(dx + (size_t)(g + 0) * 32, a0, a1, a2, a3);
    store_row(dx + (size_t)(g + 1) * 32, b0, b1, b2, b3);
  }
  if (g < g1) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const uint8_t* bp = wb + (size_t)g * 16;
    const float* dp = wd + g;
    for (int ni = 0; ni < n; ni++, bp += row_bytes, dp += group_count) {
      if (ni + 4 < n) _mm_prefetch((const char*)(bp + 4 * row_bytes), _MM_HINT_T0);
      dec_fma(_mm_loadu_si128((const __m128i*)bp), dy[ni] * dp[0], a0, a1, a2, a3);
    }
    store_row(dx + (size_t)g * 32, a0, a1, a2, a3);
  }
}

template <int TB, bool Accum>
__attribute__((noinline, target("avx2,fma,f16c"))) static void sft_dx_direct_tb(
    int n, int k, const float* __restrict dy, const uint8_t* __restrict wb, const float* __restrict wd,
    float* __restrict dx, int g0, int g1) {
  const int group_count = k / 32;
  const size_t row_bytes = (size_t)k / 2;
  const __m256i zero256 = _mm256_setzero_si256();
  const __m128i nib_mask = _mm_set1_epi8(0x0F);
  const __m256i lut_lo256 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kRawInt4Lo16));
  const __m256i lut_hi256 = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kRawInt4Hi16));
  for (int g = g0; g < g1; g++) {
    if constexpr (TB == 8) {
      alignas(32) float acc[8][32];
      for (int t = 0; t < 8; t++) {
        const __m256 z = _mm256_setzero_ps();
        _mm256_store_ps(acc[t] + 0, z);
        _mm256_store_ps(acc[t] + 8, z);
        _mm256_store_ps(acc[t] + 16, z);
        _mm256_store_ps(acc[t] + 24, z);
      }
      const uint8_t* bp = wb + (size_t)g * 16;
      const float* dp = wd + g;
      const float* yp = dy;
      for (int ni = 0; ni < n; ni++, bp += row_bytes, dp += group_count, yp++) {
        const __m128i raw = _mm_loadu_si128((const __m128i*)bp);
        const __m256i v =
            _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask), _mm_and_si128(raw, nib_mask));
        const __m256i bl = _mm256_shuffle_epi8(lut_lo256, v);
        const __m256i bh = _mm256_shuffle_epi8(lut_hi256, v);
        const __m256i u16a = _mm256_unpacklo_epi8(bl, bh), u16b = _mm256_unpackhi_epi8(bl, bh);
        const __m256 w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16a));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16a));
        const __m256 w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16b));
        const __m256 w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16b));
        const float s = dp[0];
        for (int t = 0; t < 8; t++) {
          const __m256 c = _mm256_set1_ps(yp[(size_t)t * n] * s);
          float* p = acc[t];
          _mm256_store_ps(p + 0, _mm256_fmadd_ps(c, w0, _mm256_load_ps(p + 0)));
          _mm256_store_ps(p + 8, _mm256_fmadd_ps(c, w1, _mm256_load_ps(p + 8)));
          _mm256_store_ps(p + 16, _mm256_fmadd_ps(c, w2, _mm256_load_ps(p + 16)));
          _mm256_store_ps(p + 24, _mm256_fmadd_ps(c, w3, _mm256_load_ps(p + 24)));
        }
      }
      for (int t = 0; t < 8; t++) {
        float* dst = dx + (size_t)t * k + (size_t)g * 32;
        const __m256 v0 = _mm256_load_ps(acc[t] + 0), v1 = _mm256_load_ps(acc[t] + 8);
        const __m256 v2 = _mm256_load_ps(acc[t] + 16), v3 = _mm256_load_ps(acc[t] + 24);
        if constexpr (Accum) {
          alignas(32) float tmp[32];
          store_kperm32_avx2(tmp, v0, v1, v2, v3);
          for (int q = 0; q < 32; q += 8)
            _mm256_storeu_ps(dst + q, _mm256_add_ps(_mm256_loadu_ps(dst + q), _mm256_load_ps(tmp + q)));
        } else {
          store_kperm32_avx2(dst, v0, v1, v2, v3);
        }
      }
      continue;
    }
    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps(), a03 = _mm256_setzero_ps();
    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps(), a13 = _mm256_setzero_ps();
    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps(), a23 = _mm256_setzero_ps();
    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps(), a33 = _mm256_setzero_ps();
    __m256 a40 = _mm256_setzero_ps(), a41 = _mm256_setzero_ps(), a42 = _mm256_setzero_ps(), a43 = _mm256_setzero_ps();
    __m256 a50 = _mm256_setzero_ps(), a51 = _mm256_setzero_ps(), a52 = _mm256_setzero_ps(), a53 = _mm256_setzero_ps();
    __m256 a60 = _mm256_setzero_ps(), a61 = _mm256_setzero_ps(), a62 = _mm256_setzero_ps(), a63 = _mm256_setzero_ps();
    __m256 a70 = _mm256_setzero_ps(), a71 = _mm256_setzero_ps(), a72 = _mm256_setzero_ps(), a73 = _mm256_setzero_ps();
    const uint8_t* bp = wb + (size_t)g * 16;
    const float* dp = wd + g;
    const float* yp = dy;
    for (int ni = 0; ni < n; ni++, bp += row_bytes, dp += group_count, yp++) {
      const __m128i raw = _mm_loadu_si128((const __m128i*)bp);
      const __m256i v =
          _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), nib_mask), _mm_and_si128(raw, nib_mask));
      const __m256i bl = _mm256_shuffle_epi8(lut_lo256, v);
      const __m256i bh = _mm256_shuffle_epi8(lut_hi256, v);
      const __m256i u16a = _mm256_unpacklo_epi8(bl, bh), u16b = _mm256_unpackhi_epi8(bl, bh);
      const __m256 w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16a));
      const __m256 w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16a));
      const __m256 w2 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(zero256, u16b));
      const __m256 w3 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(zero256, u16b));
      const float s = dp[0];
      __m256 c;
      c = _mm256_set1_ps(yp[0 * n] * s); a00 = _mm256_fmadd_ps(c, w0, a00); a01 = _mm256_fmadd_ps(c, w1, a01); a02 = _mm256_fmadd_ps(c, w2, a02); a03 = _mm256_fmadd_ps(c, w3, a03);
      if constexpr (TB >= 2) { c = _mm256_set1_ps(yp[1 * n] * s); a10 = _mm256_fmadd_ps(c, w0, a10); a11 = _mm256_fmadd_ps(c, w1, a11); a12 = _mm256_fmadd_ps(c, w2, a12); a13 = _mm256_fmadd_ps(c, w3, a13); }
      if constexpr (TB >= 3) { c = _mm256_set1_ps(yp[2 * n] * s); a20 = _mm256_fmadd_ps(c, w0, a20); a21 = _mm256_fmadd_ps(c, w1, a21); a22 = _mm256_fmadd_ps(c, w2, a22); a23 = _mm256_fmadd_ps(c, w3, a23); }
      if constexpr (TB >= 4) { c = _mm256_set1_ps(yp[3 * n] * s); a30 = _mm256_fmadd_ps(c, w0, a30); a31 = _mm256_fmadd_ps(c, w1, a31); a32 = _mm256_fmadd_ps(c, w2, a32); a33 = _mm256_fmadd_ps(c, w3, a33); }
      if constexpr (TB >= 5) { c = _mm256_set1_ps(yp[4 * n] * s); a40 = _mm256_fmadd_ps(c, w0, a40); a41 = _mm256_fmadd_ps(c, w1, a41); a42 = _mm256_fmadd_ps(c, w2, a42); a43 = _mm256_fmadd_ps(c, w3, a43); }
      if constexpr (TB >= 6) { c = _mm256_set1_ps(yp[5 * n] * s); a50 = _mm256_fmadd_ps(c, w0, a50); a51 = _mm256_fmadd_ps(c, w1, a51); a52 = _mm256_fmadd_ps(c, w2, a52); a53 = _mm256_fmadd_ps(c, w3, a53); }
      if constexpr (TB >= 7) { c = _mm256_set1_ps(yp[6 * n] * s); a60 = _mm256_fmadd_ps(c, w0, a60); a61 = _mm256_fmadd_ps(c, w1, a61); a62 = _mm256_fmadd_ps(c, w2, a62); a63 = _mm256_fmadd_ps(c, w3, a63); }
      if constexpr (TB >= 8) { c = _mm256_set1_ps(yp[7 * n] * s); a70 = _mm256_fmadd_ps(c, w0, a70); a71 = _mm256_fmadd_ps(c, w1, a71); a72 = _mm256_fmadd_ps(c, w2, a72); a73 = _mm256_fmadd_ps(c, w3, a73); }
    }
    auto store_row = [&](float* dst, __m256 v0, __m256 v1, __m256 v2, __m256 v3) {
      if constexpr (Accum) {
        alignas(32) float tmp[32];
        store_kperm32_avx2(tmp, v0, v1, v2, v3);
        for (int q = 0; q < 32; q += 8)
          _mm256_storeu_ps(dst + q, _mm256_add_ps(_mm256_loadu_ps(dst + q), _mm256_load_ps(tmp + q)));
      } else {
        store_kperm32_avx2(dst, v0, v1, v2, v3);
      }
    };
    store_row(dx + 0 * k + g * 32, a00, a01, a02, a03);
    if constexpr (TB >= 2) store_row(dx + 1 * k + g * 32, a10, a11, a12, a13);
    if constexpr (TB >= 3) store_row(dx + 2 * k + g * 32, a20, a21, a22, a23);
    if constexpr (TB >= 4) store_row(dx + 3 * k + g * 32, a30, a31, a32, a33);
    if constexpr (TB >= 5) store_row(dx + 4 * k + g * 32, a40, a41, a42, a43);
    if constexpr (TB >= 6) store_row(dx + 5 * k + g * 32, a50, a51, a52, a53);
    if constexpr (TB >= 7) store_row(dx + 6 * k + g * 32, a60, a61, a62, a63);
    if constexpr (TB >= 8) store_row(dx + 7 * k + g * 32, a70, a71, a72, a73);
  }
}

template <bool Accum>
static inline void sft_dx_rawint4_impl(int m, int n, int k, const float* __restrict dy, const uint8_t* __restrict wb,
                                       const float* __restrict wd, float* __restrict dx, int g0, int g1) {
  constexpr int NB = 128;
  if (m == 1) {
    sft_dx_direct_m1_g2<Accum>(n, k, dy, wb, wd, dx, g0, g1);
    return;
  }
  if (m <= 8) {
    switch (m) {
      case 2: sft_dx_direct_tb<2, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      case 3: sft_dx_direct_tb<3, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      case 4: sft_dx_direct_tb<4, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      case 5: sft_dx_direct_tb<5, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      case 6: sft_dx_direct_tb<6, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      case 7: sft_dx_direct_tb<7, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      case 8: sft_dx_direct_tb<8, Accum>(n, k, dy, wb, wd, dx, g0, g1); return;
      default: break;
    }
  }
  const int group_count = k / 32;
  const size_t row_bytes = (size_t)k / 2;
  alignas(32) float wp0[NB * 16], wp1[NB * 16];
  for (int g = g0; g < g1; g++) {
    for (int nb = 0; nb < n; nb += NB) {
      const int nc = std::min(NB, n - nb);
      decode_panel_split16(nc, nb, g, group_count, row_bytes, wb, wd, wp0, wp1);
      auto run_half = [&](float* wp, int col_off) {
        int mb = 0;
        if (nb == 0 && !Accum) {
          for (; mb + 8 <= m; mb += 8)
            gemm_panel_8x16<false>(nc, n, k, dy + (size_t)mb * n, wp, dx + (size_t)mb * k + (size_t)g * 32 + col_off);
          if (mb + 4 <= m) {
            gemm_panel_4x16<false>(nc, n, k, dy + (size_t)mb * n, wp, dx + (size_t)mb * k + (size_t)g * 32 + col_off);
            mb += 4;
          }
          if (mb + 2 <= m) {
            gemm_panel_2x16<false>(nc, n, k, dy + (size_t)mb * n, wp, dx + (size_t)mb * k + (size_t)g * 32 + col_off);
            mb += 2;
          }
          if (mb < m) {
            gemm_panel_1x16<false>(nc, dy + (size_t)mb * n, wp, dx + (size_t)mb * k + (size_t)g * 32 + col_off);
          }
        } else {
          for (; mb + 8 <= m; mb += 8)
            gemm_panel_8x16<true>(nc, n, k, dy + (size_t)mb * n + nb, wp,
                                  dx + (size_t)mb * k + (size_t)g * 32 + col_off);
          if (mb + 4 <= m) {
            gemm_panel_4x16<true>(nc, n, k, dy + (size_t)mb * n + nb, wp,
                                  dx + (size_t)mb * k + (size_t)g * 32 + col_off);
            mb += 4;
          }
          if (mb + 2 <= m) {
            gemm_panel_2x16<true>(nc, n, k, dy + (size_t)mb * n + nb, wp,
                                  dx + (size_t)mb * k + (size_t)g * 32 + col_off);
            mb += 2;
          }
          if (mb < m) {
            gemm_panel_1x16<true>(nc, dy + (size_t)mb * n + nb, wp, dx + (size_t)mb * k + (size_t)g * 32 + col_off);
          }
        }
      };
      run_half(wp0, 0);
      run_half(wp1, 16);
    }
  }
}

// out[m, r] = scale * X[m, k](bf16, row stride ldx) @ A[r, k](bf16)^T; split over m
static inline void sft_gemm_x_at(int m, int k, int r, const ggml_bf16_t* __restrict x, size_t ldx,
                                 const ggml_bf16_t* __restrict a, float scale, float* __restrict out, int ith,
                                 int nth) {
  auto [m0, m1] = split_range(m, ith, nth);
  int mi = m0;
  for (; mi + 4 <= m1; mi += 4) {
    const ggml_bf16_t* x0 = x + (size_t)(mi + 0) * ldx;
    const ggml_bf16_t* x1 = x + (size_t)(mi + 1) * ldx;
    const ggml_bf16_t* x2 = x + (size_t)(mi + 2) * ldx;
    const ggml_bf16_t* x3 = x + (size_t)(mi + 3) * ldx;
    int j = 0;
    for (; j + 4 <= r; j += 4) {
      const ggml_bf16_t* a0 = a + (size_t)(j + 0) * k;
      const ggml_bf16_t* a1 = a + (size_t)(j + 1) * k;
      const ggml_bf16_t* a2 = a + (size_t)(j + 2) * k;
      const ggml_bf16_t* a3 = a + (size_t)(j + 3) * k;
      __m256 c[4][4];
      for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) c[p][q] = _mm256_setzero_ps();
      int ki = 0;
      for (; ki + 8 <= k; ki += 8) {
        __m256 xv0 = load_bf16_to_fp32(x0 + ki), xv1 = load_bf16_to_fp32(x1 + ki);
        __m256 xv2 = load_bf16_to_fp32(x2 + ki), xv3 = load_bf16_to_fp32(x3 + ki);
        __m256 av0 = load_bf16_to_fp32(a0 + ki), av1 = load_bf16_to_fp32(a1 + ki);
        __m256 av2 = load_bf16_to_fp32(a2 + ki), av3 = load_bf16_to_fp32(a3 + ki);
        c[0][0] = _mm256_fmadd_ps(xv0, av0, c[0][0]); c[0][1] = _mm256_fmadd_ps(xv0, av1, c[0][1]);
        c[0][2] = _mm256_fmadd_ps(xv0, av2, c[0][2]); c[0][3] = _mm256_fmadd_ps(xv0, av3, c[0][3]);
        c[1][0] = _mm256_fmadd_ps(xv1, av0, c[1][0]); c[1][1] = _mm256_fmadd_ps(xv1, av1, c[1][1]);
        c[1][2] = _mm256_fmadd_ps(xv1, av2, c[1][2]); c[1][3] = _mm256_fmadd_ps(xv1, av3, c[1][3]);
        c[2][0] = _mm256_fmadd_ps(xv2, av0, c[2][0]); c[2][1] = _mm256_fmadd_ps(xv2, av1, c[2][1]);
        c[2][2] = _mm256_fmadd_ps(xv2, av2, c[2][2]); c[2][3] = _mm256_fmadd_ps(xv2, av3, c[2][3]);
        c[3][0] = _mm256_fmadd_ps(xv3, av0, c[3][0]); c[3][1] = _mm256_fmadd_ps(xv3, av1, c[3][1]);
        c[3][2] = _mm256_fmadd_ps(xv3, av2, c[3][2]); c[3][3] = _mm256_fmadd_ps(xv3, av3, c[3][3]);
      }
      for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) {
          float s = hsum_avx2(c[p][q]);
          const ggml_bf16_t* xr = x + (size_t)(mi + p) * ldx;
          const ggml_bf16_t* ar = a + (size_t)(j + q) * k;
          for (int kt = ki; kt < k; kt++) s += GGML_BF16_TO_FP32(xr[kt]) * GGML_BF16_TO_FP32(ar[kt]);
          out[(size_t)(mi + p) * r + (j + q)] = scale * s;
        }
    }
    for (; j < r; j++) {
      const ggml_bf16_t* ar = a + (size_t)j * k;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      int ki = 0;
      for (; ki + 8 <= k; ki += 8) {
        __m256 av = load_bf16_to_fp32(ar + ki);
        c0 = _mm256_fmadd_ps(load_bf16_to_fp32(x0 + ki), av, c0);
        c1 = _mm256_fmadd_ps(load_bf16_to_fp32(x1 + ki), av, c1);
        c2 = _mm256_fmadd_ps(load_bf16_to_fp32(x2 + ki), av, c2);
        c3 = _mm256_fmadd_ps(load_bf16_to_fp32(x3 + ki), av, c3);
      }
      float s[4] = {hsum_avx2(c0), hsum_avx2(c1), hsum_avx2(c2), hsum_avx2(c3)};
      for (; ki < k; ki++) {
        float av = GGML_BF16_TO_FP32(ar[ki]);
        s[0] += GGML_BF16_TO_FP32(x0[ki]) * av;
        s[1] += GGML_BF16_TO_FP32(x1[ki]) * av;
        s[2] += GGML_BF16_TO_FP32(x2[ki]) * av;
        s[3] += GGML_BF16_TO_FP32(x3[ki]) * av;
      }
      for (int p = 0; p < 4; p++) out[(size_t)(mi + p) * r + j] = scale * s[p];
    }
  }
  for (; mi < m1; mi++) {
    const ggml_bf16_t* xr = x + (size_t)mi * ldx;
    int j = 0;
    for (; j + 4 <= r; j += 4) {
      const ggml_bf16_t* a0 = a + (size_t)(j + 0) * k;
      const ggml_bf16_t* a1 = a + (size_t)(j + 1) * k;
      const ggml_bf16_t* a2 = a + (size_t)(j + 2) * k;
      const ggml_bf16_t* a3 = a + (size_t)(j + 3) * k;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      int ki = 0;
      for (; ki + 8 <= k; ki += 8) {
        __m256 xv = load_bf16_to_fp32(xr + ki);
        c0 = _mm256_fmadd_ps(xv, load_bf16_to_fp32(a0 + ki), c0);
        c1 = _mm256_fmadd_ps(xv, load_bf16_to_fp32(a1 + ki), c1);
        c2 = _mm256_fmadd_ps(xv, load_bf16_to_fp32(a2 + ki), c2);
        c3 = _mm256_fmadd_ps(xv, load_bf16_to_fp32(a3 + ki), c3);
      }
      float s[4] = {hsum_avx2(c0), hsum_avx2(c1), hsum_avx2(c2), hsum_avx2(c3)};
      for (; ki < k; ki++) {
        float xv = GGML_BF16_TO_FP32(xr[ki]);
        s[0] += xv * GGML_BF16_TO_FP32(a0[ki]);
        s[1] += xv * GGML_BF16_TO_FP32(a1[ki]);
        s[2] += xv * GGML_BF16_TO_FP32(a2[ki]);
        s[3] += xv * GGML_BF16_TO_FP32(a3[ki]);
      }
      for (int q = 0; q < 4; q++) out[(size_t)mi * r + (j + q)] = scale * s[q];
    }
    for (; j < r; j++) {
      const ggml_bf16_t* ar = a + (size_t)j * k;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
      int ki = 0;
      for (; ki + 16 <= k; ki += 16) {
        c0 = _mm256_fmadd_ps(load_bf16_to_fp32(xr + ki), load_bf16_to_fp32(ar + ki), c0);
        c1 = _mm256_fmadd_ps(load_bf16_to_fp32(xr + ki + 8), load_bf16_to_fp32(ar + ki + 8), c1);
      }
      float s = hsum_avx2(_mm256_add_ps(c0, c1));
      for (; ki < k; ki++) s += GGML_BF16_TO_FP32(xr[ki]) * GGML_BF16_TO_FP32(ar[ki]);
      out[(size_t)mi * r + j] = scale * s;
    }
  }
}

// out[m, r] = G[m, n](fp32) @ B[n, r](bf16)  computed as dot(G[i], Bt[j]) with Bt[r, n] fp32; split over m
static inline void sft_gemm_g_bt(int m, int n, int r, const float* __restrict g, const float* __restrict bt,
                                 float* __restrict out, int ith, int nth) {
  auto [m0, m1] = split_range(m, ith, nth);
  int mi = m0;
  for (; mi + 4 <= m1; mi += 4) {
    const float* g0 = g + (size_t)(mi + 0) * n;
    const float* g1 = g + (size_t)(mi + 1) * n;
    const float* g2 = g + (size_t)(mi + 2) * n;
    const float* g3 = g + (size_t)(mi + 3) * n;
    int j = 0;
    for (; j + 4 <= r; j += 4) {
      const float* b0 = bt + (size_t)(j + 0) * n;
      const float* b1 = bt + (size_t)(j + 1) * n;
      const float* b2 = bt + (size_t)(j + 2) * n;
      const float* b3 = bt + (size_t)(j + 3) * n;
      __m256 c[4][4];
      for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) c[p][q] = _mm256_setzero_ps();
      int ni = 0;
      for (; ni + 8 <= n; ni += 8) {
        __m256 gv0 = _mm256_loadu_ps(g0 + ni), gv1 = _mm256_loadu_ps(g1 + ni);
        __m256 gv2 = _mm256_loadu_ps(g2 + ni), gv3 = _mm256_loadu_ps(g3 + ni);
        __m256 bv0 = _mm256_loadu_ps(b0 + ni), bv1 = _mm256_loadu_ps(b1 + ni);
        __m256 bv2 = _mm256_loadu_ps(b2 + ni), bv3 = _mm256_loadu_ps(b3 + ni);
        c[0][0] = _mm256_fmadd_ps(gv0, bv0, c[0][0]); c[0][1] = _mm256_fmadd_ps(gv0, bv1, c[0][1]);
        c[0][2] = _mm256_fmadd_ps(gv0, bv2, c[0][2]); c[0][3] = _mm256_fmadd_ps(gv0, bv3, c[0][3]);
        c[1][0] = _mm256_fmadd_ps(gv1, bv0, c[1][0]); c[1][1] = _mm256_fmadd_ps(gv1, bv1, c[1][1]);
        c[1][2] = _mm256_fmadd_ps(gv1, bv2, c[1][2]); c[1][3] = _mm256_fmadd_ps(gv1, bv3, c[1][3]);
        c[2][0] = _mm256_fmadd_ps(gv2, bv0, c[2][0]); c[2][1] = _mm256_fmadd_ps(gv2, bv1, c[2][1]);
        c[2][2] = _mm256_fmadd_ps(gv2, bv2, c[2][2]); c[2][3] = _mm256_fmadd_ps(gv2, bv3, c[2][3]);
        c[3][0] = _mm256_fmadd_ps(gv3, bv0, c[3][0]); c[3][1] = _mm256_fmadd_ps(gv3, bv1, c[3][1]);
        c[3][2] = _mm256_fmadd_ps(gv3, bv2, c[3][2]); c[3][3] = _mm256_fmadd_ps(gv3, bv3, c[3][3]);
      }
      for (int p = 0; p < 4; p++)
        for (int q = 0; q < 4; q++) {
          float s = hsum_avx2(c[p][q]);
          const float* gr = g + (size_t)(mi + p) * n;
          const float* br = bt + (size_t)(j + q) * n;
          for (int nt = ni; nt < n; nt++) s += gr[nt] * br[nt];
          out[(size_t)(mi + p) * r + (j + q)] = s;
        }
    }
    for (; j < r; j++) {
      const float* br = bt + (size_t)j * n;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      int ni = 0;
      for (; ni + 8 <= n; ni += 8) {
        __m256 bv = _mm256_loadu_ps(br + ni);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(g0 + ni), bv, c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(g1 + ni), bv, c1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(g2 + ni), bv, c2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(g3 + ni), bv, c3);
      }
      float s[4] = {hsum_avx2(c0), hsum_avx2(c1), hsum_avx2(c2), hsum_avx2(c3)};
      for (; ni < n; ni++) {
        float bv = br[ni];
        s[0] += g0[ni] * bv;
        s[1] += g1[ni] * bv;
        s[2] += g2[ni] * bv;
        s[3] += g3[ni] * bv;
      }
      for (int p = 0; p < 4; p++) out[(size_t)(mi + p) * r + j] = s[p];
    }
  }
  for (; mi < m1; mi++) {
    const float* gr = g + (size_t)mi * n;
    int j = 0;
    for (; j + 4 <= r; j += 4) {
      const float* b0 = bt + (size_t)(j + 0) * n;
      const float* b1 = bt + (size_t)(j + 1) * n;
      const float* b2 = bt + (size_t)(j + 2) * n;
      const float* b3 = bt + (size_t)(j + 3) * n;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps(), c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
      int ni = 0;
      for (; ni + 8 <= n; ni += 8) {
        __m256 gv = _mm256_loadu_ps(gr + ni);
        c0 = _mm256_fmadd_ps(gv, _mm256_loadu_ps(b0 + ni), c0);
        c1 = _mm256_fmadd_ps(gv, _mm256_loadu_ps(b1 + ni), c1);
        c2 = _mm256_fmadd_ps(gv, _mm256_loadu_ps(b2 + ni), c2);
        c3 = _mm256_fmadd_ps(gv, _mm256_loadu_ps(b3 + ni), c3);
      }
      float s[4] = {hsum_avx2(c0), hsum_avx2(c1), hsum_avx2(c2), hsum_avx2(c3)};
      for (; ni < n; ni++) {
        float gv = gr[ni];
        s[0] += gv * b0[ni];
        s[1] += gv * b1[ni];
        s[2] += gv * b2[ni];
        s[3] += gv * b3[ni];
      }
      for (int q = 0; q < 4; q++) out[(size_t)mi * r + (j + q)] = s[q];
    }
    for (; j < r; j++) {
      const float* br = bt + (size_t)j * n;
      __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
      int ni = 0;
      for (; ni + 16 <= n; ni += 16) {
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(gr + ni), _mm256_loadu_ps(br + ni), c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(gr + ni + 8), _mm256_loadu_ps(br + ni + 8), c1);
      }
      float s = hsum_avx2(_mm256_add_ps(c0, c1));
      for (; ni < n; ni++) s += gr[ni] * br[ni];
      out[(size_t)mi * r + j] = s;
    }
  }
}

// out[m, n](fp32) += scale * U[m, r](fp32) @ Bt[r, n](fp32); split over n
static inline void sft_gemm_u_bt_acc(int m, int r, int n, const float* __restrict u, const float* __restrict bt,
                                     float scale, float* __restrict out, int ith, int nth) {
  auto [n0, n1] = split_range(n, ith, nth);
  int mi = 0;
  for (; mi + 4 <= m; mi += 4) {
    const float* u0 = u + (size_t)(mi + 0) * r;
    const float* u1 = u + (size_t)(mi + 1) * r;
    const float* u2 = u + (size_t)(mi + 2) * r;
    const float* u3 = u + (size_t)(mi + 3) * r;
    float* o0 = out + (size_t)(mi + 0) * n;
    float* o1 = out + (size_t)(mi + 1) * n;
    float* o2 = out + (size_t)(mi + 2) * n;
    float* o3 = out + (size_t)(mi + 3) * n;
    int ni = n0;
    for (; ni + 16 <= n1; ni += 16) {
      __m256 a00 = _mm256_loadu_ps(o0 + ni), a01 = _mm256_loadu_ps(o0 + ni + 8);
      __m256 a10 = _mm256_loadu_ps(o1 + ni), a11 = _mm256_loadu_ps(o1 + ni + 8);
      __m256 a20 = _mm256_loadu_ps(o2 + ni), a21 = _mm256_loadu_ps(o2 + ni + 8);
      __m256 a30 = _mm256_loadu_ps(o3 + ni), a31 = _mm256_loadu_ps(o3 + ni + 8);
      for (int j = 0; j < r; j++) {
        const float* br = bt + (size_t)j * n + ni;
        const __m256 b0 = _mm256_loadu_ps(br), b1 = _mm256_loadu_ps(br + 8);
        __m256 c0 = _mm256_set1_ps(scale * u0[j]); a00 = _mm256_fmadd_ps(c0, b0, a00); a01 = _mm256_fmadd_ps(c0, b1, a01);
        __m256 c1 = _mm256_set1_ps(scale * u1[j]); a10 = _mm256_fmadd_ps(c1, b0, a10); a11 = _mm256_fmadd_ps(c1, b1, a11);
        __m256 c2 = _mm256_set1_ps(scale * u2[j]); a20 = _mm256_fmadd_ps(c2, b0, a20); a21 = _mm256_fmadd_ps(c2, b1, a21);
        __m256 c3 = _mm256_set1_ps(scale * u3[j]); a30 = _mm256_fmadd_ps(c3, b0, a30); a31 = _mm256_fmadd_ps(c3, b1, a31);
      }
      _mm256_storeu_ps(o0 + ni, a00); _mm256_storeu_ps(o0 + ni + 8, a01);
      _mm256_storeu_ps(o1 + ni, a10); _mm256_storeu_ps(o1 + ni + 8, a11);
      _mm256_storeu_ps(o2 + ni, a20); _mm256_storeu_ps(o2 + ni + 8, a21);
      _mm256_storeu_ps(o3 + ni, a30); _mm256_storeu_ps(o3 + ni + 8, a31);
    }
    for (; ni < n1; ni++) {
      for (int p = 0; p < 4; p++) {
        const float* ur = u + (size_t)(mi + p) * r;
        float s = out[(size_t)(mi + p) * n + ni];
        for (int j = 0; j < r; j++) s += scale * ur[j] * bt[(size_t)j * n + ni];
        out[(size_t)(mi + p) * n + ni] = s;
      }
    }
  }
  for (; mi < m; mi++) {
    const float* ur = u + (size_t)mi * r;
    float* orow = out + (size_t)mi * n;
    int ni = n0;
    for (; ni + 8 <= n1; ni += 8) {
      __m256 acc = _mm256_loadu_ps(orow + ni);
      for (int j = 0; j < r; j++) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(scale * ur[j]), _mm256_loadu_ps(bt + (size_t)j * n + ni), acc);
      }
      _mm256_storeu_ps(orow + ni, acc);
    }
    for (; ni < n1; ni++) {
      float s = orow[ni];
      for (int j = 0; j < r; j++) s += scale * ur[j] * bt[(size_t)j * n + ni];
      orow[ni] = s;
    }
  }
}

// out[m, k](fp32) += scale * V[m, r](fp32) @ A[r, k](bf16); split over k
static inline void sft_gemm_v_a_acc(int m, int r, int k, const float* __restrict v, const ggml_bf16_t* __restrict a,
                                    float scale, float* __restrict out, int ith, int nth) {
  auto [k0, k1] = split_range(k, ith, nth);
  int mi = 0;
  for (; mi + 4 <= m; mi += 4) {
    const float* v0 = v + (size_t)(mi + 0) * r;
    const float* v1 = v + (size_t)(mi + 1) * r;
    const float* v2 = v + (size_t)(mi + 2) * r;
    const float* v3 = v + (size_t)(mi + 3) * r;
    float* o0 = out + (size_t)(mi + 0) * k;
    float* o1 = out + (size_t)(mi + 1) * k;
    float* o2 = out + (size_t)(mi + 2) * k;
    float* o3 = out + (size_t)(mi + 3) * k;
    int ki = k0;
    for (; ki + 16 <= k1; ki += 16) {
      __m256 a00 = _mm256_loadu_ps(o0 + ki), a01 = _mm256_loadu_ps(o0 + ki + 8);
      __m256 a10 = _mm256_loadu_ps(o1 + ki), a11 = _mm256_loadu_ps(o1 + ki + 8);
      __m256 a20 = _mm256_loadu_ps(o2 + ki), a21 = _mm256_loadu_ps(o2 + ki + 8);
      __m256 a30 = _mm256_loadu_ps(o3 + ki), a31 = _mm256_loadu_ps(o3 + ki + 8);
      for (int j = 0; j < r; j++) {
        const ggml_bf16_t* ar = a + (size_t)j * k + ki;
        const __m256 b0 = load_bf16_to_fp32(ar), b1 = load_bf16_to_fp32(ar + 8);
        __m256 c0 = _mm256_set1_ps(scale * v0[j]); a00 = _mm256_fmadd_ps(c0, b0, a00); a01 = _mm256_fmadd_ps(c0, b1, a01);
        __m256 c1 = _mm256_set1_ps(scale * v1[j]); a10 = _mm256_fmadd_ps(c1, b0, a10); a11 = _mm256_fmadd_ps(c1, b1, a11);
        __m256 c2 = _mm256_set1_ps(scale * v2[j]); a20 = _mm256_fmadd_ps(c2, b0, a20); a21 = _mm256_fmadd_ps(c2, b1, a21);
        __m256 c3 = _mm256_set1_ps(scale * v3[j]); a30 = _mm256_fmadd_ps(c3, b0, a30); a31 = _mm256_fmadd_ps(c3, b1, a31);
      }
      _mm256_storeu_ps(o0 + ki, a00); _mm256_storeu_ps(o0 + ki + 8, a01);
      _mm256_storeu_ps(o1 + ki, a10); _mm256_storeu_ps(o1 + ki + 8, a11);
      _mm256_storeu_ps(o2 + ki, a20); _mm256_storeu_ps(o2 + ki + 8, a21);
      _mm256_storeu_ps(o3 + ki, a30); _mm256_storeu_ps(o3 + ki + 8, a31);
    }
    for (; ki < k1; ki++) {
      for (int p = 0; p < 4; p++) {
        const float* vr = v + (size_t)(mi + p) * r;
        float s = out[(size_t)(mi + p) * k + ki];
        for (int j = 0; j < r; j++) s += scale * vr[j] * GGML_BF16_TO_FP32(a[(size_t)j * k + ki]);
        out[(size_t)(mi + p) * k + ki] = s;
      }
    }
  }
  for (; mi < m; mi++) {
    const float* vr = v + (size_t)mi * r;
    float* orow = out + (size_t)mi * k;
    int ki = k0;
    for (; ki + 8 <= k1; ki += 8) {
      __m256 acc = _mm256_loadu_ps(orow + ki);
      for (int j = 0; j < r; j++) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(scale * vr[j]), load_bf16_to_fp32(a + (size_t)j * k + ki), acc);
      }
      _mm256_storeu_ps(orow + ki, acc);
    }
    for (; ki < k1; ki++) {
      float s = orow[ki];
      for (int j = 0; j < r; j++) s += scale * vr[j] * GGML_BF16_TO_FP32(a[(size_t)j * k + ki]);
      orow[ki] = s;
    }
  }
}

// dB[n, r](fp32) += scale * G[m, n](fp32)^T @ U[m, r](fp32); split over n
// 8x8 __m128 register-blocked SIMD (16 XMM accumulators) eliminates scalar inner loop.
static inline void sft_gemm_gt_u_acc(int m, int n, int r, const float* __restrict g, const float* __restrict u,
                                     float scale, float* __restrict db, int ith, int nth) {
  auto [n0, n1] = split_range(n, ith, nth);
  int j = 0;
  for (; j + 8 <= r; j += 8) {
    int ni = n0;
    for (; ni + 8 <= n1; ni += 8) {
      __m128 a00 = _mm_setzero_ps(), a01 = _mm_setzero_ps();
      __m128 a10 = _mm_setzero_ps(), a11 = _mm_setzero_ps();
      __m128 a20 = _mm_setzero_ps(), a21 = _mm_setzero_ps();
      __m128 a30 = _mm_setzero_ps(), a31 = _mm_setzero_ps();
      __m128 a40 = _mm_setzero_ps(), a41 = _mm_setzero_ps();
      __m128 a50 = _mm_setzero_ps(), a51 = _mm_setzero_ps();
      __m128 a60 = _mm_setzero_ps(), a61 = _mm_setzero_ps();
      __m128 a70 = _mm_setzero_ps(), a71 = _mm_setzero_ps();
      for (int mi = 0; mi < m; mi++) {
        const float* gp = g + (size_t)mi * n + ni;
        const __m128 g0 = _mm_loadu_ps(gp);
        const __m128 g1 = _mm_loadu_ps(gp + 4);
        const float* up = u + (size_t)mi * r + j;
        const __m128 u0 = _mm_set1_ps(up[0]), u1 = _mm_set1_ps(up[1]);
        const __m128 u2 = _mm_set1_ps(up[2]), u3 = _mm_set1_ps(up[3]);
        const __m128 u4 = _mm_set1_ps(up[4]), u5 = _mm_set1_ps(up[5]);
        const __m128 u6 = _mm_set1_ps(up[6]), u7 = _mm_set1_ps(up[7]);
        a00 = _mm_fmadd_ps(g0, u0, a00); a01 = _mm_fmadd_ps(g1, u0, a01);
        a10 = _mm_fmadd_ps(g0, u1, a10); a11 = _mm_fmadd_ps(g1, u1, a11);
        a20 = _mm_fmadd_ps(g0, u2, a20); a21 = _mm_fmadd_ps(g1, u2, a21);
        a30 = _mm_fmadd_ps(g0, u3, a30); a31 = _mm_fmadd_ps(g1, u3, a31);
        a40 = _mm_fmadd_ps(g0, u4, a40); a41 = _mm_fmadd_ps(g1, u4, a41);
        a50 = _mm_fmadd_ps(g0, u5, a50); a51 = _mm_fmadd_ps(g1, u5, a51);
        a60 = _mm_fmadd_ps(g0, u6, a60); a61 = _mm_fmadd_ps(g1, u6, a61);
        a70 = _mm_fmadd_ps(g0, u7, a70); a71 = _mm_fmadd_ps(g1, u7, a71);
      }
      _MM_TRANSPOSE4_PS(a00, a10, a20, a30);
      _MM_TRANSPOSE4_PS(a01, a11, a21, a31);
      _MM_TRANSPOSE4_PS(a40, a50, a60, a70);
      _MM_TRANSPOSE4_PS(a41, a51, a61, a71);
      const __m128 sc = _mm_set1_ps(scale);
      auto add_scaled = [&](int d, __m128 v0, __m128 v1) {
        float* p = db + (size_t)(ni + d) * r + j;
        _mm_storeu_ps(p, _mm_fmadd_ps(sc, v0, _mm_loadu_ps(p)));
        _mm_storeu_ps(p + 4, _mm_fmadd_ps(sc, v1, _mm_loadu_ps(p + 4)));
      };
      add_scaled(0, a00, a40); add_scaled(1, a10, a50);
      add_scaled(2, a20, a60); add_scaled(3, a30, a70);
      add_scaled(4, a01, a41); add_scaled(5, a11, a51);
      add_scaled(6, a21, a61); add_scaled(7, a31, a71);
    }
    for (; ni < n1; ni++) {
      __m256 acc = _mm256_setzero_ps();
      for (int mi = 0; mi < m; mi++) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(g[(size_t)mi * n + ni]), _mm256_loadu_ps(u + (size_t)mi * r + j), acc);
      }
      _mm256_storeu_ps(db + (size_t)ni * r + j,
                       _mm256_fmadd_ps(_mm256_set1_ps(scale), acc, _mm256_loadu_ps(db + (size_t)ni * r + j)));
    }
  }
  for (; j + 4 <= r; j += 4) {
    int ni = n0;
    for (; ni + 4 <= n1; ni += 4) {
      __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps(), a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
      for (int mi = 0; mi < m; mi++) {
        const __m128 g0 = _mm_loadu_ps(g + (size_t)mi * n + ni);
        const float* up = u + (size_t)mi * r + j;
        a0 = _mm_fmadd_ps(g0, _mm_set1_ps(up[0]), a0);
        a1 = _mm_fmadd_ps(g0, _mm_set1_ps(up[1]), a1);
        a2 = _mm_fmadd_ps(g0, _mm_set1_ps(up[2]), a2);
        a3 = _mm_fmadd_ps(g0, _mm_set1_ps(up[3]), a3);
      }
      _MM_TRANSPOSE4_PS(a0, a1, a2, a3);
      const __m128 sc = _mm_set1_ps(scale);
      _mm_storeu_ps(db + (size_t)(ni + 0) * r + j, _mm_fmadd_ps(sc, a0, _mm_loadu_ps(db + (size_t)(ni + 0) * r + j)));
      _mm_storeu_ps(db + (size_t)(ni + 1) * r + j, _mm_fmadd_ps(sc, a1, _mm_loadu_ps(db + (size_t)(ni + 1) * r + j)));
      _mm_storeu_ps(db + (size_t)(ni + 2) * r + j, _mm_fmadd_ps(sc, a2, _mm_loadu_ps(db + (size_t)(ni + 2) * r + j)));
      _mm_storeu_ps(db + (size_t)(ni + 3) * r + j, _mm_fmadd_ps(sc, a3, _mm_loadu_ps(db + (size_t)(ni + 3) * r + j)));
    }
    for (; ni < n1; ni++) {
      float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
      for (int mi = 0; mi < m; mi++) {
        float gv = g[(size_t)mi * n + ni];
        const float* up = u + (size_t)mi * r + j;
        s0 += gv * up[0]; s1 += gv * up[1]; s2 += gv * up[2]; s3 += gv * up[3];
      }
      float* p = db + (size_t)ni * r + j;
      p[0] += scale * s0; p[1] += scale * s1; p[2] += scale * s2; p[3] += scale * s3;
    }
  }
  for (; j < r; j++) {
    for (int ni = n0; ni < n1; ni++) {
      float s = 0.f;
      for (int mi = 0; mi < m; mi++) s += g[(size_t)mi * n + ni] * u[(size_t)mi * r + j];
      db[(size_t)ni * r + j] += scale * s;
    }
  }
}

// dA[r, k](fp32) += scale * V[m, r](fp32)^T @ X[m, k](bf16, row stride ldx); split over k
static inline void sft_gemm_vt_x_acc(int m, int r, int k, const float* __restrict v, const ggml_bf16_t* __restrict x,
                                     size_t ldx, float scale, float* __restrict da, int ith, int nth) {
  auto [k0, k1] = split_range(k, ith, nth);
  int j = 0;
  for (; j + 4 <= r; j += 4) {
    float* r0 = da + (size_t)(j + 0) * k;
    float* r1 = da + (size_t)(j + 1) * k;
    float* r2 = da + (size_t)(j + 2) * k;
    float* r3 = da + (size_t)(j + 3) * k;
    int ki = k0;
    for (; ki + 16 <= k1; ki += 16) {
      __m256 a00 = _mm256_loadu_ps(r0 + ki), a01 = _mm256_loadu_ps(r0 + ki + 8);
      __m256 a10 = _mm256_loadu_ps(r1 + ki), a11 = _mm256_loadu_ps(r1 + ki + 8);
      __m256 a20 = _mm256_loadu_ps(r2 + ki), a21 = _mm256_loadu_ps(r2 + ki + 8);
      __m256 a30 = _mm256_loadu_ps(r3 + ki), a31 = _mm256_loadu_ps(r3 + ki + 8);
      for (int mi = 0; mi < m; mi++) {
        const float* vr = v + (size_t)mi * r + j;
        const ggml_bf16_t* xr = x + (size_t)mi * ldx + ki;
        const __m256 b0 = load_bf16_to_fp32(xr), b1 = load_bf16_to_fp32(xr + 8);
        __m256 c0 = _mm256_set1_ps(scale * vr[0]); a00 = _mm256_fmadd_ps(c0, b0, a00); a01 = _mm256_fmadd_ps(c0, b1, a01);
        __m256 c1 = _mm256_set1_ps(scale * vr[1]); a10 = _mm256_fmadd_ps(c1, b0, a10); a11 = _mm256_fmadd_ps(c1, b1, a11);
        __m256 c2 = _mm256_set1_ps(scale * vr[2]); a20 = _mm256_fmadd_ps(c2, b0, a20); a21 = _mm256_fmadd_ps(c2, b1, a21);
        __m256 c3 = _mm256_set1_ps(scale * vr[3]); a30 = _mm256_fmadd_ps(c3, b0, a30); a31 = _mm256_fmadd_ps(c3, b1, a31);
      }
      _mm256_storeu_ps(r0 + ki, a00); _mm256_storeu_ps(r0 + ki + 8, a01);
      _mm256_storeu_ps(r1 + ki, a10); _mm256_storeu_ps(r1 + ki + 8, a11);
      _mm256_storeu_ps(r2 + ki, a20); _mm256_storeu_ps(r2 + ki + 8, a21);
      _mm256_storeu_ps(r3 + ki, a30); _mm256_storeu_ps(r3 + ki + 8, a31);
    }
    for (; ki < k1; ki++) {
      for (int q = 0; q < 4; q++) {
        float s = da[(size_t)(j + q) * k + ki];
        for (int mi = 0; mi < m; mi++) s += scale * v[(size_t)mi * r + (j + q)] * GGML_BF16_TO_FP32(x[(size_t)mi * ldx + ki]);
        da[(size_t)(j + q) * k + ki] = s;
      }
    }
  }
  for (; j < r; j++) {
    float* row = da + (size_t)j * k;
    int ki = k0;
    for (; ki + 8 <= k1; ki += 8) {
      __m256 acc = _mm256_loadu_ps(row + ki);
      for (int mi = 0; mi < m; mi++) {
        acc = _mm256_fmadd_ps(_mm256_set1_ps(scale * v[(size_t)mi * r + j]),
                              load_bf16_to_fp32(x + (size_t)mi * ldx + ki), acc);
      }
      _mm256_storeu_ps(row + ki, acc);
    }
    for (; ki < k1; ki++) {
      float s = row[ki];
      for (int mi = 0; mi < m; mi++) s += scale * v[(size_t)mi * r + j] * GGML_BF16_TO_FP32(x[(size_t)mi * ldx + ki]);
      row[ki] = s;
    }
  }
}

// Bt[r, n] fp32 <- B[n, r] bf16 (transpose, small)
static inline void sft_transpose_b(int n, int r, const ggml_bf16_t* b, float* bt) {
  for (int ni = 0; ni < n; ni++)
    for (int j = 0; j < r; j++) bt[(size_t)j * n + ni] = GGML_BF16_TO_FP32(b[(size_t)ni * r + j]);
}

// ---------------------------------------------------------------------------
// Base dX straight from the packed RAWINT4 forward weight:
//   dX[m, k] (+)= dY[m, n](fp32) @ W[n, k]   (W row-major packed signed int4,
//   dequantized as (nibble - 8) * group_scale)
// Each worker owns whole 32-column groups of k. For m <= 4, a direct zero-spill
// microkernel decodes via 16-byte LUTs and FMAs on the fly with an exact
// in-register AVX2 un-permute. For m >= 5, each group is decoded into split L1d
// panels (wp0[NB][16] + wp1[NB][16]) feeding zero-spill 8x16 / 4x16 / 2x16 / 1x16
// AVX2 FMA microkernels.
// ---------------------------------------------------------------------------
static inline void sft_dx_rawint4(int m, int n, int k, const float* dy, GemmKernelAVX2RawInt4::BufferB& w, float* dx,
                                  int ith, int nth, bool accumulate = false) {
  if (w.b == nullptr) throw std::runtime_error("sft_dx_rawint4: packed weight is null");
  if (w.k_group_size != 32 || (k % 32) != 0) throw std::runtime_error("sft_dx_rawint4 needs group-32 weights");
  const int group_count = k / 32;
  auto [g0, g1] = split_range(group_count, ith, nth);
  if (m <= 0 || g0 >= g1) return;
  if (accumulate) {
    sft_dx_rawint4_impl<true>(m, n, k, dy, w.b, w.d, dx, g0, g1);
  } else {
    sft_dx_rawint4_impl<false>(m, n, k, dy, w.b, w.d, dx, g0, g1);
  }
}

}  // namespace sft_rawint4

// ---------------------------------------------------------------------------
// The part
// ---------------------------------------------------------------------------
template <class T = avx2::GemmKernelAVX2RawInt4>
class AVX2_SFT_RAWINT4_MOE_TP : public AVX2_RAW_INT4_MOE_TP<T> {
  using Base = AVX2_RAW_INT4_MOE_TP<T>;
  // AVX2_RAW_INT4_MOE_TP re-declares these privately; take them from the root base.
  using Root = AVX2_MOE_BASE<T, AVX2_RAW_INT4_MOE_TP<T>>;
  using Root::config_;
  using Root::down_ba_;
  using Root::down_bb_;
  using Root::down_bc_;
  using Root::gate_bb_;
  using Root::gate_bc_;
  using Root::gate_up_ba_;
  using Root::m_expert_id_map_;
  using Root::m_local_down_output_ptr_;
  using Root::m_local_gate_output_ptr_;
  using Root::m_local_input_ptr_;
  using Root::m_local_num_;
  using Root::m_local_pos_;
  using Root::m_local_up_output_ptr_;
  using Root::tp_part_idx;
  using Root::up_bb_;
  using Root::up_bc_;

 public:
  using typename Base::input_t;
  using typename Base::output_t;
  static constexpr bool kSkipLoRA = false;
  static constexpr bool kIsInt8Backend = false;
  static constexpr bool kIsFP8Backend = false;
  static constexpr bool kIsMXFP4Backend = false;
  static constexpr bool kSupportsDirectBf16Reload = false;
  static constexpr bool kSupportsAuthoritativeBaseGrads = false;
  static constexpr bool kSupportsAuthoritativeLoraGrads = true;
  static constexpr bool kUsesKGroupPackedBaseWeights = true;
  static constexpr bool kHasInt4PackedBackward = true;

  // Sanity-check the frozen-base contract before the base class is built: the
  // SFT part only ever loads through the flat staged pointers, so per-expert
  // weight/scaler vectors must not steer the base loader into scale-only mode
  // (which would leave BufferB::b null for the forward GEMMs).
  static MOESFTConfig validated_base_config(MOESFTConfig config) {
    if (config.quant_config.bits != 4 || config.quant_config.group_size != 32 || config.quant_config.zero_point) {
      throw std::invalid_argument(
          "RAWINT4 SFT (AVX2) requires signed int4 KGroup weights with group_size=32 and no zero point");
    }
    config.gate_projs.clear();
    config.up_projs.clear();
    config.down_projs.clear();
    config.gate_scales.clear();
    config.up_scales.clear();
    config.down_scales.clear();
    config.gate_zeros.clear();
    config.up_zeros.clear();
    config.down_zeros.clear();
    return config;
  }

  AVX2_SFT_RAWINT4_MOE_TP(MOESFTConfig config, int tp_part_idx_ = 0)
      : Base(validated_base_config(config), tp_part_idx_) {
    if (config.hidden_size % 32 != 0 || config.intermediate_size % 32 != 0)
      throw std::invalid_argument("RAWINT4 SFT (AVX2) requires 32-aligned hidden and intermediate sizes");
    if (config.swiglu_alpha != 0.0f)
      throw std::invalid_argument("RAWINT4 SFT (AVX2) does not implement the swigluoai alpha activation");
    if (config.full_weight_grad) throw std::invalid_argument("RAWINT4 SFT supports frozen-base LoRA only");
    if (config.lora_dropout != 0.0f)
      throw std::invalid_argument("RAWINT4 SFT (AVX2) does not implement lora_dropout yet");
    rank_ = config.lora_rank;
    scaling_ = config.lora_scaling();
    update_lora_weights(config.gate_lora_a, config.gate_lora_b, config.up_lora_a, config.up_lora_b, config.down_lora_a,
                        config.down_lora_b);
    cache_stack_.resize(std::max(1, config.max_cache_depth));
    printf("Created AVX2_SFT_RAWINT4_MOE_TP %d (rank %d, alpha %.1f, group %d)\n", tp_part_idx, rank_,
           config.lora_alpha, config.quant_config.group_size);
  }
  AVX2_SFT_RAWINT4_MOE_TP(GeneralMOEConfig config, int tp_part_idx_)
      : AVX2_SFT_RAWINT4_MOE_TP(MOESFTConfig(config), tp_part_idx_) {}

  // ---- weights ------------------------------------------------------------
  void set_k2_packed_weight_scale_pointers(void* gate, void* up, void* down, void* gate_scale, void* up_scale,
                                           void* down_scale) {
    config_.gate_proj = gate;
    config_.up_proj = up;
    config_.down_proj = down;
    config_.gate_scale = gate_scale;
    config_.up_scale = up_scale;
    config_.down_scale = down_scale;
    // The TP wrapper stages this part's intermediate slice into flat buffers even when the
    // checkpoint arrived as per-expert pointers; the base loader prefers the per-expert view
    // (whose scale-only mode leaves BufferB::b null), so drop it once flat pointers exist.
    if (gate != nullptr) {
      config_.gate_projs.clear();
      config_.up_projs.clear();
      config_.down_projs.clear();
      config_.gate_scales.clear();
      config_.up_scales.clear();
      config_.down_scales.clear();
      config_.gate_zeros.clear();
      config_.up_zeros.clear();
      config_.down_zeros.clear();
    }
  }
  void set_physical_to_logical_map(const void* map) { config_.physical_to_logical_map = const_cast<void*>(map); }

  void update_lora_weights(void* gate_lora_a, void* gate_lora_b, void* up_lora_a, void* up_lora_b, void* down_lora_a,
                           void* down_lora_b) {
    gate_lora_a_ = (const ggml_bf16_t*)gate_lora_a;
    gate_lora_b_ = (const ggml_bf16_t*)gate_lora_b;
    up_lora_a_ = (const ggml_bf16_t*)up_lora_a;
    up_lora_b_ = (const ggml_bf16_t*)up_lora_b;
    down_lora_a_ = (const ggml_bf16_t*)down_lora_a;
    down_lora_b_ = (const ggml_bf16_t*)down_lora_b;
    bt_valid_ = false;
  }

  // Frozen-base stubs (the wrapper only calls these for bf16/full-grad backends).
  void prepare_bwd(void*, void*, void*) { throw std::logic_error("RAWINT4 SFT does not use BF16 backward shadows"); }
  void prepare_backward_weights_from_forward() {}
  void prepare_backward_bb_for_async() {
    throw std::logic_error("RAWINT4 SFT backward reads the packed forward weights; async repack is not implemented");
  }
  void load_backward_weights_from_projs() {}
  void load_forward_weights_from_full_bf16(void*, void*, void*, int, int) {
    throw std::logic_error("RAWINT4 SFT base weights are frozen packed tensors");
  }
  void set_weight_pointers_for_forward(void*, void*, void*) {
    throw std::logic_error("RAWINT4 SFT base weights are frozen packed tensors");
  }
  void save_backward_weights(const std::string&) {
    throw std::logic_error("RAWINT4 SFT backward reads the packed forward weights; there is no bf16 backward copy");
  }
  void set_full_weight_grad(bool enabled) {
    if (enabled) throw std::invalid_argument("RAWINT4 SFT keeps routed-expert base weights frozen");
  }

  // ---- cache accessors (the wrapper reads the top before backward pops) ----
  int get_cache_qlen() const { return top_cache().qlen; }
  int get_cache_activated_expert_count() const { return top_cache().activated; }
  const int* get_cache_expert_id_map() const { return top_cache().expert_id_map.data(); }
  const std::vector<int>& get_expert_token_distribution() const { return last_backward_expert_tokens_; }

  void append_profile_stats(std::map<std::string, double>& out, const std::string& prefix, bool reset_after = false) {
    profiler_.append(out, prefix, reset_after);
  }
  void reset_profile_stats() { profiler_.reset(); }

  // =========================================================================
  // forward
  // =========================================================================
  void forward_sft(int qlen, int k, const int64_t* expert_ids, const float* weights, const void* input, void* output,
                   bool save_for_backward) {
    SFTProfileScope total_scope(profiler_, SFTProfileStage::FwdTotal);
    if (qlen > config_.max_len)
      throw std::runtime_error("RAWINT4 SFT forward: qlen " + std::to_string(qlen) + " exceeds max_len " +
                               std::to_string(config_.max_len));
    auto pool = config_.pool->get_subpool(tp_part_idx);
    const int K = config_.hidden_size, N = config_.intermediate_size, r = rank_;
    ensure_lora_bt();

    // 1. route
    int activated = 0;
    std::fill(m_local_num_.begin(), m_local_num_.end(), 0);
    for (int i = 0; i < qlen; i++)
      for (int j = 0; j < k; j++) {
        const int64_t e = expert_ids[i * k + j];
        if (e < 0 || e >= config_.expert_num || (config_.gpu_experts_mask && config_.gpu_experts_mask[e])) continue;
        m_local_pos_[i][j] = m_local_num_[e]++;
      }
    for (int e = 0; e < config_.expert_num; e++)
      if (m_local_num_[e] > 0) m_expert_id_map_[activated++] = e;
    carve_pools();
    const int tokens_total = row_offset_[config_.expert_num];
    ensure_work(tokens_total);

    // 2. gather input rows
    pool->do_work_stealing_job(
        qlen, nullptr,
        [&](int i) {
          for (int j = 0; j < k; j++) {
            const int64_t e = expert_ids[i * k + j];
            if (e < 0 || e >= config_.expert_num || (config_.gpu_experts_mask && config_.gpu_experts_mask[e])) continue;
            std::memcpy(m_local_input_ptr_[e] + (size_t)m_local_pos_[i][j] * K,
                        (const ggml_bf16_t*)input + (size_t)i * K, sizeof(ggml_bf16_t) * K);
          }
        },
        nullptr);
    pool->do_work_stealing_job(
        activated, nullptr,
        [&](int t) {
          const int e = m_expert_id_map_[t];
          gate_up_ba_[e]->from_mat(m_local_num_[e], m_local_input_ptr_[e], 0, 1);
        },
        nullptr);

    // 3. base gate/up GEMM -> fp32 BufferC
    {
      const int nth = T::recommended_nth(N);
      pool->do_work_stealing_job(
          nth * activated * 2, nullptr,
          [&](int task) {
            const bool do_up = task & 1;
            const int t = (task >> 1) / nth, ith = (task >> 1) % nth;
            Base::do_gate_up_gemm(do_up, m_expert_id_map_[t], ith, nth, qlen);
          },
          nullptr);
    }

    // 4. LoRA gate/up: U = scaling * x @ A^T (fp32 [m, r]); out += U @ Bt
    if (has_lora()) {
      const int nth = std::max(1, std::min(16, tokens_total / 32 + 1));
      pool->do_work_stealing_job(
          activated * nth * 2, nullptr,
          [&](int task) {
            const bool up = task & 1;
            const int t = (task >> 1) / nth, ith = (task >> 1) % nth;
            const int e = m_expert_id_map_[t];
            const int m = m_local_num_[e];
            const ggml_bf16_t* a = (up ? up_lora_a_ : gate_lora_a_) + (size_t)e * r * K;
            float* u = (up ? u_up_ : u_gate_) + (size_t)row_offset_[e] * r;
            sft_rawint4::sft_gemm_x_at(m, K, r, m_local_input_ptr_[e], K, a, scaling_, u, ith, nth);
          },
          nullptr);
      const int nthn = T::recommended_nth(N);
      pool->do_work_stealing_job(
          activated * nthn * 2, nullptr,
          [&](int task) {
            const bool up = task & 1;
            const int t = (task >> 1) / nthn, ith = (task >> 1) % nthn;
            const int e = m_expert_id_map_[t];
            const int m = m_local_num_[e];
            const float* u = (up ? u_up_ : u_gate_) + (size_t)row_offset_[e] * r;
            const float* bt = (up ? bt_up_ : bt_gate_) + (size_t)e * r * N;
            float* out = (up ? up_bc_[e] : gate_bc_[e])->data;
            sft_rawint4::sft_gemm_u_bt_acc(m, r, N, u, bt, 1.0f, out, ith, nthn);
          },
          nullptr);
    }

    // 5. cache gate/up (pre-clamp) as bf16, routing, input
    ForwardCache* cache = nullptr;
    if (save_for_backward) {
      cache = &push_cache();
      cache->qlen = qlen;
      cache->k = k;
      cache->tokens_total = tokens_total;
      cache->activated = activated;
      cache->expert_ids.assign(expert_ids, expert_ids + (size_t)qlen * k);
      cache->weights.assign(weights, weights + (size_t)qlen * k);
      cache->local_num.assign(m_local_num_.begin(), m_local_num_.end());
      cache->local_pos.assign(qlen, std::vector<int>(k, 0));
      for (int i = 0; i < qlen; i++)
        for (int j = 0; j < k; j++) cache->local_pos[i][j] = m_local_pos_[i][j];
      cache->expert_id_map.assign(m_expert_id_map_.begin(), m_expert_id_map_.begin() + activated);
      cache->row_offset = row_offset_;
      cache->input.resize((size_t)qlen * K);
      std::memcpy(cache->input.data(), input, sizeof(ggml_bf16_t) * (size_t)qlen * K);
      cache->gate_out.resize((size_t)tokens_total * N);
      cache->up_out.resize((size_t)tokens_total * N);
      if (config_.swiglu_limit > 0.f) cache->clamp_grad_mask.resize((size_t)tokens_total * N);
      cache->inter.resize((size_t)tokens_total * N);
      cache->down_out.resize((size_t)tokens_total * K);
      cache->u_down.assign((size_t)tokens_total * std::max(r, 1), 0.f);
      pool->do_work_stealing_job(
          activated, nullptr,
          [&](int t) {
            const int e = m_expert_id_map_[t];
            const int m = m_local_num_[e];
            fp32_to_bf16(cache->gate_out.data() + (size_t)row_offset_[e] * N, gate_bc_[e]->data, (size_t)m * N);
            fp32_to_bf16(cache->up_out.data() + (size_t)row_offset_[e] * N, up_bc_[e]->data, (size_t)m * N);
            if (config_.swiglu_limit > 0.f) {
              const float limit = config_.swiglu_limit;
              uint8_t* mask = cache->clamp_grad_mask.data() + (size_t)row_offset_[e] * N;
              for (size_t i = 0; i < (size_t)m * N; ++i) {
                const float gate = gate_bc_[e]->data[i], up = up_bc_[e]->data[i];
                mask[i] = (gate <= limit ? 1 : 0) | (up >= -limit && up <= limit ? 2 : 0);
              }
            }
          },
          nullptr);
    }

    // 6. activation (silu with the optional asymmetric SwiGLU clamp) -> bf16
    //    intermediate (down GEMM input)
    {
      const float L = config_.swiglu_limit;
      const bool use_limit = L > 0.0f;
      pool->do_work_stealing_job(
          activated, nullptr,
          [&](int t) {
            const int e = m_expert_id_map_[t];
            const int m = m_local_num_[e];
            const float* g = gate_bc_[e]->data;
            const float* u = up_bc_[e]->data;
            ggml_bf16_t* h = m_local_gate_output_ptr_[e];  // reuse the base's bf16 intermediate buffer
            const size_t total = (size_t)m * N;
            const __m256 lim = _mm256_set1_ps(L), nlim = _mm256_set1_ps(-L), one = _mm256_set1_ps(1.f);
            size_t i = 0;
            for (; i + 8 <= total; i += 8) {
              __m256 gv = _mm256_loadu_ps(g + i);
              __m256 uv = _mm256_loadu_ps(u + i);
              if (use_limit) {
                gv = _mm256_min_ps(gv, lim);
                uv = _mm256_min_ps(_mm256_max_ps(uv, nlim), lim);
              }
              __m256 sig = _mm256_div_ps(one, _mm256_add_ps(one, exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), gv))));
              store_fp32_to_bf16(h + i, _mm256_mul_ps(_mm256_mul_ps(gv, sig), uv));
            }
            for (; i < total; i++) {
              float gv = g[i], uv = u[i];
              if (use_limit) {
                gv = std::min(gv, L);
                uv = std::min(std::max(uv, -L), L);
              }
              h[i] = GGML_FP32_TO_BF16(gv * sigmoid_scalar(gv) * uv);
            }
            if (cache) std::memcpy(cache->inter.data() + (size_t)row_offset_[e] * N, h, sizeof(ggml_bf16_t) * total);
            down_ba_[e]->from_mat(m, h, 0, 1);
          },
          nullptr);
    }

    // 7. base down GEMM -> fp32 BufferC; LoRA down
    {
      const int nth = T::recommended_nth(K);
      pool->do_work_stealing_job(
          nth * activated, nullptr,
          [&](int task) { Base::do_down_gemm(m_expert_id_map_[task / nth], task % nth, nth, qlen); }, nullptr);
    }
    if (has_lora()) {
      const int nth = std::max(1, std::min(16, tokens_total / 32 + 1));
      pool->do_work_stealing_job(
          activated * nth, nullptr,
          [&](int task) {
            const int t = task / nth, ith = task % nth;
            const int e = m_expert_id_map_[t];
            const int m = m_local_num_[e];
            float* u = (cache ? cache->u_down.data() : u_down_) + (size_t)row_offset_[e] * r;
            sft_rawint4::sft_gemm_x_at(m, N, r, m_local_gate_output_ptr_[e], N, down_lora_a_ + (size_t)e * r * N,
                                       scaling_, u, ith, nth);
          },
          nullptr);
      const int nthk = T::recommended_nth(K);
      pool->do_work_stealing_job(
          activated * nthk, nullptr,
          [&](int task) {
            const int t = task / nthk, ith = task % nthk;
            const int e = m_expert_id_map_[t];
            const int m = m_local_num_[e];
            const float* u = (cache ? cache->u_down.data() : u_down_) + (size_t)row_offset_[e] * r;
            sft_rawint4::sft_gemm_u_bt_acc(m, r, K, u, bt_down_ + (size_t)e * r * K, 1.0f, down_bc_[e]->data, ith,
                                           nthk);
          },
          nullptr);
    }
    if (cache) {
      pool->do_work_stealing_job(
          activated, nullptr,
          [&](int t) {
            const int e = m_expert_id_map_[t];
            fp32_to_bf16(cache->down_out.data() + (size_t)row_offset_[e] * K, down_bc_[e]->data,
                         (size_t)m_local_num_[e] * K);
          },
          nullptr);
    }

    // 8. weighted merge -> fp32 part output (the TP wrapper sums the parts and rounds to bf16)
    pool->do_work_stealing_job(
        qlen, nullptr,
        [&](int i) {
          float* out = (float*)output + (size_t)i * K;
          for (int c = 0; c < K; c += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < k; j++) {
              const int64_t e = expert_ids[i * k + j];
              if (e < 0 || e >= config_.expert_num || (config_.gpu_experts_mask && config_.gpu_experts_mask[e]))
                continue;
              const float* row = down_bc_[e]->data + (size_t)m_local_pos_[i][j] * K + c;
              acc = _mm256_fmadd_ps(_mm256_set1_ps(weights[i * k + j]), _mm256_loadu_ps(row), acc);
            }
            _mm256_storeu_ps(out + c, acc);
          }
        },
        nullptr);
  }

  // =========================================================================
  // backward
  // =========================================================================
  void backward(const void* grad_output, void* grad_input, void* /*grad_gate_lora_a*/, void* grad_gate_lora_b,
                void* /*grad_up_lora_a*/, void* grad_up_lora_b, void* grad_down_lora_a, void* /*grad_down_lora_b*/,
                void* grad_weights, int full_intermediate_size = 0, float* fp32_grad_down_lora_b = nullptr,
                float* fp32_grad_gate_lora_a = nullptr, float* fp32_grad_up_lora_a = nullptr,
                void* grad_gate_proj = nullptr, void* grad_up_proj = nullptr, void* grad_down_proj = nullptr,
                bool accumulate_optimizer_grads = false, float optimizer_grad_scale = 1.0f) {
    SFTProfileScope total_scope(profiler_, SFTProfileStage::BwdTotal);
    if (grad_gate_proj || grad_up_proj || grad_down_proj)
      throw std::invalid_argument("RAWINT4 SFT does not accept routed-expert base-gradient outputs");
    ForwardCache cache = pop_cache();
    if (!cache.valid) throw std::runtime_error("No valid forward cache for backward");
    if (full_intermediate_size == 0) full_intermediate_size = config_.intermediate_size;
    auto pool = config_.pool->get_subpool(tp_part_idx);
    const int K = config_.hidden_size, N = config_.intermediate_size, r = rank_;
    const int qlen = cache.qlen, k = cache.k, activated = cache.activated, tokens_total = cache.tokens_total;
    const int64_t* expert_ids = cache.expert_ids.data();
    const float* weights = cache.weights.data();
    const auto& row_offset = cache.row_offset;
    const bool want_lora_grads = has_lora() && (fp32_grad_gate_lora_a || grad_gate_lora_b || grad_down_lora_a ||
                                                fp32_grad_down_lora_b || fp32_grad_up_lora_a || grad_up_lora_b);
    last_backward_expert_tokens_.assign(cache.local_num.begin(), cache.local_num.end());
    ensure_lora_bt();
    ensure_bwd(tokens_total);
    // Gradient outputs follow the AMX part's convention: the sparse fp32
    // partials ([active, ...], in cache.expert_id_map order) and the bf16
    // slices are always *added to*; TP_MOE_SFT clears them beforehand when the
    // optimizer window starts (overwrite) and leaves them when accumulating.
    (void)accumulate_optimizer_grads;
    // 0. the cached input rows in per-expert order (LoRA A gradients need them)
    pool->do_work_stealing_job(
        qlen, nullptr,
        [&](int i) {
          for (int j = 0; j < k; j++) {
            const int64_t e = expert_ids[i * k + j];
            if (e < 0 || e >= config_.expert_num || (config_.gpu_experts_mask && config_.gpu_experts_mask[e])) continue;
            std::memcpy(x_rows_ + ((size_t)row_offset[e] + cache.local_pos[i][j]) * K,
                        cache.input.data() + (size_t)i * K, sizeof(ggml_bf16_t) * K);
          }
        },
        nullptr);

    // 1. gy rows = w * grad_output ; grad_weights partial
    pool->do_work_stealing_job(
        qlen, nullptr,
        [&](int i) {
          const ggml_bf16_t* go = (const ggml_bf16_t*)grad_output + (size_t)i * K;
          for (int j = 0; j < k; j++) {
            const int64_t e = expert_ids[i * k + j];
            if (e < 0 || e >= config_.expert_num || (config_.gpu_experts_mask && config_.gpu_experts_mask[e])) {
              if (grad_weights) ((float*)grad_weights)[i * k + j] = 0.f;
              continue;
            }
            const size_t row = (size_t)row_offset[e] + cache.local_pos[i][j];
            float* gy = gy_ + row * K;
            const __m256 wv = _mm256_set1_ps(weights[i * k + j]);
            __m256 dot = _mm256_setzero_ps();
            const ggml_bf16_t* dout = cache.down_out.data() + row * K;
            for (int c = 0; c < K; c += 8) {
              const __m256 gv = load_bf16_to_fp32(go + c);
              _mm256_storeu_ps(gy + c, _mm256_mul_ps(gv, wv));
              if (grad_weights) dot = _mm256_fmadd_ps(gv, load_bf16_to_fp32(dout + c), dot);
            }
            if (grad_weights) ((float*)grad_weights)[i * k + j] = hsum_avx2(dot);
          }
        },
        nullptr);

    // 2. down backward: grad_h = gy @ Wd + scaling * (gy @ Bd) @ Ad ; dBd, dAd
    {
      const int nth = T::recommended_nth(N);
      pool->do_work_stealing_job(
          activated * nth, nullptr,
          [&](int task) {
            const int t = task / nth, ith = task % nth;
            const int e = cache.expert_id_map[t];
            const int m = cache.local_num[e];
            sft_rawint4::sft_dx_rawint4(m, K, N, gy_ + (size_t)row_offset[e] * K, *down_bb_[e],
                                        gh_ + (size_t)row_offset[e] * N, ith, nth);
          },
          nullptr);
      if (has_lora()) {
        const int nthm = std::max(1, std::min(16, tokens_total / 32 + 1));
        pool->do_work_stealing_job(
            activated * nthm, nullptr,
            [&](int task) {
              const int t = task / nthm, ith = task % nthm;
              const int e = cache.expert_id_map[t];
              const int m = cache.local_num[e];
              sft_rawint4::sft_gemm_g_bt(m, K, r, gy_ + (size_t)row_offset[e] * K, bt_down_ + (size_t)e * r * K,
                                         v_ + (size_t)row_offset[e] * r, ith, nthm);
            },
            nullptr);
        pool->do_work_stealing_job(
            activated * nth, nullptr,
            [&](int task) {
              const int t = task / nth, ith = task % nth;
              const int e = cache.expert_id_map[t];
              const int m = cache.local_num[e];
              sft_rawint4::sft_gemm_v_a_acc(m, r, N, v_ + (size_t)row_offset[e] * r, down_lora_a_ + (size_t)e * r * N,
                                            scaling_, gh_ + (size_t)row_offset[e] * N, ith, nth);
            },
            nullptr);
        if (want_lora_grads) {
          // dBd (sparse fp32 [active, K, r]) += gy^T @ U_d   (U_d already carries scaling)
          const int nthk = T::recommended_nth(K);
          if (fp32_grad_down_lora_b)
            pool->do_work_stealing_job(
                activated * nthk, nullptr,
                [&](int task) {
                  const int t = task / nthk, ith = task % nthk;
                  const int e = cache.expert_id_map[t];
                  const int m = cache.local_num[e];
                  sft_rawint4::sft_gemm_gt_u_acc(m, K, r, gy_ + (size_t)row_offset[e] * K,
                                                 cache.u_down.data() + (size_t)row_offset[e] * r, optimizer_grad_scale,
                                                 fp32_grad_down_lora_b + (size_t)t * K * r, ith, nthk);
                },
                nullptr);
          // dAd (bf16 direct, this TP's slice of [E, r, N_full]) += scaling * V^T @ h
          if (grad_down_lora_a)
            pool->do_work_stealing_job(
                activated * nth, nullptr,
                [&](int task) {
                  const int t = task / nth, ith = task % nth;
                  const int e = cache.expert_id_map[t];
                  const int m = cache.local_num[e];
                  float* tmp = da_tmp_ + (size_t)t * r * N;
                  auto [n0, n1] = split_range(N, ith, nth);
                  for (int j = 0; j < r; j++) std::fill(tmp + (size_t)j * N + n0, tmp + (size_t)j * N + n1, 0.f);
                  sft_rawint4::sft_gemm_vt_x_acc(m, r, N, v_ + (size_t)row_offset[e] * r,
                                                 cache.inter.data() + (size_t)row_offset[e] * N, N,
                                                 scaling_ * optimizer_grad_scale, tmp, ith, nth);
                  for (int j = 0; j < r; j++) {
                    ggml_bf16_t* dst = (ggml_bf16_t*)grad_down_lora_a + ((size_t)e * r + j) * full_intermediate_size;
                    write_bf16_slice(dst + n0, tmp + (size_t)j * N + n0, n1 - n0, true);
                  }
                },
                nullptr);
        }
      }
    }

    // 3. activation backward -> gg, gu (fp32 [tokens, N])
    {
      const float L = config_.swiglu_limit;
      const bool use_limit = L > 0.0f;
      const __m256 vlim = _mm256_set1_ps(L), vnlim = _mm256_set1_ps(-L), vone = _mm256_set1_ps(1.f);
      const __m256i vbit1 = _mm256_set1_epi32(1), vbit2 = _mm256_set1_epi32(2);
      pool->do_work_stealing_job(
          activated, nullptr,
          [&](int t) {
            const int e = cache.expert_id_map[t];
            const size_t base = (size_t)row_offset[e] * N;
            const size_t total = (size_t)cache.local_num[e] * N;
            const ggml_bf16_t* g = cache.gate_out.data() + base;
            const ggml_bf16_t* u = cache.up_out.data() + base;
            const float* gh = gh_ + base;
            float* gg = gg_ + base;
            float* gu = gu_ + base;
            size_t i = 0;
            if (use_limit) {
              for (; i + 8 <= total; i += 8) {
                const __m256 graw = load_bf16_to_fp32(g + i);
                const __m256 uraw = load_bf16_to_fp32(u + i);
                const __m256 gv = _mm256_min_ps(graw, vlim);
                const __m256 uv = _mm256_min_ps(_mm256_max_ps(uraw, vnlim), vlim);
                const __m256 ghv = _mm256_loadu_ps(gh + i);
                const __m256 sig =
                    _mm256_div_ps(vone, _mm256_add_ps(vone, exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), gv))));
                const __m256 silu = _mm256_mul_ps(gv, sig);
                const __m256 dsilu = _mm256_mul_ps(sig, _mm256_fmadd_ps(gv, _mm256_sub_ps(vone, sig), vone));
                int32_t mbuf[8];
                for (int q = 0; q < 8; ++q) mbuf[q] = cache.clamp_grad_mask[base + i + q];
                const __m256i mv = _mm256_loadu_si256((const __m256i*)mbuf);
                const __m256 gmask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(mv, vbit1), vbit1));
                const __m256 umask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(mv, vbit2), vbit2));
                _mm256_storeu_ps(gg + i, _mm256_and_ps(gmask, _mm256_mul_ps(_mm256_mul_ps(ghv, uv), dsilu)));
                _mm256_storeu_ps(gu + i, _mm256_and_ps(umask, _mm256_mul_ps(ghv, silu)));
              }
            } else {
              for (; i + 8 <= total; i += 8) {
                const __m256 gv = load_bf16_to_fp32(g + i);
                const __m256 uv = load_bf16_to_fp32(u + i);
                const __m256 ghv = _mm256_loadu_ps(gh + i);
                const __m256 sig =
                    _mm256_div_ps(vone, _mm256_add_ps(vone, exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), gv))));
                const __m256 silu = _mm256_mul_ps(gv, sig);
                const __m256 dsilu = _mm256_mul_ps(sig, _mm256_fmadd_ps(gv, _mm256_sub_ps(vone, sig), vone));
                _mm256_storeu_ps(gg + i, _mm256_mul_ps(_mm256_mul_ps(ghv, uv), dsilu));
                _mm256_storeu_ps(gu + i, _mm256_mul_ps(ghv, silu));
              }
            }
            for (; i < total; i++) {
              const float graw = GGML_BF16_TO_FP32(g[i]), uraw = GGML_BF16_TO_FP32(u[i]);
              const float gv = use_limit ? std::min(graw, L) : graw;
              const float uv = use_limit ? std::min(std::max(uraw, -L), L) : uraw;
              const float sig = sigmoid_scalar(gv);
              const float silu = gv * sig;
              const float dsilu = sig * (1.f + gv * (1.f - sig));
              const uint8_t mask = use_limit ? cache.clamp_grad_mask[base + i] : 3;
              gg[i] = (mask & 1) ? gh[i] * uv * dsilu : 0.f;
              gu[i] = (mask & 2) ? gh[i] * silu : 0.f;
            }
          },
          nullptr);
    }

    // 4. gate/up backward: grad_x = gg @ Wg + gu @ Wu + scaling * (Vg @ Ag + Vu @ Au); dB, dA
    {
      const int nth = T::recommended_nth(K);
      pool->do_work_stealing_job(
          activated * nth, nullptr,
          [&](int task) {
            const int t = task / nth, ith = task % nth;
            const int e = cache.expert_id_map[t];
            const int m = cache.local_num[e];
            float* gx = gx_ + (size_t)row_offset[e] * K;
            sft_rawint4::sft_dx_rawint4(m, N, K, gg_ + (size_t)row_offset[e] * N, *gate_bb_[e], gx, ith, nth);
            sft_rawint4::sft_dx_rawint4(m, N, K, gu_ + (size_t)row_offset[e] * N, *up_bb_[e], gx, ith, nth, true);
          },
          nullptr);
      if (has_lora()) {
        const int nthm = std::max(1, std::min(16, tokens_total / 32 + 1));
        pool->do_work_stealing_job(
            activated * nthm * 2, nullptr,
            [&](int task) {
              const bool up = task & 1;
              const int t = (task >> 1) / nthm, ith = (task >> 1) % nthm;
              const int e = cache.expert_id_map[t];
              const int m = cache.local_num[e];
              sft_rawint4::sft_gemm_g_bt(m, N, r, (up ? gu_ : gg_) + (size_t)row_offset[e] * N,
                                         (up ? bt_up_ : bt_gate_) + (size_t)e * r * N,
                                         (up ? vu_ : vg_) + (size_t)row_offset[e] * r, ith, nthm);
            },
            nullptr);
        pool->do_work_stealing_job(
            activated * nth, nullptr,
            [&](int task) {
              const int t = task / nth, ith = task % nth;
              const int e = cache.expert_id_map[t];
              const int m = cache.local_num[e];
              float* gx = gx_ + (size_t)row_offset[e] * K;
              sft_rawint4::sft_gemm_v_a_acc(m, r, K, vg_ + (size_t)row_offset[e] * r, gate_lora_a_ + (size_t)e * r * K,
                                            scaling_, gx, ith, nth);
              sft_rawint4::sft_gemm_v_a_acc(m, r, K, vu_ + (size_t)row_offset[e] * r, up_lora_a_ + (size_t)e * r * K,
                                            scaling_, gx, ith, nth);
            },
            nullptr);
        if (want_lora_grads) {
          // U_g / U_u = scaling * x @ A^T (recomputed from the cached input rows)
          pool->do_work_stealing_job(
              activated * nthm * 2, nullptr,
              [&](int task) {
                const bool up = task & 1;
                const int t = (task >> 1) / nthm, ith = (task >> 1) % nthm;
                const int e = cache.expert_id_map[t];
                const int m = cache.local_num[e];
                sft_rawint4::sft_gemm_x_at(m, K, r, x_rows_ + (size_t)row_offset[e] * K, K,
                                           (up ? up_lora_a_ : gate_lora_a_) + (size_t)e * r * K, scaling_,
                                           (up ? u_up_ : u_gate_) + (size_t)row_offset[e] * r, ith, nthm);
              },
              nullptr);
          // dB (bf16 direct, this TP's slice of [E, N_full, r]) += g^T @ U
          const int nthn = T::recommended_nth(N);
          pool->do_work_stealing_job(
              activated * nthn * 2, nullptr,
              [&](int task) {
                const bool up = task & 1;
                const int t = (task >> 1) / nthn, ith = (task >> 1) % nthn;
                void* dst_base = up ? grad_up_lora_b : grad_gate_lora_b;
                if (dst_base == nullptr) return;
                const int e = cache.expert_id_map[t];
                const int m = cache.local_num[e];
                float* tmp = (up ? dbu_tmp_ : dbg_tmp_) + (size_t)t * N * r;
                auto [n0, n1] = split_range(N, ith, nthn);
                std::fill(tmp + (size_t)n0 * r, tmp + (size_t)n1 * r, 0.f);
                sft_rawint4::sft_gemm_gt_u_acc(m, N, r, (up ? gu_ : gg_) + (size_t)row_offset[e] * N,
                                               (up ? u_up_ : u_gate_) + (size_t)row_offset[e] * r, optimizer_grad_scale,
                                               tmp, ith, nthn);
                ggml_bf16_t* dst = (ggml_bf16_t*)dst_base + ((size_t)e * full_intermediate_size + n0) * r;
                write_bf16_slice(dst, tmp + (size_t)n0 * r, (size_t)(n1 - n0) * r, true);
              },
              nullptr);
          // dA (sparse fp32 [active, r, K]) += scaling * V^T @ x
          pool->do_work_stealing_job(
              activated * nth * 2, nullptr,
              [&](int task) {
                const bool up = task & 1;
                const int t = (task >> 1) / nth, ith = (task >> 1) % nth;
                float* dst_base = up ? fp32_grad_up_lora_a : fp32_grad_gate_lora_a;
                if (dst_base == nullptr) return;
                const int e = cache.expert_id_map[t];
                const int m = cache.local_num[e];
                sft_rawint4::sft_gemm_vt_x_acc(m, r, K, (up ? vu_ : vg_) + (size_t)row_offset[e] * r,
                                               x_rows_ + (size_t)row_offset[e] * K, K, scaling_ * optimizer_grad_scale,
                                               dst_base + (size_t)t * r * K, ith, nth);
              },
              nullptr);
        }
      }
    }

    // 5. scatter grad_x rows into grad_input (bf16 [qlen, K], this part's partial)
    pool->do_work_stealing_job(
        qlen, nullptr,
        [&](int i) {
          ggml_bf16_t* out = (ggml_bf16_t*)grad_input + (size_t)i * K;
          for (int c = 0; c < K; c += 8) {
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < k; j++) {
              const int64_t e = expert_ids[i * k + j];
              if (e < 0 || e >= config_.expert_num || (config_.gpu_experts_mask && config_.gpu_experts_mask[e]))
                continue;
              acc = _mm256_add_ps(acc, _mm256_loadu_ps(gx_ + ((size_t)row_offset[e] + cache.local_pos[i][j]) * K + c));
            }
            store_fp32_to_bf16(out + c, acc);
          }
        },
        nullptr);
  }

 private:
  struct ForwardCache {
    bool valid = false;
    int qlen = 0, k = 0, tokens_total = 0, activated = 0;
    std::vector<int64_t> expert_ids;
    std::vector<float> weights;
    std::vector<int> local_num;
    std::vector<std::vector<int>> local_pos;
    std::vector<int> expert_id_map;
    std::vector<int> row_offset;
    std::vector<ggml_bf16_t> input, gate_out, up_out, inter, down_out;
    std::vector<uint8_t> clamp_grad_mask;
    std::vector<float> u_down;
  };

  int rank_ = 0;
  float scaling_ = 1.f;
  const ggml_bf16_t* gate_lora_a_ = nullptr;
  const ggml_bf16_t* gate_lora_b_ = nullptr;
  const ggml_bf16_t* up_lora_a_ = nullptr;
  const ggml_bf16_t* up_lora_b_ = nullptr;
  const ggml_bf16_t* down_lora_a_ = nullptr;
  const ggml_bf16_t* down_lora_b_ = nullptr;
  // transposed LoRA B (fp32): gate/up [E, r, N], down [E, r, K]
  std::vector<float> bt_gate_s_, bt_up_s_, bt_down_s_;
  float *bt_gate_ = nullptr, *bt_up_ = nullptr, *bt_down_ = nullptr;
  bool bt_valid_ = false;
  // per-forward working buffers
  std::vector<int> row_offset_;
  std::vector<float> u_gate_s_, u_up_s_, u_down_s_;
  float *u_gate_ = nullptr, *u_up_ = nullptr, *u_down_ = nullptr;
  size_t work_tokens_ = 0;
  // backward working buffers
  std::vector<float> gy_s_, gh_s_, gg_s_, gu_s_, gx_s_, v_s_, vg_s_, vu_s_, dbg_s_, dbu_s_, da_s_;
  std::vector<ggml_bf16_t> x_rows_s_;
  float *gy_ = nullptr, *gh_ = nullptr, *gg_ = nullptr, *gu_ = nullptr, *gx_ = nullptr, *v_ = nullptr, *vg_ = nullptr,
        *vu_ = nullptr, *dbg_tmp_ = nullptr, *dbu_tmp_ = nullptr, *da_tmp_ = nullptr;
  ggml_bf16_t* x_rows_ = nullptr;
  size_t bwd_tokens_ = 0;
  std::vector<ForwardCache> cache_stack_;
  int cache_top_ = 0;
  std::vector<int> last_backward_expert_tokens_;
  SFTProfiler profiler_;

  bool has_lora() const {
    return rank_ > 0 && gate_lora_a_ && gate_lora_b_ && up_lora_a_ && up_lora_b_ && down_lora_a_ && down_lora_b_;
  }

  const ForwardCache& top_cache() const {
    if (cache_top_ == 0) throw std::runtime_error("RAWINT4 SFT: no forward cache");
    return cache_stack_[cache_top_ - 1];
  }
  ForwardCache& push_cache() {
    if (cache_top_ >= (int)cache_stack_.size()) throw std::runtime_error("RAWINT4 SFT: forward cache stack overflow");
    ForwardCache& c = cache_stack_[cache_top_++];
    c.valid = true;
    return c;
  }
  ForwardCache pop_cache() {
    if (cache_top_ == 0) return ForwardCache{};
    ForwardCache c = std::move(cache_stack_[--cache_top_]);
    cache_stack_[cache_top_] = ForwardCache{};
    return c;
  }

  // Carve the base's per-expert pools exactly as AVX2_MOE_BASE::forward_prefill does.
  void carve_pools() {
    const int K = config_.hidden_size, N = config_.intermediate_size;
    row_offset_.assign(config_.expert_num + 1, 0);
    size_t offset = 0;
    void* ba = Root::gate_up_ba_pool_;
    void* gbc = Root::gate_bc_pool_;
    void* ubc = Root::up_bc_pool_;
    void* dba = Root::down_ba_pool_;
    void* dbc = Root::down_bc_pool_;
    auto align64 = [](size_t v) { return (v + 63) & ~(size_t)63; };
    for (int e = 0; e < config_.expert_num; e++) {
      row_offset_[e] = (int)offset;
      m_local_input_ptr_[e] = Root::m_local_input_ + offset * K;
      m_local_gate_output_ptr_[e] = Root::m_local_gate_output_ + offset * N;
      m_local_up_output_ptr_[e] = Root::m_local_up_output_ + offset * N;
      m_local_down_output_ptr_[e] = Root::m_local_down_output_ + offset * K;
      offset += m_local_num_[e];
      if (m_local_num_[e] == 0) continue;
      const size_t max_m = m_local_num_[e];
      gate_up_ba_[e]->max_m = max_m;
      gate_up_ba_[e]->set_data(ba);
      ba = (void*)((uintptr_t)ba + align64(Root::buffer_a_required_size(max_m, K)));
      gate_bc_[e]->max_m = max_m;
      gate_bc_[e]->set_data(gbc);
      gbc = (void*)((uintptr_t)gbc + align64(Root::buffer_c_required_size(max_m, N)));
      up_bc_[e]->max_m = max_m;
      up_bc_[e]->set_data(ubc);
      ubc = (void*)((uintptr_t)ubc + align64(Root::buffer_c_required_size(max_m, N)));
      down_ba_[e]->max_m = max_m;
      down_ba_[e]->set_data(dba);
      dba = (void*)((uintptr_t)dba + align64(Root::buffer_a_required_size(max_m, N)));
      down_bc_[e]->max_m = max_m;
      down_bc_[e]->set_data(dbc);
      dbc = (void*)((uintptr_t)dbc + align64(Root::buffer_c_required_size(max_m, K)));
    }
    row_offset_[config_.expert_num] = (int)offset;
  }

  void ensure_lora_bt() {
    if (bt_valid_ || !has_lora()) return;
    const int K = config_.hidden_size, N = config_.intermediate_size, r = rank_, E = config_.expert_num;
    bt_gate_s_.resize((size_t)E * r * N);
    bt_up_s_.resize((size_t)E * r * N);
    bt_down_s_.resize((size_t)E * r * K);
    bt_gate_ = bt_gate_s_.data();
    bt_up_ = bt_up_s_.data();
    bt_down_ = bt_down_s_.data();
    auto pool = config_.pool->get_subpool(tp_part_idx);
    pool->do_work_stealing_job(
        E, nullptr,
        [&](int e) {
          sft_rawint4::sft_transpose_b(N, r, gate_lora_b_ + (size_t)e * N * r, bt_gate_ + (size_t)e * r * N);
          sft_rawint4::sft_transpose_b(N, r, up_lora_b_ + (size_t)e * N * r, bt_up_ + (size_t)e * r * N);
          sft_rawint4::sft_transpose_b(K, r, down_lora_b_ + (size_t)e * K * r, bt_down_ + (size_t)e * r * K);
        },
        nullptr);
    bt_valid_ = true;
  }

  void ensure_work(int tokens_total) {
    const size_t need = (size_t)std::max(tokens_total, 1) * std::max(rank_, 1);
    if (work_tokens_ >= (size_t)tokens_total && u_gate_) return;
    u_gate_s_.assign(need, 0.f);
    u_up_s_.assign(need, 0.f);
    u_down_s_.assign(need, 0.f);
    u_gate_ = u_gate_s_.data();
    u_up_ = u_up_s_.data();
    u_down_ = u_down_s_.data();
    work_tokens_ = tokens_total;
  }

  void ensure_bwd(int tokens_total) {
    const int K = config_.hidden_size, N = config_.intermediate_size, r = std::max(rank_, 1), E = config_.expert_num;
    const size_t tt = std::max(tokens_total, 1);
    if (bwd_tokens_ >= tt && gy_) return;
    gy_s_.resize(tt * K);
    gh_s_.resize(tt * N);
    gg_s_.resize(tt * N);
    gu_s_.resize(tt * N);
    gx_s_.resize(tt * K);
    v_s_.resize(tt * r);
    vg_s_.resize(tt * r);
    vu_s_.resize(tt * r);
    x_rows_s_.resize(tt * K);
    // per-active-expert temporaries for the bf16 slices (bounded by the expert count)
    const size_t active_max = std::min<size_t>(E, tt);
    dbg_s_.resize(active_max * N * r);
    dbu_s_.resize(active_max * N * r);
    da_s_.resize(active_max * r * N);
    gy_ = gy_s_.data();
    gh_ = gh_s_.data();
    gg_ = gg_s_.data();
    gu_ = gu_s_.data();
    gx_ = gx_s_.data();
    v_ = v_s_.data();
    vg_ = vg_s_.data();
    vu_ = vu_s_.data();
    dbg_tmp_ = dbg_s_.data();
    dbu_tmp_ = dbu_s_.data();
    da_tmp_ = da_s_.data();
    x_rows_ = x_rows_s_.data();
    bwd_tokens_ = tt;
    // the gathered input rows for the LoRA grads come from the cache's input on demand
  }

  static void fp32_to_bf16(ggml_bf16_t* dst, const float* src, size_t count) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) store_fp32_to_bf16(dst + i, _mm256_loadu_ps(src + i));
    for (; i < count; i++) dst[i] = GGML_FP32_TO_BF16(src[i]);
  }

  // dst[i] = (accumulate ? dst[i] : 0) + src[i], bf16 storage
  static void write_bf16_slice(ggml_bf16_t* dst, const float* src, size_t count, bool accumulate) {
    size_t i = 0;
    for (; i + 8 <= count; i += 8) {
      __m256 v = _mm256_loadu_ps(src + i);
      if (accumulate) v = _mm256_add_ps(v, load_bf16_to_fp32(dst + i));
      store_fp32_to_bf16(dst + i, v);
    }
    for (; i < count; i++) {
      float v = src[i];
      if (accumulate) v += GGML_BF16_TO_FP32(dst[i]);
      dst[i] = GGML_FP32_TO_BF16(v);
    }
  }

  // sigmoid for the scalar tails.  The build uses -ffast-math (finite-math-only), so exp() of an
  // argument past the float range is undefined rather than inf: clamp like exp256_ps does.
  static inline float sigmoid_scalar(float x) {
    const float z = std::min(std::max(-x, -87.f), 88.f);
    return 1.f / (1.f + std::exp(z));
  }
  // exp() for 8 lanes: cephes-style polynomial, adequate for the sigmoid here
  static inline __m256 exp256_ps(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.f)), _mm256_set1_ps(88.f));
    const __m256 log2e = _mm256_set1_ps(1.44269504f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    r = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.f)));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
  }
};

}  // namespace avx2

#endif  // CPUINFER_OPERATOR_AVX2_SFT_RAW_INT4_MOE_H
