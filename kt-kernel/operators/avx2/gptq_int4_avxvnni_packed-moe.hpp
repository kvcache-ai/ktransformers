/**
 * @Description  : AVX-VNNI-256 packed GPTQ-Int4 MoE operator (int4 weights stay resident)
 * SPDX-License-Identifier: Apache-2.0
 *
 * Same GEMM/MoE structure as gptq_int4_avxvnni-moe.hpp: the base-class
 * pipeline runs gate, up and down as three separate GEMMs, and SwiGLU is
 * applied by the base class (plain silu / swiglu_limit / swigluoai all come
 * from there). The difference is weight residency and the inner kernel:
 *
 *   The pre-unpacked backends expand every weight into a persistent int8
 *   [N, K] copy at load time (~1.05 B/weight incl. scales and sums). This
 *   backend keeps the GPTQ int4 nibbles packed for the whole lifetime of the
 *   model — ~0.56 B/weight (incl. scales + c2), about half the footprint:
 *
 *     BufferB per projection: qweight [N, K/8] int32 (transposed view of the
 *     GPTQ source, still 0.5 B/weight) + scales [N, num_groups] fp32 + c2
 *     [N, num_groups] fp32 correction table (c2 = 128 * scale * rowsum,
 *     computed once at load time with integer nibble sums).
 *
 *   The nibble -> (nibble - 8) int8 unpacking happens inside the GEMM: each
 *   8-column block is unpacked once into a staging buffer that is reused
 *   across all activation rows (unpack once, use m times) — L1-resident
 *   16KB stack for k <= 2048, auto-sized heap (L2-resident) beyond, so no
 *   model dimension is hard-limited. For Qwen3-30B-A3B the expert weights
 *   shrink from ~30.4 GB (pre-unpacked) to ~16.3 GB, fitting where the
 *   pre-unpacked VNNI backend runs out of memory.
 *
 * dpbusd math: activations are quantized per group to biased uint8 (zp=128)
 * exactly once per expert projection — when the base packs the input into
 * BufferA (biased u8 + per-group fp32 scales), so the GEMM consumes
 * pre-quantized rows for decode and prefill alike; the +128 bias in the
 * dpbusd result is removed exactly with the per-group weight row-sum
 * carried in c2, and the per-group int32 partial sums are rescaled into
 * fp32 accumulators right after each group (scales differ per group, so
 * accumulation must not straddle groups).
 **/
#ifndef CPUINFER_OPERATOR_AVX2_GPTQ_INT4_AVXVNNI_PACKED_MOE_H
#define CPUINFER_OPERATOR_AVX2_GPTQ_INT4_AVXVNNI_PACKED_MOE_H

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "avx2_bf16_utils.hpp"
#include "moe_base.hpp"
#ifdef USE_INTEL_NPU
#include "../intel_npu/prefill.hpp"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define KT_AVXVNNI256_PACKED_TARGET __attribute__((target("avx2,avxvnni,fma,f16c")))
#define KT_AVXVNNI256_PACKED_INLINE __attribute__((target("avx2,avxvnni,fma,f16c"), always_inline))
#else
#define KT_AVXVNNI256_PACKED_TARGET
#define KT_AVXVNNI256_PACKED_INLINE
#endif

namespace avxvnni_packed {

static constexpr int MAX_SUPPORTED_GROUP_SIZE = 2048;
static constexpr int MAX_TMP_ROW = 2048;  // L1d group-tile budget (8 rows x 2048 B = 16 KiB)

KT_AVXVNNI256_PACKED_INLINE
static inline float hmax_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 m = _mm_max_ps(lo, hi);
  m = _mm_max_ps(m, _mm_permute_ps(m, 0x4E));  // swap halves
  m = _mm_max_ps(m, _mm_permute_ps(m, 0xB1));  // swap pairs
  return _mm_cvtss_f32(m);
}

// Unpack 4 consecutive int32 words (32 nibbles, GPTQ LSB-first) into one __m256i
// of 32 s8 lanes = (nibble - 8), ready for dpbusd's b operand. No row-sum
// accumulation here (the load-time c2 table carries it).
KT_AVXVNNI256_PACKED_INLINE
static inline __m256i unpack_4words_to_s8_nosad(const int32_t* qwords) {
  const __m128i MASK = _mm_set1_epi8(0x0F);
  __m128i w = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qwords));
  __m128i even = _mm_and_si128(w, MASK);
  __m128i odd = _mm_and_si128(_mm_srli_epi16(w, 4), MASK);
  __m128i lo16 = _mm_unpacklo_epi8(even, odd);
  __m128i hi16 = _mm_unpackhi_epi8(even, odd);
  __m256i nibs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo16), hi16, 1);
  return _mm256_sub_epi8(nibs, _mm256_set1_epi8(8));
}

KT_AVXVNNI256_PACKED_INLINE
static inline float hsum_ps(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  s = _mm_hadd_ps(s, s);
  s = _mm_hadd_ps(s, s);
  return _mm_cvtss_f32(s);
}

KT_AVXVNNI256_PACKED_INLINE
static inline __m128i hsum4_epi32_packed(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
  __m256i t0 = _mm256_unpacklo_epi32(a0, a1);
  __m256i t1 = _mm256_unpackhi_epi32(a0, a1);
  __m256i t2 = _mm256_unpacklo_epi32(a2, a3);
  __m256i t3 = _mm256_unpackhi_epi32(a2, a3);
  __m256i s01 = _mm256_add_epi32(t0, t1);
  __m256i s23 = _mm256_add_epi32(t2, t3);
  __m256i lo = _mm256_unpacklo_epi64(s01, s23);
  __m256i hi = _mm256_unpackhi_epi64(s01, s23);
  __m256i sum = _mm256_add_epi32(lo, hi);
  return _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
}

// Per-group activation quantization for a bf16 source row (run once per
// expert projection when the base packs the input row into BufferA):
// per-group scale = max_abs/127 (ties-to-even, zp=128, clamp 0-255, all-zero
// group -> memset zp128 + scale 1.0f; the kernel's c2 correction cancels the
// 128*bias term exactly, so the all-zero case needs no special handling in
// the GEMM). Contract: k % group_size == 0 (no tail).
KT_AVXVNNI256_PACKED_TARGET
static inline void quantize_bf16_to_u8_pg(const ggml_bf16_t* x, uint8_t* out_u8, float* scales_out, int k,
                                          int group_size) {
  const __m256 ABS_MASK = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i zero256 = _mm256_setzero_si256();
  const __m256i zp = _mm256_set1_epi32(128);
  const __m256i vmax_i32 = _mm256_set1_epi32(255);
  const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const int num_groups = k / group_size;
  for (int g = 0; g < num_groups; g++) {
    const ggml_bf16_t* sg = x + (int64_t)g * group_size;
    __m256 vmax = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= group_size; i += 8) {
      __m256 v = avx2::load_bf16_to_fp32(sg + i);
      vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, ABS_MASK));
    }
    float max_abs = hmax_ps(vmax);
    for (; i < group_size; i++) {
      max_abs = std::max(max_abs, std::fabs(GGML_BF16_TO_FP32(sg[i])));
    }
    if (max_abs <= std::numeric_limits<float>::min()) {
      std::memset(out_u8 + (int64_t)g * group_size, 128, group_size);
      scales_out[g] = 1.0f;
      continue;
    }
    const float scale = max_abs / 127.0f;
    scales_out[g] = scale;
    const float inv = 1.0f / scale;
    const __m256 inv_v = _mm256_set1_ps(inv);
    uint8_t* dg = out_u8 + (int64_t)g * group_size;
    auto quant8_i32 = [&](const ggml_bf16_t* p) -> __m256i {
      __m256 v = avx2::load_bf16_to_fp32(p);
      __m256 rounded = _mm256_round_ps(_mm256_mul_ps(v, inv_v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      __m256i vi = _mm256_add_epi32(_mm256_cvtps_epi32(rounded), zp);
      return _mm256_min_epi32(_mm256_max_epi32(vi, zero256), vmax_i32);
    };
    i = 0;
    for (; i + 32 <= group_size; i += 32) {
      __m256i p01 = _mm256_packs_epi32(quant8_i32(sg + i), quant8_i32(sg + i + 8));
      __m256i p23 = _mm256_packs_epi32(quant8_i32(sg + i + 16), quant8_i32(sg + i + 24));
      __m256i pk = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm_idx);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dg + i), pk);
    }
    for (; i + 8 <= group_size; i += 8) {
      __m256i vi = quant8_i32(sg + i);
      __m128i lo32 = _mm256_castsi256_si128(vi);
      __m128i hi32 = _mm256_extracti128_si256(vi, 1);
      __m128i packed16 = _mm_packus_epi32(lo32, hi32);
      __m128i packed8 = _mm_packus_epi16(packed16, packed16);
      _mm_storel_epi64(reinterpret_cast<__m128i*>(dg + i), packed8);
    }
    for (; i < group_size; i++) {
      int q = (int)std::lrint(GGML_BF16_TO_FP32(sg[i]) * inv) + 128;
      dg[i] = (uint8_t)std::clamp(q, 0, 255);
    }
  }
}

constexpr int IKJ_N8_NR = 8;

// Unpack a K-group tile of 8 weight rows into L1d-resident w_tmp (8 x tmp_stride)
// and gather the per-group scales/c2 into contiguous [16][8] tables.
KT_AVXVNNI256_PACKED_TARGET
static void unpack_8rows_tile(const int32_t* const qwr[IKJ_N8_NR], const float* const scr[IKJ_N8_NR],
                              const float* const c2r[IKJ_N8_NR], int g_start, int gcnt, int words_per_group,
                              int lanes_per_group, int group_size, uint8_t* w_tmp, size_t tmp_stride,
                              float sc_buf[16][IKJ_N8_NR], float c2_buf[16][IKJ_N8_NR]) {
  for (int j = 0; j < IKJ_N8_NR; ++j) {
    const int32_t* src_base = qwr[j] + (size_t)g_start * words_per_group;
    uint8_t* dst_base = w_tmp + (size_t)j * tmp_stride;
    const float* s_src = scr[j] + g_start;
    const float* c_src = c2r[j] + g_start;
    for (int gi = 0; gi < gcnt; ++gi) {
      sc_buf[gi][j] = s_src[gi];
      c2_buf[gi][j] = c_src[gi];
      const int32_t* src = src_base + (size_t)gi * words_per_group;
      uint8_t* dst = dst_base + (size_t)gi * group_size;
      for (int lane = 0; lane < lanes_per_group; ++lane) {
        __m256i u = unpack_4words_to_s8_nosad(src + lane * 4);
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + lane * 32), u);
      }
    }
  }
}

// Single-token decode path: unpacks 8 weight rows on the fly in registers
// without writing or reading an intermediate staging buffer.
KT_AVXVNNI256_PACKED_TARGET
static void uk_m1_fused(int num_groups, int lanes_per_group, int words_per_group, const int32_t* const qwr[IKJ_N8_NR],
                        const float* const scr[IKJ_N8_NR], const float* const c2r[IKJ_N8_NR], const uint8_t* xm,
                        const float* sxa, float* c_dst) {
  __m256 fp0 = _mm256_setzero_ps(), fp1 = _mm256_setzero_ps(), fp2 = _mm256_setzero_ps(), fp3 = _mm256_setzero_ps();
  __m256 fp4 = _mm256_setzero_ps(), fp5 = _mm256_setzero_ps(), fp6 = _mm256_setzero_ps(), fp7 = _mm256_setzero_ps();
  float rc0 = 0.0f, rc1 = 0.0f, rc2 = 0.0f, rc3 = 0.0f, rc4 = 0.0f, rc5 = 0.0f, rc6 = 0.0f, rc7 = 0.0f;
  for (int g = 0; g < num_groups; ++g) {
    const float sg = sxa[g];
    __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
    __m256i acc2 = _mm256_setzero_si256(), acc3 = _mm256_setzero_si256();
    __m256i acc4 = _mm256_setzero_si256(), acc5 = _mm256_setzero_si256();
    __m256i acc6 = _mm256_setzero_si256(), acc7 = _mm256_setzero_si256();
    const uint8_t* xg = xm + (size_t)g * (lanes_per_group * 32);
    const int32_t* p0 = qwr[0] + (size_t)g * words_per_group;
    const int32_t* p1 = qwr[1] + (size_t)g * words_per_group;
    const int32_t* p2 = qwr[2] + (size_t)g * words_per_group;
    const int32_t* p3 = qwr[3] + (size_t)g * words_per_group;
    const int32_t* p4 = qwr[4] + (size_t)g * words_per_group;
    const int32_t* p5 = qwr[5] + (size_t)g * words_per_group;
    const int32_t* p6 = qwr[6] + (size_t)g * words_per_group;
    const int32_t* p7 = qwr[7] + (size_t)g * words_per_group;
    for (int lane = 0; lane < lanes_per_group; ++lane) {
      const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + lane * 32));
      acc0 = _mm256_dpbusd_epi32(acc0, av, unpack_4words_to_s8_nosad(p0 + lane * 4));
      acc1 = _mm256_dpbusd_epi32(acc1, av, unpack_4words_to_s8_nosad(p1 + lane * 4));
      acc2 = _mm256_dpbusd_epi32(acc2, av, unpack_4words_to_s8_nosad(p2 + lane * 4));
      acc3 = _mm256_dpbusd_epi32(acc3, av, unpack_4words_to_s8_nosad(p3 + lane * 4));
      acc4 = _mm256_dpbusd_epi32(acc4, av, unpack_4words_to_s8_nosad(p4 + lane * 4));
      acc5 = _mm256_dpbusd_epi32(acc5, av, unpack_4words_to_s8_nosad(p5 + lane * 4));
      acc6 = _mm256_dpbusd_epi32(acc6, av, unpack_4words_to_s8_nosad(p6 + lane * 4));
      acc7 = _mm256_dpbusd_epi32(acc7, av, unpack_4words_to_s8_nosad(p7 + lane * 4));
    }
    fp0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_set1_ps(sg * scr[0][g]), fp0);
    fp1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_set1_ps(sg * scr[1][g]), fp1);
    fp2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc2), _mm256_set1_ps(sg * scr[2][g]), fp2);
    fp3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc3), _mm256_set1_ps(sg * scr[3][g]), fp3);
    fp4 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc4), _mm256_set1_ps(sg * scr[4][g]), fp4);
    fp5 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc5), _mm256_set1_ps(sg * scr[5][g]), fp5);
    fp6 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc6), _mm256_set1_ps(sg * scr[6][g]), fp6);
    fp7 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc7), _mm256_set1_ps(sg * scr[7][g]), fp7);
    rc0 += sg * c2r[0][g];
    rc1 += sg * c2r[1][g];
    rc2 += sg * c2r[2][g];
    rc3 += sg * c2r[3][g];
    rc4 += sg * c2r[4][g];
    rc5 += sg * c2r[5][g];
    rc6 += sg * c2r[6][g];
    rc7 += sg * c2r[7][g];
  }
  c_dst[0] = hsum_ps(fp0) - rc0;
  c_dst[1] = hsum_ps(fp1) - rc1;
  c_dst[2] = hsum_ps(fp2) - rc2;
  c_dst[3] = hsum_ps(fp3) - rc3;
  c_dst[4] = hsum_ps(fp4) - rc4;
  c_dst[5] = hsum_ps(fp5) - rc5;
  c_dst[6] = hsum_ps(fp6) - rc6;
  c_dst[7] = hsum_ps(fp7) - rc7;
}

// Multi-token path: 1x8 L1d-tiled dpbusd with vectorized 8-way hsum and
// contiguous pre-gathered scale/c2 FMA accumulation.
KT_AVXVNNI256_PACKED_TARGET
static void uk_1x8_packed(int g_start, int gcnt, int gs, int lanes_per_group, const uint8_t* w_tmp, size_t tmp_stride,
                          const uint8_t* a_row, const float* sxa, const float sc_buf[16][IKJ_N8_NR],
                          const float c2_buf[16][IKJ_N8_NR], float* c_dst, bool first_chunk) {
  __m256 cv = first_chunk ? _mm256_setzero_ps() : _mm256_loadu_ps(c_dst);
  const uint8_t* b0 = w_tmp + 0 * tmp_stride;
  const uint8_t* b1 = w_tmp + 1 * tmp_stride;
  const uint8_t* b2 = w_tmp + 2 * tmp_stride;
  const uint8_t* b3 = w_tmp + 3 * tmp_stride;
  const uint8_t* b4 = w_tmp + 4 * tmp_stride;
  const uint8_t* b5 = w_tmp + 5 * tmp_stride;
  const uint8_t* b6 = w_tmp + 6 * tmp_stride;
  const uint8_t* b7 = w_tmp + 7 * tmp_stride;
  for (int gi = 0; gi < gcnt; ++gi) {
    const int g = g_start + gi;
    const uint8_t* xg = a_row + (size_t)g * gs;
    const int w_off = gi * gs;
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
            a3 = _mm256_setzero_si256();
    __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
            a7 = _mm256_setzero_si256();
    for (int lane = 0; lane < lanes_per_group; ++lane) {
      const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + lane * 32));
      const int lo = w_off + lane * 32;
      a0 = _mm256_dpbusd_epi32(a0, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b0 + lo)));
      a1 = _mm256_dpbusd_epi32(a1, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b1 + lo)));
      a2 = _mm256_dpbusd_epi32(a2, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b2 + lo)));
      a3 = _mm256_dpbusd_epi32(a3, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b3 + lo)));
      a4 = _mm256_dpbusd_epi32(a4, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b4 + lo)));
      a5 = _mm256_dpbusd_epi32(a5, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b5 + lo)));
      a6 = _mm256_dpbusd_epi32(a6, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b6 + lo)));
      a7 = _mm256_dpbusd_epi32(a7, av, _mm256_load_si256(reinterpret_cast<const __m256i*>(b7 + lo)));
    }
    const float sg = sxa[g];
    const __m256i dots = _mm256_set_m128i(hsum4_epi32_packed(a4, a5, a6, a7), hsum4_epi32_packed(a0, a1, a2, a3));
    cv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots), _mm256_mul_ps(_mm256_load_ps(sc_buf[gi]), _mm256_set1_ps(sg)),
                         _mm256_fnmadd_ps(_mm256_set1_ps(sg), _mm256_load_ps(c2_buf[gi]), cv));
  }
  _mm256_storeu_ps(c_dst, cv);
}

// Split [0, n) into nth tasks at 8-column jb-block granularity instead of
// avx2::split_range's element granularity. n % 8 == 0 is guaranteed by the
// BufferB k-alignment contract (hidden_size and intermediate_size each serve
// as the k of one projection), and nth <= n/8 for the recommended_nth this
// backend uses — so every task boundary lands on a jb-block edge, no block
// ever straddles tasks, and every task owns at least one full block. The
// GEMM's per-column stores are therefore unconditional.
static inline std::pair<int, int> split_range_jb(int n, int ith, int nth) {
  const int jb_total = n / IKJ_N8_NR;
  const int per = jb_total / nth;
  const int rem = jb_total % nth;
  const int start = (ith * per + std::min(ith, rem)) * IKJ_N8_NR;
  return {start, start + (per + (ith < rem ? 1 : 0)) * IKJ_N8_NR};
}

struct GemmKernelAVXVNNI256PackedGPTQInt4 {
  using dt = ggml_bf16_t;
  using output_t = float;
  static constexpr int M_STEP = 1;
  static constexpr int N_STEP = 8;
  static constexpr int K_STEP = 8;
  static constexpr int N_BLOCK = 64;
  static constexpr int K_BLOCK = 128;
  static constexpr double ELEMENT_SIZE = 0.5;

  static void config() {}

  static int recommended_nth(int n) { return std::max(1, n / N_BLOCK); }

  static std::pair<int, int> split_range_n(int n, int ith, int nth) { return split_range_jb(n, ith, nth); }

  // Quantized activations: the base packs each expert's input rows into
  // BufferA with a single from_mat call per expert (before any GEMM task is
  // dispatched — the work-stealing jobs are synchronous), so the per-group
  // quantization runs exactly once per expert projection, for decode and
  // prefill alike. The GEMM consumes the pre-quantized rows.
  struct BufferA {
    uint8_t* data = nullptr;  // [max_m, k] biased u8 (zp=128)
    float* scales = nullptr;  // [max_m, k/group_size] per-group fp32
    size_t max_m = 0;
    size_t k = 0;
    int group_size = 128;

    BufferA() = default;
    BufferA(size_t m, size_t k_, int gs, void* ptr) { init(m, k_, gs, ptr); }

    static size_t required_size(size_t m, size_t k, int gs) { return m * k + m * (k / gs) * sizeof(float); }

    void init(size_t m, size_t k_, int gs, void* ptr) {
      k = k_;
      group_size = gs;
      max_m = m;
      if (group_size <= 0 || (k % group_size) != 0) {
        throw std::runtime_error(
            "AVX-VNNI-256 packed GPTQ INT4 requires k to be a positive multiple of group_size "
            "(per-group activation quantization)");
      }
      set_data(ptr);
    }

    void set_data(void* ptr) {
      data = (uint8_t*)ptr;
      scales = ptr == nullptr ? nullptr : (float*)((uint8_t*)ptr + max_m * k);
    }

    void from_mat(int m, const ggml_bf16_t* src, int ith, int nth) {
      int m_start = 0, m_end = m;
      if (!(ith == 0 && nth == 1)) {
        auto [s, e] = avx2::split_range(m, ith, nth);
        m_start = s;
        m_end = e;
      }
      const int ng = (int)(k / group_size);
      for (int mi = m_start; mi < m_end; ++mi) {
        quantize_bf16_to_u8_pg(src + (size_t)mi * k, data + (size_t)mi * k, scales + (size_t)mi * ng, (int)k,
                               group_size);
      }
    }
  };

  // Packed-int4 resident weights (0.5 B/weight + scales + c2, no int8 copy).
  struct BufferB {
    int32_t* qweight = nullptr;  // [N, K/8] int32 (transposed GPTQ source view)
    float* scales = nullptr;     // [N, num_groups] fp32
    float* c2 = nullptr;         // [N, num_groups] fp32 (128 * scale * rowsum)
    int n = 0;
    int k = 0;
    int group_size = 128;
    int num_groups = 0;
    int k_packed = 0;

    BufferB() = default;
    BufferB(size_t n_, size_t k_, int gs, void* ptr) { init(n_, k_, gs, ptr); }

    static size_t required_size(size_t n, size_t k, int gs) {
      const size_t num_groups = k / gs;
      return (k / 8) * n * sizeof(int32_t) + 2 * num_groups * n * sizeof(float);
    }

    void init(size_t n_, size_t k_, int gs, void* ptr) {
      n = (int)n_;
      k = (int)k_;
      group_size = gs;
      if (group_size <= 0 || (group_size % 32) != 0) {
        throw std::runtime_error("AVX-VNNI-256 packed GPTQ INT4 requires group_size to be a positive multiple of 32");
      }
      if (group_size > MAX_SUPPORTED_GROUP_SIZE) {
        throw std::runtime_error("AVX-VNNI-256 packed GPTQ INT4 requires group_size <= 2048");
      }
      if ((k % 8) != 0 || (k % group_size) != 0) {
        throw std::runtime_error("AVX-VNNI-256 packed GPTQ INT4 requires k to be divisible by both 8 and group_size");
      }
      k_packed = k / 8;
      num_groups = k / group_size;
      qweight = (int32_t*)ptr;
      scales = (float*)((uint8_t*)ptr + (size_t)k_packed * n * sizeof(int32_t));
      c2 = (float*)((uint8_t*)scales + (size_t)num_groups * n * sizeof(float));
    }

    // Transposing gather from the GPTQ source layout for this task's column
    // slice [n_start, n_end): for each local row ni, read the k_packed int32
    // source words at src_qweight[w * n + ni] (source [K/8, N]) and the fp32
    // scales at src_scales[g * n + ni], storing row-major here (nibbles stay
    // packed — a pure int32 copy, no format conversion). The c2 correction
    // table is computed per row: rowsum = sum(nibble) - 8*group_size over the
    // raw nibbles (int64), c2 = 128 * scale * rowsum.
    KT_AVXVNNI256_PACKED_TARGET
    void from_mat(const uint32_t* src_qweight, const float* src_scales, int ith, int nth) {
      auto [n_start, n_end] = avx2::split_range(n, ith, nth);
      const int words_per_group = group_size / 8;
      const __m128i nib_mask = _mm_set1_epi8(0x0F);
      const __m128i zero128 = _mm_setzero_si128();
      int ni = n_start;
      for (; ni + 4 <= n_end; ni += 4) {
        int32_t* dst0 = qweight + (size_t)(ni + 0) * k_packed;
        int32_t* dst1 = qweight + (size_t)(ni + 1) * k_packed;
        int32_t* dst2 = qweight + (size_t)(ni + 2) * k_packed;
        int32_t* dst3 = qweight + (size_t)(ni + 3) * k_packed;
        float* sc0 = scales + (size_t)(ni + 0) * num_groups;
        float* sc1 = scales + (size_t)(ni + 1) * num_groups;
        float* sc2 = scales + (size_t)(ni + 2) * num_groups;
        float* sc3 = scales + (size_t)(ni + 3) * num_groups;
        float* c20 = c2 + (size_t)(ni + 0) * num_groups;
        float* c21 = c2 + (size_t)(ni + 1) * num_groups;
        float* c22 = c2 + (size_t)(ni + 2) * num_groups;
        float* c23 = c2 + (size_t)(ni + 3) * num_groups;
        for (int g = 0; g < num_groups; ++g) {
          __m128i s0 = zero128, s1 = zero128, s2 = zero128, s3 = zero128;
          const int w_base = g * words_per_group;
          // group_size is validated to be a positive multiple of 32, so
          // words_per_group is always a multiple of 4.
          for (int wr = 0; wr < words_per_group; wr += 4) {
            const uint32_t* p = src_qweight + (size_t)(w_base + wr) * n + ni;
            const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0 * n));
            const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 1 * n));
            const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * n));
            const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 3 * n));
            const __m128i t0 = _mm_unpacklo_epi32(r0, r1);
            const __m128i t1 = _mm_unpackhi_epi32(r0, r1);
            const __m128i t2 = _mm_unpacklo_epi32(r2, r3);
            const __m128i t3 = _mm_unpackhi_epi32(r2, r3);
            const __m128i d0 = _mm_unpacklo_epi64(t0, t2);
            const __m128i d1 = _mm_unpackhi_epi64(t0, t2);
            const __m128i d2 = _mm_unpacklo_epi64(t1, t3);
            const __m128i d3 = _mm_unpackhi_epi64(t1, t3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst0 + w_base + wr), d0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst1 + w_base + wr), d1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst2 + w_base + wr), d2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst3 + w_base + wr), d3);
            auto sum4_nibbles = [&](__m128i d) -> __m128i {
              __m128i lo = _mm_and_si128(d, nib_mask);
              __m128i hi = _mm_and_si128(_mm_srli_epi16(d, 4), nib_mask);
              return _mm_add_epi64(_mm_sad_epu8(lo, zero128), _mm_sad_epu8(hi, zero128));
            };
            s0 = _mm_add_epi64(s0, sum4_nibbles(d0));
            s1 = _mm_add_epi64(s1, sum4_nibbles(d1));
            s2 = _mm_add_epi64(s2, sum4_nibbles(d2));
            s3 = _mm_add_epi64(s3, sum4_nibbles(d3));
          }
          const int64_t nib0 = _mm_cvtsi128_si64(s0) + _mm_extract_epi64(s0, 1);
          const int64_t nib1 = _mm_cvtsi128_si64(s1) + _mm_extract_epi64(s1, 1);
          const int64_t nib2 = _mm_cvtsi128_si64(s2) + _mm_extract_epi64(s2, 1);
          const int64_t nib3 = _mm_cvtsi128_si64(s3) + _mm_extract_epi64(s3, 1);
          const float scv[4] = {src_scales[(size_t)g * n + ni + 0], src_scales[(size_t)g * n + ni + 1],
                                src_scales[(size_t)g * n + ni + 2], src_scales[(size_t)g * n + ni + 3]};
          const float bias = 8.0f * (float)group_size;
          sc0[g] = scv[0]; c20[g] = 128.0f * scv[0] * ((float)nib0 - bias);
          sc1[g] = scv[1]; c21[g] = 128.0f * scv[1] * ((float)nib1 - bias);
          sc2[g] = scv[2]; c22[g] = 128.0f * scv[2] * ((float)nib2 - bias);
          sc3[g] = scv[3]; c23[g] = 128.0f * scv[3] * ((float)nib3 - bias);
        }
      }
      for (; ni < n_end; ++ni) {
        int32_t* dst_row = qweight + (size_t)ni * k_packed;
        float* sc_row = scales + (size_t)ni * num_groups;
        float* c2_row = c2 + (size_t)ni * num_groups;
        for (int g = 0; g < num_groups; ++g) {
          int64_t nibble_sum = 0;
          const int w_base = g * words_per_group;
          for (int wr = 0; wr < words_per_group; ++wr) {
            const uint32_t packed = src_qweight[(size_t)(w_base + wr) * n + ni];
            dst_row[w_base + wr] = (int32_t)packed;
            for (int nb = 0; nb < 8; ++nb) {
              nibble_sum += (packed >> (nb * 4)) & 0xF;
            }
          }
          const int64_t rowsum = nibble_sum - 8 * (int64_t)group_size;
          const float sc = src_scales[(size_t)g * n + ni];
          sc_row[g] = sc;
          c2_row[g] = 128.0f * sc * (float)rowsum;
        }
      }
    }
  };

  struct BufferC {
    float* data = nullptr;
    size_t max_m = 0;
    size_t n = 0;

    BufferC() = default;
    BufferC(size_t m, size_t n_, void* ptr) : data((float*)ptr), max_m(m), n(n_) {}

    static size_t required_size(size_t m, size_t n) { return m * n * sizeof(float); }

    void set_data(void* ptr) { data = (float*)ptr; }

    void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
      auto [n_start, n_end] = avx2::split_range((int)n, ith, nth);
      for (int mi = 0; mi < m; ++mi) {
        float* src_row = data + mi * n;
        ggml_bf16_t* dst_row = dst + mi * n;
        int j = n_start;
        for (; j + 8 <= n_end; j += 8) {
          avx2::store_fp32_to_bf16(dst_row + j, _mm256_loadu_ps(src_row + j));
        }
        for (; j < n_end; ++j) {
          dst_row[j] = GGML_FP32_TO_BF16(src_row[j]);
        }
      }
    }
  };
};

// ---------------------------------------------------------------------------
// Core GEMM — the packed counterpart of gemm_gptq_sym_int4_avxvnni256.
// Task = one column block [n_start, n_end) from (ith, nth). Activations
// arrive pre-quantized in BufferA (biased u8 + per-group fp32 scales,
// quantized exactly once per expert projection when the base packs the
// input). Per 8-column jb block the 8 weight rows are unpacked into the
// staging buffer once and reused across all m activation rows; 8 dpbusd
// chains share one activation load, each group's int32 partials are
// rescaled into fp32 accumulators immediately, and the +128 weight bias is
// removed exactly with the c2 table:
//   out[m, col] = sum_g a_scale[m, g] * w_scale[col, g] * dot_g
//                 - sum_g a_scale[m, g] * c2[col, g]
// Task ranges are split at 8-column jb-block granularity (split_range_jb), so
// blocks never straddle tasks and every task owns whole blocks — the inner
// stores are unconditional.
// ---------------------------------------------------------------------------
KT_AVXVNNI256_PACKED_TARGET
static inline void gemm_gptq_sym_int4_packed_avxvnni256(int m, int n, int k,
                                                        GemmKernelAVXVNNI256PackedGPTQInt4::BufferA& a,
                                                        GemmKernelAVXVNNI256PackedGPTQInt4::BufferB& b,
                                                        GemmKernelAVXVNNI256PackedGPTQInt4::BufferC& c, int ith,
                                                        int nth) {
  auto [n_start, n_end] = split_range_jb(n, ith, nth);
  if (m <= 0 || n_start >= n_end) return;
  const int num_groups = b.num_groups;
  const int group_size = b.group_size;
  const int lanes_per_group = group_size / 32;
  const int words_per_group = group_size / 8;

  if (m == 1) {
    const int32_t* qwr[IKJ_N8_NR];
    const float* scr[IKJ_N8_NR];
    const float* c2r[IKJ_N8_NR];
    for (int jb = n_start / IKJ_N8_NR; jb < n_end / IKJ_N8_NR; ++jb) {
      const int j_blk = jb * IKJ_N8_NR;
      for (int j = 0; j < IKJ_N8_NR; ++j) {
        qwr[j] = b.qweight + (int64_t)(j_blk + j) * b.k_packed;
        scr[j] = b.scales + (int64_t)(j_blk + j) * num_groups;
        c2r[j] = b.c2 + (int64_t)(j_blk + j) * num_groups;
      }
      uk_m1_fused(num_groups, lanes_per_group, words_per_group, qwr, scr, c2r, a.data, a.scales, c.data + j_blk);
    }
    return;
  }

  // Group-tiled L1d staging (8 rows x <= 2048 B = 16 KiB on stack, zero heap
  // allocation even when k > 2048).
  const int g_tile = std::max(1, std::min(16, std::min(num_groups, MAX_TMP_ROW / group_size)));
  const size_t tmp_stride = (size_t)g_tile * group_size;
  alignas(64) uint8_t w_tmp[IKJ_N8_NR * MAX_TMP_ROW];
  alignas(32) float sc_buf[16][IKJ_N8_NR];
  alignas(32) float c2_buf[16][IKJ_N8_NR];
  const int32_t* qwr[IKJ_N8_NR];
  const float* scr[IKJ_N8_NR];
  const float* c2r[IKJ_N8_NR];

  for (int jb = n_start / IKJ_N8_NR; jb < n_end / IKJ_N8_NR; ++jb) {
    const int j_blk = jb * IKJ_N8_NR;
    for (int j = 0; j < IKJ_N8_NR; ++j) {
      qwr[j] = b.qweight + (int64_t)(j_blk + j) * b.k_packed;
      scr[j] = b.scales + (int64_t)(j_blk + j) * num_groups;
      c2r[j] = b.c2 + (int64_t)(j_blk + j) * num_groups;
    }
    for (int gt = 0; gt < num_groups; gt += g_tile) {
      const int gcnt = std::min(g_tile, num_groups - gt);
      unpack_8rows_tile(qwr, scr, c2r, gt, gcnt, words_per_group, lanes_per_group, group_size, w_tmp, tmp_stride,
                        sc_buf, c2_buf);
      for (int mi = 0; mi < m; ++mi) {
        uk_1x8_packed(gt, gcnt, group_size, lanes_per_group, w_tmp, tmp_stride, a.data + (size_t)mi * k,
                      a.scales + (size_t)mi * num_groups, sc_buf, c2_buf, c.data + (size_t)mi * n + j_blk, gt == 0);
      }
    }
  }
}

}  // namespace avxvnni_packed

template <class T = avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4>
class AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP : public AVX2_MOE_BASE<T, AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP<T>> {
  using Base = AVX2_MOE_BASE<T, AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP<T>>;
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

  AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP() = default;
  AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0) : Base(config, tp_part_idx_) {}

  void derived_init() {
#if defined(__GNUC__) || defined(__clang__)
    if (!__builtin_cpu_supports("avxvnni")) {
      throw std::runtime_error("AVX-VNNI-256 packed GPTQ_INT4 backend requires CPU support for avx_vnni");
    }
#endif
    const auto& qc = config_.quant_config;
    if (qc.group_size == 0 || (qc.group_size % 32) != 0) {
      throw std::runtime_error("AVX-VNNI-256 packed GPTQ_INT4 requires group_size to be a positive multiple of 32");
    }
    if (qc.group_size > avxvnni_packed::MAX_SUPPORTED_GROUP_SIZE) {
      throw std::runtime_error("AVX-VNNI-256 packed GPTQ_INT4 requires group_size <= 2048");
    }
    // No hidden_size / intermediate_size limit: the kernel's staging buffers
    // scale with k (L1-resident stack up to 2048, heap beyond — see the core
    // GEMM).
    printf("Created AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP %d at numa %d (group_size=%d, packed int4 resident)\n",
           tp_part_idx, numa_node_of_cpu(sched_getcpu()), qc.group_size);
  }

  ~AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP() = default;

  size_t buffer_a_required_size_impl(size_t m, size_t k) const {
    return T::BufferA::required_size(m, k, config_.quant_config.group_size);
  }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    return T::BufferB::required_size(n, k, config_.quant_config.group_size);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return T::BufferC::required_size(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename T::BufferA>(m, k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferB> make_buffer_b_impl(size_t n, size_t k, void* data) const {
    return std::make_shared<typename T::BufferB>(n, k, config_.quant_config.group_size, data);
  }
  std::shared_ptr<typename T::BufferC> make_buffer_c_impl(size_t m, size_t n, void* data) const {
    return std::make_shared<typename T::BufferC>(m, n, data);
  }

  void do_gate_up_gemm(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    int m = m_local_num_[expert_idx];
    auto& ba = gate_up_ba_[expert_idx];
    auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
    auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];
    avxvnni_packed::gemm_gptq_sym_int4_packed_avxvnni256(m, config_.intermediate_size, config_.hidden_size, *ba, *bb,
                                                         *bc, ith, nth);
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    int m = m_local_num_[expert_idx];
    avxvnni_packed::gemm_gptq_sym_int4_packed_avxvnni256(m, config_.hidden_size, config_.intermediate_size,
                                                         *down_ba_[expert_idx], *down_bb_[expert_idx],
                                                         *down_bc_[expert_idx], ith, nth);
  }

  void load_weights() {
    int group_size = config_.quant_config.group_size;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config_.physical_to_logical_map;
    auto pool = config_.pool->get_subpool(tp_part_idx);

    if (config_.gate_scale == nullptr) {
      throw std::runtime_error("GPTQ INT4 MOE requires scale pointers.");
    }

    int gate_up_k = config_.hidden_size;
    int gate_up_n = config_.intermediate_size;
    size_t qw_elems = (size_t)(gate_up_k / 8) * gate_up_n;
    size_t sc_elems = (size_t)(gate_up_k / group_size) * gate_up_n;

    int nth = T::recommended_nth(gate_up_n);
    pool->do_work_stealing_job(
        nth * config_.expert_num, nullptr,
        [this, nth, physical_to_logical_map, qw_elems, sc_elems](int task_id) {
          uint64_t expert_idx = task_id / nth;
          uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
          int ith = task_id % nth;

          gate_bb_[expert_idx]->from_mat((uint32_t*)config_.gate_proj + logical * qw_elems,
                                         (float*)config_.gate_scale + logical * sc_elems, ith, nth);

          up_bb_[expert_idx]->from_mat((uint32_t*)config_.up_proj + logical * qw_elems,
                                       (float*)config_.up_scale + logical * sc_elems, ith, nth);
        },
        nullptr);

    int down_k = config_.intermediate_size;
    int down_n = config_.hidden_size;
    size_t down_qw_elems = (size_t)(down_k / 8) * down_n;
    size_t down_sc_elems = (size_t)(down_k / group_size) * down_n;

    nth = T::recommended_nth(down_n);
    pool->do_work_stealing_job(
        nth * config_.expert_num, nullptr,
        [this, nth, physical_to_logical_map, down_qw_elems, down_sc_elems](int task_id) {
          uint64_t expert_idx = task_id / nth;
          uint64_t logical = expert_map(physical_to_logical_map, expert_idx);
          int ith = task_id % nth;

          down_bb_[expert_idx]->from_mat((uint32_t*)config_.down_proj + logical * down_qw_elems,
                                         (float*)config_.down_scale + logical * down_sc_elems, ith, nth);
        },
        nullptr);
  }

  void write_weights_to_buffer(int gpu_tp_count, [[maybe_unused]] int cpu_tp_count, int expert_id,
                               const GeneralMOEConfig& full_config, const std::vector<uintptr_t>& w13_weight_ptrs,
                               [[maybe_unused]] const std::vector<uintptr_t>& w13_scale_ptrs,
                               const std::vector<uintptr_t>& w2_weight_ptrs,
                               [[maybe_unused]] const std::vector<uintptr_t>& w2_scale_ptrs) const {
    (void)gpu_tp_count;
    (void)expert_id;
    (void)full_config;
    (void)w13_weight_ptrs;
    (void)w2_weight_ptrs;
    throw std::runtime_error("AVX-VNNI-256 packed GPTQ INT4 write_weights_to_buffer not yet implemented");
  }
};

template <typename K>
class TP_MOE<AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP<K>>
    : public TP_MOE<AVX2_MOE_BASE<K, AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP<K>>> {
 public:
  using Base = TP_MOE<AVX2_MOE_BASE<K, AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP<K>>>;
  using Base::Base;

#ifdef USE_INTEL_NPU
  void enable_hot_npu_prefill() {
    if (this->weights_loaded || this->tp_count != 1)
      throw std::invalid_argument("VNNI NPU prefill must be enabled before loading weights with one NUMA pool");
    npu_prefill_ = std::make_unique<kt::intel_npu::Prefill>(this->config, kt::intel_npu::Profile::Vnni);
  }

  using Base::forward;
  void forward(int rows, int topk, const int64_t* ids, const float* weights, const void* input, void* output,
               bool incremental = false) override {
    if (npu_prefill_ && this->weights_loaded && !incremental && rows > 1 && topk == kt::intel_npu::Prefill::topk) {
      auto local_forward = [&](const int64_t* routes) {
        std::exception_ptr error;
        this->config.pool->dispense_backend()->do_numa_job([&](int part) {
          try {
            this->tps[part]->forward(rows, topk, routes, weights, input, this->local_output_numa[part]);
          } catch (...) {
            error = std::current_exception();
          }
        });
        if (error) std::rethrow_exception(error);
      };
      auto parallel = [&](int count, const std::function<void(int)>& fn) {
        this->config.pool->dispense_backend()->do_numa_job(
            [&](int part) { this->config.pool->get_subpool(part)->do_work_stealing_job(count, nullptr, fn, nullptr); });
      };
      if (npu_prefill_->run(ids, weights, static_cast<const uint16_t*>(input), this->local_output_numa[0],
                            static_cast<uint16_t*>(output), this->config.gpu_experts_mask, local_forward, rows,
                            parallel))
        return;
    }
    Base::forward(rows, topk, ids, weights, input, output, incremental);
  }

  // CPUInfer invokes this binding directly, including CUDA-stream tasks.
  void forward_binding(intptr_t rows, int topk, intptr_t ids, intptr_t weights, intptr_t input, intptr_t output,
                       bool incremental) {
    if (!rows) throw std::invalid_argument("VNNI qlen pointer is null");
    forward(*reinterpret_cast<const int*>(rows), topk, reinterpret_cast<const int64_t*>(ids),
            reinterpret_cast<const float*>(weights), reinterpret_cast<const void*>(input),
            reinterpret_cast<void*>(output), incremental);
  }
#endif

  void load_weights() override {
    auto& config = this->config;
    auto& tps = this->tps;
    auto& tp_count = this->tp_count;
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;

    const int group_size = config.quant_config.group_size;
    if (group_size == 0) {
      throw std::runtime_error("GPTQ INT4 requires group_size > 0");
    }

    if (config.gate_projs.empty() && config.gate_proj == nullptr) {
      throw std::runtime_error("no weight source");
    }
    const bool use_per_expert_ptrs = !config.gate_projs.empty();

    const int full_intermediate = config.intermediate_size;
    const int full_hidden = config.hidden_size;

    const int gate_up_k_packed = full_hidden / 8;
    const int gate_up_num_groups = full_hidden / group_size;
    const size_t full_gate_up_qw_elems = (size_t)gate_up_k_packed * full_intermediate;
    const size_t full_gate_up_sc_elems = (size_t)gate_up_num_groups * full_intermediate;

    const int down_k_packed = full_intermediate / 8;
    const int down_num_groups = full_intermediate / group_size;
    const size_t full_down_qw_elems = (size_t)down_k_packed * full_hidden;
    const size_t full_down_sc_elems = (size_t)down_num_groups * full_hidden;

    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = tps[i]->config_;
      const int tp_intermediate = tpc.intermediate_size;

      const size_t tp_gate_up_qw_elems = (size_t)gate_up_k_packed * tp_intermediate;
      const size_t tp_gate_up_sc_elems = (size_t)gate_up_num_groups * tp_intermediate;

      tpc.gate_proj = new uint32_t[tpc.expert_num * tp_gate_up_qw_elems];
      tpc.up_proj = new uint32_t[tpc.expert_num * tp_gate_up_qw_elems];
      tpc.gate_scale = new float[tpc.expert_num * tp_gate_up_sc_elems];
      tpc.up_scale = new float[tpc.expert_num * tp_gate_up_sc_elems];

      const int tp_down_k_packed = tp_intermediate / 8;
      const int tp_down_num_groups = tp_intermediate / group_size;
      const size_t tp_down_qw_elems = (size_t)tp_down_k_packed * full_hidden;
      const size_t tp_down_sc_elems = (size_t)tp_down_num_groups * full_hidden;

      tpc.down_proj = new uint32_t[tpc.expert_num * tp_down_qw_elems];
      tpc.down_scale = new float[tpc.expert_num * tp_down_sc_elems];

      const int gate_up_n_offset = i * tp_intermediate;
      const int down_k_offset_packed = i * tp_down_k_packed;
      const int down_group_offset = i * tp_down_num_groups;

      pool->get_subpool(i)->do_work_stealing_job(
          tpc.expert_num, nullptr,
          [&](int expert_id_) {
            const size_t expert_id = expert_map(physical_to_logical_map, expert_id_);

            const uint32_t* gate_qw_src;
            const uint32_t* up_qw_src;
            const uint32_t* down_qw_src;
            const float* gate_sc_src;
            const float* up_sc_src;
            const float* down_sc_src;

            if (use_per_expert_ptrs) {
              gate_qw_src = (const uint32_t*)config.gate_projs[0][expert_id];
              up_qw_src = (const uint32_t*)config.up_projs[0][expert_id];
              down_qw_src = (const uint32_t*)config.down_projs[0][expert_id];
              gate_sc_src = (const float*)config.gate_scales[0][expert_id];
              up_sc_src = (const float*)config.up_scales[0][expert_id];
              down_sc_src = (const float*)config.down_scales[0][expert_id];
            } else {
              gate_qw_src = (const uint32_t*)config.gate_proj + expert_id * full_gate_up_qw_elems;
              up_qw_src = (const uint32_t*)config.up_proj + expert_id * full_gate_up_qw_elems;
              down_qw_src = (const uint32_t*)config.down_proj + expert_id * full_down_qw_elems;
              gate_sc_src = (const float*)config.gate_scale + expert_id * full_gate_up_sc_elems;
              up_sc_src = (const float*)config.up_scale + expert_id * full_gate_up_sc_elems;
              down_sc_src = (const float*)config.down_scale + expert_id * full_down_sc_elems;
            }

            uint32_t* gate_qw_dst = (uint32_t*)tpc.gate_proj + expert_id * tp_gate_up_qw_elems;
            uint32_t* up_qw_dst = (uint32_t*)tpc.up_proj + expert_id * tp_gate_up_qw_elems;
            float* gate_sc_dst = (float*)tpc.gate_scale + expert_id * tp_gate_up_sc_elems;
            float* up_sc_dst = (float*)tpc.up_scale + expert_id * tp_gate_up_sc_elems;

            for (int kr = 0; kr < gate_up_k_packed; ++kr) {
              std::memcpy(gate_qw_dst + kr * tp_intermediate, gate_qw_src + kr * full_intermediate + gate_up_n_offset,
                          (size_t)tp_intermediate * sizeof(uint32_t));
              std::memcpy(up_qw_dst + kr * tp_intermediate, up_qw_src + kr * full_intermediate + gate_up_n_offset,
                          (size_t)tp_intermediate * sizeof(uint32_t));
            }

            for (int g = 0; g < gate_up_num_groups; ++g) {
              std::memcpy(gate_sc_dst + g * tp_intermediate, gate_sc_src + g * full_intermediate + gate_up_n_offset,
                          (size_t)tp_intermediate * sizeof(float));
              std::memcpy(up_sc_dst + g * tp_intermediate, up_sc_src + g * full_intermediate + gate_up_n_offset,
                          (size_t)tp_intermediate * sizeof(float));
            }

            uint32_t* down_qw_dst = (uint32_t*)tpc.down_proj + expert_id * tp_down_qw_elems;
            for (int kr = 0; kr < tp_down_k_packed; ++kr) {
              std::memcpy(down_qw_dst + kr * full_hidden, down_qw_src + (down_k_offset_packed + kr) * full_hidden,
                          (size_t)full_hidden * sizeof(uint32_t));
            }

            float* down_sc_dst = (float*)tpc.down_scale + expert_id * tp_down_sc_elems;
            for (int g = 0; g < tp_down_num_groups; ++g) {
              std::memcpy(down_sc_dst + g * full_hidden, down_sc_src + (down_group_offset + g) * full_hidden,
                          (size_t)full_hidden * sizeof(float));
            }
          },
          nullptr);
    });

    pool->dispense_backend()->do_numa_job([&, this](int i) { tps[i]->load_weights(); });

    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = tps[i]->config_;
      delete[] (uint32_t*)tpc.gate_proj;
      delete[] (uint32_t*)tpc.up_proj;
      delete[] (uint32_t*)tpc.down_proj;
      delete[] (float*)tpc.gate_scale;
      delete[] (float*)tpc.up_scale;
      delete[] (float*)tpc.down_scale;
    });

#ifdef USE_INTEL_NPU
    if (npu_prefill_) {
      npu_prefill_->load_weights(config, [&](int expert) {
        const AVX2_MOE_BASE<K, AVXVNNI256_GPTQ_INT4_PACKED_MOE_TP<K>>& tp = *tps[0];
        auto view = [expert](const auto& buffers) {
          const auto& b = *buffers.at(expert);
          return kt::intel_npu::PackedProjection{b.qweight, b.scales};
        };
        return kt::intel_npu::PackedExpert{view(tp.gate_bb_), view(tp.up_bb_), view(tp.down_bb_)};
      });
    }
#endif
    this->weights_loaded = true;
  }

  void write_weight_scale_to_buffer(int gpu_tp_count, int expert_id, const std::vector<uintptr_t>& w13_weight_ptrs,
                                    const std::vector<uintptr_t>& w13_scale_ptrs,
                                    const std::vector<uintptr_t>& w2_weight_ptrs,
                                    const std::vector<uintptr_t>& w2_scale_ptrs) {
    (void)gpu_tp_count;
    (void)expert_id;
    (void)w13_weight_ptrs;
    (void)w13_scale_ptrs;
    (void)w2_weight_ptrs;
    (void)w2_scale_ptrs;
    throw std::runtime_error("AVX-VNNI-256 packed GPTQ INT4 write_weight_scale_to_buffer not yet implemented");
  }

 private:
#ifdef USE_INTEL_NPU
  std::unique_ptr<kt::intel_npu::Prefill> npu_prefill_;
#endif
};

#undef KT_AVXVNNI256_PACKED_TARGET

#endif  // CPUINFER_OPERATOR_AVX2_GPTQ_INT4_AVXVNNI_PACKED_MOE_H
