/**
 * @Description  : AVX-VNNI-256 GPTQ-Int4 MoE operator (symmetric quantization)
 * @Author       : Codex
 * @Date         : 2026-04-05
 * @Version      : 1.0.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 *
 * This backend keeps the GPTQ weight layout unchanged:
 *   qweight [K/8, N] int32 + scales [K/group_size, N] fp32
 *
 * To use AVX-VNNI-256 effectively, activations are quantized on the fly to
 * group-wise int8. We then use dpbusd on biased unsigned activations and
 * signed int4 weights unpacked to int8, followed by compensation and rescale.
 **/
#ifndef CPUINFER_OPERATOR_AVX2_GPTQ_INT4_AVXVNNI_MOE_H
#define CPUINFER_OPERATOR_AVX2_GPTQ_INT4_AVXVNNI_MOE_H

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "avx2_bf16_utils.hpp"
#include "moe_base.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define KT_AVXVNNI256_TARGET __attribute__((target("avx2,avxvnni,fma")))
#define KT_AVXVNNI256_INLINE __attribute__((target("avx2,avxvnni,fma"), always_inline))
#else
#define KT_AVXVNNI256_TARGET
#define KT_AVXVNNI256_INLINE
#endif

namespace avxvnni {

static constexpr int MAX_SUPPORTED_GROUP_SIZE = 256;

KT_AVXVNNI256_INLINE
static inline int hsum_epi32_avx2(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i sum = _mm_add_epi32(lo, hi);
  sum = _mm_hadd_epi32(sum, sum);
  sum = _mm_hadd_epi32(sum, sum);
  return _mm_cvtsi128_si32(sum);
}

KT_AVXVNNI256_INLINE
static inline __m128i hsum4_epi32_avx2(__m256i a0, __m256i a1, __m256i a2, __m256i a3) {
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

// Quantize one activation group to biased uint8 for dpbusd.
// Returns the activation scale. A return value of 0 means the group is all zero.
KT_AVXVNNI256_TARGET
static inline float quantize_activation_group_u8(const ggml_bf16_t* src, int group_size, uint8_t* dst) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i zero = _mm256_setzero_si256();
  __m256 vmax = _mm256_setzero_ps();
  for (int i = 0; i < group_size; i += 16) {
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, raw)), abs_mask));
    vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, raw)), abs_mask));
  }
  __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
  m = _mm_max_ps(m, _mm_permute_ps(m, 0x4E));
  m = _mm_max_ps(m, _mm_permute_ps(m, 0xB1));
  const float absmax = _mm_cvtss_f32(m);

  if (absmax <= std::numeric_limits<float>::min()) {
    std::memset(dst, 0x80, (size_t)group_size);
    return 0.0f;
  }

  const float scale = absmax / 127.0f;
  const __m256 inv_v = _mm256_set1_ps(1.0f / scale);
  const __m256i vmin_i32 = _mm256_set1_epi32(-127);
  const __m256i vmax_i32 = _mm256_set1_epi32(127);
  const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i xor80 = _mm256_set1_epi8((char)0x80);
  for (int i = 0; i < group_size; i += 32) {
    auto quant8 = [&](const ggml_bf16_t* p) -> __m256i {
      __m128i r16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
      __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r16), 16));
      __m256i q = _mm256_cvtps_epi32(
          _mm256_round_ps(_mm256_mul_ps(f, inv_v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
      return _mm256_min_epi32(_mm256_max_epi32(q, vmin_i32), vmax_i32);
    };
    __m256i p01 = _mm256_packs_epi32(quant8(src + i), quant8(src + i + 8));
    __m256i p23 = _mm256_packs_epi32(quant8(src + i + 16), quant8(src + i + 24));
    __m256i pk = _mm256_xor_si256(_mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_idx), xor80);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pk);
  }
  return scale;
}

struct GemmKernelAVXVNNI256GPTQInt4 {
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

  static std::pair<int, int> split_range_n(int n, int ith, int nth) { return avx2::split_range(n, ith, nth); }

  struct BufferA {
    ggml_bf16_t* data = nullptr;
    size_t max_m = 0;
    size_t k = 0;

    BufferA() = default;
    BufferA(size_t m, size_t k_, void* ptr) : data((ggml_bf16_t*)ptr), max_m(m), k(k_) {}

    static size_t required_size(size_t m, size_t k) { return m * k * sizeof(ggml_bf16_t); }

    void set_data(void* ptr) { data = (ggml_bf16_t*)ptr; }

    void from_mat(int m, const ggml_bf16_t* src, int ith, int nth) {
      if (ith == 0 && nth == 1) {
        std::memcpy(data, src, (size_t)m * k * sizeof(ggml_bf16_t));
      } else {
        auto [m_start, m_end] = avx2::split_range(m, ith, nth);
        std::memcpy(data + m_start * k, src + m_start * k,
                    (size_t)(m_end - m_start) * k * sizeof(ggml_bf16_t));
      }
    }
  };

  struct BufferB {
    int8_t* qweight_s8 = nullptr;  // [N, K] unpacked signed int8 weights
    float* scales = nullptr;
    int16_t* weight_sums = nullptr;
    int n = 0;
    int k = 0;
    int group_size = 128;
    int num_groups = 0;
    int k_packed = 0;

    BufferB() = default;
    BufferB(size_t n_, size_t k_, int gs, void* ptr) : n((int)n_), k((int)k_), group_size(gs) {
      if (group_size <= 0 || (group_size % 32) != 0) {
        throw std::runtime_error("AVX-VNNI GPTQ INT4 requires group_size to be a positive multiple of 32");
      }
      if (group_size > MAX_SUPPORTED_GROUP_SIZE) {
        throw std::runtime_error("AVX-VNNI GPTQ INT4 requires group_size <= 256");
      }
      if ((k % 8) != 0 || (k % group_size) != 0) {
        throw std::runtime_error("AVX-VNNI GPTQ INT4 requires k to be divisible by both 8 and group_size");
      }
      k_packed = k / 8;
      num_groups = k / group_size;
      qweight_s8 = (int8_t*)ptr;
      scales = (float*)((uint8_t*)ptr + (size_t)k * n * sizeof(int8_t));
      weight_sums = (int16_t*)((uint8_t*)scales + (size_t)num_groups * n * sizeof(float));
    }

    static size_t required_size(size_t n, size_t k, int gs) {
      const size_t num_groups = k / gs;
      return k * n * sizeof(int8_t) + num_groups * n * sizeof(float) + num_groups * n * sizeof(int16_t);
    }

    KT_AVXVNNI256_TARGET
    void from_mat(const uint32_t* src_qweight, const float* src_scales, int ith, int nth) {
      auto [n_start, n_end] = avx2::split_range(n, ith, nth);
      const int n_len = n_end - n_start;
      for (int g = 0; g < num_groups; ++g) {
        std::memcpy(scales + (size_t)g * n + n_start, src_scales + (size_t)g * n + n_start,
                    (size_t)n_len * sizeof(float));
      }

      const int group_packed = group_size / 8;
      const __m128i nib_mask = _mm_set1_epi8(0x0F);
      const __m128i eight = _mm_set1_epi8(8);
      const __m128i zero128 = _mm_setzero_si128();
      for (int ni = n_start; ni < n_end; ++ni) {
        int8_t* dst_col = qweight_s8 + (size_t)ni * k;
        for (int g = 0; g < num_groups; ++g) {
          const uint32_t* group_base = src_qweight + (size_t)g * group_packed * n + ni;
          int8_t* dp = dst_col + (size_t)g * group_size;
          __m128i acc_sad = zero128;
          for (int kr = 0; kr < group_packed; kr += 4, dp += 32) {
            auto unpack8 = [&](uint32_t packed, __m128i& nib_u) -> __m128i {
              __m128i pv = _mm_cvtsi32_si128((int)packed);
              __m128i lo_u = _mm_and_si128(pv, nib_mask);
              __m128i hi_u = _mm_and_si128(_mm_srli_epi16(pv, 4), nib_mask);
              nib_u = _mm_unpacklo_epi8(lo_u, hi_u);
              return _mm_sub_epi8(nib_u, eight);
            };
            __m128i u0, u1, u2, u3;
            __m128i w0 = unpack8(group_base[(kr + 0) * n], u0);
            __m128i w1 = unpack8(group_base[(kr + 1) * n], u1);
            __m128i w2 = unpack8(group_base[(kr + 2) * n], u2);
            __m128i w3 = unpack8(group_base[(kr + 3) * n], u3);
            acc_sad = _mm_add_epi64(acc_sad, _mm_sad_epu8(u0, zero128));
            acc_sad = _mm_add_epi64(acc_sad, _mm_sad_epu8(u1, zero128));
            acc_sad = _mm_add_epi64(acc_sad, _mm_sad_epu8(u2, zero128));
            acc_sad = _mm_add_epi64(acc_sad, _mm_sad_epu8(u3, zero128));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + 0), w0);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + 8), w1);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + 16), w2);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dp + 24), w3);
          }
          weight_sums[(size_t)g * n + ni] = (int16_t)((int)_mm_cvtsi128_si64(acc_sad) - 8 * group_size);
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

KT_AVXVNNI256_TARGET
static void quantize_panel_u8(const ggml_bf16_t* a_base, size_t lda, int m_start, int mr, int g_start, int gcnt,
                              int gs, int panel_stride, uint8_t* a_panel, float* a_sc, int sc_stride) {
  const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
  const __m256i zero = _mm256_setzero_si256();
  const __m256i vmin_i32 = _mm256_set1_epi32(-127);
  const __m256i vmax_i32 = _mm256_set1_epi32(127);
  const __m256i perm_idx = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
  const __m256i xor80 = _mm256_set1_epi8((char)0x80);
  for (int r = 0; r < mr; ++r) {
    const ggml_bf16_t* a_row = a_base + (size_t)(m_start + r) * lda;
    uint8_t* dst_r = a_panel + (size_t)r * panel_stride;
    float* sc_r = a_sc + (size_t)r * sc_stride;
    for (int gi = 0; gi < gcnt; ++gi) {
      const ggml_bf16_t* src = a_row + (size_t)(g_start + gi) * gs;
      uint8_t* dst = dst_r + (size_t)gi * gs;
      __m256 vmax = _mm256_setzero_ps();
      for (int i = 0; i < gs; i += 16) {
        __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_castsi256_ps(_mm256_unpacklo_epi16(zero, raw)), abs_mask));
        vmax = _mm256_max_ps(vmax, _mm256_and_ps(_mm256_castsi256_ps(_mm256_unpackhi_epi16(zero, raw)), abs_mask));
      }
      __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
      m = _mm_max_ps(m, _mm_permute_ps(m, 0x4E));
      m = _mm_max_ps(m, _mm_permute_ps(m, 0xB1));
      const float absmax = _mm_cvtss_f32(m);
      if (absmax <= std::numeric_limits<float>::min()) {
        std::memset(dst, 0x80, (size_t)gs);
        sc_r[gi] = 0.0f;
        continue;
      }
      const float scale = absmax / 127.0f;
      sc_r[gi] = scale;
      const __m256 inv_v = _mm256_set1_ps(1.0f / scale);
      for (int i = 0; i < gs; i += 32) {
        auto quant8 = [&](const ggml_bf16_t* p) -> __m256i {
          __m128i r16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
          __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(r16), 16));
          __m256i q = _mm256_cvtps_epi32(
              _mm256_round_ps(_mm256_mul_ps(f, inv_v), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
          return _mm256_min_epi32(_mm256_max_epi32(q, vmin_i32), vmax_i32);
        };
        __m256i p01 = _mm256_packs_epi32(quant8(src + i), quant8(src + i + 8));
        __m256i p23 = _mm256_packs_epi32(quant8(src + i + 16), quant8(src + i + 24));
        __m256i pk = _mm256_xor_si256(_mm256_permutevar8x32_epi32(_mm256_packs_epi16(p01, p23), perm_idx), xor80);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), pk);
      }
    }
  }
}

KT_AVXVNNI256_TARGET
static void uk_3x4(int g_start, int gcnt, int gs, int n, int k, int ni, const uint8_t* a_panel, size_t panel_stride,
                   const float* a_sc, int sc_stride, const int8_t* qw, const float* scales, const int16_t* wsums,
                   float* c_base, size_t ldc, bool first_chunk) {
  __m128 cv0 = first_chunk ? _mm_setzero_ps() : _mm_loadu_ps(c_base + ni);
  __m128 cv1 = first_chunk ? _mm_setzero_ps() : _mm_loadu_ps(c_base + ldc + ni);
  __m128 cv2 = first_chunk ? _mm_setzero_ps() : _mm_loadu_ps(c_base + 2 * ldc + ni);
  const int8_t* w0 = qw + (size_t)(ni + 0) * k;
  const int8_t* w1 = qw + (size_t)(ni + 1) * k;
  const int8_t* w2 = qw + (size_t)(ni + 2) * k;
  const int8_t* w3 = qw + (size_t)(ni + 3) * k;

  for (int gi = 0; gi < gcnt; ++gi) {
    const int g = g_start + gi;
    const int k_base = g * gs;
    const int p_off = gi * gs;
    const int8_t* wp0 = w0 + k_base;
    const int8_t* wp1 = w1 + k_base;
    const int8_t* wp2 = w2 + k_base;
    const int8_t* wp3 = w3 + k_base;
    __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(),
            a03 = _mm256_setzero_si256();
    __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(),
            a13 = _mm256_setzero_si256();
    __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256(), a22 = _mm256_setzero_si256(),
            a23 = _mm256_setzero_si256();
    const uint8_t* ap0 = a_panel + 0 * panel_stride + p_off;
    const uint8_t* ap1 = a_panel + 1 * panel_stride + p_off;
    const uint8_t* ap2 = a_panel + 2 * panel_stride + p_off;
    for (int kk = 0; kk < gs; kk += 32) {
      const __m256i av0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ap0 + kk));
      const __m256i av1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ap1 + kk));
      const __m256i av2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ap2 + kk));
      __m256i wv;
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp0 + kk));
      a00 = _mm256_dpbusd_avx_epi32(a00, av0, wv);
      a10 = _mm256_dpbusd_avx_epi32(a10, av1, wv);
      a20 = _mm256_dpbusd_avx_epi32(a20, av2, wv);
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp1 + kk));
      a01 = _mm256_dpbusd_avx_epi32(a01, av0, wv);
      a11 = _mm256_dpbusd_avx_epi32(a11, av1, wv);
      a21 = _mm256_dpbusd_avx_epi32(a21, av2, wv);
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp2 + kk));
      a02 = _mm256_dpbusd_avx_epi32(a02, av0, wv);
      a12 = _mm256_dpbusd_avx_epi32(a12, av1, wv);
      a22 = _mm256_dpbusd_avx_epi32(a22, av2, wv);
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp3 + kk));
      a03 = _mm256_dpbusd_avx_epi32(a03, av0, wv);
      a13 = _mm256_dpbusd_avx_epi32(a13, av1, wv);
      a23 = _mm256_dpbusd_avx_epi32(a23, av2, wv);
    }
    const size_t off = (size_t)g * n + ni;
    const __m128i ws = _mm_slli_epi32(_mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wsums + off))), 7);
    const __m128 sc = _mm_loadu_ps(scales + off);
    cv0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32_avx2(a00, a01, a02, a03), ws)),
                       _mm_mul_ps(sc, _mm_set1_ps(a_sc[0 * sc_stride + gi])), cv0);
    cv1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32_avx2(a10, a11, a12, a13), ws)),
                       _mm_mul_ps(sc, _mm_set1_ps(a_sc[1 * sc_stride + gi])), cv1);
    cv2 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32_avx2(a20, a21, a22, a23), ws)),
                       _mm_mul_ps(sc, _mm_set1_ps(a_sc[2 * sc_stride + gi])), cv2);
  }
  _mm_storeu_ps(c_base + ni, cv0);
  _mm_storeu_ps(c_base + ldc + ni, cv1);
  _mm_storeu_ps(c_base + 2 * ldc + ni, cv2);
}

KT_AVXVNNI256_TARGET
static void uk_2x4(int g_start, int gcnt, int gs, int n, int k, int ni, const uint8_t* a_panel, size_t panel_stride,
                   const float* a_sc, int sc_stride, const int8_t* qw, const float* scales, const int16_t* wsums,
                   float* c_base, size_t ldc, bool first_chunk) {
  __m128 cv0 = first_chunk ? _mm_setzero_ps() : _mm_loadu_ps(c_base + ni);
  __m128 cv1 = first_chunk ? _mm_setzero_ps() : _mm_loadu_ps(c_base + ldc + ni);
  const int8_t* w0 = qw + (size_t)(ni + 0) * k;
  const int8_t* w1 = qw + (size_t)(ni + 1) * k;
  const int8_t* w2 = qw + (size_t)(ni + 2) * k;
  const int8_t* w3 = qw + (size_t)(ni + 3) * k;
  for (int gi = 0; gi < gcnt; ++gi) {
    const int g = g_start + gi;
    const int k_base = g * gs;
    const int p_off = gi * gs;
    const int8_t* wp0 = w0 + k_base;
    const int8_t* wp1 = w1 + k_base;
    const int8_t* wp2 = w2 + k_base;
    const int8_t* wp3 = w3 + k_base;
    __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256(), a02 = _mm256_setzero_si256(),
            a03 = _mm256_setzero_si256();
    __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256(), a12 = _mm256_setzero_si256(),
            a13 = _mm256_setzero_si256();
    const uint8_t* ap0 = a_panel + p_off;
    const uint8_t* ap1 = a_panel + panel_stride + p_off;
    for (int kk = 0; kk < gs; kk += 32) {
      const __m256i av0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ap0 + kk));
      const __m256i av1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(ap1 + kk));
      __m256i wv;
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp0 + kk));
      a00 = _mm256_dpbusd_avx_epi32(a00, av0, wv);
      a10 = _mm256_dpbusd_avx_epi32(a10, av1, wv);
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp1 + kk));
      a01 = _mm256_dpbusd_avx_epi32(a01, av0, wv);
      a11 = _mm256_dpbusd_avx_epi32(a11, av1, wv);
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp2 + kk));
      a02 = _mm256_dpbusd_avx_epi32(a02, av0, wv);
      a12 = _mm256_dpbusd_avx_epi32(a12, av1, wv);
      wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp3 + kk));
      a03 = _mm256_dpbusd_avx_epi32(a03, av0, wv);
      a13 = _mm256_dpbusd_avx_epi32(a13, av1, wv);
    }
    const size_t off = (size_t)g * n + ni;
    const __m128i ws = _mm_slli_epi32(_mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(wsums + off))), 7);
    const __m128 sc = _mm_loadu_ps(scales + off);
    cv0 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32_avx2(a00, a01, a02, a03), ws)),
                       _mm_mul_ps(sc, _mm_set1_ps(a_sc[gi])), cv0);
    cv1 = _mm_fmadd_ps(_mm_cvtepi32_ps(_mm_sub_epi32(hsum4_epi32_avx2(a10, a11, a12, a13), ws)),
                       _mm_mul_ps(sc, _mm_set1_ps(a_sc[sc_stride + gi])), cv1);
  }
  _mm_storeu_ps(c_base + ni, cv0);
  _mm_storeu_ps(c_base + ldc + ni, cv1);
}

KT_AVXVNNI256_TARGET
static void uk_1x8(int g_start, int gcnt, int gs, int n, int k, int ni, const uint8_t* a_panel, const float* a_sc,
                   const int8_t* qw, const float* scales, const int16_t* wsums, float* c_dst, bool first_chunk) {
  __m256 cv = first_chunk ? _mm256_setzero_ps() : _mm256_loadu_ps(c_dst);
  const int8_t* w0 = qw + (size_t)(ni + 0) * k;
  const int8_t* w1 = qw + (size_t)(ni + 1) * k;
  const int8_t* w2 = qw + (size_t)(ni + 2) * k;
  const int8_t* w3 = qw + (size_t)(ni + 3) * k;
  const int8_t* w4 = qw + (size_t)(ni + 4) * k;
  const int8_t* w5 = qw + (size_t)(ni + 5) * k;
  const int8_t* w6 = qw + (size_t)(ni + 6) * k;
  const int8_t* w7 = qw + (size_t)(ni + 7) * k;
  for (int gi = 0; gi < gcnt; ++gi) {
    const float asc = a_sc[gi];
    if (asc == 0.0f) continue;
    const int g = g_start + gi;
    const int k_base = g * gs;
    const uint8_t* ap = a_panel + (size_t)gi * gs;
    __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256(), a2 = _mm256_setzero_si256(),
            a3 = _mm256_setzero_si256();
    __m256i a4 = _mm256_setzero_si256(), a5 = _mm256_setzero_si256(), a6 = _mm256_setzero_si256(),
            a7 = _mm256_setzero_si256();
    for (int kk = 0; kk < gs; kk += 32) {
      const __m256i av = _mm256_load_si256(reinterpret_cast<const __m256i*>(ap + kk));
      const int off = k_base + kk;
      a0 = _mm256_dpbusd_avx_epi32(a0, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + off)));
      a1 = _mm256_dpbusd_avx_epi32(a1, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + off)));
      a2 = _mm256_dpbusd_avx_epi32(a2, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + off)));
      a3 = _mm256_dpbusd_avx_epi32(a3, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + off)));
      a4 = _mm256_dpbusd_avx_epi32(a4, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w4 + off)));
      a5 = _mm256_dpbusd_avx_epi32(a5, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w5 + off)));
      a6 = _mm256_dpbusd_avx_epi32(a6, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w6 + off)));
      a7 = _mm256_dpbusd_avx_epi32(a7, av, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w7 + off)));
    }
    const size_t off = (size_t)g * n + ni;
    const __m256i ws = _mm256_slli_epi32(
        _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wsums + off))), 7);
    const __m256 sc = _mm256_loadu_ps(scales + off);
    const __m256i dots = _mm256_set_m128i(hsum4_epi32_avx2(a4, a5, a6, a7), hsum4_epi32_avx2(a0, a1, a2, a3));
    cv = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(dots, ws)), _mm256_mul_ps(sc, _mm256_set1_ps(asc)), cv);
  }
  _mm256_storeu_ps(c_dst, cv);
}

KT_AVXVNNI256_TARGET
static inline void gemm_gptq_sym_int4_avxvnni256(int m, int n, int k, GemmKernelAVXVNNI256GPTQInt4::BufferA& a,
                                                 GemmKernelAVXVNNI256GPTQInt4::BufferB& b,
                                                 GemmKernelAVXVNNI256GPTQInt4::BufferC& c, int ith, int nth) {
  auto [n_start, n_end] = avx2::split_range(n, ith, nth);
  if (m <= 0 || n_start >= n_end) return;
  const int gs = b.group_size;
  const int ng = b.num_groups;
  const int8_t* qw = b.qweight_s8;
  const float* scales = b.scales;
  const int16_t* wsums = b.weight_sums;
  const size_t lda = a.k;
  const size_t ldc = (size_t)n;
  float* c_base = c.data;

  constexpr int N_TILE = 128;
  constexpr int MT = 12;
  const int g_tile = std::max(1, std::min(ng, 1024 / gs));
  const int k_panel = g_tile * gs;
  alignas(64) uint8_t a_panel[MT * 1024];
  alignas(32) float a_sc[MT * 32];

  if (m == 1) {
    for (int gt = 0; gt < ng; gt += g_tile) {
      const int gcnt = std::min(g_tile, ng - gt);
      quantize_panel_u8(a.data, lda, 0, 1, gt, gcnt, gs, k_panel, a_panel, a_sc, g_tile);
      int ni = n_start;
      for (; ni + 8 <= n_end; ni += 8) {
        uk_1x8(gt, gcnt, gs, n, k, ni, a_panel, a_sc, qw, scales, wsums, c_base + ni, gt == 0);
      }
      for (; ni < n_end; ++ni) {
        float sum = (gt == 0) ? 0.0f : c_base[ni];
        const int8_t* w0 = qw + (size_t)ni * k;
        for (int gi = 0; gi < gcnt; ++gi) {
          const float asc = a_sc[gi];
          if (asc == 0.0f) continue;
          const int g = gt + gi;
          __m256i a0 = _mm256_setzero_si256();
          for (int kk = 0; kk < gs; kk += 32) {
            a0 = _mm256_dpbusd_avx_epi32(
                a0, _mm256_load_si256(reinterpret_cast<const __m256i*>(a_panel + (size_t)gi * gs + kk)),
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + (size_t)g * gs + kk)));
          }
          sum += (float)(hsum_epi32_avx2(a0) - 128 * (int)wsums[(size_t)g * n + ni]) * asc *
                 scales[(size_t)g * n + ni];
        }
        c_base[ni] = sum;
      }
    }
    return;
  }

  for (int nb = n_start; nb < n_end; nb += N_TILE) {
    const int ne = std::min(nb + N_TILE, n_end);
    const int n_end4 = nb + ((ne - nb) & ~3);
    const int n_end8 = nb + ((ne - nb) & ~7);
    for (int gt = 0; gt < ng; gt += g_tile) {
      const int gcnt = std::min(g_tile, ng - gt);
      for (int mt = 0; mt < m; mt += MT) {
        const int mr = std::min(MT, m - mt);
        quantize_panel_u8(a.data, lda, mt, mr, gt, gcnt, gs, k_panel, a_panel, a_sc, g_tile);
        int mb_off = 0;
        for (; mb_off + 3 <= mr; mb_off += 3) {
          for (int ni = nb; ni < n_end4; ni += 4) {
            uk_3x4(gt, gcnt, gs, n, k, ni, a_panel + (size_t)mb_off * k_panel, k_panel,
                   a_sc + (size_t)mb_off * g_tile, g_tile, qw, scales, wsums,
                   c_base + (size_t)(mt + mb_off) * ldc, ldc, gt == 0);
          }
        }
        for (; mb_off + 2 <= mr; mb_off += 2) {
          for (int ni = nb; ni < n_end4; ni += 4) {
            uk_2x4(gt, gcnt, gs, n, k, ni, a_panel + (size_t)mb_off * k_panel, k_panel,
                   a_sc + (size_t)mb_off * g_tile, g_tile, qw, scales, wsums,
                   c_base + (size_t)(mt + mb_off) * ldc, ldc, gt == 0);
          }
        }
        int tail_start = n_end4;
        if (mb_off < mr) {
          for (int ni = nb; ni < n_end8; ni += 8) {
            uk_1x8(gt, gcnt, gs, n, k, ni, a_panel + (size_t)mb_off * k_panel, a_sc + (size_t)mb_off * g_tile, qw,
                   scales, wsums, c_base + (size_t)(mt + mb_off) * ldc + ni, gt == 0);
          }
          tail_start = n_end8;
        }
        for (int ni = tail_start; ni < ne; ++ni) {
          const int8_t* w0 = qw + (size_t)ni * k;
          for (int r = 0; r < mr; ++r) {
            float sum = (gt == 0) ? 0.0f : c_base[(size_t)(mt + r) * ldc + ni];
            for (int gi = 0; gi < gcnt; ++gi) {
              const float asc = a_sc[(size_t)r * g_tile + gi];
              if (asc == 0.0f) continue;
              const int g = gt + gi;
              __m256i a0 = _mm256_setzero_si256();
              for (int kk = 0; kk < gs; kk += 32) {
                a0 = _mm256_dpbusd_avx_epi32(
                    a0,
                    _mm256_load_si256(
                        reinterpret_cast<const __m256i*>(a_panel + (size_t)r * k_panel + (size_t)gi * gs + kk)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + (size_t)g * gs + kk)));
              }
              sum += (float)(hsum_epi32_avx2(a0) - 128 * (int)wsums[(size_t)g * n + ni]) * asc *
                     scales[(size_t)g * n + ni];
            }
            c_base[(size_t)(mt + r) * ldc + ni] = sum;
          }
        }
      }
    }
  }
}

}  // namespace avxvnni

template <class T = avxvnni::GemmKernelAVXVNNI256GPTQInt4>
class AVXVNNI256_GPTQ_INT4_MOE_TP : public AVX2_MOE_BASE<T, AVXVNNI256_GPTQ_INT4_MOE_TP<T>> {
  using Base = AVX2_MOE_BASE<T, AVXVNNI256_GPTQ_INT4_MOE_TP<T>>;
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

  AVXVNNI256_GPTQ_INT4_MOE_TP() = default;
  AVXVNNI256_GPTQ_INT4_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0) : Base(config, tp_part_idx_) {}

  void derived_init() {
#if defined(__GNUC__) || defined(__clang__)
    if (!__builtin_cpu_supports("avxvnni")) {
      throw std::runtime_error("AVX-VNNI-256 GPTQ_INT4 backend requires CPU support for avx_vnni");
    }
#endif
    auto& qc = config_.quant_config;
    if (qc.group_size == 0 || (qc.group_size % 32) != 0) {
      throw std::runtime_error("AVX-VNNI-256 GPTQ_INT4 requires group_size to be a positive multiple of 32");
    }
    if (qc.group_size > avxvnni::MAX_SUPPORTED_GROUP_SIZE) {
      throw std::runtime_error("AVX-VNNI-256 GPTQ_INT4 requires group_size <= 256");
    }
    printf("Created AVXVNNI256_GPTQ_INT4_MOE_TP %d at numa %d (group_size=%d)\n", tp_part_idx,
           numa_node_of_cpu(sched_getcpu()), qc.group_size);
  }

  ~AVXVNNI256_GPTQ_INT4_MOE_TP() = default;

  size_t buffer_a_required_size_impl(size_t m, size_t k) const { return T::BufferA::required_size(m, k); }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    return T::BufferB::required_size(n, k, config_.quant_config.group_size);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return T::BufferC::required_size(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename T::BufferA>(m, k, data);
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
    avxvnni::gemm_gptq_sym_int4_avxvnni256(m, config_.intermediate_size, config_.hidden_size, *ba, *bb, *bc, ith, nth);
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int qlen) {
    (void)qlen;
    int m = m_local_num_[expert_idx];
    avxvnni::gemm_gptq_sym_int4_avxvnni256(m, config_.hidden_size, config_.intermediate_size, *down_ba_[expert_idx],
                                          *down_bb_[expert_idx], *down_bc_[expert_idx], ith, nth);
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
    throw std::runtime_error("AVX-VNNI-256 GPTQ INT4 write_weights_to_buffer not yet implemented");
  }
};

template <typename K>
class TP_MOE<AVXVNNI256_GPTQ_INT4_MOE_TP<K>> : public TP_MOE<AVX2_MOE_BASE<K, AVXVNNI256_GPTQ_INT4_MOE_TP<K>>> {
 public:
  using Base = TP_MOE<AVX2_MOE_BASE<K, AVXVNNI256_GPTQ_INT4_MOE_TP<K>>>;
  using Base::Base;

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
    throw std::runtime_error("AVX-VNNI-256 GPTQ INT4 write_weight_scale_to_buffer not yet implemented");
  }
};

#undef KT_AVXVNNI256_TARGET

#endif  // CPUINFER_OPERATOR_AVX2_GPTQ_INT4_AVXVNNI_MOE_H
