#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "amx_config.hpp"

#if defined(__AVX512BF16__)
namespace rawint4 {

// Pair order matches gate/up AVX dot accumulation: g0,g1,u0,u1,...
inline void pack_gate_up_coeff(const float* gate, const float* up, uint16_t* out, size_t size) {
  const __m512i order = _mm512_setr_epi32(0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
  size_t i = 0;
  for (; i + 32 <= size; i += 32) {
    const __m512bh v0 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(up + i), _mm512_loadu_ps(gate + i));
    const __m512bh v1 = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(up + i + 16), _mm512_loadu_ps(gate + i + 16));
    _mm512_storeu_si512(out + 2 * i, _mm512_permutexvar_epi32(order, (__m512i)v0));
    _mm512_storeu_si512(out + 2 * i + 32, _mm512_permutexvar_epi32(order, (__m512i)v1));
  }
  if (i + 16 <= size) {
    const __m512bh values = _mm512_cvtne2ps_pbh(_mm512_loadu_ps(up + i), _mm512_loadu_ps(gate + i));
    _mm512_storeu_si512(out + 2 * i, _mm512_permutexvar_epi32(order, (__m512i)values));
    i += 16;
  }
  if (i < size) {
    const size_t rem = size - i;
    const size_t even_rem = rem & ~size_t(1);
    if (even_rem > 0) {
      const __mmask16 mask = static_cast<__mmask16>((1u << even_rem) - 1u);
      const __m512i g16 = _mm512_castsi256_si512(
          reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(mask, gate + i))));
      const __m512i u16 = _mm512_castsi256_si512(
          reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_maskz_loadu_ps(mask, up + i))));
      const __m512i perm = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
      const __m512i interleaved = _mm512_permutex2var_epi32(g16, perm, u16);
      _mm512_mask_storeu_epi32(out + 2 * i, mask, interleaved);
      i += even_rem;
    }
    if (i < size) {
      const auto to_bf16 = [](float v) -> uint16_t {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        bits += 0x7fffu + ((bits >> 16) & 1u);
        return static_cast<uint16_t>(bits >> 16);
      };
      out[2 * i] = to_bf16(gate[i]);
      out[2 * i + 1] = to_bf16(up[i]);
    }
  }
}

inline bool use_amx() {
#if defined(__AMX_BF16__)
  static const bool requested = [] {
    const char* value = std::getenv("KT_K2_SFT_BWD_AMX");
    return value == nullptr || value[0] != '0';
  }();
  static thread_local const bool available = requested && __builtin_cpu_supports("amx-bf16") && amx::enable_amx();
  return available;
#else
  return false;
#endif
}

inline void store_result(float* output, const float* value, int width, bool accumulate) {
  int col = 0;
  for (; col + 16 <= width; col += 16) {
    __m512 result = _mm512_loadu_ps(value + col);
    if (accumulate) result = _mm512_add_ps(_mm512_loadu_ps(output + col), result);
    _mm512_storeu_ps(output + col, result);
  }
  if (col < width) {
    const __mmask16 mask = static_cast<__mmask16>((1u << (width - col)) - 1u);
    __m512 result = _mm512_maskz_loadu_ps(mask, value + col);
    if (accumulate) result = _mm512_add_ps(_mm512_maskz_loadu_ps(mask, output + col), result);
    _mm512_mask_storeu_ps(output + col, mask, result);
  }
}

inline void store_result_64(float* output, const float* value, bool accumulate) {
  const __m512 v0 = _mm512_loadu_ps(value);
  const __m512 v1 = _mm512_loadu_ps(value + 16);
  const __m512 v2 = _mm512_loadu_ps(value + 32);
  const __m512 v3 = _mm512_loadu_ps(value + 48);
  if (accumulate) {
    _mm512_storeu_ps(output, _mm512_add_ps(_mm512_loadu_ps(output), v0));
    _mm512_storeu_ps(output + 16, _mm512_add_ps(_mm512_loadu_ps(output + 16), v1));
    _mm512_storeu_ps(output + 32, _mm512_add_ps(_mm512_loadu_ps(output + 32), v2));
    _mm512_storeu_ps(output + 48, _mm512_add_ps(_mm512_loadu_ps(output + 48), v3));
  } else {
    _mm512_storeu_ps(output, v0);
    _mm512_storeu_ps(output + 16, v1);
    _mm512_storeu_ps(output + 32, v2);
    _mm512_storeu_ps(output + 48, v3);
  }
}

template <int ROWS>
inline void store_vec_block(float* output, int n, int begin, int col, int rem, int mb, const int* row_to_token,
                            const __m512* lo, const __m512* hi) {
  if (rem == 32) {
    if (row_to_token == nullptr) {
#pragma GCC unroll 8
      for (int r = 0; r < ROWS; ++r) {
        float* dst = output + size_t(mb + r) * n + begin + col;
        _mm512_storeu_ps(dst, lo[r]);
        _mm512_storeu_ps(dst + 16, hi[r]);
      }
    } else {
#pragma GCC unroll 8
      for (int r = 0; r < ROWS; ++r) {
        float* dst = output + size_t(row_to_token[mb + r]) * n + begin + col;
        _mm512_storeu_ps(dst, _mm512_add_ps(_mm512_loadu_ps(dst), lo[r]));
        _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_loadu_ps(dst + 16), hi[r]));
      }
    }
    return;
  }
  const __mmask16 mask_lo = rem >= 16 ? static_cast<__mmask16>(0xffffu)
                                      : static_cast<__mmask16>((1u << rem) - 1u);
  const __mmask16 mask_hi = rem > 16 ? static_cast<__mmask16>((1u << (rem - 16)) - 1u) : static_cast<__mmask16>(0);
#pragma GCC unroll 8
  for (int r = 0; r < ROWS; ++r) {
    const int dst_row = row_to_token == nullptr ? mb + r : row_to_token[mb + r];
    float* dst = output + size_t(dst_row) * n + begin + col;
    __m512 vlo = lo[r];
    if (row_to_token != nullptr) vlo = _mm512_add_ps(_mm512_maskz_loadu_ps(mask_lo, dst), vlo);
    _mm512_mask_storeu_ps(dst, mask_lo, vlo);
    if (rem > 16) {
      __m512 vhi = hi[r];
      if (row_to_token != nullptr) vhi = _mm512_add_ps(_mm512_maskz_loadu_ps(mask_hi, dst + 16), vhi);
      _mm512_mask_storeu_ps(dst + 16, mask_hi, vhi);
    }
  }
}

template <int ROWS, bool FromPanel, class Decode>
inline void vector_matmul_rows(const uint16_t* input, const uint16_t* panel, int panel_stride, int k, int n,
                               int begin, int col, int rem, int mb, const int* row_to_token, float* output,
                               Decode&& decode) {
  __m512 lo[ROWS], hi[ROWS];
#pragma GCC unroll 8
  for (int r = 0; r < ROWS; ++r) {
    lo[r] = _mm512_setzero_ps();
    hi[r] = _mm512_setzero_ps();
  }
  const uint16_t* in_ptr[ROWS];
#pragma GCC unroll 8
  for (int r = 0; r < ROWS; ++r) {
    in_ptr[r] = input + size_t(mb + r) * k;
  }
  const size_t stride_u16 = static_cast<size_t>(panel_stride);
  int kk = 0;
  if constexpr (FromPanel) {
    __m512 lo_b[ROWS <= 4 ? ROWS : 1], hi_b[ROWS <= 4 ? ROWS : 1];
    if constexpr (ROWS <= 4) {
#pragma GCC unroll 4
      for (int r = 0; r < ROWS; ++r) {
        lo_b[r] = _mm512_setzero_ps();
        hi_b[r] = _mm512_setzero_ps();
      }
    }
    const uint16_t* p_ptr = panel + size_t(col) * 2;
    if (rem == 32) {
      for (; kk + 4 <= k; kk += 4) {
        const uint16_t* src0 = p_ptr + size_t(kk / 2) * stride_u16;
        const uint16_t* src1 = src0 + stride_u16;
        const __m512bh wl0 = (__m512bh)_mm512_loadu_si512(src0);
        const __m512bh wh0 = (__m512bh)_mm512_loadu_si512(src0 + 32);
        const __m512bh wl1 = (__m512bh)_mm512_loadu_si512(src1);
        const __m512bh wh1 = (__m512bh)_mm512_loadu_si512(src1 + 32);
#pragma GCC unroll 8
        for (int r = 0; r < ROWS; ++r) {
          uint32_t pair0, pair1;
          std::memcpy(&pair0, in_ptr[r] + kk, sizeof(pair0));
          std::memcpy(&pair1, in_ptr[r] + kk + 2, sizeof(pair1));
          const __m512bh c0 = (__m512bh)_mm512_set1_epi32(static_cast<int>(pair0));
          const __m512bh c1 = (__m512bh)_mm512_set1_epi32(static_cast<int>(pair1));
          lo[r] = _mm512_dpbf16_ps(lo[r], c0, wl0);
          hi[r] = _mm512_dpbf16_ps(hi[r], c0, wh0);
          if constexpr (ROWS <= 4) {
            lo_b[r] = _mm512_dpbf16_ps(lo_b[r], c1, wl1);
            hi_b[r] = _mm512_dpbf16_ps(hi_b[r], c1, wh1);
          } else {
            lo[r] = _mm512_dpbf16_ps(lo[r], c1, wl1);
            hi[r] = _mm512_dpbf16_ps(hi[r], c1, wh1);
          }
        }
      }
      if (kk < k) {
        const uint16_t* src0 = p_ptr + size_t(kk / 2) * stride_u16;
        const __m512bh wl0 = (__m512bh)_mm512_loadu_si512(src0);
        const __m512bh wh0 = (__m512bh)_mm512_loadu_si512(src0 + 32);
#pragma GCC unroll 8
        for (int r = 0; r < ROWS; ++r) {
          uint32_t pair0;
          std::memcpy(&pair0, in_ptr[r] + kk, sizeof(pair0));
          const __m512bh c0 = (__m512bh)_mm512_set1_epi32(static_cast<int>(pair0));
          lo[r] = _mm512_dpbf16_ps(lo[r], c0, wl0);
          hi[r] = _mm512_dpbf16_ps(hi[r], c0, wh0);
        }
      }
    } else {
      const __mmask16 lo_mask = rem >= 16 ? static_cast<__mmask16>(0xffffu)
                                          : static_cast<__mmask16>((1u << rem) - 1u);
      const __mmask16 hi_mask = rem > 16 ? static_cast<__mmask16>((1u << (rem - 16)) - 1u) : static_cast<__mmask16>(0);
      for (; kk < k; kk += 2) {
        const uint16_t* src0 = p_ptr + size_t(kk / 2) * stride_u16;
        const __m512bh wl0 = (__m512bh)_mm512_maskz_loadu_epi32(lo_mask, src0);
        const __m512bh wh0 = rem > 16 ? (__m512bh)_mm512_maskz_loadu_epi32(hi_mask, src0 + 32)
                                      : (__m512bh)_mm512_setzero_si512();
#pragma GCC unroll 8
        for (int r = 0; r < ROWS; ++r) {
          uint32_t pair0;
          std::memcpy(&pair0, in_ptr[r] + kk, sizeof(pair0));
          const __m512bh c0 = (__m512bh)_mm512_set1_epi32(static_cast<int>(pair0));
          lo[r] = _mm512_dpbf16_ps(lo[r], c0, wl0);
          hi[r] = _mm512_dpbf16_ps(hi[r], c0, wh0);
        }
      }
    }
    if constexpr (ROWS <= 4) {
#pragma GCC unroll 4
      for (int r = 0; r < ROWS; ++r) {
        lo[r] = _mm512_add_ps(lo[r], lo_b[r]);
        hi[r] = _mm512_add_ps(hi[r], hi_b[r]);
      }
    }
  } else {
    for (; kk < k; kk += 2) {
      __m512bh wl0, wh0;
      decode(kk / 2, begin + col, wl0, wh0);
#pragma GCC unroll 8
      for (int r = 0; r < ROWS; ++r) {
        uint32_t pair0;
        std::memcpy(&pair0, in_ptr[r] + kk, sizeof(pair0));
        const __m512bh c0 = (__m512bh)_mm512_set1_epi32(static_cast<int>(pair0));
        lo[r] = _mm512_dpbf16_ps(lo[r], c0, wl0);
        hi[r] = _mm512_dpbf16_ps(hi[r], c0, wh0);
      }
    }
  }
  store_vec_block<ROWS>(output, n, begin, col, rem, mb, row_to_token, lo, hi);
}

template <bool FromPanel, class Decode>
inline void vector_matmul_dispatch(const uint16_t* input, const uint16_t* panel, int panel_stride, int m, int k, int n,
                                   int begin, int width, const int* row_to_token, float* output, Decode&& decode) {
  for (int mb = 0; mb < m; mb += 8) {
    const int count = std::min(8, m - mb);
    for (int col = 0; col < width; col += 32) {
      const int rem = std::min(32, width - col);
      switch (count) {
        case 1:
          vector_matmul_rows<1, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 2:
          vector_matmul_rows<2, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 3:
          vector_matmul_rows<3, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 4:
          vector_matmul_rows<4, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 5:
          vector_matmul_rows<5, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 6:
          vector_matmul_rows<6, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 7:
          vector_matmul_rows<7, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
        case 8:
          vector_matmul_rows<8, FromPanel>(input, panel, panel_stride, k, n, begin, col, rem, mb, row_to_token, output,
                                           decode);
          break;
      }
    }
  }
}

template <class Decode>
inline void vector_matmul(const uint16_t* input, const uint16_t* panel, int m, int k, int n, int begin, int width,
                          const int* row_to_token, float* output, Decode&& decode, int panel_stride = 0) {
  if (m <= 0 || k <= 0 || width <= 0) return;
  const int stride = panel_stride > 0 ? panel_stride : width * 2;
  if (panel != nullptr) {
    vector_matmul_dispatch<true>(input, panel, stride, m, k, n, begin, width, row_to_token, output, decode);
  } else {
    vector_matmul_dispatch<false>(input, nullptr, stride, m, k, n, begin, width, row_to_token, output, decode);
  }
}

#if defined(__AMX_BF16__)
// 8/8-tile 16x64 AMX microkernel (t0..t3 = C, t4 = A, t5..t7 = rotating B0..B3).
inline void tile_matmul_16x64_chunk(const uint16_t* a_base, const uint16_t* b_base, size_t a_stride_bytes,
                                    size_t b_stride_bytes, int k, int count, int n, int out_col,
                                    const int* row_to_token, float* output) {
  alignas(64) float result[16 * 64];
  _tile_zero(0);
  _tile_zero(1);
  _tile_zero(2);
  _tile_zero(3);
  const uint16_t* a_ptr = a_base;
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(b_base);
  const size_t b_k32_bytes = 16 * b_stride_bytes;
  for (int kk = 0; kk < k; kk += 32) {
    _tile_loadd(4, a_ptr, a_stride_bytes);
    _tile_loadd(5, bp, b_stride_bytes);
    _tile_loadd(6, bp + 64, b_stride_bytes);
    _tile_loadd(7, bp + 128, b_stride_bytes);
    _tile_dpbf16ps(0, 4, 5);
    _tile_dpbf16ps(1, 4, 6);
    _tile_loadd(5, bp + 192, b_stride_bytes);
    _tile_dpbf16ps(2, 4, 7);
    _tile_dpbf16ps(3, 4, 5);
    a_ptr += 32;
    bp += b_k32_bytes;
  }

  constexpr size_t kResStride = 64 * sizeof(float);
  _tile_stored(0, result, kResStride);
  _tile_stored(1, result + 16, kResStride);
  _tile_stored(2, result + 32, kResStride);
  _tile_stored(3, result + 48, kResStride);

  if (row_to_token == nullptr) {
    for (int row = 0; row < count; ++row) {
      store_result_64(output + size_t(row) * n + out_col, result + size_t(row) * 64, false);
    }
  } else {
    for (int row = 0; row < count; ++row) {
      store_result_64(output + size_t(row_to_token[row]) * n + out_col, result + size_t(row) * 64, true);
    }
  }
}

// 8/8-tile 32x32 AMX microkernel (t0..t3 = C, t4/t5 = A0/A1, t6/t7 = B0/B1).
inline void tile_matmul_32x32_chunk(const uint16_t* a0_base, const uint16_t* a1_base, const uint16_t* b_base,
                                    size_t a_stride_bytes, size_t b_stride_bytes, int k, int count, int mb, int n,
                                    int out_col, int rem, const int* row_to_token, float* output, float* result) {
  _tile_zero(0);
  _tile_zero(1);
  _tile_zero(2);
  _tile_zero(3);
  const uint16_t* a0 = a0_base;
  const uint16_t* a1 = a1_base;
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(b_base);
  const size_t b_k32_bytes = 16 * b_stride_bytes;
  for (int kk = 0; kk < k; kk += 32) {
    _tile_loadd(4, a0, a_stride_bytes);
    _tile_loadd(5, a1, a_stride_bytes);
    _tile_loadd(6, bp, b_stride_bytes);
    _tile_loadd(7, bp + 64, b_stride_bytes);
    _tile_dpbf16ps(0, 4, 6);
    _tile_dpbf16ps(1, 4, 7);
    _tile_dpbf16ps(2, 5, 6);
    _tile_dpbf16ps(3, 5, 7);
    a0 += 32;
    a1 += 32;
    bp += b_k32_bytes;
  }

  constexpr size_t kResStride = 32 * sizeof(float);
  _tile_stored(0, result, kResStride);
  _tile_stored(1, result + 16, kResStride);
  _tile_stored(2, result + 16 * 32, kResStride);
  _tile_stored(3, result + 16 * 32 + 16, kResStride);

  if (rem == 32 && row_to_token == nullptr) {
    for (int row = 0; row < count; ++row) {
      float* dst = output + size_t(mb + row) * n + out_col;
      const float* src = result + size_t(row) * 32;
      _mm512_storeu_ps(dst, _mm512_loadu_ps(src));
      _mm512_storeu_ps(dst + 16, _mm512_loadu_ps(src + 16));
    }
  } else {
    const bool acc = row_to_token != nullptr;
    for (int row = 0; row < count; ++row) {
      const int dst_row = acc ? row_to_token[mb + row] : mb + row;
      store_result(output + size_t(dst_row) * n + out_col, result + size_t(row) * 32, rem, acc);
    }
  }
}

// 16x32 AMX microkernel for <= 16 rows and <= 32 remaining columns.
inline void tile_matmul_16x32_chunk(const uint16_t* a_base, const uint16_t* b_base, size_t a_stride_bytes,
                                    size_t b_stride_bytes, int k, int count, int mb, int n, int out_col, int rem,
                                    const int* row_to_token, float* output, float* result) {
  _tile_zero(0);
  _tile_zero(1);
  const uint16_t* a0 = a_base;
  const uint8_t* bp = reinterpret_cast<const uint8_t*>(b_base);
  const size_t b_k32_bytes = 16 * b_stride_bytes;
  for (int kk = 0; kk < k; kk += 32) {
    _tile_loadd(4, a0, a_stride_bytes);
    _tile_loadd(6, bp, b_stride_bytes);
    _tile_loadd(7, bp + 64, b_stride_bytes);
    _tile_dpbf16ps(0, 4, 6);
    _tile_dpbf16ps(1, 4, 7);
    a0 += 32;
    bp += b_k32_bytes;
  }

  constexpr size_t kResStride = 32 * sizeof(float);
  _tile_stored(0, result, kResStride);
  _tile_stored(1, result + 16, kResStride);

  const bool acc = row_to_token != nullptr;
  for (int row = 0; row < count; ++row) {
    const int dst_row = acc ? row_to_token[mb + row] : mb + row;
    store_result(output + size_t(dst_row) * n + out_col, result + size_t(row) * 32, rem, acc);
  }
}

inline void tile_matmul(const uint16_t* input, const uint16_t* panel, int m, int k, int n, int begin, int width,
                        const int* row_to_token, float* output, int panel_stride = 0) {
  if (m <= 0 || k < 32 || k % 32 != 0 || width <= 0 || !use_amx()) return;
  const size_t a_stride_bytes = static_cast<size_t>(k) * sizeof(uint16_t);
  const size_t b_stride_bytes = static_cast<size_t>(panel_stride > 0 ? panel_stride : width * 2) * sizeof(uint16_t);

  amx::TileConfig config;
  int configured_rows = 0;
  alignas(64) float result[32 * 32];

  for (int mb = 0; mb < m; mb += 32) {
    const int count = std::min(32, m - mb);
    const int first = std::min(16, count);
    const int second = std::max(0, count - 16);
    if (configured_rows != count) {
      config.set_row_col(6, 16, 64);
      config.set_row_col(7, 16, 64);
      if (second) {
        config.set_row_col(0, 16, 64);
        config.set_row_col(1, 16, 64);
        config.set_row_col(4, 16, 64);
        config.set_row_col(2, second, 64);
        config.set_row_col(3, second, 64);
        config.set_row_col(5, second, 64);
      } else {
        config.set_row_col(0, first, 64);
        config.set_row_col(1, first, 64);
        config.set_row_col(2, first, 64);
        config.set_row_col(3, first, 64);
        config.set_row_col(4, first, 64);
        config.set_row_col(5, 16, 64);
      }
      config.set_config();
      configured_rows = count;
    }

    const uint16_t* a0_base = input + size_t(mb) * k;
    int col = 0;
    if (second == 0) {
      const int* r2t = row_to_token == nullptr ? nullptr : row_to_token + mb;
      float* out_base = row_to_token == nullptr ? output + size_t(mb) * n : output;
      for (; col + 64 <= width; col += 64) {
        tile_matmul_16x64_chunk(a0_base, panel + size_t(col) * 2, a_stride_bytes, b_stride_bytes, k, count, n,
                                begin + col, r2t, out_base);
      }
      for (; col < width; col += 32) {
        const int rem = std::min(32, width - col);
        tile_matmul_16x32_chunk(a0_base, panel + size_t(col) * 2, a_stride_bytes, b_stride_bytes, k, count, mb, n,
                                begin + col, rem, row_to_token, output, result);
      }
    } else {
      const uint16_t* a1_base = input + size_t(mb + 16) * k;
      for (; col < width; col += 32) {
        const int rem = std::min(32, width - col);
        tile_matmul_32x32_chunk(a0_base, a1_base, panel + size_t(col) * 2, a_stride_bytes, b_stride_bytes, k, count,
                                mb, n, begin + col, rem, row_to_token, output, result);
      }
    }
  }
  _tile_release();
}
#endif

struct AlignedPanelBuffer {
  uint16_t* ptr = nullptr;
  size_t capacity = 0;

  ~AlignedPanelBuffer() { std::free(ptr); }

  uint16_t* ensure(size_t elems) {
    if (elems > capacity) {
      std::free(ptr);
      size_t bytes = ((elems * sizeof(uint16_t) + 63u) & ~size_t(63u));
      bytes = bytes == 0 ? 64u : bytes;
      ptr = static_cast<uint16_t*>(std::aligned_alloc(64, bytes));
      capacity = ptr ? (bytes / sizeof(uint16_t)) : 0;
    }
    return ptr;
  }
};

// One bounded BF16 panel per worker, never a persistent dequantized expert copy.
template <class Decode>
inline void backward(const uint16_t* input, int m, int k, int n, int begin, int end, const int* row_to_token,
                     float* output, Decode&& decode) {
  if (m <= 0 || k <= 0 || begin >= end) return;
  const bool tile = m >= 4 && k >= 32 && k % 32 == 0 && use_amx();
  if (!tile && m < 8) {
    vector_matmul(input, nullptr, m, k, n, begin, end - begin, row_to_token, output, decode);
    return;
  }
  constexpr int kPanelColumns = 64;
  constexpr int kPanelPairStride = kPanelColumns * 2;
  thread_local AlignedPanelBuffer panel_buf;
  uint16_t* panel = panel_buf.ensure(static_cast<size_t>(k / 2) * kPanelPairStride);
  for (int col = begin; col < end; col += kPanelColumns) {
    const int width = std::min(kPanelColumns, end - col);
    for (int kk = 0; kk < k; kk += 2) {
      uint16_t* dst = panel + static_cast<size_t>(kk / 2) * kPanelPairStride;
      for (int offset = 0; offset < width; offset += 32) {
        __m512bh lo, hi;
        decode(kk / 2, col + offset, lo, hi);
        _mm512_store_si512(dst + offset * 2, (__m512i)lo);
        _mm512_store_si512(dst + offset * 2 + 32, (__m512i)hi);
      }
    }
#if defined(__AMX_BF16__)
    if (tile) {
      tile_matmul(input, panel, m, k, n, col, width, row_to_token, output, kPanelPairStride);
      continue;
    }
#endif
    vector_matmul(input, panel, m, k, n, col, width, row_to_token, output, decode, kPanelPairStride);
  }
}

}  // namespace rawint4
#endif
