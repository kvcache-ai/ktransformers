#ifndef AMX_RAW_BUFFERS_HPP
#define AMX_RAW_BUFFERS_HPP

/**
 * @file amx_raw_buffers.hpp
 * @brief Raw data format buffer management (FP8, BF16, etc.)
 *
 * 本文件实现原精度格式的缓冲区管理，用于 DeepSeek V3.2 等原精度推理。
 *
 * 缓冲区类型：
 * - BufferAFP8Impl: 输入激活缓冲区，支持动态 FP8 量化
 * - BufferBFP8Impl: 权重缓冲区，FP8 格式 + 128x128 块缩放
 * - BufferBFP8BlockImpl: 优化的块量化权重缓冲区
 *
 * 内存布局：
 * - FP8 数据：1 字节/元素
 * - Scale：4 字节/块（BufferB 每 128x128 块一个，BufferA 每 128 行一个）
 */

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#include "amx_config.hpp"
#include "amx_utils.hpp"
#include "llama.cpp/ggml-impl.h"
#include "pack.hpp"
#include "utils.hpp"

namespace amx {

// ============================================================================
// BufferAFP8Impl: FP8 激活缓冲区（支持动态量化）
// ============================================================================
/* 物理布局(按 bf16 元素数)：
 * 逻辑矩阵 A 为 (m, k) 行主序，m pad 到 max_m(=m_block_size，M_STEP 的倍数)。
 * 存储顺序：
 *   k_block(K_BLOCK 列) → m_block(M_STEP 行) → k_step(K_STEP 列) → (M_STEP×K_STEP) 行主序 tile。
 * 因此可视为 5D：
 *   a[k_blocks][m_blocks][k_steps][M_STEP][K_STEP]，
 *   k_blocks = ceil(k / K_BLOCK)，m_blocks = max_m / M_STEP，
 *   k_steps = K_BLOCK / K_STEP（最后一个 k_block 可能更小）。
 * get_submat(m_begin, k_begin) 返回连续的 (M_STEP×K_STEP) tile。
 */
template <typename K>
struct BufferABF16Impl {
  ggml_bf16_t* a;
  int max_m, k;
  static constexpr int M_STEP = K::M_STEP;
  static constexpr int K_STEP = K::K_STEP;
  static constexpr int K_BLOCK = K::K_BLOCK;

  static size_t required_size(int max_m, int k) { return sizeof(ggml_bf16_t) * max_m * k; }

  BufferABF16Impl(int max_m, int k, void* ptr) : max_m(max_m), k(k) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    assert(max_m % M_STEP == 0);
    assert(k % K_STEP == 0);
    a = reinterpret_cast<ggml_bf16_t*>(ptr);
  }

  void set_data(void* new_ptr) { a = reinterpret_cast<ggml_bf16_t*>(new_ptr); }

  void from_mat(int m, ggml_bf16_t* src, int ith, int nth) {
    assert(m <= max_m);
    assert(ith == 0 && nth == 1);
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    for (int m_begin = 0; m_begin < m; m_begin += M_STEP) {
      for (int k_block_begin = 0; k_block_begin < k; k_block_begin += K_BLOCK) {
        int k_block_size = std::min(K_BLOCK, k - k_block_begin);
        for (int k_begin = 0; k_begin < k_block_size; k_begin += K_STEP) {
          for (int i = 0; i < M_STEP && m_begin + i < m; i++) {
            __m512i* s = (__m512i*)(src + (m_begin + i) * k + k_block_begin + k_begin);
            __m512i* d =
                (__m512i*)(a + k_block_begin * m_block_size + m_begin * k_block_size + k_begin * M_STEP + i * K_STEP);
            avx512_copy_32xbf16(s, d);
          }
        }
      }
    }
  }

  ggml_bf16_t* get_submat(int m, int k, int m_begin, int k_begin) {
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int k_block_begin = k_begin / K_BLOCK * K_BLOCK;
    k_begin -= k_block_begin;
    int k_block_size = std::min(K_BLOCK, k - k_block_begin);
    return a + k_block_begin * m_block_size + m_begin * k_block_size + k_begin * M_STEP;
  }
};

// ============================================================================
// BufferB
// ============================================================================

/**
 * @brief BF16 BufferB
 * 物理布局(按 bf16 元素数)：
 * 逻辑矩阵 B 为 (n, k) 行主序（用于 NT GEMM），n 按 N_BLOCK 分块。
 * 存储顺序：
 *   n_block(N_BLOCK 行) → k_block(K_BLOCK 列) → n_step(N_STEP 行) → k_step(K_STEP 列)
 *   → (N_STEP×K_STEP) tile；每个 tile 内部再对两个 16×16 子块做 transpose，
 *   以匹配 AMX BTile 的 VNNI 布局（TILE_K/VNNI_BLK × TILE_N*VNNI_BLK）。
 * 因此可视为 6D：
 *   b[n_blocks][k_blocks][n_steps][k_steps][N_STEP][K_STEP]，
 *   n_blocks = ceil(n / N_BLOCK)，k_blocks = ceil(k / K_BLOCK)，
 *   n_steps = N_BLOCK / N_STEP，k_steps = K_BLOCK / K_STEP（尾块可能更小）。
 * get_submat(n_begin, k_begin) 返回连续的 (N_STEP×K_STEP) tile 起始地址。
 * @tparam K Kernel 类型
 */

template <typename K>
struct BufferBBF16Impl {
  ggml_bf16_t* b;
  int n, k;
  static constexpr bool SCALE = false;
  static constexpr int N_STEP = K::N_STEP;
  static constexpr int K_STEP = K::K_STEP;
  static constexpr int N_BLOCK = K::N_BLOCK;
  static constexpr int K_BLOCK = K::K_BLOCK;
  static constexpr int TILE_N = K::TILE_N;
  static size_t required_size(int n, int k) { return sizeof(ggml_bf16_t) * n * k; }

  BufferBBF16Impl(int n, int k, void* ptr) : n(n), k(k) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    assert(n % N_STEP == 0);
    assert(k % K_STEP == 0);
    b = reinterpret_cast<ggml_bf16_t*>(ptr);
  }
  void set_data(void* new_ptr) { b = reinterpret_cast<ggml_bf16_t*>(new_ptr); }

  void pack_block(ggml_bf16_t* src, int src_stride, int n_block_begin, int n_block_size) {
    for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
      for (int k_block_begin = 0; k_block_begin < k; k_block_begin += K_BLOCK) {
        int k_block_size = std::min(K_BLOCK, k - k_block_begin);
        for (int k_begin = 0; k_begin < k_block_size; k_begin += K_STEP) {
          for (int i = 0; i < N_STEP; i++) {
            __m512i* s = (__m512i*)(src + (n_begin + i) * src_stride + k_block_begin + k_begin);
            __m512i* d = (__m512i*)(b + n_block_begin * k + k_block_begin * n_block_size + n_begin * k_block_size +
                                    k_begin * N_STEP + i * K_STEP);
            avx512_copy_32xbf16(s, d);
          }
          transpose_16x16_32bit((__m512i*)(b + n_block_begin * k + k_block_begin * n_block_size +
                                           n_begin * k_block_size + k_begin * N_STEP));
          transpose_16x16_32bit((__m512i*)(b + n_block_begin * k + k_block_begin * n_block_size +
                                           n_begin * k_block_size + k_begin * N_STEP + TILE_N * K_STEP));
        }
      }
    }
  }

  void from_mat(ggml_bf16_t* src, int ith, int nth) {
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    pack_block(src + n_block_begin * k, k, n_block_begin, n_block_size);
  }

  void from_mat_strided(ggml_bf16_t* src, int src_stride, int ith, int nth) {
    assert(src_stride >= k);
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    if (n_block_size <= 0) return;
    pack_block(src + (size_t)n_block_begin * src_stride, src_stride, n_block_begin, n_block_size);
  }

  void from_mat_transposed(ggml_bf16_t* src, int src_n, int src_k, int ith, int nth) {
    assert(n == src_k && k == src_n);
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    if (n_block_size <= 0) return;

    thread_local std::vector<ggml_bf16_t> strip;
    strip.resize((size_t)n_block_size * k);
    constexpr int TILE = 32;
    for (int c_tile = 0; c_tile < k; c_tile += TILE) {
      int c_end = std::min(c_tile + TILE, k);
      for (int r_tile = 0; r_tile < n_block_size; r_tile += TILE) {
        int r_end = std::min(r_tile + TILE, n_block_size);
        for (int c = c_tile; c < c_end; c++) {
          for (int r = r_tile; r < r_end; r++) {
            strip[(size_t)r * k + c] = src[(size_t)c * src_k + n_block_begin + r];
          }
        }
      }
    }
    pack_block(strip.data(), k, n_block_begin, n_block_size);
  }

  void to_mat(ggml_bf16_t* dst, int ith, int nth) const {
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    if (n_block_size <= 0) return;

    alignas(64) ggml_bf16_t tile_copy[N_STEP * K_STEP];
    for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
      for (int k_block_begin = 0; k_block_begin < k; k_block_begin += K_BLOCK) {
        int k_block_size = std::min(K_BLOCK, k - k_block_begin);
        for (int k_begin = 0; k_begin < k_block_size; k_begin += K_STEP) {
          const ggml_bf16_t* tile_src =
              b + n_block_begin * k + k_block_begin * n_block_size + n_begin * k_block_size + k_begin * N_STEP;
          memcpy(tile_copy, tile_src, sizeof(tile_copy));
          transpose_16x16_32bit((__m512i*)tile_copy);
          transpose_16x16_32bit((__m512i*)(tile_copy + TILE_N * K_STEP));
          for (int i = 0; i < N_STEP; i++) {
            __m512i* s = (__m512i*)(tile_copy + i * K_STEP);
            __m512i* d = (__m512i*)(dst + (size_t)(n_block_begin + n_begin + i) * k + k_block_begin + k_begin);
            avx512_copy_32xbf16(s, d);
          }
        }
      }
    }
  }

  void from_bb_transposed(const BufferBBF16Impl& src, int ith, int nth) {
    assert(n == src.k && k == src.n);
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int dst_n_block_begin = n_start;
    int dst_n_block_size = n_end - dst_n_block_begin;
    if (dst_n_block_size <= 0) return;

    auto tile_ptr = [](ggml_bf16_t* base, int total_n, int total_k, int abs_n, int abs_k) {
      int n_block_begin = abs_n / N_BLOCK * N_BLOCK;
      int n_within = abs_n - n_block_begin;
      int n_block_size = std::min(N_BLOCK, total_n - n_block_begin);
      int k_block_begin = abs_k / K_BLOCK * K_BLOCK;
      int k_within = abs_k - k_block_begin;
      return base + (size_t)n_block_begin * total_k + (size_t)k_block_begin * n_block_size +
             (size_t)n_within * std::min(K_BLOCK, total_k - k_block_begin) + (size_t)k_within * N_STEP;
    };

    alignas(64) ggml_bf16_t src_tile[N_STEP * K_STEP];
    alignas(64) ggml_bf16_t dst_tile[N_STEP * K_STEP];
    for (int dst_n = 0; dst_n < dst_n_block_size; dst_n += N_STEP) {
      for (int dst_k_block = 0; dst_k_block < k; dst_k_block += K_BLOCK) {
        int dst_k_block_size = std::min(K_BLOCK, k - dst_k_block);
        for (int dst_k = 0; dst_k < dst_k_block_size; dst_k += K_STEP) {
          int abs_dst_n = dst_n_block_begin + dst_n;
          int abs_dst_k = dst_k_block + dst_k;
          ggml_bf16_t* src_ptr = tile_ptr(src.b, src.n, src.k, abs_dst_k, abs_dst_n);
          memcpy(src_tile, src_ptr, sizeof(src_tile));
          transpose_16x16_32bit((__m512i*)src_tile);
          transpose_16x16_32bit((__m512i*)(src_tile + TILE_N * K_STEP));

          for (int i = 0; i < N_STEP; i++) {
            for (int j = 0; j < K_STEP; j++) {
              dst_tile[j * K_STEP + i] = src_tile[i * K_STEP + j];
            }
          }
          transpose_16x16_32bit((__m512i*)dst_tile);
          transpose_16x16_32bit((__m512i*)(dst_tile + TILE_N * K_STEP));
          ggml_bf16_t* dst_ptr = tile_ptr(b, n, k, abs_dst_n, abs_dst_k);
          memcpy(dst_ptr, dst_tile, sizeof(dst_tile));
        }
      }
    }
  }
  ggml_bf16_t* get_submat(int n, int k, int n_begin, int k_begin) {
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    n_begin -= n_block_begin;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    int k_block_begin = k_begin / K_BLOCK * K_BLOCK;
    k_begin -= k_block_begin;
    int k_block_size = std::min(K_BLOCK, k - k_block_begin);
    return b + n_block_begin * k + k_block_begin * n_block_size + n_begin * k_block_size + k_begin * N_STEP;
  }
};

/**
 * @brief FP8 权重缓冲区
 *
 * 存储 FP8 格式的权重矩阵，每个 128x128 块有一个缩放因子。
 * 这与 DeepSeek V3.2 的原精度格式匹配。
 *
 * @tparam K Kernel 类型
 */
template <typename K>
struct BufferBFP8Impl {
  uint8_t* b;              // FP8 weight
  float* d;                // scale_inv [n / k_group_size, k / k_group_size]
  int n, k, k_group_size;  // k_group_size = 128 in DeepSeek

  static constexpr int N_STEP = K::N_STEP;
  static constexpr int K_STEP = K::K_STEP;
  static constexpr int N_BLOCK = K::N_BLOCK;
  static constexpr int K_BLOCK = K::K_BLOCK;
  static constexpr bool SCALE = true;

  /**
   * @brief 计算所需内存大小
   */
  static size_t required_size(int n, int k, int k_group_size) {
    int n_blocks_n = (n + k_group_size - 1) / k_group_size;
    int n_blocks_k = (k + k_group_size - 1) / k_group_size;
    const size_t bytes = sizeof(uint8_t) * (size_t)n * k + sizeof(float) * (size_t)n_blocks_n * n_blocks_k;
    return (bytes + 63) / 64 * 64;
  }

  /**
   * @brief 构造函数
   */
  BufferBFP8Impl(int n, int k, int k_group_size, void* ptr) : n(n), k(k), k_group_size(k_group_size) { set_data(ptr); }

  void set_data(void* ptr) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    b = reinterpret_cast<uint8_t*>(ptr);
    d = reinterpret_cast<float*>(b + (size_t)n * k);
  }

  static constexpr int mat_offset[8] = {0, 2, 4, 6, 1, 3, 5, 7};  // fp8 matrix offset for reordering
  /**
   * @brief 从原始 FP8 权重加载（已经是量化格式）
   *
   * @param b_src FP8 权重源数据 (n-major, n×k)
   * @param d_src FP32 scale_inv 源数据 (n-major, ceil(n/128)×ceil(k/128))
   */
  void from_mat(const uint8_t* b_src, const float* d_src, int ith, int nth) {
    assert(b != nullptr && d != nullptr);
    assert(N_STEP == 32 && K_STEP == 32);  // from mat block copy assumes this

    // Copy scales (per 128x128 block). Each thread copies its own n-block range.
    const int n_blocks_k = (k + k_group_size - 1) / k_group_size;
    if (d_src != nullptr) {
      auto [n_start, n_end] = K::split_range_n(n, ith, nth);
      int bn_start = n_start / k_group_size;
      int bn_end = (n_end + k_group_size - 1) / k_group_size;
      memcpy(d + bn_start * n_blocks_k, d_src + bn_start * n_blocks_k,
             sizeof(float) * (bn_end - bn_start) * n_blocks_k);
    }

    // Reorder FP8 weights into KT block-major layout (same panel->tile order as BF16 BufferB).
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
      int n_step_size = std::min(N_STEP, n_block_size - n_begin);
      for (int k_block_begin = 0; k_block_begin < k; k_block_begin += K_BLOCK) {
        int k_block_size = std::min(K_BLOCK, k - k_block_begin);
        for (int k_begin = 0; k_begin < k_block_size; k_begin += K_STEP) {
          int k_step_size = std::min(K_STEP, k_block_size - k_begin);
          // [k_step_size, n_step_size] block copy
          const uint8_t* block_b_src = b_src + (size_t)(n_block_begin + n_begin) * k + k_block_begin + k_begin;
          uint64_t* block_b_dst =
              reinterpret_cast<uint64_t*>(b + (size_t)n_block_begin * k + (size_t)k_block_begin * n_block_size +
                                          (size_t)n_begin * k_block_size + (size_t)k_begin * N_STEP);
          for (int i = 0; i < 8; i++) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(block_b_src + (size_t)i * k * 4);
            for (int j = 0; j < 16; j++) {
              uint64_t val = (((uint64_t)s[j])) | (((uint64_t)s[j + (k / 2) * 1]) << 16) |
                             (((uint64_t)s[j + (k / 2) * 2]) << 32) | (((uint64_t)s[j + (k / 2) * 3]) << 48);
              block_b_dst[8 * j + mat_offset[i]] = val;
            }
          }
        }
      }
    }
  }

  /**
   * @brief get scale_inv
   */
  float* get_scale(int n, int n_begin, int k, int k_begin) {
    int n_blocks_k = (k + k_group_size - 1) / k_group_size;
    int bn = n_begin / k_group_size;
    int bk = k_begin / k_group_size;
    return d + bn * n_blocks_k + bk;
  }

  /**
   * @brief 获取子矩阵指针
   */
  uint8_t* get_submat(int n, int k, int n_begin, int k_begin) {
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    n_begin -= n_block_begin;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    int k_block_begin = k_begin / K_BLOCK * K_BLOCK;
    k_begin -= k_block_begin;
    int k_block_size = std::min(K_BLOCK, k - k_block_begin);
    return b + (size_t)n_block_begin * k + (size_t)k_block_begin * n_block_size + (size_t)n_begin * k_block_size +
           (size_t)k_begin * N_STEP;
  }

  const uint8_t* get_submat(int n, int k, int n_begin, int k_begin) const {
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    n_begin -= n_block_begin;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    int k_block_begin = k_begin / K_BLOCK * K_BLOCK;
    k_begin -= k_block_begin;
    int k_block_size = std::min(K_BLOCK, k - k_block_begin);
    return b + (size_t)n_block_begin * k + (size_t)k_block_begin * n_block_size + (size_t)n_begin * k_block_size +
           (size_t)k_begin * N_STEP;
  }

  /**
   * @brief Inverse mapping for mat_offset used in to_mat
   * mat_offset = {0, 2, 4, 6, 1, 3, 5, 7}
   * inv_mat_offset[mat_offset[i]] = i
   */
  static constexpr int inv_mat_offset[8] = {0, 4, 1, 5, 2, 6, 3, 7};

  /**
   * @brief Unpack FP8 weights from KT block-major layout back to n-major layout
   *
   * This is the inverse operation of from_mat.
   *
   * @param b_dst FP8 输出缓冲区 (n-major, n×k)
   * @param d_dst FP32 scale_inv 输出缓冲区 (n-major, ceil(n/128)×ceil(k/128))
   * @param ith Thread index
   * @param nth Total number of threads
   */
  void to_mat(uint8_t* b_dst, float* d_dst, int ith, int nth) const {
    assert(b != nullptr && d != nullptr);
    assert(N_STEP == 32 && K_STEP == 32);

    // Calculate N_BLOCK range for this thread
    // Unlike split_range_n which gives one N_BLOCK per thread, we need to handle
    // the case where nth < n/N_BLOCK (fewer threads than blocks)
    int total_n_blocks = (n + N_BLOCK - 1) / N_BLOCK;
    int blocks_per_thread = (total_n_blocks + nth - 1) / nth;
    int start_n_block_idx = ith * blocks_per_thread;
    int end_n_block_idx = std::min((ith + 1) * blocks_per_thread, total_n_blocks);

    // Copy scales (per 128x128 block). Each thread copies its own n-block range.
    const int n_blocks_k = (k + k_group_size - 1) / k_group_size;
    if (d_dst != nullptr) {
      int bn_start = start_n_block_idx;
      int bn_end = end_n_block_idx;
      memcpy(d_dst + bn_start * n_blocks_k, d + bn_start * n_blocks_k,
             sizeof(float) * (bn_end - bn_start) * n_blocks_k);
    }

    // Reorder FP8 weights back to n-major layout (inverse of from_mat)
    // Process each N_BLOCK assigned to this thread
    for (int n_block_idx = start_n_block_idx; n_block_idx < end_n_block_idx; n_block_idx++) {
      int n_block_begin = n_block_idx * N_BLOCK;
      int n_block_size = std::min(N_BLOCK, n - n_block_begin);

      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int k_block_begin = 0; k_block_begin < k; k_block_begin += K_BLOCK) {
          int k_block_size = std::min(K_BLOCK, k - k_block_begin);
          for (int k_begin = 0; k_begin < k_block_size; k_begin += K_STEP) {
            // Source: packed layout (KT block-major)
            const uint64_t* block_b_src =
                reinterpret_cast<const uint64_t*>(b + (size_t)n_block_begin * k + (size_t)k_block_begin * n_block_size +
                                                  (size_t)n_begin * k_block_size + (size_t)k_begin * N_STEP);

            // Destination: n-major layout
            uint8_t* block_b_dst = b_dst + (size_t)(n_block_begin + n_begin) * k + k_block_begin + k_begin;

            // Inverse of from_mat transformation
            for (int packed_i = 0; packed_i < 8; packed_i++) {
              int i = inv_mat_offset[packed_i];
              uint16_t* d_row = reinterpret_cast<uint16_t*>(block_b_dst + (size_t)i * k * 4);
              for (int j = 0; j < 16; j++) {
                uint64_t val = block_b_src[8 * j + packed_i];
                d_row[j] = (uint16_t)(val & 0xFFFF);
                d_row[j + (k / 2) * 1] = (uint16_t)((val >> 16) & 0xFFFF);
                d_row[j + (k / 2) * 2] = (uint16_t)((val >> 32) & 0xFFFF);
                d_row[j + (k / 2) * 3] = (uint16_t)((val >> 48) & 0xFFFF);
              }
            }
          }
        }
      }
    }
  }

  /**
   * @brief Repack a packed block-FP8 BufferB as its logical transpose.
   *
   * FP8 bytes are moved without decoding or requantization. The 128x128
   * scale grid is transposed with the weight matrix. Phase one deliberately
   * requires complete 128x128 blocks, including each TP-local partition.
   */
  void from_bb_transposed(const BufferBFP8Impl& src, int ith, int nth) {
    constexpr int FP8_BLOCK = 128;
    if (ith < 0 || nth <= 0 || ith >= nth) {
      throw std::invalid_argument("FP8 BufferB transpose received an invalid thread partition");
    }
    if (n != src.k || k != src.n) {
      throw std::invalid_argument("FP8 BufferB transpose destination shape must be the source transpose");
    }
    if (k_group_size != FP8_BLOCK || src.k_group_size != FP8_BLOCK) {
      throw std::invalid_argument("FP8 BufferB transpose requires 128x128 block scales");
    }
    if (N_BLOCK != FP8_BLOCK || N_STEP != 32 || K_STEP != 32 || n % FP8_BLOCK != 0 || k % FP8_BLOCK != 0 ||
        src.n % FP8_BLOCK != 0 || src.k % FP8_BLOCK != 0) {
      throw std::invalid_argument("FP8 BufferB transpose requires 128-aligned local matrix dimensions");
    }

    const int dst_n_blocks = n / FP8_BLOCK;
    const int dst_k_blocks = k / FP8_BLOCK;
    const int src_k_blocks = src.k / FP8_BLOCK;
    const int dst_bn_begin = dst_n_blocks * ith / nth;
    const int dst_bn_end = dst_n_blocks * (ith + 1) / nth;

    for (int dst_bn = dst_bn_begin; dst_bn < dst_bn_end; ++dst_bn) {
      for (int dst_bk = 0; dst_bk < dst_k_blocks; ++dst_bk) {
        std::memcpy(d + (size_t)dst_bn * dst_k_blocks + dst_bk, src.d + (size_t)dst_bk * src_k_blocks + dst_bn,
                    sizeof(float));
      }
    }

    alignas(64) uint8_t src_tile[N_STEP * K_STEP];
    alignas(64) uint8_t dst_tile[N_STEP * K_STEP];
    const int dst_n_begin = dst_bn_begin * FP8_BLOCK;
    const int dst_n_end = dst_bn_end * FP8_BLOCK;
    for (int dst_n = dst_n_begin; dst_n < dst_n_end; dst_n += N_STEP) {
      for (int dst_k = 0; dst_k < k; dst_k += K_STEP) {
        unpack_packed_tile(src.get_submat(src.n, src.k, dst_k, dst_n), src_tile);
        for (int row = 0; row < N_STEP; ++row) {
          for (int column = 0; column < K_STEP; ++column) {
            dst_tile[(size_t)row * K_STEP + column] = src_tile[(size_t)column * K_STEP + row];
          }
        }
        pack_packed_tile(dst_tile, get_submat(n, k, dst_n, dst_k));
      }
    }
  }

 private:
  static void unpack_packed_tile(const uint8_t* packed, uint8_t* logical) {
    const uint64_t* packed_words = reinterpret_cast<const uint64_t*>(packed);
    for (int logical_group = 0; logical_group < 8; ++logical_group) {
      const int packed_group = mat_offset[logical_group];
      for (int column_pair = 0; column_pair < 16; ++column_pair) {
        const uint64_t word = packed_words[8 * column_pair + packed_group];
        for (int row_in_group = 0; row_in_group < 4; ++row_in_group) {
          const uint16_t pair = static_cast<uint16_t>(word >> (16 * row_in_group));
          const size_t offset = (size_t)(logical_group * 4 + row_in_group) * K_STEP + column_pair * 2;
          std::memcpy(logical + offset, &pair, sizeof(pair));
        }
      }
    }
  }

  static void pack_packed_tile(const uint8_t* logical, uint8_t* packed) {
    uint64_t* packed_words = reinterpret_cast<uint64_t*>(packed);
    for (int logical_group = 0; logical_group < 8; ++logical_group) {
      const int packed_group = mat_offset[logical_group];
      for (int column_pair = 0; column_pair < 16; ++column_pair) {
        uint64_t word = 0;
        for (int row_in_group = 0; row_in_group < 4; ++row_in_group) {
          uint16_t pair;
          const size_t offset = (size_t)(logical_group * 4 + row_in_group) * K_STEP + column_pair * 2;
          std::memcpy(&pair, logical + offset, sizeof(pair));
          word |= static_cast<uint64_t>(pair) << (16 * row_in_group);
        }
        packed_words[8 * column_pair + packed_group] = word;
      }
    }
  }

 public:
};

// ============================================================================
// BufferCFP8Impl: FP32 输出缓冲区
// ============================================================================

/**
 * @brief FP32 输出缓冲区
 *
 * 存储 FP32 格式的累加器，支持转换为 BF16 输出
 *
 * @tparam K Kernel 类型
 */
template <typename K>
struct BufferCFP32Impl {
  float* c;
  int max_m, n;
  static constexpr int M_STEP = K::M_STEP;
  static constexpr int N_STEP = K::N_STEP;
  static constexpr int N_BLOCK = K::N_BLOCK;
  // 物理布局(按 float 元素数)：
  // 逻辑矩阵 C 为 (max_m, n) 行主序，max_m 为 M_STEP 的倍数，
  // n 按 N_BLOCK 分块。
  // 存储顺序：
  //   n_block(N_BLOCK 列) → m_block(M_STEP 行) → n_step(N_STEP 列) → (M_STEP×N_STEP) 行主序 tile。
  // 因此可视为 5D：
  //   c[n_blocks][m_blocks][n_steps][M_STEP][N_STEP]，
  //   n_blocks = ceil(n / N_BLOCK)，m_blocks = max_m / M_STEP，
  //   n_steps = N_BLOCK / N_STEP（尾块可能更小）。
  // get_submat(m_begin, n_begin) 返回连续的 (M_STEP×N_STEP) tile 起始地址。

  static size_t required_size(int max_m, int n) { return sizeof(float) * max_m * n; }

  BufferCFP32Impl(int max_m, int n, void* ptr) : max_m(max_m), n(n) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    assert(max_m % M_STEP == 0);
    assert(n % N_STEP == 0);
    c = reinterpret_cast<float*>(ptr);
  }

  void set_data(void* new_ptr) { c = reinterpret_cast<float*>(new_ptr); }

  void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
    assert(m <= max_m);
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    for (int m_begin = 0; m_begin < m; m_begin += M_STEP) {
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < M_STEP && m_begin + i < m; i++) {
          __m512* x0 =
              (__m512*)(c + m_block_size * n_block_begin + m_begin * n_block_size + n_begin * M_STEP + i * N_STEP);
          __m512* x1 =
              (__m512*)(c + m_block_size * n_block_begin + m_begin * n_block_size + n_begin * M_STEP + i * N_STEP + 16);
          avx512_32xfp32_to_32xbf16(x0, x1, (__m512i*)(dst + (m_begin + i) * n + n_block_begin + n_begin));
        }
      }
    }
  }

  float* get_submat(int m, int n, int m_begin, int n_begin) {
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    n_begin -= n_block_begin;
    return c + m_block_size * n_block_begin + m_begin * n_block_size + n_begin * M_STEP;
  }

  // to_mat over an explicit N_STEP-aligned column range that need not be a whole N_BLOCK.
  void to_mat_range(int m, ggml_bf16_t* dst, int n_start, int n_end) {
    assert(m <= max_m);
    for (int m_begin = 0; m_begin < m; m_begin += M_STEP) {
      for (int n_begin = n_start; n_begin < n_end; n_begin += N_STEP) {
        float* tile = get_submat(m, n, m_begin, n_begin);
        for (int i = 0; i < M_STEP && m_begin + i < m; i++) {
          __m512* x0 = (__m512*)(tile + i * N_STEP);
          __m512* x1 = (__m512*)(tile + i * N_STEP + 16);
          avx512_32xfp32_to_32xbf16(x0, x1, (__m512i*)(dst + (m_begin + i) * n + n_begin));
        }
      }
    }
  }
};

template <typename K>
struct BufferCFP32ReduceImpl {
  float* c;
  float* reduce_buf;
  int max_m, n;

  static constexpr int M_STEP = K::M_STEP;
  static constexpr int N_STEP = K::N_STEP;
  static constexpr int N_BLOCK = K::N_BLOCK;

  static size_t required_size(int max_m, int n) { return sizeof(float) * (size_t)max_m * n * 2; }

  BufferCFP32ReduceImpl(int max_m, int n, void* ptr) : max_m(max_m), n(n) {
    assert(max_m % M_STEP == 0);
    assert(n % N_STEP == 0);
    set_data(ptr);
  }

  void set_data(void* ptr) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    c = reinterpret_cast<float*>(ptr);
    reduce_buf = c + (size_t)max_m * n;
  }

  void to_mat(int m, ggml_bf16_t* dst, int ith, int nth) {
    assert(m <= max_m);
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    for (int m_begin = 0; m_begin < m; m_begin += M_STEP) {
      for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
        for (int i = 0; i < M_STEP && m_begin + i < m; i++) {
          __m512* x0 =
              (__m512*)(c + m_block_size * n_block_begin + m_begin * n_block_size + n_begin * M_STEP + i * N_STEP);
          __m512* x1 =
              (__m512*)(c + m_block_size * n_block_begin + m_begin * n_block_size + n_begin * M_STEP + i * N_STEP + 16);
          avx512_32xfp32_to_32xbf16(x0, x1, (__m512i*)(dst + (m_begin + i) * n + n_block_begin + n_begin));
        }
      }
    }
  }

  float* get_submat(int m, int n, int m_begin, int n_begin) {
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    n_begin -= n_block_begin;
    return c + (size_t)m_block_size * n_block_begin + (size_t)m_begin * n_block_size + (size_t)n_begin * M_STEP;
  }

  float* get_reduce_submat(int m, int n, int m_begin, int n_begin) {
    int m_block_size = (m + M_STEP - 1) / M_STEP * M_STEP;
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    n_begin -= n_block_begin;
    return reduce_buf + (size_t)m_block_size * n_block_begin + (size_t)m_begin * n_block_size +
           (size_t)n_begin * M_STEP;
  }
};

// ============================================================================
// BufferBFP8PerChannelImpl: FP8 权重缓冲区（Per Channel 量化）
// ============================================================================

/**
 * @brief FP8 Per-Channel 权重缓冲区
 *
 * 存储 FP8 格式的权重矩阵，每个输出通道（行）有一个缩放因子。
 * 这与 GLM-4.7-FP8 的 per-channel 量化格式匹配。
 *
 * 与 BufferBFP8Impl (block-wise) 的区别：
 * - Block-wise: scale shape = [n/128, k/128], 每 128x128 块一个 scale
 * - Per-channel: scale shape = [n], 每行一个 scale
 *
 * @tparam K Kernel 类型
 */
template <typename K>
struct BufferBFP8PerChannelImpl {
  uint8_t* b;  // FP8 weight [n, k]
  float* d;    // per-channel scale [n]
  int n, k;

  static constexpr int N_STEP = K::N_STEP;
  static constexpr int K_STEP = K::K_STEP;
  static constexpr int N_BLOCK = K::N_BLOCK;
  static constexpr int K_BLOCK = K::K_BLOCK;
  static constexpr bool SCALE = true;
  static constexpr bool PER_CHANNEL = true;

  /**
   * @brief 计算所需内存大小
   * weight: n * k bytes (FP8)
   * scale: n * sizeof(float) bytes
   */
  static size_t required_size(int n, int k) { return sizeof(uint8_t) * n * k + sizeof(float) * n; }

  /**
   * @brief 构造函数
   */
  BufferBFP8PerChannelImpl(int n, int k, void* ptr) : n(n), k(k) { set_data(ptr); }

  void set_data(void* ptr) {
    assert(reinterpret_cast<intptr_t>(ptr) % 64 == 0);
    b = reinterpret_cast<uint8_t*>(ptr);
    d = reinterpret_cast<float*>(b + (size_t)n * k);
  }

  static constexpr int mat_offset[8] = {0, 2, 4, 6, 1, 3, 5, 7};  // fp8 matrix offset for reordering

  /**
   * @brief 从原始 FP8 权重加载（per-channel 量化格式）
   *
   * @param b_src FP8 权重源数据 (n-major, n×k)
   * @param d_src FP32 per-channel scale 源数据 (shape: [n] or [n, 1])
   */
  void from_mat(const uint8_t* b_src, const float* d_src, int ith, int nth) {
    assert(b != nullptr && d != nullptr);
    assert(N_STEP == 32 && K_STEP == 32);

    // Copy per-channel scales. Each thread copies its own n-block range.
    if (d_src != nullptr) {
      auto [n_start, n_end] = K::split_range_n(n, ith, nth);
      memcpy(d + n_start, d_src + n_start, sizeof(float) * (n_end - n_start));
    }

    // Reorder FP8 weights into KT block-major layout (same as BufferBFP8Impl)
    auto [n_start, n_end] = K::split_range_n(n, ith, nth);
    int n_block_begin = n_start;
    int n_block_size = n_end - n_block_begin;
    for (int n_begin = 0; n_begin < n_block_size; n_begin += N_STEP) {
      int n_step_size = std::min(N_STEP, n_block_size - n_begin);
      for (int k_block_begin = 0; k_block_begin < k; k_block_begin += K_BLOCK) {
        int k_block_size = std::min(K_BLOCK, k - k_block_begin);
        for (int k_begin = 0; k_begin < k_block_size; k_begin += K_STEP) {
          int k_step_size = std::min(K_STEP, k_block_size - k_begin);
          // [k_step_size, n_step_size] block copy
          const uint8_t* block_b_src = b_src + (size_t)(n_block_begin + n_begin) * k + k_block_begin + k_begin;
          uint64_t* block_b_dst =
              reinterpret_cast<uint64_t*>(b + (size_t)n_block_begin * k + (size_t)k_block_begin * n_block_size +
                                          (size_t)n_begin * k_block_size + (size_t)k_begin * N_STEP);
          for (int i = 0; i < 8; i++) {
            const uint16_t* s = reinterpret_cast<const uint16_t*>(block_b_src + (size_t)i * k * 4);
            for (int j = 0; j < 16; j++) {
              uint64_t val = (((uint64_t)s[j])) | (((uint64_t)s[j + (k / 2) * 1]) << 16) |
                             (((uint64_t)s[j + (k / 2) * 2]) << 32) | (((uint64_t)s[j + (k / 2) * 3]) << 48);
              block_b_dst[8 * j + mat_offset[i]] = val;
            }
          }
        }
      }
    }
  }

  /**
   * @brief 获取行 n_begin 开始的 per-channel scale 指针
   */
  float* get_scale(int n_begin) { return d + n_begin; }

  /**
   * @brief 获取子矩阵指针
   */
  uint8_t* get_submat(int n, int k, int n_begin, int k_begin) {
    int n_block_begin = n_begin / N_BLOCK * N_BLOCK;
    n_begin -= n_block_begin;
    int n_block_size = std::min(N_BLOCK, n - n_block_begin);
    int k_block_begin = k_begin / K_BLOCK * K_BLOCK;
    k_begin -= k_block_begin;
    int k_block_size = std::min(K_BLOCK, k - k_block_begin);
    return b + (size_t)n_block_begin * k + (size_t)k_block_begin * n_block_size + (size_t)n_begin * k_block_size +
           (size_t)k_begin * N_STEP;
  }
};

}  // namespace amx

#endif  // AMX_RAW_BUFFERS_HPP
