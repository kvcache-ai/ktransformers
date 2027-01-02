// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "operators/moe_kernel/la/kernel.hpp"

extern "C" {
size_t get_reorder_B_size(const KERNEL_CBLAS_LAYOUT, const KERNEL_CBLAS_TRANSPOSE, const size_t k, const size_t n) {
  return static_cast<size_t>(k) * static_cast<size_t>(n);
}
void reorder_B_gemm(const KERNEL_CBLAS_LAYOUT, const KERNEL_CBLAS_TRANSPOSE, const size_t k, const size_t n,
                    const size_t, const void *b, void *b_reordered) {
  std::memcpy(b_reordered, b, static_cast<size_t>(k) * static_cast<size_t>(n));
}
}

static inline uint16_t float_to_bf16_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<uint16_t>(u >> 16);
}

static inline ggml_bf16_t float_to_bf16(float f) {
  ggml_bf16_t out{};
  out.bits = float_to_bf16_bits(f);
  return out;
}

static inline uint16_t float_to_fp16_bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t sign = (u >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = u & 0x007FFFFFU;
  if (exp <= 0) {
    if (exp < -10) {
      return static_cast<uint16_t>(sign);
    }
    mant |= 0x00800000U;
    uint32_t shift = static_cast<uint32_t>(14 - exp);
    return static_cast<uint16_t>(sign | (mant >> shift));
  }
  if (exp >= 31) {
    if (mant != 0) {
      return static_cast<uint16_t>(sign | 0x7E00U | (mant >> 13));
    }
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline ggml_fp16_t float_to_fp16(float f) { return float_to_fp16_bits(f); }

static std::vector<float> make_test_matrix(int rows, int cols, uint32_t seed) {
  std::vector<float> out(static_cast<size_t>(rows) * cols);
  uint32_t state = seed;
  for (size_t i = 0; i < out.size(); i++) {
    state = state * 1664525U + 1013904223U;
    int32_t v = static_cast<int32_t>(state >> 16) - 32768;
    out[i] = static_cast<float>(v) / 4096.0f;
  }
  return out;
}

static void ref_quantize_row(const float *src, int8_t *dst, float *scale_out, int k) {
  float amax = 0.0f;
  for (int j = 0; j < k; j++) {
    float f = src[j];
    f = f < 0.0f ? -f : f;
    if (f > amax) amax = f;
  }
  float scale = amax / 127.0f;
  *scale_out = scale;
  for (int j = 0; j < k; j++) {
    dst[j] = static_cast<int8_t>(std::round(src[j] / scale));
  }
}

static void ref_quantize_int4_row(const float *src, int8_t *b_bytes, float *scale_out, int n_block_begin, int row,
                                  int k) {
  float amax = 0.0f;
  for (int j = 0; j < k; j++) {
    float f = src[j];
    f = f < 0.0f ? -f : f;
    if (f > amax) amax = f;
  }
  float scale = amax / 112.0f;
  *scale_out = scale;
  const int pack_n = moe_kernel::GemmKernelInt4::PACK_SIZE_N;
  const int pack_k = moe_kernel::GemmKernelInt4::PACK_SIZE_K;
  size_t split_n = static_cast<size_t>(row) / pack_n;
  size_t n_idx = static_cast<size_t>(row) % pack_n;
  for (int k_start = 0; k_start < k; k_start += pack_k * 2) {
    for (int j = 0; j < pack_k; j++) {
      size_t split_k = static_cast<size_t>(k_start) / (pack_k * 2);
      size_t buff_idx = static_cast<size_t>(n_block_begin) * k / 2 + split_n * pack_n * k / 2 +
                        split_k * pack_n * pack_k + n_idx * pack_k + j;
      float f0 = src[k_start + j];
      float f1 = src[k_start + j + pack_k];
      int8_t b0 = static_cast<int8_t>(std::round((f0 / (scale * 16.0f))) * 16.0f);
      int8_t b1 = static_cast<int8_t>(std::round((f1 / (scale * 16.0f))) * 16.0f);
      b_bytes[buff_idx] = static_cast<int8_t>((b0 & 0xF0) | ((b1 >> 4) & 0x0F));
    }
  }
}

static void test_buffer_a_quant_dequant() {
  using Kernel = moe_kernel::GemmKernelInt8;
  const int k_dims[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 257};
  for (int k : k_dims) {
    const int m = 20;  // multiple of 4 so BufferA::set_data places float* d on a 4-byte boundary
    std::vector<float> f32 = make_test_matrix(m, k, 1000U + static_cast<uint32_t>(k));
    // Row 2: all zeros; Row 3: anchor 127.0f at j==0 (so scale == 1.0f) and exact .5 ties elsewhere
    for (int j = 0; j < k; j++) {
      f32[2 * k + j] = (j & 1) ? -0.0f : 0.0f;
      if (j == 0) {
        f32[3 * k + j] = 127.0f;
      } else {
        float tie = static_cast<float>((j % 6) * 2 + 1) * 0.5f;
        f32[3 * k + j] = (j & 1) ? -tie : tie;
      }
    }
    std::vector<ggml_bf16_t> bf16(static_cast<size_t>(m) * k);
    std::vector<ggml_fp16_t> fp16(static_cast<size_t>(m) * k);
    std::vector<float> bf16_as_f32(static_cast<size_t>(m) * k);
    std::vector<float> fp16_as_f32(static_cast<size_t>(m) * k);
    for (size_t idx = 0; idx < f32.size(); idx++) {
      bf16[idx] = float_to_bf16(f32[idx]);
      bf16_as_f32[idx] = moe_kernel::bf16_to_fp32(bf16[idx]);
      fp16[idx] = float_to_fp16(f32[idx]);
      fp16_as_f32[idx] = moe_kernel::fp16_to_fp32(fp16[idx]);
    }

    std::vector<int8_t> a_ref_bf16(static_cast<size_t>(m) * k), a_got_bf16(static_cast<size_t>(m) * k);
    std::vector<int8_t> a_ref_fp16(static_cast<size_t>(m) * k), a_got_fp16(static_cast<size_t>(m) * k);
    std::vector<int8_t> a_ref_f32(static_cast<size_t>(m) * k), a_got_f32(static_cast<size_t>(m) * k);
    std::vector<float> d_ref_bf16(m), d_got_bf16(m);
    std::vector<float> d_ref_fp16(m), d_got_fp16(m);
    std::vector<float> d_ref_f32(m), d_got_f32(m);

    for (int r = 0; r < m; r++) {
      ref_quantize_row(bf16_as_f32.data() + r * k, a_ref_bf16.data() + r * k, &d_ref_bf16[r], k);
      ref_quantize_row(fp16_as_f32.data() + r * k, a_ref_fp16.data() + r * k, &d_ref_fp16[r], k);
      ref_quantize_row(f32.data() + r * k, a_ref_f32.data() + r * k, &d_ref_f32[r], k);
    }

    // Test multi-chunk ith/mth partitioning (mth = 2 -> rows [0..7) and [7..19) since M_BLOCK=320)
    // Use smaller M_BLOCK temporarily so split_range_m exercises multiple chunks.
    int saved_m_block = Kernel::M_BLOCK;
    Kernel::M_BLOCK = 7;
    Kernel::BufferA ba_bf16(m, k, a_got_bf16.data(), false);
    Kernel::BufferA ba_fp16(m, k, a_got_fp16.data(), false);
    Kernel::BufferA ba_f32(m, k, a_got_f32.data(), false);
    Kernel::BufferA ba_f32_single(m, k, a_got_f32.data(), false);
    // Point d right after a for set_data layout
    std::vector<uint8_t> buf_bf16(Kernel::BufferA::required_size(m, k) + 64, 0);
    std::vector<uint8_t> buf_fp16(Kernel::BufferA::required_size(m, k) + 64, 0);
    std::vector<uint8_t> buf_f32(Kernel::BufferA::required_size(m, k) + 64, 0);
    Kernel::BufferA run_bf16(m, k, buf_bf16.data(), false);
    Kernel::BufferA run_fp16(m, k, buf_fp16.data(), false);
    Kernel::BufferA run_f32(m, k, buf_f32.data(), false);
    int mth = Kernel::recommended_mth(m);
    for (int ith = 0; ith < mth; ith++) {
      run_bf16.from_mat(m, bf16.data(), ith, mth);
      run_fp16.from_mat(m, fp16.data(), ith, mth);
      run_f32.from_mat(m, f32.data(), ith, mth);
    }
    run_f32.from_mat(m, f32.data());
    Kernel::M_BLOCK = saved_m_block;

    for (int r = 0; r < m; r++) {
      assert(std::memcmp(&run_bf16.d[r], &d_ref_bf16[r], sizeof(float)) == 0);
      assert(std::memcmp(&run_fp16.d[r], &d_ref_fp16[r], sizeof(float)) == 0);
      assert(std::memcmp(&run_f32.d[r], &d_ref_f32[r], sizeof(float)) == 0);
      for (int j = 0; j < k; j++) {
        int diff_bf16 = std::abs(static_cast<int>(run_bf16.a[r * k + j]) - static_cast<int>(a_ref_bf16[r * k + j]));
        int diff_fp16 = std::abs(static_cast<int>(run_fp16.a[r * k + j]) - static_cast<int>(a_ref_fp16[r * k + j]));
        int diff_f32 = std::abs(static_cast<int>(run_f32.a[r * k + j]) - static_cast<int>(a_ref_f32[r * k + j]));
        // Allow <=1 LSB only if FP32 reciprocal rounding sits on an exact half-ULP boundary
        assert(diff_bf16 <= 1);
        assert(diff_fp16 <= 1);
        assert(diff_f32 <= 1);
      }
      // Row 2 (all zeros) must be strictly 0 with scale 0
      assert(run_bf16.d[2] == 0.0f && run_fp16.d[2] == 0.0f && run_f32.d[2] == 0.0f);
      for (int j = 0; j < k; j++) {
        assert(run_bf16.a[2 * k + j] == 0);
        assert(run_fp16.a[2 * k + j] == 0);
        assert(run_f32.a[2 * k + j] == 0);
      }
      // Row 3 (exact .5 ties with scale == 1.0f): verify IEEE-754 round-to-nearest-even
      assert(run_f32.a[3 * k + 0] == 127);
      for (int j = 1; j < k; j++) {
        int expected = static_cast<int>(std::nearbyintf(f32[3 * k + j]));
        assert(run_f32.a[3 * k + j] == static_cast<int8_t>(expected));
      }
    }

    // Test NaN skipping in amax via public BufferA::from_mat API
    if (k >= 35) {
      std::vector<float> nan_row(k, 1.5f);
      nan_row[0] = std::nanf("");
      nan_row[33] = -std::nanf("");
      nan_row[17] = -2.0f;
      std::vector<ggml_bf16_t> nan_bf16(k);
      std::vector<ggml_fp16_t> nan_fp16(k);
      for (int j = 0; j < k; j++) {
        nan_bf16[j] = float_to_bf16(nan_row[j]);
        nan_fp16[j] = float_to_fp16(nan_row[j]);
      }
      std::vector<uint8_t> s1(Kernel::BufferA::required_size(4, k) + 32, 0);
      Kernel::BufferA t1(4, k, s1.data(), false);
      t1.from_mat(1, nan_bf16.data(), 0, 1);
      assert(t1.d[0] == 2.0f / 127.0f);
      t1.from_mat(1, nan_fp16.data(), 0, 1);
      assert(t1.d[0] == 2.0f / 127.0f);
      t1.from_mat(1, nan_row.data());
      assert(t1.d[0] == 2.0f / 127.0f);
    }

    // Test BufferA::to_mat dequantization parity
    std::vector<float> deq(static_cast<size_t>(m) * k, 0.0f);
    Kernel::BufferA ba_deq(m, k, buf_f32.data(), false);
    ba_deq.to_mat(m, deq.data(), 0, 1);
    for (int r = 0; r < m; r++) {
      for (int j = 0; j < k; j++) {
        float ref_v = static_cast<float>(ba_deq.a[r * k + j]) * ba_deq.d[r];
        assert(std::memcmp(&deq[r * k + j], &ref_v, sizeof(float)) == 0);
      }
    }
  }

  // Test odd max_m * k alignment safety via store_scale_safe / load_scale_safe
  {
    std::vector<uint8_t> odd_buf(Kernel::BufferA::required_size(19, 1) + 16, 0);
    std::vector<ggml_bf16_t> odd_src(19);
    for (int r = 0; r < 19; r++) odd_src[r] = float_to_bf16(static_cast<float>(r + 1));
    Kernel::BufferA ba_odd(19, 1, odd_buf.data(), false);
    ba_odd.from_mat(19, odd_src.data(), 0, 1);
    for (int r = 0; r < 19; r++) {
      float got_s = 0.0f;
      std::memcpy(&got_s, reinterpret_cast<const uint8_t *>(odd_buf.data()) + 19 + static_cast<size_t>(r) * 4, 4);
      float ref_s = static_cast<float>(r + 1) / 127.0f;
      assert(std::memcmp(&got_s, &ref_s, sizeof(float)) == 0);
    }
  }

  // Verify deprecated if_pack throws
  std::vector<uint8_t> dummy(moe_kernel::GemmKernelInt8::BufferA::required_size(4, 32) + 64, 0);
  moe_kernel::GemmKernelInt8::BufferA ba_pack(4, 32, dummy.data(), true);
  std::vector<ggml_bf16_t> dummy_bf16(4 * 32);
  bool threw = false;
  try {
    ba_pack.from_mat(4, dummy_bf16.data(), 0, 1);
  } catch (const std::runtime_error &) {
    threw = true;
  }
  assert(threw);
}

static void test_buffer_b_int8() {
  using Kernel = moe_kernel::GemmKernelInt8;
  const int shapes[][2] = {
      {1, 1}, {7, 15}, {8, 31}, {9, 32}, {15, 33}, {16, 63}, {17, 64}, {23, 65}, {32, 128}, {35, 141},
  };
  for (const auto &sh : shapes) {
    const int n = sh[0];
    const int k = sh[1];
    const int ld = n + 19;
    std::vector<float> f32 = make_test_matrix(n, k, 2000U + static_cast<uint32_t>(n * 131 + k));
    std::vector<ggml_bf16_t> bf16(static_cast<size_t>(n) * k);
    std::vector<float> bf16_f32(static_cast<size_t>(n) * k);
    for (size_t idx = 0; idx < f32.size(); idx++) {
      bf16[idx] = float_to_bf16(f32[idx]);
      bf16_f32[idx] = moe_kernel::bf16_to_fp32(bf16[idx]);
    }
    // Zero out row 1 if present
    if (n > 1) {
      for (int j = 0; j < k; j++) {
        f32[k + j] = 0.0f;
        bf16[k + j] = float_to_bf16(0.0f);
        bf16_f32[k + j] = 0.0f;
      }
    }

    // 1. BF16 plain (arbitrary odd/aligned shapes)
    {
      std::vector<uint8_t> b_storage(Kernel::BufferB::required_size(n, k, false, 'n', true) + 64, 0);
      std::vector<int8_t> b_ref(static_cast<size_t>(n) * k, 0x55);
      std::vector<float> d_ref(n, -1.0f);
      Kernel::BufferB bb(n, k, b_storage.data(), false, 'n', true);
      bb.from_mat(bf16.data(), 0, 1, -1, false, true);
      for (int r = 0; r < n; r++) {
        ref_quantize_row(bf16_f32.data() + r * k, b_ref.data() + r * k, &d_ref[r], k);
        assert(std::memcmp(&bb.d[r], &d_ref[r], sizeof(float)) == 0);
        for (int j = 0; j < k; j++) {
          size_t idx = static_cast<size_t>(r) * k + j;
          int diff = std::abs(static_cast<int>(bb.b[idx]) - static_cast<int>(b_ref[r * k + j]));
          assert(diff <= 1);
          if (n > 1 && r == 1) {
            assert(bb.b[idx] == 0);
          }
        }
      }
    }

    // 2. FP32 plain (arbitrary odd/aligned shapes)
    {
      std::vector<uint8_t> b_storage(Kernel::BufferB::required_size(n, k, false, 'n', true) + 64, 0);
      std::vector<float> d_ref(n, -1.0f);
      std::vector<int8_t> row_ref(k);
      Kernel::BufferB bb(n, k, b_storage.data(), false);
      bb.from_mat(f32.data(), 0, 1, -1, false);
      for (int r = 0; r < n; r++) {
        ref_quantize_row(f32.data() + r * k, row_ref.data(), &d_ref[r], k);
        assert(std::memcmp(&bb.d[r], &d_ref[r], sizeof(float)) == 0);
        for (int j = 0; j < k; j++) {
          size_t idx = static_cast<size_t>(r) * k + j;
          int diff = std::abs(static_cast<int>(bb.b[idx]) - static_cast<int>(row_ref[j]));
          assert(diff <= 1);
          if (n > 1 && r == 1) {
            assert(bb.b[idx] == 0);
          }
        }
      }
    }

    // 3. from_mat_row_major
    std::vector<float> src_rm(static_cast<size_t>(k) * ld);
    for (int j = 0; j < k; j++) {
      for (int c = 0; c < n; c++) {
        src_rm[static_cast<size_t>(j) * ld + c] = f32[static_cast<size_t>(c) * k + j];
      }
    }
    std::vector<uint8_t> b_rm_storage(Kernel::BufferB::required_size(n, k, false) + 64, 0);
    std::vector<float> d_ref(n, -1.0f);
    std::vector<int8_t> row_ref(k);
    Kernel::BufferB bb_rm(n, k, b_rm_storage.data(), false);
    bb_rm.from_mat_row_major(src_rm.data(), ld, 0, 1);
    for (int c = 0; c < n; c++) {
      ref_quantize_row(f32.data() + c * k, row_ref.data(), &d_ref[c], k);
      float got_d = 0.0f;
      std::memcpy(&got_d, &bb_rm.d[c], sizeof(float));
      assert(std::memcmp(&got_d, &d_ref[c], sizeof(float)) == 0);
      for (int j = 0; j < k; j++) {
        int diff = std::abs(static_cast<int>(bb_rm.b[c * k + j]) - static_cast<int>(row_ref[j]));
        assert(diff <= 1);
        if (n > 1 && c == 1) {
          assert(bb_rm.b[c * k + j] == 0);
        }
      }
    }

    // 4. BufferB::to_mat dequantization parity
    std::vector<float> deq(static_cast<size_t>(n) * k, 0.0f);
    bb_rm.to_mat(deq.data(), 0, 1);
    for (int c = 0; c < n; c++) {
      float got_d = 0.0f;
      std::memcpy(&got_d, &bb_rm.d[c], sizeof(float));
      for (int j = 0; j < k; j++) {
        float ref_v = static_cast<float>(bb_rm.b[c * k + j]) * got_d;
        assert(std::memcmp(&deq[c * k + j], &ref_v, sizeof(float)) == 0);
      }
    }
  }

  // 5. Packed INT8 BufferB (n % PACK_SIZE_N == 0, k % PACK_SIZE_K == 0)
  const int packed_shapes[][2] = {{8, 32}, {8, 64}, {8, 96}, {16, 64}, {16, 128}, {24, 256}};
  for (const auto &sh : packed_shapes) {
    const int n = sh[0];
    const int k = sh[1];
    std::vector<float> f32 = make_test_matrix(n, k, 2500U + static_cast<uint32_t>(n * 17 + k));
    std::vector<ggml_bf16_t> bf16(static_cast<size_t>(n) * k);
    std::vector<float> bf16_f32(static_cast<size_t>(n) * k);
    for (size_t idx = 0; idx < f32.size(); idx++) {
      bf16[idx] = float_to_bf16(f32[idx]);
      bf16_f32[idx] = moe_kernel::bf16_to_fp32(bf16[idx]);
    }
    for (int j = 0; j < k; j++) {
      f32[k + j] = 0.0f;
      bf16[k + j] = float_to_bf16(0.0f);
      bf16_f32[k + j] = 0.0f;
    }

    // Packed BF16
    {
      std::vector<uint8_t> b_storage(Kernel::BufferB::required_size(n, k, true, 'n', true) + 64, 0);
      std::vector<int8_t> b_ref(static_cast<size_t>(n) * k, 0);
      std::vector<float> d_ref(n, 0.0f);
      Kernel::BufferB bb(n, k, b_storage.data(), true, 'n', true);
      bb.from_mat(bf16.data(), 0, 1, -1, true, true);
      for (int r = 0; r < n; r++) {
        ref_quantize_row(bf16_f32.data() + r * k, b_ref.data() + r * k, &d_ref[r], k);
        assert(std::memcmp(&bb.d[r], &d_ref[r], sizeof(float)) == 0);
        for (int j = 0; j < k; j++) {
          size_t split_n = static_cast<size_t>(r) / Kernel::PACK_SIZE_N;
          size_t n_idx = static_cast<size_t>(r) % Kernel::PACK_SIZE_N;
          size_t split_k = static_cast<size_t>(j) / Kernel::PACK_SIZE_K;
          size_t k_idx = static_cast<size_t>(j) % Kernel::PACK_SIZE_K;
          size_t idx = split_n * Kernel::PACK_SIZE_N * k + split_k * Kernel::PACK_SIZE_N * Kernel::PACK_SIZE_K +
                       n_idx * Kernel::PACK_SIZE_K + k_idx;
          int diff = std::abs(static_cast<int>(bb.b[idx]) - static_cast<int>(b_ref[r * k + j]));
          assert(diff <= 1);
          if (r == 1) assert(bb.b[idx] == 0);
        }
      }
    }

    // Packed FP32
    {
      std::vector<uint8_t> b_storage(Kernel::BufferB::required_size(n, k, true, 'n', true) + 64, 0);
      std::vector<int8_t> row_ref(k);
      std::vector<float> d_ref(n, 0.0f);
      Kernel::BufferB bb(n, k, b_storage.data(), true);
      bb.from_mat(f32.data(), 0, 1, -1, true);
      for (int r = 0; r < n; r++) {
        ref_quantize_row(f32.data() + r * k, row_ref.data(), &d_ref[r], k);
        assert(std::memcmp(&bb.d[r], &d_ref[r], sizeof(float)) == 0);
        for (int j = 0; j < k; j++) {
          size_t split_n = static_cast<size_t>(r) / Kernel::PACK_SIZE_N;
          size_t n_idx = static_cast<size_t>(r) % Kernel::PACK_SIZE_N;
          size_t split_k = static_cast<size_t>(j) / Kernel::PACK_SIZE_K;
          size_t k_idx = static_cast<size_t>(j) % Kernel::PACK_SIZE_K;
          size_t idx = split_n * Kernel::PACK_SIZE_N * k + split_k * Kernel::PACK_SIZE_N * Kernel::PACK_SIZE_K +
                       n_idx * Kernel::PACK_SIZE_K + k_idx;
          int diff = std::abs(static_cast<int>(bb.b[idx]) - static_cast<int>(row_ref[j]));
          assert(diff <= 1);
          if (r == 1) assert(bb.b[idx] == 0);
        }
      }
    }
  }
}

static inline int unpack_s4(int nib) { return (nib >= 8) ? (nib - 16) : nib; }

static void assert_int4_parity(const int8_t *got, const int8_t *ref, size_t bytes) {
  size_t exact = 0;
  const size_t total = bytes * 2;
  for (size_t i = 0; i < bytes; i++) {
    uint8_t g = static_cast<uint8_t>(got[i]);
    uint8_t r = static_cast<uint8_t>(ref[i]);
    int gh = (g >> 4) & 0xF;
    int rh = (r >> 4) & 0xF;
    int gl = g & 0xF;
    int rl = r & 0xF;
    int dh = std::abs(unpack_s4(gh) - unpack_s4(rh));
    int dl = std::abs(unpack_s4(gl) - unpack_s4(rl));
    assert(dh <= 1 && dl <= 1);
    if (gh == rh) exact++;
    if (gl == rl) exact++;
  }
  // At most 1-LSB difference on rare FP32 reciprocal rounding boundaries
  assert(exact * 1000 >= total * 995);
}

static void test_buffer_b_int4() {
  using Kernel = moe_kernel::GemmKernelInt4;
  const int shapes[][2] = {
      {8, 64}, {8, 128}, {16, 192}, {24, 256}, {32, 320},
  };
  for (const auto &sh : shapes) {
    const int n = sh[0];
    const int k = sh[1];
    std::vector<float> f32 = make_test_matrix(n, k, 3000U + static_cast<uint32_t>(n * 31 + k));
    if (n > 3) {
      for (int j = 0; j < k; j++) f32[3 * k + j] = 0.0f;  // zero row
    }
    std::vector<ggml_bf16_t> bf16(static_cast<size_t>(n) * k);
    std::vector<float> bf16_f32(static_cast<size_t>(n) * k);
    for (size_t idx = 0; idx < f32.size(); idx++) {
      bf16[idx] = float_to_bf16(f32[idx]);
      bf16_f32[idx] = moe_kernel::bf16_to_fp32(bf16[idx]);
    }

    // BF16 packed INT4
    std::vector<uint8_t> stor_bf16(Kernel::BufferB::required_size(n, k, true, 'n', true) + 64, 0);
    std::vector<int8_t> b_ref_bf16(static_cast<size_t>(n) * k / 2, 0);
    std::vector<float> d_ref_bf16(n, 0.0f);
    Kernel::BufferB bb_bf16(n, k, stor_bf16.data(), true);
    bb_bf16.from_mat(bf16.data(), 0, 1, -1, true);
    for (int r = 0; r < n; r++) {
      ref_quantize_int4_row(bf16_f32.data() + r * k, b_ref_bf16.data(), &d_ref_bf16[r], 0, r, k);
      assert(std::memcmp(&bb_bf16.d[r], &d_ref_bf16[r], sizeof(float)) == 0);
    }
    assert_int4_parity(reinterpret_cast<const int8_t *>(bb_bf16.b), b_ref_bf16.data(), b_ref_bf16.size());

    // FP32 packed INT4
    std::vector<uint8_t> stor_f32(Kernel::BufferB::required_size(n, k, true, 'n', true) + 64, 0);
    std::vector<int8_t> b_ref_f32(static_cast<size_t>(n) * k / 2, 0);
    std::vector<float> d_ref_f32(n, 0.0f);
    Kernel::BufferB bb_f32(n, k, stor_f32.data(), true);
    bb_f32.from_mat(f32.data(), 0, 1, -1, true);
    for (int r = 0; r < n; r++) {
      ref_quantize_int4_row(f32.data() + r * k, b_ref_f32.data(), &d_ref_f32[r], 0, r, k);
      assert(std::memcmp(&bb_f32.d[r], &d_ref_f32[r], sizeof(float)) == 0);
    }
    assert_int4_parity(reinterpret_cast<const int8_t *>(bb_f32.b), b_ref_f32.data(), b_ref_f32.size());
  }
}

static void test_apply_scale_all_overloads() {
  const int shapes[][4] = {
      {1, 1, 1, 0},   {3, 7, 11, 5},  {4, 15, 16, 3}, {5, 16, 20, 7},  {7, 17, 24, 0},
      {9, 31, 35, 4}, {17, 33, 40, 2}, {19, 67, 72, 9}, {23, 129, 140, 11},
  };
  for (const auto &s : shapes) {
    const int m = s[0];
    const int n = s[1];
    const int ldc = s[2];
    const int off = s[3];
    for (bool row_major : {true, false}) {
      const int total_alloc = (row_major ? (m + off) : (n + off)) * ldc + 32;
      const size_t a_bytes = static_cast<size_t>(m) * 64;
      const size_t b_bytes = static_cast<size_t>(n) * 64;
      std::vector<int8_t> a_buf(a_bytes, 0);
      std::vector<int8_t> b_buf(b_bytes, 0);
      std::vector<float> sa(m), sb(n);
      for (int i = 0; i < m; i++) sa[i] = 0.01f * static_cast<float>((i % 13) - 6);
      for (int j = 0; j < n; j++) sb[j] = 0.02f * static_cast<float>((j % 11) - 5);

      std::vector<int32_t> bc_raw(total_alloc + 16, 0);
      uintptr_t bc_addr = reinterpret_cast<uintptr_t>(bc_raw.data());
      int32_t *bc = reinterpret_cast<int32_t *>((bc_addr + 63U) & ~uintptr_t(63U));
      std::vector<float> c_got(total_alloc, -999.0f), c_ref(total_alloc, -999.0f);
      uint32_t rng = 4000U + static_cast<uint32_t>(m * 97 + n * 13 + (row_major ? 1 : 0));
      for (int i = 0; i < total_alloc; i++) {
        rng = rng * 1664525U + 1013904223U;
        bc[i] = static_cast<int32_t>(rng >> 16) - 32768;
      }

      moe_kernel::GemmKernelInt8::BufferA ba(m, 64, false);
      ba.d = sa.data();
      moe_kernel::GemmKernelInt8::BufferB bb(n, 64, false);
      bb.d = sb.data();

      auto assert_active_matches = [&](const std::vector<float> &got, const std::vector<float> &ref) {
        if (row_major) {
          for (int r = 0; r < m; r++) {
            for (int col = 0; col < n; col++) {
              size_t idx = static_cast<size_t>(r + off) * ldc + static_cast<size_t>(col + off);
              assert(std::memcmp(&got[idx], &ref[idx], sizeof(float)) == 0);
            }
          }
        } else {
          for (int col = 0; col < n; col++) {
            for (int r = 0; r < m; r++) {
              size_t idx = static_cast<size_t>(col + off) * ldc + static_cast<size_t>(r + off);
              assert(std::memcmp(&got[idx], &ref[idx], sizeof(float)) == 0);
            }
          }
        }
      };

      // Overload 1: 2D raw int32_t*
      moe_kernel::GemmKernelInt8::apply_scale(c_got.data(), ldc, &ba, &bb, bc, 0, m, 0, n, row_major, off, off);
      if (row_major) {
        for (int r = 0; r < m; r++) {
          for (int col = 0; col < n; col++) {
            size_t idx = static_cast<size_t>(r + off) * ldc + static_cast<size_t>(col + off);
            c_ref[idx] = (sa[r] * sb[col]) * static_cast<float>(bc[idx]);
          }
        }
      } else {
        for (int col = 0; col < n; col++) {
          for (int r = 0; r < m; r++) {
            size_t idx = static_cast<size_t>(col + off) * ldc + static_cast<size_t>(r + off);
            c_ref[idx] = (sa[r] * sb[col]) * static_cast<float>(bc[idx]);
          }
        }
      }
      assert_active_matches(c_got, c_ref);

      // Overload 2: 2D BufferC*
      std::fill(c_got.begin(), c_got.end(), -777.0f);
      moe_kernel::GemmKernelInt8::BufferC bc_wrap(std::max(m, n), ldc, bc, row_major);
      moe_kernel::GemmKernelInt8::apply_scale(c_got.data(), ldc, &ba, &bb, &bc_wrap, 0, m, 0, n, row_major, off, off);
      assert_active_matches(c_got, c_ref);

      // Overload 3 & 4: full & split block (for row-major with offset 0)
      if (row_major && off == 0 && ldc == n) {
        std::fill(c_got.begin(), c_got.end(), -555.0f);
        moe_kernel::GemmKernelInt8::apply_scale(m, n, c_got.data(), &ba, &bb, &bc_wrap);
        assert_active_matches(c_got, c_ref);

        std::fill(c_got.begin(), c_got.end(), -444.0f);
        const int blk = std::min(n, 7);
        const int nth = (n + blk - 1) / blk;
        for (int ith = 0; ith < nth; ith++) {
          moe_kernel::GemmKernelInt8::apply_scale(m, n, c_got.data(), &ba, &bb, &bc_wrap, ith, nth, blk, -1);
        }
        assert_active_matches(c_got, c_ref);
      }

      // Also test GemmKernelInt4::apply_scale overloads on the same data
      std::fill(c_got.begin(), c_got.end(), -333.0f);
      moe_kernel::GemmKernelInt4::BufferA ba4(m, 64, false);
      ba4.d = sa.data();
      moe_kernel::GemmKernelInt4::BufferB bb4(n, 64, false);
      bb4.d = sb.data();
      moe_kernel::GemmKernelInt4::apply_scale(c_got.data(), ldc, &ba4, &bb4, bc, 0, m, 0, n, row_major, off, off);
      assert_active_matches(c_got, c_ref);
      if (row_major && off == 0 && ldc == n) {
        std::fill(c_got.begin(), c_got.end(), -222.0f);
        moe_kernel::GemmKernelInt4::BufferC bc4_wrap(std::max(m, n), ldc, bc, row_major);
        moe_kernel::GemmKernelInt4::apply_scale(m, n, c_got.data(), &ba4, &bb4, &bc4_wrap);
        assert_active_matches(c_got, c_ref);
      }

      // Empty slice must be a no-op
      std::vector<float> sentinel(16, -123.0f);
      moe_kernel::GemmKernelInt8::apply_scale(sentinel.data(), 4, &ba, &bb, bc, 3, 3, 0, 4, true, 0, 0);
      moe_kernel::GemmKernelInt8::apply_scale(sentinel.data(), 4, &ba, &bb, bc, 0, 4, 2, 2, false, 0, 0);
      for (float v : sentinel) assert(v == -123.0f);
    }
  }
}

int main() {
  test_buffer_a_quant_dequant();
  test_buffer_b_int8();
  test_buffer_b_int4();
  test_apply_scale_all_overloads();
  std::printf("PASS: test_moe_kernel_int8_int4\n");
  return 0;
}
