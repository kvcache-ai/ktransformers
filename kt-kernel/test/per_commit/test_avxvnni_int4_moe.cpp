// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "operators/avx2/gptq_int4_avxvnni-moe.hpp"
#include "operators/avx2/rawint4_avxvnni-moe.hpp"

static uint16_t f32_to_bf16_rne(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  uint32_t rounding = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + rounding) >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

static float quantize_group_ref(const ggml_bf16_t* src, int gs, uint8_t* dst) {
  float absmax = 0.0f;
  for (int i = 0; i < gs; ++i) {
    absmax = std::max(absmax, std::fabs(bf16_to_f32(src[i])));
  }
  if (absmax == 0.0f) {
    std::memset(dst, 0x80, (size_t)gs);
    return 0.0f;
  }
  const float scale = absmax / 127.0f;
  const float inv = 1.0f / scale;
  for (int i = 0; i < gs; ++i) {
    int q = (int)std::lrint(bf16_to_f32(src[i]) * inv);
    q = std::clamp(q, -127, 127);
    dst[i] = (uint8_t)(((uint8_t)(int8_t)q) ^ 0x80);
  }
  return scale;
}

static int test_rawint4_avxvnni() {
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  struct Shape {
    int m, n, k, gs;
  };
  const Shape shapes[] = {
      {1, 13, 128, 32},   {1, 37, 256, 64},   {1, 128, 2048, 128}, {1, 64, 2560, 128},
      {2, 13, 128, 32},   {3, 37, 256, 64},   {4, 128, 2048, 128}, {5, 64, 256, 128},
      {7, 45, 512, 128},  {12, 128, 256, 64}, {13, 77, 2560, 128}, {16, 128, 512, 256},
  };

  for (const auto& s : shapes) {
    const int ng = s.k / s.gs;
    std::vector<uint8_t> src_w((size_t)s.n * (s.k / 2));
    std::vector<ggml_bf16_t> src_sc((size_t)s.n * ng);
    std::vector<ggml_bf16_t> a_bf16((size_t)s.m * s.k);
    for (auto& x : src_w) x = (uint8_t)(rng() & 0xFF);
    for (auto& x : src_sc) x = f32_to_bf16_rne(0.01f + std::fabs(dist(rng)) * 0.05f);
    for (auto& x : a_bf16) x = f32_to_bf16_rne(dist(rng));
    // Zero out an entire activation group on row 0 to exercise absmax == 0 skip path.
    if (s.m >= 2 && ng >= 2) {
      for (int kk = s.gs; kk < 2 * s.gs; ++kk) a_bf16[kk] = 0;
    }

    const size_t a_sz = avxvnni_rawint4::GemmKernelAVXVNNI256RawInt4::BufferA::required_size(s.m, s.k);
    const size_t b_sz =
        avxvnni_rawint4::GemmKernelAVXVNNI256RawInt4::BufferB::required_size(s.n, s.k, s.gs);
    const size_t c_sz = avxvnni_rawint4::GemmKernelAVXVNNI256RawInt4::BufferC::required_size(s.m, s.n);

    std::vector<uint8_t> a_mem(a_sz + 64, 0x5A);
    std::vector<uint8_t> b_mem(b_sz + 64, 0x5A);
    std::vector<uint8_t> c_mem(c_sz + 64, 0x5A);

    avxvnni_rawint4::GemmKernelAVXVNNI256RawInt4::BufferA ba(s.m, s.k, a_mem.data());
    avxvnni_rawint4::GemmKernelAVXVNNI256RawInt4::BufferB bb(s.n, s.k, s.gs, b_mem.data());
    avxvnni_rawint4::GemmKernelAVXVNNI256RawInt4::BufferC bc(s.m, s.n, c_mem.data());
    ba.from_mat(s.m, a_bf16.data(), 0, 1);

    // Verify vectorized from_raw_mat bit-exact against scalar unpack across 2 partitions.
    bb.from_raw_mat(src_w.data(), src_sc.data(), 0, 2);
    bb.from_raw_mat(src_w.data(), src_sc.data(), 1, 2);
    for (int ni = 0; ni < s.n; ++ni) {
      for (int g = 0; g < ng; ++g) {
        int sum = 0;
        for (int kk = 0; kk < s.gs; kk += 2) {
          uint8_t packed = src_w[(size_t)ni * (s.k / 2) + (g * s.gs + kk) / 2];
          int8_t v0 = (int8_t)((packed & 0x0F) - 8);
          int8_t v1 = (int8_t)(((packed >> 4) & 0x0F) - 8);
          if (bb.qweight_s8[(size_t)ni * s.k + g * s.gs + kk] != v0 ||
              bb.qweight_s8[(size_t)ni * s.k + g * s.gs + kk + 1] != v1) {
            std::fprintf(stderr, "rawint4 from_raw_mat weight mismatch\n");
            return 1;
          }
          sum += v0 + v1;
        }
        if (bb.weight_sums[(size_t)ni * ng + g] != (int16_t)sum) {
          std::fprintf(stderr, "rawint4 from_raw_mat weight_sums mismatch\n");
          return 2;
        }
        float sc_ref = bf16_to_f32(src_sc[(size_t)ni * ng + g]);
        if (bb.scales[(size_t)ni * ng + g] != sc_ref) {
          std::fprintf(stderr, "rawint4 from_raw_mat scale mismatch\n");
          return 3;
        }
      }
    }

    avxvnni_rawint4::gemm_rawint4_avxvnni256(s.m, s.n, s.k, ba, bb, bc, 0, 1);

    // Guard bytes after BufferC must remain untouched.
    for (size_t i = c_sz; i < c_sz + 64; ++i) {
      if (c_mem[i] != 0x5A) {
        std::fprintf(stderr, "rawint4 BufferC overrun\n");
        return 4;
      }
    }

    // Compare against scalar group-wise reference.
    std::vector<uint8_t> a_u8((size_t)s.gs);
    for (int mi = 0; mi < s.m; ++mi) {
      std::vector<float> ref_row(s.n, 0.0f);
      for (int g = 0; g < ng; ++g) {
        const float asc = quantize_group_ref(a_bf16.data() + (size_t)mi * s.k + g * s.gs, s.gs, a_u8.data());
        if (asc == 0.0f) continue;
        for (int ni = 0; ni < s.n; ++ni) {
          int dot = 0;
          for (int kk = 0; kk < s.gs; ++kk) {
            int w = (int)bb.qweight_s8[(size_t)ni * s.k + g * s.gs + kk];
            dot += (int)a_u8[kk] * w;
          }
          dot -= 128 * (int)bb.weight_sums[(size_t)ni * ng + g];
          ref_row[ni] += (float)dot * asc * bb.scales[(size_t)ni * ng + g];
        }
      }
      for (int ni = 0; ni < s.n; ++ni) {
        const float got = bc.data[(size_t)mi * s.n + ni];
        const float err = std::fabs(got - ref_row[ni]);
        const float tol = 2e-5f + 1e-5f * std::fabs(ref_row[ni]);
        if (!std::isfinite(got) || err > tol) {
          std::fprintf(stderr, "rawint4 mismatch m=%d n=%d k=%d gs=%d (%d,%d): got=%.6g ref=%.6g err=%.3e\n", s.m,
                       s.n, s.k, s.gs, mi, ni, got, ref_row[ni], err);
          return 5;
        }
      }
    }
  }
  return 0;
}

static int test_gptq_int4_avxvnni() {
  std::mt19937 rng(54321);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  struct Shape {
    int m, n, k, gs;
  };
  const Shape shapes[] = {
      {1, 13, 128, 32},   {1, 37, 256, 64},   {1, 128, 2048, 128}, {1, 64, 2560, 128},
      {2, 13, 128, 32},   {3, 37, 256, 64},   {4, 128, 2048, 128}, {5, 64, 256, 128},
      {7, 45, 512, 128},  {12, 128, 256, 64}, {13, 77, 2560, 128}, {16, 128, 512, 256},
  };

  for (const auto& s : shapes) {
    const int ng = s.k / s.gs;
    const int kp = s.k / 8;
    const int group_packed = s.gs / 8;
    std::vector<uint32_t> src_qw((size_t)kp * s.n);
    std::vector<float> src_sc((size_t)ng * s.n);
    std::vector<ggml_bf16_t> a_bf16((size_t)s.m * s.k);
    for (auto& x : src_qw) x = (uint32_t)rng();
    for (auto& x : src_sc) x = 0.01f + std::fabs(dist(rng)) * 0.05f;
    for (auto& x : a_bf16) x = f32_to_bf16_rne(dist(rng));
    if (s.m >= 2 && ng >= 2) {
      for (int kk = s.gs; kk < 2 * s.gs; ++kk) a_bf16[kk] = 0;
    }

    const size_t a_sz = avxvnni::GemmKernelAVXVNNI256GPTQInt4::BufferA::required_size(s.m, s.k);
    const size_t b_sz = avxvnni::GemmKernelAVXVNNI256GPTQInt4::BufferB::required_size(s.n, s.k, s.gs);
    const size_t c_sz = avxvnni::GemmKernelAVXVNNI256GPTQInt4::BufferC::required_size(s.m, s.n);

    std::vector<uint8_t> a_mem(a_sz + 64, 0x5A);
    std::vector<uint8_t> b_mem(b_sz + 64, 0x5A);
    std::vector<uint8_t> c_mem(c_sz + 64, 0x5A);

    avxvnni::GemmKernelAVXVNNI256GPTQInt4::BufferA ba(s.m, s.k, a_mem.data());
    avxvnni::GemmKernelAVXVNNI256GPTQInt4::BufferB bb(s.n, s.k, s.gs, b_mem.data());
    avxvnni::GemmKernelAVXVNNI256GPTQInt4::BufferC bc(s.m, s.n, c_mem.data());
    ba.from_mat(s.m, a_bf16.data(), 0, 1);

    // Verify vectorized from_mat bit-exact across 2 partitions.
    bb.from_mat(src_qw.data(), src_sc.data(), 0, 2);
    bb.from_mat(src_qw.data(), src_sc.data(), 1, 2);
    for (int ni = 0; ni < s.n; ++ni) {
      for (int g = 0; g < ng; ++g) {
        int sum = 0;
        for (int kr = 0; kr < group_packed; ++kr) {
          uint32_t packed = src_qw[(size_t)(g * group_packed + kr) * s.n + ni];
          for (int nib = 0; nib < 8; ++nib) {
            int8_t v = (int8_t)(((packed >> (nib * 4)) & 0xF) - 8);
            if (bb.qweight_s8[(size_t)ni * s.k + g * s.gs + kr * 8 + nib] != v) {
              std::fprintf(stderr, "gptq from_mat weight mismatch\n");
              return 11;
            }
            sum += v;
          }
        }
        if (bb.weight_sums[(size_t)g * s.n + ni] != (int16_t)sum) {
          std::fprintf(stderr, "gptq from_mat weight_sums mismatch\n");
          return 12;
        }
      }
    }

    avxvnni::gemm_gptq_sym_int4_avxvnni256(s.m, s.n, s.k, ba, bb, bc, 0, 1);

    for (size_t i = c_sz; i < c_sz + 64; ++i) {
      if (c_mem[i] != 0x5A) {
        std::fprintf(stderr, "gptq BufferC overrun\n");
        return 13;
      }
    }

    std::vector<uint8_t> a_u8((size_t)s.gs);
    for (int mi = 0; mi < s.m; ++mi) {
      std::vector<float> ref_row(s.n, 0.0f);
      for (int g = 0; g < ng; ++g) {
        const float asc = quantize_group_ref(a_bf16.data() + (size_t)mi * s.k + g * s.gs, s.gs, a_u8.data());
        if (asc == 0.0f) continue;
        for (int ni = 0; ni < s.n; ++ni) {
          int dot = 0;
          for (int kk = 0; kk < s.gs; ++kk) {
            int w = (int)bb.qweight_s8[(size_t)ni * s.k + g * s.gs + kk];
            dot += (int)a_u8[kk] * w;
          }
          dot -= 128 * (int)bb.weight_sums[(size_t)g * s.n + ni];
          ref_row[ni] += (float)dot * asc * bb.scales[(size_t)g * s.n + ni];
        }
      }
      for (int ni = 0; ni < s.n; ++ni) {
        const float got = bc.data[(size_t)mi * s.n + ni];
        const float err = std::fabs(got - ref_row[ni]);
        const float tol = 2e-5f + 1e-5f * std::fabs(ref_row[ni]);
        if (!std::isfinite(got) || err > tol) {
          std::fprintf(stderr, "gptq mismatch m=%d n=%d k=%d gs=%d (%d,%d): got=%.6g ref=%.6g err=%.3e\n", s.m, s.n,
                       s.k, s.gs, mi, ni, got, ref_row[ni], err);
          return 14;
        }
      }
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  bool has_avx2 = false, has_avxvnni = false, has_fma = false;
  if (argc > 1) {
    has_avx2 = std::atoi(argv[1]) != 0;
    has_avxvnni = std::atoi(argv[2]) != 0;
    has_fma = std::atoi(argv[3]) != 0;
  }
  if (!has_avx2 || !has_avxvnni || !has_fma) {
    std::puts("SKIP: requires AVX2 + AVX-VNNI + FMA");
    return 0;
  }
  int rc = test_rawint4_avxvnni();
  if (rc != 0) return rc;
  rc = test_gptq_int4_avxvnni();
  if (rc != 0) return rc;
  std::puts("PASS: test_avxvnni_int4_moe");
  return 0;
}
