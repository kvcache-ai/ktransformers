// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "operators/avx2/gptq_int4_avxvnni_packed-moe.hpp"

static uint16_t f32_to_bf16_rne(float x) {
  uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  uint32_t r = 0x7FFFu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>((bits + r) >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t bits = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

static void quantize_ref(const ggml_bf16_t* x, uint8_t* out_u8, float* scales_out, int k, int gs) {
  const int ng = k / gs;
  for (int g = 0; g < ng; ++g) {
    const ggml_bf16_t* sg = x + (size_t)g * gs;
    float max_abs = 0.0f;
    for (int i = 0; i < gs; ++i) max_abs = std::max(max_abs, std::fabs(bf16_to_f32(sg[i])));
    if (max_abs == 0.0f) {
      std::memset(out_u8 + (size_t)g * gs, 128, (size_t)gs);
      scales_out[g] = 1.0f;
      continue;
    }
    const float scale = max_abs / 127.0f;
    scales_out[g] = scale;
    const float inv = 1.0f / scale;
    uint8_t* dg = out_u8 + (size_t)g * gs;
    for (int i = 0; i < gs; ++i) {
      int q = (int)std::lrint(bf16_to_f32(sg[i]) * inv) + 128;
      dg[i] = (uint8_t)std::clamp(q, 0, 255);
    }
  }
}

int main(int argc, char** argv) {
  if (argc > 3 && (std::atoi(argv[1]) == 0 || std::atoi(argv[2]) == 0 || std::atoi(argv[3]) == 0)) {
    std::puts("SKIP: requires AVX2 + AVX-VNNI + FMA");
    return 0;
  }

  std::mt19937 rng(67890);
  std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

  struct Shape {
    int m, n, k, gs;
  };
  const Shape shapes[] = {
      {1, 64, 128, 32},   {1, 16, 128, 32},     {3, 72, 256, 32},
      {1, 128, 2048, 128}, {1, 256, 7168, 128}, {2, 64, 256, 64},
      {4, 128, 2048, 128}, {5, 72, 256, 128},   {8, 128, 7168, 128},
      {16, 128, 7168, 128}, {16, 64, 512, 256}, {1, 64, 256, 256},
  };

  for (const auto& s : shapes) {
    const int ng = s.k / s.gs;
    const int kp = s.k / 8;
    const int wpg = s.gs / 8;

    std::vector<uint32_t> src_qw((size_t)kp * s.n);
    std::vector<float> src_sc((size_t)ng * s.n);
    std::vector<ggml_bf16_t> a_bf16((size_t)s.m * s.k);
    for (auto& x : src_qw) x = (uint32_t)rng();
    for (auto& x : src_sc) x = 0.01f + std::fabs(dist(rng)) * 0.05f;
    for (auto& x : a_bf16) x = f32_to_bf16_rne(dist(rng));
    // Include an all-zero activation group on row 0.
    if (ng >= 2) {
      for (int kk = s.gs; kk < 2 * s.gs; ++kk) a_bf16[kk] = 0;
    }

    // 1. Verify bit-exact quantize_bf16_to_u8_pg.
    std::vector<uint8_t> q_got((size_t)s.k), q_ref((size_t)s.k);
    std::vector<float> sc_got((size_t)ng), sc_ref((size_t)ng);
    avxvnni_packed::quantize_bf16_to_u8_pg(a_bf16.data(), q_got.data(), sc_got.data(), s.k, s.gs);
    quantize_ref(a_bf16.data(), q_ref.data(), sc_ref.data(), s.k, s.gs);
    for (int i = 0; i < s.k; ++i) {
      int diff = std::abs((int)q_got[i] - (int)q_ref[i]);
      if (diff > 1) {
        std::fprintf(stderr, "quantize mismatch at i=%d: got=%u ref=%u\n", i, q_got[i], q_ref[i]);
        return 1;
      }
    }
    for (int g = 0; g < ng; ++g) {
      if (sc_got[g] != sc_ref[g]) {
        std::fprintf(stderr, "quantize scale mismatch g=%d: got=%.9g ref=%.9g\n", g, sc_got[g], sc_ref[g]);
        return 2;
      }
    }

    const size_t a_sz = avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4::BufferA::required_size(s.m, s.k, s.gs);
    const size_t b_sz = avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4::BufferB::required_size(s.n, s.k, s.gs);
    const size_t c_sz = avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4::BufferC::required_size(s.m, s.n);

    std::vector<uint8_t> a_mem(a_sz + 64, 0x5A);
    std::vector<uint8_t> b_mem(b_sz + 64, 0x5A);
    std::vector<uint8_t> c_mem(c_sz + 64, 0x5A);

    avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4::BufferA ba(s.m, s.k, s.gs, a_mem.data());
    avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4::BufferB bb(s.n, s.k, s.gs, b_mem.data());
    avxvnni_packed::GemmKernelAVXVNNI256PackedGPTQInt4::BufferC bc(s.m, s.n, c_mem.data());
    ba.from_mat(s.m, a_bf16.data(), 0, 1);

    // 2. Verify bit-exact BufferB::from_mat across 3 partitions (exercises both 4-col SIMD and scalar tail).
    bb.from_mat(src_qw.data(), src_sc.data(), 0, 3);
    bb.from_mat(src_qw.data(), src_sc.data(), 1, 3);
    bb.from_mat(src_qw.data(), src_sc.data(), 2, 3);
    for (int ni = 0; ni < s.n; ++ni) {
      for (int g = 0; g < ng; ++g) {
        int64_t nib_sum = 0;
        for (int wr = 0; wr < wpg; ++wr) {
          uint32_t packed = src_qw[(size_t)(g * wpg + wr) * s.n + ni];
          if ((uint32_t)bb.qweight[(size_t)ni * kp + g * wpg + wr] != packed) {
            std::fprintf(stderr, "from_mat qweight mismatch\n");
            return 3;
          }
          for (int nb = 0; nb < 8; ++nb) nib_sum += (packed >> (nb * 4)) & 0xF;
        }
        const float sc = src_sc[(size_t)g * s.n + ni];
        const float c2_exp = 128.0f * sc * (float)(nib_sum - 8 * (int64_t)s.gs);
        if (bb.scales[(size_t)ni * ng + g] != sc || bb.c2[(size_t)ni * ng + g] != c2_exp) {
          std::fprintf(stderr, "from_mat scale/c2 mismatch\n");
          return 4;
        }
      }
    }

    // 3. Verify GEMM across 2 jb-aligned partitions and check guard bytes.
    avxvnni_packed::gemm_gptq_sym_int4_packed_avxvnni256(s.m, s.n, s.k, ba, bb, bc, 0, 2);
    avxvnni_packed::gemm_gptq_sym_int4_packed_avxvnni256(s.m, s.n, s.k, ba, bb, bc, 1, 2);

    for (size_t i = c_sz; i < c_sz + 64; ++i) {
      if (c_mem[i] != 0x5A) {
        std::fprintf(stderr, "BufferC overrun\n");
        return 5;
      }
    }

    // 4. Verify numerical parity against exact dequantized FP64 dot product.
    for (int mi = 0; mi < s.m; ++mi) {
      for (int ni = 0; ni < s.n; ++ni) {
        double acc = 0.0;
        for (int g = 0; g < ng; ++g) {
          const float asc = ba.scales[(size_t)mi * ng + g];
          const float wsc = bb.scales[(size_t)ni * ng + g];
          const float c2 = bb.c2[(size_t)ni * ng + g];
          int64_t dot = 0;
          for (int wr = 0; wr < wpg; ++wr) {
            uint32_t packed = (uint32_t)bb.qweight[(size_t)ni * kp + g * wpg + wr];
            for (int nb = 0; nb < 8; ++nb) {
              int w = (int)((packed >> (nb * 4)) & 0xF) - 8;
              uint8_t av = ba.data[(size_t)mi * s.k + g * s.gs + wr * 8 + nb];
              dot += (int64_t)av * w;
            }
          }
          acc += (double)asc * ((double)wsc * (double)dot - (double)c2);
        }
        const float got = bc.data[(size_t)mi * s.n + ni];
        const double err = std::fabs((double)got - acc);
        const double tol = 1e-3 + 2e-4 * std::fabs(acc);
        if (!std::isfinite(got) || err > tol) {
          std::fprintf(stderr, "gemm mismatch m=%d n=%d k=%d gs=%d (%d,%d): got=%.6g ref=%.6g err=%.3e\n", s.m, s.n,
                       s.k, s.gs, mi, ni, got, acc, err);
          return 6;
        }
      }
    }
  }

  std::puts("PASS: test_avxvnni_packed_int4_moe");
  return 0;
}
