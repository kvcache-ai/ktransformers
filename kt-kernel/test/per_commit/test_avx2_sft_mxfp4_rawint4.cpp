// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "operators/avx2/sft_mxfp4-moe.hpp"
#include "operators/avx2/sft_rawint4-moe.hpp"

#if defined(__AVX2__) && defined(__FMA__)
namespace {

static uint16_t f32_to_bf16_rne(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  uint32_t r = 0x7FFFu + ((b >> 16) & 1u);
  return static_cast<uint16_t>((b + r) >> 16);
}

static float bf16_to_f32(uint16_t h) {
  uint32_t b = static_cast<uint32_t>(h) << 16;
  float f;
  std::memcpy(&f, &b, 4);
  return f;
}

static float decode_mxfp4_nibble(uint8_t nib) {
  uint16_t h = static_cast<uint16_t>(avx2::GemmKernelAVX2MXFP4::fp4_bf16_lo[nib]) |
               (static_cast<uint16_t>(avx2::GemmKernelAVX2MXFP4::fp4_bf16_hi[nib]) << 8);
  return bf16_to_f32(h);
}

static int test_dx_kernels() {
  std::mt19937 rng(4242);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const float e8m0_vals[8] = {0.0625f, 0.125f, 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f};

  struct Shape {
    int m, n, k;
  };
  const Shape shapes[] = {
      {1, 17, 32},   {2, 65, 96},    {3, 128, 64},   {4, 300, 128},  {5, 19, 96},
      {6, 131, 64},  {7, 64, 128},   {8, 257, 96},   {13, 300, 128}, {16, 128, 64},
  };

  // 1. MXFP4 sft_dx_mxfp4 (overwrite + accumulate + multi-thread split + guard bytes)
  for (const auto& s : shapes) {
    const int ng = s.k / 32;
    avx2::GemmKernelAVX2MXFP4::BufferB wb;
    wb.k_group_size = 32;
    std::vector<uint8_t> b((size_t)s.n * (s.k / 2));
    std::vector<float> d((size_t)s.n * ng);
    for (auto& x : b) x = uint8_t(rng() & 0xFF);
    for (auto& x : d) x = e8m0_vals[rng() & 7];
    wb.b = b.data();
    wb.d = d.data();

    std::vector<float> dy((size_t)s.m * s.n);
    for (auto& x : dy) x = dist(rng);

    const size_t csz = (size_t)s.m * s.k * sizeof(float);
    std::vector<uint8_t> dx_mem(csz + 64, 0x5A);
    float* dx = reinterpret_cast<float*>(dx_mem.data());

    // Multi-thread split (nth = 2) with accumulate = false, then accumulate = true (2x check).
    for (int acc = 0; acc < 2; ++acc) {
      avx2::sft_dx_mxfp4(s.m, s.n, s.k, dy.data(), wb, dx, 0, 2, acc != 0);
      avx2::sft_dx_mxfp4(s.m, s.n, s.k, dy.data(), wb, dx, 1, 2, acc != 0);
    }
    for (size_t i = csz; i < csz + 64; ++i) {
      if (dx_mem[i] != 0x5A) {
        std::fprintf(stderr, "MXFP4 dX overrun m=%d n=%d k=%d\n", s.m, s.n, s.k);
        return 1;
      }
    }
    for (int mi = 0; mi < s.m; ++mi) {
      for (int g = 0; g < ng; ++g) {
        for (int o = 0; o < 32; ++o) {
          const int kk = g * 32 + o;
          double sum = 0.0;
          for (int ni = 0; ni < s.n; ++ni) {
            uint8_t byte = b[(size_t)ni * (s.k / 2) + g * 16 + o / 2];
            uint8_t nib = (o & 1) ? (byte >> 4) : (byte & 0x0F);
            double wv = double(decode_mxfp4_nibble(nib)) * double(d[(size_t)ni * ng + g]);
            sum += double(dy[(size_t)mi * s.n + ni]) * wv;
          }
          const float got = dx[(size_t)mi * s.k + kk];
          const double ref = 2.0 * sum;
          const double err = std::fabs(double(got) - ref);
          const double tol = 1e-4 + 2e-5 * std::fabs(ref);
          if (!std::isfinite(got) || err > tol) {
            std::fprintf(stderr, "MXFP4 dX mismatch m=%d n=%d k=%d (%d,%d): got=%.6g ref=%.6g err=%.3e\n", s.m, s.n,
                         s.k, mi, kk, got, ref, err);
            return 2;
          }
        }
      }
    }
  }

  // 2. RAWINT4 sft_dx_rawint4 (overwrite + accumulate + multi-thread split + guard bytes)
  for (const auto& s : shapes) {
    const int ng = s.k / 32;
    avx2::GemmKernelAVX2RawInt4::BufferB wb;
    wb.k_group_size = 32;
    std::vector<uint8_t> b((size_t)s.n * (s.k / 2));
    std::vector<float> d((size_t)s.n * ng);
    for (auto& x : b) x = uint8_t(rng() & 0xFF);
    for (auto& x : d) x = 0.01f + 0.05f * std::fabs(dist(rng));
    wb.b = b.data();
    wb.d = d.data();

    std::vector<float> dy((size_t)s.m * s.n);
    for (auto& x : dy) x = dist(rng);

    const size_t csz = (size_t)s.m * s.k * sizeof(float);
    std::vector<uint8_t> dx_mem(csz + 64, 0x5A);
    float* dx = reinterpret_cast<float*>(dx_mem.data());

    for (int acc = 0; acc < 2; ++acc) {
      avx2::sft_rawint4::sft_dx_rawint4(s.m, s.n, s.k, dy.data(), wb, dx, 0, 2, acc != 0);
      avx2::sft_rawint4::sft_dx_rawint4(s.m, s.n, s.k, dy.data(), wb, dx, 1, 2, acc != 0);
    }
    for (size_t i = csz; i < csz + 64; ++i) {
      if (dx_mem[i] != 0x5A) {
        std::fprintf(stderr, "RAWINT4 dX overrun m=%d n=%d k=%d\n", s.m, s.n, s.k);
        return 3;
      }
    }
    for (int mi = 0; mi < s.m; ++mi) {
      for (int g = 0; g < ng; ++g) {
        for (int o = 0; o < 32; ++o) {
          const int kk = g * 32 + o;
          double sum = 0.0;
          for (int ni = 0; ni < s.n; ++ni) {
            uint8_t byte = b[(size_t)ni * (s.k / 2) + g * 16 + o / 2];
            int wq = ((o & 1) ? (byte >> 4) : (byte & 0x0F)) - 8;
            double wv = double(wq) * double(d[(size_t)ni * ng + g]);
            sum += double(dy[(size_t)mi * s.n + ni]) * wv;
          }
          const float got = dx[(size_t)mi * s.k + kk];
          const double ref = 2.0 * sum;
          const double err = std::fabs(double(got) - ref);
          const double tol = 1e-4 + 2e-5 * std::fabs(ref);
          if (!std::isfinite(got) || err > tol) {
            std::fprintf(stderr, "RAWINT4 dX mismatch m=%d n=%d k=%d (%d,%d): got=%.6g ref=%.6g err=%.3e\n", s.m, s.n,
                         s.k, mi, kk, got, ref, err);
            return 4;
          }
        }
      }
    }
  }
  return 0;
}

template <bool IsRawInt4>
static int test_lora_dense_kernels() {
  std::mt19937 rng(IsRawInt4 ? 9002 : 9001);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  const float scale = 0.375f;

  const int ms[] = {1, 3, 7, 13};
  const int ns[] = {19, 64, 131};
  const int rs[] = {1, 3, 5, 8, 11, 16, 23};

  for (int m : ms) {
    for (int k : ns) {
      for (int r : rs) {
        const int nth = 3;
        std::vector<ggml_bf16_t> x((size_t)m * k), a((size_t)r * k);
        std::vector<float> g((size_t)m * k), bt((size_t)r * k), u((size_t)m * r), v((size_t)m * r);
        for (auto& t : x) t = f32_to_bf16_rne(dist(rng));
        for (auto& t : a) t = f32_to_bf16_rne(dist(rng));
        for (auto& t : g) t = dist(rng);
        for (auto& t : bt) t = dist(rng);
        for (auto& t : u) t = dist(rng);
        for (auto& t : v) t = dist(rng);

        // 1. sft_gemm_x_at
        {
          std::vector<float> out((size_t)m * r + 16, 123.0f);
          for (int ith = 0; ith < nth; ++ith) {
            if constexpr (IsRawInt4) avx2::sft_rawint4::sft_gemm_x_at(m, k, r, x.data(), k, a.data(), scale, out.data(), ith, nth);
            else avx2::sft_gemm_x_at(m, k, r, x.data(), k, a.data(), scale, out.data(), ith, nth);
          }
          for (int mi = 0; mi < m; ++mi)
            for (int j = 0; j < r; ++j) {
              double ref = 0.0;
              for (int ki = 0; ki < k; ++ki) ref += double(bf16_to_f32(x[(size_t)mi * k + ki])) * double(bf16_to_f32(a[(size_t)j * k + ki]));
              ref *= scale;
              if (std::fabs(double(out[(size_t)mi * r + j]) - ref) > 1e-4 + 2e-5 * std::fabs(ref)) return 10;
            }
          for (size_t i = (size_t)m * r; i < out.size(); ++i)
            if (out[i] != 123.0f) return 11;
        }

        // 2. sft_gemm_g_bt
        {
          std::vector<float> out((size_t)m * r + 16, 123.0f);
          for (int ith = 0; ith < nth; ++ith) {
            if constexpr (IsRawInt4) avx2::sft_rawint4::sft_gemm_g_bt(m, k, r, g.data(), bt.data(), out.data(), ith, nth);
            else avx2::sft_gemm_g_bt(m, k, r, g.data(), bt.data(), out.data(), ith, nth);
          }
          for (int mi = 0; mi < m; ++mi)
            for (int j = 0; j < r; ++j) {
              double ref = 0.0;
              for (int ni = 0; ni < k; ++ni) ref += double(g[(size_t)mi * k + ni]) * double(bt[(size_t)j * k + ni]);
              if (std::fabs(double(out[(size_t)mi * r + j]) - ref) > 1e-4 + 2e-5 * std::fabs(ref)) return 12;
            }
          for (size_t i = (size_t)m * r; i < out.size(); ++i)
            if (out[i] != 123.0f) return 13;
        }

        // 3. sft_gemm_u_bt_acc
        {
          std::vector<float> out((size_t)m * k + 16, 0.25f);
          for (int ith = 0; ith < nth; ++ith) {
            if constexpr (IsRawInt4) avx2::sft_rawint4::sft_gemm_u_bt_acc(m, r, k, u.data(), bt.data(), scale, out.data(), ith, nth);
            else avx2::sft_gemm_u_bt_acc(m, r, k, u.data(), bt.data(), scale, out.data(), ith, nth);
          }
          for (int mi = 0; mi < m; ++mi)
            for (int ni = 0; ni < k; ++ni) {
              double ref = 0.25;
              for (int j = 0; j < r; ++j) ref += double(scale) * double(u[(size_t)mi * r + j]) * double(bt[(size_t)j * k + ni]);
              if (std::fabs(double(out[(size_t)mi * k + ni]) - ref) > 1e-4 + 2e-5 * std::fabs(ref)) return 14;
            }
          for (size_t i = (size_t)m * k; i < out.size(); ++i)
            if (out[i] != 0.25f) return 15;
        }

        // 4. sft_gemm_v_a_acc
        {
          std::vector<float> out((size_t)m * k + 16, 0.25f);
          for (int ith = 0; ith < nth; ++ith) {
            if constexpr (IsRawInt4) avx2::sft_rawint4::sft_gemm_v_a_acc(m, r, k, v.data(), a.data(), scale, out.data(), ith, nth);
            else avx2::sft_gemm_v_a_acc(m, r, k, v.data(), a.data(), scale, out.data(), ith, nth);
          }
          for (int mi = 0; mi < m; ++mi)
            for (int ki = 0; ki < k; ++ki) {
              double ref = 0.25;
              for (int j = 0; j < r; ++j) ref += double(scale) * double(v[(size_t)mi * r + j]) * double(bf16_to_f32(a[(size_t)j * k + ki]));
              if (std::fabs(double(out[(size_t)mi * k + ki]) - ref) > 1e-4 + 2e-5 * std::fabs(ref)) return 16;
            }
          for (size_t i = (size_t)m * k; i < out.size(); ++i)
            if (out[i] != 0.25f) return 17;
        }

        // 5. sft_gemm_gt_u_acc
        {
          std::vector<float> out((size_t)k * r + 16, 0.5f);
          for (int ith = 0; ith < nth; ++ith) {
            if constexpr (IsRawInt4) avx2::sft_rawint4::sft_gemm_gt_u_acc(m, k, r, g.data(), u.data(), scale, out.data(), ith, nth);
            else avx2::sft_gemm_gt_u_acc(m, k, r, g.data(), u.data(), scale, out.data(), ith, nth);
          }
          for (int ni = 0; ni < k; ++ni)
            for (int j = 0; j < r; ++j) {
              double ref = 0.5;
              for (int mi = 0; mi < m; ++mi) ref += double(scale) * double(g[(size_t)mi * k + ni]) * double(u[(size_t)mi * r + j]);
              if (std::fabs(double(out[(size_t)ni * r + j]) - ref) > 1e-4 + 2e-5 * std::fabs(ref)) return 18;
            }
          for (size_t i = (size_t)k * r; i < out.size(); ++i)
            if (out[i] != 0.5f) return 19;
        }

        // 6. sft_gemm_vt_x_acc
        {
          std::vector<float> out((size_t)r * k + 16, 0.5f);
          for (int ith = 0; ith < nth; ++ith) {
            if constexpr (IsRawInt4) avx2::sft_rawint4::sft_gemm_vt_x_acc(m, r, k, v.data(), x.data(), k, scale, out.data(), ith, nth);
            else avx2::sft_gemm_vt_x_acc(m, r, k, v.data(), x.data(), k, scale, out.data(), ith, nth);
          }
          for (int j = 0; j < r; ++j)
            for (int ki = 0; ki < k; ++ki) {
              double ref = 0.5;
              for (int mi = 0; mi < m; ++mi) ref += double(scale) * double(v[(size_t)mi * r + j]) * double(bf16_to_f32(x[(size_t)mi * k + ki]));
              if (std::fabs(double(out[(size_t)j * k + ki]) - ref) > 1e-4 + 2e-5 * std::fabs(ref)) return 20;
            }
          for (size_t i = (size_t)r * k; i < out.size(); ++i)
            if (out[i] != 0.5f) return 21;
        }
      }
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && (std::atoi(argv[1]) == 0 || std::atoi(argv[2]) == 0)) {
    std::puts("SKIP: requires AVX2 + FMA");
    return 0;
  }
  if (int rc = test_dx_kernels()) return rc;
  if (int rc = test_lora_dense_kernels<false>()) return rc;
  if (int rc = test_lora_dense_kernels<true>()) return rc;
  std::puts("PASS: test_avx2_sft_mxfp4_rawint4");
  return 0;
}
#else
int main() {
  std::puts("SKIP: requires AVX2 + FMA");
  return 0;
}
#endif
