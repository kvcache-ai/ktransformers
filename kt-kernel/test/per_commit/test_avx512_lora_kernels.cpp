// SPDX-License-Identifier: Apache-2.0
// Standalone correctness, tail-handling, and guard-byte test for
// kt-kernel/operators/amx/la/avx_kernels.hpp (AVX-512 BF16 LoRA kernels).

#define CPUINFER_BACKEND_H

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "llama.cpp/ggml-impl.h"
#include "operators/amx/la/avx_kernels.hpp"

namespace {

constexpr uint8_t kGuardByte = 0xA5;

struct GuardedBuf {
  std::vector<uint8_t> raw;
  size_t offset = 0;

  void alloc(size_t bytes) {
    offset = 64;
    raw.assign(offset + bytes + 64, kGuardByte);
  }
  void* data() { return raw.data() + offset; }
  void check_guards(const char* label) const {
    for (size_t i = 0; i < offset; i++) {
      if (raw[i] != kGuardByte) {
        std::fprintf(stderr, "FAIL %s: pre-guard corrupted at byte %zu\n", label, i);
        std::exit(1);
      }
    }
  }
  void check_post_guards(size_t bytes, const char* label) const {
    for (size_t i = offset + bytes; i < raw.size(); i++) {
      if (raw[i] != kGuardByte) {
        std::fprintf(stderr, "FAIL %s: post-guard corrupted at byte %zu (wrote past %zu)\n", label, i - offset,
                     bytes);
        std::exit(1);
      }
    }
  }
};

static inline double bf16_to_f64(ggml_bf16_t v) {
  return static_cast<double>(GGML_BF16_TO_FP32(v));
}

static inline ggml_bf16_t f32_to_bf16(float v) { return GGML_FP32_TO_BF16(v); }

static inline void check_close_f64(double got, double ref, double atol, double rtol, const char* ctx, int idx) {
  if (!std::isfinite(got) || std::fabs(got - ref) > atol + rtol * std::fabs(ref)) {
    std::fprintf(stderr, "FAIL %s[%d]: got=%.8f ref=%.8f diff=%.3e\n", ctx, idx, got, ref, std::fabs(got - ref));
    std::exit(1);
  }
}

void test_bf16_matmul_and_backward() {
  const int Ts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13};
  const int Rs[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17, 23};
  const int Ks[] = {0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128};

  for (int T : Ts) {
    for (int R : Rs) {
      for (int K : Ks) {
        std::vector<ggml_bf16_t> inp(std::max(1, T * K));
        std::vector<ggml_bf16_t> w(std::max(1, R * K));
        for (size_t i = 0; i < inp.size(); i++) inp[i] = f32_to_bf16(((int)(i % 11) - 5) * 0.125f);
        for (size_t i = 0; i < w.size(); i++) w[i] = f32_to_bf16(((int)((i * 3) % 9) - 4) * 0.125f);

        const size_t out_bytes = static_cast<size_t>(std::max(1, T * R)) * sizeof(float);
        GuardedBuf out_fwd, out_bwd;
        out_fwd.alloc(out_bytes);
        out_bwd.alloc(out_bytes);
        std::vector<float> got_fwd(std::max(1, T * R), 12345.0f);
        std::vector<float> got_bwd(std::max(1, T * R), -54321.0f);
        std::memcpy(out_fwd.data(), got_fwd.data(), out_bytes);
        std::memcpy(out_bwd.data(), got_bwd.data(), out_bytes);

        avx::lora_bf16_matmul_t4r4(inp.data(), w.data(), static_cast<float*>(out_fwd.data()), T, K, R);
        avx::lora_backward_matmul_transposed(inp.data(), w.data(), static_cast<float*>(out_bwd.data()), T, K, R);

        out_fwd.check_guards("bf16_matmul_t4r4");
        out_bwd.check_guards("lora_backward_matmul_transposed");
        if (T > 0 && R > 0) {
          out_fwd.check_post_guards(out_bytes, "bf16_matmul_t4r4");
          out_bwd.check_post_guards(out_bytes, "lora_backward_matmul_transposed");
          std::memcpy(got_fwd.data(), out_fwd.data(), out_bytes);
          std::memcpy(got_bwd.data(), out_bwd.data(), out_bytes);
          for (int t = 0; t < T; t++) {
            for (int r = 0; r < R; r++) {
              double ref = 0.0;
              for (int k = 0; k < K; k++) {
                ref += bf16_to_f64(inp[static_cast<size_t>(t) * K + k]) *
                       bf16_to_f64(w[static_cast<size_t>(r) * K + k]);
              }
              check_close_f64(got_fwd[static_cast<size_t>(t) * R + r], ref, 1e-4, 1e-4, "bf16_matmul_t4r4",
                              t * R + r);
              check_close_f64(got_bwd[static_cast<size_t>(t) * R + r], ref, 1e-4, 1e-4, "lora_bwd_mm_trans",
                              t * R + r);
            }
          }
        }
      }
    }
  }
}

void test_fp32_bf16_fused_add() {
  const int Ts[] = {0, 1, 2, 3, 4, 5, 6, 7, 9};
  const int Rs[] = {1, 3, 15, 16, 17, 31, 32, 33, 48};
  const int Os[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17, 25};
  const float scale = 0.375f;

  for (int T : Ts) {
    for (int R : Rs) {
      for (int O : Os) {
        std::vector<float> inter(std::max(1, T * R));
        std::vector<ggml_bf16_t> w(std::max(1, O * R));
        std::vector<ggml_bf16_t> init_out(std::max(1, T * O));
        for (size_t i = 0; i < inter.size(); i++) inter[i] = ((int)(i % 13) - 6) * 0.0625f;
        for (size_t i = 0; i < w.size(); i++) w[i] = f32_to_bf16(((int)((i * 5) % 7) - 3) * 0.125f);
        for (size_t i = 0; i < init_out.size(); i++) init_out[i] = f32_to_bf16(((int)(i % 5) - 2) * 0.25f);

        const size_t out_bytes = static_cast<size_t>(std::max(1, T * O)) * sizeof(ggml_bf16_t);
        GuardedBuf buf;
        buf.alloc(out_bytes);
        std::memcpy(buf.data(), init_out.data(), out_bytes);

        avx::lora_fp32_bf16_fused_add(inter.data(), w.data(), static_cast<ggml_bf16_t*>(buf.data()), T, R, O, scale);

        buf.check_guards("fused_add");
        if (T > 0 && O > 0) {
          buf.check_post_guards(out_bytes, "fused_add");
          std::vector<ggml_bf16_t> got(T * O);
          std::memcpy(got.data(), buf.data(), out_bytes);
          for (int t = 0; t < T; t++) {
            for (int o = 0; o < O; o++) {
              double acc = 0.0;
              for (int r = 0; r < R; r++) {
                acc += static_cast<double>(inter[static_cast<size_t>(t) * R + r]) *
                       bf16_to_f64(w[static_cast<size_t>(o) * R + r]);
              }
              double init_v = bf16_to_f64(init_out[static_cast<size_t>(t) * O + o]);
              double ref = init_v + static_cast<double>(scale) * acc;
              check_close_f64(bf16_to_f64(got[static_cast<size_t>(t) * O + o]), ref, 2e-2, 1e-2, "fused_add",
                              t * O + o);
            }
          }
        }
      }
    }
  }
}

void test_fp32_bf16_fused_add_wt_and_transposed() {
  const int Ts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 16, 17};
  const int Rs[] = {1, 3, 4, 5, 7, 16, 17};
  const int Os[] = {1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 99};
  const float scale = -0.25f;

  for (int T : Ts) {
    for (int R : Rs) {
      for (int O : Os) {
        std::vector<float> inter(std::max(1, T * R));
        std::vector<ggml_bf16_t> wt(std::max(1, R * O));
        std::vector<ggml_bf16_t> init_out(std::max(1, T * O));
        for (size_t i = 0; i < inter.size(); i++) inter[i] = ((int)(i % 9) - 4) * 0.0625f;
        for (size_t i = 0; i < wt.size(); i++) wt[i] = f32_to_bf16(((int)((i * 7) % 9) - 4) * 0.125f);
        for (size_t i = 0; i < init_out.size(); i++) init_out[i] = f32_to_bf16(((int)(i % 7) - 3) * 0.25f);

        const size_t out_bytes = static_cast<size_t>(std::max(1, T * O)) * sizeof(ggml_bf16_t);
        GuardedBuf buf_wt, buf_tr;
        buf_wt.alloc(out_bytes);
        buf_tr.alloc(out_bytes);
        std::memcpy(buf_wt.data(), init_out.data(), out_bytes);
        std::memcpy(buf_tr.data(), init_out.data(), out_bytes);

        avx::lora_fp32_bf16_fused_add_wt(inter.data(), wt.data(), static_cast<ggml_bf16_t*>(buf_wt.data()), T, R, O,
                                         scale);
        avx::lora_fp32_bf16_fused_add_transposed(inter.data(), wt.data(), static_cast<ggml_bf16_t*>(buf_tr.data()), T,
                                                 R, O, scale);

        buf_wt.check_guards("fused_add_wt");
        buf_tr.check_guards("fused_add_transposed");
        if (T > 0 && O > 0) {
          buf_wt.check_post_guards(out_bytes, "fused_add_wt");
          buf_tr.check_post_guards(out_bytes, "fused_add_transposed");
          std::vector<ggml_bf16_t> got_wt(T * O), got_tr(T * O);
          std::memcpy(got_wt.data(), buf_wt.data(), out_bytes);
          std::memcpy(got_tr.data(), buf_tr.data(), out_bytes);
          for (int t = 0; t < T; t++) {
            for (int o = 0; o < O; o++) {
              double acc = 0.0;
              for (int r = 0; r < R; r++) {
                acc += static_cast<double>(inter[static_cast<size_t>(t) * R + r]) *
                       bf16_to_f64(wt[static_cast<size_t>(r) * O + o]);
              }
              double init_v = bf16_to_f64(init_out[static_cast<size_t>(t) * O + o]);
              double ref = init_v + static_cast<double>(scale) * acc;
              check_close_f64(bf16_to_f64(got_wt[static_cast<size_t>(t) * O + o]), ref, 2e-2, 1e-2, "fused_add_wt",
                              t * O + o);
              check_close_f64(bf16_to_f64(got_tr[static_cast<size_t>(t) * O + o]), ref, 2e-2, 1e-2,
                              "fused_add_transposed", t * O + o);
            }
          }
        }
      }
    }
  }
}

void test_transpose_lora_weight() {
  const int Os[] = {1, 7, 15, 16, 17, 31, 32, 33, 65};
  const int Rs[] = {1, 7, 15, 16, 17, 33};
  for (int O : Os) {
    for (int R : Rs) {
      std::vector<ggml_bf16_t> src(O * R);
      for (size_t i = 0; i < src.size(); i++) src[i] = static_cast<ggml_bf16_t>((i * 37 + 13) & 0xFFFF);
      const size_t bytes = static_cast<size_t>(O * R) * sizeof(ggml_bf16_t);
      GuardedBuf dst;
      dst.alloc(bytes);
      avx::transpose_lora_weight(src.data(), static_cast<ggml_bf16_t*>(dst.data()), O, R);
      dst.check_guards("transpose_lora_weight");
      dst.check_post_guards(bytes, "transpose_lora_weight");
      std::vector<ggml_bf16_t> got(O * R);
      std::memcpy(got.data(), dst.data(), bytes);
      for (int r = 0; r < R; r++) {
        for (int o = 0; o < O; o++) {
          uint16_t g = got[static_cast<size_t>(r) * O + o];
          uint16_t e = src[static_cast<size_t>(o) * R + r];
          if (g != e) {
            std::fprintf(stderr, "FAIL transpose_lora_weight (%d,%d) r=%d o=%d: got=0x%04x exp=0x%04x\n", O, R, r, o,
                         g, e);
            std::exit(1);
          }
        }
      }
    }
  }
}

void test_backward_du_rank8() {
  const int Ts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 16};
  const int Os[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 255, 256, 257, 273, 512, 529};
  for (int T : Ts) {
    for (int O : Os) {
      std::vector<float> grad(std::max(1, T * O));
      std::vector<ggml_bf16_t> w(std::max(1, 8 * O));
      for (size_t i = 0; i < grad.size(); i++) grad[i] = ((int)(i % 17) - 8) * 0.03125f;
      for (size_t i = 0; i < w.size(); i++) w[i] = f32_to_bf16(((int)((i * 3) % 11) - 5) * 0.0625f);

      const size_t out_bytes = static_cast<size_t>(std::max(1, T * 8)) * sizeof(float);
      GuardedBuf buf;
      buf.alloc(out_bytes);
      std::vector<float> got(std::max(1, T * 8), -999.0f);
      std::memcpy(buf.data(), got.data(), out_bytes);

      avx::lora_backward_du_rank8_matmat(grad.data(), w.data(), static_cast<float*>(buf.data()), T, O);
      buf.check_guards("du_rank8");
      if (T > 0 && O > 0) {
        buf.check_post_guards(out_bytes, "du_rank8");
        std::memcpy(got.data(), buf.data(), out_bytes);
        for (int t = 0; t < T; t++) {
          for (int r = 0; r < 8; r++) {
            double ref = 0.0;
            for (int o = 0; o < O; o++) {
              ref += static_cast<double>(grad[static_cast<size_t>(t) * O + o]) *
                     bf16_to_f64(w[static_cast<size_t>(r) * O + o]);
            }
            check_close_f64(got[static_cast<size_t>(t) * 8 + r], ref, 1e-4, 1e-4, "du_rank8", t * 8 + r);
          }
        }
      }
    }
  }
}

void test_backward_dx_rank8() {
  const int Ts[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 11};
  const int Hs[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 65};
  const float scale = 0.625f;

  for (int T : Ts) {
    for (int H : Hs) {
      std::vector<float> du(std::max(1, T * 8));
      std::vector<ggml_bf16_t> a(std::max(1, 8 * H));
      std::vector<float> init_dx(std::max(1, T * H));
      for (size_t i = 0; i < du.size(); i++) du[i] = ((int)(i % 9) - 4) * 0.125f;
      for (size_t i = 0; i < a.size(); i++) a[i] = f32_to_bf16(((int)((i * 5) % 7) - 3) * 0.125f);
      for (size_t i = 0; i < init_dx.size(); i++) init_dx[i] = ((int)(i % 5) - 2) * 0.25f;

      const size_t out_bytes = static_cast<size_t>(std::max(1, T * H)) * sizeof(float);
      GuardedBuf buf;
      buf.alloc(out_bytes);
      std::memcpy(buf.data(), init_dx.data(), out_bytes);

      avx::lora_backward_dx_rank8_matmat(du.data(), a.data(), static_cast<float*>(buf.data()), T, H, scale);
      buf.check_guards("dx_rank8");
      if (T > 0 && H > 0) {
        buf.check_post_guards(out_bytes, "dx_rank8");
        std::vector<float> got(T * H);
        std::memcpy(got.data(), buf.data(), out_bytes);
        for (int t = 0; t < T; t++) {
          for (int h = 0; h < H; h++) {
            double acc = 0.0;
            for (int r = 0; r < 8; r++) {
              acc += static_cast<double>(du[static_cast<size_t>(t) * 8 + r]) *
                     bf16_to_f64(a[static_cast<size_t>(r) * H + h]);
            }
            double ref = static_cast<double>(init_dx[static_cast<size_t>(t) * H + h]) + static_cast<double>(scale) * acc;
            check_close_f64(got[static_cast<size_t>(t) * H + h], ref, 1e-4, 1e-4, "dx_rank8", t * H + h);
          }
        }
      }
    }
  }
}

void test_backward_dx_rank8_columns_indexed() {
  const int cases[][4] = {
      {5, 33, 0, 33},   {5, 33, 3, 29},   {7, 65, 7, 55}, {4, 17, 15, 17},
      {3, 16, 5, 5},    {0, 32, 0, 16},   {6, 49, 11, 48},
  };
  const float scale = 0.375f;

  for (const auto& c : cases) {
    const int T = c[0], H = c[1], cb = c[2], ce = c[3];
    const int total_rows = std::max(1, T + 5);
    std::vector<float> du(std::max(1, T * 8));
    std::vector<ggml_bf16_t> a(8 * H);
    std::vector<int> row_idx(std::max(1, T));
    for (int t = 0; t < T; t++) row_idx[t] = (t * 3 + 2) % total_rows;
    for (size_t i = 0; i < du.size(); i++) du[i] = ((int)(i % 9) - 4) * 0.125f;
    for (size_t i = 0; i < a.size(); i++) a[i] = f32_to_bf16(((int)((i * 5) % 7) - 3) * 0.125f);

    std::vector<float> init_dx(total_rows * H);
    for (size_t i = 0; i < init_dx.size(); i++) init_dx[i] = ((int)(i % 11) - 5) * 0.125f;
    std::vector<float> ref_dx = init_dx;

    const size_t out_bytes = init_dx.size() * sizeof(float);
    GuardedBuf buf;
    buf.alloc(out_bytes);
    std::memcpy(buf.data(), init_dx.data(), out_bytes);

    avx::lora_backward_dx_rank8_columns_indexed(du.data(), a.data(), row_idx.data(), static_cast<float*>(buf.data()),
                                                T, H, cb, ce, scale);
    buf.check_guards("dx_rank8_cols_indexed");
    buf.check_post_guards(out_bytes, "dx_rank8_cols_indexed");

    for (int t = 0; t < T; t++) {
      int dst_r = row_idx[t];
      for (int k = cb; k < ce; k++) {
        double acc = 0.0;
        for (int r = 0; r < 8; r++) {
          acc += static_cast<double>(du[static_cast<size_t>(t) * 8 + r]) *
                 bf16_to_f64(a[static_cast<size_t>(r) * H + k]);
        }
        ref_dx[static_cast<size_t>(dst_r) * H + k] += static_cast<float>(static_cast<double>(scale) * acc);
      }
    }

    std::vector<float> got(init_dx.size());
    std::memcpy(got.data(), buf.data(), out_bytes);
    for (size_t i = 0; i < got.size(); i++) {
      check_close_f64(got[i], ref_dx[i], 1e-4, 1e-4, "dx_rank8_cols_indexed", static_cast<int>(i));
    }
  }
}

void test_backward_da_rank8() {
  const int Ts[] = {0, 1, 2, 5, 9};
  const int Hs[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 65};
  const float scale = 0.25f;

  for (int T : Ts) {
    for (int H : Hs) {
      for (bool accumulate : {false, true}) {
        for (bool use_idx : {false, true}) {
          std::vector<ggml_bf16_t> inp(std::max(1, (T + 3) * H));
          std::vector<float> du(std::max(1, T * 8));
          std::vector<int> idx(std::max(1, T));
          for (int t = 0; t < T; t++) idx[t] = (t * 2 + 1) % std::max(1, T + 3);
          for (size_t i = 0; i < inp.size(); i++) inp[i] = f32_to_bf16(((int)(i % 7) - 3) * 0.125f);
          for (size_t i = 0; i < du.size(); i++) du[i] = ((int)(i % 9) - 4) * 0.125f;

          std::vector<float> init_da(std::max(1, 8 * H));
          for (size_t i = 0; i < init_da.size(); i++) init_da[i] = ((int)(i % 5) - 2) * 0.25f;

          const size_t out_bytes = init_da.size() * sizeof(float);
          GuardedBuf buf;
          buf.alloc(out_bytes);
          std::memcpy(buf.data(), init_da.data(), out_bytes);

          avx::lora_backward_da_rank8_matmat(inp.data(), use_idx ? idx.data() : nullptr, du.data(),
                                             static_cast<float*>(buf.data()), T, H, scale, accumulate);
          buf.check_guards("da_rank8");
          if (H > 0) {
            buf.check_post_guards(out_bytes, "da_rank8");
            std::vector<float> got(init_da.size());
            std::memcpy(got.data(), buf.data(), out_bytes);
            for (int r = 0; r < 8; r++) {
              for (int h = 0; h < H; h++) {
                double ref = accumulate ? static_cast<double>(init_da[static_cast<size_t>(r) * H + h]) : 0.0;
                for (int t = 0; t < T; t++) {
                  int sr = use_idx ? idx[t] : t;
                  ref += static_cast<double>(du[static_cast<size_t>(t) * 8 + r]) * static_cast<double>(scale) *
                         bf16_to_f64(inp[static_cast<size_t>(sr) * H + h]);
                }
                check_close_f64(got[static_cast<size_t>(r) * H + h], ref, 1e-4, 1e-4, "da_rank8", r * H + h);
              }
            }
          }
        }
      }
    }
  }
}

template <typename GradT>
void test_backward_db_rank8_typed(const char* name) {
  constexpr bool kIsBf16 = std::is_same<GradT, ggml_bf16_t>::value;
  const int Ts[] = {0, 1, 2, 3, 4, 5, 8, 11};
  const int Os[] = {0, 1, 7, 15, 16, 17, 31, 32, 33, 47, 49};
  const float scale = -0.375f;

  for (int T : Ts) {
    for (int O : Os) {
      for (bool accumulate : {false, true}) {
        std::vector<float> u(std::max(1, T * 8));
        std::vector<GradT> grad(std::max(1, T * O));
        std::vector<float> init_db(std::max(1, 8 * O));
        for (size_t i = 0; i < u.size(); i++) u[i] = ((int)(i % 9) - 4) * 0.125f;
        for (size_t i = 0; i < grad.size(); i++) {
          float v = ((int)((i * 5) % 7) - 3) * 0.125f;
          if constexpr (kIsBf16) grad[i] = f32_to_bf16(v);
          else grad[i] = v;
        }
        for (size_t i = 0; i < init_db.size(); i++) init_db[i] = ((int)(i % 5) - 2) * 0.25f;

        const size_t out_bytes = init_db.size() * sizeof(float);
        GuardedBuf buf;
        buf.alloc(out_bytes);
        std::memcpy(buf.data(), init_db.data(), out_bytes);

        if constexpr (kIsBf16) {
          avx::lora_backward_db_rank8_matmat_bf16(u.data(), grad.data(), static_cast<float*>(buf.data()), T, O, scale,
                                                  accumulate);
        } else {
          avx::lora_backward_db_rank8_matmat(u.data(), grad.data(), static_cast<float*>(buf.data()), T, O, scale,
                                             accumulate);
        }
        buf.check_guards(name);
        if (O > 0) {
          buf.check_post_guards(out_bytes, name);
          std::vector<float> got(init_db.size());
          std::memcpy(got.data(), buf.data(), out_bytes);
          for (int o = 0; o < O; o++) {
            for (int r = 0; r < 8; r++) {
              double ref = accumulate ? static_cast<double>(init_db[static_cast<size_t>(o) * 8 + r]) : 0.0;
              for (int t = 0; t < T; t++) {
                double gv = kIsBf16 ? bf16_to_f64(grad[static_cast<size_t>(t) * O + o])
                                    : static_cast<double>(grad[static_cast<size_t>(t) * O + o]);
                ref += static_cast<double>(u[static_cast<size_t>(t) * 8 + r]) * static_cast<double>(scale) * gv;
              }
              check_close_f64(got[static_cast<size_t>(o) * 8 + r], ref, 1e-4, 1e-4, name, o * 8 + r);
            }
          }
        }
      }
    }
  }
}

}  // namespace

int main() {
  test_bf16_matmul_and_backward();
  test_fp32_bf16_fused_add();
  test_fp32_bf16_fused_add_wt_and_transposed();
  test_transpose_lora_weight();
  test_backward_du_rank8();
  test_backward_dx_rank8();
  test_backward_dx_rank8_columns_indexed();
  test_backward_da_rank8();
  test_backward_db_rank8_typed<float>("db_rank8_fp32");
  test_backward_db_rank8_typed<ggml_bf16_t>("db_rank8_bf16");
  std::printf("PASS test_avx512_lora_kernels (all 10 test groups)\n");
  return 0;
}
