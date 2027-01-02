// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "operators/amx/la/bf16_dweight.hpp"

namespace {

void* alloc64(size_t bytes) {
  void* ptr = nullptr;
  if (posix_memalign(&ptr, 64, bytes) != 0 || ptr == nullptr) {
    std::abort();
  }
  return ptr;
}

uint16_t bf16_bits(ggml_bf16_t x) {
  uint16_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  return u;
}

ggml_bf16_t bf16_from_bits(uint16_t u) {
  ggml_bf16_t x;
  std::memcpy(&x, &u, sizeof(u));
  return x;
}

ggml_bf16_t fp32_to_bf16_rne(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return bf16_from_bits(static_cast<uint16_t>((u >> 16) | 0x0040u));
  }
  const uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
  return bf16_from_bits(static_cast<uint16_t>((u + rounding) >> 16));
}

float bf16_to_fp32(ggml_bf16_t x) {
  const uint32_t u = static_cast<uint32_t>(bf16_bits(x)) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

void test_pack_transposed_bit_exact() {
  using K = amx::BF16DWeightKernel;
  struct Config {
    int rows;
    int stride;
    int routes;
    int scol;
  };
  const Config configs[] = {
      {32, 32, 1, 0},    {32, 32, 2, 0},    {32, 32, 7, 0},    {32, 32, 8, 0},    {32, 32, 9, 0},
      {32, 32, 15, 0},   {32, 32, 16, 0},   {32, 32, 17, 0},   {32, 32, 31, 0},   {32, 32, 32, 0},
      {32, 32, 33, 0},   {32, 32, 63, 0},   {32, 32, 64, 0},   {32, 32, 65, 0},   {17, 37, 32, 2},
      {23, 39, 19, 3},   {1, 32, 5, 1},     {32, 37, 32, 2},   {32, 35, 32, 1},   {32, 2048, 65, 17},
  };

  for (const auto& cfg : configs) {
    const int pk = K::padded_k(cfg.routes);
    std::vector<ggml_bf16_t> src(static_cast<size_t>(cfg.routes) * cfg.stride);
    for (size_t i = 0; i < src.size(); ++i) {
      src[i] = bf16_from_bits(static_cast<uint16_t>((i * 1315423911u + 17u) & 0x3fffu));
    }

    std::vector<ggml_bf16_t> ref_a(K::M_STEP * pk, bf16_from_bits(0));
    for (int kk = 0; kk < cfg.routes; ++kk) {
      for (int r = 0; r < cfg.rows; ++r) {
        ref_a[r * pk + kk] = src[static_cast<size_t>(kk) * cfg.stride + cfg.scol + r];
      }
    }

    auto* ref_b = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(K::N_STEP) * pk * sizeof(ggml_bf16_t)));
    std::memset(ref_b, 0, static_cast<size_t>(K::N_STEP) * pk * sizeof(ggml_bf16_t));
    for (int kb = 0; kb < pk; kb += K::K_STEP) {
      const int vk = std::min(K::K_STEP, cfg.routes - kb);
      for (int r = 0; r < cfg.rows; ++r) {
        for (int kk = 0; kk < vk; ++kk) {
          ref_b[static_cast<size_t>(kb) * K::N_STEP + r * K::K_STEP + kk] =
              src[static_cast<size_t>(kb + kk) * cfg.stride + cfg.scol + r];
        }
      }
      amx::transpose_16x16_32bit(reinterpret_cast<__m512i*>(ref_b + static_cast<size_t>(kb) * K::N_STEP));
      amx::transpose_16x16_32bit(reinterpret_cast<__m512i*>(ref_b + static_cast<size_t>(kb) * K::N_STEP + 16 * 32));
    }

    auto* ba_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(K::M_STEP) * pk * sizeof(ggml_bf16_t)));
    auto* bb_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(K::N_STEP) * pk * sizeof(ggml_bf16_t)));
    std::memset(ba_mem, 0xA5, static_cast<size_t>(K::M_STEP) * pk * sizeof(ggml_bf16_t));
    std::memset(bb_mem, 0x5A, static_cast<size_t>(K::N_STEP) * pk * sizeof(ggml_bf16_t));

    K::BufferA ba(K::M_STEP, pk, ba_mem);
    K::BufferB bb(K::N_STEP, pk, bb_mem);
    K::pack_a_transposed(ba, src.data(), cfg.stride, cfg.scol, cfg.rows, cfg.routes, 0);
    K::pack_b_transposed(bb, src.data(), cfg.stride, cfg.scol, cfg.rows, cfg.routes, 0);

    for (int r = 0; r < K::M_STEP; ++r) {
      for (int kk = 0; kk < pk; ++kk) {
        const auto* p = ba.get_submat(ba.max_m, pk, 0, (kk / K::K_STEP) * K::K_STEP);
        assert(bf16_bits(p[r * K::K_STEP + (kk % K::K_STEP)]) == bf16_bits(ref_a[r * pk + kk]));
      }
    }
    for (int kb = 0; kb < pk; kb += K::K_STEP) {
      const auto* act = reinterpret_cast<const uint16_t*>(bb.get_submat(bb.n, pk, 0, kb));
      const auto* exp = reinterpret_cast<const uint16_t*>(ref_b + static_cast<size_t>(kb) * K::N_STEP);
      for (int i = 0; i < K::N_STEP * K::K_STEP; ++i) {
        assert(act[i] == exp[i]);
      }
    }

    std::free(ref_b);
    std::free(ba_mem);
    std::free(bb_mem);
  }
}

void test_end_to_end_multiply_and_store() {
  using K = amx::BF16DWeightKernel;
  K::configure_worker();

  const int route_cases[] = {1, 7, 31, 32, 33, 65, 97};
  for (int routes : route_cases) {
    const int stride = 96;
    const int scol = 5;
    const int pk = K::padded_k(routes);
    std::vector<ggml_bf16_t> a_mat(static_cast<size_t>(routes) * stride);
    std::vector<ggml_bf16_t> b_mat(static_cast<size_t>(routes) * stride);
    for (size_t i = 0; i < a_mat.size(); ++i) {
      a_mat[i] = fp32_to_bf16_rne(static_cast<float>(static_cast<int>((i * 7 + 3) % 19) - 9) * 0.125f);
      b_mat[i] = fp32_to_bf16_rne(static_cast<float>(static_cast<int>((i * 11 + 5) % 17) - 8) * 0.125f);
    }

    auto* ba_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(K::M_STEP) * pk * sizeof(ggml_bf16_t)));
    auto* bb_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(K::N_STEP) * pk * sizeof(ggml_bf16_t)));
    K::BufferA ba(K::M_STEP, pk, ba_mem);
    K::BufferB bb(K::N_STEP, pk, bb_mem);

    K::pack_a_transposed(ba, a_mat.data(), stride, scol, 32, routes, 0);
    K::pack_b_transposed(bb, b_mat.data(), stride, scol, 32, routes, 0);
    alignas(64) float c[K::M_STEP * K::N_STEP];
    K::multiply(pk, c, ba, bb, 0, 0);

    for (int m = 0; m < 32; ++m) {
      for (int n = 0; n < 32; ++n) {
        float ref = 0.0f;
        for (int k = 0; k < routes; ++k) {
          ref += bf16_to_fp32(a_mat[static_cast<size_t>(k) * stride + scol + m]) *
                 bf16_to_fp32(b_mat[static_cast<size_t>(k) * stride + scol + n]);
        }
        assert(std::fabs(c[m * 32 + n] - ref) == 0.0f);
      }
    }

    std::free(ba_mem);
    std::free(bb_mem);
  }
}

void test_store_bf16_tails_and_guards() {
  using K = amx::BF16DWeightKernel;
  const int shapes[][2] = {{32, 32}, {32, 17}, {32, 16}, {32, 15}, {32, 1}, {17, 29}, {31, 7}};
  for (const auto& sh : shapes) {
    const int rows = sh[0];
    const int cols = sh[1];
    const int stride = cols + 13;
    const float scale = -0.25f;
    std::vector<float> src(K::M_STEP * K::N_STEP, 0.0f);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        src[r * K::N_STEP + c] = (c == 0 && (r % 2 == 0)) ? 0.0f : static_cast<float>((r * 7 + c * 3) % 23 - 11);
      }
    }

    for (bool acc : {false, true}) {
      constexpr uint16_t kGuard = 0xBEEFu;
      std::vector<ggml_bf16_t> out(static_cast<size_t>(rows) * stride, bf16_from_bits(kGuard));
      std::vector<ggml_bf16_t> ref = out;
      if (acc) {
        for (int r = 0; r < rows; ++r) {
          for (int c = 0; c < cols; ++c) {
            const auto init = fp32_to_bf16_rne(static_cast<float>((r + c) % 13 - 6) * 0.5f);
            out[static_cast<size_t>(r) * stride + c] = init;
            ref[static_cast<size_t>(r) * stride + c] = init;
          }
        }
      }
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          float v = src[r * K::N_STEP + c] * scale + 0.0f;
          if (acc) v += bf16_to_fp32(ref[static_cast<size_t>(r) * stride + c]) + 0.0f;
          ref[static_cast<size_t>(r) * stride + c] = fp32_to_bf16_rne(v);
        }
      }
      K::store_bf16(src.data(), out.data(), stride, rows, cols, acc, scale);
      for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
          assert(bf16_bits(out[static_cast<size_t>(r) * stride + c]) ==
                 bf16_bits(ref[static_cast<size_t>(r) * stride + c]));
        }
        for (int c = cols; c < stride; ++c) {
          assert(bf16_bits(out[static_cast<size_t>(r) * stride + c]) == kGuard);
        }
      }
    }
  }
}

void test_store_bf16_packed_tile_exact() {
  using K = amx::BF16DWeightKernel;
  using BB = K::BufferB;
  constexpr int N = 160;
  constexpr int Kdim = 96;

  auto* ref_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(N) * Kdim * sizeof(ggml_bf16_t)));
  auto* act_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(N) * Kdim * sizeof(ggml_bf16_t)));
  {
    BB bb_ref(N, Kdim, ref_mem);
    std::vector<ggml_bf16_t> mat(static_cast<size_t>(N) * Kdim);
    for (size_t i = 0; i < mat.size(); ++i) {
      mat[i] = fp32_to_bf16_rne(static_cast<float>(static_cast<int>(i % 97) - 48) * 0.0625f);
    }
    bb_ref.from_mat(mat.data(), 0, 1);
  }
  BB bb_act(N, Kdim, act_mem);
  std::vector<float> tile_src(K::M_STEP * K::N_STEP);
  for (int nb = 0; nb < N; nb += 32) {
    for (int kb = 0; kb < Kdim; kb += 32) {
      for (int r = 0; r < 32; ++r) {
        for (int c = 0; c < 32; ++c) {
          tile_src[r * 32 + c] =
              static_cast<float>(static_cast<int>(((nb + c) * Kdim + (kb + r)) % 97) - 48) * 0.0625f;
        }
      }
      K::store_bf16_packed_tile(tile_src.data(), bb_act.b, N, Kdim, nb, kb, false, 1.0f);
    }
  }
  for (int i = 0; i < N * Kdim; ++i) {
    assert(bf16_bits(ref_mem[i]) == bf16_bits(act_mem[i]));
  }

  auto* fb_mem = static_cast<ggml_bf16_t*>(alloc64(static_cast<size_t>(N) * Kdim * sizeof(ggml_bf16_t)));
  std::memcpy(fb_mem, act_mem, static_cast<size_t>(N) * Kdim * sizeof(ggml_bf16_t));
  for (int r = 0; r < 32; ++r) {
    for (int c = 0; c < 32; ++c) {
      tile_src[r * 32 + c] = static_cast<float>(static_cast<int>((r * 31 + c * 17) % 53) - 26) * 0.125f;
    }
  }
  {
    const int nb = 32;
    const int kb = 64;
    const int nb_blk = (nb / BB::N_BLOCK) * BB::N_BLOCK;
    const int n_within = nb - nb_blk;
    const int n_blk_sz = std::min(BB::N_BLOCK, N - nb_blk);
    const int kb_blk = (kb / BB::K_BLOCK) * BB::K_BLOCK;
    const int k_within = kb - kb_blk;
    const int k_blk_sz = std::min(BB::K_BLOCK, Kdim - kb_blk);
    ggml_bf16_t* td = fb_mem + static_cast<size_t>(nb_blk) * Kdim + static_cast<size_t>(kb_blk) * n_blk_sz +
                      static_cast<size_t>(n_within) * k_blk_sz + static_cast<size_t>(k_within) * 32;
    for (int kp = 0; kp < 16; ++kp) {
      for (int c = 0; c < 32; ++c) {
        ggml_bf16_t* p = td + (kp + (c >= 16 ? 16 : 0)) * 32 + (c & 15) * 2;
        const float of0 = bf16_to_fp32(p[0]);
        const float of1 = bf16_to_fp32(p[1]);
        p[0] = fp32_to_bf16_rne(tile_src[(2 * kp) * 32 + c] * 0.5f + of0);
        p[1] = fp32_to_bf16_rne(tile_src[(2 * kp + 1) * 32 + c] * 0.5f + of1);
      }
    }
  }
  K::store_bf16_packed_tile(tile_src.data(), bb_act.b, N, Kdim, 32, 64, true, 0.5f);
  for (int i = 0; i < N * Kdim; ++i) {
    assert(bf16_bits(fb_mem[i]) == bf16_bits(act_mem[i]));
  }

  std::free(ref_mem);
  std::free(fb_mem);
  std::free(act_mem);
}

}  // namespace

int main() {
  test_pack_transposed_bit_exact();
  test_end_to_end_multiply_and_store();
  test_store_bf16_tails_and_guards();
  test_store_bf16_packed_tile_exact();
  std::printf("test_bf16_dweight_roofline: ALL PASS\n");
  return 0;
}
