// SPDX-License-Identifier: Apache-2.0
// Regression test for AMX MXFP4 MoE kernels with hidden_size > K_BLOCK (7168).
// Verifies:
//   1. fp4_mat_vec_kgroup_natural_impl bounded K_BLOCK tiling (E8=true & E8=false)
//   2. BufferB::get_scale 4-slot scratch safety for k > K_BLOCK (fast_scratch + large_pool)
//   3. BufferA flat row-major layout for M_STEP == 1 when m > 1 and k > K_BLOCK
//   4. Numerical accuracy vs. exact FP32 reference across k = 7168, 7296, 8192, 12288, 16384
// Designed to run cleanly under AddressSanitizer + UndefinedBehaviorSanitizer (-DNDEBUG).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "operators/amx/la/amx.hpp"
constexpr bool AMX_AVAILABLE = false;
#include "operators/amx/fp4-moe.hpp"

using K = amx::GemmKernel224MXFP4SmallKGroup;

static constexpr float kFp4Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

static void verify_fp4_kernel(int m, int n, int k, bool natural, bool e8) {
  const int gs = 32;
  const int gcount = k / gs;
  void* pa = nullptr;
  void* pb = nullptr;
  void* pc = nullptr;
  if (posix_memalign(&pa, 64, K::BufferA::required_size(m, k)) != 0) std::exit(2);
  if (posix_memalign(&pb, 64, K::BufferB::required_size(n, k, gs)) != 0) std::exit(2);
  if (posix_memalign(&pc, 64, K::BufferC::required_size(m, n)) != 0) std::exit(2);

  K::BufferA ba(m, k, pa);
  K::BufferB bb(n, k, gs, pb);
  K::BufferC bc(m, n, pc);

  std::vector<ggml_bf16_t> a_raw(static_cast<size_t>(m) * k);
  std::vector<uint8_t> w_raw(static_cast<size_t>(n) * (k / 2));
  std::vector<ggml_bf16_t> s_raw(static_cast<size_t>(n) * gcount);

  for (size_t i = 0; i < a_raw.size(); ++i) {
    const float v = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.0625f;
    a_raw[i] = GGML_FP32_TO_BF16(v);
  }
  for (size_t i = 0; i < w_raw.size(); ++i) {
    w_raw[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFFu);
  }
  for (int r = 0; r < n; ++r) {
    for (int g = 0; g < gcount; ++g) {
      const size_t idx = static_cast<size_t>(r) * gcount + g;
      if (e8) {
        // Place UE8M0 code 0 (2^-127) right at the K_BLOCK boundary (g=224) and periodically.
        const uint8_t code =
            (g == 224 || g % 64 == 0) ? static_cast<uint8_t>(0) : static_cast<uint8_t>(125 + ((r + g) % 4));
        s_raw[idx] = (code == 0) ? static_cast<ggml_bf16_t>(0x0040u) : static_cast<ggml_bf16_t>(code << 7);
      } else {
        const float sv = 0.03125f * static_cast<float>(1 + ((r + g) % 4));
        s_raw[idx] = GGML_FP32_TO_BF16(sv);
      }
    }
  }

  // Partition N across nth threads when n > N_BLOCK so every row executes.
  const int nth = K::recommended_nth(n);
  if (natural && m == 1) {
    ba.from_mat_natural(1, a_raw.data(), 0, 1);
  } else {
    ba.from_mat(m, a_raw.data(), 0, 1);
  }
  for (int ith = 0; ith < nth; ++ith) {
    bb.from_raw_mat(w_raw.data(), ith, nth);
  }
  bb.load_scale_e8(s_raw.data());
  std::memset(pc, 0, K::BufferC::required_size(m, n));

  for (int ith = 0; ith < nth; ++ith) {
    if (m == 1 && natural) {
      K::fp4_mat_vec_kgroup_natural(n, k, &ba, &bb, &bc, ith, nth);
    } else if (m < 4) {
      K::fp4_mat_vec_kgroup(m, n, k, gs, &ba, &bb, &bc, ith, nth);
    } else {
      K::fp4_mat_mat_kgroup(m, n, k, gs, &ba, &bb, &bc, ith, nth);
    }
  }

  for (int mi = 0; mi < m; ++mi) {
    for (int r = 0; r < n; ++r) {
      const int n_block_begin = (r / K::N_BLOCK) * K::N_BLOCK;
      const float* out_block = bc.get_submat(m, n, mi, n_block_begin);
      double ref = 0.0;
      for (int g = 0; g < gcount; ++g) {
        const double sc =
            e8 ? static_cast<double>(bb.scale_at(r, g))
               : static_cast<double>(GGML_BF16_TO_FP32(s_raw[static_cast<size_t>(r) * gcount + g]));
        double dot = 0.0;
        for (int j = 0; j < 16; ++j) {
          const uint8_t byte = w_raw[(static_cast<size_t>(r) * gcount + g) * 16 + j];
          const float a0 = GGML_BF16_TO_FP32(a_raw[static_cast<size_t>(mi) * k + g * 32 + 2 * j]);
          const float a1 = GGML_BF16_TO_FP32(a_raw[static_cast<size_t>(mi) * k + g * 32 + 2 * j + 1]);
          dot += static_cast<double>(a0) * kFp4Lut[byte & 0x0F] + static_cast<double>(a1) * kFp4Lut[byte >> 4];
        }
        ref += sc * dot;
      }
      const double got = static_cast<double>(out_block[r - n_block_begin]);
      const double denom = std::max(1e-5, std::fabs(ref));
      const double rel = std::fabs(got - ref) / denom;
      if (!std::isfinite(got) || rel > 1e-3) {
        std::fprintf(stderr, "FAIL m=%d n=%d k=%d nat=%d e8=%d mi=%d row=%d got=%f ref=%f rel=%e\n", m, n, k,
                     static_cast<int>(natural), static_cast<int>(e8), mi, r, got, ref, rel);
        std::exit(1);
      }
    }
  }

  std::free(pa);
  std::free(pb);
  std::free(pc);
}

int main() {
  // 1. Decode natural fast path (E8=true and E8=false), including N-tail (n=288 = 256 + 32) and k > 7168.
  for (int k : {7168, 7296, 8192, 12288, 16384}) {
    verify_fp4_kernel(1, 288, k, true, true);
    verify_fp4_kernel(1, 32, k, true, false);
  }
  // 2. Multi-token non-natural GEMV (m=2) and mat-mat with M-tail (m=5) -> exercises BufferA & BufferB::get_scale.
  for (int k : {7296, 8192}) {
    verify_fp4_kernel(2, 64, k, false, true);
    verify_fp4_kernel(5, 64, k, false, true);
    verify_fp4_kernel(5, 64, k, false, false);
  }
  // 3. BufferB::get_scale 8-slot rotation at k=12288 (verifies 4-slot pool has no aliasing/overwrite).
  {
    const int n = 32;
    const int k = 12288;
    const int gcount = k / 32;
    void* pb = nullptr;
    if (posix_memalign(&pb, 64, K::BufferB::required_size(n, k, 32)) != 0) return 2;
    K::BufferB bb(n, k, 32, pb);
    std::vector<ggml_bf16_t> s_raw(static_cast<size_t>(n) * gcount);
    for (int r = 0; r < 8; ++r) {
      for (int g = 0; g < gcount; ++g) {
        const uint8_t code = static_cast<uint8_t>((r * 17 + g) & 0xFF);
        s_raw[static_cast<size_t>(r) * gcount + g] =
            (code == 0) ? static_cast<ggml_bf16_t>(0x0040u) : static_cast<ggml_bf16_t>(code << 7);
      }
    }
    bb.load_scale_e8(s_raw.data());
    float* ptrs[8];
    for (int r = 0; r < 8; ++r) ptrs[r] = bb.get_scale(n, r, k, 0);
    for (int r = 4; r < 8; ++r) {
      for (int g = 0; g < gcount; ++g) {
        const uint16_t raw = s_raw[static_cast<size_t>(r) * gcount + g];
        const uint32_t exp = (raw == 0x0040u) ? 0x00400000u : (static_cast<uint32_t>(raw >> 7) << 23);
        uint32_t got = 0;
        std::memcpy(&got, ptrs[r] + g, 4);
        if (got != exp) {
          std::fprintf(stderr, "FAIL get_scale rotation r=%d g=%d got=0x%08x exp=0x%08x\n", r, g, got, exp);
          return 1;
        }
      }
    }
    std::free(pb);
  }
  std::printf("PASS test_mxfp4_large_k_scratch\n");
  return 0;
}
