// SPDX-License-Identifier: Apache-2.0
// Standalone unit test for kt-kernel/operators/avx2/avx2_bf16_gemm.hpp

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "operators/avx2/avx2_bf16_gemm.hpp"

namespace {

inline float bf16_to_f64_ref(ggml_bf16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline ggml_bf16_t f32_to_bf16_ref(float f) {
  uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<ggml_bf16_t>(u >> 16);
}

bool check_gemm(int m, int n, int k, int nth, uint32_t seed) {
  if (avx2::GemmKernelAVX2BF16::recommended_nth(n) < 1) {
    std::fprintf(stderr, "recommended_nth(%d) < 1\n", n);
    return false;
  }

  std::vector<ggml_bf16_t> A_raw(static_cast<size_t>(std::max(m, 1)) * k);
  std::vector<ggml_bf16_t> B_raw(static_cast<size_t>(std::max(n, 1)) * k);
  for (size_t i = 0; i < A_raw.size(); i++) {
    float v = static_cast<float>(static_cast<int>((i * 37u + seed * 13u) % 23u) - 11) * 0.125f;
    A_raw[i] = f32_to_bf16_ref(v);
  }
  for (size_t i = 0; i < B_raw.size(); i++) {
    float v = static_cast<float>(static_cast<int>((i * 53u + seed * 29u) % 19u) - 9) * 0.125f;
    B_raw[i] = f32_to_bf16_ref(v);
  }

  // Guard bytes around BufferA, BufferB, BufferC to catch out-of-bounds writes.
  constexpr size_t kGuard = 64;
  constexpr uint8_t kCanary = 0xA5;
  const size_t a_bytes = avx2::GemmKernelAVX2BF16::BufferA::required_size(std::max(m, 1), k);
  const size_t b_bytes = avx2::GemmKernelAVX2BF16::BufferB::required_size(std::max(n, 1), k);
  const size_t c_bytes = avx2::GemmKernelAVX2BF16::BufferC::required_size(std::max(m, 1), std::max(n, 1));

  std::vector<uint8_t> a_buf(a_bytes + 2 * kGuard, kCanary);
  std::vector<uint8_t> b_buf(b_bytes + 2 * kGuard, kCanary);
  std::vector<uint8_t> c_buf(c_bytes + 2 * kGuard, kCanary);

  avx2::GemmKernelAVX2BF16::BufferA ba(m, k, a_buf.data() + kGuard);
  avx2::GemmKernelAVX2BF16::BufferB bb(n, k, b_buf.data() + kGuard);
  avx2::GemmKernelAVX2BF16::BufferC bc(m, n, c_buf.data() + kGuard);

  auto run_threads = [&](auto fn) {
    if (nth <= 1) {
      fn(0, 1);
      return;
    }
    std::vector<std::thread> threads;
    threads.reserve(nth);
    for (int t = 0; t < nth; t++) {
      threads.emplace_back([&, t] { fn(t, nth); });
    }
    for (auto& th : threads) th.join();
  };

  run_threads([&](int ith, int total) {
    ba.from_mat(m, A_raw.data(), ith, total);
    bb.from_mat(B_raw.data(), ith, total);
  });
  run_threads([&](int ith, int total) {
    avx2::gemm_bf16(m, n, k, ba, bb, bc, ith, total);
  });

  auto check_guards = [&](const std::vector<uint8_t>& buf, size_t payload, const char* label) {
    for (size_t i = 0; i < kGuard; i++) {
      if (buf[i] != kCanary || buf[kGuard + payload + i] != kCanary) {
        std::fprintf(stderr, "Guard corrupted in %s for (%d,%d,%d)\n", label, m, n, k);
        return false;
      }
    }
    return true;
  };

  if (!check_guards(a_buf, a_bytes, "BufferA") || !check_guards(b_buf, b_bytes, "BufferB") ||
      !check_guards(c_buf, c_bytes, "BufferC")) {
    return false;
  }

  // Verify FP64 reference parity per element.
  const float* C_ptr = bc.data;
  double max_err = 0.0;
  for (int mi = 0; mi < m; mi++) {
    for (int ni = 0; ni < n; ni++) {
      double ref = 0.0;
      const ggml_bf16_t* a_row = A_raw.data() + static_cast<size_t>(mi) * k;
      const ggml_bf16_t* b_row = B_raw.data() + static_cast<size_t>(ni) * k;
      for (int ki = 0; ki < k; ki++) {
        ref += static_cast<double>(bf16_to_f64_ref(a_row[ki])) * static_cast<double>(bf16_to_f64_ref(b_row[ki]));
      }
      double err = std::fabs(static_cast<double>(C_ptr[static_cast<size_t>(mi) * n + ni]) - ref);
      max_err = std::max(max_err, err);
      double tol = 1e-4 + 1e-5 * std::fabs(ref);
      if (!std::isfinite(C_ptr[static_cast<size_t>(mi) * n + ni]) || err > tol) {
        std::fprintf(stderr, "Mismatch (%d,%d,%d,nth=%d) at [%d,%d]: got=%.8f ref=%.8f err=%.3e tol=%.3e\n", m, n, k,
                     nth, mi, ni, C_ptr[static_cast<size_t>(mi) * n + ni], ref, err, tol);
        return false;
      }
    }
  }

  // Also test BufferC::to_mat guard safety and accuracy.
  std::vector<ggml_bf16_t> dst_bf16(c_buf.size(), static_cast<ggml_bf16_t>(0xBEEF));
  bc.set_data(c_buf.data() + kGuard);
  ggml_bf16_t* dst_ptr = reinterpret_cast<ggml_bf16_t*>(dst_bf16.data() + kGuard);
  run_threads([&](int ith, int total) { bc.to_mat(m, dst_ptr, ith, total); });
  for (size_t i = 0; i < kGuard; i++) {
    if (dst_bf16[i] != static_cast<ggml_bf16_t>(0xBEEF) ||
        dst_bf16[kGuard + c_bytes + i] != static_cast<ggml_bf16_t>(0xBEEF)) {
      std::fprintf(stderr, "to_mat guard corrupted for (%d,%d,%d)\n", m, n, k);
      return false;
    }
  }
  for (int mi = 0; mi < m; mi++) {
    for (int ni = 0; ni < n; ni++) {
      float got = bf16_to_f64_ref(dst_ptr[static_cast<size_t>(mi) * n + ni]);
      float expected = C_ptr[static_cast<size_t>(mi) * n + ni];
      if (std::fabs(got - expected) > 1e-2f + 1e-2f * std::fabs(expected)) {
        std::fprintf(stderr, "to_mat mismatch (%d,%d,%d) at [%d,%d]: got=%f expected=%f\n", m, n, k, mi, ni, got,
                     expected);
        return false;
      }
    }
  }

  (void)max_err;
  return true;
}

bool check_vec_mat_wrappers() {
  const int m = 7, n = 19, k = 40;
  std::vector<ggml_bf16_t> A_raw(m * k), B_raw(n * k);
  for (int i = 0; i < m * k; i++) A_raw[i] = f32_to_bf16_ref(((i * 7) % 13 - 6) * 0.25f);
  for (int i = 0; i < n * k; i++) B_raw[i] = f32_to_bf16_ref(((i * 11) % 11 - 5) * 0.25f);

  auto ba = std::make_shared<avx2::GemmKernelAVX2BF16::BufferA>(m, k, A_raw.data());
  auto bb = std::make_shared<avx2::GemmKernelAVX2BF16::BufferB>(n, k, B_raw.data());
  std::vector<float> c1(m * n, 0.0f), c2(m * n, 0.0f);
  auto bc1 = std::make_shared<avx2::GemmKernelAVX2BF16::BufferC>(m, n, c1.data());
  auto bc2 = std::make_shared<avx2::GemmKernelAVX2BF16::BufferC>(m, n, c2.data());

  avx2::vec_mul(m, n, k, ba, bb, bc1, 0, 1);
  avx2::mat_mul(m, n, k, ba, bb, bc2, 0, 1);
  for (int i = 0; i < m * n; i++) {
    if (c1[i] != c2[i]) {
      std::fprintf(stderr, "vec_mul vs mat_mul mismatch at %d: %f vs %f\n", i, c1[i], c2[i]);
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  // Exhaustive decode / small-batch / prefill M shapes across 1x8, 2x4, 3x3, 4x2, 5x2 and all tails.
  const int m_vals[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 24, 33};
  const int n_vals[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 33};
  const int k_vals[] = {1, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 40, 48, 56, 64};

  uint32_t seed = 1;
  for (int m : m_vals) {
    for (int n : n_vals) {
      for (int k : k_vals) {
        if (!check_gemm(m, n, k, 1, seed++)) return 1;
      }
    }
  }

  // Larger K + multi-threaded split_range including nth > n empty-slice edge case.
  const struct {
    int m, n, k, nth;
  } mt_cases[] = {
      {1, 128, 256, 2},  {1, 128, 256, 4},  {1, 5, 40, 8},    {2, 129, 256, 3}, {3, 130, 256, 4},
      {4, 131, 136, 4},  {5, 132, 256, 4},  {6, 133, 256, 4}, {7, 134, 256, 4}, {16, 256, 256, 4},
      {33, 257, 136, 6},
  };
  for (const auto& tc : mt_cases) {
    if (!check_gemm(tc.m, tc.n, tc.k, tc.nth, seed++)) return 1;
  }

  if (!check_vec_mat_wrappers()) return 1;

  std::printf("PASS: test_avx2_bf16_gemm (all exhaustive, guard, multi-thread, and wrapper checks)\n");
  return 0;
}
