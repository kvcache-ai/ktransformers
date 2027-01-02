// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "operators/amx/la/rawint4_backward.hpp"

namespace {

uint16_t fp32_to_bf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_fp32(uint16_t value) {
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

void check_pack_gate_up_coeff() {
  std::mt19937 rng(101);
  std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
  const int sizes[] = {0, 1, 2, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 100, 257};
  for (int size : sizes) {
    std::vector<float> gate(static_cast<size_t>(std::max(1, size)));
    std::vector<float> up(static_cast<size_t>(std::max(1, size)));
    const size_t out_elems = static_cast<size_t>(size) * 2;
    std::vector<uint16_t> out(out_elems + 32, 0x7fc1u);
    for (int i = 0; i < size; ++i) {
      gate[i] = dist(rng);
      up[i] = dist(rng);
    }
    rawint4::pack_gate_up_coeff(gate.data(), up.data(), out.data(), static_cast<size_t>(size));
    for (int i = 0; i < size; ++i) {
      const uint16_t exp_g = fp32_to_bf16(gate[i]);
      const uint16_t exp_u = fp32_to_bf16(up[i]);
      const bool paired_in_chunk = (i % 2 == 1) || ((i % 16) != 15 && i + 1 < size);
      if (paired_in_chunk) {
        const size_t chunk_base = static_cast<size_t>(i / 16) * 32;
        const size_t base = chunk_base + static_cast<size_t>((i % 16) / 2) * 4 + static_cast<size_t>(i % 2);
        if (out[base] != exp_g || out[base + 2] != exp_u) {
          throw std::runtime_error("pack_gate_up_coeff mismatch");
        }
      } else {
        const size_t base = static_cast<size_t>(2 * i);
        if (out[base] != exp_g || out[base + 1] != exp_u) {
          throw std::runtime_error("pack_gate_up_coeff tail mismatch");
        }
      }
    }
    for (size_t i = out_elems; i < out.size(); ++i) {
      if (out[i] != 0x7fc1u) {
        throw std::runtime_error("pack_gate_up_coeff guard overrun");
      }
    }
  }
}

void check_store_result_tails() {
  const int widths[] = {1, 7, 15, 16, 17, 31, 32, 33, 48, 63, 64};
  for (int width : widths) {
    for (bool acc : {false, true}) {
      std::vector<float> val(static_cast<size_t>(width));
      std::vector<float> out(static_cast<size_t>(width) + 32, 0.25f);
      for (int i = 0; i < width; ++i) val[i] = static_cast<float>((i % 11) - 5) * 0.5f;
      for (int i = 0; i < width; ++i) out[i] = static_cast<float>((i % 7) + 1) * 0.125f;
      rawint4::store_result(out.data(), val.data(), width, acc);
      for (int i = 0; i < width; ++i) {
        const float expected =
            (acc ? static_cast<float>((i % 7) + 1) * 0.125f : 0.0f) + static_cast<float>((i % 11) - 5) * 0.5f;
        if (std::abs(out[i] - expected) > 1e-6f) {
          throw std::runtime_error("store_result value mismatch");
        }
      }
      for (size_t i = static_cast<size_t>(width); i < out.size(); ++i) {
        if (out[i] != 0.25f) {
          throw std::runtime_error("store_result guard overrun");
        }
      }
    }
  }
}

void check_backward_and_paths() {
  std::mt19937 rng(2027);
  std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

  const int m_list[] = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33, 48, 65};
  const int k_list[] = {2, 4, 6, 32, 64, 96, 128};
  const int w_list[] = {1, 15, 16, 17, 32, 48, 64, 80, 112};

  int total_cases = 0;
  double max_abs_err = 0.0;
  constexpr int kBegin = 32;

  for (int m : m_list) {
    for (int k : k_list) {
      for (int width : w_list) {
        // Sample a rich matrix covering every m, k, and odd/aligned width combination.
        if (m > 33 && (k == 4 || k == 6 || width == 15 || width == 17 || width == 80)) continue;
        if (m > 16 && m < 33 && (width == 15 || width == 17 || width == 80)) continue;
        for (bool scatter : {false, true}) {
          const int n = kBegin + width + 32;
          const int out_rows = scatter ? (2 * m + 3) : std::max(1, m);
          std::vector<uint16_t> a(static_cast<size_t>(std::max(1, m)) * static_cast<size_t>(k));
          std::vector<uint16_t> b(static_cast<size_t>(k) * static_cast<size_t>(n));
          std::vector<float> out(static_cast<size_t>(out_rows) * static_cast<size_t>(n), 0.125f);
          std::vector<int> mapping(static_cast<size_t>(std::max(1, m)), 0);
          for (auto& v : a) v = fp32_to_bf16(dist(rng));
          for (auto& v : b) v = fp32_to_bf16(dist(rng));
          for (int r = 0; r < m; ++r) mapping[r] = 2 * (m - 1 - r) + 1;

          auto decode = [&](int pair, int col, __m512bh& lo, __m512bh& hi) {
            alignas(64) uint16_t packed[64];
            std::memset(packed, 0, sizeof(packed));
            const int valid = std::max(0, std::min(32, n - col));
            for (int i = 0; i < valid; ++i) {
              packed[2 * i] = b[static_cast<size_t>(pair * 2) * n + col + i];
              packed[2 * i + 1] = b[static_cast<size_t>(pair * 2 + 1) * n + col + i];
            }
            lo = reinterpret_cast<__m512bh>(_mm512_load_si512(packed));
            hi = reinterpret_cast<__m512bh>(_mm512_load_si512(packed + 32));
          };

          rawint4::backward(a.data(), m, k, n, kBegin, kBegin + width, scatter ? mapping.data() : nullptr, out.data(),
                            decode);

          for (int r = 0; r < m; ++r) {
            for (int c = 0; c < width; ++c) {
              const size_t dst_row = static_cast<size_t>(scatter ? mapping[r] : r);
              const size_t idx = dst_row * static_cast<size_t>(n) + static_cast<size_t>(kBegin + c);
              double ref = scatter ? 0.125 : 0.0;
              for (int kk = 0; kk < k; ++kk) {
                ref += static_cast<double>(bf16_to_fp32(a[static_cast<size_t>(r) * k + kk])) *
                       static_cast<double>(bf16_to_fp32(b[static_cast<size_t>(kk) * n + kBegin + c]));
              }
              const double err = std::abs(static_cast<double>(out[idx]) - ref);
              max_abs_err = std::max(max_abs_err, err);
              if (!std::isfinite(out[idx]) || err > 1e-5 + 2e-5 * std::abs(ref)) {
                throw std::runtime_error("backward accuracy mismatch");
              }
            }
          }
          // Verify bytes outside [kBegin, kBegin + width) were not corrupted.
          for (int r = 0; r < out_rows; ++r) {
            for (int c = 0; c < n; ++c) {
              if (c >= kBegin && c < kBegin + width) continue;
              const float v = out[static_cast<size_t>(r) * n + c];
              if (v != 0.125f) {
                throw std::runtime_error("backward column guard overrun");
              }
            }
          }
          ++total_cases;
        }
      }
    }
  }

  // Also test direct vector_matmul and direct tile_matmul with odd m and custom panel_stride=0 default.
  for (int m : {1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33}) {
    for (int width : {32, 48, 64}) {
      const int k = 96;
      const int n = 64 + width + 16;
      const int begin = 32;
      std::vector<uint16_t> a(static_cast<size_t>(m) * k);
      std::vector<uint16_t> panel(static_cast<size_t>(k) * static_cast<size_t>(width), 0);
      std::vector<float> out(static_cast<size_t>(m) * n, -3.5f);
      for (auto& v : a) v = fp32_to_bf16(dist(rng));
      for (int kk = 0; kk < k; kk += 2) {
        for (int c = 0; c < width; ++c) {
          panel[static_cast<size_t>(kk) * width + 2 * c] = fp32_to_bf16(dist(rng));
          panel[static_cast<size_t>(kk) * width + 2 * c + 1] = fp32_to_bf16(dist(rng));
        }
      }
      auto noop_decode = [&](int, int, __m512bh& lo, __m512bh& hi) {
        lo = reinterpret_cast<__m512bh>(_mm512_setzero_si512());
        hi = reinterpret_cast<__m512bh>(_mm512_setzero_si512());
      };
      rawint4::vector_matmul(a.data(), panel.data(), m, k, n, begin, width, nullptr, out.data(), noop_decode);
      for (int r = 0; r < m; ++r) {
        for (int c = 0; c < width; ++c) {
          double ref = 0.0;
          for (int kk = 0; kk < k; kk += 2) {
            ref += static_cast<double>(bf16_to_fp32(a[static_cast<size_t>(r) * k + kk])) *
                   static_cast<double>(bf16_to_fp32(panel[static_cast<size_t>(kk) * width + 2 * c]));
            ref += static_cast<double>(bf16_to_fp32(a[static_cast<size_t>(r) * k + kk + 1])) *
                   static_cast<double>(bf16_to_fp32(panel[static_cast<size_t>(kk) * width + 2 * c + 1]));
          }
          const double err = std::abs(static_cast<double>(out[static_cast<size_t>(r) * n + begin + c]) - ref);
          max_abs_err = std::max(max_abs_err, err);
          if (!std::isfinite(out[static_cast<size_t>(r) * n + begin + c]) || err > 1e-5 + 2e-5 * std::abs(ref)) {
            throw std::runtime_error("direct vector_matmul mismatch");
          }
        }
        for (int c = 0; c < n; ++c) {
          if (c >= begin && c < begin + width) continue;
          if (out[static_cast<size_t>(r) * n + c] != -3.5f) {
            throw std::runtime_error("direct vector_matmul guard overrun");
          }
        }
      }
      if (rawint4::use_amx()) {
        std::fill(out.begin(), out.end(), -7.25f);
        rawint4::tile_matmul(a.data(), panel.data(), m, k, n, begin, width, nullptr, out.data());
        for (int r = 0; r < m; ++r) {
          for (int c = 0; c < width; ++c) {
            double ref = 0.0;
            for (int kk = 0; kk < k; kk += 2) {
              ref += static_cast<double>(bf16_to_fp32(a[static_cast<size_t>(r) * k + kk])) *
                     static_cast<double>(bf16_to_fp32(panel[static_cast<size_t>(kk) * width + 2 * c]));
              ref += static_cast<double>(bf16_to_fp32(a[static_cast<size_t>(r) * k + kk + 1])) *
                     static_cast<double>(bf16_to_fp32(panel[static_cast<size_t>(kk) * width + 2 * c + 1]));
            }
            const double err = std::abs(static_cast<double>(out[static_cast<size_t>(r) * n + begin + c]) - ref);
            max_abs_err = std::max(max_abs_err, err);
            if (!std::isfinite(out[static_cast<size_t>(r) * n + begin + c]) || err > 1e-5 + 2e-5 * std::abs(ref)) {
              throw std::runtime_error("direct tile_matmul mismatch");
            }
          }
          for (int c = 0; c < n; ++c) {
            if (c >= begin && c < begin + width) continue;
            if (out[static_cast<size_t>(r) * n + c] != -7.25f) {
              throw std::runtime_error("direct tile_matmul guard overrun");
            }
          }
        }
      }
    }
  }

  std::printf("{\"passed\":true,\"cases\":%d,\"amx\":%s,\"max_abs_err\":%.6e}\n", total_cases,
              rawint4::use_amx() ? "true" : "false", max_abs_err);
}

}  // namespace

int main() {
  check_pack_gate_up_coeff();
  check_store_result_tails();
  check_backward_and_paths();
  return 0;
}
