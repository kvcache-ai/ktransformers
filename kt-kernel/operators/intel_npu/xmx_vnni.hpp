// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cpuid.h>
#include <immintrin.h>
#include <pthread.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "prefill.hpp"

namespace kt::intel_npu {

// Experimental Panther Lake path for XMX hot prefill. Use the same
// blocked weights as XMX, never a second packed checkpoint or TP output.
template <class Job>
class XmxVnni {
 public:
  static constexpr int max_jobs = 38;
  static constexpr int max_rows = 64;

 private:
  static constexpr int M = max_rows, hidden = 2048, intermediate = 512;
  static constexpr int threads = 10, reserved = 2;
  std::array<int, threads> cpus_{};
  struct Scratch {
    alignas(64) unsigned char q[M * hidden];
    float sc[M * 16], gate[M * intermediate], up[M * intermediate], down[M * hidden];
    void quant(const float* x, int m, int k) {
      for (int i = 0; i < m * k / 128; i++) {
        auto max8 = _mm256_setzero_ps();
        const auto sign = _mm256_set1_ps(-0.0f);
        for (int j = 0; j < 128; j += 8) {
          auto abs = _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i * 128 + j));
          max8 = _mm256_max_ps(abs, max8);
        }
        auto m4 = _mm_max_ps(_mm256_castps256_ps128(max8), _mm256_extractf128_ps(max8, 1));
        auto m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        float mx = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
        sc[i] = mx / 127.f;
        auto den = _mm256_set1_ps(sc[i] > 0 ? sc[i] : 1.f);
        for (int j = 0; j < 128; j += 8) {
          auto v = _mm256_cvtps_epi32(_mm256_div_ps(_mm256_loadu_ps(x + i * 128 + j), den));
          auto a = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
          auto b = _mm_xor_si128(_mm_packs_epi16(a, a), _mm_set1_epi8(-128));
          b = _mm_shuffle_epi8(b, _mm_setr_epi8(0, 2, 4, 6, 1, 3, 5, 7, 0, 0, 0, 0, 0, 0, 0, 0));
          _mm_storel_epi64((__m128i*)(q + i * 128 + j), b);
        }
      }
    }
    // XMX stores 16 output channels for each group of eight K values.
    // Even then odd input bytes match the low then high nibbles. Subtract
    // the 128 input bias in integer arithmetic before scaling each group.
    // Each 4x16 tile shares the four input broadcasts across both halves
    // of the XMX block. Unpack the weights once per group for all rows.
    __attribute__((target("avxvnni"))) void gemm(const PackedProjection& w, float* out, int m, int n, int k) {
      int ng = k / 128;
      for (int col = 0; col < n; col += 16) {
        for (int g = 0; g < ng; g++) {
          const auto* wp = static_cast<const uint32_t*>(w.codes) + (col / 16 * ng + g) * 256;
          __m256i unpacked[32][2], bias[2] = {};
          for (int j = 0; j < 16; j++) {
#pragma unroll
            for (int half = 0; half < 2; half++) {
              auto word = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + j * 16 + half * 8));
#pragma unroll
              for (int p = 0; p < 2; p++) {
                auto nib = _mm256_and_si256(_mm256_srli_epi32(word, p * 4), _mm256_set1_epi8(15));
                auto val = _mm256_sub_epi8(nib, _mm256_set1_epi8(8));
                unpacked[2 * j + p][half] = val;
                bias[half] = _mm256_dpbusd_epi32(bias[half], _mm256_set1_epi8(-128), val);
              }
            }
          }
          const auto* ws = w.scales + (col / 16 * ng + g) * 16;
          for (int r = 0; r < m; r += 4) {
            __m256i v[4][2];
#pragma unroll
            for (int t = 0; t < 4; t++)
              for (int a = 0; a < 2; a++) v[t][a] = _mm256_sub_epi32(_mm256_setzero_si256(), bias[a]);
            for (int j = 0; j < 32; j++) {
#pragma unroll
              for (int t = 0; t < 4; t++) {
                auto x = _mm256_broadcastd_epi32(_mm_loadu_si32(q + (r + t) * k + g * 128 + j * 4));
                v[t][0] = _mm256_dpbusd_epi32(v[t][0], x, unpacked[j][0]);
                v[t][1] = _mm256_dpbusd_epi32(v[t][1], x, unpacked[j][1]);
              }
            }
#pragma unroll
            for (int t = 0; t < 4; t++)
              for (int a = 0; a < 2; a++) {
                auto* dst = out + (r + t) * n + col + a * 8;
                auto sum = g ? _mm256_loadu_ps(dst) : _mm256_setzero_ps();
                auto scale = _mm256_mul_ps(_mm256_loadu_ps(ws + a * 8), _mm256_set1_ps(sc[(r + t) * ng + g]));
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(_mm256_cvtepi32_ps(v[t][a]), scale, sum));
              }
          }
        }
      }
    }
    float bf(float x) {
      uint32_t v = std::bit_cast<uint32_t>(x);
      return std::bit_cast<float>((v + 32767 + ((v >> 16) & 1)) & 0xffff0000u);
    }
    void compute(const Job& job, const uint16_t* input) {
      int m = job.count;
      // The last 4-row register tile can read padding. Do not publish it.
      for (int i = 0; i < m; i++)
        for (int j = 0; j < hidden; j++)
          down[i * hidden + j] = std::bit_cast<float>(uint32_t(input[job.tokens[i] * hidden + j]) << 16);
      quant(down, m, hidden);
      gemm((*job.packed)[0], gate, m, intermediate, hidden);
      gemm((*job.packed)[1], up, m, intermediate, hidden);
      for (int i = 0; i < m * intermediate; i++) gate[i] = bf(gate[i] / (1.f + std::exp(-gate[i])) * up[i]);
      quant(gate, m, intermediate);
      gemm((*job.packed)[2], down, m, hidden, intermediate);
      for (int i = 0; i < m * hidden; i += 8) {
        auto bits = _mm256_castps_si256(_mm256_loadu_ps(down + i));
        auto lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        bits = _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(32767), lsb));
        auto rounded = _mm256_castsi256_ps(_mm256_and_si256(bits, _mm256_set1_epi32(-65536)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(job.cpu_output + i), _mm256_cvtps_ph(rounded, 0));
      }
    }
  };

  std::array<Scratch, threads> scratch_{};
  std::vector<uint16_t> results_ = std::vector<uint16_t>(max_jobs * M * hidden);
  std::mutex mutex_;
  std::condition_variable cv_;
  uint64_t epoch_ = 0;
  int done_ = 0, count_ = 0, ready_ = 0;
  bool stop_ = false, failed_ = false;
  const uint16_t* input_ = nullptr;
  const Job* jobs_ = nullptr;
  std::atomic<int> cursor_{0};
  std::vector<std::thread> workers_;

  void worker(int i) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpus_[i], &cs);
    const bool ok = pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs) == 0;
    uint64_t seen = 0;
    std::unique_lock lock(mutex_);
    failed_ |= !ok;
    ++ready_;
    cv_.notify_all();
    for (;;) {
      cv_.wait(lock, [&] { return stop_ || epoch_ != seen; });
      if (stop_) return;
      seen = epoch_;
      lock.unlock();
      for (;;) {
        int id = cursor_.fetch_add(1, std::memory_order_relaxed);
        if (id >= count_) break;
        scratch_[i].compute(jobs_[id], input_);
      }
      lock.lock();
      if (++done_ == threads) cv_.notify_all();
    }
  }
  void shutdown() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
  }

 public:
  XmxVnni() {
    unsigned a, b, c, d;
    if (!__get_cpuid_count(7, 1, &a, &b, &c, &d) || !(a & (1u << 4)))
      throw std::runtime_error("AVX-VNNI is unavailable");
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) != 0) throw std::runtime_error("cannot read CPU affinity");
    // Leave two allowed logical CPUs for the submitting threads. Iterate the
    // current affinity mask, not absolute CPU numbers (containers, taskset).
    int seen = 0;
    for (int id = 0; id < CPU_SETSIZE && seen < reserved + threads; ++id) {
      if (!CPU_ISSET(id, &allowed)) continue;
      if (seen >= reserved) cpus_[seen - reserved] = id;
      ++seen;
    }
    if (seen < reserved + threads) throw std::runtime_error("requires at least 12 allowed logical CPUs");
    try {
      for (int i = 0; i < threads; i++) workers_.emplace_back([this, i] { worker(i); });
      std::unique_lock lock(mutex_);
      cv_.wait(lock, [&] { return ready_ == threads; });
      if (failed_) throw std::runtime_error("could not pin VNNI workers");
    } catch (...) {
      shutdown();
      throw;
    }
  }
  ~XmxVnni() { shutdown(); }
  uint16_t* output(int id) { return results_.data() + id * M * hidden; }
  void start(const Job* jobs, int count, const uint16_t* input) {
    std::lock_guard lock(mutex_);
    jobs_ = jobs;
    count_ = count;
    input_ = input;
    cursor_ = 0;
    done_ = 0;
    ++epoch_;
    cv_.notify_all();
  }
  void wait() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return done_ == threads; });
  }
};

}  // namespace kt::intel_npu
