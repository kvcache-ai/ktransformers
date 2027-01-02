// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ggml-impl.h"
#include "ggml-quants.h"
#include "operators/kvcache/kvcache.h"

// Self-contained reference quant/dequant symbols required by kvcache_utils.cpp
void dequantize_row_q4_0(const block_q4_0* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / 32);
  for (int i = 0; i < nb; i++) {
    const float d = GGML_FP16_TO_FP32(x[i].d);
    for (int j = 0; j < 16; j++) {
      y[i * 32 + j] = ((x[i].qs[j] & 0x0F) - 8) * d;
      y[i * 32 + j + 16] = ((x[i].qs[j] >> 4) - 8) * d;
    }
  }
}

void dequantize_row_q8_0(const block_q8_0* x, float* y, int64_t k) {
  const int nb = static_cast<int>(k / 32);
  for (int i = 0; i < nb; i++) {
    const float d = GGML_FP16_TO_FP32(x[i].d);
    for (int j = 0; j < 32; j++) {
      y[i * 32 + j] = x[i].qs[j] * d;
    }
  }
}

void quantize_row_q4_0(const float* x, block_q4_0* y, int64_t k) {
  const int nb = static_cast<int>(k / 32);
  for (int i = 0; i < nb; i++) {
    float amax = 0.0f;
    float maxv = 0.0f;
    for (int j = 0; j < 32; j++) {
      const float v = x[i * 32 + j];
      if (amax < fabsf(v)) {
        amax = fabsf(v);
        maxv = v;
      }
    }
    const float d = maxv / -8.0f;
    const float id = d ? 1.0f / d : 0.0f;
    y[i].d = GGML_FP32_TO_FP16(d);
    for (int j = 0; j < 16; j++) {
      const uint8_t q0 = static_cast<uint8_t>(std::clamp(static_cast<int>(x[i * 32 + j] * id + 8.5f), 0, 15));
      const uint8_t q1 = static_cast<uint8_t>(std::clamp(static_cast<int>(x[i * 32 + 16 + j] * id + 8.5f), 0, 15));
      y[i].qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
  }
}

void quantize_row_q8_0(const float* x, block_q8_0* y, int64_t k) {
  const int nb = static_cast<int>(k / 32);
  for (int i = 0; i < nb; i++) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
      amax = std::max(amax, fabsf(x[i * 32 + j]));
    }
    const float d = amax / 127.0f;
    const float id = d ? 1.0f / d : 0.0f;
    y[i].d = GGML_FP32_TO_FP16(d);
    for (int j = 0; j < 32; j++) {
      y[i].qs[j] = static_cast<int8_t>(std::clamp(static_cast<int>(roundf(x[i * 32 + j] * id)), -128, 127));
    }
  }
}

void ggml_vec_dot_f16(int, float*, size_t, const ggml_fp16_t*, size_t, const ggml_fp16_t*, int) {}

// Minimal deterministic WorkerPool definitions for single-process test execution
WorkerPool::WorkerPool(int num_threads) : total_thread_count(num_threads), numa_count(1), threads_per_numa(num_threads) {}
WorkerPool::WorkerPool(int num_threads, int) : total_thread_count(num_threads), numa_count(1), threads_per_numa(num_threads) {}
WorkerPool::WorkerPool(WorkerPoolConfig cfg) : config(cfg), total_thread_count(1), numa_count(1), threads_per_numa(1) {}
WorkerPool::~WorkerPool() {}
InNumaPool::~InNumaPool() {}
NumaJobDistributor::~NumaJobDistributor() {}
int WorkerPool::get_thread_num() { return total_thread_count; }
void WorkerPool::set_restricted_worker_count(int c) { total_thread_count = c; }
NumaJobDistributor* WorkerPool::dispense_backend() { return nullptr; }
InNumaPool* WorkerPool::get_subpool(int) { return nullptr; }
void WorkerPool::do_work_stealing_job(int n, std::function<void(int)> init, std::function<void(int)> work,
                                      std::function<void(int)> fin) {
  if (init) {
    for (int i = 0; i < total_thread_count; i++) init(i);
  }
  for (int i = 0; i < n; i++) work(i);
  if (fin) {
    for (int i = 0; i < total_thread_count; i++) fin(i);
  }
}
void WorkerPool::do_work_stealing_job(int n, std::function<void(int)> work) {
  for (int i = 0; i < n; i++) work(i);
}

namespace {

std::vector<uint16_t> read_file_u16(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  assert(ifs.is_open());
  ifs.seekg(0, std::ios::end);
  const size_t bytes = static_cast<size_t>(ifs.tellg());
  ifs.seekg(0, std::ios::beg);
  std::vector<uint16_t> data(bytes / 2);
  ifs.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size() * 2));
  assert(ifs.gcount() == static_cast<std::streamsize>(data.size() * 2));
  return data;
}

void write_kv_fixture(const std::string& path, int L, int KVH, int QH, int D, int BLEN, int MAXB, int anum,
                      ggml_type kt, const std::vector<ggml_fp16_t>& k_f16, const std::vector<block_q4_0>& k_q4,
                      const std::vector<block_q8_0>& k_q8, const std::vector<ggml_fp16_t>& v_f16,
                      const std::vector<block_q4_0>& v_q4, const std::vector<block_q8_0>& v_q8,
                      const std::vector<ggml_fp16_t>& imp) {
  std::ofstream ofs(path, std::ios::binary);
  assert(ofs.is_open());
  const int total_len = MAXB * BLEN;
  ofs.write(reinterpret_cast<const char*>(&total_len), sizeof(total_len));
  std::vector<ggml_fp16_t> anc(static_cast<size_t>(L) * MAXB * anum * QH * D, 0);
  ofs.write(reinterpret_cast<const char*>(anc.data()), static_cast<std::streamsize>(anc.size() * sizeof(ggml_fp16_t)));
  const size_t blk_f16 = static_cast<size_t>(BLEN) * D;
  const size_t blk_q = static_cast<size_t>(BLEN) * (D / 32);
  for (int l = 0; l < L; l++) {
    for (int h = 0; h < KVH; h++) {
      for (int b = 0; b < MAXB; b++) {
        const size_t idx = (static_cast<size_t>(l) * KVH + h) * MAXB + b;
        if (kt == GGML_TYPE_F16) {
          ofs.write(reinterpret_cast<const char*>(k_f16.data() + idx * blk_f16),
                    static_cast<std::streamsize>(blk_f16 * sizeof(ggml_fp16_t)));
          ofs.write(reinterpret_cast<const char*>(v_f16.data() + idx * blk_f16),
                    static_cast<std::streamsize>(blk_f16 * sizeof(ggml_fp16_t)));
        } else if (kt == GGML_TYPE_Q4_0) {
          ofs.write(reinterpret_cast<const char*>(k_q4.data() + idx * blk_q),
                    static_cast<std::streamsize>(blk_q * sizeof(block_q4_0)));
          ofs.write(reinterpret_cast<const char*>(v_q4.data() + idx * blk_q),
                    static_cast<std::streamsize>(blk_q * sizeof(block_q4_0)));
        } else {
          ofs.write(reinterpret_cast<const char*>(k_q8.data() + idx * blk_q),
                    static_cast<std::streamsize>(blk_q * sizeof(block_q8_0)));
          ofs.write(reinterpret_cast<const char*>(v_q8.data() + idx * blk_q),
                    static_cast<std::streamsize>(blk_q * sizeof(block_q8_0)));
        }
      }
    }
    for (int b = 0; b < MAXB; b++) {
      const size_t base = (static_cast<size_t>(l) * MAXB + b) * BLEN * QH;
      ofs.write(reinterpret_cast<const char*>(imp.data() + base),
                static_cast<std::streamsize>(static_cast<size_t>(BLEN) * QH * sizeof(ggml_fp16_t)));
    }
  }
  assert(ofs.good());
}

void ref_calc_anchor(const std::vector<uint16_t>& raw_in, int L, int KVH, int QH, int D, int BLEN, int MAXB, int anum,
                     AnchorType at, ggml_type kt, const int* block_table, const int* seqlens, int /*batch_size*/,
                     std::vector<ggml_fp16_t>& out_anchor) {
  const int n_gqa = QH / KVH;
  const size_t blk_f16 = static_cast<size_t>(BLEN) * D;
  const size_t blk_q = static_cast<size_t>(BLEN) * (D / 32);
  const size_t n_anc = static_cast<size_t>(L) * MAXB * anum * QH * D;
  out_anchor.assign(n_anc, 0);
  std::memcpy(out_anchor.data(), raw_in.data() + 2, n_anc * sizeof(ggml_fp16_t));

  size_t pos = 2 + n_anc;
  std::vector<std::vector<std::vector<std::vector<ggml_fp16_t>>>> kf16(
      L, std::vector<std::vector<std::vector<ggml_fp16_t>>>(
             KVH, std::vector<std::vector<ggml_fp16_t>>(MAXB, std::vector<ggml_fp16_t>(blk_f16))));
  std::vector<std::vector<std::vector<std::vector<block_q4_0>>>> kq4(
      L, std::vector<std::vector<std::vector<block_q4_0>>>(KVH, std::vector<std::vector<block_q4_0>>(MAXB)));
  std::vector<std::vector<std::vector<std::vector<block_q8_0>>>> kq8(
      L, std::vector<std::vector<std::vector<block_q8_0>>>(KVH, std::vector<std::vector<block_q8_0>>(MAXB)));
  std::vector<std::vector<std::vector<std::vector<ggml_fp16_t>>>> imp(
      L, std::vector<std::vector<std::vector<ggml_fp16_t>>>(
             MAXB, std::vector<std::vector<ggml_fp16_t>>(BLEN, std::vector<ggml_fp16_t>(QH))));

  for (int l = 0; l < L; l++) {
    for (int h = 0; h < KVH; h++) {
      for (int b = 0; b < MAXB; b++) {
        if (kt == GGML_TYPE_F16) {
          std::memcpy(kf16[l][h][b].data(), raw_in.data() + pos, blk_f16 * 2);
          pos += blk_f16;
          pos += blk_f16;  // skip V
        } else if (kt == GGML_TYPE_Q4_0) {
          kq4[l][h][b].resize(blk_q);
          std::memcpy(kq4[l][h][b].data(), raw_in.data() + pos, blk_q * sizeof(block_q4_0));
          pos += (blk_q * sizeof(block_q4_0)) / 2;
          pos += (blk_q * sizeof(block_q4_0)) / 2;
        } else {
          kq8[l][h][b].resize(blk_q);
          std::memcpy(kq8[l][h][b].data(), raw_in.data() + pos, blk_q * sizeof(block_q8_0));
          pos += (blk_q * sizeof(block_q8_0)) / 2;
          pos += (blk_q * sizeof(block_q8_0)) / 2;
        }
      }
    }
    for (int b = 0; b < MAXB; b++) {
      for (int t = 0; t < BLEN; t++) {
        std::memcpy(imp[l][b][t].data(), raw_in.data() + pos, QH * 2);
        pos += QH;
      }
    }
  }
  assert(pos == raw_in.size());

  const size_t bstride = static_cast<size_t>(anum) * QH * D;
  const size_t sstride = static_cast<size_t>(QH) * D;
  float tmp[32];
  for (int l = 0; l < L; l++) {
    for (int b_id = 0; b_id < MAXB; b_id++) {
      if (seqlens[0] / BLEN < b_id) continue;
      const int b_idx = block_table[b_id];
      ggml_fp16_t* ba = out_anchor.data() + (static_cast<size_t>(l) * MAXB + b_idx) * bstride;
      if (at == AnchorType::DYNAMIC) {
        std::fill_n(ba, bstride, 0);
        for (int h = 0; h < QH; h++) {
          std::priority_queue<std::pair<float, std::pair<int, int>>,
                              std::vector<std::pair<float, std::pair<int, int>>>, std::greater<>>
              pq;
          for (int k = 0; k < BLEN; k++) {
            pq.push({GGML_FP16_TO_FP32(imp[l][b_idx][k][h]), {b_idx, k}});
            if (static_cast<int>(pq.size()) > anum) pq.pop();
          }
          while (!pq.empty()) {
            const int k = pq.top().second.second;
            pq.pop();
            for (int d = 0; d < D; d++) {
              float add = 0.0f;
              if (kt == GGML_TYPE_F16) {
                add = GGML_FP16_TO_FP32(kf16[l][h / n_gqa][b_idx][k * D + d]);
              } else if (kt == GGML_TYPE_Q4_0) {
                dequantize_row_q4_0(&kq4[l][h / n_gqa][b_idx][k * (D / 32) + d / 32], tmp, 32);
                add = tmp[d % 32] / 4.0f;
              } else {
                dequantize_row_q8_0(&kq8[l][h / n_gqa][b_idx][k * (D / 32) + d / 32], tmp, 32);
                add = tmp[d % 32] / 4.0f;
              }
              ggml_fp16_t& cur = ba[h * D + d];
              cur = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(cur) + add);
            }
          }
        }
      } else if (at == AnchorType::BLOCK_MEAN && kt == GGML_TYPE_F16) {
        for (int h = 0; h < QH; h++) {
          for (int k = 0; k < BLEN; k++) {
            for (int d = 0; d < D; d++) {
              ggml_fp16_t& cur = ba[h * D + d];
              cur = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(cur) +
                                      GGML_FP16_TO_FP32(kf16[l][h / n_gqa][b_idx][k * D + d]) / BLEN);
            }
          }
        }
      } else if (at == AnchorType::BLOCK_MAX && kt == GGML_TYPE_F16) {
        for (int h = 0; h < QH; h++) {
          for (int k = 0; k < BLEN; k++) {
            for (int d = 0; d < D; d++) {
              ggml_fp16_t& cur = ba[h * D + d];
              cur = GGML_FP32_TO_FP16(
                  std::max(GGML_FP16_TO_FP32(cur), GGML_FP16_TO_FP32(kf16[l][h / n_gqa][b_idx][k * D + d])));
            }
          }
        }
      } else if (at == AnchorType::FIXED_ANCHOR && kt == GGML_TYPE_F16) {
        const int stride = BLEN / anum;
        for (int h = 0; h < QH; h++) {
          for (int k = 0, tot = 0; tot < anum; k += stride, tot++) {
            for (int d = 0; d < D; d++) {
              ggml_fp16_t& cur = ba[h * D + d];
              cur = GGML_FP32_TO_FP16(GGML_FP16_TO_FP32(cur) +
                                      GGML_FP16_TO_FP32(kf16[l][h / n_gqa][b_idx][k * D + d]) / anum);
            }
          }
        }
      } else if (at == AnchorType::QUEST) {
        for (int h = 0; h < QH; h++) {
          for (int d = 0; d < D; d++) {
            ba[h * D + d] = GGML_FP32_TO_FP16(std::numeric_limits<float>::min());
            ba[sstride + h * D + d] = GGML_FP32_TO_FP16(std::numeric_limits<float>::max());
          }
        }
        for (int k = 0; k < BLEN; k++) {
          for (int h = 0; h < KVH; h++) {
            for (int d = 0; d < D; d++) {
              float v = 0.0f;
              if (kt == GGML_TYPE_F16) {
                v = GGML_FP16_TO_FP32(kf16[l][h][b_idx][k * D + d]);
              } else if (kt == GGML_TYPE_Q4_0) {
                dequantize_row_q4_0(&kq4[l][h][b_idx][k * (D / 32) + d / 32], tmp, 32);
                v = tmp[d % 32];
              } else {
                dequantize_row_q8_0(&kq8[l][h][b_idx][k * (D / 32) + d / 32], tmp, 32);
                v = tmp[d % 32];
              }
              ggml_fp16_t& mx = ba[h * D + d];
              ggml_fp16_t& mn = ba[sstride + h * D + d];
              mx = GGML_FP32_TO_FP16(std::max(v, GGML_FP16_TO_FP32(mx)));
              mn = GGML_FP32_TO_FP16(std::min(v, GGML_FP16_TO_FP32(mn)));
            }
          }
        }
      }
    }
  }
}

void test_vec_scale_guards() {
  std::mt19937 rng(20270102);
  std::uniform_real_distribution<float> dist(-50.0f, 50.0f);
  const int ns[] = {0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 257};
  const float scales[] = {0.125f, -1.0f, 0.0f, 2.5f, -0.33333334f};
  constexpr int kGuard = 16;
  const float kSentinel = -9999.25f;

  for (float sc : scales) {
    for (int n : ns) {
      std::vector<float> y(kGuard + n + kGuard, kSentinel);
      std::vector<float> ref(static_cast<size_t>(n));
      for (int i = 0; i < n; i++) {
        const float v = dist(rng);
        y[kGuard + i] = v;
        ref[i] = v * sc;
      }
      ggml_vec_scale_f32(n, y.data() + kGuard, sc);
      for (int i = 0; i < kGuard; i++) {
        assert(y[i] == kSentinel);
        assert(y[kGuard + n + i] == kSentinel);
      }
      for (int i = 0; i < n; i++) {
        assert(std::memcmp(&y[kGuard + i], &ref[i], sizeof(float)) == 0);
      }
    }
  }
}

void test_get_sincos() {
  const int L = 2, KVH = 2, QH = 4, D = 40, BLEN = 16, MAXB = 4, BATCH = 1;
  KVCacheConfig cfg(L, KVH, QH, D, BLEN, 1, AnchorType::BLOCK_MAX, GGML_TYPE_F16, RetrievalType::LAYER, 1, 1, 0, MAXB,
                    BATCH, 1);
  KVCache kv(cfg);
  std::mt19937 rng(42);
  std::vector<ggml_fp16_t> sin_in(MAXB * BLEN * D), cos_in(MAXB * BLEN * D);
  for (size_t i = 0; i < sin_in.size(); i++) {
    sin_in[i] = static_cast<ggml_fp16_t>(rng() & 0xFFFF);
    cos_in[i] = static_cast<ggml_fp16_t>(rng() & 0xFFFF);
  }
  kv.get_sincos(sin_in.data(), cos_in.data(), 0);
  kv.get_sincos(sin_in.data(), cos_in.data(), 17);
  kv.get_sincos(sin_in.data(), cos_in.data(), MAXB * BLEN);
  kv.get_sincos(sin_in.data(), cos_in.data(), MAXB * BLEN + 10);
}

void test_anchors_clear_and_io(const std::string& tmpdir) {
  std::mt19937 rng(20270102);
  std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

  struct Case {
    const char* name;
    AnchorType at;
    ggml_type kt;
    RetrievalType rt;
    int head_dim;
    int anum;
    int seqlen;
  };
  Case cases[] = {
    {"DYN_F16_a1_d128", AnchorType::DYNAMIC, GGML_TYPE_F16, RetrievalType::LAYER, 128, 1, 128},
    {"DYN_F16_a4_d40", AnchorType::DYNAMIC, GGML_TYPE_F16, RetrievalType::KVHEAD, 40, 4, 128},
    {"DYN_Q4_a1_d64", AnchorType::DYNAMIC, GGML_TYPE_Q4_0, RetrievalType::LAYER, 64, 1, 128},
    {"DYN_Q8_a1_d128", AnchorType::DYNAMIC, GGML_TYPE_Q8_0, RetrievalType::LAYER, 128, 1, 128},
    {"MEAN_F16_d128", AnchorType::BLOCK_MEAN, GGML_TYPE_F16, RetrievalType::LAYER, 128, 1, 128},
    {"MAX_F16_d40", AnchorType::BLOCK_MAX, GGML_TYPE_F16, RetrievalType::LAYER, 40, 1, 128},
    {"FIXED_F16_a4", AnchorType::FIXED_ANCHOR, GGML_TYPE_F16, RetrievalType::LAYER, 64, 4, 128},
    {"QUEST_F16_d128", AnchorType::QUEST, GGML_TYPE_F16, RetrievalType::LAYER, 128, 2, 128},
    {"QUEST_Q4_d64", AnchorType::QUEST, GGML_TYPE_Q4_0, RetrievalType::LAYER, 64, 2, 128},
    {"QUEST_Q8_d128", AnchorType::QUEST, GGML_TYPE_Q8_0, RetrievalType::LAYER, 128, 2, 128},
  };

  WorkerPool pool(1);
  for (const auto& c : cases) {
    const int L = 3, KVH = 2, QH = 8, BLEN = 64, MAXB = 4, BATCH = 1;
    const size_t total_f16 = static_cast<size_t>(L) * KVH * MAXB * BLEN * c.head_dim;
    const size_t total_q = static_cast<size_t>(L) * KVH * MAXB * BLEN * (c.head_dim / 32);
    std::vector<ggml_fp16_t> kf16(total_f16), vf16(total_f16);
    std::vector<block_q4_0> kq4(total_q), vq4(total_q);
    std::vector<block_q8_0> kq8(total_q), vq8(total_q);
    std::vector<ggml_fp16_t> imp(static_cast<size_t>(L) * MAXB * BLEN * QH);

    std::vector<float> tmp(static_cast<size_t>(BLEN) * c.head_dim);
    for (size_t i = 0; i < total_f16; i++) {
      kf16[i] = GGML_FP32_TO_FP16(dist(rng));
      vf16[i] = GGML_FP32_TO_FP16(dist(rng));
    }
    if (c.head_dim % 32 == 0) {
      const size_t nb = static_cast<size_t>(BLEN) * (c.head_dim / 32);
      for (size_t b = 0; b < static_cast<size_t>(L) * KVH * MAXB; b++) {
        for (size_t i = 0; i < tmp.size(); i++) tmp[i] = dist(rng);
        quantize_row_q4_0(tmp.data(), kq4.data() + b * nb, static_cast<int64_t>(tmp.size()));
        quantize_row_q4_0(tmp.data(), vq4.data() + b * nb, static_cast<int64_t>(tmp.size()));
        quantize_row_q8_0(tmp.data(), kq8.data() + b * nb, static_cast<int64_t>(tmp.size()));
        quantize_row_q8_0(tmp.data(), vq8.data() + b * nb, static_cast<int64_t>(tmp.size()));
      }
    }
    for (size_t i = 0; i < imp.size(); i++) imp[i] = GGML_FP32_TO_FP16(dist(rng));

    const std::string in_path = tmpdir + "/" + c.name + "_in.bin";
    const std::string out_path = tmpdir + "/" + c.name + "_out.bin";
    write_kv_fixture(in_path, L, KVH, QH, c.head_dim, BLEN, MAXB, c.anum, c.kt, kf16, kq4, kq8, vf16, vq4, vq8, imp);

    KVCacheConfig cfg(L, KVH, QH, c.head_dim, BLEN, c.anum, c.at, c.kt, c.rt, 1, 1, 0, MAXB, BATCH, 1);
    KVCache kv(cfg);
    kv.BlockResize(MAXB);
    kv.load_kvcache(in_path, &pool);
    assert(kv.get_cache_total_len() == MAXB * BLEN);
    assert(kv.get_block_num(0) == MAXB);

    // Non-identity block table + partial seqlen (3 of 4 blocks active, block 3 skipped)
    int block_table[MAXB] = {2, 0, 3, 1};
    int id_table[MAXB] = {0, 1, 2, 3};
    int seqlens[BATCH] = {c.seqlen};

    kv.calc_anchor_all_layers(block_table, seqlens, BATCH, MAXB, &pool);
    kv.dump_kvcache(id_table, MAXB * BLEN, out_path, &pool);

    // 1. Verify exact binary size & anchor accuracy vs independent reference
    const auto raw_in = read_file_u16(in_path);
    const auto raw_out = read_file_u16(out_path);
    assert(raw_in.size() == raw_out.size());

    std::vector<ggml_fp16_t> ref_anc;
    ref_calc_anchor(raw_in, L, KVH, QH, c.head_dim, BLEN, MAXB, c.anum, c.at, c.kt, block_table, seqlens, BATCH,
                    ref_anc);
    const size_t n_anc = ref_anc.size();
    float max_err = 0.0f;
    for (size_t i = 0; i < n_anc; i++) {
      const float got = GGML_FP16_TO_FP32(raw_out[2 + i]);
      const float ref = GGML_FP16_TO_FP32(ref_anc[i]);
      const float err = fabsf(got - ref);
      if (err > max_err) max_err = err;
      if (c.at == AnchorType::BLOCK_MAX || c.at == AnchorType::QUEST ||
          (c.at == AnchorType::DYNAMIC && c.anum == 1)) {
        assert(raw_out[2 + i] == ref_anc[i] || (got == 0.0f && ref == 0.0f));
      } else {
        assert(err <= 2e-2f);
      }
    }

    // 2. Verify load_kvcache round-trip (including Q8_0!)
    KVCache kv2(cfg);
    kv2.BlockResize(MAXB);
    kv2.load_kvcache(out_path, &pool);
    const std::string rt_path = tmpdir + "/" + c.name + "_rt.bin";
    kv2.dump_kvcache(id_table, MAXB * BLEN, rt_path, &pool);
    const auto raw_rt = read_file_u16(rt_path);
    assert(raw_rt == raw_out);

    // 3. Verify clear_importance_all_layers & clear_kvcache_all_layers zero active blocks {0, 2, 3}
    //    and preserve skipped block 1 (since block_table = {2, 0, 3, 1}, block_id=3 -> block_idx=1 is skipped).
    kv.clear_importance_all_layers(block_table, seqlens, BATCH, MAXB, &pool);
    kv.clear_kvcache_all_layers(block_table, seqlens, BATCH, MAXB, &pool);
    const std::string clr_path = tmpdir + "/" + c.name + "_clr.bin";
    kv.dump_kvcache(id_table, MAXB * BLEN, clr_path, &pool);
    const auto raw_clr = read_file_u16(clr_path);
    assert(raw_clr.size() == raw_out.size());

    // Anchor region [2, 2 + n_anc) is untouched by clear_*
    assert(std::memcmp(raw_clr.data() + 2, raw_out.data() + 2, n_anc * 2) == 0);

    // Per-layer layout: [K/V for all KVH x MAXB blocks], followed by [importance for all MAXB x BLEN tokens]
    const size_t kv_base = 2 + n_anc;
    const size_t blk_bytes = (c.kt == GGML_TYPE_F16)
                                 ? (static_cast<size_t>(BLEN) * c.head_dim * sizeof(ggml_fp16_t))
                                 : (c.kt == GGML_TYPE_Q4_0
                                        ? (static_cast<size_t>(BLEN) * (c.head_dim / 32) * sizeof(block_q4_0))
                                        : (static_cast<size_t>(BLEN) * (c.head_dim / 32) * sizeof(block_q8_0)));
    const size_t blk_u16 = blk_bytes / 2;
    const size_t layer_kv_u16 = static_cast<size_t>(KVH) * MAXB * 2 * blk_u16;
    const size_t imp_blk_u16 = static_cast<size_t>(BLEN) * QH;
    const size_t layer_imp_u16 = static_cast<size_t>(MAXB) * imp_blk_u16;
    assert(kv_base + static_cast<size_t>(L) * (layer_kv_u16 + layer_imp_u16) == raw_clr.size());

    for (int l = 0; l < L; l++) {
      const size_t layer_base = kv_base + static_cast<size_t>(l) * (layer_kv_u16 + layer_imp_u16);
      for (int h = 0; h < KVH; h++) {
        for (int b = 0; b < MAXB; b++) {
          const size_t idx = static_cast<size_t>(h) * MAXB + b;
          const size_t k_off = layer_base + idx * 2 * blk_u16;
          const size_t v_off = k_off + blk_u16;
          if (b == 1) {
            assert(std::memcmp(raw_clr.data() + k_off, raw_out.data() + k_off, blk_bytes) == 0);
            assert(std::memcmp(raw_clr.data() + v_off, raw_out.data() + v_off, blk_bytes) == 0);
          } else {
            const std::vector<uint16_t> zeros(blk_u16, 0);
            assert(std::memcmp(raw_clr.data() + k_off, zeros.data(), blk_bytes) == 0);
            assert(std::memcmp(raw_clr.data() + v_off, zeros.data(), blk_bytes) == 0);
          }
        }
      }
      // Importance region: zeroed for active blocks {0,2,3} only when DYNAMIC; preserved for skipped block 1
      const size_t imp_base = layer_base + layer_kv_u16;
      for (int b = 0; b < MAXB; b++) {
        const size_t i_off = imp_base + static_cast<size_t>(b) * imp_blk_u16;
        if (c.at != AnchorType::DYNAMIC || b == 1) {
          assert(std::memcmp(raw_clr.data() + i_off, raw_out.data() + i_off, imp_blk_u16 * 2) == 0);
        } else {
          const std::vector<uint16_t> zeros(imp_blk_u16, 0);
          assert(std::memcmp(raw_clr.data() + i_off, zeros.data(), imp_blk_u16 * 2) == 0);
        }
      }
    }

    std::remove(in_path.c_str());
    std::remove(out_path.c_str());
    std::remove(rt_path.c_str());
    std::remove(clr_path.c_str());
  }
}

void test_io_errors(const std::string& tmpdir) {
  WorkerPool pool(1);
  KVCacheConfig cfg(1, 1, 2, 32, 16, 1, AnchorType::BLOCK_MAX, GGML_TYPE_F16, RetrievalType::LAYER, 1, 1, 0, 2, 1, 1);
  KVCache kv(cfg);
  kv.BlockResize(2);

  bool threw_missing = false;
  try {
    kv.load_kvcache(tmpdir + "/nonexistent_kv_file.bin", &pool);
  } catch (const std::runtime_error&) {
    threw_missing = true;
  }
  assert(threw_missing);

  const std::string trunc_path = tmpdir + "/truncated_kv_file.bin";
  {
    std::ofstream ofs(trunc_path, std::ios::binary);
    const int len = 32;
    ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
  }
  bool threw_trunc = false;
  try {
    kv.load_kvcache(trunc_path, &pool);
  } catch (const std::runtime_error&) {
    threw_trunc = true;
  }
  assert(threw_trunc);
  std::remove(trunc_path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  const std::string tmpdir = (argc > 1) ? argv[1] : ".";
  test_vec_scale_guards();
  test_get_sincos();
  test_anchors_clear_and_io(tmpdir);
  test_io_errors(tmpdir);
  std::printf("test_kvcache_utils_io: ALL PASSED\n");
  return 0;
}
