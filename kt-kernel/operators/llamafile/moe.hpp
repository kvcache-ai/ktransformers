#ifndef LLAMAFILE_MOE_HPP
#define LLAMAFILE_MOE_HPP
#ifdef FORWARD_TIME_PROFILE
#include <fmt/format.h>
#endif
#include <numa.h>
#include <numaif.h>
#include <sys/mman.h>  // madvise / MADV_WILLNEED (warm the aliased GGUF mmap into page cache)
#include <unistd.h>    // sysconf(_SC_PAGESIZE)

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

#include "../../cpu_backend/shared_mem_buffer.h"
#include "../../cpu_backend/worker_pool.h"
#include "../moe-tp.hpp"
#include "conversion.h"
#include "llama.cpp/ggml-impl.h"
#include "llama.cpp/ggml-quants.h"
#include "llama.cpp/ggml.h"
#include "llamafile/sgemm.h"
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
namespace {

inline const float* kt_e8m0_half_lut() {
  alignas(64) static const auto lut = []() {
    std::array<float, 256> t{};
    for (int e = 0; e < 256; ++e) {
      uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
      float f;
      std::memcpy(&f, &bits, sizeof(float));
      t[e] = f;
    }
    return t;
  }();
  return lut.data();
}

inline float kt_fp16_to_fp32_fast(ggml_fp16_t d) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) || defined(__ARM_FP16_FORMAT_IEEE)
  __fp16 h;
  std::memcpy(&h, &d, sizeof(h));
  return static_cast<float>(h);
#else
  return GGML_FP16_TO_FP32(d);
#endif
}

// 4-row ARM64 NEON MXFP4 x Q8_0 GEMV microkernel.
// Preserves the exact 2-block (sumv0 + sumv1) accumulation order of ggml_vec_dot_mxfp4_q8_0
// for 0-ULP bit-exact output while loading Q8_0 activations once across 4 rows.
inline void kt_mxfp4_q8_0_gemv4_neon(int nb, const block_mxfp4* __restrict r0, const block_mxfp4* __restrict r1,
                                     const block_mxfp4* __restrict r2, const block_mxfp4* __restrict r3,
                                     const block_q8_0* __restrict y, const float* __restrict y_d,
                                     float* __restrict out) {
  static constexpr int8_t kMxfp4Vals[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float* __restrict e_lut = kt_e8m0_half_lut();
  const int8x16_t values = vld1q_s8(kMxfp4Vals);
  const uint8x16_t m4b = vdupq_n_u8(0x0f);
  float32x4_t s0_0 = vdupq_n_f32(0.0f), s0_1 = vdupq_n_f32(0.0f);
  float32x4_t s1_0 = vdupq_n_f32(0.0f), s1_1 = vdupq_n_f32(0.0f);
  float32x4_t s2_0 = vdupq_n_f32(0.0f), s2_1 = vdupq_n_f32(0.0f);
  float32x4_t s3_0 = vdupq_n_f32(0.0f), s3_1 = vdupq_n_f32(0.0f);
  const int pf_blocks = (nb >= 32) ? 16 : 0;
  int ib = 0;
  for (; ib + 1 < nb; ib += 2) {
    if (pf_blocks && ib + pf_blocks < nb) {
      __builtin_prefetch(r0 + ib + pf_blocks, 0, 0);
      __builtin_prefetch(r1 + ib + pf_blocks, 0, 0);
      __builtin_prefetch(r2 + ib + pf_blocks, 0, 0);
      __builtin_prefetch(r3 + ib + pf_blocks, 0, 0);
    }
    const int8x16_t y0_lo = vld1q_s8(y[ib + 0].qs);
    const int8x16_t y0_hi = vld1q_s8(y[ib + 0].qs + 16);
    const int8x16_t y1_lo = vld1q_s8(y[ib + 1].qs);
    const int8x16_t y1_hi = vld1q_s8(y[ib + 1].qs + 16);
    const float dy0 = y_d[ib + 0];
    const float dy1 = y_d[ib + 1];

#define KT_MOE_MXFP4_ROW(RP, S0, S1)                                                                \
  do {                                                                                              \
    const uint8x16_t b0 = vld1q_u8((RP)[ib + 0].qs);                                                \
    const uint8x16_t b1 = vld1q_u8((RP)[ib + 1].qs);                                                \
    const int8x16_t q0_lo = vqtbl1q_s8(values, vandq_u8(b0, m4b));                                  \
    const int8x16_t q0_hi = vqtbl1q_s8(values, vshrq_n_u8(b0, 4));                                  \
    const int8x16_t q1_lo = vqtbl1q_s8(values, vandq_u8(b1, m4b));                                  \
    const int8x16_t q1_hi = vqtbl1q_s8(values, vshrq_n_u8(b1, 4));                                  \
    const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0_lo, y0_lo), q0_hi, y0_hi);          \
    const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1_lo, y1_lo), q1_hi, y1_hi);          \
    (S0) = vfmaq_n_f32((S0), vcvtq_f32_s32(p0), e_lut[(RP)[ib + 0].e] * dy0);                       \
    (S1) = vfmaq_n_f32((S1), vcvtq_f32_s32(p1), e_lut[(RP)[ib + 1].e] * dy1);                       \
  } while (0)
    KT_MOE_MXFP4_ROW(r0, s0_0, s0_1);
    KT_MOE_MXFP4_ROW(r1, s1_0, s1_1);
    KT_MOE_MXFP4_ROW(r2, s2_0, s2_1);
    KT_MOE_MXFP4_ROW(r3, s3_0, s3_1);
#undef KT_MOE_MXFP4_ROW
  }
  out[0] = vaddvq_f32(vaddq_f32(s0_0, s0_1));
  out[1] = vaddvq_f32(vaddq_f32(s1_0, s1_1));
  out[2] = vaddvq_f32(vaddq_f32(s2_0, s2_1));
  out[3] = vaddvq_f32(vaddq_f32(s3_0, s3_1));
  if (ib < nb) {
    const block_mxfp4* rows[4] = {r0, r1, r2, r3};
    for (int rr = 0; rr < 4; ++rr) {
      const float d = y_d[ib] * e_lut[rows[rr][ib].e];
      int sumi1 = 0, sumi2 = 0;
      for (int q = 0; q < QK_MXFP4 / 2; ++q) {
        sumi1 += y[ib].qs[q] * kMxfp4Vals[rows[rr][ib].qs[q] & 0xf];
        sumi2 += y[ib].qs[q + QK_MXFP4 / 2] * kMxfp4Vals[rows[rr][ib].qs[q] >> 4];
      }
      out[rr] += d * (sumi1 + sumi2);
    }
  }
}

// Specialized 4-row ARM64 NEON MXFP4 x Q8_0 microkernel for short contiguous rows (e.g. down_proj, nb=16, 1088 B / 4 rows).
// Streams software prefetches across all cache lines of `pf_next` (the next 4-row tile or next expert)
// while computing the current 4 rows, preserving 0-ULP bit-exact output with ggml_vec_dot_mxfp4_q8_0.
inline void kt_mxfp4_q8_0_gemv4_short_neon(int nb, const block_mxfp4* __restrict base,
                                           const block_mxfp4* __restrict pf_next,
                                           const block_q8_0* __restrict y, const float* __restrict y_d,
                                           float* __restrict out) {
  static constexpr int8_t kMxfp4Vals[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  const float* __restrict e_lut = kt_e8m0_half_lut();
  const int8x16_t values = vld1q_s8(kMxfp4Vals);
  const uint8x16_t m4b = vdupq_n_u8(0x0f);
  const block_mxfp4* __restrict r0 = base + 0 * nb;
  const block_mxfp4* __restrict r1 = base + 1 * nb;
  const block_mxfp4* __restrict r2 = base + 2 * nb;
  const block_mxfp4* __restrict r3 = base + 3 * nb;
  const char* __restrict pf_bytes = reinterpret_cast<const char*>(pf_next);
  float32x4_t s0_0 = vdupq_n_f32(0.0f), s0_1 = vdupq_n_f32(0.0f);
  float32x4_t s1_0 = vdupq_n_f32(0.0f), s1_1 = vdupq_n_f32(0.0f);
  float32x4_t s2_0 = vdupq_n_f32(0.0f), s2_1 = vdupq_n_f32(0.0f);
  float32x4_t s3_0 = vdupq_n_f32(0.0f), s3_1 = vdupq_n_f32(0.0f);
  int ib = 0;
  for (; ib + 1 < nb; ib += 2) {
    if (pf_bytes) {
      // Each ib+=2 step processes 136 B across 4 rows (~2.1 cache lines); prefetch 2 cache lines of pf_next.
      const size_t off = static_cast<size_t>(ib) * 68;
      __builtin_prefetch(pf_bytes + off, 0, 0);
      __builtin_prefetch(pf_bytes + off + 64, 0, 0);
    }
    const int8x16_t y0_lo = vld1q_s8(y[ib + 0].qs);
    const int8x16_t y0_hi = vld1q_s8(y[ib + 0].qs + 16);
    const int8x16_t y1_lo = vld1q_s8(y[ib + 1].qs);
    const int8x16_t y1_hi = vld1q_s8(y[ib + 1].qs + 16);
    const float dy0 = y_d[ib + 0];
    const float dy1 = y_d[ib + 1];

#define KT_MOE_MXFP4_SROW(RP, S0, S1)                                                               \
  do {                                                                                              \
    const uint8x16_t b0 = vld1q_u8((RP)[ib + 0].qs);                                                \
    const uint8x16_t b1 = vld1q_u8((RP)[ib + 1].qs);                                                \
    const int8x16_t q0_lo = vqtbl1q_s8(values, vandq_u8(b0, m4b));                                  \
    const int8x16_t q0_hi = vqtbl1q_s8(values, vshrq_n_u8(b0, 4));                                  \
    const int8x16_t q1_lo = vqtbl1q_s8(values, vandq_u8(b1, m4b));                                  \
    const int8x16_t q1_hi = vqtbl1q_s8(values, vshrq_n_u8(b1, 4));                                  \
    const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0_lo, y0_lo), q0_hi, y0_hi);          \
    const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1_lo, y1_lo), q1_hi, y1_hi);          \
    (S0) = vfmaq_n_f32((S0), vcvtq_f32_s32(p0), e_lut[(RP)[ib + 0].e] * dy0);                       \
    (S1) = vfmaq_n_f32((S1), vcvtq_f32_s32(p1), e_lut[(RP)[ib + 1].e] * dy1);                       \
  } while (0)
    KT_MOE_MXFP4_SROW(r0, s0_0, s0_1);
    KT_MOE_MXFP4_SROW(r1, s1_0, s1_1);
    KT_MOE_MXFP4_SROW(r2, s2_0, s2_1);
    KT_MOE_MXFP4_SROW(r3, s3_0, s3_1);
#undef KT_MOE_MXFP4_SROW
  }
  out[0] = vaddvq_f32(vaddq_f32(s0_0, s0_1));
  out[1] = vaddvq_f32(vaddq_f32(s1_0, s1_1));
  out[2] = vaddvq_f32(vaddq_f32(s2_0, s2_1));
  out[3] = vaddvq_f32(vaddq_f32(s3_0, s3_1));
  if (ib < nb) {
    const block_mxfp4* rows[4] = {r0, r1, r2, r3};
    for (int rr = 0; rr < 4; ++rr) {
      const float d = y_d[ib] * e_lut[rows[rr][ib].e];
      int sumi1 = 0, sumi2 = 0;
      for (int q = 0; q < QK_MXFP4 / 2; ++q) {
        sumi1 += y[ib].qs[q] * kMxfp4Vals[rows[rr][ib].qs[q] & 0xf];
        sumi2 += y[ib].qs[q + QK_MXFP4 / 2] * kMxfp4Vals[rows[rr][ib].qs[q] >> 4];
      }
      out[rr] += d * (sumi1 + sumi2);
    }
  }
}

}  // namespace
#endif

// ---------------------------------------------------------------------------
// KT_MOE_PHASE_TIMING=1 accumulates the per-stage cost of decode
// (forward_one): input quantization, the gate+up job, the down job, and the
// TP-level merge.  It is meant for locating the fixed per-call overhead.
// When the env var is unset the cost is a single getenv plus a branch, so the
// instrumentation is non-perturbing.  One averaged line is printed to stderr
// every kt_phase_report_interval() calls per TP partition.
// Thread safety: forward_one for a given tp_part_idx runs serially within the
// decode stream (layer by layer), and different TP partitions write to
// different slots, so no atomics are required.
// ---------------------------------------------------------------------------
static inline bool kt_phase_timing_on() {
  static const bool on = std::getenv("KT_MOE_PHASE_TIMING") != nullptr;
  return on;
}
// How many accumulated calls to average over before printing one report line.
// Override with KT_MOE_PHASE_TIMING_INTERVAL; the default is only a convenient
// order of magnitude, not a model-specific constant.
static inline uint64_t kt_phase_report_interval() {
  static const uint64_t interval = [] {
    const char* raw = std::getenv("KT_MOE_PHASE_TIMING_INTERVAL");
    const uint64_t parsed = raw ? std::strtoull(raw, nullptr, 10) : 0;
    return parsed ? parsed : 4096;
  }();
  return interval;
}
struct KtPhaseAcc {
  uint64_t calls = 0;
  uint64_t quant_ns = 0, gateup_ns = 0, down_ns = 0;
};
inline KtPhaseAcc g_kt_phase_acc[16];

inline void debug_quant(void* input, ggml_type type) {
  std::vector<float> output(ggml_blck_size(type));
  to_float(input, output.data(), ggml_blck_size(type), type);
  for (size_t i = 0; i < 10; i++) {
    printf("%f ", output[i]);
  }
  printf("\n");
}

// ---------------------------------------------------------------------------
// kt_effective_vec_dot_type
//   Works around the incomplete BF16 path of the llamafile sgemm on aarch64
//   cores without SVE and without i8mm (armv8.2-a + fp16 + dotprod only):
//
//   * BF16 weight with BF16 input: the ARM_NEON path in
//     tinyblas_cpu_sgemm.inc requires `Btype == GGML_TYPE_F32` and otherwise
//     returns NOT_SUPPORTED, but the ggml type traits report
//     `vec_dot_type = BF16` for BF16.  forward_one/forward_many therefore feed
//     a BF16 input to the sgemm, llamafile_sgemm returns false and the caller
//     throws "llamafile not supported".
//
//   * Fix: on aarch64 without SVE, declare the effective vec_dot_type of a
//     BF16 weight to be F32.  The input path then runs to_float(bf16 -> fp32)
//     followed by a memcpy into the F32 buffer (from_float() already
//     short-circuits to a memcpy for F32 in conversion.h), and the buffer is
//     sized for fp32 (4 bytes/elem), i.e. twice the BF16 size, which is enough
//     to hold the fp32 data.  The sgemm then takes the
//     `Atype=BF16, Btype=F32, Ctype=F32` path that ARM_NEON already supports.
//
//   * Cores with SVE keep the original BF16-BF16 path so their existing
//     performance tuning is untouched.
//   * Other weight types (Q8_0, Q4_K, ...) keep their original vec_dot_type.
// ---------------------------------------------------------------------------
static inline ggml_type kt_effective_vec_dot_type(ggml_type weight_type) {
#if defined(__aarch64__) && !defined(__ARM_FEATURE_SVE)
  if (weight_type == GGML_TYPE_BF16) {
    return GGML_TYPE_F32;
  }
#endif
  return ggml_internal_get_type_traits(weight_type).vec_dot_type;
}

class LLAMA_MOE_TP {
 private:
  GeneralMOEConfig config_;
  int tp_part_idx;

  uint8_t* m_local_gate_proj_;  // [expert_num * intermediate_size * hidden_size ( /32 if quantized)]
  uint8_t* m_local_up_proj_;    // [expert_num * intermediate_size * hidden_size ( /32 if quantized)]
  uint8_t* m_local_down_proj_;  // [expert_num * hidden_size * intermediate_size ( /32 if quantized)]
  // Single-NUMA (tp_count==1): the three proj pointers ALIAS the source GGUF mmap instead of
  // owning a memcpy'd copy (see load_weights identity short-circuit). When true, the ctor's
  // lazy new[] reservations were freed and these must NOT be delete[]'d (they point into mmap).
  bool m_weights_aliased_ = false;

  float* s_input_fp32_;    // [hidden_size]
  uint8_t* s_gate_input_;  // [hidden_size * ggml_type_size(ggml_internal_get_type_traits(gate_type).vec_dot_type) /
                           // ggml_blck_size(ggml_internal_get_type_traits(gate_type).vec_dot_type)]
  uint8_t* s_up_input_;    // [hidden_size * ggml_type_size(ggml_internal_get_type_traits(up_type).vec_dot_type) /
                           // ggml_blck_size(ggml_internal_get_type_traits(up_type).vec_dot_type)]
  std::vector<float*> s_gate_output_;        // [routed_expert_num, intermediate_size]
  std::vector<float*> s_up_output_;          // [routed_expert_num, intermediate_size]
  std::vector<float*> s_intermediate_fp32_;  // [routed_expert_num, intermediate_size]
  std::vector<uint8_t*> s_down_input_;       // [routed_expert_num, intermediate_size *
                                             // ggml_type_size(ggml_internal_get_type_traits(down_type).vec_dot_type) /
                                             // ggml_blck_size(ggml_internal_get_type_traits(down_type).vec_dot_type)]
  std::vector<float*> s_down_output_;        // [routed_expert_num, hidden_size]
  float* s_output_fp32_;                     // [hidden_size]

  std::vector<float*> m_input_fp32_;    // [group_max_len, hidden_size]
  std::vector<uint8_t*> m_gate_input_;  // [group_max_len, hidden_size *
                                        // ggml_type_size(ggml_internal_get_type_traits(gate_type).vec_dot_type) /
                                        // ggml_blck_size(ggml_internal_get_type_traits(gate_type).vec_dot_type)]
  std::vector<uint8_t*>
      m_up_input_;  // [group_max_len, hidden_size * ggml_type_size(ggml_internal_get_type_traits(up_type).vec_dot_type)
                    // / ggml_blck_size(ggml_internal_get_type_traits(up_type).vec_dot_type)]
  uint8_t* m_local_gate_input_;        // [routed_expert_num * group_max_len * hidden_size *
                                       // ggml_type_size(ggml_internal_get_type_traits(gate_type).vec_dot_type) /
                                       // ggml_blck_size(ggml_internal_get_type_traits(gate_type).vec_dot_type)]
  uint8_t* m_local_up_input_;          // [routed_expert_num * group_max_len * hidden_size *
                                       // ggml_type_size(ggml_internal_get_type_traits(up_type).vec_dot_type) /
                                       // ggml_blck_size(ggml_internal_get_type_traits(up_type).vec_dot_type)]
  float* m_local_gate_output_;         // [routed_expert_num * group_max_len * intermediate_size]
  float* m_local_up_output_;           // [routed_expert_num * group_max_len * intermediate_size]
  float* m_local_intermediate_fp32_;   // [routed_expert_num * group_max_len * intermediate_size]
  uint8_t* m_local_down_input_;        // [routed_expert_num * group_max_len * intermediate_size *
                                       // ggml_type_size(ggml_internal_get_type_traits(down_type).vec_dot_type) /
                                       // ggml_blck_size(ggml_internal_get_type_traits(down_type).vec_dot_type)]
  float* m_local_down_output_;         // [routed_expert_num * group_max_len * hidden_size]
  std::vector<float*> m_output_fp32_;  // [group_max_len, hidden_size]

  std::vector<std::vector<int>> m_local_pos_;          // [group_max_len, routed_expert_num]
  std::vector<int> m_local_num_;                       // [expert_num]
  std::vector<int> m_expert_id_map_;                   // [expert_num]
  std::vector<uint8_t*> m_local_gate_input_ptr_;       // [expert_num]
  std::vector<uint8_t*> m_local_up_input_ptr_;         // [expert_num]
  std::vector<float*> m_local_gate_output_ptr_;        // [expert_num]
  std::vector<float*> m_local_up_output_ptr_;          // [expert_num]
  std::vector<float*> m_local_intermediate_fp32_ptr_;  // [expert_num]
  std::vector<uint8_t*> m_local_down_input_ptr_;       // [expert_num]
  std::vector<float*> m_local_down_output_ptr_;        // [expert_num]
 public:
  using input_t = ggml_bf16_t;
  using output_t = float;

  LLAMA_MOE_TP(GeneralMOEConfig config, int tp_part_idx) : config_(config), tp_part_idx(tp_part_idx) {
    MemoryRequest mem_requests;
    mem_requests.append_pointer(&s_input_fp32_, sizeof(float) * config_.hidden_size);
    mem_requests.append_pointer(
        &s_gate_input_, config_.hidden_size *
                            ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)) /
                            ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)));
    mem_requests.append_pointer(
        &s_up_input_, config_.hidden_size *
                          ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)) /
                          ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)));
    s_gate_output_.resize(config_.num_experts_per_tok);
    s_up_output_.resize(config_.num_experts_per_tok);
    s_intermediate_fp32_.resize(config_.num_experts_per_tok);
    s_down_input_.resize(config_.num_experts_per_tok);
    s_down_output_.resize(config_.num_experts_per_tok);
    for (int i = 0; i < config_.num_experts_per_tok; i++) {
      mem_requests.append_pointer(&s_gate_output_[i], sizeof(float) * config_.intermediate_size);
      mem_requests.append_pointer(&s_up_output_[i], sizeof(float) * config_.intermediate_size);
      mem_requests.append_pointer(&s_intermediate_fp32_[i], sizeof(float) * config_.intermediate_size);
      mem_requests.append_pointer(
          &s_down_input_[i],
          config_.intermediate_size *
              ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) /
              ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)));
      mem_requests.append_pointer(&s_down_output_[i], sizeof(float) * config_.hidden_size);
    }
    mem_requests.append_pointer(&s_output_fp32_, sizeof(float) * config_.hidden_size);
    shared_mem_buffer_numa.alloc(tp_part_idx, this, mem_requests);
    // shared_mem_buffer.alloc(this, mem_requests);

    m_input_fp32_.resize(config_.group_max_len);
    m_gate_input_.resize(config_.group_max_len);
    m_up_input_.resize(config_.group_max_len);
    for (int i = 0; i < config_.group_max_len; i++) {
      mem_requests.append_pointer(&m_input_fp32_[i], sizeof(float) * config_.hidden_size);
      mem_requests.append_pointer(
          &m_gate_input_[i],
          config_.hidden_size *
              ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)) /
              ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)));
      mem_requests.append_pointer(
          &m_up_input_[i], config_.hidden_size *
                               ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)) /
                               ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)));
    }
    mem_requests.append_pointer(
        &m_local_gate_input_,
        config_.num_experts_per_tok * config_.group_max_len * config_.hidden_size *
            ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)) /
            ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)));
    mem_requests.append_pointer(
        &m_local_up_input_, config_.num_experts_per_tok * config_.group_max_len * config_.hidden_size *
                                ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)) /
                                ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)));
    mem_requests.append_pointer(&m_local_gate_output_, sizeof(float) * config_.num_experts_per_tok *
                                                           config_.group_max_len * config_.intermediate_size);
    mem_requests.append_pointer(&m_local_up_output_, sizeof(float) * config_.num_experts_per_tok *
                                                         config_.group_max_len * config_.intermediate_size);
    mem_requests.append_pointer(&m_local_intermediate_fp32_, sizeof(float) * config_.num_experts_per_tok *
                                                                 config_.group_max_len * config_.intermediate_size);
    mem_requests.append_pointer(
        &m_local_down_input_,
        config_.num_experts_per_tok * config_.group_max_len * config_.intermediate_size *
            ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) /
            ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)));
    mem_requests.append_pointer(&m_local_down_output_, sizeof(float) * config_.num_experts_per_tok *
                                                           config_.group_max_len * config_.hidden_size);
    m_output_fp32_.resize(config_.group_max_len);
    for (int i = 0; i < config_.group_max_len; i++) {
      mem_requests.append_pointer(&m_output_fp32_[i], sizeof(float) * config_.hidden_size);
    }
    shared_mem_buffer_numa.alloc(tp_part_idx, this, mem_requests);
    // shared_mem_buffer.alloc(this, m_mem_requests);

    m_local_pos_.resize(config_.group_max_len);
    for (int i = 0; i < config_.group_max_len; i++) {
      m_local_pos_[i].resize(config_.num_experts_per_tok);
    }
    m_expert_id_map_.resize(config_.expert_num);
    m_local_num_.resize(config_.expert_num);
    m_local_gate_input_ptr_.resize(config_.expert_num);
    m_local_up_input_ptr_.resize(config_.expert_num);
    m_local_gate_output_ptr_.resize(config_.expert_num);
    m_local_up_output_ptr_.resize(config_.expert_num);
    m_local_intermediate_fp32_ptr_.resize(config_.expert_num);
    m_local_down_input_ptr_.resize(config_.expert_num);
    m_local_down_output_ptr_.resize(config_.expert_num);

    auto size = 1ll * config.expert_num * config.intermediate_size * config.hidden_size;
    m_local_up_proj_ =
        new uint8_t[size * ggml_type_size((ggml_type)config.up_type) / ggml_blck_size((ggml_type)config.up_type)];

    m_local_gate_proj_ =
        new uint8_t[size * ggml_type_size((ggml_type)config.gate_type) / ggml_blck_size((ggml_type)config.gate_type)];
    m_local_down_proj_ =
        new uint8_t[size * ggml_type_size((ggml_type)config.down_type) / ggml_blck_size((ggml_type)config.down_type)];
  }

  ~LLAMA_MOE_TP() { shared_mem_buffer_numa.dealloc(tp_part_idx, this); }

  void load_weights(int complete_intermediate_size, int offset) {
    auto& config = config_;
    // printf("gate load weights:");
    // debug_quant(config.gate_proj, (ggml_type)config.gate_type);
    // we need to make sure the blck size is correct for size.
    if (config.intermediate_size % ggml_blck_size((ggml_type)config.down_type) != 0) {
      printf("intermediate_size: %d, down_type blck size: %d\n", config.intermediate_size,
             ggml_blck_size((ggml_type)config.down_type));
      throw std::runtime_error("intermediate_size must be a multiple of gate_type blck size");
    }
    if (config.intermediate_size * config.hidden_size % ggml_blck_size((ggml_type)config.up_type) != 0) {
      printf("intermediate_size: %d, up_type blck size: %d\n", config.intermediate_size,
             ggml_blck_size((ggml_type)config.up_type));
      throw std::runtime_error("intermediate_size * hidden_size must be a multiple of up_type blck size");
    }
    if (config.intermediate_size * config.hidden_size % ggml_blck_size((ggml_type)config.gate_type) != 0) {
      printf("intermediate_size: %d, gate_type blck size: %d\n", config.intermediate_size,
             ggml_blck_size((ggml_type)config.gate_type));
      throw std::runtime_error("intermediate_size * hidden_size must be a multiple of gate_type blck size");
    }
    uint8_t* gate_proj = (uint8_t*)config.gate_proj + offset * config.hidden_size *
                                                          ggml_type_size((ggml_type)config.gate_type) /
                                                          ggml_blck_size((ggml_type)config.gate_type);
    uint8_t* up_proj = (uint8_t*)config.up_proj + offset * config.hidden_size *
                                                      ggml_type_size((ggml_type)config.up_type) /
                                                      ggml_blck_size((ggml_type)config.up_type);
    uint8_t* down_proj = (uint8_t*)config.down_proj + offset * ggml_type_size((ggml_type)config.down_type) /
                                                          ggml_blck_size((ggml_type)config.down_type);

    // Single-NUMA fast path (tp_count==1 => offset==0 && intermediate==complete): the per-expert
    // reshuffle below degenerates to an IDENTITY copy (dst layout == src layout). Instead of
    // duplicating the whole expert set into anonymous RAM, ALIAS the source (GGUF mmap) directly:
    //   * ~138GB anonymous RssAnon -> ~0 (weights are read-only after load; forward only reads).
    //   * the mmap becomes the SINGLE shared copy (CPU MoE compute + streaming-prefill dedup share
    //     one page cache) => streaming-prefill stops re-reading cold GGUF from disk.
    // Multi-NUMA (tp_count>1) has strided per-node slices and cannot alias -> falls through to copy.
    if (offset == 0 && complete_intermediate_size == config.intermediate_size) {
      delete[] m_local_gate_proj_;
      delete[] m_local_up_proj_;
      delete[] m_local_down_proj_;
      m_local_gate_proj_ = gate_proj;  // == (uint8_t*)config.gate_proj (offset==0)
      m_local_up_proj_ = up_proj;
      m_local_down_proj_ = down_proj;
      m_weights_aliased_ = true;

      // Aliasing skips the memcpy that used to (as a side effect) read the whole GGUF into page
      // cache at load. Restore that warming WITHOUT copying: MADV_WILLNEED kicks off async
      // readahead of the aliased expert tensors, so by the time traffic arrives the CPU-MoE /
      // streaming-prefill shared page cache is hot (else the first long prefill pays a one-time
      // cold read). Non-blocking, best-effort (page-align the start; ignore errors).
      const size_t gate_bytes = (size_t)config.expert_num * config.intermediate_size * config.hidden_size *
                                ggml_type_size((ggml_type)config.gate_type) /
                                ggml_blck_size((ggml_type)config.gate_type);
      const size_t up_bytes = (size_t)config.expert_num * config.intermediate_size * config.hidden_size *
                              ggml_type_size((ggml_type)config.up_type) / ggml_blck_size((ggml_type)config.up_type);
      const size_t down_bytes = (size_t)config.expert_num * config.hidden_size * config.intermediate_size *
                                ggml_type_size((ggml_type)config.down_type) /
                                ggml_blck_size((ggml_type)config.down_type);
      const long pg = sysconf(_SC_PAGESIZE);
      auto warm = [pg](void* p, size_t n) {
        if (!p || !n || pg <= 0) return;
        uintptr_t a = (uintptr_t)p, start = a & ~((uintptr_t)pg - 1);
        madvise((void*)start, n + (a - start), MADV_WILLNEED);  // best-effort readahead
      };
      warm(m_local_gate_proj_, gate_bytes);
      warm(m_local_up_proj_, up_bytes);
      warm(m_local_down_proj_, down_bytes);
      return;
    }


    // Per-expert byte strides. The source tensors are laid out with the FULL
    // intermediate_size (complete_intermediate_size); this TP only owns the
    // [offset, offset+intermediate_size) block — hence the base-pointer offset
    // above (src strides) and the smaller local destination strides below.
    const size_t gate_dst_stride = (size_t)config.intermediate_size * config.hidden_size *
                                   ggml_type_size((ggml_type)config.gate_type) /
                                   ggml_blck_size((ggml_type)config.gate_type);
    const size_t gate_src_stride = (size_t)complete_intermediate_size * config.hidden_size *
                                   ggml_type_size((ggml_type)config.gate_type) /
                                   ggml_blck_size((ggml_type)config.gate_type);
    const size_t up_dst_stride = (size_t)config.intermediate_size * config.hidden_size *
                                 ggml_type_size((ggml_type)config.up_type) / ggml_blck_size((ggml_type)config.up_type);
    const size_t up_src_stride = (size_t)complete_intermediate_size * config.hidden_size *
                                 ggml_type_size((ggml_type)config.up_type) / ggml_blck_size((ggml_type)config.up_type);
    const size_t down_dst_row = (size_t)config.intermediate_size * ggml_type_size((ggml_type)config.down_type) /
                                ggml_blck_size((ggml_type)config.down_type);
    const size_t down_src_row = (size_t)complete_intermediate_size * ggml_type_size((ggml_type)config.down_type) /
                                ggml_blck_size((ggml_type)config.down_type);
    const size_t down_dst_stride = (size_t)config.hidden_size * down_dst_row;
    const size_t down_src_stride = (size_t)config.hidden_size * down_src_row;

    uint8_t* const local_gate_base = m_local_gate_proj_;
    uint8_t* const local_up_base = m_local_up_proj_;
    uint8_t* const local_down_base = m_local_down_proj_;

    // Copy one expert's gate/up/down into the (disjoint) local buffers. Experts
    // write non-overlapping destination regions and read disjoint source spans,
    // so this is embarrassingly parallel across i.
    auto copy_expert = [&](int i) {
      memcpy(local_gate_base + (size_t)i * gate_dst_stride, gate_proj + (size_t)i * gate_src_stride, gate_dst_stride);
      memcpy(local_up_base + (size_t)i * up_dst_stride, up_proj + (size_t)i * up_src_stride, up_dst_stride);
      uint8_t* ld = local_down_base + (size_t)i * down_dst_stride;
      uint8_t* sd = down_proj + (size_t)i * down_src_stride;
      for (int j = 0; j < config.hidden_size; ++j) {
        memcpy(ld, sd, down_dst_row);
        ld += down_dst_row;
        sd += down_src_row;
      }
    };

    // Parallelize the per-expert reshuffle across this NUMA subpool's worker
    // threads. The legacy serial loop left each TP's load 1-wide (8-wide overall
    // via do_numa_job) on a 192-core box. Mirrors forward()'s
    // get_subpool(tp_part_idx)->do_work_stealing_job nesting inside do_numa_job.
    config_.pool->get_subpool(tp_part_idx)->do_work_stealing_job(config.expert_num,
                                                                 [&](int i) { copy_expert(i); });
  }

  void warm_up() {
    std::vector<float> input_fp32(config_.hidden_size);
    std::vector<uint8_t> input(config_.hidden_size * ggml_type_size((ggml_type)config_.hidden_type) /
                               ggml_blck_size((ggml_type)config_.hidden_type));
    std::vector<float> output(config_.hidden_size);
    for (int i = 0; i < config_.hidden_size; i++) {
      input_fp32[i] = 0;
    }
    from_float(input_fp32.data(), input.data(), config_.hidden_size, (ggml_type)config_.hidden_type);
    for (int i = 0; i < config_.expert_num; i++) {
      int64_t expert_ids = i;
      float weights = 0;
      forward_one(1, &expert_ids, &weights, input.data(), output.data());
    }
  }

  static float act_fn(float gate, float up, float swiglu_limit) {
    if (swiglu_limit > 0.0f) {
      gate = fminf(gate, swiglu_limit);
      up = fmaxf(-swiglu_limit, fminf(up, swiglu_limit));
    }
    return gate / (1.0f + expf(-gate)) * up;
  }

  void forward_one(int k, const int64_t* expert_ids, const float* weights, const void* input, float* output) {
    auto pool = config_.pool->get_subpool(tp_part_idx);
#ifdef FORWARD_TIME_PROFILE
    auto t0 = std::chrono::high_resolution_clock::now();
#endif
    const bool kt_pt = kt_phase_timing_on();
    std::chrono::high_resolution_clock::time_point kt_pt0, kt_pt1, kt_pt2;
    if (kt_pt) kt_pt0 = std::chrono::high_resolution_clock::now();

    // Scan active CPU experts before input quantization so 0-miss layers skip quant + 1024-task down.
    int activated_expert = 0;
    float act_weights_stack[32];
    std::vector<float> act_weights_heap;
    float* act_weights = act_weights_stack;
    if (k > 32) {
      act_weights_heap.resize(k);
      act_weights = act_weights_heap.data();
    }
    for (int i = 0; i < k; i++) {
      if (config_.should_skip_expert(expert_ids[i])) {
        continue;
      }
      m_expert_id_map_[activated_expert] = expert_ids[i];
      act_weights[activated_expert] = weights[i];
      activated_expert++;
    }
    if (activated_expert == 0) {
      std::memset(output, 0, sizeof(float) * config_.hidden_size);
      return;
    }

    const void* gate_input_ptr;
    const void* up_input_ptr;
    if ((ggml_type)config_.hidden_type == kt_effective_vec_dot_type((ggml_type)config_.gate_type) &&
        (ggml_type)config_.hidden_type == kt_effective_vec_dot_type((ggml_type)config_.up_type)) {
      gate_input_ptr = up_input_ptr = input;
    } else {
      to_float(input, s_input_fp32_, config_.hidden_size, (ggml_type)config_.hidden_type);
      if (kt_effective_vec_dot_type((ggml_type)config_.gate_type) ==
          kt_effective_vec_dot_type((ggml_type)config_.up_type)) {
        from_float(s_input_fp32_, s_gate_input_, config_.hidden_size,
                   kt_effective_vec_dot_type((ggml_type)config_.gate_type));
        gate_input_ptr = up_input_ptr = s_gate_input_;
      } else {
        if ((ggml_type)config_.hidden_type !=
            kt_effective_vec_dot_type((ggml_type)config_.gate_type)) {
          from_float(s_input_fp32_, s_gate_input_, config_.hidden_size,
                     kt_effective_vec_dot_type((ggml_type)config_.gate_type));
          gate_input_ptr = s_gate_input_;
        } else {
          gate_input_ptr = input;
        }
        if ((ggml_type)config_.hidden_type != kt_effective_vec_dot_type((ggml_type)config_.up_type)) {
          from_float(s_input_fp32_, s_up_input_, config_.hidden_size,
                     kt_effective_vec_dot_type((ggml_type)config_.up_type));
          up_input_ptr = s_up_input_;
        } else {
          up_input_ptr = input;
        }
      }
    }

#ifdef FORWARD_TIME_PROFILE
    // printf("gate_input: ");
    // debug_quant(const_cast<void *>(gate_input_ptr),
    // kt_effective_vec_dot_type((ggml_type)config_.gate_type));
    // printf("up_input: ");
    // debug_quant(const_cast<void *>(up_input_ptr),
    // kt_effective_vec_dot_type((ggml_type)config_.up_type));
    auto t1 = std::chrono::high_resolution_clock::now();
    fmt::print("numa_node: {}, convert time: {}\n", tp_part_idx,
               std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());

#endif

    if (kt_pt) kt_pt1 = std::chrono::high_resolution_clock::now();

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    if ((ggml_type)config_.gate_type == GGML_TYPE_MXFP4 && (ggml_type)config_.up_type == GGML_TYPE_MXFP4 &&
        (ggml_type)config_.down_type == GGML_TYPE_MXFP4 && (config_.intermediate_size % QK_MXFP4) == 0 &&
        (config_.hidden_size % QK_MXFP4) == 0 && config_.hidden_size <= 16384 && config_.intermediate_size <= 8192 &&
        activated_expert <= 32) {
      const int H = config_.hidden_size;
      const int I = config_.intermediate_size;
      const int nb_h = H / QK_MXFP4;
      const int nb_i = I / QK_MXFP4;
      const block_q8_0* __restrict y_gu = reinterpret_cast<const block_q8_0*>(gate_input_ptr);
      float y_gu_d[512];  // up to H = 16384
      for (int ib = 0; ib < nb_h; ++ib) {
        y_gu_d[ib] = kt_fp16_to_fp32_fast(y_gu[ib].d);
      }
      const block_mxfp4* __restrict gate_all = reinterpret_cast<const block_mxfp4*>(m_local_gate_proj_);
      const block_mxfp4* __restrict up_all = reinterpret_cast<const block_mxfp4*>(m_local_up_proj_);
      const block_mxfp4* __restrict down_all = reinterpret_cast<const block_mxfp4*>(m_local_down_proj_);

      // Fine-grained gate+up: 8 rows per task (64*m tasks across 24 threads eliminates 11-33% wave tail).
      // Lock-free atomic counter per 32-row group lets the 4th sub-block immediately quantize Q8_0 in parallel.
      constexpr int kGuBlock = 8;
      const int nth_gu = I / kGuBlock;
      const int groups_per_exp = I / QK_MXFP4;
      std::atomic<uint8_t> q32_done[32 * 256];  // max 32 experts x 256 groups (I <= 8192)
      const int total_groups = activated_expert * groups_per_exp;
      for (int g = 0; g < total_groups; ++g) {
        q32_done[g].store(0, std::memory_order_relaxed);
      }

      pool->do_work_stealing_job(
          nth_gu * activated_expert, nullptr,
          [&](int task_id) {
            const int act_idx = task_id / nth_gu;
            const int64_t expert_id = m_expert_id_map_[act_idx];
            if (expert_id == -1) return;
            const int ith = task_id % nth_gu;
            const int r0 = ith * kGuBlock;
            const size_t base_row = static_cast<size_t>(expert_id) * I + r0;
            const block_mxfp4* g_ptr = gate_all + base_row * nb_h;
            const block_mxfp4* u_ptr = up_all + base_row * nb_h;
            float g_out[8], u_out[8];
            kt_mxfp4_q8_0_gemv4_neon(nb_h, g_ptr + 0 * nb_h, g_ptr + 1 * nb_h, g_ptr + 2 * nb_h, g_ptr + 3 * nb_h,
                                     y_gu, y_gu_d, g_out);
            kt_mxfp4_q8_0_gemv4_neon(nb_h, g_ptr + 4 * nb_h, g_ptr + 5 * nb_h, g_ptr + 6 * nb_h, g_ptr + 7 * nb_h,
                                     y_gu, y_gu_d, g_out + 4);
            kt_mxfp4_q8_0_gemv4_neon(nb_h, u_ptr + 0 * nb_h, u_ptr + 1 * nb_h, u_ptr + 2 * nb_h, u_ptr + 3 * nb_h,
                                     y_gu, y_gu_d, u_out);
            kt_mxfp4_q8_0_gemv4_neon(nb_h, u_ptr + 4 * nb_h, u_ptr + 5 * nb_h, u_ptr + 6 * nb_h, u_ptr + 7 * nb_h,
                                     y_gu, y_gu_d, u_out + 4);
            float* dst_inter = s_intermediate_fp32_[act_idx] + r0;
            const float slim = config_.swiglu_limit;
            for (int j = 0; j < 8; ++j) {
              dst_inter[j] = act_fn(g_out[j], u_out[j], slim);
            }
            const int grp = ith >> 2;  // 4 sub-blocks of 8 rows = 32 rows = 1 Q8_0 block
            if (q32_done[act_idx * groups_per_exp + grp].fetch_add(1, std::memory_order_acq_rel) == 3) {
              float* inter32 = s_intermediate_fp32_[act_idx] + grp * QK_MXFP4;
              block_q8_0* down_q8 = reinterpret_cast<block_q8_0*>(s_down_input_[act_idx]) + grp;
              from_float(inter32, down_q8, QK_MXFP4, GGML_TYPE_Q8_0);
            }
          },
          nullptr);

      if (kt_pt) kt_pt2 = std::chrono::high_resolution_clock::now();

      // Pre-convert down Q8_0 scales once per activated expert (nb_i = 16 floats -> ~0.05 us).
      float y_down_d[32 * 256];
      for (int e = 0; e < activated_expert; ++e) {
        const block_q8_0* yd = reinterpret_cast<const block_q8_0*>(s_down_input_[e]);
        float* dst_d = y_down_d + e * nb_i;
        for (int ib = 0; ib < nb_i; ++ib) {
          dst_d[ib] = kt_fp16_to_fp32_fast(yd[ib].d);
        }
      }

      // Down projection: 32 rows/task (8.7 KB contiguous per expert, 128 tasks across 24 cores),
      // streaming prefetches across every cache line of the next 4-row tile and next expert.
      constexpr int eff_down_blk = QK_MXFP4;
      const int nth_down = H / eff_down_blk;
      pool->do_work_stealing_job(
          nth_down, nullptr,
          [&](int task_id) {
            const int r0 = task_id * eff_down_blk;
            float acc[32] = {};
            for (int expert_idx = 0; expert_idx < activated_expert; ++expert_idx) {
              const int64_t expert_id = m_expert_id_map_[expert_idx];
              if (expert_id == -1) continue;
              const block_mxfp4* d_ptr = down_all + (static_cast<size_t>(expert_id) * H + r0) * nb_i;
              const block_mxfp4* next_exp_ptr = nullptr;
              if (expert_idx + 1 < activated_expert) {
                const int64_t nid = m_expert_id_map_[expert_idx + 1];
                if (nid != -1) {
                  next_exp_ptr = down_all + (static_cast<size_t>(nid) * H + r0) * nb_i;
                }
              }
              const block_q8_0* y_d_blk = reinterpret_cast<const block_q8_0*>(s_down_input_[expert_idx]);
              const float* y_d_sc = y_down_d + expert_idx * nb_i;
              const float ew = act_weights[expert_idx];
              for (int rr = 0; rr < eff_down_blk; rr += 4) {
                const block_mxfp4* pf = (rr + 4 < eff_down_blk) ? (d_ptr + (rr + 4) * nb_i) : next_exp_ptr;
                float tmp4[4];
                kt_mxfp4_q8_0_gemv4_short_neon(nb_i, d_ptr + rr * nb_i, pf, y_d_blk, y_d_sc, tmp4);
                acc[rr + 0] += tmp4[0] * ew;
                acc[rr + 1] += tmp4[1] * ew;
                acc[rr + 2] += tmp4[2] * ew;
                acc[rr + 3] += tmp4[3] * ew;
              }
            }
            std::memcpy(output + r0, acc, sizeof(float) * eff_down_blk);
          },
          nullptr);

      if (kt_pt) {
        auto kt_pt3 = std::chrono::high_resolution_clock::now();
        auto ns = [](auto a, auto b) {
          return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
        };
        auto& acc = g_kt_phase_acc[tp_part_idx & 15];
        acc.calls++;
        acc.quant_ns += ns(kt_pt0, kt_pt1);
        acc.gateup_ns += ns(kt_pt1, kt_pt2);
        acc.down_ns += ns(kt_pt2, kt_pt3);
        if (acc.calls % kt_phase_report_interval() == 0) {
          fprintf(stderr, "[KT_PHASE tp%d] n=%llu avg/layer-call: quant=%.1fus gateup=%.1fus down=%.1fus\n",
                  tp_part_idx, (unsigned long long)acc.calls, acc.quant_ns / 1e3 / acc.calls,
                  acc.gateup_ns / 1e3 / acc.calls, acc.down_ns / 1e3 / acc.calls);
        }
      }
      return;
    }
#endif

    int nth = config_.intermediate_size / config_.m_block;

    // Only process activated (CPU) experts; skip GPU experts entirely to keep buffers aligned.
    if (activated_expert > 0) {
      pool->do_work_stealing_job(
          nth * activated_expert, nullptr,
          [&](int task_id) {
            int act_idx = task_id / nth;
            int64_t expert_id = m_expert_id_map_[act_idx];
            if (expert_id == -1) {
              return;
            }
            int ith = task_id % nth;

            void* gate_proj_ptr =
                (uint8_t*)m_local_gate_proj_ + (expert_id * config_.intermediate_size + ith * config_.m_block) *
                                                   config_.hidden_size * ggml_type_size((ggml_type)config_.gate_type) /
                                                   ggml_blck_size((ggml_type)config_.gate_type);

            float* gate_output_ptr = s_gate_output_[act_idx] + ith * config_.m_block;
            auto ok = llamafile_sgemm(
                config_.m_block, 1, config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type), gate_proj_ptr,
                config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type), gate_input_ptr,
                config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type), gate_output_ptr, config_.m_block, 0,
                1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.gate_type,
                kt_effective_vec_dot_type((ggml_type)config_.gate_type), GGML_TYPE_F32,
                GGML_PREC_DEFAULT);
            if (ok == false) [[unlikely]] {
              throw std::runtime_error("llamafile not supported");
            }

            void* up_proj_ptr =
                (uint8_t*)m_local_up_proj_ + (expert_id * config_.intermediate_size + ith * config_.m_block) *
                                                 config_.hidden_size * ggml_type_size((ggml_type)config_.up_type) /
                                                 ggml_blck_size((ggml_type)config_.up_type);

            float* up_output_ptr = s_up_output_[act_idx] + ith * config_.m_block;
            llamafile_sgemm(config_.m_block, 1, config_.hidden_size / ggml_blck_size((ggml_type)config_.up_type),
                            up_proj_ptr, config_.hidden_size / ggml_blck_size((ggml_type)config_.up_type), up_input_ptr,
                            config_.hidden_size / ggml_blck_size((ggml_type)config_.up_type), up_output_ptr,
                            config_.m_block, 0, 1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.up_type,
                            kt_effective_vec_dot_type((ggml_type)config_.up_type), GGML_TYPE_F32,
                            GGML_PREC_DEFAULT);

            for (int i = ith * config_.m_block; i < (ith + 1) * config_.m_block; i++) {
              s_intermediate_fp32_[act_idx][i] =
                  act_fn(s_gate_output_[act_idx][i], s_up_output_[act_idx][i], config_.swiglu_limit);
            }
            if (config_.m_block %
                    ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) ==
                0) {
              float* intermediate_fp32_ptr = s_intermediate_fp32_[act_idx] + ith * config_.m_block;
              void* down_input_ptr =
                  s_down_input_[act_idx] +
                  ith * config_.m_block *
                      ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) /
                      ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type));
              from_float(intermediate_fp32_ptr, down_input_ptr, config_.m_block,
                         kt_effective_vec_dot_type((ggml_type)config_.down_type));
            }
          },
          nullptr);
    }

    if (config_.m_block % ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) !=
        0) {
      for (int i = 0; i < activated_expert; i++) {
        from_float(s_intermediate_fp32_[i], s_down_input_[i], config_.intermediate_size,
                   kt_effective_vec_dot_type((ggml_type)config_.down_type));
      }
    }

#ifdef FORWARD_TIME_PROFILE
    // printf("sinter:");
    // debug_f32(s_intermediate_fp32_[expert_ids[0]]);
    auto t2 = std::chrono::high_resolution_clock::now();
    fmt::print("numa_node: {}, gate/up time: {}\n", tp_part_idx,
               std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
#endif
    if (kt_pt) kt_pt2 = std::chrono::high_resolution_clock::now();

    nth = config_.hidden_size / config_.m_block;
    pool->do_work_stealing_job(
        nth, nullptr,
        [&](int task_id) {
          int ith = task_id;
          for (int i = ith * config_.m_block; i < (ith + 1) * config_.m_block; i++) {
            output[i] = 0;
          }
          for (int expert_idx = 0; expert_idx < activated_expert; expert_idx++) {
            int64_t expert_id = m_expert_id_map_[expert_idx];
            if (expert_id == -1) {
              continue;
            }

            auto expert_offset = expert_id * config_.hidden_size * config_.intermediate_size;
            auto m_block_offset = ith * config_.m_block * config_.intermediate_size;
            void* down_proj_ptr = (uint8_t*)m_local_down_proj_ + (expert_offset + m_block_offset) *
                                                                     ggml_type_size((ggml_type)config_.down_type) /
                                                                     ggml_blck_size((ggml_type)config_.down_type);

            float* down_output_ptr = s_down_output_[expert_idx] + ith * config_.m_block;
            llamafile_sgemm(
                config_.m_block, 1, config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type),
                down_proj_ptr, config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type),
                s_down_input_[expert_idx], config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type),
                down_output_ptr, config_.m_block, 0, 1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.down_type,
                kt_effective_vec_dot_type((ggml_type)config_.down_type), GGML_TYPE_F32,
                GGML_PREC_DEFAULT);

            const float expert_weight = act_weights[expert_idx];

            for (int i = ith * config_.m_block; i < (ith + 1) * config_.m_block; i++) {
              output[i] += s_down_output_[expert_idx][i] * expert_weight;
            }
          }
        },
        nullptr);

#ifdef FORWARD_TIME_PROFILE
    auto t3 = std::chrono::high_resolution_clock::now();
    fmt::print("numa_node: {}, down time: {}\n", tp_part_idx,
               std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t2).count());
    fmt::print("numa_node: {}, total time: {}\n", tp_part_idx,
               std::chrono::duration_cast<std::chrono::nanoseconds>(t3 - t0).count());
#endif
    if (kt_pt) {
      auto kt_pt3 = std::chrono::high_resolution_clock::now();
      auto ns = [](auto a, auto b) {
        return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
      };
      auto& acc = g_kt_phase_acc[tp_part_idx & 15];
      acc.calls++;
      acc.quant_ns += ns(kt_pt0, kt_pt1);
      acc.gateup_ns += ns(kt_pt1, kt_pt2);
      acc.down_ns += ns(kt_pt2, kt_pt3);
      if (acc.calls % kt_phase_report_interval() == 0) {
        fprintf(stderr, "[KT_PHASE tp%d] n=%llu avg/layer-call: quant=%.1fus gateup=%.1fus down=%.1fus\n",
                tp_part_idx, (unsigned long long)acc.calls, acc.quant_ns / 1e3 / acc.calls,
                acc.gateup_ns / 1e3 / acc.calls, acc.down_ns / 1e3 / acc.calls);
      }
    }
  }

  void forward_many(int qlen, int k, const int64_t* expert_ids, const float* weights, const void* input,
                    float* output) {
    auto pool = config_.pool->get_subpool(tp_part_idx);
#ifdef FORWARD_TIME_PROFILE
    auto start_time = std::chrono::high_resolution_clock::now();
    auto last = start_time;
    // 用于保存各阶段耗时（单位：微秒）
    long prepare_time = 0, cpy_input_time = 0, q_input_time = 0, up_gate_time = 0;
    long act_time = 0, q_down_time = 0, down_time = 0, weight_time = 0;
    int max_local_num = 0;  // 记录最大的 local num
#endif

    int activated_expert = 0;
    for (int i = 0; i < config_.expert_num; i++) {
      m_local_num_[i] = 0;
    }
    for (int i = 0; i < qlen; i++) {
      for (int j = 0; j < k; j++) {
        if (config_.should_skip_expert(expert_ids[i * k + j])) {
          continue;
        }
        m_local_pos_[i][j] = m_local_num_[expert_ids[i * k + j]]++;
      }
    }
    // Row sizes of the quantized inputs, computed once per call. Only the experts that receive tokens get buffer
    // pointers: the others are never read, and the used experts' offsets are the same as before.
    const ggml_type gate_vec_dot_type = kt_effective_vec_dot_type((ggml_type)config_.gate_type);
    const ggml_type up_vec_dot_type = kt_effective_vec_dot_type((ggml_type)config_.up_type);
    const ggml_type down_vec_dot_type = kt_effective_vec_dot_type((ggml_type)config_.down_type);
    const uint64_t gate_input_row_size =
        (uint64_t)config_.hidden_size * ggml_type_size(gate_vec_dot_type) / ggml_blck_size(gate_vec_dot_type);
    const uint64_t up_input_row_size =
        (uint64_t)config_.hidden_size * ggml_type_size(up_vec_dot_type) / ggml_blck_size(up_vec_dot_type);
    const uint64_t down_input_row_size =
        (uint64_t)config_.intermediate_size * ggml_type_size(down_vec_dot_type) / ggml_blck_size(down_vec_dot_type);
    uint64_t offset = 0;
    for (int i = 0; i < config_.expert_num; i++) {
      if (m_local_num_[i] == 0) {
        continue;
      }
      m_local_gate_input_ptr_[i] = m_local_gate_input_ + offset * gate_input_row_size;
      m_local_up_input_ptr_[i] = m_local_up_input_ + offset * up_input_row_size;
      m_local_gate_output_ptr_[i] = m_local_gate_output_ + offset * config_.intermediate_size;
      m_local_up_output_ptr_[i] = m_local_up_output_ + offset * config_.intermediate_size;
      m_local_intermediate_fp32_ptr_[i] = m_local_intermediate_fp32_ + offset * config_.intermediate_size;
      m_local_down_input_ptr_[i] = m_local_down_input_ + offset * down_input_row_size;
      m_local_down_output_ptr_[i] = m_local_down_output_ + offset * config_.hidden_size;
      offset += m_local_num_[i];
#ifdef FORWARD_TIME_PROFILE
      max_local_num = std::max(max_local_num, m_local_num_[i]);
#endif
      m_expert_id_map_[activated_expert] = i;
      activated_expert++;
    }

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      prepare_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    pool->do_work_stealing_job(
        qlen, nullptr,
        [&](int i) {
          const void* gate_input_ptr;
          const void* up_input_ptr;
          if ((ggml_type)config_.hidden_type ==
                  kt_effective_vec_dot_type((ggml_type)config_.gate_type) &&
              (ggml_type)config_.hidden_type ==
                  kt_effective_vec_dot_type((ggml_type)config_.up_type)) {
            gate_input_ptr = up_input_ptr = (uint8_t*)input + i * config_.hidden_size *
                                                                  ggml_type_size((ggml_type)config_.hidden_type) /
                                                                  ggml_blck_size((ggml_type)config_.hidden_type);
          } else {
            to_float((uint8_t*)input + i * config_.hidden_size * ggml_type_size((ggml_type)config_.hidden_type) /
                                           ggml_blck_size((ggml_type)config_.hidden_type),
                     m_input_fp32_[i], config_.hidden_size, (ggml_type)config_.hidden_type);
            if (kt_effective_vec_dot_type((ggml_type)config_.gate_type) ==
                kt_effective_vec_dot_type((ggml_type)config_.up_type)) {
              from_float(m_input_fp32_[i], m_gate_input_[i], config_.hidden_size,
                         kt_effective_vec_dot_type((ggml_type)config_.gate_type));
              gate_input_ptr = up_input_ptr = m_gate_input_[i];
            } else {
              if ((ggml_type)config_.hidden_type !=
                  kt_effective_vec_dot_type((ggml_type)config_.gate_type)) {
                from_float(m_input_fp32_[i], m_gate_input_[i], config_.hidden_size,
                           kt_effective_vec_dot_type((ggml_type)config_.gate_type));
                gate_input_ptr = m_gate_input_[i];
              } else {
                gate_input_ptr = (uint8_t*)input + i * config_.hidden_size *
                                                       ggml_type_size((ggml_type)config_.hidden_type) /
                                                       ggml_blck_size((ggml_type)config_.hidden_type);
              }
              if ((ggml_type)config_.hidden_type !=
                  kt_effective_vec_dot_type((ggml_type)config_.up_type)) {
                from_float(m_input_fp32_[i], m_up_input_[i], config_.hidden_size,
                           kt_effective_vec_dot_type((ggml_type)config_.up_type));
                up_input_ptr = m_up_input_[i];
              } else {
                up_input_ptr = (uint8_t*)input + i * config_.hidden_size *
                                                     ggml_type_size((ggml_type)config_.hidden_type) /
                                                     ggml_blck_size((ggml_type)config_.hidden_type);
              }
            }
          }
          for (int j = 0; j < k; j++) {
            if (config_.should_skip_expert(expert_ids[i * k + j])) {
              continue;
            }
            memcpy(m_local_gate_input_ptr_[expert_ids[i * k + j]] +
                       m_local_pos_[i][j] * config_.hidden_size *
                           ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)) /
                           ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)),
                   gate_input_ptr,
                   config_.hidden_size *
                       ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)) /
                       ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.gate_type)));
            memcpy(m_local_up_input_ptr_[expert_ids[i * k + j]] +
                       m_local_pos_[i][j] * config_.hidden_size *
                           ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)) /
                           ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)),
                   up_input_ptr,
                   config_.hidden_size *
                       ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)) /
                       ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.up_type)));
          }
        },
        nullptr);

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      cpy_input_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    int m_block = QK_K;
    int nth = config_.intermediate_size / m_block;
    // printf("nth: %d, m_block: %d, activated_expert: %d\n", nth, m_block, activated_expert);
    // printf("config_.hidden_size: %d, config_.intermediate_size: %d\n", config_.hidden_size,
    // config_.intermediate_size);
    pool->do_work_stealing_job(
        nth * activated_expert, nullptr,
        [&](int task_id) {
          int64_t expert_idx = m_expert_id_map_[task_id / nth];
          int ith = task_id % nth;
          void* gate_input_ptr = m_local_gate_input_ptr_[expert_idx];

          void* gate_proj_ptr =
              (uint8_t*)m_local_gate_proj_ + (expert_idx * config_.intermediate_size + ith * m_block) *
                                                 config_.hidden_size * ggml_type_size((ggml_type)config_.gate_type) /
                                                 ggml_blck_size((ggml_type)config_.gate_type);

          float* gate_output_ptr = m_local_gate_output_ptr_[expert_idx] + ith * m_block;

          // if (ith == 0) {
          //   printf("matrix size: m:%d, n:%d, k:%d\n", m_block, m_local_num_[expert_idx],
          //          config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type));
          // }
          llamafile_sgemm(m_block, m_local_num_[expert_idx],
                          config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type), gate_proj_ptr,
                          config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type), gate_input_ptr,
                          config_.hidden_size / ggml_blck_size((ggml_type)config_.gate_type), gate_output_ptr,
                          config_.intermediate_size, 0, 1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.gate_type,
                          kt_effective_vec_dot_type((ggml_type)config_.gate_type), GGML_TYPE_F32,
                          GGML_PREC_DEFAULT);
          void* up_input_ptr = m_local_up_input_ptr_[expert_idx];

          void* up_proj_ptr = (uint8_t*)m_local_up_proj_ + (expert_idx * config_.intermediate_size + ith * m_block) *
                                                               config_.hidden_size *
                                                               ggml_type_size((ggml_type)config_.up_type) /
                                                               ggml_blck_size((ggml_type)config_.up_type);

          float* up_output_ptr = m_local_up_output_ptr_[expert_idx] + ith * m_block;
          llamafile_sgemm(
              m_block, m_local_num_[expert_idx], config_.hidden_size / ggml_blck_size((ggml_type)config_.up_type),
              up_proj_ptr, config_.hidden_size / ggml_blck_size((ggml_type)config_.up_type), up_input_ptr,
              config_.hidden_size / ggml_blck_size((ggml_type)config_.up_type), up_output_ptr,
              config_.intermediate_size, 0, 1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.up_type,
              kt_effective_vec_dot_type((ggml_type)config_.up_type), GGML_TYPE_F32, GGML_PREC_DEFAULT);
          for (int i = 0; i < m_local_num_[expert_idx]; i++) {
            for (int j = ith * m_block; j < (ith + 1) * m_block; j++) {
              m_local_intermediate_fp32_ptr_[expert_idx][i * config_.intermediate_size + j] =
                  act_fn(m_local_gate_output_ptr_[expert_idx][i * config_.intermediate_size + j],
                         m_local_up_output_ptr_[expert_idx][i * config_.intermediate_size + j],
                         config_.swiglu_limit);
            }
            float* intermediate_fp32_ptr =
                m_local_intermediate_fp32_ptr_[expert_idx] + i * config_.intermediate_size + ith * m_block;
            void* down_input_ptr =
                m_local_down_input_ptr_[expert_idx] +
                i * config_.intermediate_size *
                    ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) /
                    ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) +
                ith * m_block *
                    ggml_type_size(kt_effective_vec_dot_type((ggml_type)config_.down_type)) /
                    ggml_blck_size(kt_effective_vec_dot_type((ggml_type)config_.down_type));
            from_float(intermediate_fp32_ptr, down_input_ptr, m_block,
                       kt_effective_vec_dot_type((ggml_type)config_.down_type));
          }
        },
        nullptr);

#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      up_gate_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
#endif

    // Small windows (decode batches, speculative verify): a task owns kFuseRows hidden rows,
    // computes them for every active expert, then merges them per token in route order. The
    // rows never leave the core that made them and the separate merge job (one task per token
    // reading every expert's rows back) goes away. Same dot products and the same per-element
    // sum order as the two-job path below: bit-identical.
    constexpr int kFuseMaxQlen = 8;
    constexpr int kFuseRows = 64;
    if (qlen <= kFuseMaxQlen && config_.hidden_size % kFuseRows == 0) {
      const int H = config_.hidden_size;
      pool->do_work_stealing_job(
          H / kFuseRows, nullptr,
          [&](int ith) {
            for (int a = 0; a < activated_expert; a++) {
              int64_t expert_idx = m_expert_id_map_[a];
              void* down_input_ptr = m_local_down_input_ptr_[expert_idx];
              auto expert_offset = expert_idx * config_.hidden_size * config_.intermediate_size;
              auto m_block_offset = ith * kFuseRows * config_.intermediate_size;
              void* down_proj_ptr = (uint8_t*)m_local_down_proj_ + (expert_offset + m_block_offset) *
                                                                       ggml_type_size((ggml_type)config_.down_type) /
                                                                       ggml_blck_size((ggml_type)config_.down_type);
              float* down_output_ptr = m_local_down_output_ptr_[expert_idx] + ith * kFuseRows;
              llamafile_sgemm(kFuseRows, m_local_num_[expert_idx],
                              config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type), down_proj_ptr,
                              config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type), down_input_ptr,
                              config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type), down_output_ptr,
                              config_.hidden_size, 0, 1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.down_type,
                              kt_effective_vec_dot_type((ggml_type)config_.down_type), GGML_TYPE_F32,
                              GGML_PREC_DEFAULT);
            }
            const int e0 = ith * kFuseRows, e1 = e0 + kFuseRows;
            for (int i = 0; i < qlen; i++) {
              for (int e = e0; e < e1; e++) {
                m_output_fp32_[i][e] = 0;
              }
              for (int j = 0; j < k; j++) {
                if (config_.should_skip_expert(expert_ids[i * k + j])) {
                  continue;
                }
                for (int e = e0; e < e1; e++) {
                  m_output_fp32_[i][e] +=
                      m_local_down_output_ptr_[expert_ids[i * k + j]][m_local_pos_[i][j] * H + e] * weights[i * k + j];
                }
              }
              for (int e = e0; e < e1; e++) {
                output[i * H + e] = m_output_fp32_[i][e];
              }
            }
          },
          nullptr);
    } else {
      m_block = QK_K;
      nth = config_.hidden_size / m_block;
      pool->do_work_stealing_job(
          nth * activated_expert, nullptr,
          [&](int task_id) {
            int64_t expert_idx = m_expert_id_map_[task_id / nth];
            int ith = task_id % nth;
            void* down_input_ptr = m_local_down_input_ptr_[expert_idx];

            auto expert_offset = expert_idx * config_.hidden_size * config_.intermediate_size;
            auto m_block_offset = ith * m_block * config_.intermediate_size;

            void* down_proj_ptr = (uint8_t*)m_local_down_proj_ + (expert_offset + m_block_offset) *
                                                                     ggml_type_size((ggml_type)config_.down_type) /
                                                                     ggml_blck_size((ggml_type)config_.down_type);

            float* down_output_ptr = m_local_down_output_ptr_[expert_idx] + ith * m_block;
            llamafile_sgemm(m_block, m_local_num_[expert_idx],
                            config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type), down_proj_ptr,
                            config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type), down_input_ptr,
                            config_.intermediate_size / ggml_blck_size((ggml_type)config_.down_type), down_output_ptr,
                            config_.hidden_size, 0, 1, GGML_TASK_TYPE_COMPUTE, (ggml_type)config_.down_type,
                            kt_effective_vec_dot_type((ggml_type)config_.down_type), GGML_TYPE_F32,
                            GGML_PREC_DEFAULT);
          },
          nullptr);

#ifdef FORWARD_TIME_PROFILE
      {
        auto now_time = std::chrono::high_resolution_clock::now();
        down_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
        last = now_time;
      }
#endif

      pool->do_work_stealing_job(
          qlen, nullptr,
          [&](int i) {
            for (int e = 0; e < config_.hidden_size; e++) {
              m_output_fp32_[i][e] = 0;
            }
            for (int j = 0; j < k; j++) {
              if (config_.should_skip_expert(expert_ids[i * k + j])) {
                continue;
              }
              for (int e = 0; e < config_.hidden_size; e++) {
                m_output_fp32_[i][e] +=
                    m_local_down_output_ptr_[expert_ids[i * k + j]][m_local_pos_[i][j] * config_.hidden_size + e] *
                    weights[i * k + j];
              }
            }
            for (int e = 0; e < config_.hidden_size; e++) {
              output[i * config_.hidden_size + e] = m_output_fp32_[i][e];
            }
          },
          nullptr);
    }
#ifdef FORWARD_TIME_PROFILE
    {
      auto now_time = std::chrono::high_resolution_clock::now();
      weight_time = std::chrono::duration_cast<std::chrono::microseconds>(now_time - last).count();
      last = now_time;
    }
    auto end_time = std::chrono::high_resolution_clock::now();
    auto forward_total_time = std::chrono::duration_cast<std::chrono::microseconds>(end_time - start_time).count();
    // 在函数末尾一次性打印所有阶段的耗时，并附带 max_local_num 和 qlen
    printf(
        "Profiling Results (numa[%d]): activated_expert: %d, prepare: %ld us, cpy_input: %ld us, q_input: %ld us, "
        "up_gate: %ld us, act: %ld us, q_down: %ld us, down: %ld us, weight: %ld us, total: %ld us, max_local_num: "
        "%d, qlen: %d\n",
        tp_part_idx, activated_expert, prepare_time, cpy_input_time, q_input_time, up_gate_time, act_time, q_down_time,
        down_time, weight_time, forward_total_time, max_local_num, qlen);
#endif
  }

  void forward(int qlen, int k, const int64_t* expert_ids, const float* weights, const void* input, void* output_in) {
    auto output = (float*)output_in;
    if (qlen < config_.group_min_len) {
      for (int i = 0; i < qlen; i++) {
        forward_one(k, expert_ids + i * k, weights + i * k,
                    (uint8_t*)input + i * config_.hidden_size * ggml_type_size((ggml_type)config_.hidden_type) /
                                          ggml_blck_size((ggml_type)config_.hidden_type),
                    output + i * config_.hidden_size);
      }
      return;
    }
    int forward_len = std::min(config_.group_max_len, qlen);
    forward_many(forward_len, k, expert_ids, weights, input, output);
    forward(qlen - forward_len, k, expert_ids + forward_len * k, weights + forward_len * k,
            (uint8_t*)input + forward_len * config_.hidden_size * ggml_type_size((ggml_type)config_.hidden_type) /
                                  ggml_blck_size((ggml_type)config_.hidden_type),
            output + forward_len * config_.hidden_size);
  }
};

template <>
class TP_MOE<LLAMA_MOE_TP> : public TP_MOE_Common<LLAMA_MOE_TP> {
 public:
  using TP_MOE_Common<LLAMA_MOE_TP>::TP_MOE_Common;

  void load_weights() {
    auto pool = this->config.pool;

    std::vector<int> tp_offsets(this->tp_count);
    int accumulated_offset = 0;
    for (int i = 0; i < this->tp_count; i++) {
      tp_offsets[i] = accumulated_offset;
      accumulated_offset += this->tp_configs[i].intermediate_size;
    }

    pool->dispense_backend()->do_numa_job([this, pool, tp_offsets](int tp_id) {
      this->tps[tp_id]->load_weights(this->config.intermediate_size, tp_offsets[tp_id]);
    });
    this->weights_loaded = true;
  }

  bool maybe_zero_empty_output(int qlen, int k, const int64_t* expert_ids, void* output, bool incremental) override {
    if (qlen != 1 || incremental) {
      return false;
    }
    for (int i = 0; i < k; i++) {
      if (!this->config.should_skip_expert(expert_ids[i])) {
        return false;
      }
    }
    const ggml_type htype = (ggml_type)this->config.hidden_type;
    const size_t bytes = (size_t)this->config.hidden_size * ggml_type_size(htype) / ggml_blck_size(htype);
    std::memset(output, 0, bytes);
    return true;
  }

  void merge_results(int qlen, void* output) { merge_results(qlen, output, false); }

  void merge_results(int qlen, void* output, bool incremental) {
    auto pool = this->config.pool;
    const bool kt_pt = kt_phase_timing_on();
    std::chrono::high_resolution_clock::time_point kt_m0;
    if (kt_pt) kt_m0 = std::chrono::high_resolution_clock::now();
    const int H = config.hidden_size;
    const ggml_type htype = (ggml_type)config.hidden_type;
    const size_t hsz = ggml_type_size(htype);
    const int hblck = ggml_blck_size(htype);

    // Lock-free parallel reduction across NUMA 0 worker pool + ARM64 NEON vector sum.
    // With Dekker spin-awake WorkerPool, waking 16 chunks takes ~1.5 us and runs
    // NEON add + from_float(BF16) in parallel (~3 us total vs ~17 us single-threaded).
    int num_chunks = 1;
    if (hblck == 1) {
      num_chunks = H / 256;
      if (num_chunks < 1) num_chunks = 1;
      if (num_chunks > 32) num_chunks = 32;
    }
    const int chunk = (H + num_chunks - 1) / num_chunks;
    pool->do_work_stealing_job(
        qlen * num_chunks, nullptr,
        [this, output, incremental, H, htype, hsz, hblck, num_chunks, chunk](int task_id) {
          const int token_nth = task_id / num_chunks;
          const int c = task_id % num_chunks;
          const int e0 = c * chunk;
          const int e1 = std::min(H, e0 + chunk);
          if (e0 >= e1) return;
          float* base0 = local_output_numa[0] + token_nth * H;
          if (incremental) {
            to_float((uint8_t*)output + (size_t)(token_nth * H + e0) * hsz / hblck,
                     local_output + token_nth * H + e0, e1 - e0, htype);
            for (int e = e0; e < e1; e++) base0[e] += local_output[token_nth * H + e];
          }
          for (int i = 1; i < this->tp_count; i++) {
            const float* basei = local_output_numa[i] + token_nth * H;
            int e = e0;
#if defined(__aarch64__)
            for (; e + 4 <= e1; e += 4) {
              vst1q_f32(base0 + e, vaddq_f32(vld1q_f32(base0 + e), vld1q_f32(basei + e)));
            }
#endif
            for (; e < e1; e++) base0[e] += basei[e];
          }
          from_float(base0 + e0, (uint8_t*)output + (size_t)(token_nth * H + e0) * hsz / hblck, e1 - e0, htype);
        },
        nullptr);
    if (kt_pt) {
      auto kt_m1 = std::chrono::high_resolution_clock::now();
      // Slot 15 is reserved for the merge; forward_one only uses slots 0..7.
      auto& acc = g_kt_phase_acc[15];
      acc.calls++;
      acc.quant_ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(kt_m1 - kt_m0).count();
      if (acc.calls % kt_phase_report_interval() == 0) {
        fprintf(stderr, "[KT_PHASE merge] n=%llu avg/layer-call: merge=%.1fus (qlen=%d)\n",
                (unsigned long long)acc.calls, acc.quant_ns / 1e3 / acc.calls, qlen);
      }
    }
  }
};
#endif
