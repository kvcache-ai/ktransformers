// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <numeric>

#include "prefill.hpp"

namespace kt::intel_npu::planner {
// Panther Lake calibration for Qwen3.5-35B-A3B, experts [0,8) on CUDA.
// Keep the routing policy independent of OpenVINO and the accelerator SDKs.
inline constexpr int num_experts = 256, gpu_experts = 8;
inline constexpr int hidden = 2048, intermediate = 512, group_size = 128;
inline constexpr int rows = Prefill::rows, topk = Prefill::topk;
inline constexpr std::array capacities{128, 256, 512, 1024, rows};
inline constexpr int min_offload_rows = 768, min_offload_percent = 5;
using Histogram = std::array<int, num_experts>;
struct Assignment {
  int expert;
  int shape;
  int slot;
};
// Slots own outputs until merge; only two requests are in flight.
inline constexpr std::array vnni_slots{20, 28, 18, 8, 4};
inline constexpr std::array xmx_slots{10, 7, 6, 5, 3};
inline constexpr int max_jobs = 48;
inline constexpr int max_xmx_jobs = 10;
static_assert(vnni_slots.size() == capacities.size() && xmx_slots.size() == capacities.size());

struct Plan {
  std::array<Assignment, max_jobs> jobs{};
  int count = 0;
};

inline Plan choose_expert_plan(const Histogram& histogram, int active_rows, Profile profile, int tokens,
                               bool with_cpu) {
  // Give the largest jobs first choice of their request slots. Don't pad
  // to a still larger shape just because a slot for the right shape is busy.
  std::array<int, num_experts> order{};
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin() + gpu_experts, order.end(), [&](int a, int b) { return histogram[a] > histogram[b]; });
  std::array<int, capacities.size()> used_slots{};
  Plan plan;
  // Calibrated on Panther Lake, 12 CPUInfer threads. XMX needs a
  // smaller quota at 1024 tokens to avoid waiting on the NPU tail.
  const bool xmx = profile == Profile::Xmx;
  const auto& available = xmx ? xmx_slots : vnni_slots;
  const int limit = !xmx ? max_jobs : with_cpu ? (tokens == rows ? max_xmx_jobs : 6) : (tokens == rows ? 8 : 5);
  const int min_rows = xmx ? (tokens == rows ? 160 : 96) : std::max(40, tokens * 96 / rows);
  int offloaded = 0;
  double npu_us = 0;
  for (int i = gpu_experts; i < num_experts && plan.count < limit; ++i) {
    int id = order[i];
    int count = histogram[id];
    if (count < min_rows || count > tokens) continue;
    int shape = std::lower_bound(capacities.begin(), capacities.end(), count) - capacities.begin();
    if (used_slots[shape] == available[shape]) continue;
    if (xmx) {
      // Faster local branch and extra N/16 transpose on the NPU worker.
      const double gpu_us = 2100.0 + 1.02 * (active_rows - offloaded);
      const double next_us = npu_us + (with_cpu ? 820.0 + 0.45 * capacities[shape] : 1050.0 + 0.55 * capacities[shape]);
      if (next_us >= gpu_us) break;
      npu_us = next_us;
    } else {
      const double cpu_us = 4700.0 + 4.43 * (active_rows - offloaded);
      const double next_us = npu_us + 620.0 + 0.30 * capacities[shape];
      if (next_us >= cpu_us) break;
      npu_us = next_us;
    }
    plan.jobs[plan.count++] = {id, shape, used_slots[shape]++};
    offloaded += count;
  }
  if (offloaded < min_offload_rows * tokens / rows || offloaded * 100 < active_rows * min_offload_percent) return {};
  return plan;
}

inline bool overlaps(const void* a, const void* b, size_t bytes) {
  const auto x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
  return (x < y ? y - x : x - y) < bytes;
}
}  // namespace kt::intel_npu::planner
