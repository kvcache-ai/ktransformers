// SPDX-License-Identifier: Apache-2.0
#include <cassert>

#include "planner.hpp"
#include "trace.hpp"

using kt::intel_npu::Profile;
using namespace kt::intel_npu::planner;

static void check_trace() {
  using kt::intel_npu::ChunkTrace;
  using R = ChunkTrace::Result;
  ChunkTrace trace;
  // Failed work is local, even when the NPU had jobs in flight.
  assert(!trace.add(Profile::Xmx, 0, rows, R::Merged, {12, 1600}, {2, 900}, {3, 80}));
  assert(!trace.add(Profile::Xmx, 1, rows, R::Merged, {9, 1500}, {1, 800}));
  assert(!trace.add(Profile::Xmx, 2, rows, R::NoPlan, {9, 300}));
  assert(!trace.add(Profile::Xmx, 3, rows, R::Retry, {10, 1200}, {1, 900}, {2, 40}));
  for (int i = 4; i < ChunkTrace::layers; ++i)
    assert(trace.add(Profile::Xmx, i, rows, R::Disabled, {}) == (i == ChunkTrace::layers - 1));
  assert(trace.merged == 2 && trace.tri == 1 && trace.no_plan == 1 && trace.retry == 1 && trace.disabled == 36);
  assert(trace.npu.experts == 3 && trace.npu.rows == 1700);
  assert(trace.vnni.experts == 3 && trace.vnni.rows == 80);
  assert(trace.xmx.experts == 34 && trace.xmx.rows == 2820);

  // A new chunk resets the totals even if it is the same size. No
  // combining two partial passes or mixing an unsupported tail with it.
  assert(!trace.add(Profile::Vnni, 0, rows, R::Merged, {10, 800}, {2, 500}));
  assert(trace.vnni.rows == 300 && trace.npu.rows == 500 && trace.xmx.rows == 0);
  assert(!trace.add(Profile::Vnni, 1, 300, R::Unsupported, {3, 80}));
  assert(trace.next == 0);
  assert(!trace.add(Profile::Xmx, 0, 300, R::Unsupported, {3, 80}));
  assert(!trace.add(Profile::Xmx, 2, 300, R::Unsupported, {3, 80}));
  assert(trace.next == 0);
  for (int i = 0; i < ChunkTrace::layers; ++i)
    assert(trace.add(Profile::Xmx, i, 300, R::Unsupported, {3, 80}) == (i == ChunkTrace::layers - 1));
  assert(trace.unsupported == 40 && trace.xmx.rows == 3200 && !trace.npu.rows && !trace.vnni.rows);
}

int main() {
  check_trace();
  Histogram h{};
  // A busy CUDA expert must not be offered to either host backend.
  h[0] = rows;
  assert(choose_expert_plan(h, 0, Profile::Vnni, rows, false).count == 0);
  // Saturate the 128-row bucket. Equal counts preserve expert ID order;
  // a full bucket must not alias output slots or spill into a larger graph.
  std::fill_n(h.begin() + gpu_experts, 100, 128);
  auto plan = choose_expert_plan(h, 12800, Profile::Vnni, rows, false);
  assert(plan.count == vnni_slots[0]);
  for (int i = 0; i < plan.count; ++i) {
    const auto [expert, shape, slot] = plan.jobs[i];
    assert(expert == gpu_experts + i && shape == 0 && slot == i);
  }
  assert(choose_expert_plan(h, 12800, Profile::Xmx, rows, true).count == 0);

  // Exactly 160 rows crosses the 2048-token XMX minimum. Use two bucket
  // sizes to distinguish the two-way and three-way expert limits.
  h.fill(0);
  std::fill_n(h.begin() + gpu_experts, 6, 512);
  std::fill_n(h.begin() + gpu_experts + 6, 4, 160);
  std::fill_n(h.begin() + gpu_experts + 10, 160, 64);
  constexpr int active = 6 * 512 + 4 * 160 + 160 * 64;
  assert(choose_expert_plan(h, active, Profile::Xmx, rows, false).count == 8);
  assert(choose_expert_plan(h, active, Profile::Xmx, rows, true).count == 10);

  // One 768-row expert meets the absolute threshold but covers less than 5%.
  h.fill(0);
  h[gpu_experts] = 768;
  std::fill_n(h.begin() + gpu_experts + 1, 240, 64);
  assert(choose_expert_plan(h, 768 + 240 * 64, Profile::Xmx, rows, false).count == 0);
}
