// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdio>

#include "prefill.hpp"

namespace kt::intel_npu {

struct RouteCounts {
  int experts = 0, rows = 0;
  void add(RouteCounts w) {
    experts += w.experts;
    rows += w.rows;
  }
};

// The supported SGLang configuration is a single request, TP/PP/DP=1,
// Qwen3.5-35B-A3B. A chunk is one ordered pass over its 40 MoE layers.
struct ChunkTrace {
  static constexpr int layers = 40;
  enum class Result { Merged, Unsupported, NoPlan, Memory, Busy, Ineligible, Disabled, InitFailed, Retry };
  int tokens = 0, next = 0;
  RouteCounts xmx, npu, vnni;
  int merged = 0, tri = 0, unsupported = 0, no_plan = 0, memory = 0, busy = 0, ineligible = 0, disabled = 0,
      init_failed = 0, retry = 0;

  bool add(Profile profile, int layer, int length, Result result, RouteCounts host, RouteCounts offload = {},
           RouteCounts cpu = {}) {
    if (layer == 0 || layer != next || length != tokens) *this = {};
    if (layer != next) return false;  // Never join partial or out-of-order chunks.
    tokens = length;
    ++next;
    switch (result) {
      case Result::Merged:
        ++merged;
        if (cpu.rows && host.rows > offload.rows + cpu.rows) ++tri;
        npu.add(offload);
        vnni.add(cpu);
        host.experts -= offload.experts + cpu.experts;
        host.rows -= offload.rows + cpu.rows;
        break;
      case Result::Unsupported:
        ++unsupported;
        break;
      case Result::NoPlan:
        ++no_plan;
        break;
      case Result::Memory:
        ++memory;
        break;
      case Result::Busy:
        ++busy;
        break;
      case Result::Ineligible:
        ++ineligible;
        break;
      case Result::Disabled:
        ++disabled;
        break;
      case Result::InitFailed:
        ++init_failed;
        break;
      case Result::Retry:
        ++retry;
        break;
    }
    (profile == Profile::Xmx ? xmx : vnni).add(host);
    return next == layers;
  }

  void print() const {
    std::fprintf(
        stderr,
        "[KT Hybrid Prefill] tokens=%d layers=%d hybrid_layers=%d tri_layers=%d skipped_layers=%d fallback_layers=%d "
        "XMX_experts=%d XMX_rows=%d NPU_experts=%d NPU_rows=%d VNNI_experts=%d VNNI_rows=%d "
        "unsupported_chunk_size=%d no_plan=%d memory_guard=%d pool_busy=%d ineligible=%d "
        "disabled=%d init_failed=%d retry=%d\n",
        tokens, layers, merged, tri, unsupported + no_plan + memory + busy + ineligible, disabled + init_failed + retry,
        xmx.experts, xmx.rows, npu.experts, npu.rows, vnni.experts, vnni.rows, unsupported, no_plan, memory, busy,
        ineligible, disabled, init_failed, retry);
  }
};

}  // namespace kt::intel_npu
