"""CPU-only contract guards for the native FP8 layerwise transport."""

from __future__ import annotations

import ast
import copy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


AMX_PATH = Path(__file__).resolve().parents[1] / "python/utils/amx.py"
TRANSPORT_HPP_PATH = Path(__file__).resolve().parents[1] / "fp8_layerwise_transport.hpp"
TRANSPORT_CPP_PATH = Path(__file__).resolve().parents[1] / "fp8_layerwise_transport.cpp"
BINDINGS_PATH = Path(__file__).resolve().parents[1] / "ext_bindings.cpp"


def _compile_thin_method():
    tree = ast.parse(AMX_PATH.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NativeMoEWrapper")
    method = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run_layerwise_fp8_batch"
    )
    function = copy.deepcopy(method)
    function.name = "invoke"
    function.decorator_list = []
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = {}
    exec(compile(module, str(AMX_PATH), "exec"), namespace)
    return namespace["invoke"]


class _MoeRecorder:
    def __init__(self):
        self.calls = []

    def run_layerwise_fp8_batch(self, *args):
        self.calls.append(args)
        return "native-result"


class _CPUInferRecorder:
    def __init__(self):
        self.sync_count = 0

    def sync(self):
        self.sync_count += 1


class TestFP8LayerwiseTransportContract(unittest.TestCase):
    def test_native_transport_exports_tp8_capacity(self):
        header = TRANSPORT_HPP_PATH.read_text(encoding="utf-8")
        source = TRANSPORT_CPP_PATH.read_text(encoding="utf-8")
        bindings = BINDINGS_PATH.read_text(encoding="utf-8")

        self.assertIn("kFP8LayerwiseMaxTPSize = 8", header)
        self.assertIn("kFP8LayerwiseControlBytes = 8192", header)
        self.assertIn("tp_size > kFP8LayerwiseMaxTPSize", source)
        self.assertIn("TP sizes 1 through 8", source)
        self.assertIn('m.attr("FP8_LAYERWISE_CONTROL_BYTES")', bindings)
        self.assertIn('m.attr("FP8_LAYERWISE_MAX_TP_SIZE")', bindings)

    def test_thin_wrapper_forwards_exact_layer_contract(self):
        invoke = _compile_thin_method()
        moe = _MoeRecorder()
        cpu_infer = _CPUInferRecorder()
        wrapper = SimpleNamespace(method="FP8", moe=moe, cpu_infer=cpu_infer)
        transport = object()

        result = invoke(wrapper, transport, 7, 12, 288)

        self.assertEqual(result, "native-result")
        self.assertEqual(cpu_infer.sync_count, 1)
        self.assertEqual(moe.calls, [(transport, 7, 12, 288)])

    def test_thin_wrapper_rejects_non_block_fp8(self):
        invoke = _compile_thin_method()
        wrapper = SimpleNamespace(method="BF16", moe=_MoeRecorder())

        with self.assertRaisesRegex(RuntimeError, "only valid for the block-FP8"):
            invoke(wrapper, object(), 1, 0, 1)

    def test_native_source_keeps_hot_protocol_out_of_python(self):
        source = AMX_PATH.read_text(encoding="utf-8")
        tree = ast.parse(source)
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NativeMoEWrapper")
        method = next(
            node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run_layerwise_fp8_batch"
        )
        self.assertFalse(any(isinstance(node, (ast.For, ast.While)) for node in ast.walk(method)))

    def test_pipelined_consumer_overlaps_slots_and_drains_on_teardown(self):
        compiler = shutil.which("c++") or shutil.which("g++")
        if compiler is None:
            self.skipTest("C++ compiler required")

        with tempfile.TemporaryDirectory(prefix="kt-fp8-transport-") as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "cuda_runtime_api.h").write_text(
                r"""#pragma once
#include <atomic>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <vector>

using cudaError_t = int;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorNotReady = 600;
constexpr unsigned int cudaStreamNonBlocking = 1;
constexpr unsigned int cudaEventDisableTiming = 2;
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1 };

struct FakeStream {
  std::atomic<int> sync_calls{0};
};
struct FakeEvent {
  std::atomic<int> queries_left{0};
  std::atomic<bool> in_flight{false};
};
using cudaStream_t = FakeStream*;
using cudaEvent_t = FakeEvent*;

inline std::atomic<int> g_in_flight{0};
inline std::atomic<int> g_max_in_flight{0};
inline std::atomic<int> g_stream_syncs{0};

inline const char* cudaGetErrorString(cudaError_t) { return "fake cuda error"; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
  *s = new FakeStream();
  return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t s) {
  if (s) {
    ++s->sync_calls;
    ++g_stream_syncs;
  }
  return cudaSuccess;
}
inline cudaError_t cudaStreamDestroy(cudaStream_t s) {
  delete s;
  return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* e, unsigned int) {
  *e = new FakeEvent();
  return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
  delete e;
  return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind, cudaStream_t) {
  std::memcpy(dst, src, n);
  return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e, cudaStream_t) {
  // Stay not-ready for a few queries so the consumer can enqueue the second slot concurrently.
  e->queries_left.store(3, std::memory_order_release);
  if (!e->in_flight.exchange(true, std::memory_order_acq_rel)) {
    int cur = g_in_flight.fetch_add(1, std::memory_order_acq_rel) + 1;
    int prev = g_max_in_flight.load(std::memory_order_acquire);
    while (cur > prev && !g_max_in_flight.compare_exchange_weak(prev, cur, std::memory_order_acq_rel)) {}
  }
  return cudaSuccess;
}
inline cudaError_t cudaEventQuery(cudaEvent_t e) {
  int left = e->queries_left.fetch_sub(1, std::memory_order_acq_rel);
  if (left > 1) return cudaErrorNotReady;
  if (e->in_flight.exchange(false, std::memory_order_acq_rel)) {
    g_in_flight.fetch_sub(1, std::memory_order_acq_rel);
  }
  return cudaSuccess;
}
""",
                encoding="utf-8",
            )
            harness = tmp / "harness.cpp"
            harness.write_text(
                r"""#include "fp8_layerwise_transport.hpp"
#include "cuda_runtime_api.h"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace kt::layerwise;

int main() {
  alignas(4096) std::uint8_t control_mem[kFP8LayerwiseControlBytes]{};
  auto control_ptr = reinterpret_cast<std::uintptr_t>(control_mem);
  initialize_fp8_layerwise_control(control_ptr, sizeof(control_mem), 1);

  constexpr int kMaxExperts = 16;
  const std::vector<std::size_t> expert_nbytes = {64, 16, 32, 16};
  std::vector<std::vector<std::uint8_t>> host_bufs;
  std::vector<std::uintptr_t> local_host_ptrs;
  for (int s = 0; s < kFP8LayerwiseHostSlots; ++s) {
    for (int k = 0; k < kFP8LayerwiseBufferKinds; ++k) {
      host_bufs.emplace_back(expert_nbytes[k], 0);
      local_host_ptrs.push_back(reinterpret_cast<std::uintptr_t>(host_bufs.back().data()));
    }
  }
  std::vector<std::vector<std::uint8_t>> gpu_bufs;
  std::vector<std::uintptr_t> local_gpu_ptrs;
  for (int k = 0; k < kFP8LayerwiseBufferKinds; ++k) {
    gpu_bufs.emplace_back(expert_nbytes[k] * kMaxExperts, 0);
    local_gpu_ptrs.push_back(reinterpret_cast<std::uintptr_t>(gpu_bufs.back().data()));
  }

  FP8LayerwiseTransport transport(control_ptr, sizeof(control_mem), 0, 1, 0,
                                  local_host_ptrs, local_gpu_ptrs, local_host_ptrs,
                                  expert_nbytes, kMaxExperts, 5000);

  std::uint64_t epoch = 1;
  for (int count : {1, 2, 3, 7, 16}) {
    for (auto& g : gpu_bufs) std::memset(g.data(), 0, g.size());
    transport.join(epoch, static_cast<std::int64_t>(epoch), count);
    transport.run_producer(
        epoch, static_cast<std::int64_t>(epoch), count,
        [&](int expert_id, const std::vector<std::uintptr_t>& w13, const std::vector<std::uintptr_t>& w13s,
            const std::vector<std::uintptr_t>& w2, const std::vector<std::uintptr_t>& w2s) {
          std::uint8_t tag = static_cast<std::uint8_t>((epoch * 31 + expert_id + 1) & 0xFF);
          std::memset(reinterpret_cast<void*>(w13[0]), tag, expert_nbytes[0]);
          std::memset(reinterpret_cast<void*>(w13s[0]), tag ^ 1, expert_nbytes[1]);
          std::memset(reinterpret_cast<void*>(w2[0]), tag ^ 2, expert_nbytes[2]);
          std::memset(reinterpret_cast<void*>(w2s[0]), tag ^ 3, expert_nbytes[3]);
        });
    auto stats = transport.wait(epoch);
    assert(!stats.poisoned);
    assert(stats.expert_count == count);
    for (int e = 0; e < count; ++e) {
      std::uint8_t tag = static_cast<std::uint8_t>((epoch * 31 + e + 1) & 0xFF);
      assert(gpu_bufs[0][e * expert_nbytes[0]] == tag);
      assert(gpu_bufs[1][e * expert_nbytes[1]] == static_cast<std::uint8_t>(tag ^ 1));
      assert(gpu_bufs[2][e * expert_nbytes[2]] == static_cast<std::uint8_t>(tag ^ 2));
      assert(gpu_bufs[3][e * expert_nbytes[3]] == static_cast<std::uint8_t>(tag ^ 3));
    }
    ++epoch;
  }

  transport.close();
  assert(g_max_in_flight.load() >= 2);
  assert(g_in_flight.load() == 0);
  assert(g_stream_syncs.load() >= 1);
  return 0;
}
""",
                encoding="utf-8",
            )
            binary = tmp / "harness"
            subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-pthread",
                    "-DKTRANSFORMERS_USE_CUDA=1",
                    "-I",
                    str(tmp),
                    "-I",
                    str(TRANSPORT_HPP_PATH.parent),
                    str(harness),
                    str(TRANSPORT_CPP_PATH),
                    "-o",
                    str(binary),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run([str(binary)], check=True, capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()
