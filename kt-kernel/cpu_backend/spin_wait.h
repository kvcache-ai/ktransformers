#pragma once
// Bounded polling before a blocking wait, for the threads that hand work between the GPU stream and
// the CPU worker pool (the TaskQueue thread, callers of TaskQueue::sync and the XPU stream-bridge worker).

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

namespace kt {

inline void cpu_relax() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__)
  // `yield` is a NOP on current Arm server cores; `isb` gives the few-nanosecond delay a spin loop wants.
  __asm__ __volatile__("isb");
#else
  std::this_thread::yield();
#endif
}

// KT_HANDOFF_SPIN_US: how long (microseconds) a hand-off thread keeps polling before it parks on its
// condition variable or blocks in the driver. 0 (the default) parks at once, as before. It applies to
// every backend: TaskQueue::worker and TaskQueue::sync use it in all builds, the XPU stream bridge
// additionally for its own two waits.
//
// Why it exists: during decode the TaskQueue thread and the stream-bridge thread are each woken about
// once per MoE layer, a few hundred microseconds apart. Neither is pinned, so when one sleeps on an
// otherwise idle core that core enters a deep idle state between two wakes. Measured on 2x Xeon 6980P
// (intel_idle declares 170 us exit latency for C6 and 210 us for C6P): about one C6P entry per layer on
// each thread's CPU, and 29 ms instead of 9 ms of CPU-expert time per 48-layer token (Qwen3-30B-A3B
// experts). The worker pool does not see this because its threads busy-wait for 50 ms before parking.
// A budget longer than the gap between two hand-offs (2000-5000 us covers a decode step) keeps both
// threads awake while tokens are flowing and still lets them sleep when the server is idle.
//
// Cost: while tokens flow, each polling thread keeps one logical CPU busy, so leave CPUs free beyond
// the pinned worker pool. Read once per process, by the first TaskQueue thread; values above one
// second are capped; an unparseable value is ignored with a message on stderr.
inline uint64_t handoff_spin_ns() {
  static const uint64_t value = []() -> uint64_t {
    const char* s = std::getenv("KT_HANDOFF_SPIN_US");
    if (s == nullptr || *s == '\0') return 0;
    char* end = nullptr;
    const unsigned long long us = std::strtoull(s, &end, 10);
    // strtoull skips leading blanks and accepts a sign, so look for a '-' anywhere.
    if (end == s || *end != '\0' || std::strchr(s, '-') != nullptr) {
      std::fprintf(stderr, "[kt-kernel] ignoring invalid KT_HANDOFF_SPIN_US='%s' (expected microseconds)\n", s);
      return 0;
    }
    return static_cast<uint64_t>(std::min<unsigned long long>(us, 1000000ULL)) * 1000ULL;
  }();
  return value;
}

// Polls ready() for at most budget_ns, once every `stride` pauses. Returns true as soon as ready()
// does, false when the budget runs out (the caller then falls back to its blocking wait, which
// re-checks the same condition). Use a stride above 1 when ready() is not a plain atomic load.
template <class Pred>
inline bool spin_until(Pred&& ready, uint64_t budget_ns, int stride = 1) {
  if (ready()) return true;
  if (budget_ns == 0) return false;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(budget_ns);
  for (;;) {
    for (int i = 0; i < 32; i += stride) {
      for (int j = 0; j < stride; ++j) cpu_relax();
      if (ready()) return true;
    }
    if (std::chrono::steady_clock::now() >= deadline) return false;
  }
}

}  // namespace kt
