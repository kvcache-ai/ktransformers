#pragma once

// ============================================================================
// Intel XPU vendor adapter for cpu_backend.
//
// Unlike vendors/hip.h, musa.h and ascend_npu.h this header does not alias the
// CUDA runtime API: torch.xpu streams are in-order sycl::queue objects and the
// bridge that emulates cudaLaunchHostFunc on them lives in
// cpu_backend/xpu_stream_bridge.cpp, the only translation unit of the build
// that includes SYCL / Level Zero headers (and the only one that needs their
// include paths). This header must therefore stay free of SYCL and Level Zero
// includes so that cpuinfer.h and ext_bindings.cpp keep compiling with the
// plain host compiler.
//
// Semantics, environment knobs (KT_XPU_BRIDGE, KT_XPU_BRIDGE_EVENTS) and the
// differences from CUDA are documented at the top of xpu_stream_bridge.cpp.
// ============================================================================

#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace kt::xpu {

// queue is a sycl::queue* (torch.xpu.Stream.sycl_queue). cudaLaunchHostFunc semantics: fn(arg) runs after all
// work already enqueued on the queue; work enqueued afterwards does not wait for it (l0 mode) / waits for it
// (host_task mode) — callers must not rely on either. keep_alive, if set, is released only once fn has run (for a
// host task recorded into a graph: once the graph is destroyed): pass the owner of whatever fn(arg) uses.
// If fn registered a task owner (register_task_owner), that owner is held the same way, unless fn takes it over
// (take_task_owner).
void launch_host_func(void* queue, void (*fn)(void*), void* arg, std::shared_ptr<void> keep_alive = nullptr);

// For a host function whose arg leads to a further owner: owner(arg) returns it (or nothing if it is gone), and
// launch_host_func() holds it next to keep_alive. Anything fn hands on, such as a CPU task, has to hold it itself:
// take_task_owner() hands it over.
// Registered once per fn; a repeated registration is ignored. Safe to call concurrently with launch_host_func().
using TaskOwnerFn = std::shared_ptr<void> (*)(void* arg);
void register_task_owner(void (*fn)(void*), TaskOwnerFn owner);

// Called by fn while launch_host_func() runs it: the task owner held for it, so that fn can hand it on (to a CPU
// task, say) without taking a reference of its own. Moved out where the bridge drops it as soon as fn returns; a
// copy for a host task, which a graph may replay. Empty for any other caller, and on a second call (l0 mode).
std::shared_ptr<void> take_task_owner(void (*fn)(void*));

// Called by fn while launch_host_func() runs it: keep_alive.get() for this launch (for a recorded host task: the
// recording's), or null. Unlike fn's argument, which every launch of it shares, it belongs to this launch.
void* running_keep_alive(void (*fn)(void*));

// Blocks the queue until drain() returns. drain runs after all previously enqueued work on the queue and after
// every earlier launch_host_func on the same queue. keep_alive is held like launch_host_func's, until drain has run.
// (Passing it here rather than capturing it in drain keeps a small drain inside std::function: no heap allocation.)
void launch_sync(void* queue, std::function<void()> drain, std::shared_ptr<void> keep_alive = nullptr);

const char* bridge_mode();     // configured default: "l0" or "host_task" (recording queues always use host_task)
unsigned int bridge_events();  // configured Level Zero event ring size per queue (l0 mode)
// Rethrows (std::runtime_error) the first error fn / drain raised since the last launch_* or check_error(), and
// clears it. Such an error cannot fail the stream: the GPU is released anyway, so a device synchronisation returns
// normally. Call this after it, before using the output.
void check_error();
// Stops workers (after the items they hold), waits for host tasks submitted outside graph recording, releases Level
// Zero objects and forgets cached config and errors; idempotent.
void shutdown();

// None of the functions above may be called from inside fn / drain (they throw std::runtime_error).

// Test hook: a host function on `queue` calls launch_sync() and shutdown() while another thread is inside shutdown().
// Returns their error messages ("" = no error), or {"timeout", "timeout"} if that shutdown() deadlocked.
std::vector<std::string> reentry_probe(void* queue, unsigned int timeout_ms);
// Test hook: a sync edge on `queue` whose drain throws `message`, as TaskQueue::sync does for a failed CPU task.
void fail_sync(void* queue, const std::string& message);
// Test hook: launches a host function that sleeps sleep_ms, then throws, and calls shutdown() at once. Returns
// {"finished" | "still running" (when shutdown() returned), check_error() then, check_error() 2 * sleep_ms later}.
std::vector<std::string> shutdown_drain_probe(void* queue, unsigned int sleep_ms);

}  // namespace kt::xpu
