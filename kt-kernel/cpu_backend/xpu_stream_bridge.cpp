#if defined(KTRANSFORMERS_USE_XPU)

// ============================================================================
// Intel XPU stream bridge for cpu_backend (implements vendors/xpu.h).
//
// torch.xpu streams are in-order sycl::queue objects; torch.xpu.Stream.sycl_queue
// is the raw sycl::queue* that the Python side hands to
// CPUInfer::submit_with_cuda_stream / sync_with_cuda_stream as an integer. This
// file emulates cudaLaunchHostFunc on such a queue so the rest of cpu_backend
// keeps its CUDA-shaped flow:
//
//   submit edge (launch_host_func): GPU -> CPU. fn(arg) runs once everything
//                                   enqueued on the queue before it has finished.
//   sync edge   (launch_sync):      CPU -> GPU. Work enqueued after it waits
//                                   until drain() has returned.
//
// Two implementations are available, selected with KT_XPU_BRIDGE:
//
//   l0 (default)  submit = q.ext_oneapi_submit_barrier(); a per-queue worker
//                 thread waits on the returned event, then calls fn. sync = the
//                 same barrier (so drain() is ordered after preceding GPU work)
//                 plus a second barrier on a host-visible Level Zero event that
//                 the worker signals (zeEventHostSignal) once drain() and every
//                 earlier item have run. On an Arc Pro B60 with torch 2.14 a
//                 submit costs about 5 us of host time and a sync about 12 us.
//                 The events come from a per-queue ring (KT_XPU_BRIDGE_EVENTS).
//   host_task     q.submit(h.host_task(...)) for both edges: exactly
//                 cudaLaunchHostFunc's semantics, and what a recording queue
//                 uses. About 14 us of host time per edge on the same setup.
//
// Semantic differences from CUDA:
//   * In l0 mode the stream is NOT held while fn runs: work enqueued after
//     launch_host_func may execute concurrently with fn. In host_task mode (as
//     on CUDA) it waits. Callers must not rely on either; the sync edge is the
//     only CPU -> GPU ordering guarantee, and it holds in both modes.
//   * Items are processed strictly FIFO per queue, so drain() runs after every
//     earlier launch_host_func on the same queue, mirroring the in-stream order
//     of CUDA host functions, and no worker ever waits on another queue's
//     worker (no cross-queue deadlock). Host tasks bypass that FIFO, so when a
//     queue switches to the host_task path (it started recording) its worker's
//     FIFO is drained first -- otherwise a recorded drain could overtake an l0
//     item still waiting on the GPU. Once a host task has been recorded, in
//     either mode, every queue of that device (and context) stays on the
//     host_task path, since a graph can be replayed on any of them (torch
//     records on a side stream): a replayed drain could otherwise overtake an l0
//     item submitted between capture and replay. That holds across shutdown(),
//     so a graph recorded in host_task mode still pins the device after a
//     restart in l0 mode. The device's workers are closed and drained once then.
//     A runtime that refuses recorded host tasks never gets there.
//   * Queues that are recording (torch.xpu.XPUGraph capture) and queues whose
//     backend is not Level Zero always use host_task, whatever KT_XPU_BRIDGE
//     says: host tasks are recorded and replayed by the graph, whereas the Level
//     Zero event path is unverified under graph recording.
//   * As with CUDA host functions, fn / drain must not call back into the bridge: launch_*,
//     shutdown() and the config getters throw std::runtime_error when called from a thread
//     that is running one. A launch_* would otherwise wait on the registry lock that a
//     concurrent shutdown() holds while it joins that same thread.
//   * Exceptions thrown by fn / drain (e.g. TaskQueue::sync rethrowing a failed
//     CPU task) cannot propagate through the stream. They are printed to stderr,
//     the GPU-side event is still signalled (otherwise the queue would wait
//     forever), and the first one is rethrown as std::runtime_error by the next
//     launch_* call (on any queue) or by check_error(). A device synchronisation
//     therefore returns normally after a failed CPU task: callers check_error()
//     after it, before they use the output (kt_kernel.synchronize_device() does).
//     shutdown() drops the error, so a restart does not fail with a stale message
//     from before.
//
// Environment:
//   KT_XPU_BRIDGE         l0 (default) | host_task. Anything else raises
//                         std::runtime_error on first use.
//   KT_XPU_BRIDGE_EVENTS  Level Zero event ring size per queue in l0 mode
//                         (default 1024, minimum 2).
// Both are read lazily on first use; shutdown() forgets them so tests can switch
// modes in-process.
//
// Lifetime: shutdown() excludes in-flight launch_* calls on the queue it tears down (submit_mu_)
// and makes later ones fail with "worker is shutting down" rather than touch freed events. In
// host_task mode it waits for the host tasks already submitted outside graph recording, which may
// still use the caller's state, before it drops the parked error; a launch that raced it fails the
// same way. (Host tasks recorded into a graph run on replay: the graph's owner must have finished
// replaying it.)
// launch_host_func() holds keep_alive, and the task owner fn registered (register_task_owner: an MoE forward task
// names its MoE), until fn has run, or for a recorded host task until the graph is destroyed.
// shutdown() (bound as kt_kernel_ext.shutdown_xpu_stream_bridge and
// registered with atexit by the Python side) joins the workers and releases the
// Level Zero objects. The static destructor only joins threads and leaks the
// rest on purpose: the order of static destruction relative to the SYCL runtime
// is undefined.
// ============================================================================

#include <level_zero/ze_api.h>
#include <pthread.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "vendors/xpu.h"

namespace kt::xpu {

namespace {

constexpr const char* kLogPrefix = "[kt-kernel] xpu_stream_bridge: ";  // stderr diagnostics
constexpr const char* kErrPrefix = "kt-kernel XPU stream bridge: ";    // exception messages
constexpr uint32_t kDefaultEvents = 1024;
constexpr uint32_t kMinEvents = 2;

using HostFn = void (*)(void*);

enum class Mode { kL0, kHostTask };

struct Config {
  Mode mode = Mode::kL0;
  uint32_t num_events = kDefaultEvents;
};

// ---- diagnostics -----------------------------------------------------------

std::string describe(std::exception_ptr ep) {
  try {
    std::rethrow_exception(ep);
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "non-standard exception";
  }
}

void log_error(const std::string& message) {
  std::fprintf(stderr, "%s%s\n", kLogPrefix, message.c_str());
  std::fflush(stderr);
}

std::string ze_message(const char* what, ze_result_t result) {
  char code[32];
  std::snprintf(code, sizeof(code), "0x%08x", static_cast<unsigned>(result));
  return std::string(what) + " failed (ze_result_t " + code + ")";
}

void ze_check(ze_result_t result, const char* what) {
  if (result != ZE_RESULT_SUCCESS) throw std::runtime_error(kErrPrefix + ze_message(what, result));
}

[[noreturn]] void rethrow_sycl(const char* what, const sycl::exception& e) {
  throw std::runtime_error(std::string(kErrPrefix) + what + ": " + e.what());
}

// True on a thread that is running a bridged host function: every l0 worker thread, and a SYCL host
// task while it runs one. Like a CUDA host function, such a function must not call back into the
// bridge. A launch_* would wait for reg.mu, which a concurrent shutdown() holds while it joins this
// very thread, and shutdown() would join the thread it runs on. Both are rejected up front, before
// any lock is taken.
thread_local bool t_in_host_function = false;

void reject_reentry(const char* what) {
  if (t_in_host_function) {
    throw std::runtime_error(std::string(kErrPrefix) + what + " called from inside a bridged host function");
  }
}

// Marks the current thread for the lifetime of the guard (host_task bodies run on SYCL runtime
// threads that are shared with other work, so the previous value is restored).
class HostFunctionScope {
 public:
  HostFunctionScope() : outer_(t_in_host_function) { t_in_host_function = true; }
  ~HostFunctionScope() { t_in_host_function = outer_; }
  HostFunctionScope(const HostFunctionScope&) = delete;
  HostFunctionScope& operator=(const HostFunctionScope&) = delete;

 private:
  const bool outer_;
};

// ---- global state ----------------------------------------------------------

class Worker;

// First exception raised by fn / drain on a bridge thread. It cannot propagate
// through the stream, so it is parked here and rethrown once by the next
// launch_* call.
struct ErrorSlot {
  std::mutex mu;
  bool set = false;
  std::string message;
};

// register_task_owner(): host functions whose argument leads to a further owner. Append-only and read without the
// lock: launch_host_func() looks fn up on every call, and only registrations take mu.
struct TaskOwners {
  struct Entry {
    HostFn fn = nullptr;
    TaskOwnerFn owner = nullptr;
  };
  std::mutex mu;
  std::array<Entry, 256> entries;  // one per task function (per MoE type); far more than are bound
  std::atomic<size_t> count{0};
};

TaskOwners& task_owners() {
  static TaskOwners owners;
  return owners;
}

std::shared_ptr<void> task_owner_of(HostFn fn, void* arg) {
  const TaskOwners& t = task_owners();
  const size_t n = t.count.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    if (t.entries[i].fn == fn) return t.entries[i].owner(arg);
  }
  return nullptr;
}

// The launch of the host function running on this thread, for take_task_owner() and running_keep_alive().
// movable: the bridge drops the owner as soon as fn returns (an l0 item), so fn can take it over; a host task
// keeps it for replays.
struct RunningTaskOwner {
  HostFn fn = nullptr;
  std::shared_ptr<void>* owner = nullptr;
  bool movable = false;
  void* keep_alive = nullptr;
};
thread_local RunningTaskOwner t_running_task_owner;

class TaskOwnerScope {
 public:
  TaskOwnerScope(HostFn fn, std::shared_ptr<void>* owner, bool movable, void* keep_alive)
      : outer_(t_running_task_owner) {
    t_running_task_owner = {fn, owner, movable, keep_alive};
  }
  ~TaskOwnerScope() { t_running_task_owner = outer_; }
  TaskOwnerScope(const TaskOwnerScope&) = delete;
  TaskOwnerScope& operator=(const TaskOwnerScope&) = delete;

 private:
  const RunningTaskOwner outer_;
};

// host_task mode: host tasks submitted outside graph recording that have not finished yet.
// shutdown() waits for them: they may still use the caller's state (fn's argument, the buffers a
// drain reads) or park an error.
struct HostTasks {
  std::mutex mu;
  std::condition_variable cv;
  uint64_t in_flight = 0;
};

struct Registry {
  std::mutex mu;  // guards config, workers and generation; held for the whole of shutdown()
  std::optional<Config> config;
  std::unordered_map<sycl::queue*, std::shared_ptr<Worker>> workers;
  uint64_t generation = 0;  // bumped by shutdown(); a host-task launch routed before it is refused
  ErrorSlot error;
  HostTasks host_tasks;
  // The devices (with their context) a host task was recorded on, in either mode; in l0 mode their queues stay on the
  // host_task path (see the file comment and pin_device_locked()). Kept across shutdown(): a graph recorded before it
  // can still be replayed, also after a restart in another mode.
  std::vector<std::pair<sycl::context, sycl::device>> recorded_devices;
};

// Never deleted: Level Zero / SYCL objects must not be released during static
// destruction (see ExitGuard at the bottom).
Registry& registry() {
  static Registry* const instance = new Registry();
  return *instance;
}

void record_error(const std::string& message) {
  log_error(message);
  ErrorSlot& slot = registry().error;
  std::lock_guard<std::mutex> lock(slot.mu);
  if (!slot.set) {
    slot.set = true;
    slot.message = message;
  }
}

void rethrow_pending_error() {
  ErrorSlot& slot = registry().error;
  std::string message;
  {
    std::lock_guard<std::mutex> lock(slot.mu);
    if (!slot.set) return;
    slot.set = false;
    message = std::move(slot.message);
    slot.message.clear();
  }
  throw std::runtime_error(std::string(kErrPrefix) + "a bridged host function failed earlier: " + message);
}

// ---- l0 mode: one worker per sycl::queue -----------------------------------

class Worker {
 public:
  Worker(sycl::queue* q, uint32_t num_events);
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;
  // release() must have run first. At process teardown Worker objects are
  // leaked on purpose instead (see ExitGuard).
  ~Worker() = default;

  // Both return false, having done nothing and moved nothing, once close() has run: the caller routes the launch
  // again, and it takes the host_task path.
  bool launch_host_func(HostFn fn, void* arg, std::shared_ptr<void>& keep_alive, std::shared_ptr<void>& task_owner);
  bool launch_sync(std::function<void()>& drain, std::shared_ptr<void>& keep_alive);
  // Block until the worker has run everything queued so far. Used when a queue switches to the
  // host_task path (graph recording): host tasks bypass this FIFO, so without draining it first a
  // recorded drain could overtake an l0 item still waiting on the GPU.
  void drain_fifo();
  // Closes the l0 path for good: a host task was recorded on this worker's device (pin_device_locked()). Later
  // launches return false, so a drain_fifo() after this covers every item the worker will ever run.
  void close() { closed_.store(true, std::memory_order_release); }
  bool fenced() const { return fenced_.load(std::memory_order_acquire); }  // drained since close()
  const sycl::context& context() const { return ctx_; }
  const sycl::device& device() const { return dev_; }

  // Stop accepting items, let the thread finish what is queued (pending sync
  // events get signalled) and join it.
  void stop_and_join();
  // Destroy the Level Zero events / pool and drop the SYCL wrappers. Only after
  // stop_and_join(), never at process teardown.
  void release();

 private:
  struct Item {
    std::optional<sycl::event> gpu_ready;  // complete once everything enqueued before this item is done
    HostFn fn = nullptr;
    void* arg = nullptr;
    std::shared_ptr<void> keep_alive;    // owner of fn's / drain's state; dropped with the item, after it ran
    std::shared_ptr<void> task_owner;    // fn's registered task owner (register_task_owner), held the same way
    std::function<void()> drain;         // sync
    ze_event_handle_t signal = nullptr;  // sync: signalled after drain(); the queue waits on it
    // fence: carries no work, just reports that the worker has reached this point in the FIFO.
    std::shared_ptr<std::promise<void>> reached;
    bool is_sync() const { return signal != nullptr; }
  };
  struct Slot {
    ze_event_handle_t ze_event = nullptr;
    std::optional<sycl::event> wrapper;  // interop wrapper of ze_event used by the current barrier
    std::optional<sycl::event> barrier;  // barrier waiting on ze_event; complete => ze_event no longer in use
  };

  void create_events(uint32_t num_events);
  void throw_if_dead();  // submit_mu_ must be held
  void push(Item item);
  void run();

  sycl::queue* const q_;
  // Context and device are captured by value when the worker is created. q_ is the caller's pointer
  // and may dangle (or be reused by a new queue) once its owner frees it; worker_locked() compares
  // these against the queue it is handed now, so they must not be re-read through q_.
  const sycl::context ctx_;
  const sycl::device dev_;

  // Serialises "enqueue on q_, then push" so that the FIFO order equals the
  // queue order. Without it a sync barrier could precede, on the queue, a
  // submit barrier whose item precedes the sync item in the FIFO, and the
  // worker would wait on the GPU while the GPU waits on the worker.
  // It also excludes stop_and_join() / release() from the event ring below, so
  // a concurrent shutdown() cannot free the slots a launch is working on.
  std::mutex submit_mu_;
  bool dead_ = false;  // guarded by submit_mu_: set by stop_and_join(), rejects later launches
  // Read under submit_mu_: a launch either pushes before a later drain_fifo()'s fence, or sees it set.
  std::atomic<bool> closed_{false};
  std::atomic<bool> fenced_{false};
  ze_event_pool_handle_t pool_ = nullptr;
  std::vector<Slot> slots_;
  uint32_t next_slot_ = 0;

  std::mutex mu_;  // guards items_ and stop_
  std::condition_variable cv_;
  std::deque<Item> items_;
  bool stop_ = false;
  std::thread thread_;
};

Worker::Worker(sycl::queue* q, uint32_t num_events) : q_(q), ctx_(q->get_context()), dev_(q->get_device()) {
  create_events(num_events);
  thread_ = std::thread([this] { run(); });
}

void Worker::create_events(uint32_t num_events) {
  ze_context_handle_t ze_ctx = nullptr;
  ze_device_handle_t ze_dev = nullptr;
  try {
    ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx_);
    ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev_);
  } catch (const sycl::exception& e) {
    rethrow_sycl("get_native(Level Zero context / device)", e);
  }
  try {
    ze_event_pool_desc_t pool_desc{ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, ZE_EVENT_POOL_FLAG_HOST_VISIBLE,
                                   num_events};
    ze_check(zeEventPoolCreate(ze_ctx, &pool_desc, 1, &ze_dev, &pool_), "zeEventPoolCreate");
    slots_.resize(num_events);
    for (uint32_t i = 0; i < num_events; ++i) {
      ze_event_desc_t event_desc{ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, i, ZE_EVENT_SCOPE_FLAG_HOST,
                                 ZE_EVENT_SCOPE_FLAG_HOST};
      ze_check(zeEventCreate(pool_, &event_desc, &slots_[i].ze_event), "zeEventCreate");
    }
  } catch (...) {
    release();
    throw;
  }
}

void Worker::run() {
  (void)pthread_setname_np(pthread_self(), "kt-xpu-bridge");
  t_in_host_function = true;  // this thread only ever runs host functions; see reject_reentry()
  for (;;) {
    Item item;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this] { return stop_ || !items_.empty(); });
      // stop_ requested and nothing left: every pending sync event has been signalled.
      if (items_.empty()) return;
      item = std::move(items_.front());
      items_.pop_front();
    }
    if (item.reached) {
      item.reached->set_value();
      continue;
    }
    if (item.is_sync()) {
      if (item.gpu_ready) {
        // Order drain() after everything the queue had already been given, like a CUDA host
        // function. Unlike the submit edge below, a failed wait does NOT skip drain(): the GPU
        // is released by the signal at the end either way, and skipping the drain would let the
        // work behind the barrier read buffers whose CPU tasks never completed.
        try {
          item.gpu_ready->wait();
        } catch (const sycl::exception& e) {
          record_error(std::string("waiting for the queue before drain(): ") + e.what());
        }
      }
      try {
        item.drain();
      } catch (...) {
        record_error("drain() threw: " + describe(std::current_exception()));
      }
      // Signal even after a failure, otherwise the queue (and everything behind it) waits forever.
      ze_result_t result = zeEventHostSignal(item.signal);
      if (result != ZE_RESULT_SUCCESS) record_error(ze_message("zeEventHostSignal", result));
    } else {
      bool ready = false;
      try {
        if (item.gpu_ready) item.gpu_ready->wait();
        ready = true;
      } catch (const sycl::exception& e) {
        record_error(std::string("waiting for the queue before a host function: ") + e.what());
      }
      // Like cudaLaunchHostFunc, the host function is not called when the preceding work failed.
      if (ready) {
        try {
          TaskOwnerScope owner_scope(item.fn, &item.task_owner, /*movable=*/true, item.keep_alive.get());
          item.fn(item.arg);
        } catch (...) {
          record_error("host function threw: " + describe(std::current_exception()));
        }
      }
    }
  }
}

void Worker::throw_if_dead() {
  if (dead_) {
    throw std::runtime_error(std::string(kErrPrefix) + "worker is shutting down (shutdown() raced with launch_*)");
  }
}

void Worker::push(Item item) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stop_) {
      throw std::runtime_error(std::string(kErrPrefix) + "worker is shutting down (shutdown() raced with launch_*)");
    }
    items_.push_back(std::move(item));
  }
  cv_.notify_one();
}

bool Worker::launch_host_func(HostFn fn, void* arg, std::shared_ptr<void>& keep_alive,
                              std::shared_ptr<void>& task_owner) {
  std::lock_guard<std::mutex> lock(submit_mu_);
  throw_if_dead();
  if (closed_.load(std::memory_order_acquire)) return false;
  Item item;
  try {
    item.gpu_ready = q_->ext_oneapi_submit_barrier();
  } catch (const sycl::exception& e) {
    rethrow_sycl("ext_oneapi_submit_barrier", e);
  }
  item.fn = fn;
  item.arg = arg;
  item.keep_alive = std::move(keep_alive);
  item.task_owner = std::move(task_owner);
  push(std::move(item));
  return true;
}

bool Worker::launch_sync(std::function<void()>& drain, std::shared_ptr<void>& keep_alive) {
  std::lock_guard<std::mutex> lock(submit_mu_);
  throw_if_dead();
  if (closed_.load(std::memory_order_acquire)) return false;
  Slot& slot = slots_[next_slot_];
  next_slot_ = (next_slot_ + 1) % static_cast<uint32_t>(slots_.size());
  if (slot.barrier) {
    // Reuse. The barrier that consumed the slot's previous use completes only
    // after the worker signalled the event (in practice it is long done);
    // afterwards nothing references the event and it can be reset. The wrapper
    // is dropped and recreated rather than reused: the runtime may cache the
    // completion of an event it has already seen complete.
    // This wait can last until the GPU catches up, as can drain_fifo(): the Python bindings of the stream calls
    // (submit/sync_with_cuda_stream in ext_bindings.cpp) release the GIL before they get here.
    try {
      slot.barrier->wait();
    } catch (const sycl::exception& e) {
      rethrow_sycl("waiting for the previous barrier of a sync slot", e);
    }
    slot.barrier.reset();
    slot.wrapper.reset();
    ze_check(zeEventHostReset(slot.ze_event), "zeEventHostReset");
  }
  Item item;
  try {
    // Completes once everything enqueued before this sync has run; the worker waits on it so
    // drain() is ordered after preceding GPU work, as vendors/xpu.h promises.
    item.gpu_ready = q_->ext_oneapi_submit_barrier();
    slot.wrapper = sycl::make_event<sycl::backend::ext_oneapi_level_zero>(
        {slot.ze_event, sycl::ext::oneapi::level_zero::ownership::keep}, ctx_);
    slot.barrier = q_->ext_oneapi_submit_barrier({*slot.wrapper});
  } catch (const sycl::exception& e) {
    rethrow_sycl("make_event / ext_oneapi_submit_barrier", e);
  }
  item.drain = std::move(drain);
  item.keep_alive = std::move(keep_alive);
  item.signal = slot.ze_event;
  try {
    push(std::move(item));
  } catch (...) {
    // The barrier is already enqueued; signal so the queue is not stuck forever.
    (void)zeEventHostSignal(slot.ze_event);
    throw;
  }
  return true;
}

void Worker::drain_fifo() {
  std::lock_guard<std::mutex> lock(submit_mu_);
  if (dead_) return;  // nothing left to drain: shutdown() already joined the worker
  const bool closed = closed_.load(std::memory_order_acquire);
  auto reached = std::make_shared<std::promise<void>>();
  std::future<void> done = reached->get_future();
  Item item;
  item.reached = reached;
  push(std::move(item));
  // The items ahead of the fence only wait on GPU work and on CPU tasks, never on this thread, so
  // this cannot deadlock. shutdown() blocks on submit_mu_ meanwhile, but the worker keeps running.
  done.wait();
  if (closed) fenced_.store(true, std::memory_order_release);
}

void Worker::stop_and_join() {
  if (thread_.joinable() && std::this_thread::get_id() == thread_.get_id()) {
    throw std::runtime_error(std::string(kErrPrefix) + "shutdown() called from inside a bridged host function");
  }
  // submit_mu_ keeps a concurrent launch_* out of the event ring for the whole stop; dead_ makes
  // every later launch fail fast instead of touching slots release() is about to free.
  std::lock_guard<std::mutex> submit_lock(submit_mu_);
  dead_ = true;
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

void Worker::release() {
  std::lock_guard<std::mutex> submit_lock(submit_mu_);
  for (Slot& slot : slots_) {
    if (slot.barrier) {
      // Make sure no enqueued barrier still references the event before destroying it.
      try {
        slot.barrier->wait();
      } catch (const sycl::exception& e) {
        log_error(std::string("waiting for a sync barrier during shutdown: ") + e.what());
      }
      slot.barrier.reset();
    }
    slot.wrapper.reset();
    if (slot.ze_event != nullptr) {
      ze_result_t result = zeEventDestroy(slot.ze_event);
      if (result != ZE_RESULT_SUCCESS) log_error(ze_message("zeEventDestroy", result));
      slot.ze_event = nullptr;
    }
  }
  slots_.clear();
  if (pool_ != nullptr) {
    ze_result_t result = zeEventPoolDestroy(pool_);
    if (result != ZE_RESULT_SUCCESS) log_error(ze_message("zeEventPoolDestroy", result));
    pool_ = nullptr;
  }
}

// ---- configuration and routing ---------------------------------------------

Config read_config_from_env() {
  Config cfg;
  const char* mode = std::getenv("KT_XPU_BRIDGE");
  if (mode == nullptr || *mode == '\0' || std::strcmp(mode, "l0") == 0) {
    cfg.mode = Mode::kL0;
  } else if (std::strcmp(mode, "host_task") == 0) {
    cfg.mode = Mode::kHostTask;
  } else {
    throw std::runtime_error(std::string(kErrPrefix) + "unknown KT_XPU_BRIDGE value '" + mode +
                             "' (expected l0 or host_task)");
  }
  const char* events = std::getenv("KT_XPU_BRIDGE_EVENTS");
  if (events != nullptr && *events != '\0') {
    char* end = nullptr;
    errno = 0;
    unsigned long value = std::strtoul(events, &end, 10);
    if (errno != 0 || end == events || *end != '\0' || std::strchr(events, '-') != nullptr || value > UINT32_MAX) {
      throw std::runtime_error(std::string(kErrPrefix) + "invalid KT_XPU_BRIDGE_EVENTS value '" + events +
                               "' (expected an integer >= " + std::to_string(kMinEvents) + ")");
    }
    if (value < kMinEvents) {
      std::fprintf(stderr, "%sKT_XPU_BRIDGE_EVENTS=%lu is below the minimum of %u, using %u\n", kLogPrefix, value,
                   kMinEvents, kMinEvents);
      value = kMinEvents;
    }
    cfg.num_events = static_cast<uint32_t>(value);
  }
  return cfg;
}

const Config& config_locked(Registry& reg) {
  if (!reg.config) reg.config = read_config_from_env();
  return *reg.config;
}

bool use_host_task(const Config& cfg, sycl::queue* q) {
  if (cfg.mode == Mode::kHostTask) return true;
  try {
    if (q->get_backend() != sycl::backend::ext_oneapi_level_zero) return true;
    return q->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
  } catch (const sycl::exception& e) {
    rethrow_sycl("querying the queue backend / state", e);
  }
}

std::shared_ptr<Worker> worker_locked(Registry& reg, sycl::queue* q, const Config& cfg) {
  auto it = reg.workers.find(q);
  if (it != reg.workers.end()) {
    // The map is keyed on the caller's sycl::queue*, which the bridge does not own. torch keeps its
    // stream-pool queues for the process lifetime, but another caller could free a queue and have a
    // new one land on the same address -- whose context differs, so the cached worker's event pool
    // would belong to the wrong context. Re-create when the identity does not match.
    if (it->second->context() == q->get_context() && it->second->device() == q->get_device()) {
      return it->second;
    }
    it->second->stop_and_join();
    it->second->release();
    reg.workers.erase(it);
  }
  auto worker = std::make_shared<Worker>(q, cfg.num_events);
  reg.workers.emplace(q, worker);
  return worker;
}

struct Route {
  sycl::queue* q = nullptr;
  std::shared_ptr<Worker> worker;  // non-null => l0 path
  // host_task path, but these live l0 workers must be drained first: the queue's own while it records, and once a
  // host task was recorded on the device, each of the device's workers not drained since it was closed.
  std::vector<std::shared_ptr<Worker>> fence_workers;
  uint64_t generation = 0;  // registry generation the route was taken in
  bool track = false;       // host_task path outside graph recording: shutdown() waits for the task
  bool pin = false;         // recording: a host task submitted now pins the device (pin_device_locked())
};

bool device_recorded_locked(const Registry& reg, const sycl::context& ctx, const sycl::device& dev) {
  for (const auto& recorded : reg.recorded_devices) {
    if (recorded.first == ctx && recorded.second == dev) return true;
  }
  return false;
}

// A host task was just recorded on q, in either mode. A graph can be replayed on any queue of q's device, after l0
// items submitted between capture and replay, and a replayed drain would not wait for the worker to run them. So the
// device's queues take the host_task path from now on, in order with the replays. Returns the device's workers,
// closed, for the caller to drain outside reg.mu: before its launch returns, so before the capture can end.
std::vector<std::shared_ptr<Worker>> pin_device_locked(Registry& reg, sycl::queue* q) {
  std::vector<std::shared_ptr<Worker>> closed;
  const sycl::context ctx = q->get_context();
  const sycl::device dev = q->get_device();
  if (device_recorded_locked(reg, ctx, dev)) return closed;  // pinned by another launch meanwhile
  reg.recorded_devices.emplace_back(ctx, dev);
  for (auto& entry : reg.workers) {
    if (entry.second->context() == ctx && entry.second->device() == dev) {
      entry.second->close();
      closed.push_back(entry.second);
    }
  }
  return closed;
}

// True unless the queue is known not to be recording. A recorded host task runs on graph replay,
// maybe never, so shutdown() must not wait for it.
bool may_be_recording(sycl::queue* q) {
  try {
    return q->ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording;
  } catch (...) {
    return true;
  }
}

// Surfaces a pending error, resolves the configuration and decides the mode for this call.
Route route(void* queue) {
  if (queue == nullptr) throw std::invalid_argument(std::string(kErrPrefix) + "queue must not be null");
  rethrow_pending_error();
  Route r;
  r.q = static_cast<sycl::queue*>(queue);
  Registry& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  r.generation = reg.generation;
  const Config& cfg = config_locked(reg);
  // Empty unless this runtime has recorded a host task, so the l0 path pays nothing for the check.
  const bool pinned = cfg.mode == Mode::kL0 && !reg.recorded_devices.empty() &&
                      device_recorded_locked(reg, r.q->get_context(), r.q->get_device());
  if (!pinned && !use_host_task(cfg, r.q)) {
    r.worker = worker_locked(reg, r.q, cfg);
  } else if (pinned) {
    for (auto& entry : reg.workers) {
      const std::shared_ptr<Worker>& w = entry.second;
      if (!w->fenced() && w->context() == r.q->get_context() && w->device() == r.q->get_device()) {
        r.fence_workers.push_back(w);
      }
    }
    r.track = !may_be_recording(r.q);
  } else {
    // Do not create one here; only adopt a worker this queue already has, so its queued items keep
    // their order relative to the host task we are about to submit.
    auto it = reg.workers.find(r.q);
    if (it != reg.workers.end()) r.fence_workers.push_back(it->second);
    r.track = !may_be_recording(r.q);
    // In either mode: shutdown() forgets the mode but not the graph, so a restart in l0 mode must still find the
    // device pinned.
    r.pin = !r.track;
  }
  return r;
}

void host_task_finished() {
  HostTasks& ht = registry().host_tasks;
  std::lock_guard<std::mutex> lock(ht.mu);
  if (--ht.in_flight == 0) ht.cv.notify_all();
}

// host_task mode: cudaLaunchHostFunc semantics straight from the SYCL runtime.
// Errors are parked like in l0 mode; the SYCL runtime would otherwise swallow
// them (torch's queues have no async handler). Returns the workers a pin closed (see Route::pin), to be drained.
template <typename Body>
std::vector<std::shared_ptr<Worker>> submit_host_task(const Route& r, Body body, const char* what) {
  Registry& reg = registry();
  // Under reg.mu, so that a concurrent shutdown() either waits for this host task or ran entirely
  // before it; in that case the launch fails, as an l0 launch that raced shutdown() does. Host task
  // bodies never take reg.mu (see reject_reentry()), so shutdown() can wait for them holding it.
  std::lock_guard<std::mutex> lock(reg.mu);
  if (reg.generation != r.generation) {
    throw std::runtime_error(std::string(kErrPrefix) + "bridge is shutting down (shutdown() raced with launch_*)");
  }
  const bool track = r.track;
  if (track) {
    std::lock_guard<std::mutex> ht_lock(reg.host_tasks.mu);
    ++reg.host_tasks.in_flight;
  }
  try {
    r.q->submit([&](sycl::handler& h) {
      h.host_task([body = std::move(body), what, track]() mutable {
        {
          HostFunctionScope scope;
          try {
            body();
          } catch (...) {
            record_error(std::string(what) + " threw: " + describe(std::current_exception()));
          }
        }
        if (track) host_task_finished();
      });
    });
  } catch (const sycl::exception& e) {
    if (track) host_task_finished();
    rethrow_sycl("submitting a host_task", e);
  }
  // Only once the host task was recorded: a runtime that refuses it leaves the device on the l0 path.
  if (r.pin) return pin_device_locked(reg, r.q);
  return {};
}

void drain_all(const std::vector<std::shared_ptr<Worker>>& workers) {
  for (const auto& w : workers) w->drain_fifo();
}

// shutdown(), holding reg.mu: wait for the tracked host tasks, saying so if that takes a while (they
// run once the GPU work queued before them has finished).
void wait_for_host_tasks(Registry& reg) {
  std::unique_lock<std::mutex> lock(reg.host_tasks.mu);
  bool told = false;
  while (
      !reg.host_tasks.cv.wait_for(lock, std::chrono::seconds(10), [&reg] { return reg.host_tasks.in_flight == 0; })) {
    if (!told) {
      log_error("shutdown() is waiting for " + std::to_string(reg.host_tasks.in_flight) +
                " host task(s) still queued behind GPU work");
      told = true;
    }
  }
}

// Process teardown: only stop and join the worker threads. Their Level Zero /
// SYCL objects are leaked on purpose, because the order of static destruction
// relative to the SYCL runtime is undefined. The Python side registers
// shutdown() with atexit, so normally there is nothing left to join here.
struct ExitGuard {
  ~ExitGuard() {
    Registry& reg = registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (auto& entry : reg.workers) {
      try {
        entry.second->stop_and_join();
      } catch (...) {
      }
    }
  }
};
ExitGuard g_exit_guard;

}  // namespace

void launch_host_func(void* queue, void (*fn)(void*), void* arg, std::shared_ptr<void> keep_alive) {
  reject_reentry("launch_host_func()");
  if (fn == nullptr) throw std::invalid_argument(std::string(kErrPrefix) + "fn must not be null");
  std::shared_ptr<void> owner = task_owner_of(fn, arg);
  for (;;) {
    Route r = route(queue);
    if (r.worker) {
      if (r.worker->launch_host_func(fn, arg, keep_alive, owner)) return;
      continue;  // closed after this route was taken: the device was just pinned
    }
    drain_all(r.fence_workers);
    // keep_alive and owner live as long as the host task, which for a recorded one is as long as the graph.
    drain_all(submit_host_task(
        r,
        [fn, arg, keep_alive = std::move(keep_alive), owner = std::move(owner)]() mutable {
          TaskOwnerScope owner_scope(fn, &owner, /*movable=*/false, keep_alive.get());
          fn(arg);
        },
        "host function"));
    return;
  }
}

std::shared_ptr<void> take_task_owner(void (*fn)(void*)) {
  RunningTaskOwner& running = t_running_task_owner;
  if (running.fn != fn || running.fn == nullptr || running.owner == nullptr) return nullptr;
  return running.movable ? std::move(*running.owner) : *running.owner;
}

void* running_keep_alive(void (*fn)(void*)) {
  const RunningTaskOwner& running = t_running_task_owner;
  return running.fn != nullptr && running.fn == fn ? running.keep_alive : nullptr;
}

void register_task_owner(void (*fn)(void*), TaskOwnerFn owner) {
  if (fn == nullptr || owner == nullptr) {
    throw std::invalid_argument(std::string(kErrPrefix) + "register_task_owner(): fn and owner must not be null");
  }
  TaskOwners& t = task_owners();
  std::lock_guard<std::mutex> lock(t.mu);
  const size_t n = t.count.load(std::memory_order_relaxed);
  for (size_t i = 0; i < n; ++i) {
    if (t.entries[i].fn == fn) return;
  }
  if (n == t.entries.size()) throw std::length_error(std::string(kErrPrefix) + "too many task owner registrations");
  t.entries[n] = {fn, owner};
  t.count.store(n + 1, std::memory_order_release);  // publishes entries[n] to task_owner_of()
}

void launch_sync(void* queue, std::function<void()> drain, std::shared_ptr<void> keep_alive) {
  reject_reentry("launch_sync()");
  if (!drain) throw std::invalid_argument(std::string(kErrPrefix) + "drain must not be empty");
  for (;;) {
    Route r = route(queue);
    if (r.worker) {
      if (r.worker->launch_sync(drain, keep_alive)) return;
      continue;  // closed after this route was taken: the device was just pinned
    }
    drain_all(r.fence_workers);
    drain_all(
        submit_host_task(r, [drain = std::move(drain), keep_alive = std::move(keep_alive)] { drain(); }, "drain()"));
    return;
  }
}

const char* bridge_mode() {
  reject_reentry("bridge_mode()");
  Registry& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  return config_locked(reg).mode == Mode::kHostTask ? "host_task" : "l0";
}

unsigned int bridge_events() {
  reject_reentry("bridge_events()");
  Registry& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  return config_locked(reg).num_events;
}

void check_error() {
  reject_reentry("check_error()");
  rethrow_pending_error();
}

void shutdown() {
  // Before reg.mu: from a host function this would wait for the lock, or join its own thread.
  reject_reentry("shutdown()");
  Registry& reg = registry();
  std::lock_guard<std::mutex> lock(reg.mu);
  ++reg.generation;  // host-task launches routed before this point now fail instead of submitting
  for (auto& entry : reg.workers) entry.second->stop_and_join();
  for (auto& entry : reg.workers) entry.second->release();
  reg.workers.clear();
  // host_task mode: the tasks already submitted may still use the caller's state or park an error.
  // After the workers, whose sync events the GPU work ahead of those tasks may be waiting on.
  wait_for_host_tasks(reg);
  reg.config.reset();
  // Drop any parked error too. It was already reported on stderr, and carrying it across a
  // restart would make the next unrelated launch_* fail with a stale message.
  {
    std::lock_guard<std::mutex> error_lock(reg.error.mu);
    reg.error.set = false;
    reg.error.message.clear();
  }
}

namespace {

struct ReentryProbe {
  void* queue = nullptr;
  std::promise<void> started;
  std::promise<void> go;
  std::shared_future<void> go_seen;
  std::promise<void> finished;
  std::string launch_error = "did not run";
  std::string shutdown_error = "did not run";
};

std::string error_of(const std::function<void()>& call) {
  try {
    call();
  } catch (...) {
    return describe(std::current_exception());
  }
  return "";
}

void reentry_probe_fn(void* arg) {
  std::unique_ptr<std::shared_ptr<ReentryProbe>> holder(static_cast<std::shared_ptr<ReentryProbe>*>(arg));
  ReentryProbe& p = **holder;
  p.started.set_value();
  p.go_seen.wait();
  // By now the other thread holds reg.mu and is joining this thread.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  p.launch_error = error_of([&p] { launch_sync(p.queue, [] {}); });
  p.shutdown_error = error_of([] { shutdown(); });
  p.finished.set_value();
}

}  // namespace

std::vector<std::string> reentry_probe(void* queue, unsigned int timeout_ms) {
  const auto timeout = std::chrono::milliseconds(timeout_ms);
  auto probe = std::make_shared<ReentryProbe>();
  probe->queue = queue;
  probe->go_seen = probe->go.get_future().share();
  std::future<void> started = probe->started.get_future();
  std::future<void> host_fn_done = probe->finished.get_future();
  launch_host_func(queue, &reentry_probe_fn, new std::shared_ptr<ReentryProbe>(probe));
  if (started.wait_for(timeout) != std::future_status::ready) {
    probe->go.set_value();
    return {"host function did not run", ""};
  }
  auto finished = std::make_shared<std::promise<void>>();
  std::future<void> shutdown_done = finished->get_future();
  std::thread([finished] {
    try {
      shutdown();
    } catch (...) {
    }
    finished->set_value();
  }).detach();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));  // let that thread take reg.mu first
  probe->go.set_value();
  if (shutdown_done.wait_for(timeout) != std::future_status::ready) return {"timeout", "timeout"};
  // shutdown() has waited for the host function in both modes (joined the worker / waited for the host task).
  if (host_fn_done.wait_for(timeout) != std::future_status::ready) return {"host function did not finish", ""};
  return {probe->launch_error, probe->shutdown_error};
}

void fail_sync(void* queue, const std::string& message) {
  launch_sync(queue, [message] { throw std::runtime_error(message); });
}

namespace {

struct DrainProbe {
  unsigned int sleep_ms = 0;
  std::atomic<bool> finished{false};
};

void drain_probe_fn(void* arg) {
  std::unique_ptr<std::shared_ptr<DrainProbe>> holder(static_cast<std::shared_ptr<DrainProbe>*>(arg));
  DrainProbe& p = **holder;
  std::this_thread::sleep_for(std::chrono::milliseconds(p.sleep_ms));
  p.finished.store(true);
  throw std::runtime_error("failure from before shutdown()");
}

}  // namespace

std::vector<std::string> shutdown_drain_probe(void* queue, unsigned int sleep_ms) {
  auto probe = std::make_shared<DrainProbe>();
  probe->sleep_ms = sleep_ms;
  launch_host_func(queue, &drain_probe_fn, new std::shared_ptr<DrainProbe>(probe));
  shutdown();
  const std::string state = probe->finished.load() ? "finished" : "still running";
  const std::string error_at_return = error_of([] { check_error(); });
  // Long enough for a host function shutdown() did not wait for to finish and park its error.
  std::this_thread::sleep_for(std::chrono::milliseconds(2 * sleep_ms + 200));
  const std::string error_later = error_of([] { check_error(); });
  return {state, error_at_return, error_later};
}

}  // namespace kt::xpu

#endif  // KTRANSFORMERS_USE_XPU
