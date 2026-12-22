/**
 * @Description  :
 * @Author       : chenht2022
 * @Date         : 2024-07-16 10:43:18
 * @Version      : 1.0.0
 * @LastEditors  : chenht2022
 * @LastEditTime : 2024-08-07 09:47:43
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_CPUINFER_H
#define CPUINFER_CPUINFER_H

#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#if defined(KTRANSFORMERS_USE_CUDA) || defined(KTRANSFORMERS_USE_CUDA_HOST_CALLBACKS)
#include "vendors/cuda.h"
#elif KTRANSFORMERS_USE_MUSA
#include "vendors/musa.h"
#elif KTRANSFORMERS_USE_ROCM
#define __HIP_PLATFORM_AMD__
#include "vendors/hip.h"
#elif KTRANSFORMERS_USE_MACA
#include "vendors/maca.h"
#elif KTRANSFORMERS_USE_ASCEND_NPU
#include "vendors/ascend_npu.h"
#elif KTRANSFORMERS_USE_XPU
#include "vendors/xpu.h"
#endif

#include "./vendors/vendor.h"
#include "llama.cpp/ggml-impl.h"
#include "task_queue.h"
#include "worker_pool.h"

#if defined(KTRANSFORMERS_USE_XPU)
// In XPU builds Python owns a CPUInfer through a std::shared_ptr (see ext_bindings.cpp), so that the stream callbacks
// the bridge queues can hold it: a callback may run long after Python dropped the object. When nothing owns it
// through a shared_ptr (a C++ caller's own instance), weak_from_this() is empty and that caller keeps it alive.
class CPUInfer : public std::enable_shared_from_this<CPUInfer> {
#else
class CPUInfer {
#endif
 public:
  CPUInfer(int thread_num) {
    printf("CPUInfer[0x%lx]: Hello\n", (intptr_t)this);
    backend_ = new WorkerPool(thread_num);
    task_queue_ = new TaskQueue();
    for (int i = 0; i < (1 << 16); ++i) {
      ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(i);
    }
  }
  CPUInfer(int thread_num, int numa_id) {
    printf("CPUInfer[0x%lx]: Hello\n", (intptr_t)this);
    backend_ = new WorkerPool(thread_num, numa_id);
    task_queue_ = new TaskQueue();
    for (int i = 0; i < (1 << 16); ++i) {
      ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(i);
    }
  }

  CPUInfer(WorkerPoolConfig config) {
    printf("CPUInfer[0x%lx]: Hello\n", (intptr_t)this);
    backend_ = new WorkerPool(config);
    task_queue_ = new TaskQueue();
    for (int i = 0; i < (1 << 16); ++i) {
      ggml_table_f32_f16[i] = GGML_COMPUTE_FP16_TO_FP32(i);
    }
  }

  ~CPUInfer() {
    printf("CPUInfer[0x%lx]: Goodbye\n", (intptr_t)this);
#if defined(KTRANSFORMERS_USE_XPU)
    // The last owner can be a bridge callback: a submit nothing has synchronised yet, or a drain with
    // allow_n_pending > 0 that leaves the deferred task queued. The task queue's destructor would drop the tasks
    // still queued, so run everything already submitted first. Nobody is left to report a task's error to.
    try {
      task_queue_->sync(0);
    } catch (const std::exception& e) {
      fprintf(stderr, "CPUInfer[0x%lx]: a task failed while it was being destroyed: %s\n", (intptr_t)this, e.what());
    } catch (...) {
      fprintf(stderr, "CPUInfer[0x%lx]: a task failed while it was being destroyed\n", (intptr_t)this);
    }
#endif
    // Task queue first: its destructor joins the worker after the task it is running, which may use backend_.
    delete task_queue_;
    delete backend_;
  }

  CPUInfer(const CPUInfer&) = delete;
  CPUInfer& operator=(const CPUInfer&) = delete;
  CPUInfer(CPUInfer&&) = delete;
  CPUInfer& operator=(CPUInfer&&) = delete;

  template <typename Func, typename Obj, typename... Args>
  void enqueue(Func f, Obj* obj, Args... args) {
    task_queue_->enqueue([=]() { std::invoke(f, *obj, args...); });
  }
#if defined(KTRANSFORMERS_USE_XPU)
  // enqueue(), holding owner (of *obj) until the task has run. Released as the task returns or throws: the task
  // queue keeps a finished task until the next one runs.
  template <typename Func, typename Obj, typename... Args>
  void enqueue_owned(std::shared_ptr<void> owner, Func f, Obj* obj, Args... args) {
    task_queue_->enqueue([=, owner = std::move(owner)]() mutable {
      const std::shared_ptr<void> held = std::move(owner);
      std::invoke(f, *obj, args...);
    });
  }

  // The instance a task adapter enqueues on. Every submit of a task, to any instance, and a graph's replays of it
  // share its arguments, so XPU builds never write the instance into them: submit() names it while it runs the
  // task, and a bridged launch carries its own (submit_with_cuda_stream passes it as keep_alive).
  static CPUInfer* submitted_to(void (*fn)(void*), void* /*args*/) {
    if (submitting_ != nullptr) return submitting_;
    if (void* self = kt::xpu::running_keep_alive(fn)) return static_cast<CPUInfer*>(self);
    throw std::runtime_error("kt-kernel: a CPU task ran outside CPUInfer::submit() and submit_with_cuda_stream()");
  }

 private:
  // The instance whose submit() is running a task on this thread.
  inline static thread_local CPUInfer* submitting_ = nullptr;
  struct SubmittingScope {
    CPUInfer* const previous;
    explicit SubmittingScope(CPUInfer* self) : previous(submitting_) { submitting_ = self; }
    ~SubmittingScope() { submitting_ = previous; }
  };

 public:
#endif

  void submit(std::pair<intptr_t, intptr_t> params) {
    void (*func)(void*) = (void (*)(void*))params.first;
    void* args = (void*)params.second;
#if defined(KTRANSFORMERS_USE_XPU)
    SubmittingScope scope(this);  // not written into args, see submitted_to()
#else
    *((CPUInfer**)args) = this;
#endif
    func(args);
  }
#ifndef KTRANSFORMERS_CPU_ONLY
  void submit_with_cuda_stream(intptr_t user_cuda_stream, std::pair<intptr_t, intptr_t> params) {
#if defined(KTRANSFORMERS_USE_CUDA) || defined(KTRANSFORMERS_USE_CUDA_HOST_CALLBACKS) || \
    defined(KTRANSFORMERS_USE_MUSA) || defined(KTRANSFORMERS_USE_ROCM) || defined(KTRANSFORMERS_USE_MACA) || \
    defined(KTRANSFORMERS_USE_ASCEND_NPU)
    void (*func)(void*) = (void (*)(void*))params.first;
    void* args = (void*)params.second;
    *((CPUInfer**)args) = this;
    cudaLaunchHostFunc((cudaStream_t)user_cuda_stream, (cudaHostFn_t)func, args);
#elif defined(KTRANSFORMERS_USE_XPU)
    // user_cuda_stream is a sycl::queue* (torch.xpu.Stream.sycl_queue); see cpu_backend/xpu_stream_bridge.cpp.
    void (*func)(void*) = (void (*)(void*))params.first;
    void* args = (void*)params.second;
    // The task finds this instance through the launch (submitted_to()), not through args. The host function
    // dereferences it, so hold it until then; an instance no shared_ptr owns is passed unowned, as the other builds
    // pass it.
    std::shared_ptr<void> self = weak_from_this().lock();
    if (!self) self = std::shared_ptr<void>(std::shared_ptr<void>(), this);
    kt::xpu::launch_host_func(reinterpret_cast<void*>(user_cuda_stream), func, args, std::move(self));
#endif
  }
#endif

  struct SyncArgs {
    CPUInfer* cpuinfer;
    size_t allow_n_pending;
  };

  static void sync_(void* sync_args) {
    SyncArgs* args = (SyncArgs*)sync_args;
    args->cpuinfer->task_queue_->sync(args->allow_n_pending);
  }

  void sync(size_t allow_n_pending = 0) {
    SyncArgs args{this, allow_n_pending};
    sync_(&args);
  }
#ifndef KTRANSFORMERS_CPU_ONLY
  void sync_with_cuda_stream(intptr_t user_cuda_stream, size_t allow_n_pending = 0) {
#if defined(KTRANSFORMERS_USE_CUDA) || defined(KTRANSFORMERS_USE_CUDA_HOST_CALLBACKS) || \
    defined(KTRANSFORMERS_USE_MUSA) || defined(KTRANSFORMERS_USE_ROCM) || defined(KTRANSFORMERS_USE_MACA) || \
    defined(KTRANSFORMERS_USE_ASCEND_NPU)
    SyncArgs* args = new SyncArgs{this, allow_n_pending};
    cudaLaunchHostFunc((cudaStream_t)user_cuda_stream, (cudaHostFn_t)&sync_, (void*)args);
#elif defined(KTRANSFORMERS_USE_XPU)
    // The drain dereferences this; hold it until then (recorded: as long as the graph).
    kt::xpu::launch_sync(
        reinterpret_cast<void*>(user_cuda_stream), [this, allow_n_pending] { task_queue_->sync(allow_n_pending); },
        weak_from_this().lock());
#endif
  }
#endif
 public:
  WorkerPool* backend_;
  TaskQueue* task_queue_;
};

#endif
