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
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <dlfcn.h>
#include <functional>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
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
#endif

#include "./vendors/vendor.h"
#include "llama.cpp/ggml-impl.h"
#include "task_queue.h"
#include "worker_pool.h"

class CPUInfer {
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
    doorbell_stop_.store(true, std::memory_order_release);
    if (doorbell_thread_.joinable()) {
      doorbell_thread_.join();
    }
    printf("CPUInfer[0x%lx]: Goodbye\n", (intptr_t)this);
    delete backend_;
    delete task_queue_;
  }

  CPUInfer(const CPUInfer&) = delete;
  CPUInfer& operator=(const CPUInfer&) = delete;
  CPUInfer(CPUInfer&&) = delete;
  CPUInfer& operator=(CPUInfer&&) = delete;

  template <typename Func, typename Obj, typename... Args>
  void enqueue(Func f, Obj* obj, Args... args) {
    task_queue_->enqueue([=]() { std::invoke(f, *obj, args...); });
  }

  void submit(std::pair<intptr_t, intptr_t> params) {
    void (*func)(void*) = (void (*)(void*))params.first;
    void* args = (void*)params.second;
    *((CPUInfer**)args) = this;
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
    if (ensure_doorbell_()) {
      uint32_t slot_id = register_doorbell_slot_(func, args);
      if (doorbell_launch_submit_(doorbell_dev_mb_, slot_id, (void*)user_cuda_stream) == 0) {
        return;
      }
    }
    cudaLaunchHostFunc((cudaStream_t)user_cuda_stream, (cudaHostFn_t)func, args);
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
    if (allow_n_pending == 0 && doorbell_ready_.load(std::memory_order_acquire)) {
      if (doorbell_launch_sync_(doorbell_dev_mb_, (void*)user_cuda_stream) == 0) {
        return;
      }
    }
    SyncArgs* args = new SyncArgs{this, allow_n_pending};
    cudaLaunchHostFunc((cudaStream_t)user_cuda_stream, (cudaHostFn_t)&sync_, (void*)args);
#endif
  }
#endif
#ifndef KTRANSFORMERS_CPU_ONLY
  bool submit_fused_with_cuda_stream(intptr_t user_cuda_stream, std::pair<intptr_t, intptr_t> params,
                                     intptr_t x_gpu, intptr_t x_cpu,
                                     intptr_t w_gpu, intptr_t w_cpu,
                                     intptr_t ids_gpu, intptr_t ids_cpu,
                                     int H, int top_k, int ids_is_i64) {
#if defined(KTRANSFORMERS_USE_CUDA) || defined(KTRANSFORMERS_USE_CUDA_HOST_CALLBACKS)
    void (*func)(void*) = (void (*)(void*))params.first;
    void* args = (void*)params.second;
    *((CPUInfer**)args) = this;
    if (ensure_doorbell_() && doorbell_launch_fused_submit_ != nullptr) {
      uint32_t slot_id = register_doorbell_slot_(func, args);
      if (doorbell_launch_fused_submit_(doorbell_dev_mb_, slot_id,
                                        (const void*)x_gpu, (void*)x_cpu,
                                        (const void*)w_gpu, (void*)w_cpu,
                                        (const void*)ids_gpu, (void*)ids_cpu,
                                        H, top_k, ids_is_i64, (void*)user_cuda_stream) == 0) {
        return true;
      }
    }
#endif
    return false;
  }

  bool sync_fused_with_cuda_stream(intptr_t user_cuda_stream, intptr_t out_cpu, intptr_t out_gpu, int H) {
#if defined(KTRANSFORMERS_USE_CUDA) || defined(KTRANSFORMERS_USE_CUDA_HOST_CALLBACKS)
    if (doorbell_ready_.load(std::memory_order_acquire) && doorbell_launch_fused_sync_ != nullptr) {
      if (doorbell_launch_fused_sync_(doorbell_dev_mb_, (const void*)out_cpu, (void*)out_gpu, H,
                                      (void*)user_cuda_stream) == 0) {
        return true;
      }
    }
#endif
    return false;
  }
#endif

 private:
  struct DoorbellMailbox {
    volatile uint64_t submit_cmd;
    uint64_t pad1[7];
    volatile uint64_t done_seq;
    uint64_t pad2[7];
    uint64_t gpu_seq;
    uint64_t pad3[7];
  };
  struct DoorbellSlot {
    void (*func)(void*) = nullptr;
    void* args = nullptr;
  };
  static constexpr uint32_t kMaxDoorbellSlots = 65536;

  using DoorbellAllocFn = void* (*)(void**);
  using DoorbellSubmitFn = int (*)(void*, uint32_t, void*);
  using DoorbellSyncFn = int (*)(void*, void*);
  using DoorbellFusedSubmitFn = int (*)(void*, uint32_t, const void*, void*, const void*, void*, const void*, void*, int, int, int, void*);
  using DoorbellFusedSyncFn = int (*)(void*, const void*, void*, int, void*);

  bool ensure_doorbell_() {
    if (doorbell_init_done_.load(std::memory_order_acquire)) {
      return doorbell_ready_.load(std::memory_order_acquire);
    }
    std::lock_guard<std::mutex> lk(doorbell_mu_);
    if (doorbell_init_done_.load(std::memory_order_relaxed)) {
      return doorbell_ready_.load(std::memory_order_relaxed);
    }
    const char* env = std::getenv("KT_CUDA_DOORBELL");
    if (env != nullptr && env[0] == '0') {
      doorbell_init_done_.store(true, std::memory_order_release);
      return false;
    }
    const char* so_path = std::getenv("KT_CUDA_DOORBELL_SO");
    if (so_path == nullptr || so_path[0] == '\0') {
      doorbell_init_done_.store(true, std::memory_order_release);
      return false;
    }
    void* handle = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      doorbell_init_done_.store(true, std::memory_order_release);
      return false;
    }
    auto alloc_fn = (DoorbellAllocFn)dlsym(handle, "doorbell_alloc");
    doorbell_launch_submit_ = (DoorbellSubmitFn)dlsym(handle, "doorbell_launch_submit");
    doorbell_launch_sync_ = (DoorbellSyncFn)dlsym(handle, "doorbell_launch_sync");
    doorbell_launch_fused_submit_ = (DoorbellFusedSubmitFn)dlsym(handle, "doorbell_launch_fused_submit_bf16");
    doorbell_launch_fused_sync_ = (DoorbellFusedSyncFn)dlsym(handle, "doorbell_launch_fused_sync_bf16");
    if (!alloc_fn || !doorbell_launch_submit_ || !doorbell_launch_sync_) {
      doorbell_init_done_.store(true, std::memory_order_release);
      return false;
    }
    void* dev_ptr = nullptr;
    void* host_ptr = alloc_fn(&dev_ptr);
    if (!host_ptr || !dev_ptr) {
      doorbell_init_done_.store(true, std::memory_order_release);
      return false;
    }
    doorbell_host_mb_ = (DoorbellMailbox*)host_ptr;
    doorbell_dev_mb_ = dev_ptr;
    doorbell_slots_.resize(kMaxDoorbellSlots);
    doorbell_stop_.store(false, std::memory_order_relaxed);
    doorbell_thread_ = std::thread([this]() { this->doorbell_poll_loop_(); });
    doorbell_ready_.store(true, std::memory_order_release);
    doorbell_init_done_.store(true, std::memory_order_release);
    fprintf(stderr, "[kt-doorbell] zero-interrupt GPU<->CPU doorbell ACTIVE (CPUInfer=0x%lx)\n", (intptr_t)this);
    fflush(stderr);
    return true;
  }

  uint32_t register_doorbell_slot_(void (*func)(void*), void* args) {
    std::lock_guard<std::mutex> lk(doorbell_mu_);
    // Reuse existing slot if already registered (e.g. repeated eager/capture calls)
    for (uint32_t i = 0; i < doorbell_slot_count_; ++i) {
      if (doorbell_slots_[i].func == func && doorbell_slots_[i].args == args) {
        return i;
      }
    }
    uint32_t id = doorbell_slot_count_ % kMaxDoorbellSlots;
    doorbell_slots_[id] = DoorbellSlot{func, args};
    if (doorbell_slot_count_ < kMaxDoorbellSlots) {
      doorbell_slot_count_++;
    } else {
      doorbell_slot_count_ = (doorbell_slot_count_ + 1);
    }
    return id;
  }

  void doorbell_poll_loop_() {
    uint64_t last_seq = 0;
    uint32_t idle_spins = 0;
    while (!doorbell_stop_.load(std::memory_order_relaxed)) {
      uint64_t cmd = __atomic_load_n(&doorbell_host_mb_->submit_cmd, __ATOMIC_ACQUIRE);
      uint64_t seq = cmd >> 20;
      if (seq > last_seq) {
        uint32_t slot_id = (uint32_t)(cmd & 0xFFFFFu);
        DoorbellSlot s = doorbell_slots_[slot_id];
        if (s.func) {
          s.func(s.args);
          task_queue_->sync(0);
        }
        __atomic_store_n(&doorbell_host_mb_->done_seq, seq, __ATOMIC_RELEASE);
        last_seq = seq;
        idle_spins = 0;
      } else {
        if (idle_spins < 400000) {
          ++idle_spins;
#if defined(__x86_64__) || defined(_M_X64)
          _mm_pause();
#endif
        } else {
          std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
      }
    }
  }

  std::mutex doorbell_mu_;
  std::atomic<bool> doorbell_init_done_{false};
  std::atomic<bool> doorbell_ready_{false};
  std::atomic<bool> doorbell_stop_{false};
  DoorbellMailbox* doorbell_host_mb_ = nullptr;
  void* doorbell_dev_mb_ = nullptr;
  DoorbellSubmitFn doorbell_launch_submit_ = nullptr;
  DoorbellSyncFn doorbell_launch_sync_ = nullptr;
  DoorbellFusedSubmitFn doorbell_launch_fused_submit_ = nullptr;
  DoorbellFusedSyncFn doorbell_launch_fused_sync_ = nullptr;
  std::vector<DoorbellSlot> doorbell_slots_;
  uint32_t doorbell_slot_count_ = 0;
  std::thread doorbell_thread_;

 public:
  WorkerPool* backend_;
  TaskQueue* task_queue_;
};

#endif
