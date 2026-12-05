/**
 * @Description :
 * @Author    : chenht2022
 * @Date     : 2024-07-17 12:25:51
 * @Version   : 1.0.0
 * @LastEditors : chenht2022
 * @LastEditTime : 2024-10-09 11:08:10
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#include "task_queue.h"

#include <pthread.h>
#include <sched.h>

#include <chrono>
#include <iostream>
#include <thread>

#include "spin_wait.h"

TaskQueue::TaskQueue() : done(false), pending(0) {
  Node* dummy = new Node();
  head.store(dummy, std::memory_order_relaxed);
  tail.store(dummy, std::memory_order_relaxed);
  workerThread = std::thread(&TaskQueue::worker, this);
}

TaskQueue::~TaskQueue() {
  {
    std::lock_guard<std::mutex> lock(mtx);
    done.store(true, std::memory_order_release);
  }
  cv.notify_all();
  if (workerThread.joinable()) workerThread.join();

  Node* node = head.load(std::memory_order_relaxed);
  while (node) {
    Node* next = node->next.load(std::memory_order_relaxed);
    delete node;
    node = next;
  }
}

void TaskQueue::enqueue(std::function<void()> task) {
  pending.fetch_add(1, std::memory_order_acq_rel);
  Node* node = new Node(task);
  Node* prev = tail.exchange(node, std::memory_order_acq_rel);
  prev->next.store(node, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(mtx);
  }
  cv.notify_one();
}

void TaskQueue::sync(size_t allow_n_pending) {
  std::exception_ptr task_exception;
  auto drained = [&] {
    return pending.load(std::memory_order_acquire) <= allow_n_pending || done.load(std::memory_order_acquire);
  };
  // Poll first (KT_HANDOFF_SPIN_US, see spin_wait.h): the caller is usually the stream-bridge thread
  // waiting a few hundred microseconds for one layer's experts, and parking it costs a deep-idle exit.
  kt::spin_until(drained, kt::handoff_spin_ns());
  {
    std::unique_lock<std::mutex> lock(mtx);
    cv.wait(lock, drained);
    task_exception = first_exception;
    first_exception = nullptr;
  }
  if (task_exception) std::rethrow_exception(task_exception);
}

void TaskQueue::worker() {
  Node* curr = head.load(std::memory_order_relaxed);
  while (!done.load(std::memory_order_acquire)) {
    Node* next = curr->next.load(std::memory_order_acquire);
    if (next) {
      std::exception_ptr task_exception;
      if (next->task) {
        try {
          next->task();
        } catch (...) {
          task_exception = std::current_exception();
        }
      }
      delete curr;
      curr = next;
      head.store(curr, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lock(mtx);
        if (task_exception && !first_exception) {
          first_exception = task_exception;
        }
        pending.fetch_sub(1, std::memory_order_acq_rel);
      }
      cv.notify_all();
    } else {
      auto has_work = [&] {
        return curr->next.load(std::memory_order_acquire) != nullptr || done.load(std::memory_order_acquire);
      };
      // Poll for the next task before parking (KT_HANDOFF_SPIN_US, see spin_wait.h): during decode
      // the next layer's task arrives within a few hundred microseconds.
      if (kt::spin_until(has_work, kt::handoff_spin_ns())) continue;
      std::unique_lock<std::mutex> lock(mtx);
      cv.wait(lock, has_work);
    }
  }
}
