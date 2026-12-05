// kt-kernel XPU mailbox: GPU-initiated hand-off of a hybrid MoE layer's CPU experts (Intel GPUs, SYCL).
//
// The GPU and a CPU proxy thread share a mailbox. All GPU work is ordinary kernels on the caller's in-order queue,
// so the whole exchange records into an XPU graph and needs no host callback, event or copy command:
//
//   dispatch  K1  copy the layer's tokens, top-k expert ids and weights into the mailbox (host USM)
//             K2  publish a sequence number (system-scope release store)
//   ...           the GPU experts run here, while the CPU works
//   combine   K3  poll the CPU's "done" word until it equals the sequence number (bounded), acknowledge
//             K4  add the CPU experts' output from the mailbox to the GPU experts' output
//
// The proxy thread polls the sequence number, runs the layer's CPU experts in place on the mailbox through a C
// entry point of the kt-kernel MoE object (MOE.forward_entry()), and publishes "done".
//
// Where "done" lives (KT_XPU_MAILBOX_DONE):
//   device (default)  GPU memory mapped into the host through a Level Zero IPC handle, as Intel SHMEM maps its
//                     completion array. The CPU writes it through the PCI BAR; K3 polls local memory.
//   host              host USM. Devices that do not declare aspect::usm_atomic_host_allocations (Arc B60 does not)
//                     give no guarantee here: their atomic loads write the value they read back and can lose the
//                     CPU's store, so the proxy re-publishes "done" until the GPU acknowledges it. Diagnostic only.
// Plain loads compile to cached loads, so nothing guarantees that they observe the CPU's write inside a running
// kernel (on Arc B60 they did only in runs where another process used, or may have used, the card). K3 uses
// acquire loads, which also order K4's plain reads of the result.
//
// Keep-warm (KT_XPU_MAILBOX_KEEPWARM_CPUS=c0,c1,...): while the GPU works between two hand-offs, helper threads
// pinned to the listed CPUs read one cache line per 4 KiB page of a private buffer, pausing
// KT_XPU_MAILBOX_KEEPWARM_PAUSE_US (default 1) between 1 MiB strides. On 2x Xeon 6980P the uncore clock otherwise
// falls from 2.2 to about 1.4 GHz while the CPU waits for the GPU, and the next CPU step runs 30-40% slower; in
// SGLang decoding the helpers kept it at 1.9-2.2 GHz. Raising the uncore's minimum frequency does the same.
// Other knobs: KT_XPU_MAILBOX_SPIN_US (proxy polling before it backs off to 100 us sleeps, default 2000),
// KT_XPU_MAILBOX_STATS_FILE (JSON line of counters each time the proxy goes idle), KT_XPU_MAILBOX_ZERO_ANSWER=1
// (answer with zeros without running the experts; timing experiments only).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

#include <immintrin.h>
#include <level_zero/ze_api.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>
#include <thread>
#include <vector>

class KtMbxDispatch64;
class KtMbxDispatch32;
class KtMbxPublish;
class KtMbxWait;
class KtMbxCombine;

namespace {

using SysAtomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                   sycl::access::address_space::global_space>;
constexpr auto kSys = sycl::memory_scope::system;
constexpr size_t kPage = 4096;

// void(moe, &qlen, k, expert_ids, weights, input, output): one CPU MoE forward on the calling thread.
using Handler = void (*)(void*, int*, int, const int64_t*, const float*, const void*, void*);

enum Mode : int { kServe = 0, kEmpty = 1 };  // kEmpty: answer with zeros, no CPU expert work (for breakdowns)

struct Mailbox {
  sycl::context ctx;
  // Control words, each on its own page of host USM.
  uint32_t* submit = nullptr;    // sequence number published by the GPU
  int32_t* req = nullptr;        // [0] layer, [1] number of tokens; written by K1
  uint32_t* done = nullptr;      // sequence number published by the proxy: the address the CPU writes
  uint32_t* done_gpu = nullptr;  // the same word as the GPU addresses it (== done when it lives in host USM)
  bool done_on_device = false;
  uint32_t* ack = nullptr;   // last "done" the GPU's wait kernel observed
  uint32_t* stat = nullptr;  // written by K3: [0] polls of the last wait, [1] total polls, [2] timeouts
  // Payload, host USM.
  int64_t* ids = nullptr;
  float* weights = nullptr;
  uint16_t* x = nullptr;    // bf16 tokens, GPU -> CPU
  uint16_t* out = nullptr;  // bf16 CPU expert output, CPU -> GPU
  uint32_t* dev = nullptr;  // device USM: [0] sequence counter, [1] total polls, [2] timeouts
  int max_tokens = 0, hidden = 0, topk = 0;

  std::mutex mu;  // guards handlers
  std::map<int, std::pair<Handler, void*>> handlers;
  std::thread proxy;
  std::atomic<bool> stop{false};
  std::atomic<int> mode{kServe};
  std::atomic<uint64_t> served{0}, republished{0}, cpu_ns{0}, errors{0}, parks{0};
  std::atomic<uint64_t> gap_ns{0}, gaps{0};  // done -> next request, counted when under 5 ms (same token stream)
  std::string stats_file;                    // KT_XPU_MAILBOX_STATS_FILE: one JSON line each time the proxy goes idle
  std::atomic<int> keepwarm{0};              // 1 while the GPU works between hand-offs (helpers generate traffic)
  std::vector<std::thread> helpers;
  std::atomic<uint64_t> keepwarm_lines{0};
  uint64_t spin_ns = 2'000'000;  // keep polling this long after the last request before parking
};
std::vector<std::unique_ptr<Mailbox>> g_boxes;

inline uint64_t now_ns() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

void proxy_loop(Mailbox* m) {
  (void)pthread_setname_np(pthread_self(), "kt-mbx-proxy");
  uint32_t last = 0;
  bool pending_ack = false;
  uint64_t last_active = now_ns();
  uint32_t idle = 0;
  uint32_t seen_timeouts = 0;
  uint64_t dumped = 0;
  while (!m->stop.load(std::memory_order_relaxed)) {
    const uint32_t s = __atomic_load_n(m->submit, __ATOMIC_ACQUIRE);
    if (s == last) {
      if (pending_ack) {
        // Host placement only: the GPU's polls may have written the old value back over ours.
        if (__atomic_load_n(m->ack, __ATOMIC_ACQUIRE) == last) {
          pending_ack = false;
        } else if (__atomic_load_n(m->done, __ATOMIC_ACQUIRE) != last) {
          __atomic_store_n(m->done, last, __ATOMIC_RELEASE);
          m->republished.fetch_add(1, std::memory_order_relaxed);
        }
      }
      _mm_pause();
      if ((++idle & 0x3FF) == 0 && now_ns() - last_active > m->spin_ns) {
        // Idle: the GPU cannot interrupt us, so keep polling, but from a sleep. The first request after an
        // idle period pays up to this interval plus the wake-up.
        const uint32_t t = __atomic_load_n(&m->stat[2], __ATOMIC_ACQUIRE);
        if (t != seen_timeouts) {
          std::fprintf(stderr,
                       "[kt-xpu-mailbox] the GPU gave up waiting for the CPU experts %u time(s); "
                       "the affected outputs are wrong\n",
                       t - seen_timeouts);
          seen_timeouts = t;
        }
        if (!m->stats_file.empty() && m->served.load(std::memory_order_relaxed) != dumped) {
          dumped = m->served.load(std::memory_order_relaxed);
          if (FILE* f = std::fopen(m->stats_file.c_str(), "a")) {
            std::fprintf(
                f,
                "{\"served\": %llu, \"cpu_ns\": %llu, \"gap_ns\": %llu, \"gaps\": %llu, \"republished\": %llu, "
                "\"total_polls\": %u, \"timeouts\": %u, \"errors\": %llu}\n",
                (unsigned long long)dumped, (unsigned long long)m->cpu_ns.load(), (unsigned long long)m->gap_ns.load(),
                (unsigned long long)m->gaps.load(), (unsigned long long)m->republished.load(), m->stat[1], t,
                (unsigned long long)m->errors.load());
            std::fclose(f);
          }
        }
        m->keepwarm.store(0, std::memory_order_relaxed);
        m->parks.fetch_add(1, std::memory_order_relaxed);
        timespec ts{0, 100'000};
        nanosleep(&ts, nullptr);
      }
      continue;
    }
    idle = 0;
    m->keepwarm.store(0, std::memory_order_relaxed);
    int layer = m->req[0];
    int qlen = m->req[1];
    const uint64_t t0 = now_ns();
    if (t0 - last_active < 5'000'000) {
      m->gap_ns.fetch_add(t0 - last_active, std::memory_order_relaxed);
      m->gaps.fetch_add(1, std::memory_order_relaxed);
    }
    bool ran = false;
    if (qlen > 0 && qlen <= m->max_tokens && m->mode.load(std::memory_order_relaxed) == kServe) {
      std::pair<Handler, void*> h{nullptr, nullptr};
      {
        std::lock_guard<std::mutex> lock(m->mu);
        auto it = m->handlers.find(layer);
        if (it != m->handlers.end()) h = it->second;
      }
      if (h.first != nullptr) {
        try {
          h.first(h.second, &qlen, m->topk, m->ids, m->weights, m->x, m->out);
          ran = true;
        } catch (const std::exception& e) {
          std::fprintf(stderr, "[kt-xpu-mailbox] CPU experts of layer %d failed: %s\n", layer, e.what());
          m->errors.fetch_add(1, std::memory_order_relaxed);
        }
      } else {
        std::fprintf(stderr, "[kt-xpu-mailbox] no CPU experts registered for layer %d\n", layer);
        m->errors.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (!ran && qlen > 0 && qlen <= m->max_tokens) std::memset(m->out, 0, static_cast<size_t>(qlen) * m->hidden * 2);
    const uint64_t t1 = now_ns();
    __atomic_store_n(m->done, s, __ATOMIC_RELEASE);
    if (m->done_on_device) _mm_sfence();  // the BAR mapping is write-combining: push the store out now
    last = s;
    pending_ack = !m->done_on_device;
    last_active = t1;
    if (!m->helpers.empty()) m->keepwarm.store(1, std::memory_order_relaxed);
    m->cpu_ns.fetch_add(t1 - t0, std::memory_order_relaxed);
    m->served.fetch_add(1, std::memory_order_relaxed);
  }
}

void keepwarm_loop(Mailbox* m, int cpu, int pause_us) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
  (void)pthread_setname_np(pthread_self(), "kt-mbx-warm");
  const size_t n = 512ul << 20;
  auto* buf = static_cast<volatile uint8_t*>(std::aligned_alloc(4096, n));
  if (buf == nullptr) return;
  std::memset(const_cast<uint8_t*>(buf), 1, n);  // first touch from this CPU: the buffer lives on its node
  size_t off = 0;
  uint64_t sum = 0, lines = 0;
  while (!m->stop.load(std::memory_order_relaxed)) {
    if (m->keepwarm.load(std::memory_order_relaxed) == 0) {
      for (int i = 0; i < 64; ++i) _mm_pause();
      continue;
    }
    for (int i = 0; i < 256; ++i) {
      sum += buf[off];
      off += 4096;
      if (off >= n) off = 0;
    }
    lines += 256;
    const uint64_t until = now_ns() + static_cast<uint64_t>(pause_us) * 1000;
    while (now_ns() < until && m->keepwarm.load(std::memory_order_relaxed)) _mm_pause();
  }
  m->keepwarm_lines.fetch_add(lines + (sum & 0), std::memory_order_relaxed);
  std::free(const_cast<uint8_t*>(buf));
}

Mailbox& box(int id) { return *g_boxes.at(static_cast<size_t>(id)); }

inline float bf16_to_f32(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }
inline uint16_t f32_to_bf16(float f) {
  uint32_t u = sycl::bit_cast<uint32_t>(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0;  // NaN
  u += 0x7FFFu + ((u >> 16) & 1u);                     // round to nearest even
  return static_cast<uint16_t>(u >> 16);
}

}  // namespace

int create(intptr_t queue_ptr, int max_tokens, int hidden, int topk) {
  auto* q = reinterpret_cast<sycl::queue*>(queue_ptr);
  if (!q->get_device().has(sycl::aspect::usm_host_allocations))
    throw std::runtime_error("kt-xpu-mailbox: the device cannot access host USM");
  // One mailbox (and one proxy thread) per context and shape: every MoE layer of a model shares it.
  for (size_t i = 0; i < g_boxes.size(); ++i) {
    const Mailbox& b = *g_boxes[i];
    if (b.ctx == q->get_context() && b.max_tokens == max_tokens && b.hidden == hidden && b.topk == topk)
      return static_cast<int>(i);
  }
  auto m = std::make_unique<Mailbox>();
  m->ctx = q->get_context();
  m->max_tokens = max_tokens;
  m->hidden = hidden;
  m->topk = topk;
  if (const char* e = std::getenv("KT_XPU_MAILBOX_SPIN_US")) m->spin_ns = std::strtoull(e, nullptr, 10) * 1000ull;
  if (const char* e = std::getenv("KT_XPU_MAILBOX_ZERO_ANSWER")) m->mode.store(std::atoi(e) != 0 ? kEmpty : kServe);
  if (const char* e = std::getenv("KT_XPU_MAILBOX_STATS_FILE")) m->stats_file = e;
  auto host = [&](size_t bytes) {
    const size_t n = (bytes + kPage - 1) / kPage * kPage;
    void* p = sycl::aligned_alloc_host(kPage, n, m->ctx);
    if (p == nullptr) throw std::runtime_error("kt-xpu-mailbox: host USM allocation failed");
    std::memset(p, 0, n);
    return p;
  };
  const size_t t = static_cast<size_t>(max_tokens);
  m->submit = static_cast<uint32_t*>(host(kPage));
  m->req = static_cast<int32_t*>(host(kPage));
  m->done = static_cast<uint32_t*>(host(kPage));
  m->ack = static_cast<uint32_t*>(host(kPage));
  m->stat = static_cast<uint32_t*>(host(kPage));
  m->ids = static_cast<int64_t*>(host(t * topk * sizeof(int64_t)));
  m->weights = static_cast<float*>(host(t * topk * sizeof(float)));
  m->x = static_cast<uint16_t*>(host(t * hidden * 2));
  m->out = static_cast<uint16_t*>(host(t * hidden * 2));
  m->dev = static_cast<uint32_t*>(sycl::aligned_alloc_device(kPage, kPage, q->get_device(), m->ctx));
  if (m->dev == nullptr) throw std::runtime_error("kt-xpu-mailbox: device USM allocation failed");
  q->memset(m->dev, 0, kPage).wait();
  m->done_gpu = m->done;
  const char* where = std::getenv("KT_XPU_MAILBOX_DONE");
  if (where == nullptr || std::string(where) != "host") {
    // "done" in GPU memory, mapped into the host: 2 MiB so the allocation is its own buffer object.
    const size_t len = 2u << 20;
    auto* d = static_cast<uint32_t*>(sycl::aligned_alloc_device(len, len, q->get_device(), m->ctx));
    void* map = MAP_FAILED;
    if (d != nullptr) {
      q->memset(d, 0, len).wait();
      auto zctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(m->ctx);
      ze_ipc_mem_handle_t h{};
      if (zeMemGetIpcHandle(zctx, d, &h) == ZE_RESULT_SUCCESS) {
        int fd;
        std::memcpy(&fd, &h, sizeof(fd));
        map = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        zeMemPutIpcHandle(zctx, h);
      }
    }
    if (map != MAP_FAILED) {
      m->done = static_cast<uint32_t*>(map);
      m->done_gpu = d;
      m->done_on_device = true;
    } else {
      std::fprintf(stderr, "[kt-xpu-mailbox] cannot map device memory into the host; keeping \"done\" in host USM\n");
      if (d != nullptr) sycl::free(d, m->ctx);
    }
  }
  m->proxy = std::thread(proxy_loop, m.get());
  if (const char* e = std::getenv("KT_XPU_MAILBOX_KEEPWARM_CPUS")) {
    int pause_us = 1;
    if (const char* p = std::getenv("KT_XPU_MAILBOX_KEEPWARM_PAUSE_US")) pause_us = std::atoi(p);
    std::string list(e);
    size_t pos = 0;
    while (pos < list.size()) {
      size_t comma = list.find(',', pos);
      const std::string tok = list.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      if (!tok.empty()) m->helpers.emplace_back(keepwarm_loop, m.get(), std::atoi(tok.c_str()), pause_us);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }
  g_boxes.push_back(std::move(m));
  return static_cast<int>(g_boxes.size()) - 1;
}

void register_layer(int id, int layer, intptr_t fn, intptr_t obj) {
  Mailbox& m = box(id);
  std::lock_guard<std::mutex> lock(m.mu);
  m.handlers[layer] = {reinterpret_cast<Handler>(fn), reinterpret_cast<void*>(obj)};
}

// Tokens x_dev [n, hidden] bf16, ids_dev [n, topk] int64 or int32, weights_dev [n, topk] float32: device USM.
void dispatch(intptr_t queue_ptr, int id, int layer, uintptr_t x_dev, uintptr_t ids_dev, int ids_bits,
              uintptr_t weights_dev, int n_tokens) {
  auto* q = reinterpret_cast<sycl::queue*>(queue_ptr);
  Mailbox& m = box(id);
  if (n_tokens <= 0 || n_tokens > m.max_tokens) throw std::runtime_error("kt-xpu-mailbox: token count out of range");
  if (ids_bits != 64 && ids_bits != 32) throw std::runtime_error("kt-xpu-mailbox: expert ids must be int32 or int64");
  const size_t nx = static_cast<size_t>(n_tokens) * m.hidden;
  const size_t nk = static_cast<size_t>(n_tokens) * m.topk;
  const auto* dx = reinterpret_cast<const uint16_t*>(x_dev);
  const auto* dw = reinterpret_cast<const float*>(weights_dev);
  uint16_t* hx = m.x;
  int64_t* hids = m.ids;
  float* hw = m.weights;
  int32_t* req = m.req;
  if (ids_bits == 64) {
    const auto* dids = reinterpret_cast<const int64_t*>(ids_dev);
    q->parallel_for<KtMbxDispatch64>(sycl::range<1>(nx), [=](sycl::id<1> idx) {
      const size_t i = idx[0];
      hx[i] = dx[i];
      if (i < nk) {
        hids[i] = dids[i];
        hw[i] = dw[i];
      }
      if (i == 0) {
        req[0] = layer;
        req[1] = n_tokens;
      }
    });
  } else {
    const auto* dids = reinterpret_cast<const int32_t*>(ids_dev);
    q->parallel_for<KtMbxDispatch32>(sycl::range<1>(nx), [=](sycl::id<1> idx) {
      const size_t i = idx[0];
      hx[i] = dx[i];
      if (i < nk) {
        hids[i] = static_cast<int64_t>(dids[i]);
        hw[i] = dw[i];
      }
      if (i == 0) {
        req[0] = layer;
        req[1] = n_tokens;
      }
    });
  }
  uint32_t* submit = m.submit;
  uint32_t* dev = m.dev;
  q->single_task<KtMbxPublish>([=] {
    const uint32_t s = dev[0] + 1;
    dev[0] = s;
    SysAtomic a(submit[0]);
    a.store(s, sycl::memory_order::release, kSys);
  });
}

// y_dev [n, hidden] bf16 on the device: y += CPU expert output. max_polls bounds the wait (about 0.25 us per poll
// with "done" in device memory, 1.5 us in host USM).
void combine(intptr_t queue_ptr, int id, uintptr_t y_dev, int n_tokens, int64_t max_polls) {
  auto* q = reinterpret_cast<sycl::queue*>(queue_ptr);
  Mailbox& m = box(id);
  if (n_tokens <= 0 || n_tokens > m.max_tokens) throw std::runtime_error("kt-xpu-mailbox: token count out of range");
  uint32_t* done = m.done_gpu;
  uint32_t* ack = m.ack;
  uint32_t* stat = m.stat;
  uint32_t* dev = m.dev;
  const uint32_t cap = static_cast<uint32_t>(max_polls);
  q->single_task<KtMbxWait>([=] {
    const uint32_t target = dev[0];
    uint32_t polls = 0;
    bool ok = false;
    SysAtomic d(done[0]);
    for (; polls < cap; ++polls) {
      if (d.load(sycl::memory_order::acquire, kSys) == target) {
        ok = true;
        break;
      }
    }
    SysAtomic a(ack[0]);
    a.store(target, sycl::memory_order::release, kSys);
    dev[1] += polls;
    stat[0] = polls;
    stat[1] = dev[1];
    if (!ok) {
      dev[2] += 1;
      SysAtomic t(stat[2]);
      t.store(dev[2], sycl::memory_order::release, kSys);
    }
  });
  const size_t nx = static_cast<size_t>(n_tokens) * m.hidden;
  auto* dy = reinterpret_cast<uint16_t*>(y_dev);
  const uint16_t* hout = m.out;
  q->parallel_for<KtMbxCombine>(sycl::range<1>(nx), [=](sycl::id<1> idx) {
    const size_t i = idx[0];
    dy[i] = f32_to_bf16(bf16_to_f32(dy[i]) + bf16_to_f32(hout[i]));
  });
}

void set_mode(int id, int mode) { box(id).mode.store(mode); }

std::map<std::string, int64_t> stats(int id) {
  Mailbox& m = box(id);
  return {{"served", static_cast<int64_t>(m.served.load())},
          {"republished", static_cast<int64_t>(m.republished.load())},
          {"cpu_ns", static_cast<int64_t>(m.cpu_ns.load())},
          {"errors", static_cast<int64_t>(m.errors.load())},
          {"parks", static_cast<int64_t>(m.parks.load())},
          {"gap_ns", static_cast<int64_t>(m.gap_ns.load())},
          {"gaps", static_cast<int64_t>(m.gaps.load())},
          {"last_polls", static_cast<int64_t>(m.stat[0])},
          {"total_polls", static_cast<int64_t>(m.stat[1])},
          {"timeouts", static_cast<int64_t>(__atomic_load_n(&m.stat[2], __ATOMIC_ACQUIRE))},
          {"submit", static_cast<int64_t>(__atomic_load_n(m.submit, __ATOMIC_ACQUIRE))},
          {"done", static_cast<int64_t>(__atomic_load_n(m.done, __ATOMIC_ACQUIRE))},
          {"done_on_device", m.done_on_device ? 1 : 0},
          {"keepwarm_helpers", static_cast<int64_t>(m.helpers.size())},
          {"max_tokens", m.max_tokens}};
}

void shutdown() {
  for (auto& m : g_boxes) {
    m->stop.store(true);
    m->keepwarm.store(0);
    if (m->proxy.joinable()) m->proxy.join();
    for (auto& h : m->helpers)
      if (h.joinable()) h.join();
  }
}

PYBIND11_MODULE(kt_xpu_mailbox, m) {
  m.doc() = "GPU-initiated CPU expert hand-off for hybrid MoE on Intel XPU (see xpu_mailbox/kt_xpu_mailbox.cpp)";
  m.def("create", &create,
        "Mailbox on the queue's context for up to max_tokens tokens (the existing one if the context and shape match); "
        "starts the CPU proxy thread.");
  m.def("register_layer", &register_layer, "CPU expert entry point (function pointer, object pointer) of a layer.");
  m.def("dispatch", &dispatch);
  m.def("combine", &combine);
  m.def("set_mode", &set_mode, "0: run the CPU experts, 1: answer with zeros.");
  m.def("stats", &stats);
  m.def("shutdown", &shutdown, py::call_guard<py::gil_scoped_release>(),
        "Stop and join every proxy and keep-warm thread; idempotent. Registered with atexit.");
  // Joinable std::threads must not reach static destruction: join them before the interpreter exits.
  py::module_::import("atexit").attr("register")(py::cpp_function([] {
    py::gil_scoped_release nogil;
    shutdown();
  }));
}
