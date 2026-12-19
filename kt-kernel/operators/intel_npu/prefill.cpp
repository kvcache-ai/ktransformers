// SPDX-License-Identifier: Apache-2.0
#include "prefill.hpp"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <openvino/openvino.hpp>
#include <openvino/opsets/opset13.hpp>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "../avx2/avx2_bf16_utils.hpp"
#include "../common.hpp"
#include "planner.hpp"
#include "trace.hpp"
#include "xmx_vnni.hpp"

namespace kt::intel_npu {
namespace {
using namespace planner;
using Weights = std::array<ov::Tensor, 6>;

bool matching_placement(const uint8_t* gpu_mask) {
  if (!gpu_mask) return false;
  for (int id = 0; id < num_experts; ++id)
    if (static_cast<bool>(gpu_mask[id]) != (id < gpu_experts)) return false;
  return true;
}

struct Memory {
  long available = -1, swap_total = -1, swap_free = -1;
};
Memory memory_status() {
  Memory memory;
  std::ifstream meminfo("/proc/meminfo");
  for (std::string line; std::getline(meminfo, line);) {
    if (line.starts_with("MemAvailable:")) memory.available = std::stol(line.substr(13));
    if (line.starts_with("SwapTotal:")) memory.swap_total = std::stol(line.substr(10));
    if (line.starts_with("SwapFree:")) memory.swap_free = std::stol(line.substr(9));
    if (memory.available >= 0 && memory.swap_total >= 0 && memory.swap_free >= 0) break;
  }
  return memory;
}
bool headroom(const Memory& current, const Memory& startup, long min_available_mib) {
  constexpr long mib = 1024;
  return current.available >= min_available_mib * mib && current.swap_total >= 0 && current.swap_free >= 0 &&
         (current.swap_total == 0 ||
          (current.swap_free >= 2304 * mib && startup.swap_free - current.swap_free <= 1000 * mib));
}

ov::Shape activation_shape(int capacity) { return {1, static_cast<size_t>(capacity), hidden}; }

std::shared_ptr<ov::Model> make_graph(int capacity) {
  namespace op = ov::opset13;
  using ov::element::f16;
  auto input = std::make_shared<op::Parameter>(f16, activation_shape(capacity));
  input->set_friendly_name("expert_tokens");
  ov::ParameterVector params{input};
  auto linear = [&](ov::Output<ov::Node> x, size_t k, size_t n, const std::string& name) {
    const size_t groups = k / group_size;
    auto codes = std::make_shared<op::Parameter>(ov::element::u4, ov::Shape{1, n, groups, group_size});
    auto scale = std::make_shared<op::Parameter>(f16, ov::Shape{1, n, groups, 1});
    codes->set_friendly_name(name + "_gptq4");
    scale->set_friendly_name(name + "_scale");
    params.insert(params.end(), {codes, scale});
    auto offset = std::make_shared<op::Subtract>(std::make_shared<op::Convert>(codes, f16),
                                                 op::Constant::create(f16, ov::Shape{}, {8.f}));
    auto matrix = std::make_shared<op::Reshape>(
        std::make_shared<op::Multiply>(offset, scale),
        op::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<size_t>{1, n, k}), false);
    return std::make_shared<op::MatMul>(x, matrix, false, true);
  };
  auto gate = linear(input, hidden, intermediate, "gate");
  auto up = linear(input, hidden, intermediate, "up");
  auto activated = std::make_shared<op::Swish>(gate, op::Constant::create(f16, ov::Shape{}, {1.f}));
  auto down = linear(std::make_shared<op::Multiply>(activated, up), intermediate, hidden, "down");
  return std::make_shared<ov::Model>(ov::OutputVector{down}, params, "expert_runtime_int4_weights");
}

struct Slot {
  ov::InferRequest request;
  ov::Tensor input, output;
  uint16_t* input_data;
  const uint16_t* output_data;
  Weights inputs;
};

// The packed backend already transposed the INT4 words and group scales.
// Both projection directions have hidden * intermediate elements.
void stage(const PackedExpert& src, Weights& dst) {
  constexpr size_t elements = hidden * intermediate;
  static_assert(elements % (8 * group_size) == 0);
  for (size_t p = 0; p < src.size(); ++p) {
    if (src[p].blocked) {
      const int k = p == 2 ? intermediate : hidden;
      const int n = p == 2 ? hidden : intermediate;
      const auto* words = static_cast<const uint32_t*>(src[p].codes);
      auto* codes = static_cast<uint32_t*>(dst[2 * p].data());
      auto* scales = static_cast<uint16_t*>(dst[2 * p + 1].data());
      for (int nb = 0; nb < n; nb += 16) {
        for (int lane = 0; lane < 16; ++lane) {
          for (int j = 0; j < k / 8; ++j) codes[(nb + lane) * (k / 8) + j] = words[nb * (k / 8) + j * 16 + lane];
          for (int j = 0; j < k / group_size; ++j)
            scales[(nb + lane) * (k / group_size) + j] =
                _cvtss_sh(src[p].scales[nb * (k / group_size) + j * 16 + lane], 0);
        }
      }
      continue;
    }
    std::memcpy(dst[2 * p].data(), src[p].codes, elements / 2);
    auto* scales = static_cast<uint16_t*>(dst[2 * p + 1].data());
    for (size_t i = 0; i < elements / group_size; i += 8) {
      auto f32 = _mm256_loadu_ps(src[p].scales + i);
      _mm_storeu_si128(reinterpret_cast<__m128i*>(scales + i), _mm256_cvtps_ph(f32, 0));
    }
  }
}

struct Job {
  const PackedExpert* packed;
  Slot* slot;
  uint16_t* npu_input;
  const uint16_t* npu_output;
  uint16_t* cpu_output;
  int capacity;
  int count;
  std::array<int, rows> tokens;
  std::array<float, rows> scores;
};

void gather(const Job& job, const uint16_t* input) {
  auto* dst = job.npu_input;
  for (int r = 0; r < job.count; ++r, dst += hidden) {
    auto* src = reinterpret_cast<const ggml_bf16_t*>(input + job.tokens[r] * hidden);
    for (int k = 0; k < hidden; k += 8)
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k), _mm256_cvtps_ph(avx2::load_bf16_to_fp32(src + k), 0));
  }
  std::memset(dst, 0, (job.capacity - job.count) * hidden * sizeof(*dst));
}

// Each output slot has distinct storage until the parallel merge completes.
// Accumulate the NPU routes in plan order, then round to BF16 only once.
struct Routes {
  struct Route {
    const uint16_t* src;
    float score;
  };
  std::array<Route, topk> paths;
  int count;
};

bool merge(const Routes* routes, const float* local, uint16_t* output, int first, int last) {
  // Test FP16 exponents while loading the NPU outputs. A bad route
  // must trigger a complete local retry before the caller consumes output.
  const auto f16_exponent = _mm_set1_epi16(0x7c00);
  auto invalid = _mm_setzero_si128();
  auto load = [&](const uint16_t* src) {
    auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    invalid = _mm_or_si128(invalid, _mm_cmpeq_epi16(_mm_and_si128(bits, f16_exponent), f16_exponent));
    return _mm256_cvtph_ps(bits);
  };
  for (int t = first; t < last; ++t) {
    const auto* base = local + t * hidden;
    auto* dst = reinterpret_cast<ggml_bf16_t*>(output + t * hidden);
    const auto& route = routes[t].paths;
    const int count = routes[t].count;
    if (!count) {
      for (int k = 0; k < hidden; k += 8) avx2::store_fp32_to_bf16(dst + k, _mm256_loadu_ps(base + k));
    } else if (count == 1) {
      const __m256 score = _mm256_set1_ps(route[0].score);
      for (int k = 0; k < hidden; k += 8) {
        auto x = load(route[0].src + k);
        avx2::store_fp32_to_bf16(dst + k, _mm256_add_ps(_mm256_mul_ps(score, x), _mm256_loadu_ps(base + k)));
      }
    } else {
      __m256 scores[topk];
      for (int i = 0; i < count; ++i) scores[i] = _mm256_set1_ps(route[i].score);
      for (int k = 0; k < hidden; k += 8) {
        auto sum = _mm256_setzero_ps();
        for (int i = 0; i < count; ++i) {
          auto x = load(route[i].src + k);
          sum = _mm256_fmadd_ps(scores[i], x, sum);
        }
        avx2::store_fp32_to_bf16(dst + k, _mm256_add_ps(sum, _mm256_loadu_ps(base + k)));
      }
    }
  }
  return _mm_movemask_epi8(invalid) == 0;
}

constexpr int depth = 2;

void infer(std::span<Job> jobs, const uint16_t* input) {
  int completed = 0;
  int started = 0;
  try {
    for (auto& job : jobs) {
      if (started - completed == depth) {
        jobs[completed].slot->request.wait();
        ++completed;
      }
      gather(job, input);
      stage(*job.packed, job.slot->inputs);
      ++started;  // Drain this slot too if submission reports an error.
      job.slot->request.start_async();
    }
    while (completed < started) {
      jobs[completed].slot->request.wait();
      ++completed;
    }
  } catch (...) {
    while (completed < started) {
      try {
        jobs[completed].slot->request.wait();
      } catch (...) {
      }
      ++completed;
    }
    throw;
  }
}

// One worker and one scratch area for the entire model. A lease covers
// admission, in-flight inference, and the parallel output merge.
class Pool {
 public:
  explicit Pool(Profile profile)
      : slot_counts_(profile == Profile::Vnni ? vnni_slots : xmx_slots),
        lazy_(profile == Profile::Xmx),
        worker_([this] { work(); }) {}
  ~Pool() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    cv_.notify_one();
    worker_.join();
  }

  std::mutex lease;
  std::array<int64_t, rows * topk> local_ids;
  std::array<Job, max_jobs> jobs;
  std::optional<ov::Core> core;
  ov::RemoteContext context;
  std::array<Routes, rows> routes;
  std::array<std::vector<Slot>, capacities.size()> shapes;
  bool disabled = false;
  using Cpu = XmxVnni<Job>;
  static_assert(Cpu::max_jobs + max_xmx_jobs <= max_jobs);
  std::unique_ptr<Cpu> cpu;
  bool cpu_checked = false;

  // This pool spans all layers. The diagnostic lock is independent of the
  // nonblocking inference lease (even a busy pool can report skipped work).
  const bool tracing = [] {
    const char* flag = std::getenv("KT_INTEL_NPU_TRACE");
    return flag && std::string_view(flag) == "1";
  }();
  std::mutex trace_mutex;
  ChunkTrace trace;

  bool cpu_available() {
    if (!cpu_checked) {
      cpu_checked = true;
      const auto* flag = std::getenv("KT_SYCL_XMX_VNNI_PREFILL");
      if (flag && std::string_view(flag) == "1") {
        try {
          cpu = std::make_unique<Cpu>();
          std::fprintf(stderr, "[KT Intel NPU] XMX + NPU + VNNI workers ready\n");
        } catch (const std::exception& e) {
          std::fprintf(stderr, "[KT Intel NPU] using XMX + NPU without VNNI: %s\n", e.what());
        }
      }
    }
    return cpu != nullptr;
  }

  // The pool lease keeps the job array and borrowed views alive until
  // all workers finish. Append CPU experts after NPU slot assignment.
  int select_cpu(const Histogram& histogram, const std::vector<PackedExpert>& packed,
                 std::array<Job*, num_experts>& mapping, int first, int tokens) {
    const int max_rows = tokens == rows ? Cpu::max_rows : 48;
    std::array<int, num_experts> choices{};
    int count = 0;
    for (int e = gpu_experts; e < num_experts; ++e)
      if (!mapping[e] && histogram[e] > 0 && histogram[e] <= max_rows) choices[count++] = e;
    // Prefer useful work and avoid wasting partially occupied XMX down tiles.
    auto rank = [&](int e) {
      int r = histogram[e];
      return r + ((16 - r % 16) % 16) * 2;
    };
    std::sort(choices.begin(), choices.begin() + count, [&](int a, int b) { return rank(a) > rank(b); });
    // Keep the budget in the calibrated 8-row units even though the
    // microkernel now uses 4-row tiles. Charge two units for setup.
    int remaining_tiles = tokens == rows ? 310 : 240;
    int selected = 0;
    for (int i = 0; i < count && selected < Cpu::max_jobs; ++i) {
      const int cost = (histogram[choices[i]] + 7) / 8 + 2;
      if (cost > remaining_tiles) continue;
      remaining_tiles -= cost;
      choices[selected++] = choices[i];
    }
    count = selected;
    // Launch the longest jobs first to limit the CPU tail.
    std::sort(choices.begin(), choices.begin() + count, [&](int a, int b) { return histogram[a] > histogram[b]; });
    for (int i = 0; i < count; ++i) {
      int e = choices[i];
      auto& job = jobs[first + i];
      job.packed = &packed[e];
      job.cpu_output = cpu->output(i);
      job.npu_output = job.cpu_output;
      job.count = 0;
      mapping[e] = &job;
    }
    return count;
  }

  // Called under the lease. XMX must not count the transient checkpoint
  // loading peak as swap growth during steady-state inference.
  void initialize() {
    if (context) return;
    if (lazy_) startup_ = memory_status();
    if (!headroom(startup_, startup_, 5120)) throw std::runtime_error("insufficient memory for NPU setup");
    core.emplace();
    context = core->get_default_context("NPU");
  }

  bool memory_ok() const { return headroom(memory_status(), startup_, 5120); }

  bool can_submit() {
    auto now = Clock::now();
    if (now >= next_memory_check_) {
      memory_ = memory_status();
      next_memory_check_ = now + std::chrono::seconds(1);
    }
    // VNNI uses preallocated CPU scratch and warmed NPU requests here.
    // Keep the stricter threshold when compiling/allocating the pool.
    return !disabled && headroom(memory_, startup_, 4096);
  }

  void prepare() {
    if (!shapes.front().empty()) return;
    for (size_t shape = 0; shape < capacities.size(); ++shape) {
      if (!memory_ok()) throw std::runtime_error("insufficient memory for NPU request pool");
      auto model = core->compile_model(make_graph(capacities[shape]), "NPU",
                                       {{"NPU_COMPILER_TYPE", "DRIVER"}, {"COMPILATION_NUM_THREADS", 2}});
      auto& pool = shapes[shape];
      pool.reserve(slot_counts_[shape]);
      for (int i = 0; i < slot_counts_[shape]; ++i) {
        auto request = model.create_infer_request();
        auto input = request.get_input_tensor(0);
        auto output = request.get_output_tensor(0);
        Slot slot{
            request, input, output, static_cast<uint16_t*>(input.data()), static_cast<const uint16_t*>(output.data()),
            {}};
        for (size_t j = 0; j < slot.inputs.size(); ++j) {
          auto& input_weight = slot.inputs[j];
          input_weight = request.get_input_tensor(j + 1);
          std::memset(input_weight.data(), 0, input_weight.get_byte_size());
        }
        std::fill_n(slot.input_data, capacities[shape] * hidden, 0);
        request.infer();
        pool.push_back(std::move(slot));
      }
    }
  }

  void submit(int count, const uint16_t* input) {
    std::lock_guard lock(mutex_);
    count_ = count;
    input_ = input;
    pending_ = true;
    cv_.notify_one();
  }

  // The pool lease permits only one outstanding batch. The worker publishes
  // completion only after every OpenVINO request has drained, even on error.
  bool wait() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return !pending_; });
    return !failed_;
  }

  bool finish(int tokens, const float* base, uint16_t* output, const Prefill::ParallelFor& parallel) {
    if (!wait()) return false;
    constexpr int block = 32;
    std::array<uint8_t, rows / block> valid{};
    parallel(tokens / block, [&](int i) { valid[i] = merge(routes.data(), base, output, i * block, (i + 1) * block); });
    if (std::find(valid.begin(), valid.begin() + tokens / block, 0) == valid.begin() + tokens / block) return true;
    std::fprintf(stderr, "[KT Intel NPU] non-finite FP16 output, retrying on the local backend\n");
    return false;
  }

 private:
  using Clock = std::chrono::steady_clock;
  const std::array<int, capacities.size()> slot_counts_;
  const bool lazy_;
  Memory startup_ = memory_status();
  Clock::time_point next_memory_check_{};
  Memory memory_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool stop_ = false, pending_ = false, failed_ = false;
  int count_ = 0;
  const uint16_t* input_ = nullptr;
  std::thread worker_;

  void work() {
    std::unique_lock lock(mutex_);
    while (true) {
      cv_.wait(lock, [&] { return stop_ || pending_; });
      if (stop_) return;
      auto selected = std::span(jobs.data(), count_);
      lock.unlock();
      bool failed = false;
      try {
        infer(selected, input_);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "[KT Intel NPU] inference failed, retrying on the local backend: %s\n", e.what());
        failed = true;
      } catch (...) {
        std::fprintf(stderr, "[KT Intel NPU] inference failed, retrying on the local backend\n");
        failed = true;
      }
      lock.lock();
      failed_ = failed;
      pending_ = false;
      cv_.notify_one();
    }
  }
};

std::shared_ptr<Pool> shared_pool(Profile profile) {
  static std::mutex mutex;
  static std::weak_ptr<Pool> vnni_pool, xmx_pool;
  auto& weak_pool = profile == Profile::Xmx ? xmx_pool : vnni_pool;
  std::lock_guard lock(mutex);
  auto pool = weak_pool.lock();
  if (!pool) {
    pool = std::make_shared<Pool>(profile);
    weak_pool = pool;
  }
  return pool;
}

}  // namespace

struct Prefill::Impl {
  std::shared_ptr<Pool> pool;
  std::vector<PackedExpert> packed;
  Profile profile;
  int layer = 0;
  int max_tokens = 0;
  bool ready = false;
};

static bool supports_tokens(Profile profile, int tokens) {
  if (profile == Profile::Vnni) return Prefill::hot_rows(tokens);
  return tokens == Prefill::rows || (profile == Profile::Xmx && tokens == 1024);
}

Prefill::Prefill(const GeneralMOEConfig& config, Profile profile) : impl_(std::make_unique<Impl>()) {
  impl_->profile = profile;
  impl_->layer = config.layer_idx;
  impl_->max_tokens = std::max(config.max_len, config.group_max_len);
  if (config.expert_num != num_experts || config.num_experts_per_tok != topk || config.hidden_size != hidden ||
      config.intermediate_size != intermediate || config.quant_config.bits != 4 || config.quant_config.zero_point ||
      config.quant_config.group_size != group_size || config.swiglu_limit != 0 || config.swiglu_alpha != 0 ||
      !supports_tokens(profile, impl_->max_tokens) || !matching_placement(config.gpu_experts_mask))
    throw std::invalid_argument("incompatible Intel NPU prefill expert shape or placement");
  impl_->pool = shared_pool(profile);
}

Prefill::~Prefill() = default;

void Prefill::load_weights(const GeneralMOEConfig& config, const PackedLookup& packed) {
  auto& impl = *impl_;
  auto& pool = *impl.pool;
  std::lock_guard lock(pool.lease);
  impl.ready = false;
  if (pool.disabled) return;
  try {
    const auto* mapping = static_cast<const uint64_t*>(config.physical_to_logical_map);
    if (mapping)
      for (int i = 0; i < num_experts; ++i)
        if (mapping[i] != static_cast<uint64_t>(i))
          throw std::runtime_error("Intel NPU prefill requires identity expert placement");
    if (!packed) throw std::runtime_error("missing packed weights");
    impl.packed.resize(num_experts);
    for (int expert = gpu_experts; expert < num_experts; ++expert) {
      auto& views = impl.packed[expert];
      views = packed(expert);
      for (const auto& projection : views) {
        if (!projection.codes || !projection.scales || projection.blocked != (impl.profile == Profile::Xmx))
          throw std::runtime_error("invalid packed projection for NPU prefill");
      }
    }
    if (impl.profile == Profile::Vnni) {
      pool.initialize();
      if (!pool.memory_ok()) throw std::runtime_error("insufficient memory for NPU weights");
      pool.prepare();
    }
    impl.ready = true;
    const char* backend = impl.profile == Profile::Vnni ? "VNNI" : "XMX";
    std::printf("[KT Intel NPU] %s hot layer %d ready, borrowed weight views\n", backend, config.layer_idx);
    std::fflush(stdout);
  } catch (const std::exception& e) {
    pool.disabled = true;
    pool.shapes = {};
    std::fprintf(stderr, "[KT Intel NPU] initialization failed, using the local backend: %s\n", e.what());
  }
}

bool Prefill::run(const int64_t* ids, const float* scores, const uint16_t* input, float* local_output, uint16_t* output,
                  const uint8_t* gpu_mask, const std::function<void(const int64_t*)>& local_forward, int tokens,
                  const ParallelFor& parallel) {
  const auto& impl = *impl_;
  auto& pool = *impl.pool;
  using Result = ChunkTrace::Result;
  auto record = [&](Result result, const Histogram& histogram, RouteCounts npu = {}, RouteCounts cpu = {}) {
    RouteCounts host;
    for (int e = gpu_experts; e < num_experts; ++e)
      if (histogram[e]) host.add({1, histogram[e]});
    std::lock_guard lock(pool.trace_mutex);
    if (pool.trace.add(impl.profile, impl.layer, tokens, result, host, npu, cpu)) pool.trace.print();
  };
  auto local = [&](Result result) {
    if (pool.tracing) {
      Histogram histogram{};
      for (int i = 0; i < tokens * topk; ++i)
        if (ids[i] >= gpu_experts && ids[i] < num_experts) ++histogram[ids[i]];
      record(result, histogram);
    }
    return false;
  };
  if (tokens > impl.max_tokens || !supports_tokens(impl.profile, tokens)) return local(Result::Unsupported);
  // A non-finite result can require a full local retry after a partial
  // merge. Do not overwrite the input when a native caller aliases it.
  if (!matching_placement(gpu_mask) || overlaps(input, output, size_t(tokens) * hidden * sizeof(*input)))
    return local(Result::Ineligible);
  std::unique_lock lease(pool.lease, std::try_to_lock);
  if (!lease) return local(Result::Busy);
  if (pool.disabled || !impl.ready) return local(Result::Disabled);
  if (impl.profile == Profile::Xmx && pool.shapes.front().empty()) {
    try {
      pool.initialize();
      pool.prepare();
    } catch (const std::exception& e) {
      pool.disabled = true;
      pool.shapes = {};
      std::fprintf(stderr, "[KT Intel NPU] lazy initialization failed, using XMX: %s\n", e.what());
      return local(Result::InitFailed);
    }
  }
  if (!pool.can_submit()) return local(Result::Memory);

  Histogram histogram{};
  int active_rows = 0;
  for (int i = 0; i < tokens * topk; ++i) {
    int64_t expert = ids[i];
    if (expert < -1 || expert >= num_experts) return local(Result::Ineligible);
    if (expert >= gpu_experts) {
      ++histogram[expert];
      ++active_rows;
    }
  }

  const bool with_cpu = impl.profile == Profile::Xmx && pool.cpu_available();
  const auto plan = choose_expert_plan(histogram, active_rows, impl.profile, tokens, with_cpu);
  if (!plan.count) {
    if (pool.tracing) record(Result::NoPlan, histogram);
    return false;
  }

  std::copy_n(ids, tokens * topk, pool.local_ids.begin());
  std::array<Job*, num_experts> mapping{};
  for (int i = 0; i < plan.count; ++i) {
    const auto [expert, shape, slot_index] = plan.jobs[i];
    auto& slot = pool.shapes[shape][slot_index];
    auto& job = pool.jobs[i];
    job.packed = &impl.packed[expert];
    job.slot = &slot;
    job.npu_input = slot.input_data;
    job.npu_output = slot.output_data;
    job.capacity = capacities[shape];
    job.count = 0;
    mapping[expert] = &job;
  }
  const int cpu_jobs = with_cpu ? pool.select_cpu(histogram, impl.packed, mapping, plan.count, tokens) : 0;
  for (int i = 0; i < tokens * topk; ++i) {
    const int64_t expert = ids[i];
    auto* job = expert < 0 ? nullptr : mapping[expert];
    if (!job) continue;
    job->tokens[job->count] = i / topk;
    job->scores[job->count++] = scores[i];
    pool.local_ids[i] = -1;
  }

  // Build once in plan order before publishing to the merge workers.
  for (int t = 0; t < tokens; ++t) pool.routes[t].count = 0;
  for (const auto& job : std::span(pool.jobs.data(), plan.count + cpu_jobs)) {
    for (int r = 0; r < job.count; ++r) {
      auto& route = pool.routes[job.tokens[r]];
      route.paths[route.count++] = {job.npu_output + r * hidden, job.scores[r]};
    }
  }
  pool.submit(plan.count, input);
  if (cpu_jobs) pool.cpu->start(pool.jobs.data() + plan.count, cpu_jobs, input);
  try {
    local_forward(pool.local_ids.data());
  } catch (...) {
    if (cpu_jobs) pool.cpu->wait();
    pool.wait();
    throw;
  }
  if (cpu_jobs) pool.cpu->wait();
  if (pool.finish(tokens, local_output, output, parallel)) {
    if (pool.tracing) {
      // Count accepted routes, not padded capacity or discarded device work.
      RouteCounts npu, cpu;
      for (int i = 0; i < plan.count + cpu_jobs; ++i) (i < plan.count ? npu : cpu).add({1, pool.jobs[i].count});
      record(Result::Merged, histogram, npu, cpu);
    }
    return true;
  }

  pool.disabled = true;
  pool.shapes = {};
  // Recompute using the original routes. Never publish a partially merged
  // result, and do not replay the completed CUDA experts.
  if (pool.tracing) record(Result::Retry, histogram);
  return false;
}

}  // namespace kt::intel_npu
