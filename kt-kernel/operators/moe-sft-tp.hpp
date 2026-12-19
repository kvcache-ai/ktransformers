/**
 * @Description  : TP (Tensor Parallel) wrapper for SFT MoE operations.
 * @Author       : lpl, Claude
 * @Date         : 2025-12-31
 * @Version      : 0.1.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/
#ifndef CPUINFER_OPERATOR_MOE_SFT_TP_HPP
#define CPUINFER_OPERATOR_MOE_SFT_TP_HPP

#if defined(KT_ARM_SFT)
#include "operators/arm/simd_compat.hpp"
#else
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>
#if (defined(__AVX512F__) || defined(KT_ARM_SFT))
#include "amx/fp8_tp_staging.hpp"
#include "amx/la/amx.hpp"
#else
#include "avx2/avx2_bf16_utils.hpp"
#endif
#include "moe-tp.hpp"
#include "sft_profile.hpp"

struct TPBf16Stats {
  double abs_mean = 0.0;
  double abs_max = 0.0;
  double norm = 0.0;
};

static inline TPBf16Stats compute_tp_bf16_stats(const ggml_bf16_t* buf, size_t size) {
  TPBf16Stats stats;
  if (buf == nullptr || size == 0) {
    return stats;
  }
  double sum_abs = 0.0;
  double sum_sq = 0.0;
  double max_abs = 0.0;
  for (size_t i = 0; i < size; i++) {
    float v = GGML_BF16_TO_FP32(buf[i]);
    double a = std::fabs(static_cast<double>(v));
    sum_abs += a;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
    if (a > max_abs) {
      max_abs = a;
    }
  }
  stats.abs_mean = sum_abs / static_cast<double>(size);
  stats.abs_max = max_abs;
  stats.norm = std::sqrt(sum_sq);
  return stats;
}

static inline void print_tp_bf16_stats(int layer_idx, const char* name, const ggml_bf16_t* buf, size_t size) {
  return;
  if (buf == nullptr) {
    printf("KT MoE TP update stats (layer %d, %s): null\n", layer_idx, name);
    return;
  }
  TPBf16Stats stats = compute_tp_bf16_stats(buf, size);
  printf("KT MoE TP update stats (layer %d, %s): abs_mean=%.6e abs_max=%.6e norm=%.6e\n", layer_idx, name,
         stats.abs_mean, stats.abs_max, stats.norm);
}

// Forward declaration
template <class T, template <class> class BaseMOE, bool SkipLoRA>
class AMX_SFT_MOE_TP;

inline MOESFTConfig make_tp_sft_config(const MOESFTConfig& full_config, const GeneralMOEConfig& tp_config) {
  MOESFTConfig local_config = full_config;
  static_cast<GeneralMOEConfig&>(local_config) = tp_config;
  return local_config;
}

/**
 * @brief Shared TP backward temporary pools (one buffer per TP index).
 *
 * Backward for different layers runs sequentially in this training path, so
 * per-TP temporary buffers can be reused across layers instead of being kept
 * per-layer/per-instance.
 */
struct SFTTPSharedBackwardPools {
  struct PerTP {
    void* work = nullptr;
    size_t work_bytes = 0;
  };

  std::mutex lock;
  std::vector<PerTP> pools;

  static SFTTPSharedBackwardPools& instance() {
    static SFTTPSharedBackwardPools inst;
    return inst;
  }

  void ensure_tp_count(int n) {
    if ((int)pools.size() < n) pools.resize(n);
  }

  static void* acquire(void*& ptr, size_t& cur_bytes, size_t required, size_t align) {
    required = (required + align - 1) / align * align;
    if (required == 0) return ptr;
    if (required <= cur_bytes) return ptr;
    if (ptr) {
      free(ptr);
      ptr = nullptr;
      cur_bytes = 0;
    }
    void* new_ptr = nullptr;
    int rc = posix_memalign(&new_ptr, align, required);
    if (rc != 0 || !new_ptr) {
      errno = rc;  // posix_memalign returns error code instead of setting errno
      perror("posix_memalign");
      throw std::runtime_error("posix_memalign failed");
    }
    ptr = new_ptr;
    cur_bytes = required;
    return ptr;
  }

  ~SFTTPSharedBackwardPools() {
    for (auto& p : pools) {
      if (p.work) {
        free(p.work);
        p.work = nullptr;
      }
      p.work_bytes = 0;
    }
  }

 private:
  SFTTPSharedBackwardPools() = default;
};

/**
 * @brief TP_MOE_SFT - Tensor Parallel wrapper for SFT MoE with LoRA support.
 *
 * Inherits from TP_MOE<T> and adds SFT-specific methods:
 * - forward_sft: Forward pass with optional caching for backward
 * - backward: Backward pass computing LoRA gradients
 *
 * @tparam T The underlying MoE implementation (e.g., AMX_SFT_MOE_TP<GemmKernel224BF>)
 */
template <class T>
class TP_MOE_SFT : public TP_MOE<T> {
 public:
  static constexpr bool kSkipLoRA = T::kSkipLoRA;

  using Base = TP_MOE<T>;
  using Base::config;
  using Base::local_output_numa;
  using Base::tp_configs;
  using Base::tp_count;
  using Base::tps;
  using Base::weights_loaded;

  MOESFTConfig sft_config;

  // Bug #19 fix: Partitioned LoRA weight pointers for each NUMA node
  // (Need to be freed on update or destruction)
  std::vector<ggml_bf16_t*> partitioned_gate_lora_b_;
  std::vector<ggml_bf16_t*> partitioned_up_lora_b_;
  std::vector<ggml_bf16_t*> partitioned_down_lora_a_;

  // Bug #20 fix: Partitioned base weight pointers for backward pass
  // (Need to be freed on destruction - backward uses original BF16 weights)
  std::vector<ggml_bf16_t*> partitioned_gate_proj_;
  std::vector<ggml_bf16_t*> partitioned_up_proj_;
  std::vector<ggml_bf16_t*> partitioned_down_proj_;

 private:
  static constexpr bool kSupportsPackedFullWeight = T::kSupportsDirectBf16Reload && !T::kSkipLoRA;
  static constexpr size_t kAmxAlignment = 64;
  static inline size_t round_up(size_t x, size_t align) { return (x + align - 1) / align * align; }

  static typename Base::PartFactory make_sft_part_factory(const MOESFTConfig& full_config) {
#if defined(KT_ARM_SFT)
    if constexpr (requires { T::kIntermediateAlignment; }) {
      if (full_config.pool != nullptr) {
        const int partitions = full_config.pool->config.subpool_count;
        if (partitions > 0 && full_config.intermediate_size % partitions == 0 &&
            (full_config.intermediate_size / partitions) % T::kIntermediateAlignment != 0) {
          throw std::invalid_argument("SFT intermediate size per TP partition must be aligned to kernel N_STEP");
        }
      }
    }
#endif
    if constexpr (uses_rawint4_kgroup_weights()) {
      if (full_config.share_backward_bb) {
        throw std::invalid_argument(
            "RAWINT4 SFT reads packed forward weights directly; share_backward_bb must be false");
      }
    }
    if (full_config.full_weight_packed) {
      if constexpr (!kSupportsPackedFullWeight) {
        throw std::runtime_error("full_weight_packed requires GemmKernel224BF16 (non-SkipLoRA AMXBF16_SFT_MOE)");
      }
      if (!full_config.full_weight_grad || full_config.lora_rank != 0) {
        throw std::runtime_error("full_weight_packed requires full_weight_grad=true and lora_rank==0");
      }
      bool has_gpu = (full_config.num_gpu_experts != 0);
      if (!has_gpu && full_config.gpu_experts_mask != nullptr) {
        for (int e = 0; e < full_config.expert_num; ++e) has_gpu = has_gpu || (full_config.gpu_experts_mask[e] != 0);
      }
      if (has_gpu) throw std::runtime_error("full_weight_packed requires num_gpu_experts==0");
      if (full_config.hidden_size <= 0 || full_config.hidden_size % 32 != 0) {
        throw std::runtime_error("full_weight_packed requires hidden_size % 32 == 0");
      }
      if (full_config.pool != nullptr) {
        const int tp = full_config.pool->config.subpool_count;
        if (tp <= 0 || full_config.intermediate_size <= 0 || full_config.intermediate_size % tp != 0 ||
            (full_config.intermediate_size / tp) % 32 != 0) {
          throw std::runtime_error("full_weight_packed requires intermediate_size_per_tp % 32 == 0");
        }
      }
    }
    return [full_config](const GeneralMOEConfig& tp_config, int tp_index) -> std::unique_ptr<T> {
      if (full_config.full_weight_packed &&
          (tp_config.intermediate_size <= 0 || tp_config.intermediate_size % 32 != 0)) {
        throw std::runtime_error("full_weight_packed requires intermediate_size_per_tp % 32 == 0");
      }
      return std::make_unique<T>(make_tp_sft_config(full_config, tp_config), tp_index);
    };
  }

  static int parse_proj_name(const std::string& proj) {
    if (proj == "gate" || proj == "gate_proj") return 0;
    if (proj == "up" || proj == "up_proj") return 1;
    if (proj == "down" || proj == "down_proj") return 2;
    throw std::invalid_argument("invalid proj name: " + proj);
  }

  void validate_tp_part(int tp_part) const {
    if (tp_part < 0 || tp_part >= tp_count) throw std::out_of_range("tp_part out of range");
  }

  template <typename Function>
  void run_numa_job_checked(const char* context, Function&& function) {
    std::vector<std::exception_ptr> errors(tp_count);
    config.pool->dispense_backend()->do_numa_job([&](int numa_id) {
      try {
        function(numa_id);
      } catch (...) {
        errors[numa_id] = std::current_exception();
      }
    });
    for (int numa_id = 0; numa_id < tp_count; ++numa_id) {
      if (!errors[numa_id]) continue;
      try {
        std::rethrow_exception(errors[numa_id]);
      } catch (const std::exception& error) {
        throw std::runtime_error(std::string(context) + " failed on TP/NUMA " + std::to_string(numa_id) + ": " +
                                 error.what());
      } catch (...) {
        throw std::runtime_error(std::string(context) + " failed on TP/NUMA " + std::to_string(numa_id) +
                                 " with an unknown error");
      }
    }
  }

  struct MXFP4TPStaging {
    std::unique_ptr<uint8_t[]> gate;
    std::unique_ptr<uint8_t[]> up;
    std::unique_ptr<uint8_t[]> down;
    std::unique_ptr<ggml_bf16_t[]> gate_scale;
    std::unique_ptr<ggml_bf16_t[]> up_scale;
    std::unique_ptr<ggml_bf16_t[]> down_scale;

    void allocate(int experts, int hidden, int intermediate, int group_size) {
      const size_t weight_elements = static_cast<size_t>(experts) * hidden * intermediate;
      const size_t scale_elements = weight_elements / group_size;
      gate = std::make_unique<uint8_t[]>(weight_elements / 2);
      up = std::make_unique<uint8_t[]>(weight_elements / 2);
      down = std::make_unique<uint8_t[]>(weight_elements / 2);
      gate_scale = std::make_unique<ggml_bf16_t[]>(scale_elements);
      up_scale = std::make_unique<ggml_bf16_t[]>(scale_elements);
      down_scale = std::make_unique<ggml_bf16_t[]>(scale_elements);
    }
  };

  void load_mxfp4_weights_with_tp_staging() {
    if (config.quant_config.group_size != 32 || config.quant_config.zero_point) {
      throw std::runtime_error("MXFP4 SFT TP staging requires zero-point-free group-32 weights");
    }
    if (config.physical_to_logical_map == nullptr) {
      throw std::runtime_error("MXFP4 SFT requires a physical-to-logical expert map");
    }
    const auto* physical_to_logical_map = static_cast<const uint64_t*>(config.physical_to_logical_map);
    std::vector<bool> seen_logical_experts(config.expert_num, false);
    for (int physical_expert = 0; physical_expert < config.expert_num; ++physical_expert) {
      const uint64_t logical_expert = physical_to_logical_map[physical_expert];
      if (logical_expert >= static_cast<uint64_t>(config.expert_num) || seen_logical_experts[logical_expert]) {
        throw std::runtime_error("MXFP4 SFT physical-to-logical expert map must be a permutation");
      }
      seen_logical_experts[logical_expert] = true;
    }
    const bool per_expert = !config.gate_projs.empty();
    auto validate_projection_vectors = [&](const std::vector<std::vector<void*>>& values, const char* name) {
      if (values.empty() || values[0].size() < static_cast<size_t>(config.expert_num)) {
        throw std::runtime_error(std::string("MXFP4 SFT missing per-expert ") + name + " pointers");
      }
      for (int expert = 0; expert < config.expert_num; ++expert) {
        if (values[0][expert] == nullptr) {
          throw std::runtime_error(std::string("MXFP4 SFT has a null ") + name + " pointer");
        }
      }
    };
    if (per_expert) {
      validate_projection_vectors(config.gate_projs, "gate weight");
      validate_projection_vectors(config.up_projs, "up weight");
      validate_projection_vectors(config.down_projs, "down weight");
      validate_projection_vectors(config.gate_scales, "gate scale");
      validate_projection_vectors(config.up_scales, "up scale");
      validate_projection_vectors(config.down_scales, "down scale");
    } else if (config.gate_proj == nullptr || config.up_proj == nullptr || config.down_proj == nullptr ||
               config.gate_scale == nullptr || config.up_scale == nullptr || config.down_scale == nullptr) {
      throw std::runtime_error("MXFP4 SFT requires all packed weight and scale pointers");
    }

    std::vector<int> intermediate_offsets(tp_count);
    int intermediate_offset = 0;
    for (int i = 0; i < tp_count; ++i) {
      const auto& local = tp_configs[i];
      if (local.hidden_size != config.hidden_size || local.expert_num != config.expert_num ||
          local.intermediate_size % 32 != 0 || intermediate_offset % 32 != 0) {
        throw std::runtime_error("MXFP4 SFT TP slices must be group-32 aligned");
      }
      intermediate_offsets[i] = intermediate_offset;
      intermediate_offset += local.intermediate_size;
      tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
    }
    if (intermediate_offset != config.intermediate_size) {
      throw std::runtime_error("MXFP4 SFT TP slices do not cover the full intermediate size");
    }

    const int group_size = config.quant_config.group_size;
    std::vector<MXFP4TPStaging> staging(tp_count);
    try {
      run_numa_job_checked("native MXFP4 TP staging", [&](int numa_id) {
        const auto& local = tp_configs[numa_id];
        const int local_i = local.intermediate_size;
        const int i_offset = intermediate_offsets[numa_id];
        const int hidden = config.hidden_size;
        const size_t local_weight_elements = static_cast<size_t>(local_i) * hidden;
        const size_t local_weight_bytes = local_weight_elements / 2;
        const size_t local_scale_elements = local_weight_elements / group_size;
        auto& dst = staging[numa_id];
        dst.allocate(config.expert_num, hidden, local_i, group_size);

        config.pool->get_subpool(numa_id)->do_work_stealing_job(
            config.expert_num, nullptr,
            [&](int physical_expert) {
              const size_t logical_expert = expert_map(physical_to_logical_map, physical_expert);
              const uint8_t* gate_source =
                  per_expert ? static_cast<const uint8_t*>(config.gate_projs[0][logical_expert])
                             : static_cast<const uint8_t*>(config.gate_proj) +
                                   logical_expert * static_cast<size_t>(config.intermediate_size) * hidden / 2;
              const uint8_t* up_source =
                  per_expert ? static_cast<const uint8_t*>(config.up_projs[0][logical_expert])
                             : static_cast<const uint8_t*>(config.up_proj) +
                                   logical_expert * static_cast<size_t>(config.intermediate_size) * hidden / 2;
              const uint8_t* down_source =
                  per_expert ? static_cast<const uint8_t*>(config.down_projs[0][logical_expert])
                             : static_cast<const uint8_t*>(config.down_proj) +
                                   logical_expert * static_cast<size_t>(config.intermediate_size) * hidden / 2;
              const auto* gate_scale_source =
                  per_expert
                      ? static_cast<const ggml_bf16_t*>(config.gate_scales[0][logical_expert])
                      : static_cast<const ggml_bf16_t*>(config.gate_scale) +
                            logical_expert * static_cast<size_t>(config.intermediate_size) * (hidden / group_size);
              const auto* up_scale_source =
                  per_expert
                      ? static_cast<const ggml_bf16_t*>(config.up_scales[0][logical_expert])
                      : static_cast<const ggml_bf16_t*>(config.up_scale) +
                            logical_expert * static_cast<size_t>(config.intermediate_size) * (hidden / group_size);
              const auto* down_scale_source =
                  per_expert
                      ? static_cast<const ggml_bf16_t*>(config.down_scales[0][logical_expert])
                      : static_cast<const ggml_bf16_t*>(config.down_scale) +
                            logical_expert * static_cast<size_t>(hidden) * (config.intermediate_size / group_size);

              const size_t dst_weight_offset = logical_expert * local_weight_bytes;
              const size_t dst_scale_offset = logical_expert * local_scale_elements;
              const size_t gate_up_weight_offset = static_cast<size_t>(i_offset) * hidden / 2;
              const size_t gate_up_scale_offset = static_cast<size_t>(i_offset) * (hidden / group_size);
              std::memcpy(dst.gate.get() + dst_weight_offset, gate_source + gate_up_weight_offset, local_weight_bytes);
              std::memcpy(dst.up.get() + dst_weight_offset, up_source + gate_up_weight_offset, local_weight_bytes);
              std::memcpy(dst.gate_scale.get() + dst_scale_offset, gate_scale_source + gate_up_scale_offset,
                          local_scale_elements * sizeof(ggml_bf16_t));
              std::memcpy(dst.up_scale.get() + dst_scale_offset, up_scale_source + gate_up_scale_offset,
                          local_scale_elements * sizeof(ggml_bf16_t));

              const size_t full_down_row_bytes = static_cast<size_t>(config.intermediate_size) / 2;
              const size_t local_down_row_bytes = static_cast<size_t>(local_i) / 2;
              const size_t full_down_row_scales = static_cast<size_t>(config.intermediate_size) / group_size;
              const size_t local_down_row_scales = static_cast<size_t>(local_i) / group_size;
              for (int row = 0; row < hidden; ++row) {
                std::memcpy(dst.down.get() + dst_weight_offset + static_cast<size_t>(row) * local_down_row_bytes,
                            down_source + static_cast<size_t>(row) * full_down_row_bytes + i_offset / 2,
                            local_down_row_bytes);
                std::memcpy(dst.down_scale.get() + dst_scale_offset + static_cast<size_t>(row) * local_down_row_scales,
                            down_scale_source + static_cast<size_t>(row) * full_down_row_scales + i_offset / group_size,
                            local_down_row_scales * sizeof(ggml_bf16_t));
              }
            },
            nullptr);

        tps[numa_id]->set_staged_weight_pointers(dst.gate.get(), dst.up.get(), dst.down.get(), dst.gate_scale.get(),
                                                 dst.up_scale.get(), dst.down_scale.get());
      });
      run_numa_job_checked("native MXFP4 TP forward weight load", [this](int numa_id) {
        tps[numa_id]->load_weights();
        tps[numa_id]->validate_mxfp4_scales();
      });
    } catch (...) {
      for (auto& tp : tps) tp->clear_staged_weight_pointers();
      throw;
    }
    for (auto& tp : tps) tp->clear_staged_weight_pointers();
  }

  void load_fp8_weights_with_tp_staging() {
#if !(defined(__AVX512F__) || defined(KT_ARM_SFT))
    throw std::runtime_error("block-FP8 SFT TP staging needs an AVX-512 build");
#else
    amx::validate_block_fp8_tp_source(config);
    const int group_size = config.quant_config.group_size;
    const auto* physical_to_logical_map = static_cast<const uint64_t*>(config.physical_to_logical_map);

    std::vector<int> intermediate_offsets(tp_count);
    int intermediate_offset = 0;
    for (int i = 0; i < tp_count; ++i) {
      const auto& tp_config = tp_configs[i];
      if (tp_config.hidden_size != config.hidden_size || tp_config.expert_num != config.expert_num ||
          tp_config.intermediate_size % group_size != 0 || intermediate_offset % group_size != 0) {
        throw std::runtime_error("FP8 SFT TP config is incompatible with block-aligned staging");
      }
      intermediate_offsets[i] = intermediate_offset;
      intermediate_offset += tp_config.intermediate_size;
      tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
    }
    if (intermediate_offset != config.intermediate_size) {
      throw std::runtime_error("FP8 SFT TP slices do not cover the full intermediate size");
    }

    std::vector<amx::BlockFP8TPStaging> staging(tp_count);
    try {
      run_numa_job_checked("native FP8 TP staging", [&](int numa_id) {
        const auto& tp_config = tp_configs[numa_id];
        auto& tp_staging = staging[numa_id];
        tp_staging.allocate(tp_config.expert_num, tp_config.hidden_size, tp_config.intermediate_size, group_size);
        config.pool->get_subpool(numa_id)->do_work_stealing_job(
            tp_config.expert_num, nullptr,
            [&](int physical_expert) {
              const int logical_expert = static_cast<int>(expert_map(physical_to_logical_map, physical_expert));
              amx::stage_block_fp8_tp_expert(config, tp_config.intermediate_size, intermediate_offsets[numa_id],
                                             logical_expert, tp_staging);
            },
            nullptr);
        tps[numa_id]->set_staged_weight_pointers(tp_staging.gate.get(), tp_staging.up.get(), tp_staging.down.get(),
                                                 tp_staging.gate_scale.get(), tp_staging.up_scale.get(),
                                                 tp_staging.down_scale.get());
      });
      run_numa_job_checked("native FP8 TP forward weight load", [this](int numa_id) { tps[numa_id]->load_weights(); });
    } catch (...) {
      for (auto& tp : tps) tp->clear_staged_weight_pointers();
      throw;
    }
    for (auto& tp : tps) tp->clear_staged_weight_pointers();
#endif
  }

  static constexpr bool uses_rawint4_kgroup_weights() {
    if constexpr (requires { T::kUsesKGroupPackedBaseWeights; }) {
      return T::kUsesKGroupPackedBaseWeights;
    }
    return false;
  }

  struct RawInt4TPStaging {
    std::vector<uint8_t> gate;
    std::vector<uint8_t> up;
    std::vector<uint8_t> down;
    std::vector<ggml_bf16_t> gate_scale;
    std::vector<ggml_bf16_t> up_scale;
    std::vector<ggml_bf16_t> down_scale;
  };

  void clear_rawint4_staged_weight_pointers() noexcept {
    for (auto& tp : tps) {
      tp->set_k2_packed_weight_scale_pointers(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  }

  class RawInt4StagedPointerGuard {
   public:
    explicit RawInt4StagedPointerGuard(TP_MOE_SFT& owner) : owner_(owner) {}
    RawInt4StagedPointerGuard(const RawInt4StagedPointerGuard&) = delete;
    RawInt4StagedPointerGuard& operator=(const RawInt4StagedPointerGuard&) = delete;
    ~RawInt4StagedPointerGuard() noexcept { owner_.clear_rawint4_staged_weight_pointers(); }

   private:
    TP_MOE_SFT& owner_;
  };

  void load_rawint4_weights_with_tp_staging() {
    const int group_size = config.quant_config.group_size;
    if (config.quant_config.bits != 4 || group_size != 32 || config.quant_config.zero_point) {
      throw std::runtime_error("RAWINT4 SFT requires signed group-32 weights without zero points");
    }
    if (config.num_gpu_experts != 0) {
      throw std::runtime_error("RAWINT4 SFT requires all routed experts to reside on CPU");
    }

    const bool per_expert = !config.gate_projs.empty();
    if (per_expert) {
      if (config.gate_projs.empty() || config.up_projs.empty() || config.down_projs.empty() ||
          config.gate_scales.empty() || config.up_scales.empty() || config.down_scales.empty() ||
          config.gate_projs[0].size() < static_cast<size_t>(config.expert_num) ||
          config.up_projs[0].size() < static_cast<size_t>(config.expert_num) ||
          config.down_projs[0].size() < static_cast<size_t>(config.expert_num) ||
          config.gate_scales[0].size() < static_cast<size_t>(config.expert_num) ||
          config.up_scales[0].size() < static_cast<size_t>(config.expert_num) ||
          config.down_scales[0].size() < static_cast<size_t>(config.expert_num)) {
        throw std::runtime_error("RAWINT4 SFT per-expert packed weights/scales are incomplete");
      }
    } else if (config.gate_proj == nullptr || config.up_proj == nullptr || config.down_proj == nullptr ||
               config.gate_scale == nullptr || config.up_scale == nullptr || config.down_scale == nullptr) {
      throw std::runtime_error("RAWINT4 SFT packed weights and BF16 scales must all be provided");
    }

    std::vector<int> intermediate_offsets(tp_count);
    int intermediate_offset = 0;
    for (int i = 0; i < tp_count; ++i) {
      const auto& local = tp_configs[i];
      if (local.hidden_size != config.hidden_size || local.expert_num != config.expert_num ||
          local.intermediate_size <= 0 || local.intermediate_size % group_size != 0 ||
          intermediate_offset % group_size != 0) {
        throw std::runtime_error("RAWINT4 SFT TP slice is not group aligned");
      }
      intermediate_offsets[i] = intermediate_offset;
      intermediate_offset += local.intermediate_size;
      tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
    }
    if (intermediate_offset != config.intermediate_size) {
      throw std::runtime_error("RAWINT4 SFT TP slices do not cover the intermediate dimension");
    }

    const auto* physical_to_logical_map = static_cast<const uint64_t*>(config.physical_to_logical_map);
    std::vector<RawInt4TPStaging> staging(tp_count);
    // Clear published pointers before staging storage is destroyed.
    RawInt4StagedPointerGuard pointer_guard(*this);
    run_numa_job_checked("RAWINT4 TP staging", [&](int numa_id) {
      const auto& local = tp_configs[numa_id];
      const size_t local_weight_elems = static_cast<size_t>(local.intermediate_size) * local.hidden_size;
      const size_t local_scale_elems = local_weight_elems / group_size;
      auto& stage = staging[numa_id];
      stage.gate.resize(static_cast<size_t>(local.expert_num) * local_weight_elems / 2);
      stage.up.resize(static_cast<size_t>(local.expert_num) * local_weight_elems / 2);
      stage.down.resize(static_cast<size_t>(local.expert_num) * local_weight_elems / 2);
      stage.gate_scale.resize(static_cast<size_t>(local.expert_num) * local_scale_elems);
      stage.up_scale.resize(static_cast<size_t>(local.expert_num) * local_scale_elems);
      stage.down_scale.resize(static_cast<size_t>(local.expert_num) * local_scale_elems);

      const int row_offset = intermediate_offsets[numa_id];
      config.pool->get_subpool(numa_id)->do_work_stealing_job(
          local.expert_num, nullptr,
          [&](int physical_expert) {
            const size_t logical_expert = expert_map(physical_to_logical_map, physical_expert);
            const auto source = [&](const std::vector<std::vector<void*>>& parts, const void* contiguous,
                                    size_t contiguous_stride) -> const uint8_t* {
              if (per_expert) return static_cast<const uint8_t*>(parts[0][logical_expert]);
              return static_cast<const uint8_t*>(contiguous) + logical_expert * contiguous_stride;
            };
            const size_t full_weight_elems = static_cast<size_t>(config.intermediate_size) * config.hidden_size;
            const size_t full_scale_elems = full_weight_elems / group_size;
            const uint8_t* gate_src = source(config.gate_projs, config.gate_proj, full_weight_elems / 2);
            const uint8_t* up_src = source(config.up_projs, config.up_proj, full_weight_elems / 2);
            const uint8_t* down_src = source(config.down_projs, config.down_proj, full_weight_elems / 2);
            const auto* gate_scale_src = reinterpret_cast<const ggml_bf16_t*>(
                source(config.gate_scales, config.gate_scale, full_scale_elems * sizeof(ggml_bf16_t)));
            const auto* up_scale_src = reinterpret_cast<const ggml_bf16_t*>(
                source(config.up_scales, config.up_scale, full_scale_elems * sizeof(ggml_bf16_t)));
            const auto* down_scale_src = reinterpret_cast<const ggml_bf16_t*>(
                source(config.down_scales, config.down_scale, full_scale_elems * sizeof(ggml_bf16_t)));
            if (gate_src == nullptr || up_src == nullptr || down_src == nullptr || gate_scale_src == nullptr ||
                up_scale_src == nullptr || down_scale_src == nullptr) {
              throw std::runtime_error("RAWINT4 SFT encountered a null expert weight/scale pointer");
            }

            const size_t dst_weight = logical_expert * local_weight_elems / 2;
            const size_t dst_scale = logical_expert * local_scale_elems;
            const size_t gate_row_bytes = static_cast<size_t>(local.intermediate_size) * config.hidden_size / 2;
            const size_t gate_row_scales =
                static_cast<size_t>(local.intermediate_size) * (config.hidden_size / group_size);
            std::memcpy(stage.gate.data() + dst_weight,
                        gate_src + static_cast<size_t>(row_offset) * config.hidden_size / 2, gate_row_bytes);
            std::memcpy(stage.up.data() + dst_weight, up_src + static_cast<size_t>(row_offset) * config.hidden_size / 2,
                        gate_row_bytes);
            std::memcpy(stage.gate_scale.data() + dst_scale,
                        gate_scale_src + static_cast<size_t>(row_offset) * (config.hidden_size / group_size),
                        gate_row_scales * sizeof(ggml_bf16_t));
            std::memcpy(stage.up_scale.data() + dst_scale,
                        up_scale_src + static_cast<size_t>(row_offset) * (config.hidden_size / group_size),
                        gate_row_scales * sizeof(ggml_bf16_t));

            for (int hidden_row = 0; hidden_row < config.hidden_size; ++hidden_row) {
              const size_t dst_row = dst_weight + static_cast<size_t>(hidden_row) * local.intermediate_size / 2;
              const size_t src_row = (static_cast<size_t>(hidden_row) * config.intermediate_size + row_offset) / 2;
              std::memcpy(stage.down.data() + dst_row, down_src + src_row,
                          static_cast<size_t>(local.intermediate_size) / 2);
              const size_t dst_scale_row =
                  dst_scale + static_cast<size_t>(hidden_row) * (local.intermediate_size / group_size);
              const size_t src_scale_row =
                  static_cast<size_t>(hidden_row) * (config.intermediate_size / group_size) + row_offset / group_size;
              std::memcpy(stage.down_scale.data() + dst_scale_row, down_scale_src + src_scale_row,
                          static_cast<size_t>(local.intermediate_size / group_size) * sizeof(ggml_bf16_t));
            }
          },
          nullptr);

      tps[numa_id]->set_k2_packed_weight_scale_pointers(stage.gate.data(), stage.up.data(), stage.down.data(),
                                                        stage.gate_scale.data(), stage.up_scale.data(),
                                                        stage.down_scale.data());
    });
    run_numa_job_checked("RAWINT4 forward weight load", [this](int numa_id) { tps[numa_id]->load_weights(); });
  }

  void alloc_or_resize_backward_pool(int tp_idx, size_t required_bytes) {
    required_bytes = round_up(required_bytes, kAmxAlignment);
    if (required_bytes == 0) {
      backward_temp_pools_[tp_idx] = nullptr;
      backward_temp_pool_bytes_[tp_idx] = 0;
      return;
    }
    auto& shared = SFTTPSharedBackwardPools::instance();
    {
      std::lock_guard<std::mutex> guard(shared.lock);
      shared.ensure_tp_count(tp_idx + 1);
      auto& p = shared.pools[tp_idx];
      backward_temp_pools_[tp_idx] =
          SFTTPSharedBackwardPools::acquire(p.work, p.work_bytes, required_bytes, kAmxAlignment);
      backward_temp_pool_bytes_[tp_idx] = p.work_bytes;
    }
  }

  void free_backward_temp_pools() {
    // Shared pools are singleton-owned; per-instance destructor should only
    // clear local references.
    for (size_t i = 0; i < backward_temp_pools_.size(); i++) {
      backward_temp_pools_[i] = nullptr;
      backward_temp_pool_bytes_[i] = 0;
    }
  }

  // Async backward repack state (Phase 2: overlap repack with GPU attention backward)
  std::thread repack_thread_;
  std::atomic<bool> repack_in_flight_{false};
  std::exception_ptr repack_exception_;
  SFTProfiler profiler_;

  // Per-instance references to shared per-TP backward temporary pools.
  std::vector<void*> backward_temp_pools_;
  std::vector<size_t> backward_temp_pool_bytes_;

  // Cached per-TP pointers into backward_temp_pools_
  std::vector<ggml_bf16_t*> part_grad_gate_lora_b_;
  std::vector<ggml_bf16_t*> part_grad_up_lora_b_;
  std::vector<ggml_bf16_t*> part_grad_down_lora_a_;
  std::vector<ggml_bf16_t*> part_grad_gate_lora_a_;
  std::vector<ggml_bf16_t*> part_grad_up_lora_a_;
  std::vector<ggml_bf16_t*> part_grad_input_;
  std::vector<float*> part_grad_weights_;
  std::vector<void*> part_kernel_workspace_;
  std::vector<size_t> part_kernel_workspace_bytes_;

  // The nine optimizer-gradient outputs are owned by C++ across an optimizer
  // window.  Python only attaches/detaches aliases to these buffers; it never
  // zeros them.  Keep the active-expert union from the previous completed
  // window so a new window can lazily retire stale expert slices.
  std::vector<int> optimizer_grad_window_active_experts_;
  std::array<void*, 9> optimizer_grad_output_ptrs_{};
  std::vector<void*> packed_grad_gate_ptrs_;
  std::vector<void*> packed_grad_up_ptrs_;
  std::vector<void*> packed_grad_down_ptrs_;
  std::vector<void*> packed_grad_output_ptrs_;
  bool optimizer_grad_outputs_initialized_ = false;

 public:
  TP_MOE_SFT(const MOESFTConfig& config)
      : Base(static_cast<const GeneralMOEConfig&>(config), make_sft_part_factory(config)), sft_config(config) {
    printf("Creating TP_MOE_SFT layer %d\n", config.layer_idx);

    if (config.full_weight_grad && T::kIsInt8Backend) {
      throw std::runtime_error("INT8 SFT does not support base weight gradients; use frozen-base LoRA");
    }
    if (config.full_weight_grad && T::kIsFP8Backend) {
      throw std::runtime_error("FP8 SFT phase one supports frozen-base LoRA only");
    }
    if (config.full_weight_grad && T::kIsMXFP4Backend) {
      throw std::runtime_error("MXFP4 SFT supports frozen-base LoRA only");
    }
    if constexpr (T::kIsMXFP4Backend) {
      if (tp_count != 1 && tp_count != 2) {
        throw std::invalid_argument("MXFP4 SFT currently supports TP1 or TP2");
      }
    }

    backward_temp_pools_.assign(tp_count, nullptr);
    backward_temp_pool_bytes_.assign(tp_count, 0);
    part_grad_gate_lora_b_.assign(tp_count, nullptr);
    part_grad_up_lora_b_.assign(tp_count, nullptr);
    part_grad_down_lora_a_.assign(tp_count, nullptr);
    part_grad_gate_lora_a_.assign(tp_count, nullptr);
    part_grad_up_lora_a_.assign(tp_count, nullptr);
    part_grad_input_.assign(tp_count, nullptr);
    part_grad_weights_.assign(tp_count, nullptr);
    part_kernel_workspace_.assign(tp_count, nullptr);
    part_kernel_workspace_bytes_.assign(tp_count, 0);
    packed_grad_gate_ptrs_.assign(tp_count, nullptr);
    packed_grad_up_ptrs_.assign(tp_count, nullptr);
    packed_grad_down_ptrs_.assign(tp_count, nullptr);

    if constexpr (!kSkipLoRA) {
      // Bug #16 fix: TP_MOE base class uses GeneralMOEConfig (object slicing) which loses
      // LoRA pointers. We need to propagate LoRA pointers to all NUMA node instances.
      if (config.gate_lora_a != nullptr) {
        update_lora_weights(config.gate_lora_a, config.gate_lora_b, config.up_lora_a, config.up_lora_b,
                            config.down_lora_a, config.down_lora_b);
      }
    }
  }

  std::map<std::string, double> get_profile_stats(bool reset_after = false) {
    std::map<std::string, double> stats;
    stats["layer_idx"] = static_cast<double>(config.layer_idx);
    stats["tp_count"] = static_cast<double>(tp_count);
    profiler_.append(stats, "wrapper.", reset_after);
    for (int i = 0; i < tp_count; ++i) {
      tps[i]->append_profile_stats(stats, "tp." + std::to_string(i) + ".", reset_after);
    }
    return stats;
  }

  void reset_profile_stats() {
    profiler_.reset();
    for (int i = 0; i < tp_count; ++i) tps[i]->reset_profile_stats();
  }

  /**
   * @brief Load weights on all NUMA nodes with TP partitioning.
   *
   * Bug #19 fix: The base weights (gate_proj, up_proj, down_proj) need to be partitioned
   * for TP mode, similar to how TP_MOE<AMX_MOE_BASE>::load_weights() does it in moe.hpp.
   * Without this, each NUMA node loads the full weights and computes the full output,
   * resulting in 2x the expected output after merge.
   */
  void load_weights() override {
    SFTProfileScope profile_scope(profiler_, SFTProfileStage::BaseWeightReload);
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;

    if constexpr (uses_rawint4_kgroup_weights()) {
      if (weights_loaded) {
        throw std::logic_error("RAWINT4 SFT weights are immutable and already loaded");
      }
      load_rawint4_weights_with_tp_staging();
      weights_loaded = true;
      return;
    }
    if constexpr (T::kIsMXFP4Backend) {
      if (weights_loaded) {
        throw std::logic_error("MXFP4 SFT weights are immutable and already loaded");
      }
      load_mxfp4_weights_with_tp_staging();
      config.gate_proj = nullptr;
      config.up_proj = nullptr;
      config.down_proj = nullptr;
      config.gate_scale = nullptr;
      config.up_scale = nullptr;
      config.down_scale = nullptr;
      config.gate_projs.clear();
      config.up_projs.clear();
      config.down_projs.clear();
      config.gate_scales.clear();
      config.up_scales.clear();
      config.down_scales.clear();
      weights_loaded = true;
      return;
    }

    if constexpr (T::kIsFP8Backend) {
      load_fp8_weights_with_tp_staging();
      weights_loaded = true;
      return;
    }

    // Bug #27 fix: K2 pre-quantized mode detection
    // K2 uses gate_scale != nullptr and zero_point = false
    // AWQ also has gate_scale but has zero_point = true
    bool is_k2_prequantized = (config.gate_scale != nullptr && !config.quant_config.zero_point);

    if (!config.gate_projs.empty()) {
      // Pre-quantized per-NUMA weights (INT8/INT4 with separate scales)
      printf("TP_MOE_SFT: Pre-quantized per-NUMA mode (gate_projs path)\n");
      for (int i = 0; i < tp_count; i++) {
        tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
      }
      pool->dispense_backend()->do_numa_job([this](int numa_id) { tps[numa_id]->load_weights(); });

      // Check if pre-quantized backward weights are available
      if (!config.gate_bwd_projs.empty()) {
        if (!config.share_backward_bb) {
          printf("  [MEM] Pre-quantized backward weights available, loading via memcpy...\n");
          pool->dispense_backend()->do_numa_job(
              [this](int numa_id) { tps[numa_id]->load_backward_weights_from_projs(); });
        } else {
          printf("  [MEM] share_backward_bb: skipping pre-quantized backward weight load (dynamic repack)\n");
        }
      }
      // Also partition BF16 weights for backward gradient computation if available.
      // C++ backward needs BF16 base weights to compute gate/up LoRA B gradients
      // through the gated MLP chain (prepare_backward_weights checks config_.gate_proj).
      else if (config.gate_proj != nullptr && !config.share_backward_bb) {
        printf("  [MEM] BF16 backward weights available, partitioning for TP...\n");
        std::vector<ggml_bf16_t*> temp_gate(tp_count);
        std::vector<ggml_bf16_t*> temp_up(tp_count);
        std::vector<ggml_bf16_t*> temp_down(tp_count);

        for (int i = 0; i < tp_count; i++) {
          auto& tpc = tp_configs[i];
          size_t gate_up_elcount = (size_t)tpc.intermediate_size * tpc.hidden_size;

          temp_gate[i] = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];
          temp_up[i] = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];
          temp_down[i] = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];

          pool->get_subpool(i)->do_work_stealing_job(
              tpc.expert_num, nullptr,
              [&, i, gate_up_elcount](int expert_id_) {
                size_t expert_id = expert_map(physical_to_logical_map, expert_id_);

                size_t src_gate_offset =
                    expert_id * config.intermediate_size * config.hidden_size + i * gate_up_elcount;
                size_t dst_offset = expert_id * gate_up_elcount;
                size_t copy_bytes = sizeof(ggml_bf16_t) * gate_up_elcount;

                memcpy(temp_gate[i] + dst_offset, (ggml_bf16_t*)config.gate_proj + src_gate_offset, copy_bytes);

                memcpy(temp_up[i] + dst_offset, (ggml_bf16_t*)config.up_proj + src_gate_offset, copy_bytes);

                for (size_t col = 0; col < config.hidden_size; col++) {
                  memcpy(
                      temp_down[i] + expert_id * tpc.hidden_size * tpc.intermediate_size + col * tpc.intermediate_size,
                      (ggml_bf16_t*)config.down_proj + expert_id * config.intermediate_size * config.hidden_size +
                          col * config.intermediate_size + i * tpc.intermediate_size,
                      sizeof(ggml_bf16_t) * tpc.intermediate_size);
                }
              },
              nullptr);
        }

        // Set BF16 weight pointers on sub-MOEs for backward
        for (int i = 0; i < tp_count; i++) {
          tps[i]->prepare_bwd(temp_gate[i], temp_up[i], temp_down[i]);
        }

        // free the memory
        for (int i = 0; i < tp_count; i++) {
          delete[] (temp_gate[i]);
          delete[] (temp_up[i]);
          delete[] (temp_down[i]);
        }
      }
    } else if (is_k2_prequantized) {
      // For K2, weights are already int4-packed with scales
      // tp_configs[i] already has all pointers from config (copied in TP_MOE constructor)
      if (tp_count == 1) {
        // No-TP: just call load_weights directly
        pool->dispense_backend()->do_numa_job([this](int numa_id) { tps[numa_id]->load_weights(); });
      } else {
        // TP mode with K2 would need int4-aware partitioning (not implemented yet)
        throw std::runtime_error("K2 pre-quantized mode does not support TP > 1 yet");
      }
    } else if (config.gate_proj != nullptr) {
      if constexpr (T::kSupportsDirectBf16Reload) {
        wait_backward_repack();
        std::vector<int> intermediate_offsets(tp_count);
        int intermediate_offset = 0;
        for (int i = 0; i < tp_count; ++i) {
          const auto& tpc = tp_configs[i];
          if (tpc.hidden_size != config.hidden_size || tpc.expert_num != config.expert_num) {
            throw std::runtime_error("incompatible TP config for direct BF16 reload");
          }
          intermediate_offsets[i] = intermediate_offset;
          intermediate_offset += tpc.intermediate_size;
          tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
        }
        if (intermediate_offset != config.intermediate_size) {
          throw std::runtime_error("TP intermediate slices do not cover the full BF16 weight");
        }

        auto reload_stage_start = profiler_.start();
        pool->dispense_backend()->do_numa_job([&, this](int numa_id) {
          tps[numa_id]->load_forward_weights_from_full_bf16(config.gate_proj, config.up_proj, config.down_proj,
                                                            config.intermediate_size, intermediate_offsets[numa_id]);
        });
        profiler_.record(SFTProfileStage::BaseWeightReloadDirectPack, reload_stage_start);

        if (config.share_backward_bb) {
          for (int i = 0; i < tp_count; ++i) {
            tps[i]->reset_shared_backward_bb_owner();
            tps[i]->mark_backward_weights_unprepared();
          }
        } else {
          reload_stage_start = profiler_.start();
          pool->dispense_backend()->do_numa_job(
              [this](int numa_id) { tps[numa_id]->prepare_backward_weights_from_forward(); });
          profiler_.record(SFTProfileStage::BaseWeightReloadBackwardPack, reload_stage_start);
        }
        if (sft_config.full_weight_packed) {
          config.gate_proj = nullptr;
          config.up_proj = nullptr;
          config.down_proj = nullptr;
          for (int i = 0; i < tp_count; ++i) {
            tps[i]->clear_weight_pointers();
          }
        }
      } else {
        // printf("TP_MOE_SFT: From BF16 with partitioning\n");
        auto reload_stage_start = profiler_.start();

        // Temporary storage for partitioned weights
        std::vector<ggml_bf16_t*> temp_gate(tp_count);
        std::vector<ggml_bf16_t*> temp_up(tp_count);
        std::vector<ggml_bf16_t*> temp_down(tp_count);

        // Step 1: For each NUMA, allocate and copy partitioned weights
        for (int i = 0; i < tp_count; i++) {
          // Use tp_configs[i] instead of tps[i]->config_ (which is protected)
          auto& tpc = tp_configs[i];
          size_t gate_up_elcount = (size_t)tpc.intermediate_size * tpc.hidden_size;

          // Allocate partitioned weight space
          temp_gate[i] = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];
          temp_up[i] = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];
          temp_down[i] = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];

          // Copy partitioned weights
          pool->get_subpool(i)->do_work_stealing_job(
              tpc.expert_num, nullptr,
              [&, i, gate_up_elcount](int expert_id_) {
                size_t expert_id = expert_map(physical_to_logical_map, expert_id_);

                // gate_proj/up_proj: [intermediate_size, hidden_size] - contiguous block slice
                memcpy(temp_gate[i] + expert_id * gate_up_elcount,
                       (ggml_bf16_t*)config.gate_proj + expert_id * config.intermediate_size * config.hidden_size +
                           i * gate_up_elcount,
                       sizeof(ggml_bf16_t) * gate_up_elcount);

                memcpy(temp_up[i] + expert_id * gate_up_elcount,
                       (ggml_bf16_t*)config.up_proj + expert_id * config.intermediate_size * config.hidden_size +
                           i * gate_up_elcount,
                       sizeof(ggml_bf16_t) * gate_up_elcount);

                // down_proj: [hidden_size, intermediate_size] - row-wise slice
                for (size_t col = 0; col < config.hidden_size; col++) {
                  memcpy(
                      temp_down[i] + expert_id * tpc.hidden_size * tpc.intermediate_size + col * tpc.intermediate_size,
                      (ggml_bf16_t*)config.down_proj + expert_id * config.intermediate_size * config.hidden_size +
                          col * config.intermediate_size + i * tpc.intermediate_size,
                      sizeof(ggml_bf16_t) * tpc.intermediate_size);
                }
              },
              nullptr);
        }
        profiler_.record(SFTProfileStage::BaseWeightReloadPartition, reload_stage_start);

        // Step 2: Set weight pointers BEFORE load_weights (Bug #24 fix)
        reload_stage_start = profiler_.start();
        for (int i = 0; i < tp_count; i++) {
          tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
          tps[i]->set_weight_pointers_for_forward(temp_gate[i], temp_up[i], temp_down[i]);
        }

        pool->dispense_backend()->do_numa_job([this](int numa_id) { tps[numa_id]->load_weights(); });
        profiler_.record(SFTProfileStage::BaseWeightReloadForwardPack, reload_stage_start);

        // Step 3: Prepare backward weights (this also clears weight pointers)
        reload_stage_start = profiler_.start();
        for (int i = 0; i < tp_count; i++) {
          if (!config.share_backward_bb) {
            tps[i]->prepare_bwd(temp_gate[i], temp_up[i], temp_down[i]);
          }
        }
        profiler_.record(SFTProfileStage::BaseWeightReloadBackwardPack, reload_stage_start);

        reload_stage_start = profiler_.start();
        for (int i = 0; i < tp_count; i++) {
          delete[] (temp_gate[i]);
          delete[] (temp_up[i]);
          delete[] (temp_down[i]);
        }
        profiler_.record(SFTProfileStage::BaseWeightReloadCleanup, reload_stage_start);
      }
    } else {
      // Other loading methods (from loader or file)
      for (int i = 0; i < tp_count; i++) {
        tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
      }
      run_numa_job_checked("pre-quantized .kt forward weight load",
                           [this](int numa_id) { tps[numa_id]->load_weights(); });

      // Try loading backward weights from disk (.kt files) — parallel across NUMA nodes.
      if (!config.share_backward_bb) {
        run_numa_job_checked("pre-quantized .kt backward weight load",
                             [this](int numa_id) { tps[numa_id]->prepare_bwd(nullptr, nullptr, nullptr); });
      } else {
        printf("  [MEM] share_backward_bb: skipping .kt backward weight load (dynamic repack)\n");
      }
    }

    weights_loaded = true;
  }

  /**
   * @brief Merge results from all NUMA nodes.
   */
  void merge_results(int qlen, void* output) override { merge_results(qlen, output, false); }

  void merge_results(int qlen, void* output, bool incremental) override {
    auto& tp_count_ref = this->tp_count;
    auto& local_output_numa_ref = this->local_output_numa;
    auto& tp_configs_ref = this->tp_configs;

    auto merge_fn = [this, output, incremental, &tp_count_ref, &local_output_numa_ref, &tp_configs_ref](int token_nth) {
      float* merge_to = local_output_numa_ref[0] + token_nth * tp_configs_ref[0].hidden_size;
#if !(defined(__AVX512F__) || defined(KT_ARM_SFT))
      ggml_bf16_t* out_row = (ggml_bf16_t*)output + (size_t)token_nth * config.hidden_size;
      for (int e = 0; e < config.hidden_size; e += 8) {
        __m256 acc = _mm256_loadu_ps(merge_to + e);
        if (incremental) acc = _mm256_add_ps(acc, avx2::load_bf16_to_fp32(out_row + e));
        for (int i = 1; i < tp_count_ref; i++)
          acc = _mm256_add_ps(
              acc, _mm256_loadu_ps(local_output_numa_ref[i] + (size_t)token_nth * tp_configs_ref[i].hidden_size + e));
        _mm256_storeu_ps(merge_to + e, acc);
        avx2::store_fp32_to_bf16(out_row + e, acc);
      }
#else
      if (incremental) {
        for (int e = 0; e < config.hidden_size; e += 32) {
          __m512 x0, x1;
          avx512_32xbf16_to_32xfp32((__m512i*)((ggml_bf16_t*)output + token_nth * config.hidden_size + e), &x0, &x1);
          *((__m512*)(merge_to + e)) = _mm512_add_ps(*((__m512*)(merge_to + e)), x0);
          *((__m512*)(merge_to + e + 16)) = _mm512_add_ps(*((__m512*)(merge_to + e + 16)), x1);
        }
      }
      for (int i = 1; i < tp_count_ref; i++) {
        float* merge_from = local_output_numa_ref[i] + token_nth * tp_configs_ref[i].hidden_size;
        for (int e = 0; e < tp_configs_ref[i].hidden_size; e += 16) {
          *((__m512*)(merge_to + e)) = _mm512_add_ps(*((__m512*)(merge_to + e)), *((__m512*)(merge_from + e)));
        }
      }
      for (int e = 0; e < config.hidden_size; e += 32) {
        __m512 x0 = *(__m512*)(merge_to + e);
        __m512 x1 = *(__m512*)(merge_to + e + 16);
        avx512_32xfp32_to_32xbf16(&x0, &x1, (__m512i*)((ggml_bf16_t*)output + token_nth * config.hidden_size + e));
      }
#endif
    };

    auto pool = config.pool;
    if (qlen < 10) {
      for (int i = 0; i < qlen; i++) merge_fn(i);
    } else {
      pool->do_work_stealing_job(qlen, nullptr, merge_fn, nullptr);
    }
  }

  /**
   * @brief SFT forward pass with NUMA distribution.
   *
   * @param qlen Number of tokens
   * @param k Number of experts per token
   * @param expert_ids Expert indices [qlen, k]
   * @param weights Expert weights [qlen, k]
   * @param input Input tensor [qlen, hidden_size]
   * @param output Output tensor [qlen, hidden_size]
   * @param save_for_backward Whether to save intermediate values for backward
   */
  void forward_sft(int qlen, int k, const int64_t* expert_ids, const float* weights, const void* input, void* output,
                   bool save_for_backward) {
    int qlen_local = qlen;
    forward_sft(&qlen_local, k, expert_ids, weights, input, output, save_for_backward);
  }

  void forward_sft(int* qlen_ptr, int k, const int64_t* expert_ids, const float* weights, const void* input,
                   void* output, bool save_for_backward) {
    SFTProfileScope total_scope(profiler_, SFTProfileStage::TpFwdTotal);
    if (weights_loaded == false) [[unlikely]] {
      throw std::runtime_error("Weights not loaded");
    }

    int qlen = *qlen_ptr;
    auto pool = config.pool;

    // Reset forward timing before computation
    // Reset per-thread counters in each subpool (to accumulate all do_work_stealing_job calls)
    for (int i = 0; i < tp_count; i++) {
    }

    // Run forward on each NUMA node
    auto stage_start = profiler_.start();
    pool->dispense_backend()->do_numa_job([this, qlen, k, expert_ids, input, weights, save_for_backward](int numa_id) {
      tps[numa_id]->forward_sft(qlen, k, expert_ids, weights, input, this->local_output_numa[numa_id],
                                save_for_backward);
    });
    profiler_.record(SFTProfileStage::TpFwdNumaCompute, stage_start);

    // // Collect per-thread timing from all NUMA subpools
    // for (int i = 0; i < tp_count; i++) {
    // }

    // // Print per-thread forward timing

    // Merge results from all NUMA nodes
    stage_start = profiler_.start();
    this->merge_results(qlen, output);
    profiler_.record(SFTProfileStage::TpFwdMerge, stage_start);

    pool->dispense_backend()->do_numa_job([&](int numa_id) {});
  }

  /**
   * @brief Python binding for forward_sft.
   */
  void forward_sft_binding(intptr_t qlen_ptr, int k, intptr_t expert_ids, intptr_t weights, intptr_t input,
                           intptr_t output, bool save_for_backward) {
    forward_sft((int*)qlen_ptr, k, (const int64_t*)expert_ids, (const float*)weights, (const void*)input, (void*)output,
                save_for_backward);
  }

  /**
   * @brief Backward pass with NUMA distribution and gradient partitioning.
   *
   * Bug #21 fix: Gradients containing intermediate_size dimension need to be partitioned
   * for TP mode, similar to how update_lora_weights() partitions weights.
   * - Forward: partition full weights → each NUMA gets partitioned weights
   * - Backward: each NUMA computes partitioned gradients → merge to full gradients
   *
   * Gradients requiring partitioning:
   * - grad_gate_lora_b: [expert_num, intermediate_size, lora_rank] - contiguous slice
   * - grad_up_lora_b: [expert_num, intermediate_size, lora_rank] - contiguous slice
   * - grad_down_lora_a: [expert_num, lora_rank, intermediate_size] - row-wise slice
   *
   * Gradients NOT requiring partitioning:
   * - grad_gate_lora_a: [expert_num, lora_rank, hidden_size]
   * - grad_up_lora_a: [expert_num, lora_rank, hidden_size]
   * - grad_down_lora_b: [expert_num, hidden_size, lora_rank]
   */
  void backward(const void* grad_output, void* grad_input, void* grad_gate_lora_a, void* grad_gate_lora_b,
                void* grad_up_lora_a, void* grad_up_lora_b, void* grad_down_lora_a, void* grad_down_lora_b,
                void* grad_weights, void* grad_gate_proj = nullptr, void* grad_up_proj = nullptr,
                void* grad_down_proj = nullptr, bool accumulate_optimizer_grads = false,
                float optimizer_grad_scale = 1.0f) {
    if constexpr (T::kIsMXFP4Backend) {
      if (grad_gate_proj != nullptr || grad_up_proj != nullptr || grad_down_proj != nullptr) {
        throw std::invalid_argument("MXFP4 SFT does not accept routed-expert base-gradient outputs");
      }
    }
    if constexpr (uses_rawint4_kgroup_weights()) {
      if (grad_gate_proj != nullptr || grad_up_proj != nullptr || grad_down_proj != nullptr) {
        throw std::invalid_argument("RAWINT4 SFT does not accept routed-expert base-gradient outputs");
      }
    }
    SFTProfileScope total_scope(profiler_, SFTProfileStage::TpBwdTotal);
    auto stage_start = profiler_.start();
    auto pool = config.pool;

    // Get full intermediate_size (before TP partitioning)
    int full_intermediate_size = sft_config.intermediate_size;
    int expert_num = config.expert_num;
    int lora_rank = sft_config.lora_rank;
    int hidden_size = config.hidden_size;
    int qlen = tps[0]->get_cache_qlen();  // Get qlen from cache

    int k = sft_config.num_experts_per_tok;
    const bool need_grad_weights = (grad_weights != nullptr);
    bool need_base_weight_grad = false;
    if (sft_config.full_weight_packed) {
      int registered_parts = 0;
      for (int i = 0; i < tp_count; ++i) {
        const bool has_any = packed_grad_gate_ptrs_[i] != nullptr || packed_grad_up_ptrs_[i] != nullptr ||
                             packed_grad_down_ptrs_[i] != nullptr;
        const bool has_all = packed_grad_gate_ptrs_[i] != nullptr && packed_grad_up_ptrs_[i] != nullptr &&
                             packed_grad_down_ptrs_[i] != nullptr;
        if (has_any && !has_all) {
          throw std::runtime_error("full_weight_packed: all three packed grad pointers must be non-null on tp_part=" +
                                   std::to_string(i));
        }
        if (has_all) ++registered_parts;
      }
      if (registered_parts != tp_count) {
        throw std::runtime_error(
            "full_weight_packed requires set_packed_grad_buffers() to be called for all tp_parts before backward");
      }
      need_base_weight_grad = sft_config.full_weight_grad;
    } else {
      need_base_weight_grad = sft_config.full_weight_grad && grad_gate_proj != nullptr && grad_up_proj != nullptr &&
                              grad_down_proj != nullptr;
    }
    const bool need_lora_weight_grad = !kSkipLoRA && lora_rank > 0 && grad_gate_lora_a != nullptr &&
                                       grad_gate_lora_b != nullptr && grad_up_lora_a != nullptr &&
                                       grad_up_lora_b != nullptr && grad_down_lora_a != nullptr &&
                                       grad_down_lora_b != nullptr;

    // SkipLoRA: zero out lora_rank to skip all LoRA buffer allocations
    if constexpr (kSkipLoRA) lora_rank = 0;

    bool use_external_workspace = false;
    bool partials_overwrite = false;
    if constexpr (requires(const T& t) {
                    t.backward_workspace_v2_enabled();
                    t.backward_partials_overwrite_enabled();
                    t.backward_workspace_bytes(0);
                  }) {
      use_external_workspace = tps[0]->backward_workspace_v2_enabled();
      partials_overwrite = use_external_workspace && tps[0]->backward_partials_overwrite_enabled();
    }

    // Snapshot active expert metadata before dispatch (cache is popped inside backward())
    int active_count = tps[0]->get_cache_activated_expert_count();
    std::vector<int> active_expert_map(active_count);
    if (active_count > 0) {
      std::memcpy(active_expert_map.data(), tps[0]->get_cache_expert_id_map(), active_count * sizeof(int));
    }
    profiler_.record_workload(static_cast<uint64_t>(qlen), static_cast<uint64_t>(qlen) * k,
                              static_cast<uint64_t>(active_count));

    // =====================================================================
    // Allocate per-TP temporary buffers.
    //
    // New contract:
    //   Copy-type grads (gate_lora_b, up_lora_b, down_lora_a):
    //     Kernel writes directly to final output tensor TP slices — no per-TP partial buffer.
    //   Reduce-type grads (gate_lora_a, up_lora_a, down_lora_b):
    //     Per-TP sparse FP32 partial buffers scoped to active_count experts.
    //   grad_input, grad_weights: per-TP partial buffers as before.
    // =====================================================================
    const size_t lora_a_sparse_elems = (size_t)active_count * (size_t)lora_rank * (size_t)hidden_size;
    const size_t down_b_sparse_elems = (size_t)active_count * (size_t)hidden_size * (size_t)lora_rank;

    std::vector<size_t> clear_bytes(tp_count, 0);
    std::vector<size_t> kernel_workspace_bytes(tp_count, 0);
    for (int i = 0; i < tp_count; i++) {
      const size_t grad_input_elems = (size_t)qlen * (size_t)hidden_size;
      const size_t grad_weights_elems = need_grad_weights ? ((size_t)qlen * (size_t)k) : 0;

      const size_t lora_a_sparse_bytes = lora_a_sparse_elems * sizeof(float);
      const size_t down_b_sparse_bytes = down_b_sparse_elems * sizeof(float);
      const size_t grad_input_bytes = grad_input_elems * sizeof(ggml_bf16_t);
      const size_t grad_weights_bytes = grad_weights_elems * sizeof(float);

      size_t required = 0;
      required += round_up(lora_a_sparse_bytes, kAmxAlignment) * 2;  // gate_lora_a + up_lora_a (sparse FP32)
      required += round_up(down_b_sparse_bytes, kAmxAlignment);      // down_lora_b (sparse FP32)
      required += round_up(grad_input_bytes, kAmxAlignment);
      if (need_grad_weights) {
        required += round_up(grad_weights_bytes, kAmxAlignment);
      }
      if constexpr (requires(const T& t) { t.backward_workspace_bytes(0); }) {
        if (use_external_workspace) {
          kernel_workspace_bytes[i] = tps[i]->backward_workspace_bytes(qlen);
          required += round_up(kernel_workspace_bytes[i], kAmxAlignment);
        }
      }

      alloc_or_resize_backward_pool(i, required);

      auto* base = static_cast<uint8_t*>(backward_temp_pools_[i]);
      size_t offset = 0;
      auto slice = [&](size_t bytes) -> void* {
        if (bytes == 0) return nullptr;
        void* ptr = base + offset;
        offset += round_up(bytes, kAmxAlignment);
        return ptr;
      };

      // Sparse FP32 partials for reduce-type grads
      part_grad_gate_lora_a_[i] = (ggml_bf16_t*)slice(lora_a_sparse_bytes);  // reuse pointer, actually float*
      part_grad_up_lora_a_[i] = (ggml_bf16_t*)slice(lora_a_sparse_bytes);
      part_grad_down_lora_a_[i] = (ggml_bf16_t*)slice(down_b_sparse_bytes);  // reuse for down_lora_b FP32
      // Copy-type grads: no per-TP buffer needed
      part_grad_gate_lora_b_[i] = nullptr;
      part_grad_up_lora_b_[i] = nullptr;
      // grad_input and grad_weights: per-TP as before
      part_grad_input_[i] = (ggml_bf16_t*)slice(grad_input_bytes);
      part_grad_weights_[i] = need_grad_weights ? (float*)slice(grad_weights_bytes) : nullptr;
      clear_bytes[i] = partials_overwrite ? 0 : offset;
      part_kernel_workspace_[i] = slice(kernel_workspace_bytes[i]);
      part_kernel_workspace_bytes_[i] = kernel_workspace_bytes[i];
    }

    // Parallel memset for per-TP partials and persistent optimizer gradients.
    struct ClearSeg {
      uint8_t* ptr;
      size_t len;
    };
    std::vector<ClearSeg> clear_segs;
    clear_segs.reserve((size_t)tp_count * 8);

    constexpr size_t kChunkBytes = 2 * 1024 * 1024;

    // Zero per-TP sparse partial pools
    for (int tp_idx = 0; tp_idx < tp_count; tp_idx++) {
      if (!backward_temp_pools_[tp_idx] || clear_bytes[tp_idx] == 0) continue;
      uint8_t* base = static_cast<uint8_t*>(backward_temp_pools_[tp_idx]);
      size_t total = clear_bytes[tp_idx];
      for (size_t off = 0; off < total; off += kChunkBytes) {
        size_t len = std::min(kChunkBytes, total - off);
        clear_segs.push_back(ClearSeg{base + off, len});
      }
    }

    size_t optimizer_grad_clear_bytes = 0;
    const bool supports_authoritative_base_grads =
        sft_config.authoritative_optimizer_grads && T::kSupportsAuthoritativeBaseGrads && config.num_gpu_experts == 0;
    const bool supports_authoritative_lora_grads =
        sft_config.authoritative_optimizer_grads && T::kSupportsAuthoritativeLoraGrads && config.num_gpu_experts == 0;
    const bool has_authoritative_base_grads = supports_authoritative_base_grads && need_base_weight_grad;
    const bool has_authoritative_lora_grads = supports_authoritative_lora_grads && need_lora_weight_grad;
    const bool has_authoritative_optimizer_grads = has_authoritative_base_grads || has_authoritative_lora_grads;
    const std::array<void*, 9> current_optimizer_grad_ptrs = {
        (has_authoritative_base_grads && !sft_config.full_weight_packed) ? grad_gate_proj : nullptr,
        (has_authoritative_base_grads && !sft_config.full_weight_packed) ? grad_up_proj : nullptr,
        (has_authoritative_base_grads && !sft_config.full_weight_packed) ? grad_down_proj : nullptr,
        has_authoritative_lora_grads ? grad_gate_lora_a : nullptr,
        has_authoritative_lora_grads ? grad_gate_lora_b : nullptr,
        has_authoritative_lora_grads ? grad_up_lora_a : nullptr,
        has_authoritative_lora_grads ? grad_up_lora_b : nullptr,
        has_authoritative_lora_grads ? grad_down_lora_a : nullptr,
        has_authoritative_lora_grads ? grad_down_lora_b : nullptr,
    };
    std::vector<void*> current_packed_grad_ptrs;
    if (sft_config.full_weight_packed && has_authoritative_base_grads) {
      current_packed_grad_ptrs.reserve(static_cast<size_t>(tp_count) * 3);
      for (int i = 0; i < tp_count; ++i) {
        current_packed_grad_ptrs.push_back(packed_grad_gate_ptrs_[i]);
        current_packed_grad_ptrs.push_back(packed_grad_up_ptrs_[i]);
        current_packed_grad_ptrs.push_back(packed_grad_down_ptrs_[i]);
      }
    }
    const bool optimizer_grad_pointers_unchanged =
        (current_optimizer_grad_ptrs == optimizer_grad_output_ptrs_) &&
        (!sft_config.full_weight_packed || current_packed_grad_ptrs == packed_grad_output_ptrs_);
    const bool force_optimizer_grad_initialization =
        has_authoritative_optimizer_grads &&
        (!optimizer_grad_outputs_initialized_ || !optimizer_grad_pointers_unchanged);
    // If C++ state was invalidated by a failed invocation, clearing and
    // overwriting is the only safe recovery; never accumulate into unknown data.
    const bool effective_accumulate_optimizer_grads =
        has_authoritative_optimizer_grads && accumulate_optimizer_grads && !force_optimizer_grad_initialization;

    if (has_authoritative_optimizer_grads) {
      profiler_.record_ns(effective_accumulate_optimizer_grads ? SFTProfileStage::TpBwdOptimizerGradAccumulate
                                                               : SFTProfileStage::TpBwdOptimizerGradOverwrite,
                          0);
      // Mark invalid before dispatch. State is committed only after all NUMA
      // work and TP merges complete successfully.
      optimizer_grad_outputs_initialized_ = false;
    }

    auto append_clear_segments = [&](void* ptr, size_t offset, size_t bytes) {
      if (ptr == nullptr || bytes == 0) return;
      auto* base = static_cast<uint8_t*>(ptr) + offset;
      for (size_t off = 0; off < bytes; off += kChunkBytes) {
        size_t len = std::min(kChunkBytes, bytes - off);
        clear_segs.push_back(ClearSeg{base + off, len});
      }
      optimizer_grad_clear_bytes += bytes;
    };

    std::vector<uint8_t> current_active_mask(expert_num, 0);
    for (int expert_idx : active_expert_map) {
      if (expert_idx >= 0 && expert_idx < expert_num) current_active_mask[expert_idx] = 1;
    }

    const size_t base_expert_bytes = (size_t)full_intermediate_size * hidden_size * sizeof(ggml_bf16_t);
    const size_t base_grad_bytes = (size_t)expert_num * base_expert_bytes;
    if (need_base_weight_grad) {
      if (sft_config.full_weight_packed) {
        if constexpr (T::kSupportsDirectBf16Reload && !T::kSkipLoRA) {
          for (int tp_idx = 0; tp_idx < tp_count; ++tp_idx) {
            const size_t gate_eb = tps[tp_idx]->forward_weight_expert_bytes_for(0);
            const size_t up_eb = tps[tp_idx]->forward_weight_expert_bytes_for(1);
            const size_t down_eb = tps[tp_idx]->forward_weight_expert_bytes_for(2);
            if (!supports_authoritative_base_grads || force_optimizer_grad_initialization) {
              append_clear_segments(packed_grad_gate_ptrs_[tp_idx], 0, static_cast<size_t>(expert_num) * gate_eb);
              append_clear_segments(packed_grad_up_ptrs_[tp_idx], 0, static_cast<size_t>(expert_num) * up_eb);
              append_clear_segments(packed_grad_down_ptrs_[tp_idx], 0, static_cast<size_t>(expert_num) * down_eb);
            } else if (!effective_accumulate_optimizer_grads) {
              for (int expert_idx : optimizer_grad_window_active_experts_) {
                if (expert_idx < 0 || expert_idx >= expert_num || current_active_mask[expert_idx]) continue;
                append_clear_segments(packed_grad_gate_ptrs_[tp_idx], static_cast<size_t>(expert_idx) * gate_eb,
                                      gate_eb);
                append_clear_segments(packed_grad_up_ptrs_[tp_idx], static_cast<size_t>(expert_idx) * up_eb, up_eb);
                append_clear_segments(packed_grad_down_ptrs_[tp_idx], static_cast<size_t>(expert_idx) * down_eb,
                                      down_eb);
              }
            }
          }
        }
      } else if (!supports_authoritative_base_grads || force_optimizer_grad_initialization) {
        append_clear_segments(grad_gate_proj, 0, base_grad_bytes);
        append_clear_segments(grad_up_proj, 0, base_grad_bytes);
        append_clear_segments(grad_down_proj, 0, base_grad_bytes);
      } else if (!effective_accumulate_optimizer_grads) {
        // Active experts are overwritten by dWeight. Only experts that were
        // active in the previous optimizer window and are absent now are stale.
        for (int expert_idx : optimizer_grad_window_active_experts_) {
          if (expert_idx < 0 || expert_idx >= expert_num || current_active_mask[expert_idx]) continue;
          const size_t offset = static_cast<size_t>(expert_idx) * base_expert_bytes;
          append_clear_segments(grad_gate_proj, offset, base_expert_bytes);
          append_clear_segments(grad_up_proj, offset, base_expert_bytes);
          append_clear_segments(grad_down_proj, offset, base_expert_bytes);
        }
      }
    }

    if (has_authoritative_lora_grads) {
      const std::array<void*, 6> lora_ptrs = {grad_gate_lora_a, grad_gate_lora_b, grad_up_lora_a,
                                              grad_up_lora_b,   grad_down_lora_a, grad_down_lora_b};
      const std::array<size_t, 6> lora_expert_bytes = {
          (size_t)lora_rank * hidden_size * sizeof(ggml_bf16_t),
          (size_t)full_intermediate_size * lora_rank * sizeof(ggml_bf16_t),
          (size_t)lora_rank * hidden_size * sizeof(ggml_bf16_t),
          (size_t)full_intermediate_size * lora_rank * sizeof(ggml_bf16_t),
          (size_t)lora_rank * full_intermediate_size * sizeof(ggml_bf16_t),
          (size_t)hidden_size * lora_rank * sizeof(ggml_bf16_t),
      };
      if (force_optimizer_grad_initialization) {
        for (size_t output_idx = 0; output_idx < lora_ptrs.size(); ++output_idx) {
          append_clear_segments(lora_ptrs[output_idx], 0, (size_t)expert_num * lora_expert_bytes[output_idx]);
        }
      } else if (!effective_accumulate_optimizer_grads) {
        // LoRA kernels use BF16 read-modify-write, so retire every expert from
        // the previous window before the first microbatch of the new window.
        for (int expert_idx : optimizer_grad_window_active_experts_) {
          if (expert_idx < 0 || expert_idx >= expert_num) continue;
          for (size_t output_idx = 0; output_idx < lora_ptrs.size(); ++output_idx) {
            append_clear_segments(lora_ptrs[output_idx], (size_t)expert_idx * lora_expert_bytes[output_idx],
                                  lora_expert_bytes[output_idx]);
          }
        }
      }
    }

    pool->do_work_stealing_job((int)clear_segs.size(), nullptr,
                               [&](int seg_idx) {
                                 const auto& seg = clear_segs[(size_t)seg_idx];
                                 std::memset(seg.ptr, 0, seg.len);
                               },
                               nullptr);
    size_t partial_clear_bytes = 0;
    for (size_t bytes : clear_bytes) partial_clear_bytes += bytes;
    profiler_.record_bytes(SFTProfileStage::TpBwdBufferClear, partial_clear_bytes + optimizer_grad_clear_bytes);
    profiler_.record_bytes(SFTProfileStage::TpBwdOptimizerGradLazyClear, optimizer_grad_clear_bytes);
    profiler_.record(SFTProfileStage::TpBwdBufferClear, stage_start);

    // Compute TP-slice pointers for copy-type direct writes
    // Each TP writes to its own I-slice of the final output tensor
    std::vector<ggml_bf16_t*> tp_gate_b_ptr(tp_count, nullptr);
    std::vector<ggml_bf16_t*> tp_up_b_ptr(tp_count, nullptr);
    std::vector<ggml_bf16_t*> tp_down_a_ptr(tp_count, nullptr);
    std::vector<float*> tp_fp32_down_b(tp_count, nullptr);
    std::vector<float*> tp_fp32_gate_a(tp_count, nullptr);
    std::vector<float*> tp_fp32_up_a(tp_count, nullptr);
    std::vector<ggml_bf16_t*> tp_grad_gate_proj(tp_count, nullptr);
    std::vector<ggml_bf16_t*> tp_grad_up_proj(tp_count, nullptr);
    std::vector<ggml_bf16_t*> tp_grad_down_proj(tp_count, nullptr);

    if constexpr (!kSkipLoRA) {
      if (need_lora_weight_grad) {
        int tp_offset = 0;
        for (int i = 0; i < tp_count; i++) {
          // Copy-type: pointer into final tensor at this TP's I-slice
          tp_gate_b_ptr[i] = (ggml_bf16_t*)grad_gate_lora_b + (size_t)tp_offset * lora_rank;
          tp_up_b_ptr[i] = (ggml_bf16_t*)grad_up_lora_b + (size_t)tp_offset * lora_rank;
          tp_down_a_ptr[i] = (ggml_bf16_t*)grad_down_lora_a + tp_offset;  // row-wise, offset added per-row

          // Reduce-type: sparse FP32 partials (reinterpret from part_grad pointers)
          tp_fp32_down_b[i] = (float*)part_grad_down_lora_a_[i];  // reused slot for down_lora_b FP32
          tp_fp32_gate_a[i] = (float*)part_grad_gate_lora_a_[i];
          tp_fp32_up_a[i] = (float*)part_grad_up_lora_a_[i];

          tp_offset += tp_configs[i].intermediate_size;
        }
      }
    }

    int tp_offset = 0;
    for (int i = 0; i < tp_count; i++) {
      if (need_base_weight_grad) {
        if (sft_config.full_weight_packed) {
          tp_grad_gate_proj[i] = static_cast<ggml_bf16_t*>(packed_grad_gate_ptrs_[i]);
          tp_grad_up_proj[i] = static_cast<ggml_bf16_t*>(packed_grad_up_ptrs_[i]);
          tp_grad_down_proj[i] = static_cast<ggml_bf16_t*>(packed_grad_down_ptrs_[i]);
        } else {
          tp_grad_gate_proj[i] = static_cast<ggml_bf16_t*>(grad_gate_proj) + (size_t)tp_offset * hidden_size;
          tp_grad_up_proj[i] = static_cast<ggml_bf16_t*>(grad_up_proj) + (size_t)tp_offset * hidden_size;
          tp_grad_down_proj[i] = static_cast<ggml_bf16_t*>(grad_down_proj) + tp_offset;
        }
      }
      tp_offset += tp_configs[i].intermediate_size;
    }
    if (tp_offset != full_intermediate_size) {
      throw std::runtime_error("TP intermediate_size slices do not cover the full intermediate_size");
    }

    // Run backward on each NUMA node
    stage_start = profiler_.start();
    run_numa_job_checked("SFT backward", [&](int numa_id) {
      if constexpr (requires(T& t) {
                      t.backward_with_workspace(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                                                nullptr, 0, nullptr, nullptr, nullptr, nullptr, size_t{0}, false, 1.0f);
                    }) {
        if (use_external_workspace) {
          tps[numa_id]->backward_with_workspace(
              grad_output, part_grad_input_[numa_id], nullptr, tp_gate_b_ptr[numa_id], nullptr, tp_up_b_ptr[numa_id],
              tp_down_a_ptr[numa_id], nullptr, part_grad_weights_[numa_id], full_intermediate_size,
              tp_fp32_down_b[numa_id], tp_fp32_gate_a[numa_id], tp_fp32_up_a[numa_id], part_kernel_workspace_[numa_id],
              part_kernel_workspace_bytes_[numa_id], effective_accumulate_optimizer_grads, optimizer_grad_scale);
          return;
        }
      }
      tps[numa_id]->backward(grad_output, part_grad_input_[numa_id],
                             // reduce-type: BF16 pointer unused (FP32 sparse used instead)
                             nullptr,                /* grad_gate_lora_a — unused, FP32 path below */
                             tp_gate_b_ptr[numa_id], /* copy-type: direct write to final tensor */
                             nullptr,                /* grad_up_lora_a — unused */
                             tp_up_b_ptr[numa_id],   /* copy-type: direct write */
                             tp_down_a_ptr[numa_id], /* copy-type: direct write */
                             nullptr,                /* grad_down_lora_b — unused, FP32 path below */
                             part_grad_weights_[numa_id], full_intermediate_size, tp_fp32_down_b[numa_id],
                             tp_fp32_gate_a[numa_id], tp_fp32_up_a[numa_id], tp_grad_gate_proj[numa_id],
                             tp_grad_up_proj[numa_id], tp_grad_down_proj[numa_id], effective_accumulate_optimizer_grads,
                             optimizer_grad_scale);
    });
    profiler_.record(SFTProfileStage::TpBwdNumaCompute, stage_start);

    // // Collect per-thread timing from all NUMA subpools
    // for (int i = 0; i < tp_count; i++) {
    // }

    // // Print per-thread backward timing

    // // Print expert token distribution for load balancing analysis
    // {
    //   std::vector<int> all_tokens;
    //   for (int i = 0; i < tp_count; i++) {
    //     const auto& tokens = tps[i]->get_expert_token_distribution();
    //     all_tokens.insert(all_tokens.end(), tokens.begin(), tokens.end());
    //   }
    //   if (!all_tokens.empty()) {
    //     int max_t = *std::max_element(all_tokens.begin(), all_tokens.end());
    //     int min_t = *std::min_element(all_tokens.begin(), all_tokens.end());
    //     int sum_t = std::accumulate(all_tokens.begin(), all_tokens.end(), 0);
    //     fprintf(stderr, "  expert tokens (%zu): ", all_tokens.size());
    //     for (int t : all_tokens) fprintf(stderr, "%d ", t);
    //     fprintf(stderr, "(max=%d min=%d avg=%.1f)\n", max_t, min_t, (float)sum_t / all_tokens.size());
    //   }
    // }

    // Bug #22 fix: Merge grad_input from all NUMA nodes (sum them together)
    stage_start = profiler_.start();
    {
      auto* out = (ggml_bf16_t*)grad_input;
      pool->do_work_stealing_job(
          qlen, nullptr,
          [&](int token_id) {
            const ggml_bf16_t* src0 = part_grad_input_[0] + (size_t)token_id * hidden_size;
            const ggml_bf16_t* src1 = (tp_count > 1) ? (part_grad_input_[1] + (size_t)token_id * hidden_size) : nullptr;
            const ggml_bf16_t* src2 = (tp_count > 2) ? (part_grad_input_[2] + (size_t)token_id * hidden_size) : nullptr;
            const ggml_bf16_t* src3 = (tp_count > 3) ? (part_grad_input_[3] + (size_t)token_id * hidden_size) : nullptr;

            ggml_bf16_t* dst = out + (size_t)token_id * hidden_size;

            int h = 0;
#if (defined(__AVX512F__) || defined(KT_ARM_SFT))
            for (; h + 32 <= hidden_size; h += 32) {
              __m512 sum0, sum1;
              avx512_32xbf16_to_32xfp32((__m512i*)(src0 + h), &sum0, &sum1);
              if (src1) {
                __m512 x0, x1;
                avx512_32xbf16_to_32xfp32((__m512i*)(src1 + h), &x0, &x1);
                sum0 = _mm512_add_ps(sum0, x0);
                sum1 = _mm512_add_ps(sum1, x1);
              }
              if (src2) {
                __m512 x0, x1;
                avx512_32xbf16_to_32xfp32((__m512i*)(src2 + h), &x0, &x1);
                sum0 = _mm512_add_ps(sum0, x0);
                sum1 = _mm512_add_ps(sum1, x1);
              }
              if (src3) {
                __m512 x0, x1;
                avx512_32xbf16_to_32xfp32((__m512i*)(src3 + h), &x0, &x1);
                sum0 = _mm512_add_ps(sum0, x0);
                sum1 = _mm512_add_ps(sum1, x1);
              }
              avx512_32xfp32_to_32xbf16(&sum0, &sum1, (__m512i*)(dst + h));
            }
#endif

            for (; h < hidden_size; h++) {
              float sum = GGML_BF16_TO_FP32(src0[h]);
              if (src1) sum += GGML_BF16_TO_FP32(src1[h]);
              if (src2) sum += GGML_BF16_TO_FP32(src2[h]);
              if (src3) sum += GGML_BF16_TO_FP32(src3[h]);
              dst[h] = GGML_FP32_TO_BF16(sum);
            }
          },
          nullptr);
    }
    profiler_.record(SFTProfileStage::TpBwdGradInputMerge, stage_start);

    // Merge reduce-type LoRA gradients: sparse FP32 sum across TPs → BF16 final output
    // Copy-type grads (gate/up_lora_b, down_lora_a) were written directly — no merge needed.
    stage_start = profiler_.start();
    if constexpr (!kSkipLoRA) {
      if (need_lora_weight_grad) {
        // Sparse merge for gate_lora_a, up_lora_a: [active_count, r, H] FP32 → [E, r, H] BF16
        {
          const int sparse_rows = active_count * lora_rank;  // e.g. 10*8=80 vs 4096
          auto* out_gate_a = (ggml_bf16_t*)grad_gate_lora_a;
          auto* out_up_a = (ggml_bf16_t*)grad_up_lora_a;
          pool->do_work_stealing_job(
              sparse_rows, nullptr,
              [&](int sparse_row_id) {
                int task = sparse_row_id / lora_rank;
                int r = sparse_row_id % lora_rank;
                int expert_idx = active_expert_map[task];
                size_t src_base = ((size_t)task * lora_rank + r) * hidden_size;
                size_t dst_base = ((size_t)expert_idx * lora_rank + r) * hidden_size;

                ggml_bf16_t* gd = out_gate_a + dst_base;
                ggml_bf16_t* ud = out_up_a + dst_base;

                int h = 0;
#if (defined(__AVX512F__) || defined(KT_ARM_SFT))
                for (; h + 32 <= hidden_size; h += 32) {
                  __m512 gs0 = _mm512_loadu_ps((const float*)tp_fp32_gate_a[0] + src_base + h);
                  __m512 gs1 = _mm512_loadu_ps((const float*)tp_fp32_gate_a[0] + src_base + h + 16);
                  __m512 us0 = _mm512_loadu_ps((const float*)tp_fp32_up_a[0] + src_base + h);
                  __m512 us1 = _mm512_loadu_ps((const float*)tp_fp32_up_a[0] + src_base + h + 16);
                  for (int tp = 1; tp < tp_count; tp++) {
                    gs0 = _mm512_add_ps(gs0, _mm512_loadu_ps((const float*)tp_fp32_gate_a[tp] + src_base + h));
                    gs1 = _mm512_add_ps(gs1, _mm512_loadu_ps((const float*)tp_fp32_gate_a[tp] + src_base + h + 16));
                    us0 = _mm512_add_ps(us0, _mm512_loadu_ps((const float*)tp_fp32_up_a[tp] + src_base + h));
                    us1 = _mm512_add_ps(us1, _mm512_loadu_ps((const float*)tp_fp32_up_a[tp] + src_base + h + 16));
                  }
                  // Authoritative BF16 buffers persist across microbatches. Legacy
                  // backends keep their original reduce-merge overwrite semantics.
                  if (supports_authoritative_lora_grads) {
                    __m512 old_gs0, old_gs1, old_us0, old_us1;
                    avx512_32xbf16_to_32xfp32((__m512i*)(gd + h), &old_gs0, &old_gs1);
                    avx512_32xbf16_to_32xfp32((__m512i*)(ud + h), &old_us0, &old_us1);
                    gs0 = _mm512_add_ps(gs0, old_gs0);
                    gs1 = _mm512_add_ps(gs1, old_gs1);
                    us0 = _mm512_add_ps(us0, old_us0);
                    us1 = _mm512_add_ps(us1, old_us1);
                  }
                  avx512_32xfp32_to_32xbf16(&gs0, &gs1, (__m512i*)(gd + h));
                  avx512_32xfp32_to_32xbf16(&us0, &us1, (__m512i*)(ud + h));
                }
#endif

                for (; h < hidden_size; h++) {
                  float gs = ((const float*)tp_fp32_gate_a[0])[src_base + h];
                  float us = ((const float*)tp_fp32_up_a[0])[src_base + h];
                  for (int tp = 1; tp < tp_count; tp++) {
                    gs += ((const float*)tp_fp32_gate_a[tp])[src_base + h];
                    us += ((const float*)tp_fp32_up_a[tp])[src_base + h];
                  }
                  if (supports_authoritative_lora_grads) {
                    gs += GGML_BF16_TO_FP32(gd[h]);
                    us += GGML_BF16_TO_FP32(ud[h]);
                  }
                  gd[h] = GGML_FP32_TO_BF16(gs);
                  ud[h] = GGML_FP32_TO_BF16(us);
                }
              },
              nullptr);
        }

        // Sparse merge for down_lora_b: [active_count, H, r] FP32 → [E, H, r] BF16
        {
          const int sparse_rows = active_count;  // one task per active expert
          auto* out_down_b = (ggml_bf16_t*)grad_down_lora_b;
          pool->do_work_stealing_job(
              sparse_rows, nullptr,
              [&](int task) {
                int expert_idx = active_expert_map[task];
                size_t src_expert_base = (size_t)task * hidden_size * lora_rank;
                size_t dst_expert_base = (size_t)expert_idx * hidden_size * lora_rank;

                for (int hh = 0; hh < hidden_size; hh++) {
                  size_t src_row = src_expert_base + (size_t)hh * lora_rank;
                  size_t dst_row = dst_expert_base + (size_t)hh * lora_rank;
                  for (int r = 0; r < lora_rank; r++) {
                    float sum = ((const float*)tp_fp32_down_b[0])[src_row + r];
                    for (int tp = 1; tp < tp_count; tp++) {
                      sum += ((const float*)tp_fp32_down_b[tp])[src_row + r];
                    }
                    if (supports_authoritative_lora_grads) {
                      sum += GGML_BF16_TO_FP32(out_down_b[dst_row + r]);
                    }
                    out_down_b[dst_row + r] = GGML_FP32_TO_BF16(sum);
                  }
                }
              },
              nullptr);
        }
      }
    }  // if constexpr (!kSkipLoRA)
    profiler_.record(SFTProfileStage::TpBwdLoraMerge, stage_start);

    // Merge grad_weights from all NUMA nodes (sum them together)
    // Each NUMA computes partial grad_weights based on its down_output partition
    stage_start = profiler_.start();
    if (grad_weights != nullptr) {
      float* out_grad_weights = (float*)grad_weights;
      const size_t total = (size_t)qlen * (size_t)k;
      constexpr size_t kBlock = 4096;
      const int tasks = (int)((total + kBlock - 1) / kBlock);
      pool->do_work_stealing_job(
          tasks, nullptr,
          [&](int task_id) {
            const size_t begin = (size_t)task_id * kBlock;
            size_t end = begin + kBlock;
            if (end > total) end = total;

            const float* s0 = part_grad_weights_[0];
            const float* s1 = (tp_count > 1) ? part_grad_weights_[1] : nullptr;
            const float* s2 = (tp_count > 2) ? part_grad_weights_[2] : nullptr;
            const float* s3 = (tp_count > 3) ? part_grad_weights_[3] : nullptr;

            size_t i = begin;
#if (defined(__AVX512F__) || defined(KT_ARM_SFT))
            for (; i + 16 <= end; i += 16) {
              __m512 v = _mm512_loadu_ps(s0 + i);
              if (s1) v = _mm512_add_ps(v, _mm512_loadu_ps(s1 + i));
              if (s2) v = _mm512_add_ps(v, _mm512_loadu_ps(s2 + i));
              if (s3) v = _mm512_add_ps(v, _mm512_loadu_ps(s3 + i));
              _mm512_storeu_ps(out_grad_weights + i, v);
            }
#endif

            for (; i < end; i++) {
              float sum = s0[i];
              if (s1) sum += s1[i];
              if (s2) sum += s2[i];
              if (s3) sum += s3[i];
              out_grad_weights[i] = sum;
            }
          },
          nullptr);
    }
    profiler_.record(SFTProfileStage::TpBwdRouterGradMerge, stage_start);

    pool->dispense_backend()->do_numa_job([&](int numa_id) {});

    if (has_authoritative_optimizer_grads) {
      if (effective_accumulate_optimizer_grads) {
        std::vector<uint8_t> window_mask(expert_num, 0);
        for (int expert_idx : optimizer_grad_window_active_experts_) {
          if (expert_idx >= 0 && expert_idx < expert_num) window_mask[expert_idx] = 1;
        }
        for (int expert_idx : active_expert_map) {
          if (expert_idx >= 0 && expert_idx < expert_num) window_mask[expert_idx] = 1;
        }
        optimizer_grad_window_active_experts_.clear();
        for (int expert_idx = 0; expert_idx < expert_num; ++expert_idx) {
          if (window_mask[expert_idx]) optimizer_grad_window_active_experts_.push_back(expert_idx);
        }
      } else {
        optimizer_grad_window_active_experts_ = active_expert_map;
        std::sort(optimizer_grad_window_active_experts_.begin(), optimizer_grad_window_active_experts_.end());
        optimizer_grad_window_active_experts_.erase(
            std::unique(optimizer_grad_window_active_experts_.begin(), optimizer_grad_window_active_experts_.end()),
            optimizer_grad_window_active_experts_.end());
      }
      optimizer_grad_output_ptrs_ = current_optimizer_grad_ptrs;
      if (sft_config.full_weight_packed) {
        packed_grad_output_ptrs_ = current_packed_grad_ptrs;
      }
      optimizer_grad_outputs_initialized_ = true;
    }
  }

  /**
   * @brief Python binding for backward.
   */
  void backward_binding(intptr_t grad_output, intptr_t grad_input, intptr_t grad_gate_lora_a, intptr_t grad_gate_lora_b,
                        intptr_t grad_up_lora_a, intptr_t grad_up_lora_b, intptr_t grad_down_lora_a,
                        intptr_t grad_down_lora_b, intptr_t grad_weights, intptr_t grad_gate_proj,
                        intptr_t grad_up_proj, intptr_t grad_down_proj, bool accumulate_optimizer_grads = false,
                        float optimizer_grad_scale = 1.0f) {
    backward((const void*)grad_output, (void*)grad_input, (void*)grad_gate_lora_a, (void*)grad_gate_lora_b,
             (void*)grad_up_lora_a, (void*)grad_up_lora_b, (void*)grad_down_lora_a, (void*)grad_down_lora_b,
             (void*)grad_weights, (void*)grad_gate_proj, (void*)grad_up_proj, (void*)grad_down_proj,
             accumulate_optimizer_grads, optimizer_grad_scale);
  }

  /**
   * @brief Update LoRA weight pointers on all NUMA nodes.
   *
   * Bug #19 fix: LoRA weights containing intermediate_size dimension need to be partitioned
   * for TP mode, similar to how Bug #8 fixed base weight partitioning.
   *
   * Weights requiring partitioning (contain intermediate_size dimension):
   * - gate_lora_b: [expert_num, intermediate_size, lora_rank] -> slice by intermediate_size
   * - up_lora_b:   [expert_num, intermediate_size, lora_rank] -> slice by intermediate_size
   * - down_lora_a: [expert_num, lora_rank, intermediate_size] -> slice by intermediate_size (row-wise)
   *
   * Weights NOT requiring partitioning:
   * - gate_lora_a: [expert_num, lora_rank, hidden_size]
   * - up_lora_a:   [expert_num, lora_rank, hidden_size]
   * - down_lora_b: [expert_num, hidden_size, lora_rank]
   */
  void update_lora_weights(void* gate_lora_a, void* gate_lora_b, void* up_lora_a, void* up_lora_b, void* down_lora_a,
                           void* down_lora_b) {
    if constexpr (kSkipLoRA) return;  // No LoRA weights to update in SkipLoRA mode
    int full_intermediate_size = sft_config.intermediate_size;
    int expert_num = config.expert_num;
    int lora_rank = sft_config.lora_rank;

    // Allocate partitioned weight buffers on first call
    if (partitioned_gate_lora_b_.empty()) {
      partitioned_gate_lora_b_.resize(tp_count, nullptr);
      partitioned_up_lora_b_.resize(tp_count, nullptr);
      partitioned_down_lora_a_.resize(tp_count, nullptr);
      for (int i = 0; i < tp_count; i++) {
        int tp_inter = tp_configs[i].intermediate_size;
        size_t lora_b_size = (size_t)expert_num * tp_inter * lora_rank;
        partitioned_gate_lora_b_[i] = new ggml_bf16_t[lora_b_size];
        partitioned_up_lora_b_[i] = new ggml_bf16_t[lora_b_size];
        partitioned_down_lora_a_[i] = new ggml_bf16_t[expert_num * lora_rank * tp_inter];
      }
    }

    // LoRA weights are installed at load time. Keep the partitioning copy
    // synchronous and serial here instead of nesting work-stealing jobs inside
    // SGLang's scheduler process during model-loading barriers.
    for (int numa_id = 0; numa_id < tp_count; numa_id++) {
      int tp_inter = tp_configs[numa_id].intermediate_size;
      size_t lora_b_slice = (size_t)tp_inter * lora_rank;

      for (int e = 0; e < expert_num; e++) {
        // gate_lora_b: [expert_num, intermediate_size, lora_rank]
        memcpy(partitioned_gate_lora_b_[numa_id] + e * lora_b_slice,
               (ggml_bf16_t*)gate_lora_b + e * full_intermediate_size * lora_rank + numa_id * lora_b_slice,
               sizeof(ggml_bf16_t) * lora_b_slice);

        // up_lora_b: [expert_num, intermediate_size, lora_rank]
        memcpy(partitioned_up_lora_b_[numa_id] + e * lora_b_slice,
               (ggml_bf16_t*)up_lora_b + e * full_intermediate_size * lora_rank + numa_id * lora_b_slice,
               sizeof(ggml_bf16_t) * lora_b_slice);

        // down_lora_a: [expert_num, lora_rank, intermediate_size] - row-wise slice
        for (int r = 0; r < lora_rank; r++) {
          memcpy(partitioned_down_lora_a_[numa_id] + e * lora_rank * tp_inter + r * tp_inter,
                 (ggml_bf16_t*)down_lora_a + e * lora_rank * full_intermediate_size + r * full_intermediate_size +
                     numa_id * tp_inter,
                 sizeof(ggml_bf16_t) * tp_inter);
        }
      }

      // Update weights after all memcpy complete
      tps[numa_id]->update_lora_weights(gate_lora_a, partitioned_gate_lora_b_[numa_id], up_lora_a,
                                        partitioned_up_lora_b_[numa_id], partitioned_down_lora_a_[numa_id],
                                        down_lora_b);
    }
  }

  /**
   * @brief Free previously allocated partitioned LoRA weights.
   */
  void free_partitioned_lora_weights() {
    for (auto ptr : partitioned_gate_lora_b_) {
      if (ptr) delete[] ptr;
    }
    for (auto ptr : partitioned_up_lora_b_) {
      if (ptr) delete[] ptr;
    }
    for (auto ptr : partitioned_down_lora_a_) {
      if (ptr) delete[] ptr;
    }
    partitioned_gate_lora_b_.clear();
    partitioned_up_lora_b_.clear();
    partitioned_down_lora_a_.clear();
  }

  /**
   * @brief Free previously allocated partitioned base weights.
   * Bug #20 fix: These are needed for backward pass and must not be freed in load_weights().
   */
  void free_partitioned_base_weights() {
    for (auto ptr : partitioned_gate_proj_) {
      if (ptr) delete[] ptr;
    }
    for (auto ptr : partitioned_up_proj_) {
      if (ptr) delete[] ptr;
    }
    for (auto ptr : partitioned_down_proj_) {
      if (ptr) delete[] ptr;
    }
    partitioned_gate_proj_.clear();
    partitioned_up_proj_.clear();
    partitioned_down_proj_.clear();
  }

  /**
   * @brief Prepare backward weights from BF16 tensors and save to disk.
   * @param gate BF16 gate_proj pointer [expert_num, intermediate_size, hidden_size]
   * @param up BF16 up_proj pointer
   * @param down BF16 down_proj pointer
   * @param path Output directory path
   */
  void prepare_and_save_bwd(void* gate, void* up, void* down, const std::string& path) {
    if constexpr (T::kIsMXFP4Backend) {
      throw std::logic_error("MXFP4 SFT backward reads native packed forward weights and has no BF16 backward copy");
    }
    if constexpr (uses_rawint4_kgroup_weights()) {
      throw std::logic_error("RAWINT4 SFT backward reads packed forward weights and has no BF16 backward copy");
    }
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;

    for (int i = 0; i < tp_count; i++) {
      auto& tpc = tp_configs[i];
      size_t gate_up_elcount = (size_t)tpc.intermediate_size * tpc.hidden_size;

      ggml_bf16_t* temp_gate = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];
      ggml_bf16_t* temp_up = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];
      ggml_bf16_t* temp_down = new ggml_bf16_t[tpc.expert_num * gate_up_elcount];

      pool->get_subpool(i)->do_work_stealing_job(
          tpc.expert_num, nullptr,
          [&, i, gate_up_elcount](int expert_id_) {
            size_t expert_id = expert_map(physical_to_logical_map, expert_id_);

            size_t src_gate_offset = expert_id * config.intermediate_size * config.hidden_size + i * gate_up_elcount;
            size_t dst_offset = expert_id * gate_up_elcount;
            size_t copy_bytes = sizeof(ggml_bf16_t) * gate_up_elcount;

            memcpy(temp_gate + dst_offset, (ggml_bf16_t*)gate + src_gate_offset, copy_bytes);
            memcpy(temp_up + dst_offset, (ggml_bf16_t*)up + src_gate_offset, copy_bytes);

            for (size_t col = 0; col < config.hidden_size; col++) {
              memcpy(temp_down + expert_id * tpc.hidden_size * tpc.intermediate_size + col * tpc.intermediate_size,
                     (ggml_bf16_t*)down + expert_id * config.intermediate_size * config.hidden_size +
                         col * config.intermediate_size + i * tpc.intermediate_size,
                     sizeof(ggml_bf16_t) * tpc.intermediate_size);
            }
          },
          nullptr);

      tps[i]->prepare_bwd(temp_gate, temp_up, temp_down);

      std::filesystem::path prefix =
          std::filesystem::path(path) / ("_layer_" + std::to_string(config.layer_idx)) / ("_numa_" + std::to_string(i));
      tps[i]->save_backward_weights(prefix);

      delete[] temp_gate;
      delete[] temp_up;
      delete[] temp_down;
    }
  }

  /**
   * @brief Submit async backward weight repack for this layer (non-blocking).
   * Launches a worker thread that repacks backward BB from forward weights across all NUMA nodes.
   * Called from Python after MoE backward completes, to overlap repack with GPU attention backward.
   */
  void submit_backward_repack() {
    if (!config.share_backward_bb) return;

    // Block-FP8 publishes a single-layer shared backward pool synchronously
    // inside backward(). This avoids an async producer overwriting packed FP8
    // weights or their scale grid while a consumer is running.
    if constexpr (T::kIsFP8Backend || T::kIsMXFP4Backend) {
      wait_backward_repack();
      return;
    }

    wait_backward_repack();

    repack_exception_ = nullptr;
    repack_in_flight_.store(true, std::memory_order_release);
    repack_thread_ = std::thread([this]() {
      try {
        SFTProfileScope profile_scope(profiler_, SFTProfileStage::BackwardRepack);
        run_numa_job_checked("async backward repack",
                             [this](int numa_id) { tps[numa_id]->prepare_backward_bb_for_async(); });
      } catch (...) {
        repack_exception_ = std::current_exception();
      }
      repack_in_flight_.store(false, std::memory_order_release);
    });
  }

  /**
   * @brief Wait for async backward weight repack to complete (blocking).
   * Must be called before any operation that uses the CPU thread pool (e.g., checkpoint recompute).
   */
  void wait_backward_repack() {
    if (repack_thread_.joinable()) {
      SFTProfileScope profile_scope(profiler_, SFTProfileStage::BackwardRepackWait);
      repack_thread_.join();
    }
    if (repack_exception_) {
      std::exception_ptr error = repack_exception_;
      repack_exception_ = nullptr;
      std::rethrow_exception(error);
    }
  }

  /**
   * @brief Destructor - free partitioned weights.
   */
  ~TP_MOE_SFT() {
    if (repack_thread_.joinable()) repack_thread_.join();
    free_backward_temp_pools();
    free_partitioned_lora_weights();
    free_partitioned_base_weights();
  }

  void update_lora_weights_binding(intptr_t gate_lora_a, intptr_t gate_lora_b, intptr_t up_lora_a, intptr_t up_lora_b,
                                   intptr_t down_lora_a, intptr_t down_lora_b) {
    update_lora_weights((void*)gate_lora_a, (void*)gate_lora_b, (void*)up_lora_a, (void*)up_lora_b, (void*)down_lora_a,
                        (void*)down_lora_b);
  }

  /**
   * @brief Update base weight BF16 pointers for reload_base_weights (full mode training).
   *
   * After calling this, call load_weights_task() to re-quantize BF16->AMX
   * and update the C++ kernel's internal quantized buffers.
   * This avoids creating a new C++ MOE object (~0.6s/layer for quantization
   * vs ~1.9s/layer for full object recreation).
   */
  void set_base_weight_pointers(void* gate, void* up, void* down) {
    if constexpr (T::kIsMXFP4Backend) {
      throw std::logic_error("MXFP4 SFT base weights are frozen packed tensors with separate scale pointers");
    }
    if constexpr (uses_rawint4_kgroup_weights()) {
      throw std::logic_error("RAWINT4 SFT base weights are frozen packed tensors with separate scale pointers");
    }
    config.gate_proj = gate;
    config.up_proj = up;
    config.down_proj = down;
    // Mark that weights need re-loading (partitioning + quantization)
    weights_loaded = false;
  }

  // Return (ptr, nbytes) for the contiguous forward BufferB pool of (proj, tp_part).
  // Lifetime contract: Python callers MUST keep a strong reference to this MOE object
  // while any zero-copy view (ctypes / torch.frombuffer) referencing ptr is alive.
  std::pair<uintptr_t, size_t> forward_weight_pool(const std::string& proj, int tp_part = 0) const {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("forward_weight_pool requires AMXBF16_SFT_MOE");
    else {
      validate_tp_part(tp_part);
      auto [ptr, nbytes] = tps[tp_part]->forward_weight_pool_ptr(parse_proj_name(proj));
      return {reinterpret_cast<uintptr_t>(ptr), nbytes};
    }
  }

  size_t forward_weight_expert_bytes(const std::string& proj, int tp_part = 0) const {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("forward_weight_expert_bytes requires AMXBF16_SFT_MOE");
    else {
      validate_tp_part(tp_part);
      return tps[tp_part]->forward_weight_expert_bytes_for(parse_proj_name(proj));
    }
  }

  void set_packed_grad_buffers(void* gate_ptr, void* up_ptr, void* down_ptr, int tp_part = 0) {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("set_packed_grad_buffers requires AMXBF16_SFT_MOE");
    else {
      if (!sft_config.full_weight_packed)
        throw std::runtime_error("set_packed_grad_buffers requires full_weight_packed=true");
      validate_tp_part(tp_part);
      if (packed_grad_gate_ptrs_[tp_part] != gate_ptr || packed_grad_up_ptrs_[tp_part] != up_ptr ||
          packed_grad_down_ptrs_[tp_part] != down_ptr) {
        optimizer_grad_outputs_initialized_ = false;
      }
      packed_grad_gate_ptrs_[tp_part] = gate_ptr;
      packed_grad_up_ptrs_[tp_part] = up_ptr;
      packed_grad_down_ptrs_[tp_part] = down_ptr;
    }
  }

  void invalidate_weight_derived_caches() {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("invalidate_weight_derived_caches requires AMXBF16_SFT_MOE");
    else {
      wait_backward_repack();
      for (int i = 0; i < tp_count; ++i) {
        if (tps[i]->cache_stack_depth() != 0) {
          throw std::runtime_error("invalidate_weight_derived_caches: non-empty forward cache stack");
        }
      }
      for (int i = 0; i < tp_count; ++i) {
        tps[i]->reset_shared_backward_bb_owner();
        tps[i]->mark_backward_weights_unprepared();
      }
      if (!config.share_backward_bb) {
        run_numa_job_checked("invalidate backward repack",
                             [this](int numa_id) { tps[numa_id]->prepare_backward_weights_from_forward(); });
      }
    }
  }

  void unpack_forward_weights_to_full_bf16(void* gate_dst, void* up_dst, void* down_dst,
                                           int full_intermediate_size = -1, int intermediate_offset = -1,
                                           int tp_part = -1) {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("unpack_forward_weights_to_full_bf16 requires AMXBF16_SFT_MOE");
    else {
      const int full_i = (full_intermediate_size > 0) ? full_intermediate_size : config.intermediate_size;
      std::vector<int> offsets(tp_count, 0);
      int cur = 0;
      for (int i = 0; i < tp_count; ++i) {
        offsets[i] = cur;
        cur += tp_configs[i].intermediate_size;
        tps[i]->set_physical_to_logical_map(config.physical_to_logical_map);
      }
      if (tp_part >= 0) {
        validate_tp_part(tp_part);
        tps[tp_part]->unpack_forward_weights_to_full_bf16(
            gate_dst, up_dst, down_dst, full_i, (intermediate_offset >= 0) ? intermediate_offset : offsets[tp_part]);
        return;
      }
      if (intermediate_offset > 0) throw std::invalid_argument("non-zero intermediate_offset requires tp_part >= 0");
      if (cur != full_i) throw std::runtime_error("TP intermediate slices do not cover full_intermediate_size");
      run_numa_job_checked("unpack_forward_weights_to_full_bf16", [&](int numa_id) {
        tps[numa_id]->unpack_forward_weights_to_full_bf16(gate_dst, up_dst, down_dst, full_i, offsets[numa_id]);
      });
    }
  }

  void unpack_pool_buffer(const void* src_ptr, void* dst_ptr, const std::string& proj, int tp_part = 0) {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("unpack_pool_buffer requires AMXBF16_SFT_MOE");
    else {
      validate_tp_part(tp_part);
      tps[tp_part]->set_physical_to_logical_map(config.physical_to_logical_map);
      tps[tp_part]->transform_pool_buffer(src_ptr, dst_ptr, parse_proj_name(proj), false);
    }
  }

  void pack_pool_buffer(const void* src_ptr, void* dst_ptr, const std::string& proj, int tp_part = 0) {
    if constexpr (!kSupportsPackedFullWeight)
      throw std::runtime_error("pack_pool_buffer requires AMXBF16_SFT_MOE");
    else {
      validate_tp_part(tp_part);
      tps[tp_part]->set_physical_to_logical_map(config.physical_to_logical_map);
      tps[tp_part]->transform_pool_buffer(src_ptr, dst_ptr, parse_proj_name(proj), true);
    }
  }
};

#endif  // CPUINFER_OPERATOR_MOE_SFT_TP_HPP
