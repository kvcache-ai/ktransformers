// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "amx/la/avx_kernels.hpp"
#if defined(KT_ARM_SFT_NEON)
#include "arm/lora_rank8.hpp"
#endif

namespace kt {

inline void lora_fp32_bf16_fused_add_transposed(const float* __restrict intermediate,
                                                const ggml_bf16_t* __restrict weight_t, ggml_bf16_t* __restrict output,
                                                int num_tokens, int rank, int output_dim, float scale) {
#if defined(KT_ARM_SFT_NEON)
  if (arm::try_lora_rank8(intermediate, weight_t, output, num_tokens, rank, output_dim, scale)) return;
#endif
  avx::lora_fp32_bf16_fused_add_transposed(intermediate, weight_t, output, num_tokens, rank, output_dim, scale);
}

}  // namespace kt
