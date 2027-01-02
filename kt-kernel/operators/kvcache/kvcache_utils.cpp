/**
 * @Description  :
 * @Author       : Jianwei Dong
 * @Date         : 2024-08-26 22:47:06
 * @Version      : 1.0.0
 * @LastEditors  : Jianwei Dong
 * @LastEditTime : 2024-08-26 22:47:06
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 **/

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

#include "ggml-impl.h"
#include "kvcache.h"

namespace {

const ggml_fp16_t kQuestMinF16 = GGML_FP32_TO_FP16(std::numeric_limits<float>::min());
const ggml_fp16_t kQuestMaxF16 = GGML_FP32_TO_FP16(std::numeric_limits<float>::max());

inline void dequant_q4_0_32(const block_q4_0& blk, float* out, float post_scale) {
  const float d = GGML_FP16_TO_FP32(blk.d);
#if defined(__AVX512F__) && defined(__AVX512BW__)
  const __m128i nibble_mask = _mm_set1_epi8(0x0f);
  const __m512i v8 = _mm512_set1_epi32(8);
  const __m512 vd = _mm512_set1_ps(d);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
  const __m512i q0 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(raw, nibble_mask)), v8);
  const __m512i q1 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm_and_si128(_mm_srli_epi16(raw, 4), nibble_mask)), v8);
  __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(q0), vd);
  __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(q1), vd);
  if (post_scale != 1.0f) {
    const __m512 vs = _mm512_set1_ps(post_scale);
    f0 = _mm512_mul_ps(f0, vs);
    f1 = _mm512_mul_ps(f1, vs);
  }
  _mm512_storeu_ps(out + 0, f0);
  _mm512_storeu_ps(out + 16, f1);
#elif defined(__AVX2__)
  const __m128i nibble_mask = _mm_set1_epi8(0x0f);
  const __m256i v8 = _mm256_set1_epi32(8);
  const __m256 vd = _mm256_set1_ps(d);
  const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
  auto deq8 = [&](const __m128i bytes8) -> __m256 {
    const __m256i q = _mm256_sub_epi32(_mm256_cvtepu8_epi32(bytes8), v8);
    __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(q), vd);
    if (post_scale != 1.0f) {
      f = _mm256_mul_ps(f, _mm256_set1_ps(post_scale));
    }
    return f;
  };
  _mm256_storeu_ps(out + 0, deq8(_mm_and_si128(raw, nibble_mask)));
  const __m128i hi = _mm_srli_si128(raw, 8);
  _mm256_storeu_ps(out + 8, deq8(_mm_and_si128(hi, nibble_mask)));
  _mm256_storeu_ps(out + 16, deq8(_mm_and_si128(_mm_srli_epi16(raw, 4), nibble_mask)));
  _mm256_storeu_ps(out + 24, deq8(_mm_and_si128(_mm_srli_epi16(hi, 4), nibble_mask)));
#else
  for (int j = 0; j < 16; j++) {
    const float f0 = static_cast<float>((blk.qs[j] & 0x0F) - 8) * d;
    const float f1 = static_cast<float>((blk.qs[j] >> 4) - 8) * d;
    out[j] = (post_scale == 1.0f) ? f0 : (f0 * post_scale);
    out[j + 16] = (post_scale == 1.0f) ? f1 : (f1 * post_scale);
  }
#endif
}

inline void dequant_q8_0_32(const block_q8_0& blk, float* out, float post_scale) {
  const float d = GGML_FP16_TO_FP32(blk.d);
#if defined(__AVX512F__) && defined(__AVX512BW__)
  const __m512 vd = _mm512_set1_ps(d);
  __m512 f0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 0)))), vd);
  __m512 f1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16)))), vd);
  if (post_scale != 1.0f) {
    const __m512 vs = _mm512_set1_ps(post_scale);
    f0 = _mm512_mul_ps(f0, vs);
    f1 = _mm512_mul_ps(f1, vs);
  }
  _mm512_storeu_ps(out + 0, f0);
  _mm512_storeu_ps(out + 16, f1);
#elif defined(__AVX2__)
  const __m256 vd = _mm256_set1_ps(d);
  auto deq8 = [&](const int8_t* p) -> __m256 {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b)), vd);
    if (post_scale != 1.0f) {
      f = _mm256_mul_ps(f, _mm256_set1_ps(post_scale));
    }
    return f;
  };
  _mm256_storeu_ps(out + 0, deq8(blk.qs + 0));
  _mm256_storeu_ps(out + 8, deq8(blk.qs + 8));
  _mm256_storeu_ps(out + 16, deq8(blk.qs + 16));
  _mm256_storeu_ps(out + 24, deq8(blk.qs + 24));
#else
  for (int j = 0; j < 32; j++) {
    const float f = static_cast<float>(blk.qs[j]) * d;
    out[j] = (post_scale == 1.0f) ? f : (f * post_scale);
  }
#endif
}

inline void vec_add_f16_to_f32(float* acc, const ggml_fp16_t* src, int n) {
  int i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
  for (; i + 16 <= n; i += 16) {
    const __m512 a = _mm512_loadu_ps(acc + i);
    const __m512 b = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
    _mm512_storeu_ps(acc + i, _mm512_add_ps(a, b));
  }
#endif
#if defined(__AVX2__) && defined(__F16C__)
  for (; i + 8 <= n; i += 8) {
    const __m256 a = _mm256_loadu_ps(acc + i);
    const __m256 b = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    _mm256_storeu_ps(acc + i, _mm256_add_ps(a, b));
  }
#endif
  for (; i < n; i++) {
    acc[i] += GGML_FP16_TO_FP32(src[i]);
  }
}

inline void vec_max_f16_to_f32(float* acc, const ggml_fp16_t* src, int n) {
  int i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
  for (; i + 16 <= n; i += 16) {
    const __m512 a = _mm512_loadu_ps(acc + i);
    const __m512 b = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
    _mm512_storeu_ps(acc + i, _mm512_max_ps(a, b));
  }
#endif
#if defined(__AVX2__) && defined(__F16C__)
  for (; i + 8 <= n; i += 8) {
    const __m256 a = _mm256_loadu_ps(acc + i);
    const __m256 b = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    _mm256_storeu_ps(acc + i, _mm256_max_ps(a, b));
  }
#endif
  for (; i < n; i++) {
    const float v = GGML_FP16_TO_FP32(src[i]);
    if (v > acc[i]) acc[i] = v;
  }
}

inline void vec_minmax_f16_to_f32(float* vmax, float* vmin, const ggml_fp16_t* src, int n) {
  int i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i)));
    _mm512_storeu_ps(vmax + i, _mm512_max_ps(_mm512_loadu_ps(vmax + i), v));
    _mm512_storeu_ps(vmin + i, _mm512_min_ps(_mm512_loadu_ps(vmin + i), v));
  }
#endif
#if defined(__AVX2__) && defined(__F16C__)
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i)));
    _mm256_storeu_ps(vmax + i, _mm256_max_ps(_mm256_loadu_ps(vmax + i), v));
    _mm256_storeu_ps(vmin + i, _mm256_min_ps(_mm256_loadu_ps(vmin + i), v));
  }
#endif
  for (; i < n; i++) {
    const float v = GGML_FP16_TO_FP32(src[i]);
    if (v > vmax[i]) vmax[i] = v;
    if (v < vmin[i]) vmin[i] = v;
  }
}

inline void vec_minmax_f32_inplace(float* vmax, float* vmin, const float* src, int n) {
  int i = 0;
#if defined(__AVX512F__)
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_loadu_ps(src + i);
    _mm512_storeu_ps(vmax + i, _mm512_max_ps(_mm512_loadu_ps(vmax + i), v));
    _mm512_storeu_ps(vmin + i, _mm512_min_ps(_mm512_loadu_ps(vmin + i), v));
  }
#endif
#if defined(__AVX2__)
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    _mm256_storeu_ps(vmax + i, _mm256_max_ps(_mm256_loadu_ps(vmax + i), v));
    _mm256_storeu_ps(vmin + i, _mm256_min_ps(_mm256_loadu_ps(vmin + i), v));
  }
#endif
  for (; i < n; i++) {
    if (src[i] > vmax[i]) vmax[i] = src[i];
    if (src[i] < vmin[i]) vmin[i] = src[i];
  }
}

inline void vec_store_f32_to_f16(ggml_fp16_t* dst, const float* src, int n) {
  int i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_loadu_ps(src + i);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
#endif
#if defined(__AVX2__) && defined(__F16C__)
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_loadu_ps(src + i);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
#endif
  for (; i < n; i++) {
    dst[i] = GGML_FP32_TO_FP16(src[i]);
  }
}

inline void vec_store_f32_div_to_f16(ggml_fp16_t* dst, const float* src, float divisor, int n) {
  int i = 0;
#if defined(__AVX512F__) && defined(__F16C__)
  const __m512 vdiv = _mm512_set1_ps(divisor);
  for (; i + 16 <= n; i += 16) {
    const __m512 v = _mm512_div_ps(_mm512_loadu_ps(src + i), vdiv);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
#endif
#if defined(__AVX2__) && defined(__F16C__)
  const __m256 vdiv256 = _mm256_set1_ps(divisor);
  for (; i + 8 <= n; i += 8) {
    const __m256 v = _mm256_div_ps(_mm256_loadu_ps(src + i), vdiv256);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
  }
#endif
  for (; i < n; i++) {
    dst[i] = GGML_FP32_TO_FP16(src[i] / divisor);
  }
}

}  // namespace

std::string ggml_type_to_string(ggml_type type) {
  switch (type) {
    case GGML_TYPE_F32:
      return "GGML_TYPE_F32";
    case GGML_TYPE_F16:
      return "GGML_TYPE_F16";
    case GGML_TYPE_Q4_0:
      return "GGML_TYPE_Q4_0";
    case GGML_TYPE_Q8_0:
      return "GGML_TYPE_Q8_0";
  }
  return "UNDIFINED";
}
std::string AnchorTypeToString(AnchorType type) {
  switch (type) {
    case AnchorType::DYNAMIC:
      return "DYNAMIC";
    case AnchorType::BLOCK_MEAN:
      return "BLOCK_MEAN";
    case AnchorType::BLOCK_MAX:
      return "BLOCK_MAX";
    case AnchorType::FIXED_ANCHOR:
      return "FIXED_ANCHOR";
    case AnchorType::QUEST:
      return "QUEST";
  }
  return "UNDIFINED";
}
std::string RetrievalTypeToString(RetrievalType type) {
  switch (type) {
    case RetrievalType::LAYER:
      return "SHARED";
    case RetrievalType::KVHEAD:
      return "SEPARATE";
    case RetrievalType::QHEAD:
      return "INDIVIDUAL";
  }
  return "UNDIFINED";
}
KVCacheConfig::KVCacheConfig(int layer_num, int kv_head_num, int q_head_num, int head_dim, int block_len,
                             int anchor_num, AnchorType anchor_type, ggml_type kv_type, RetrievalType retrieval_type,
                             int layer_step, int token_step, int layer_offset, int max_block_num, int max_batch_size,
                             int max_thread_num)
    : layer_num(layer_num),
      kv_head_num(kv_head_num),
      q_head_num(q_head_num),
      head_dim(head_dim),
      block_len(block_len),
      anchor_num(anchor_num),
      anchor_type(anchor_type),
      kv_type(kv_type),
      retrieval_type(retrieval_type),
      layer_step(layer_step),
      token_step(token_step),
      layer_offset(layer_offset),
      max_block_num(max_block_num),
      max_batch_size(max_batch_size),
      max_thread_num(max_thread_num) {
  printf(
      "layer_num: %d, kv_head_num: %d, q_head_num: %d, head_dim: %d, "
      "block_len: %d, anchor_num: %d, anchor_type: %s, kv_type: %s, "
      "retrieval_type: %s, layer_step: %d, token_step: %d, layer_offset: %d,"
      "max_block_num: %d, max_batch_size: %d, max_thread_num: %d\n",
      layer_num, kv_head_num, q_head_num, head_dim, block_len, anchor_num, AnchorTypeToString(anchor_type).c_str(),
      ggml_type_to_string(kv_type).c_str(), RetrievalTypeToString(retrieval_type).c_str(), layer_step, token_step,
      layer_offset, max_block_num, max_batch_size, max_thread_num);
  assert(q_head_num % kv_head_num == 0);
}
KVCache::KVCache(KVCacheConfig config) {
  this->config_ = config;

  n_gqa_ = config_.q_head_num / config_.kv_head_num;
  selected_blocks_num_history_.resize(config_.layer_num / config_.layer_step);
  if (config_.retrieval_type == RetrievalType::LAYER) {
    selected_blocks_history_.resize(config_.layer_num / config_.layer_step);
  } else if (config_.retrieval_type == RetrievalType::KVHEAD) {
    selected_blocks_history_kvhead_.resize(config_.layer_num / config_.layer_step);
  }
  if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
    // TODO: Elegant implement
    k_cache_fp16_.resize(config_.layer_num);
    v_cache_fp16_.resize(config_.layer_num);
  } else if (config_.kv_type == ggml_type::GGML_TYPE_Q4_0) {
    k_cache_q4.resize(config.layer_num);
    v_cache_q4.resize(config.layer_num);
  } else if (config_.kv_type == ggml_type::GGML_TYPE_Q8_0) {
    k_cache_q8.resize(config.layer_num);
    v_cache_q8.resize(config.layer_num);
  } else {
    assert(false);
  }
  anchor_.resize(config.layer_num * config.max_block_num * config.anchor_num * config.q_head_num * config.head_dim);
  importance_.resize(config.layer_num);
  past_block_num_.resize(config.layer_num);
  for (int i = 0; i < config.layer_num; i++) {
    past_block_num_[i] = 0;
  }

  ThreadResize(config.max_thread_num);
  BatchResize(config.max_batch_size);
  BlockResize(config.max_block_num);
  q_fp32.resize(n_gqa_ * config.head_dim);
}

void KVCache::ThreadResize(int thread_num) {
  thread_local_output_q8_0_.resize(thread_num);
  thread_local_attn_score_.resize(thread_num);
  thread_local_output_fp32_.resize(thread_num);
  thread_local_attn_lse_.resize(thread_num);
  thread_local_cur_output_fp32_.resize(thread_num);
  thread_local_cur_attn_lse_.resize(thread_num);
  thread_local_draft_.resize(thread_num);
  thread_cur_head_idx_.resize(thread_num);
  thread_local_attn_mask_.resize(thread_num);
  for (int i = 0; i < thread_num; i++) {
    thread_local_output_q8_0_[i].resize(n_gqa_ * config_.head_dim / QK8_0);
    thread_local_attn_score_[i].resize(n_gqa_ * config_.block_len);
    thread_local_output_fp32_[i].resize(n_gqa_ * config_.head_dim);
    thread_local_attn_lse_[i].resize(n_gqa_);
    thread_local_cur_output_fp32_[i].resize(n_gqa_ * config_.head_dim);
    thread_local_cur_attn_lse_[i].resize(n_gqa_);
    thread_local_draft_[i].resize(2 * n_gqa_ * config_.block_len + 6 * n_gqa_ * config_.head_dim +
                                  2 * config_.block_len * config_.head_dim +
                                  config_.block_len * config_.head_dim / QK4_0);
    thread_local_attn_mask_[i].resize(config_.block_len / 8);
  }
}
void KVCache::BatchResize(int batch_size) {
  mutex_.resize(batch_size);
  q_q8_0_.resize(batch_size);
  q_fp32_.resize(batch_size);
  output_fp32_.resize(batch_size);
  attn_lse_.resize(batch_size);
  block_lse_.resize(batch_size);
  attn_sparsity_.resize(batch_size);

  if (config_.retrieval_type == RetrievalType::LAYER) {
    block_table_before_retrieval_.resize(batch_size);
    block_table_after_retrieval_.resize(batch_size);

    for (int i = 0; i < config_.layer_num / config_.layer_step; i++) {
      selected_blocks_history_[i].resize(batch_size);
    }

  } else if (config_.retrieval_type == RetrievalType::KVHEAD) {
    block_table_before_retrieval_kvhead_.resize(batch_size);
    block_table_after_retrieval_kvhead_.resize(batch_size);
    for (int i = 0; i < config_.layer_num / config_.layer_step; i++) {
      selected_blocks_history_kvhead_[i].resize(batch_size);
    }
  } else if (config_.retrieval_type == RetrievalType::QHEAD) {
    block_table_before_retrieval_qhead_.resize(batch_size);
    block_table_after_retrieval_qhead_.resize(batch_size);
  }
  cache_seqlens_.resize(batch_size);
  if (config_.retrieval_type == RetrievalType::LAYER) {
    block_similar_.resize(batch_size);
  } else if (config_.retrieval_type == RetrievalType::KVHEAD) {
    block_similar_kv_head_.resize(batch_size);
  } else if (config_.retrieval_type == RetrievalType::QHEAD) {
    block_similar_q_head_.resize(batch_size);
  }
  for (int i = 0; i < batch_size; i++) {
    top_similar_block_.resize(batch_size);

    mutex_[i].resize(config_.kv_head_num);
    q_q8_0_[i].resize(config_.kv_head_num);
    q_fp32_[i].resize(config_.kv_head_num);
    output_fp32_[i].resize(config_.kv_head_num);
    attn_lse_[i].resize(config_.kv_head_num);

    for (int j = 0; j < config_.kv_head_num; j++) {
      if (!mutex_[i][j]) {
        mutex_[i][j] = std::make_unique<std::mutex>();
      }
      q_q8_0_[i][j].resize(n_gqa_ * config_.head_dim / QK8_0);
      q_fp32_[i][j].resize(n_gqa_ * config_.head_dim);
      output_fp32_[i][j].resize(n_gqa_ * config_.head_dim);
      attn_lse_[i][j].resize(n_gqa_);
    }
  }
  avg_q.resize(batch_size);
  avg_q_fp16.resize(batch_size);
  for (int i = 0; i < batch_size; i++) {
    attn_sparsity_[i].resize(config_.q_head_num);
    avg_q[i].resize(config_.q_head_num * config_.head_dim);
    avg_q_fp16[i].resize(config_.q_head_num * config_.head_dim);
  }
}

void KVCache::BlockResize(int max_block_num) {
  sin_.resize(max_block_num * config_.block_len);
  cos_.resize(max_block_num * config_.block_len);
  for (int i = 0; i < max_block_num * config_.block_len; i++) {
    sin_[i].resize(config_.head_dim);
    cos_[i].resize(config_.head_dim);
  }

  for (int i = 0; i < config_.layer_num / config_.layer_step; i++) {
    for (int j = 0; j < config_.max_batch_size; j++) {
      if (config_.retrieval_type == RetrievalType::LAYER) {
        selected_blocks_history_[i][j].resize(max_block_num);
      } else if (config_.retrieval_type == RetrievalType::KVHEAD) {
        selected_blocks_history_kvhead_[i][j].resize(max_block_num);
        for (int k = 0; k < config_.max_block_num; k++) {
          selected_blocks_history_kvhead_[i][j][k].resize(config_.kv_head_num);
        }
      } else if (config_.retrieval_type == RetrievalType::QHEAD) {
      }
    }
  }

  for (int layer_id = 0; layer_id < config_.layer_num; layer_id++) {
    importance_[layer_id].resize(max_block_num);

    if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
      // TODO: Elegant implement
      k_cache_fp16_[layer_id].resize(config_.kv_head_num);
      v_cache_fp16_[layer_id].resize(config_.kv_head_num);

      for (int i = 0; i < config_.kv_head_num; i++) {
        k_cache_fp16_[layer_id][i].resize(max_block_num);
        v_cache_fp16_[layer_id][i].resize(max_block_num);

        for (int j = 0; j < max_block_num; j++) {
          k_cache_fp16_[layer_id][i][j].resize(config_.block_len * config_.head_dim);
          v_cache_fp16_[layer_id][i][j].resize(config_.block_len * config_.head_dim);
        }
      }

    } else if (config_.kv_type == ggml_type::GGML_TYPE_Q4_0) {
      k_cache_q4[layer_id].resize(config_.kv_head_num);
      v_cache_q4[layer_id].resize(config_.kv_head_num);
      for (int i = 0; i < config_.kv_head_num; i++) {
        k_cache_q4[layer_id][i].resize(max_block_num);
        v_cache_q4[layer_id][i].resize(max_block_num);

        for (int j = 0; j < max_block_num; j++) {
          k_cache_q4[layer_id][i][j].resize(config_.block_len * config_.head_dim / 32);
          v_cache_q4[layer_id][i][j].resize(config_.block_len * config_.head_dim / 32);
        }
      }
    } else if (config_.kv_type == ggml_type::GGML_TYPE_Q8_0) {
      k_cache_q8[layer_id].resize(config_.kv_head_num);
      v_cache_q8[layer_id].resize(config_.kv_head_num);
      for (int i = 0; i < config_.kv_head_num; i++) {
        k_cache_q8[layer_id][i].resize(max_block_num);
        v_cache_q8[layer_id][i].resize(max_block_num);

        for (int j = 0; j < max_block_num; j++) {
          k_cache_q8[layer_id][i][j].resize(config_.block_len * config_.head_dim / 32);
          v_cache_q8[layer_id][i][j].resize(config_.block_len * config_.head_dim / 32);
        }
      }
    } else {
      assert(false);
    }
    for (int i = 0; i < config_.max_batch_size; i++) {
      if (config_.retrieval_type == RetrievalType::LAYER) {
        block_similar_[i].resize(max_block_num);
        block_table_before_retrieval_[i].resize(max_block_num);
        block_table_after_retrieval_[i].resize(max_block_num);
      } else if (config_.retrieval_type == RetrievalType::KVHEAD) {
        block_similar_kv_head_[i].resize(max_block_num);
        block_table_before_retrieval_kvhead_[i].resize(max_block_num);
        block_table_after_retrieval_kvhead_[i].resize(max_block_num);
        for (int j = 0; j < max_block_num; j++) {
          block_similar_kv_head_[i][j].resize(config_.kv_head_num);
          block_table_before_retrieval_kvhead_[i][j].resize(config_.kv_head_num);
          block_table_after_retrieval_kvhead_[i][j].resize(config_.kv_head_num);
        }
      } else if (config_.retrieval_type == RetrievalType::QHEAD) {
        block_similar_q_head_[i].resize(max_block_num);
        block_table_before_retrieval_qhead_[i].resize(max_block_num);
        block_table_after_retrieval_qhead_[i].resize(max_block_num);
        for (int j = 0; j < max_block_num; j++) {
          block_similar_q_head_[i][j].resize(config_.q_head_num);
          block_table_before_retrieval_qhead_[i][j].resize(config_.q_head_num);
          block_table_after_retrieval_qhead_[i][j].resize(config_.q_head_num);
        }
      }
      block_lse_[i].resize(max_block_num);
      for (int j = 0; j < max_block_num; j++) {
        block_lse_[i][j].resize(config_.q_head_num);
      }
    }

    for (int i = 0; i < max_block_num; i++) {
      importance_[layer_id][i].resize(config_.block_len);
      for (int j = 0; j < config_.block_len; j++) {
        importance_[layer_id][i][j].resize(config_.q_head_num);
      }
    }
  }
}

void KVCache::calc_anchor_all_layers(int* block_table, int* cache_seqlens, int batch_size, int max_block_num,
                                     WorkerPool* backend) {
  // Timer start
  auto start = std::chrono::high_resolution_clock::now();

  const int q_head_num = config_.q_head_num;
  const int kv_head_num = config_.kv_head_num;
  const int head_dim = config_.head_dim;
  const int block_len = config_.block_len;
  const int anchor_num = config_.anchor_num;
  const size_t block_anchor_stride = static_cast<size_t>(anchor_num) * q_head_num * head_dim;
  const size_t anchor_slot_stride = static_cast<size_t>(q_head_num) * head_dim;

  // Each task updates the importance of a certain block
  seq_len_ = block_len;
  backend->do_work_stealing_job(
      config_.layer_num * batch_size * max_block_num, nullptr,
      [&](int task_id) {
        int layer_id = task_id / (batch_size * max_block_num);
        int batch_id = (task_id / max_block_num) % batch_size;
        int block_id = task_id % max_block_num;
        // If the block is out of the sequence length, skip it. In
        // particular, the last block of the sequence that is shorter than
        // the block length should be skipped.

        if (cache_seqlens[batch_id] / block_len < block_id) {
          return;
        }
        int block_idx = block_table[batch_id * max_block_num + block_id];

        ggml_fp16_t* block_anchor =
            anchor_.data() + (static_cast<size_t>(layer_id) * config_.max_block_num + block_idx) * block_anchor_stride;

        thread_local std::vector<float> tls_acc;
        thread_local std::vector<float> tls_acc_min;
        thread_local std::vector<float> tls_best_val;
        thread_local std::vector<int> tls_best_k;
        thread_local std::vector<float> tls_imp;
        thread_local std::vector<std::pair<float, int>> tls_heap;
        alignas(64) float block_fp32[32];

        if (config_.anchor_type == AnchorType::DYNAMIC) {
          std::memset(block_anchor, 0, block_anchor_stride * sizeof(ggml_fp16_t));

          if (anchor_num == 1) {
            tls_best_val.assign(q_head_num, -std::numeric_limits<float>::infinity());
            tls_best_k.assign(q_head_num, 0);
            auto& imp_block = importance_[layer_id][block_idx];
            for (int k = 0; k < seq_len_; k++) {
              const ggml_fp16_t* imp_row = imp_block[k].data();
              for (int h = 0; h < q_head_num; h++) {
                const float v = GGML_FP16_TO_FP32(imp_row[h]);
                if (v >= tls_best_val[h]) {
                  tls_best_val[h] = v;
                  tls_best_k[h] = k;
                }
              }
            }

            int cached_kv_head = -1;
            int cached_top_k = -1;
            if (tls_acc.size() < static_cast<size_t>(head_dim)) {
              tls_acc.resize(head_dim);
            }
            for (int head_id = 0; head_id < q_head_num; head_id++) {
              const int kv_head = head_id / n_gqa_;
              const int top_k = tls_best_k[head_id];
              ggml_fp16_t* dst = block_anchor + static_cast<size_t>(head_id) * head_dim;
              if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
                const ggml_fp16_t* src =
                    k_cache_fp16_[layer_id][kv_head][block_idx].data() + static_cast<size_t>(top_k) * head_dim;
                std::memcpy(dst, src, static_cast<size_t>(head_dim) * sizeof(ggml_fp16_t));
              } else if (config_.kv_type == ggml_type::GGML_TYPE_Q4_0) {
                if (kv_head == cached_kv_head && top_k == cached_top_k) {
                  vec_store_f32_to_f16(dst, tls_acc.data(), head_dim);
                } else {
                  const auto& k_blk = k_cache_q4[layer_id][kv_head][block_idx];
                  const int nb32 = head_dim / 32;
                  for (int l = 0; l < nb32; l++) {
                    dequant_q4_0_32(k_blk[static_cast<size_t>(top_k) * nb32 + l], tls_acc.data() + l * 32, 0.25f);
                  }
                  vec_store_f32_to_f16(dst, tls_acc.data(), head_dim);
                  cached_kv_head = kv_head;
                  cached_top_k = top_k;
                }
              } else if (config_.kv_type == ggml_type::GGML_TYPE_Q8_0) {
                if (kv_head == cached_kv_head && top_k == cached_top_k) {
                  vec_store_f32_to_f16(dst, tls_acc.data(), head_dim);
                } else {
                  const auto& k_blk = k_cache_q8[layer_id][kv_head][block_idx];
                  const int nb32 = head_dim / 32;
                  for (int l = 0; l < nb32; l++) {
                    dequant_q8_0_32(k_blk[static_cast<size_t>(top_k) * nb32 + l], tls_acc.data() + l * 32, 0.25f);
                  }
                  vec_store_f32_to_f16(dst, tls_acc.data(), head_dim);
                  cached_kv_head = kv_head;
                  cached_top_k = top_k;
                }
              }
            }
          } else {
            // Single sequential pass over [seq_len_, q_head_num] importance block
            tls_imp.resize(static_cast<size_t>(seq_len_) * q_head_num);
            auto& imp_block = importance_[layer_id][block_idx];
            for (int k = 0; k < seq_len_; k++) {
              const ggml_fp16_t* imp_row = imp_block[k].data();
              float* dst_row = tls_imp.data() + static_cast<size_t>(k) * q_head_num;
              for (int h = 0; h < q_head_num; h++) {
                dst_row[h] = GGML_FP16_TO_FP32(imp_row[h]);
              }
            }

            tls_heap.reserve(static_cast<size_t>(anchor_num) + 1);
            if (tls_acc.size() < static_cast<size_t>(head_dim)) {
              tls_acc.resize(head_dim);
            }

            auto cmp_greater = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
              return (a.first > b.first) || (a.first == b.first && a.second > b.second);
            };

            for (int head_id = 0; head_id < q_head_num; head_id++) {
              tls_heap.clear();
              for (int k = 0; k < seq_len_; k++) {
                const float v = tls_imp[static_cast<size_t>(k) * q_head_num + head_id];
                if (static_cast<int>(tls_heap.size()) < anchor_num) {
                  tls_heap.emplace_back(v, k);
                  std::push_heap(tls_heap.begin(), tls_heap.end(), cmp_greater);
                } else if (v > tls_heap.front().first || (v == tls_heap.front().first && k >= tls_heap.front().second)) {
                  std::pop_heap(tls_heap.begin(), tls_heap.end(), cmp_greater);
                  tls_heap.back() = {v, k};
                  std::push_heap(tls_heap.begin(), tls_heap.end(), cmp_greater);
                }
              }

              std::fill_n(tls_acc.data(), head_dim, 0.0f);
              const int kv_head = head_id / n_gqa_;
              for (int a = 0; a < anchor_num; a++) {
                const int top_k = tls_heap[a].second;
                if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
                  const ggml_fp16_t* src =
                      k_cache_fp16_[layer_id][kv_head][block_idx].data() + static_cast<size_t>(top_k) * head_dim;
                  vec_add_f16_to_f32(tls_acc.data(), src, head_dim);
                } else if (config_.kv_type == ggml_type::GGML_TYPE_Q4_0) {
                  const auto& k_blk = k_cache_q4[layer_id][kv_head][block_idx];
                  const int nb32 = head_dim / 32;
                  for (int l = 0; l < nb32; l++) {
                    dequant_q4_0_32(k_blk[static_cast<size_t>(top_k) * nb32 + l], block_fp32, 0.25f);
                    for (int m = 0; m < 32; m++) {
                      tls_acc[l * 32 + m] += block_fp32[m];
                    }
                  }
                } else if (config_.kv_type == ggml_type::GGML_TYPE_Q8_0) {
                  const auto& k_blk = k_cache_q8[layer_id][kv_head][block_idx];
                  const int nb32 = head_dim / 32;
                  for (int l = 0; l < nb32; l++) {
                    dequant_q8_0_32(k_blk[static_cast<size_t>(top_k) * nb32 + l], block_fp32, 0.25f);
                    for (int m = 0; m < 32; m++) {
                      tls_acc[l * 32 + m] += block_fp32[m];
                    }
                  }
                }
              }
              vec_store_f32_to_f16(block_anchor + static_cast<size_t>(head_id) * head_dim, tls_acc.data(), head_dim);
            }
          }
        } else if (config_.anchor_type == AnchorType::BLOCK_MEAN) {
          std::memset(block_anchor, 0, block_anchor_stride * sizeof(ggml_fp16_t));

          if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
            if (tls_acc.size() < static_cast<size_t>(head_dim)) {
              tls_acc.resize(head_dim);
            }
            for (int kv_head = 0; kv_head < kv_head_num; kv_head++) {
              std::fill_n(tls_acc.data(), head_dim, 0.0f);
              const ggml_fp16_t* k_ptr = k_cache_fp16_[layer_id][kv_head][block_idx].data();
              for (int k = 0; k < block_len; k++) {
                vec_add_f16_to_f32(tls_acc.data(), k_ptr + static_cast<size_t>(k) * head_dim, head_dim);
              }
              const int head_begin = kv_head * n_gqa_;
              vec_store_f32_div_to_f16(block_anchor + static_cast<size_t>(head_begin) * head_dim, tls_acc.data(),
                                       static_cast<float>(block_len), head_dim);
              for (int g = 1; g < n_gqa_; g++) {
                std::memcpy(block_anchor + static_cast<size_t>(head_begin + g) * head_dim,
                            block_anchor + static_cast<size_t>(head_begin) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(ggml_fp16_t));
              }
            }
          }
        } else if (config_.anchor_type == AnchorType::BLOCK_MAX) {
          std::memset(block_anchor, 0, block_anchor_stride * sizeof(ggml_fp16_t));

          if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
            if (tls_acc.size() < static_cast<size_t>(head_dim)) {
              tls_acc.resize(head_dim);
            }
            for (int kv_head = 0; kv_head < kv_head_num; kv_head++) {
              const ggml_fp16_t* k_ptr = k_cache_fp16_[layer_id][kv_head][block_idx].data();
              for (int l = 0; l < head_dim; l++) {
                tls_acc[l] = GGML_FP16_TO_FP32(k_ptr[l]);
              }
              for (int k = 1; k < block_len; k++) {
                vec_max_f16_to_f32(tls_acc.data(), k_ptr + static_cast<size_t>(k) * head_dim, head_dim);
              }
              const int head_begin = kv_head * n_gqa_;
              vec_store_f32_to_f16(block_anchor + static_cast<size_t>(head_begin) * head_dim, tls_acc.data(), head_dim);
              for (int g = 1; g < n_gqa_; g++) {
                std::memcpy(block_anchor + static_cast<size_t>(head_begin + g) * head_dim,
                            block_anchor + static_cast<size_t>(head_begin) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(ggml_fp16_t));
              }
            }
          }
        } else if (config_.anchor_type == AnchorType::FIXED_ANCHOR) {
          std::memset(block_anchor, 0, block_anchor_stride * sizeof(ggml_fp16_t));

          if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
            const int stride = std::max(1, block_len / anchor_num);
            if (tls_acc.size() < static_cast<size_t>(head_dim)) {
              tls_acc.resize(head_dim);
            }
            for (int kv_head = 0; kv_head < kv_head_num; kv_head++) {
              std::fill_n(tls_acc.data(), head_dim, 0.0f);
              const ggml_fp16_t* k_ptr = k_cache_fp16_[layer_id][kv_head][block_idx].data();
              for (int k = 0, tot = 0; k < block_len && tot < anchor_num; k += stride, tot++) {
                vec_add_f16_to_f32(tls_acc.data(), k_ptr + static_cast<size_t>(k) * head_dim, head_dim);
              }
              const int head_begin = kv_head * n_gqa_;
              vec_store_f32_div_to_f16(block_anchor + static_cast<size_t>(head_begin) * head_dim, tls_acc.data(),
                                       static_cast<float>(anchor_num), head_dim);
              for (int g = 1; g < n_gqa_; g++) {
                std::memcpy(block_anchor + static_cast<size_t>(head_begin + g) * head_dim,
                            block_anchor + static_cast<size_t>(head_begin) * head_dim,
                            static_cast<size_t>(head_dim) * sizeof(ggml_fp16_t));
              }
            }
          }
        } else if (config_.anchor_type == AnchorType::QUEST) {
          std::fill_n(block_anchor, anchor_slot_stride, kQuestMinF16);
          if (anchor_num >= 2) {
            std::fill_n(block_anchor + anchor_slot_stride, anchor_slot_stride, kQuestMaxF16);
          }

          if (seq_len_ > 0) {
            if (tls_acc.size() < static_cast<size_t>(head_dim)) {
              tls_acc.resize(head_dim);
            }
            if (tls_acc_min.size() < static_cast<size_t>(head_dim)) {
              tls_acc_min.resize(head_dim);
            }
            if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
              for (int head_id = 0; head_id < kv_head_num; head_id++) {
                const ggml_fp16_t* k_ptr = k_cache_fp16_[layer_id][head_id][block_idx].data();
                for (int l = 0; l < head_dim; l++) {
                  const float v = GGML_FP16_TO_FP32(k_ptr[l]);
                  tls_acc[l] = std::max(v, GGML_FP16_TO_FP32(kQuestMinF16));
                  tls_acc_min[l] = std::min(v, GGML_FP16_TO_FP32(kQuestMaxF16));
                }
                for (int indice = 1; indice < seq_len_; indice++) {
                  vec_minmax_f16_to_f32(tls_acc.data(), tls_acc_min.data(),
                                        k_ptr + static_cast<size_t>(indice) * head_dim, head_dim);
                }
                vec_store_f32_to_f16(block_anchor + static_cast<size_t>(head_id) * head_dim, tls_acc.data(), head_dim);
                if (anchor_num >= 2) {
                  vec_store_f32_to_f16(block_anchor + anchor_slot_stride + static_cast<size_t>(head_id) * head_dim,
                                       tls_acc_min.data(), head_dim);
                }
              }
            } else if (config_.kv_type == ggml_type::GGML_TYPE_Q4_0) {
              const int nb32 = head_dim / 32;
              for (int head_id = 0; head_id < kv_head_num; head_id++) {
                const auto& k_blk = k_cache_q4[layer_id][head_id][block_idx];
                for (int l = 0; l < nb32; l++) {
                  dequant_q4_0_32(k_blk[l], block_fp32, 1.0f);
                  for (int m = 0; m < 32; m++) {
                    tls_acc[l * 32 + m] = std::max(block_fp32[m], GGML_FP16_TO_FP32(kQuestMinF16));
                    tls_acc_min[l * 32 + m] = std::min(block_fp32[m], GGML_FP16_TO_FP32(kQuestMaxF16));
                  }
                }
                for (int indice = 1; indice < seq_len_; indice++) {
                  for (int l = 0; l < nb32; l++) {
                    dequant_q4_0_32(k_blk[static_cast<size_t>(indice) * nb32 + l], block_fp32, 1.0f);
                    vec_minmax_f32_inplace(tls_acc.data() + l * 32, tls_acc_min.data() + l * 32, block_fp32, 32);
                  }
                }
                vec_store_f32_to_f16(block_anchor + static_cast<size_t>(head_id) * head_dim, tls_acc.data(), head_dim);
                if (anchor_num >= 2) {
                  vec_store_f32_to_f16(block_anchor + anchor_slot_stride + static_cast<size_t>(head_id) * head_dim,
                                       tls_acc_min.data(), head_dim);
                }
              }
            } else if (config_.kv_type == ggml_type::GGML_TYPE_Q8_0) {
              const int nb32 = head_dim / 32;
              for (int head_id = 0; head_id < kv_head_num; head_id++) {
                const auto& k_blk = k_cache_q8[layer_id][head_id][block_idx];
                for (int l = 0; l < nb32; l++) {
                  dequant_q8_0_32(k_blk[l], block_fp32, 1.0f);
                  for (int m = 0; m < 32; m++) {
                    tls_acc[l * 32 + m] = std::max(block_fp32[m], GGML_FP16_TO_FP32(kQuestMinF16));
                    tls_acc_min[l * 32 + m] = std::min(block_fp32[m], GGML_FP16_TO_FP32(kQuestMaxF16));
                  }
                }
                for (int indice = 1; indice < seq_len_; indice++) {
                  for (int l = 0; l < nb32; l++) {
                    dequant_q8_0_32(k_blk[static_cast<size_t>(indice) * nb32 + l], block_fp32, 1.0f);
                    vec_minmax_f32_inplace(tls_acc.data() + l * 32, tls_acc_min.data() + l * 32, block_fp32, 32);
                  }
                }
                vec_store_f32_to_f16(block_anchor + static_cast<size_t>(head_id) * head_dim, tls_acc.data(), head_dim);
                if (anchor_num >= 2) {
                  vec_store_f32_to_f16(block_anchor + anchor_slot_stride + static_cast<size_t>(head_id) * head_dim,
                                       tls_acc_min.data(), head_dim);
                }
              }
            }
          }
        } else {
          assert(false);
        }
      },
      nullptr);

  // Timer end
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration = end - start;
  //    printf("time of calc_anchor_all_layers: %f s\n", duration.count());
}

void KVCache::clear_importance_all_layers(int* block_table, int* cache_seqlens, int batch_size, int max_block_num,
                                          WorkerPool* backend) {
  // Timer start
  auto start = std::chrono::high_resolution_clock::now();

  const size_t row_bytes = static_cast<size_t>(config_.q_head_num) * sizeof(ggml_fp16_t);
  // Each task updates the importance of a certain block
  seq_len_ = config_.block_len;
  backend->do_work_stealing_job(
      config_.layer_num * batch_size * max_block_num, nullptr,
      [&](int task_id) {
        int layer_id = task_id / (batch_size * max_block_num);
        int batch_id = (task_id / max_block_num) % batch_size;
        int block_id = task_id % max_block_num;
        // If the block is out of the sequence length, skip it. In
        // particular, the last block of the sequence that is shorter than
        // the block length should be skipped.

        if (cache_seqlens[batch_id] / config_.block_len < block_id) {
          return;
        }
        int block_idx = block_table[batch_id * max_block_num + block_id];

        if (config_.anchor_type == AnchorType::DYNAMIC) {
          auto& imp_block = importance_[layer_id][block_idx];
          for (int l = 0; l < config_.block_len; l++) {
            std::memset(imp_block[l].data(), 0, row_bytes);
          }
        }
      },
      nullptr);

  // Timer end
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration = end - start;
  //    printf("time of clear_importance_all_layerssssss: %f s\n",
  //    duration.count());
}

void KVCache::clear_kvcache_all_layers(int* block_table, int* cache_seqlens, int batch_size, int max_block_num,
                                       WorkerPool* backend) {
  // Timer start
  auto start = std::chrono::high_resolution_clock::now();

  const size_t f16_bytes = static_cast<size_t>(config_.block_len) * config_.head_dim * sizeof(ggml_fp16_t);
  const size_t q4_bytes = static_cast<size_t>(config_.block_len) * (config_.head_dim / 32) * sizeof(block_q4_0);
  const size_t q8_bytes = static_cast<size_t>(config_.block_len) * (config_.head_dim / 32) * sizeof(block_q8_0);

  // Each task updates the importance of a certain block
  seq_len_ = config_.block_len;
  backend->do_work_stealing_job(
      config_.layer_num * batch_size * max_block_num * config_.kv_head_num, nullptr,
      [&](int task_id) {
        int layer_id = task_id / (batch_size * max_block_num * config_.kv_head_num);
        int batch_id = (task_id / (max_block_num * config_.kv_head_num)) % batch_size;
        int block_id = task_id / config_.kv_head_num % max_block_num;
        int head_id = task_id % config_.kv_head_num;
        // If the block is out of the sequence length, skip it. In
        // particular, the last block of the sequence that is shorter than
        // the block length should be skipped.
        if (cache_seqlens[batch_id] / config_.block_len < block_id) {
          return;
        }
        int block_idx = block_table[batch_id * max_block_num + block_id];

        if (config_.kv_type == ggml_type::GGML_TYPE_F16) {
          std::memset(k_cache_fp16_[layer_id][head_id][block_idx].data(), 0, f16_bytes);
          std::memset(v_cache_fp16_[layer_id][head_id][block_idx].data(), 0, f16_bytes);
        } else if (config_.kv_type == ggml_type::GGML_TYPE_Q4_0) {
          std::memset(k_cache_q4[layer_id][head_id][block_idx].data(), 0, q4_bytes);
          std::memset(v_cache_q4[layer_id][head_id][block_idx].data(), 0, q4_bytes);
        } else if (config_.kv_type == ggml_type::GGML_TYPE_Q8_0) {
          std::memset(k_cache_q8[layer_id][head_id][block_idx].data(), 0, q8_bytes);
          std::memset(v_cache_q8[layer_id][head_id][block_idx].data(), 0, q8_bytes);
        }
      },
      nullptr);

  // Timer end
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration = end - start;
  //    printf("time of clear_kvcache_all_layers: %f s\n", duration.count());
}

void KVCache::get_sincos(ggml_fp16_t* sin, ggml_fp16_t* cos, int seqlen) {
  // Timer start
  auto start = std::chrono::high_resolution_clock::now();

  const uint16_t* sin_data = const_cast<const uint16_t*>(sin);
  const uint16_t* cos_data = const_cast<const uint16_t*>(cos);
  const int copy_len = std::min(seqlen, static_cast<int>(sin_.size()));
  const size_t row_bytes = static_cast<size_t>(config_.head_dim) * sizeof(uint16_t);

  for (int i = 0; i < copy_len; i++) {
    const size_t off = static_cast<size_t>(i) * config_.head_dim;
    std::memcpy(sin_[i].data(), sin_data + off, row_bytes);
    std::memcpy(cos_[i].data(), cos_data + off, row_bytes);
  }

  // Timer end
  auto end = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double> duration = end - start;
  printf("time of get_sincos: %f s\n", duration.count());
}

void ggml_vec_scale_f32(const int n, float* y, const float v) {
  if (n <= 0) {
    return;
  }
#if defined(GGML_USE_ACCELERATE)
  vDSP_vsmul(y, 1, &v, y, 1, n);
#elif defined(__AVX512F__)
  const __m512 vx = _mm512_set1_ps(v);
  int i = 0;
  for (; i + 32 <= n; i += 32) {
    _mm512_storeu_ps(y + i + 0, _mm512_mul_ps(_mm512_loadu_ps(y + i + 0), vx));
    _mm512_storeu_ps(y + i + 16, _mm512_mul_ps(_mm512_loadu_ps(y + i + 16), vx));
  }
  for (; i + 16 <= n; i += 16) {
    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), vx));
  }
  for (; i < n; ++i) {
    y[i] *= v;
  }
#elif defined(__AVX2__)
  const __m256 vx = _mm256_set1_ps(v);
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    _mm256_storeu_ps(y + i + 0, _mm256_mul_ps(_mm256_loadu_ps(y + i + 0), vx));
    _mm256_storeu_ps(y + i + 8, _mm256_mul_ps(_mm256_loadu_ps(y + i + 8), vx));
  }
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), vx));
  }
  for (; i < n; ++i) {
    y[i] *= v;
  }
#elif defined(GGML_SIMD)
  const int np = (n & ~(GGML_F32_STEP - 1));

  GGML_F32_VEC vx = GGML_F32_VEC_SET1(v);

  GGML_F32_VEC ay[GGML_F32_ARR];

  for (int i = 0; i < np; i += GGML_F32_STEP) {
    for (int j = 0; j < GGML_F32_ARR; j++) {
      ay[j] = GGML_F32_VEC_LOAD(y + i + j * GGML_F32_EPR);
      ay[j] = GGML_F32_VEC_MUL(ay[j], vx);

      GGML_F32_VEC_STORE(y + i + j * GGML_F32_EPR, ay[j]);
    }
  }

  // leftovers
  for (int i = np; i < n; ++i) {
    y[i] *= v;
  }
#else
  // scalar
  for (int i = 0; i < n; ++i) {
    y[i] *= v;
  }
#endif
}