/**
 * @Description  : FP8 Per-Channel AMX MoE operator for GLM-4.7-FP8 native inference
 * @Author       : Claude
 * @Date         : 2025-01-12
 * @Version      : 1.0.0
 * @Copyright (c) 2024 by KVCache.AI, All Rights Reserved.
 *
 * This file implements FP8 MoE with per-channel quantization using CRTP pattern.
 * Per-channel quantization: each output channel (row) has one scale factor.
 * This is different from block-wise quantization where each 128x128 block has one scale.
 **/
#ifndef CPUINFER_OPERATOR_AMX_FP8_PERCHANNEL_MOE_H
#define CPUINFER_OPERATOR_AMX_FP8_PERCHANNEL_MOE_H

#include "la/amx_raw_buffers.hpp"
#include "la/amx_raw_kernels.hpp"
#include "moe_base.hpp"

/**
 * @brief FP8 Per-Channel MoE operator using CRTP pattern
 * @tparam T Kernel type, defaults to GemmKernel224FP8PerChannel
 *
 * This class provides FP8 per-channel specific implementations:
 * - do_gate_up_gemm, do_down_gemm : FP8 weight -> BF16 conversion mat mul with per-channel scale
 * - load_weights: Load FP8 weights with per-channel scales (shape: [n])
 */
template <class T = amx::GemmKernel224FP8PerChannel>
class AMX_FP8_PERCHANNEL_MOE_TP : public AMX_MOE_BASE<T, AMX_FP8_PERCHANNEL_MOE_TP<T>> {
  using Base = AMX_MOE_BASE<T, AMX_FP8_PERCHANNEL_MOE_TP<T>>;
  using Base::config_;
  using Base::down_ba_;
  using Base::down_bb_;
  using Base::down_bc_;
  using Base::gate_bb_;
  using Base::gate_bc_;
  using Base::gate_up_ba_;
  using Base::m_local_num_;
  using Base::tp_part_idx;
  using Base::up_bb_;
  using Base::up_bc_;

 public:
  using typename Base::input_t;
  using typename Base::output_t;

  AMX_FP8_PERCHANNEL_MOE_TP() = default;

  AMX_FP8_PERCHANNEL_MOE_TP(GeneralMOEConfig config, int tp_part_idx_ = 0) : Base(config, tp_part_idx_) {
    // Initialization now happens in derived_init() which is called by base constructor
  }

  void derived_init() {
    auto& quant_config = config_.quant_config;
    if (!quant_config.per_channel) {
      throw std::runtime_error("KT-Kernel FP8 Per-Channel MoE requires per_channel=true");
    }
    // Backend reflects the compile-time GEMM path: AMX tiles when __AMXBF16__ etc. are
    // defined, otherwise the AVX512-BF16 fallback in amx_raw_kernels.hpp::float_mat_vec.
    constexpr const char* backend = amx::AMX_AVAILABLE ? "AMX" : "AVX512-BF16";
    printf("Created FP8_PERCHANNEL_MOE_TP %d at numa %d (backend=%s)\n", tp_part_idx,
           numa_node_of_cpu(sched_getcpu()), backend);
  }

  ~AMX_FP8_PERCHANNEL_MOE_TP() = default;

  // ============================================================================
  // CRTP buffer creation - per-channel (no group_size needed)
  // ============================================================================

  size_t buffer_a_required_size_impl(size_t m, size_t k) const { return T::BufferA::required_size(m, k); }
  size_t buffer_b_required_size_impl(size_t n, size_t k) const {
    // Per-channel: weight size + n scales (no group_size)
    return T::BufferB::required_size(n, k);
  }
  size_t buffer_c_required_size_impl(size_t m, size_t n) const { return T::BufferC::required_size(m, n); }

  std::shared_ptr<typename T::BufferA> make_buffer_a_impl(size_t m, size_t k, void* data) const {
    return std::make_shared<typename T::BufferA>(m, k, data);
  }
  std::shared_ptr<typename T::BufferB> make_buffer_b_impl(size_t n, size_t k, void* data) const {
    // Per-channel BufferB doesn't need group_size
    return std::make_shared<typename T::BufferB>(n, k, data);
  }
  std::shared_ptr<typename T::BufferC> make_buffer_c_impl(size_t m, size_t n, void* data) const {
    return std::make_shared<typename T::BufferC>(m, n, data);
  }

  // ============================================================================
  // CRTP virtual points - GEMM dispatch (per-channel)
  // ============================================================================

  void do_gate_up_gemm(bool do_up, int expert_idx, int ith, int nth, int qlen) {
    int m = m_local_num_[expert_idx];
    auto& ba = gate_up_ba_[expert_idx];
    auto& bb = do_up ? up_bb_[expert_idx] : gate_bb_[expert_idx];
    auto& bc = do_up ? up_bc_[expert_idx] : gate_bc_[expert_idx];

    // Per-channel: use vec_mul_perchannel instead of vec_mul_kgroup
    amx::float_mat_vec_perchannel<T>(m, config_.intermediate_size, config_.hidden_size, ba.get(), bb.get(), bc.get(),
                                     ith, nth);
  }

  void do_down_gemm(int expert_idx, int ith, int nth, int qlen) {
    int m = m_local_num_[expert_idx];

    amx::float_mat_vec_perchannel<T>(m, config_.hidden_size, config_.intermediate_size, down_ba_[expert_idx].get(),
                                     down_bb_[expert_idx].get(), down_bc_[expert_idx].get(), ith, nth);
  }

  // Fast 64-byte (512-bit) memcpy using AVX512
  static inline void fast_memcpy_64(void* __restrict dst, const void* __restrict src) {
    __m512i data = _mm512_loadu_si512(src);
    _mm512_storeu_si512(dst, data);
  }

  // Fast memcpy for arbitrary sizes using AVX512
  static inline void fast_memcpy(void* __restrict dst, const void* __restrict src, size_t bytes) {
#if defined(__AVX512F__)
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    size_t chunks = bytes / 64;
    for (size_t i = 0; i < chunks; i++) {
      fast_memcpy_64(d, s);
      d += 64;
      s += 64;
    }
    bytes -= chunks * 64;
    if (bytes > 0) {
      std::memcpy(d, s, bytes);
    }
#else
    std::memcpy(dst, src, bytes);
#endif
  }

  /**
   * @brief Unpack a single N_STEP x K_STEP block from packed BufferB format to n-major format
   *
   * This is the inverse of the packing done in BufferBFP8PerChannelImpl::from_mat.
   * Uses an in-register 64-bit transpose instead of vpgatherqq to eliminate gather latency.
   *
   * @param src Pointer to packed data (N_STEP * K_STEP bytes in packed layout)
   * @param dst Pointer to destination in n-major layout
   * @param dst_row_stride Row stride in destination buffer (number of columns in full matrix)
   */
  static inline void unpack_nk_block(const uint8_t* __restrict src, uint8_t* __restrict dst, size_t dst_row_stride) {
    static constexpr int row_map[8] = {0, 16, 4, 20, 8, 24, 12, 28};
#if defined(__AVX512VBMI__)
    const __m512i z0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 0));
    const __m512i z1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 64));
    const __m512i z2 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 128));
    const __m512i z3 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 192));
    const __m512i z4 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 256));
    const __m512i z5 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 320));
    const __m512i z6 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 384));
    const __m512i z7 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 448));

    const __m512i z8 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 512));
    const __m512i z9 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 576));
    const __m512i z10 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 640));
    const __m512i z11 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 704));
    const __m512i z12 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 768));
    const __m512i z13 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 832));
    const __m512i z14 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 896));
    const __m512i z15 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 960));

    const __m512i a0 = _mm512_unpacklo_epi64(z0, z1);
    const __m512i a1 = _mm512_unpackhi_epi64(z0, z1);
    const __m512i a2 = _mm512_unpacklo_epi64(z2, z3);
    const __m512i a3 = _mm512_unpackhi_epi64(z2, z3);
    const __m512i a4 = _mm512_unpacklo_epi64(z4, z5);
    const __m512i a5 = _mm512_unpackhi_epi64(z4, z5);
    const __m512i a6 = _mm512_unpacklo_epi64(z6, z7);
    const __m512i a7 = _mm512_unpackhi_epi64(z6, z7);

    const __m512i b0 = _mm512_unpacklo_epi64(z8, z9);
    const __m512i b1 = _mm512_unpackhi_epi64(z8, z9);
    const __m512i b2 = _mm512_unpacklo_epi64(z10, z11);
    const __m512i b3 = _mm512_unpackhi_epi64(z10, z11);
    const __m512i b4 = _mm512_unpacklo_epi64(z12, z13);
    const __m512i b5 = _mm512_unpackhi_epi64(z12, z13);
    const __m512i b6 = _mm512_unpacklo_epi64(z14, z15);
    const __m512i b7 = _mm512_unpackhi_epi64(z14, z15);

    alignas(64) static constexpr uint8_t kRowPerm[4][64] = {
        {0,  1,  8,  9,  16, 17, 24, 25, 32,  33,  40,  41,  48,  49,  56,  57,
         64, 65, 72, 73, 80, 81, 88, 89, 96,  97,  104, 105, 112, 113, 120, 121,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0},
        {2,  3,  10, 11, 18, 19, 26, 27, 34,  35,  42,  43,  50,  51,  58,  59,
         66, 67, 74, 75, 82, 83, 90, 91, 98,  99,  106, 107, 114, 115, 122, 123,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0},
        {4,  5,  12, 13, 20, 21, 28, 29, 36,  37,  44,  45,  52,  53,  60,  61,
         68, 69, 76, 77, 84, 85, 92, 93, 100, 101, 108, 109, 116, 117, 124, 125,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0},
        {6,  7,  14, 15, 22, 23, 30, 31, 38,  39,  46,  47,  54,  55,  62,  63,
         70, 71, 78, 79, 86, 87, 94, 95, 102, 103, 110, 111, 118, 119, 126, 127,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0,
         0,  0,  0,  0,  0,  0,  0,  0,  0,   0,   0,   0,   0,   0,   0,   0},
    };
    const __m512i perm0 = _mm512_load_si512(kRowPerm[0]);
    const __m512i perm1 = _mm512_load_si512(kRowPerm[1]);
    const __m512i perm2 = _mm512_load_si512(kRowPerm[2]);
    const __m512i perm3 = _mm512_load_si512(kRowPerm[3]);

    auto emit_row4 = [&](__m512i v_lo, __m512i v_hi, int rb) {
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (size_t)(rb + 0) * dst_row_stride),
                          _mm512_castsi512_si256(_mm512_permutex2var_epi8(v_lo, perm0, v_hi)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (size_t)(rb + 1) * dst_row_stride),
                          _mm512_castsi512_si256(_mm512_permutex2var_epi8(v_lo, perm1, v_hi)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (size_t)(rb + 2) * dst_row_stride),
                          _mm512_castsi512_si256(_mm512_permutex2var_epi8(v_lo, perm2, v_hi)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (size_t)(rb + 3) * dst_row_stride),
                          _mm512_castsi512_si256(_mm512_permutex2var_epi8(v_lo, perm3, v_hi)));
    };

    {
      const __m512i tl0 = _mm512_shuffle_i64x2(a0, a2, 0x88);
      const __m512i tl1 = _mm512_shuffle_i64x2(a0, a2, 0xDD);
      const __m512i tl2 = _mm512_shuffle_i64x2(a4, a6, 0x88);
      const __m512i tl3 = _mm512_shuffle_i64x2(a4, a6, 0xDD);
      const __m512i th0 = _mm512_shuffle_i64x2(b0, b2, 0x88);
      const __m512i th1 = _mm512_shuffle_i64x2(b0, b2, 0xDD);
      const __m512i th2 = _mm512_shuffle_i64x2(b4, b6, 0x88);
      const __m512i th3 = _mm512_shuffle_i64x2(b4, b6, 0xDD);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0x88), _mm512_shuffle_i64x2(th0, th2, 0x88), row_map[0]);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0xDD), _mm512_shuffle_i64x2(th0, th2, 0xDD), row_map[4]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0x88), _mm512_shuffle_i64x2(th1, th3, 0x88), row_map[2]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0xDD), _mm512_shuffle_i64x2(th1, th3, 0xDD), row_map[6]);
    }
    {
      const __m512i tl0 = _mm512_shuffle_i64x2(a1, a3, 0x88);
      const __m512i tl1 = _mm512_shuffle_i64x2(a1, a3, 0xDD);
      const __m512i tl2 = _mm512_shuffle_i64x2(a5, a7, 0x88);
      const __m512i tl3 = _mm512_shuffle_i64x2(a5, a7, 0xDD);
      const __m512i th0 = _mm512_shuffle_i64x2(b1, b3, 0x88);
      const __m512i th1 = _mm512_shuffle_i64x2(b1, b3, 0xDD);
      const __m512i th2 = _mm512_shuffle_i64x2(b5, b7, 0x88);
      const __m512i th3 = _mm512_shuffle_i64x2(b5, b7, 0xDD);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0x88), _mm512_shuffle_i64x2(th0, th2, 0x88), row_map[1]);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0xDD), _mm512_shuffle_i64x2(th0, th2, 0xDD), row_map[5]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0x88), _mm512_shuffle_i64x2(th1, th3, 0x88), row_map[3]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0xDD), _mm512_shuffle_i64x2(th1, th3, 0xDD), row_map[7]);
    }
#elif defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const __m512i a0 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 0)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 64)));
    const __m512i a1 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 0)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 64)));
    const __m512i a2 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 128)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 192)));
    const __m512i a3 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 128)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 192)));
    const __m512i a4 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 256)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 320)));
    const __m512i a5 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 256)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 320)));
    const __m512i a6 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 384)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 448)));
    const __m512i a7 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 384)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 448)));

    const __m512i b0 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 512)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 576)));
    const __m512i b1 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 512)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 576)));
    const __m512i b2 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 640)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 704)));
    const __m512i b3 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 640)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 704)));
    const __m512i b4 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 768)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 832)));
    const __m512i b5 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 768)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 832)));
    const __m512i b6 = _mm512_unpacklo_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 896)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 960)));
    const __m512i b7 = _mm512_unpackhi_epi64(_mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 896)),
                                             _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + 960)));

    auto emit_row4 = [&](__m512i v_lo, __m512i v_hi, int rb) {
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 0) * dst_row_stride + 0),
                       _mm512_cvtepi64_epi16(v_lo));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 0) * dst_row_stride + 16),
                       _mm512_cvtepi64_epi16(v_hi));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 1) * dst_row_stride + 0),
                       _mm512_cvtepi64_epi16(_mm512_srli_epi64(v_lo, 16)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 1) * dst_row_stride + 16),
                       _mm512_cvtepi64_epi16(_mm512_srli_epi64(v_hi, 16)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 2) * dst_row_stride + 0),
                       _mm512_cvtepi64_epi16(_mm512_srli_epi64(v_lo, 32)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 2) * dst_row_stride + 16),
                       _mm512_cvtepi64_epi16(_mm512_srli_epi64(v_hi, 32)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 3) * dst_row_stride + 0),
                       _mm512_cvtepi64_epi16(_mm512_srli_epi64(v_lo, 48)));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + (size_t)(rb + 3) * dst_row_stride + 16),
                       _mm512_cvtepi64_epi16(_mm512_srli_epi64(v_hi, 48)));
    };

    {
      const __m512i tl0 = _mm512_shuffle_i64x2(a0, a2, 0x88);
      const __m512i tl1 = _mm512_shuffle_i64x2(a0, a2, 0xDD);
      const __m512i tl2 = _mm512_shuffle_i64x2(a4, a6, 0x88);
      const __m512i tl3 = _mm512_shuffle_i64x2(a4, a6, 0xDD);
      const __m512i th0 = _mm512_shuffle_i64x2(b0, b2, 0x88);
      const __m512i th1 = _mm512_shuffle_i64x2(b0, b2, 0xDD);
      const __m512i th2 = _mm512_shuffle_i64x2(b4, b6, 0x88);
      const __m512i th3 = _mm512_shuffle_i64x2(b4, b6, 0xDD);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0x88), _mm512_shuffle_i64x2(th0, th2, 0x88), row_map[0]);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0xDD), _mm512_shuffle_i64x2(th0, th2, 0xDD), row_map[4]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0x88), _mm512_shuffle_i64x2(th1, th3, 0x88), row_map[2]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0xDD), _mm512_shuffle_i64x2(th1, th3, 0xDD), row_map[6]);
    }
    {
      const __m512i tl0 = _mm512_shuffle_i64x2(a1, a3, 0x88);
      const __m512i tl1 = _mm512_shuffle_i64x2(a1, a3, 0xDD);
      const __m512i tl2 = _mm512_shuffle_i64x2(a5, a7, 0x88);
      const __m512i tl3 = _mm512_shuffle_i64x2(a5, a7, 0xDD);
      const __m512i th0 = _mm512_shuffle_i64x2(b1, b3, 0x88);
      const __m512i th1 = _mm512_shuffle_i64x2(b1, b3, 0xDD);
      const __m512i th2 = _mm512_shuffle_i64x2(b5, b7, 0x88);
      const __m512i th3 = _mm512_shuffle_i64x2(b5, b7, 0xDD);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0x88), _mm512_shuffle_i64x2(th0, th2, 0x88), row_map[1]);
      emit_row4(_mm512_shuffle_i64x2(tl0, tl2, 0xDD), _mm512_shuffle_i64x2(th0, th2, 0xDD), row_map[5]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0x88), _mm512_shuffle_i64x2(th1, th3, 0x88), row_map[3]);
      emit_row4(_mm512_shuffle_i64x2(tl1, tl3, 0xDD), _mm512_shuffle_i64x2(th1, th3, 0xDD), row_map[7]);
    }
#else
    const uint64_t* src64 = reinterpret_cast<const uint64_t*>(src);
    for (int packed_i = 0; packed_i < 8; packed_i++) {
      const int base_row = row_map[packed_i];
      for (int r = 0; r < 4; r++) {
        uint8_t* row_dst = dst + (size_t)(base_row + r) * dst_row_stride;
        const int shift = r * 16;
        for (int j = 0; j < 16; j++) {
          const uint16_t v = static_cast<uint16_t>(src64[8 * j + packed_i] >> shift);
          std::memcpy(row_dst + (size_t)j * 2, &v, sizeof(v));
        }
      }
    }
#endif
  }

  /**
   * @brief Unpack 4 consecutive N_STEP x K_STEP blocks to n-major layout
   *
   * @param src Array of 4 source pointers (each pointing to a 32x32 packed block)
   * @param dst Destination pointer in n-major layout
   * @param dst_row_stride Row stride in destination buffer
   */
  static inline void unpack_4nk_blocks(const uint8_t* __restrict src[4], uint8_t* __restrict dst,
                                       size_t dst_row_stride) {
#if defined(__AVX512VBMI__) || (defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__))
    for (int b = 0; b < 4; b++) {
      unpack_nk_block(src[b], dst + (size_t)b * 32, dst_row_stride);
    }
#else
    static constexpr int row_map[8] = {0, 16, 4, 20, 8, 24, 12, 28};
    const uint64_t* __restrict src0 = reinterpret_cast<const uint64_t*>(src[0]);
    const uint64_t* __restrict src1 = reinterpret_cast<const uint64_t*>(src[1]);
    const uint64_t* __restrict src2 = reinterpret_cast<const uint64_t*>(src[2]);
    const uint64_t* __restrict src3 = reinterpret_cast<const uint64_t*>(src[3]);

    for (int packed_i = 0; packed_i < 8; packed_i++) {
      const int base_row = row_map[packed_i];
      for (int r = 0; r < 4; r++) {
        uint8_t* __restrict row_dst = dst + (size_t)(base_row + r) * dst_row_stride;
        const int shift = r * 16;
        for (int j = 0; j < 16; j++) {
          const uint16_t v0 = static_cast<uint16_t>(src0[8 * j + packed_i] >> shift);
          const uint16_t v1 = static_cast<uint16_t>(src1[8 * j + packed_i] >> shift);
          const uint16_t v2 = static_cast<uint16_t>(src2[8 * j + packed_i] >> shift);
          const uint16_t v3 = static_cast<uint16_t>(src3[8 * j + packed_i] >> shift);
          std::memcpy(row_dst + (size_t)j * 2, &v0, sizeof(v0));
          std::memcpy(row_dst + 32 + (size_t)j * 2, &v1, sizeof(v1));
          std::memcpy(row_dst + 64 + (size_t)j * 2, &v2, sizeof(v2));
          std::memcpy(row_dst + 96 + (size_t)j * 2, &v3, sizeof(v3));
        }
      }
    }
#endif
  }

  /**
   * @brief Reconstruct weights for a single expert to the output buffers (per-channel version)
   *
   * Directly unpacks from packed BufferB format to n-major GPU buffers without intermediate storage.
   * Scale handling is simplified for per-channel quantization (linear copy instead of block-wise).
   *
   * @param gpu_tp_count Number of GPU TP parts (1, 2, 4, or 8)
   * @param cpu_tp_count Number of CPU TP parts
   * @param expert_id Expert index to process
   * @param full_config Full configuration (before CPU TP split)
   * @param w13_weight_ptrs Pointers to gate+up weight buffers (one per GPU TP)
   * @param w13_scale_ptrs Pointers to gate+up scale buffers (one per GPU TP)
   * @param w2_weight_ptrs Pointers to down weight buffers (one per GPU TP)
   * @param w2_scale_ptrs Pointers to down scale buffers (one per GPU TP)
   */
  void write_weights_to_buffer(int gpu_tp_count, [[maybe_unused]] int cpu_tp_count, int expert_id,
                               const GeneralMOEConfig& full_config, const std::vector<uintptr_t>& w13_weight_ptrs,
                               const std::vector<uintptr_t>& w13_scale_ptrs,
                               const std::vector<uintptr_t>& w2_weight_ptrs,
                               const std::vector<uintptr_t>& w2_scale_ptrs) const {
    auto& config = config_;
    auto pool = config.pool->get_subpool(tp_part_idx);

    constexpr int N_STEP = T::N_STEP;
    constexpr int K_STEP = T::K_STEP;
    constexpr int N_BLOCK = T::N_BLOCK;
    constexpr int K_BLOCK = T::K_BLOCK;

    // ========= W13 (gate+up): Shape [intermediate, hidden], split by N only =========
    const int cpu_n_w13 = config.intermediate_size;
    const int cpu_k_w13 = config.hidden_size;
    const int gpu_n_w13 = full_config.intermediate_size / gpu_tp_count;
    const int gpu_k_w13 = full_config.hidden_size;
    const int global_n_offset_w13 = tp_part_idx * cpu_n_w13;

    const size_t gpu_w13_weight_per_mat = (size_t)gpu_n_w13 * gpu_k_w13;
    // Per-channel scale: shape [n] for each matrix
    const size_t gpu_w13_scale_per_mat = (size_t)gpu_n_w13;

    // ========= W2 (down): Shape [hidden, intermediate], split by K =========
    const int cpu_n_w2 = config.hidden_size;
    const int cpu_k_w2 = config.intermediate_size;
    const int gpu_n_w2 = full_config.hidden_size;
    const int gpu_k_w2 = full_config.intermediate_size / gpu_tp_count;
    const int global_k_offset_w2 = tp_part_idx * cpu_k_w2;

    const size_t gpu_w2_weight_per_mat = (size_t)gpu_n_w2 * gpu_k_w2;
    // Per-channel scale for down: shape [hidden_size] - not split by K
    const size_t gpu_w2_scale_per_mat = (size_t)gpu_n_w2;

    // ========= Optimized job layout =========
    constexpr int NUM_W13_TASKS = 32;  // Per matrix (gate or up), total 64 for w13
    constexpr int NUM_W2_TASKS = 32;   // For down matrix
    constexpr int SCALE_TASKS = 3;     // gate_scale, up_scale, down_scale

    const int total_tasks = NUM_W13_TASKS * 2 + NUM_W2_TASKS + SCALE_TASKS;

    // Calculate N_STEP blocks per task (must be N_STEP aligned for correct BufferB addressing)
    const int w13_n_steps = div_up(cpu_n_w13, N_STEP);
    const int w13_steps_per_task = div_up(w13_n_steps, NUM_W13_TASKS);
    const int w2_n_steps = div_up(cpu_n_w2, N_STEP);
    const int w2_steps_per_task = div_up(w2_n_steps, NUM_W2_TASKS);

    pool->do_work_stealing_job(
        total_tasks, nullptr,
        [=, &w13_weight_ptrs, &w13_scale_ptrs, &w2_weight_ptrs, &w2_scale_ptrs, this](int task_id) {
          if (task_id < NUM_W13_TASKS * 2) {
            // ========= W13 weight task: process chunk of rows x full K =========
            const bool is_up = task_id >= NUM_W13_TASKS;
            const int chunk_idx = task_id % NUM_W13_TASKS;
            const auto& bb = is_up ? up_bb_[expert_id] : gate_bb_[expert_id];

            // Calculate row range for this task (N_STEP aligned)
            const int step_start = chunk_idx * w13_steps_per_task;
            const int step_end = std::min(step_start + w13_steps_per_task, w13_n_steps);
            if (step_start >= w13_n_steps) return;
            const int chunk_n_start = step_start * N_STEP;
            const int chunk_n_end = std::min(step_end * N_STEP, cpu_n_w13);

            // Process each N_STEP within this chunk
            for (int local_n_start = chunk_n_start; local_n_start < chunk_n_end; local_n_start += N_STEP) {
              // Calculate GPU target and offset for each N_STEP (may cross GPU TP boundaries)
              const int global_n = global_n_offset_w13 + local_n_start;
              const int target_gpu = global_n / gpu_n_w13;
              const int n_in_gpu = global_n % gpu_n_w13;

              uint8_t* weight_base = (uint8_t*)w13_weight_ptrs[target_gpu];
              // Pointer already points to current expert's location, only add offset for up matrix
              const size_t expert_weight_off = is_up ? gpu_w13_weight_per_mat : 0;

              // Calculate N_BLOCK info for source addressing
              const int n_block_idx = local_n_start / N_BLOCK;
              const int n_block_begin = n_block_idx * N_BLOCK;
              const int n_block_size = std::min(N_BLOCK, cpu_n_w13 - n_block_begin);
              const int n_in_block = local_n_start - n_block_begin;

              // Process all K in groups of 4 K_STEPs when possible for cache efficiency
              for (int k_block_begin = 0; k_block_begin < cpu_k_w13; k_block_begin += K_BLOCK) {
                const int k_block_size = std::min(K_BLOCK, cpu_k_w13 - k_block_begin);

                // Try to process 4 K_STEPs at once (128 columns = 2 cache lines per row)
                int k_begin = 0;
                for (; k_begin + 4 * K_STEP <= k_block_size; k_begin += 4 * K_STEP) {
                  const uint8_t* src_ptrs[4];
                  for (int i = 0; i < 4; i++) {
                    src_ptrs[i] = bb->b + (size_t)n_block_begin * cpu_k_w13 + (size_t)k_block_begin * n_block_size +
                                  (size_t)n_in_block * k_block_size + (size_t)(k_begin + i * K_STEP) * N_STEP;
                  }
                  uint8_t* dst =
                      weight_base + expert_weight_off + (size_t)n_in_gpu * gpu_k_w13 + k_block_begin + k_begin;
                  unpack_4nk_blocks(src_ptrs, dst, gpu_k_w13);
                }

                // Handle remaining K_STEPs one by one
                for (; k_begin < k_block_size; k_begin += K_STEP) {
                  const uint8_t* src = bb->b + (size_t)n_block_begin * cpu_k_w13 +
                                       (size_t)k_block_begin * n_block_size + (size_t)n_in_block * k_block_size +
                                       (size_t)k_begin * N_STEP;
                  uint8_t* dst =
                      weight_base + expert_weight_off + (size_t)n_in_gpu * gpu_k_w13 + k_block_begin + k_begin;
                  unpack_nk_block(src, dst, gpu_k_w13);
                }
              }
            }

          } else if (task_id < NUM_W13_TASKS * 2 + NUM_W2_TASKS) {
            // ========= W2 weight task: process chunk of rows x all K slices =========
            const int chunk_idx = task_id - NUM_W13_TASKS * 2;
            const auto& bb = down_bb_[expert_id];

            // Calculate row range for this task (N_STEP aligned)
            const int step_start = chunk_idx * w2_steps_per_task;
            const int step_end = std::min(step_start + w2_steps_per_task, w2_n_steps);
            if (step_start >= w2_n_steps) return;
            const int chunk_n_start = step_start * N_STEP;
            const int chunk_n_end = std::min(step_end * N_STEP, cpu_n_w2);

            // Process each N_STEP within this chunk
            for (int local_n_start = chunk_n_start; local_n_start < chunk_n_end; local_n_start += N_STEP) {
              // Calculate N_BLOCK info for source addressing
              const int n_block_idx = local_n_start / N_BLOCK;
              const int n_block_begin = n_block_idx * N_BLOCK;
              const int n_block_size = std::min(N_BLOCK, cpu_n_w2 - n_block_begin);
              const int n_in_block = local_n_start - n_block_begin;

              // Process all K slices (each slice goes to a different GPU TP)
              for (int k_slice_start = 0; k_slice_start < cpu_k_w2; k_slice_start += gpu_k_w2) {
                const int k_slice_end = std::min(k_slice_start + gpu_k_w2, cpu_k_w2);

                const int global_k_start = global_k_offset_w2 + k_slice_start;
                const int target_gpu = global_k_start / gpu_k_w2;
                const int k_in_gpu_base = global_k_start % gpu_k_w2;

                uint8_t* weight_base = (uint8_t*)w2_weight_ptrs[target_gpu];
                // Pointer already points to current expert's location
                const size_t expert_weight_off = 0;

                // Process K within this slice, trying 4 K_STEPs at once when aligned
                for (int k_abs = k_slice_start; k_abs < k_slice_end;) {
                  const int k_block_idx = k_abs / K_BLOCK;
                  const int k_block_begin = k_block_idx * K_BLOCK;
                  const int k_block_size = std::min(K_BLOCK, cpu_k_w2 - k_block_begin);
                  const int k_in_block = k_abs - k_block_begin;
                  const int k_in_gpu = k_in_gpu_base + (k_abs - k_slice_start);

                  // Check if we can process 4 K_STEPs at once
                  const int remaining_in_block = k_block_size - k_in_block;
                  const int remaining_in_slice = k_slice_end - k_abs;

                  if (remaining_in_block >= 4 * K_STEP && remaining_in_slice >= 4 * K_STEP) {
                    const uint8_t* src_ptrs[4];
                    for (int i = 0; i < 4; i++) {
                      src_ptrs[i] = bb->b + (size_t)n_block_begin * cpu_k_w2 + (size_t)k_block_begin * n_block_size +
                                    (size_t)n_in_block * k_block_size + (size_t)(k_in_block + i * K_STEP) * N_STEP;
                    }
                    uint8_t* dst = weight_base + expert_weight_off + (size_t)local_n_start * gpu_k_w2 + k_in_gpu;
                    unpack_4nk_blocks(src_ptrs, dst, gpu_k_w2);
                    k_abs += 4 * K_STEP;
                  } else {
                    const uint8_t* src = bb->b + (size_t)n_block_begin * cpu_k_w2 +
                                         (size_t)k_block_begin * n_block_size + (size_t)n_in_block * k_block_size +
                                         (size_t)k_in_block * N_STEP;
                    uint8_t* dst = weight_base + expert_weight_off + (size_t)local_n_start * gpu_k_w2 + k_in_gpu;
                    unpack_nk_block(src, dst, gpu_k_w2);
                    k_abs += K_STEP;
                  }
                }
              }
            }

          } else {
            // ========= Scale copy task: per-channel (simple linear copy) =========
            const int scale_task_id = task_id - NUM_W13_TASKS * 2 - NUM_W2_TASKS;

            if (scale_task_id < 2) {
              // Gate (0) or Up (1) scale copy - per-channel: [intermediate_size]
              const bool is_up = scale_task_id == 1;
              const auto& bb = is_up ? up_bb_[expert_id] : gate_bb_[expert_id];

              // W13 per-channel scales: copy N range corresponding to this CPU TP
              // Each GPU TP gets [gpu_n_w13] scales
              const int n_start_global = global_n_offset_w13;

              for (int local_n = 0; local_n < cpu_n_w13;) {
                const int global_n = n_start_global + local_n;
                const int target_gpu = global_n / gpu_n_w13;
                const int n_in_gpu = global_n % gpu_n_w13;

                // Calculate how many scales to copy to this GPU TP
                const int remaining_in_gpu = gpu_n_w13 - n_in_gpu;
                const int remaining_local = cpu_n_w13 - local_n;
                const int copy_count = std::min(remaining_in_gpu, remaining_local);

                float* scale_dst = (float*)w13_scale_ptrs[target_gpu];
                // Pointer already points to current expert's location, only add offset for up matrix
                const size_t expert_scale_off = is_up ? gpu_w13_scale_per_mat : 0;

                fast_memcpy(scale_dst + expert_scale_off + n_in_gpu, bb->d + local_n, copy_count * sizeof(float));

                local_n += copy_count;
              }
            } else {
              // Down scale copy (scale_task_id == 2) - per-channel: [hidden_size]
              const auto& bb = down_bb_[expert_id];

              // W2 per-channel scales: shape [hidden_size], not split by K
              // All GPU TPs get the same scales (full hidden_size)
              // However, since K is split, we need to write to each GPU TP
              for (int gpu_idx = 0; gpu_idx < gpu_tp_count; gpu_idx++) {
                // Check if this CPU TP contributes to this GPU TP's K range
                const int gpu_k_start = gpu_idx * gpu_k_w2;
                const int gpu_k_end = gpu_k_start + gpu_k_w2;
                const int cpu_k_start = global_k_offset_w2;
                const int cpu_k_end = cpu_k_start + cpu_k_w2;

                // Check for overlap
                if (cpu_k_start < gpu_k_end && cpu_k_end > gpu_k_start) {
                  // This CPU TP contributes to this GPU TP
                  // Only the first CPU TP for this GPU should write scales
                  if (cpu_k_start == gpu_k_start || cpu_k_start % gpu_k_w2 == 0) {
                    float* scale_dst = (float*)w2_scale_ptrs[gpu_idx];
                    // Pointer already points to current expert's location
                    fast_memcpy(scale_dst, bb->d, cpu_n_w2 * sizeof(float));
                  }
                }
              }
            }
          }
        },
        nullptr);
  }

  /**
   * @brief Load FP8 weights from contiguous memory layout with per-channel scales
   *
   * Loads weights from config_.gate_proj, up_proj, down_proj with scales
   * from config_.gate_scale, up_scale, down_scale.
   *
   * Per-channel scale shape: [n] (one scale per output channel)
   */
  void load_weights() {
    const uint64_t* physical_to_logical_map = (const uint64_t*)config_.physical_to_logical_map;
    auto pool = config_.pool->get_subpool(tp_part_idx);

    if (config_.gate_scale == nullptr) {
      throw std::runtime_error("FP8 Per-Channel MoE requires scale pointers.");
    }

    // load gate and up weights
    int nth = T::recommended_nth(config_.intermediate_size);
    pool->do_work_stealing_job(
        nth * config_.expert_num, nullptr,
        [this, nth, physical_to_logical_map](int task_id) {
          uint64_t expert_idx = task_id / nth;
          uint64_t logical_expert_id = expert_map(physical_to_logical_map, expert_idx);
          int ith = task_id % nth;

          // Per-channel scale: shape [intermediate_size] for gate/up
          const size_t weight_offset = logical_expert_id * config_.intermediate_size * config_.hidden_size;
          const size_t scale_offset = logical_expert_id * config_.intermediate_size;

          // gate part
          gate_bb_[expert_idx]->from_mat((uint8_t*)config_.gate_proj + weight_offset,
                                         (float*)config_.gate_scale + scale_offset, ith, nth);
          // up part
          up_bb_[expert_idx]->from_mat((uint8_t*)config_.up_proj + weight_offset,
                                       (float*)config_.up_scale + scale_offset, ith, nth);
        },
        nullptr);

    // load down weights
    nth = T::recommended_nth(config_.hidden_size);
    pool->do_work_stealing_job(
        nth * config_.expert_num, nullptr,
        [this, nth, physical_to_logical_map](int task_id) {
          uint64_t expert_idx = task_id / nth;
          uint64_t logical_expert_id = expert_map(physical_to_logical_map, expert_idx);
          int ith = task_id % nth;

          // Per-channel scale: shape [hidden_size] for down
          const size_t weight_offset = logical_expert_id * config_.intermediate_size * config_.hidden_size;
          const size_t scale_offset = logical_expert_id * config_.hidden_size;

          // down part
          down_bb_[expert_idx]->from_mat((uint8_t*)config_.down_proj + weight_offset,
                                         (float*)config_.down_scale + scale_offset, ith, nth);
        },
        nullptr);
  }
};

/**
 * @brief TP_MOE specialization for FP8 Per-Channel MoE
 */
template <typename K>
class TP_MOE<AMX_FP8_PERCHANNEL_MOE_TP<K>> : public TP_MOE<AMX_MOE_BASE<K, AMX_FP8_PERCHANNEL_MOE_TP<K>>> {
 public:
  using Base = TP_MOE<AMX_MOE_BASE<K, AMX_FP8_PERCHANNEL_MOE_TP<K>>>;
  using Base::Base;

  /**
   * @brief Write weights and scales to GPU buffer for a single expert
   *
   * This method coordinates all CPU TP parts to write their portions
   * of weights and scales to the GPU buffers.
   *
   * @param gpu_tp_count Number of GPU TP parts
   * @param expert_id Expert index to write
   * @param w13_weight_ptrs Pointers to gate+up weight buffers (one per GPU TP)
   * @param w13_scale_ptrs Pointers to gate+up scale buffers (one per GPU TP)
   * @param w2_weight_ptrs Pointers to down weight buffers (one per GPU TP)
   * @param w2_scale_ptrs Pointers to down scale buffers (one per GPU TP)
   */
  void write_weight_scale_to_buffer(int gpu_tp_count, int expert_id, const std::vector<uintptr_t>& w13_weight_ptrs,
                                    const std::vector<uintptr_t>& w13_scale_ptrs,
                                    const std::vector<uintptr_t>& w2_weight_ptrs,
                                    const std::vector<uintptr_t>& w2_scale_ptrs) {
    if (this->weights_loaded == false) {
      throw std::runtime_error("Not Loaded");
    }
    if (this->tps.empty()) {
      throw std::runtime_error("No TP parts initialized");
    }
    if ((int)w13_weight_ptrs.size() != gpu_tp_count || (int)w13_scale_ptrs.size() != gpu_tp_count ||
        (int)w2_weight_ptrs.size() != gpu_tp_count || (int)w2_scale_ptrs.size() != gpu_tp_count) {
      throw std::runtime_error("Pointer arrays size must match gpu_tp_count");
    }

    this->config.pool->dispense_backend()->do_numa_job([&, this](int i) {
      this->tps[i]->write_weights_to_buffer(gpu_tp_count, this->tp_count, expert_id, this->config, w13_weight_ptrs,
                                            w13_scale_ptrs, w2_weight_ptrs, w2_scale_ptrs);
    });
  }

  void load_weights() override {
    auto& config = this->config;
    auto& tps = this->tps;
    auto& tp_count = this->tp_count;
    auto pool = config.pool;
    const uint64_t* physical_to_logical_map = (const uint64_t*)config.physical_to_logical_map;

    if (!config.quant_config.per_channel) {
      throw std::runtime_error("FP8 Per-Channel MoE requires per_channel=true");
    }

    if (config.gate_projs.empty() && config.gate_proj == nullptr) {
      throw std::runtime_error("no weight source");
    }
    const bool use_per_expert_ptrs = !config.gate_projs.empty();

    const size_t full_weight_elems = (size_t)config.intermediate_size * config.hidden_size;
    // Per-channel: scale count = output dimension
    const size_t gate_up_scale_elems = (size_t)config.intermediate_size;
    const size_t down_scale_elems = (size_t)config.hidden_size;

    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = tps[i]->config_;
      const size_t tp_weight_elems = (size_t)tpc.intermediate_size * tpc.hidden_size;
      // Per-channel scales for TP part
      const size_t tp_gate_up_scale_elems = (size_t)tpc.intermediate_size;
      const size_t tp_down_scale_elems = (size_t)tpc.hidden_size;

      tpc.gate_proj = new uint8_t[tpc.expert_num * tp_weight_elems];
      tpc.up_proj = new uint8_t[tpc.expert_num * tp_weight_elems];
      tpc.down_proj = new uint8_t[tpc.expert_num * tp_weight_elems];

      tpc.gate_scale = new float[tpc.expert_num * tp_gate_up_scale_elems];
      tpc.up_scale = new float[tpc.expert_num * tp_gate_up_scale_elems];
      tpc.down_scale = new float[tpc.expert_num * tp_down_scale_elems];

      const size_t tp_idx = (size_t)i;
      // gate/up: split by N (intermediate_size)
      const size_t gate_up_weight_src_offset = i * tp_weight_elems;
      const size_t gate_up_scale_src_offset = i * tp_gate_up_scale_elems;

      // down: split by K (intermediate_size)
      const size_t down_weight_src_col_offset = i * (size_t)tpc.intermediate_size;

      pool->get_subpool(i)->do_work_stealing_job(
          tpc.expert_num, nullptr,
          [&](int expert_id_) {
            const size_t expert_id = expert_map(physical_to_logical_map, expert_id_);

            uint8_t* gate_dst = (uint8_t*)tpc.gate_proj + expert_id * tp_weight_elems;
            uint8_t* up_dst = (uint8_t*)tpc.up_proj + expert_id * tp_weight_elems;
            uint8_t* down_dst = (uint8_t*)tpc.down_proj + expert_id * tp_weight_elems;

            float* gate_scale_dst = (float*)tpc.gate_scale + expert_id * tp_gate_up_scale_elems;
            float* up_scale_dst = (float*)tpc.up_scale + expert_id * tp_gate_up_scale_elems;
            float* down_scale_dst = (float*)tpc.down_scale + expert_id * tp_down_scale_elems;

            const uint8_t* gate_src;
            const uint8_t* up_src;
            const uint8_t* down_src;
            const float* gate_scale_src;
            const float* up_scale_src;
            const float* down_scale_src;

            if (use_per_expert_ptrs) {
              gate_src = (const uint8_t*)config.gate_projs[0][expert_id] + gate_up_weight_src_offset;
              up_src = (const uint8_t*)config.up_projs[0][expert_id] + gate_up_weight_src_offset;
              down_src = (const uint8_t*)config.down_projs[0][expert_id];

              gate_scale_src = (const float*)config.gate_scales[0][expert_id] + gate_up_scale_src_offset;
              up_scale_src = (const float*)config.up_scales[0][expert_id] + gate_up_scale_src_offset;
              down_scale_src = (const float*)config.down_scales[0][expert_id];
            } else {
              gate_src = (const uint8_t*)config.gate_proj + expert_id * full_weight_elems + gate_up_weight_src_offset;
              up_src = (const uint8_t*)config.up_proj + expert_id * full_weight_elems + gate_up_weight_src_offset;
              down_src = (const uint8_t*)config.down_proj + expert_id * full_weight_elems;

              gate_scale_src =
                  (const float*)config.gate_scale + expert_id * gate_up_scale_elems + gate_up_scale_src_offset;
              up_scale_src = (const float*)config.up_scale + expert_id * gate_up_scale_elems + gate_up_scale_src_offset;
              down_scale_src = (const float*)config.down_scale + expert_id * down_scale_elems;
            }

            // Copy gate/up weights and scales (N dimension split)
            std::memcpy(gate_dst, gate_src, tp_weight_elems);
            std::memcpy(up_dst, up_src, tp_weight_elems);
            std::memcpy(gate_scale_dst, gate_scale_src, sizeof(float) * tp_gate_up_scale_elems);
            std::memcpy(up_scale_dst, up_scale_src, sizeof(float) * tp_gate_up_scale_elems);

            // Copy down weights (K dimension split) - row by row
            for (int row = 0; row < config.hidden_size; row++) {
              const size_t src_row_offset = (size_t)row * (size_t)config.intermediate_size + down_weight_src_col_offset;
              const size_t dst_row_offset = (size_t)row * (size_t)tpc.intermediate_size;
              std::memcpy(down_dst + dst_row_offset, down_src + src_row_offset, (size_t)tpc.intermediate_size);
            }

            // Copy down scales (N dimension = hidden_size, full copy for each TP)
            std::memcpy(down_scale_dst, down_scale_src, sizeof(float) * tp_down_scale_elems);
          },
          nullptr);
    });

    try {
      DO_TPS_LOAD_WEIGHTS(pool);
    } catch (...) {
      pool->dispense_backend()->do_numa_job([&, this](int i) {
        auto& tpc = tps[i]->config_;
        delete[] (uint8_t*)tpc.gate_proj;
        delete[] (uint8_t*)tpc.up_proj;
        delete[] (uint8_t*)tpc.down_proj;
        delete[] (float*)tpc.gate_scale;
        delete[] (float*)tpc.up_scale;
        delete[] (float*)tpc.down_scale;
        tpc.gate_proj = nullptr;
        tpc.up_proj = nullptr;
        tpc.down_proj = nullptr;
        tpc.gate_scale = nullptr;
        tpc.up_scale = nullptr;
        tpc.down_scale = nullptr;
      });
      throw;
    }

    pool->dispense_backend()->do_numa_job([&, this](int i) {
      auto& tpc = tps[i]->config_;
      delete[] (uint8_t*)tpc.gate_proj;
      delete[] (uint8_t*)tpc.up_proj;
      delete[] (uint8_t*)tpc.down_proj;
      delete[] (float*)tpc.gate_scale;
      delete[] (float*)tpc.up_scale;
      delete[] (float*)tpc.down_scale;
      tpc.gate_proj = nullptr;
      tpc.up_proj = nullptr;
      tpc.down_proj = nullptr;
      tpc.gate_scale = nullptr;
      tpc.up_scale = nullptr;
      tpc.down_scale = nullptr;
    });

    this->weights_loaded = true;
  }
};

#endif  // CPUINFER_OPERATOR_AMX_FP8_PERCHANNEL_MOE_H
