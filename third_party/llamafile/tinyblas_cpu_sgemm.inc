// Adapted from
// https://github.com/Mozilla-Ocho/llamafile/blob/0.8.8/llamafile/tinyblas_cpu_sgemm.inc
// Copyrigth 2024 Mozilla Foundation.
// Copyright(c) 2024 by KVCache.AI, All Rights Reserved.

// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2024 Mozilla Foundation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tinyblas_cpu.h"

//
//
//                                ██████╗ ██╗   █████╗ ██████╗
//         ██████╗██╗██╗ ██╗██═██╗██╔══██╗██║  ██╔══██╗██╔═══╝
//         ╚═██╔═╝██║███▄██║██ ██║██████╔╝██║  ███████║██████╗
//           ██║  ██║██▀███║╚███╔╝██╔══██╗██║  ██╔══██║╔═══██║
//           ██║  ██║██║ ██║ ███║ ██████╔╝████╗██║  ██║██████║
//           ╚═╝  ╚═╝╚═╝ ╚═╝ ╚══╝ ╚═════╝ ╚═══╝╚═╝  ╚═╝╚═════╝
//
//                   BASIC LINEAR ALGEBRA SUBPROGRAMS
//
//
// This file implements multithreaded CPU matrix multiplication for the
// common contiguous use case C = Aᵀ * B. These kernels are designed to
// have excellent performance[1] for matrices that fit in the CPU cache
// without imposing any overhead such as cache filling or malloc calls.
//
// This implementation does not guarantee any upper bound with rounding
// errors, which grow along with k. Our goal's to maximally exploit the
// hardware for performance, and then use whatever resources remain for
// improving numerical accuracy.
//
// [1] J. Tunney, ‘LLaMA Now Goes Faster on CPUs’, Mar. 2024. [Online].
//     Available: https://justine.lol/matmul/. [Accessed: 29-Mar-2024].

namespace {

template <typename TC>
bool llamafile_sgemm_impl(long m, long n, long k, const void* A, long lda, const void* B, long ldb, TC* C, long ldc, int ith, int nth, int task, int Atype, int Btype, int Ctype, int precision) {
    switch (Atype) {
        case GGML_TYPE_F32: {
            if (Btype != GGML_TYPE_F32)
                return NOT_SUPPORTED;
#if defined(KT_RVV)
            // The kernel steps by the runtime VLMAX (4 lanes at VLEN=128,
            // more on wider hardware), so k must be an exact multiple of it.
            if (k % (long)__riscv_vsetvlmax_e32m1())
                return NOT_SUPPORTED;
            tinyBLAS<0, 4, vfloat32m1_t, vfloat32m1_t, float, float, TC> tb{
                k, (const float*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX512F__)
            if (k % 16)
                return NOT_SUPPORTED;
            tinyBLAS<0, 16, __m512, __m512, float, float, TC> tb{
                k, (const float*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX__) || defined(__AVX2__)
            if (k % 8)
                return NOT_SUPPORTED;
            tinyBLAS<0, 8, __m256, __m256, float, float, TC> tb{
                k, (const float*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__ARM_NEON)
            if (k % 4)
                return NOT_SUPPORTED;
            tinyBLAS<0, 4, float32x4_t, float32x4_t, float, float, TC> tb{
                k, (const float*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#else
            return NOT_SUPPORTED;
#endif
        }

        case GGML_TYPE_BF16: {
#if defined(KT_RVV)
            if (k % (long)__riscv_vsetvlmax_e32m1())
                return NOT_SUPPORTED;
            if (Btype == GGML_TYPE_F32 && n < 2) {
                tinyBLAS<0, 4, vfloat32m1_t, vfloat32m1_t, ggml_bf16_t, float, TC> tb{
                    k, (const ggml_bf16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_BF16)
                return NOT_SUPPORTED;
            tinyBLAS<0, 4, vfloat32m1_t, vfloat32m1_t, ggml_bf16_t, ggml_bf16_t, TC> tb{
                k, (const ggml_bf16_t*)A, lda, (const ggml_bf16_t*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX512BF16__)
            if (k % 32)
                return NOT_SUPPORTED;
            if (Btype == GGML_TYPE_F32 && n < 2) {
                tinyBLAS<0, 16, __m512, __m512, ggml_bf16_t, float, TC> tb{
                    k, (const ggml_bf16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_BF16)
                return NOT_SUPPORTED;
            if (!FLAG_precise) {
                tinyBLAS<0, 32, __m512, __m512bh, ggml_bf16_t, ggml_bf16_t, TC> tb{
                    k, (const ggml_bf16_t*)A, lda, (const ggml_bf16_t*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            } else {
                tinyBLAS<0, 16, __m512, __m512, ggml_bf16_t, ggml_bf16_t, TC> tb{
                    k, (const ggml_bf16_t*)A, lda, (const ggml_bf16_t*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
#elif defined(__AVX512F__)
            if (k % 16)
                return NOT_SUPPORTED;
            tinyBLAS<0, 16, __m512, __m512, ggml_bf16_t, float, TC> tb{
                k, (const ggml_bf16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX2__)
            if (k % 8)
                return NOT_SUPPORTED;
            if (Btype != GGML_TYPE_F32)
                return NOT_SUPPORTED;
            tinyBLAS<0, 8, __m256, __m256, ggml_bf16_t, float, TC> tb{
                k, (const ggml_bf16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__ARM_NEON) && !defined(_MSC_VER)
            if (k % 4)
                return NOT_SUPPORTED;
            if (Btype != GGML_TYPE_F32)
                return NOT_SUPPORTED;
            tinyBLAS<0, 4, float32x4_t, float32x4_t, ggml_bf16_t, float, TC> tb{
                k, (const ggml_bf16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#else
            return NOT_SUPPORTED;
#endif
        }

        case GGML_TYPE_F16: {
#if defined(KT_RVV)
            if (k % (long)__riscv_vsetvlmax_e32m1())
                return NOT_SUPPORTED;
            if (Btype == GGML_TYPE_F32 && n < 2) {
                tinyBLAS<0, 4, vfloat32m1_t, vfloat32m1_t, ggml_fp16_t, float, TC> tb{
                    k, (const ggml_fp16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_F16)
                return NOT_SUPPORTED;
            tinyBLAS<0, 4, vfloat32m1_t, vfloat32m1_t, ggml_fp16_t, ggml_fp16_t, TC> tb{
                k, (const ggml_fp16_t*)A, lda, (const ggml_fp16_t*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX512F__)
            if (k % 16)
                return NOT_SUPPORTED;
            if (Btype == GGML_TYPE_F32 && n < 2) {
                tinyBLAS<0, 16, __m512, __m512, ggml_fp16_t, float, TC> tb{
                    k, (const ggml_fp16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_F16)
                return NOT_SUPPORTED;
            tinyBLAS<0, 16, __m512, __m512, ggml_fp16_t, ggml_fp16_t, TC> tb{
                k, (const ggml_fp16_t*)A, lda, (const ggml_fp16_t*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif (defined(__AVX__) || defined(__AVX2__)) && defined(__F16C__)
            // if (X86_CHECK(F16C)) {
            if (k % 8)
                return NOT_SUPPORTED;
            if (Btype == GGML_TYPE_F32 && n < 2) {
                tinyBLAS<0, 8, __m256, __m256, ggml_fp16_t, float, TC> tb{
                    k, (const ggml_fp16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_F16)
                return NOT_SUPPORTED;
            tinyBLAS<0, 8, __m256, __m256, ggml_fp16_t, ggml_fp16_t, TC> tb{
                k, (const ggml_fp16_t*)A, lda, (const ggml_fp16_t*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
            // } else {
            //     return NOT_SUPPORTED;
            // }
#elif defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC) && !defined(_MSC_VER)
            if (n < 2 && !FLAG_precise)
                // TODO(jart): Why is ggml_vec_dot_f16_unroll() so fast at matvec?
                return NOT_SUPPORTED;
            if (precision == GGML_PREC_F32) {
                if (k % 4)
                    return NOT_SUPPORTED;
                if (Btype != GGML_TYPE_F32)
                    return NOT_SUPPORTED;
                tinyBLAS<0, 4, float32x4_t, float32x4_t, ggml_fp16_t, float, TC> tb{
                    k, (const ggml_fp16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            } else {
                if (k % 8)
                    return NOT_SUPPORTED;
                if (Btype == GGML_TYPE_F32)
                    return WANT_QUANTIZATION;
                if (Btype != GGML_TYPE_F16)
                    return NOT_SUPPORTED;
                tinyBLAS<0, 8, float16x8_t, float16x8_t, ggml_fp16_t, ggml_fp16_t, TC> tb{
                    k, (const ggml_fp16_t*)A, lda, (const ggml_fp16_t*)B, ldb, C, ldc, ith, nth};
                tb.matmul(m, n, task);
                return true;
            }
#elif defined(__ARM_NEON) && !defined(_MSC_VER)
            if (n < 2 && !FLAG_precise)
                // TODO(jart): Why is ggml_vec_dot_f16_unroll() so fast at matvec?
                return NOT_SUPPORTED;
            if (k % 4)
                return NOT_SUPPORTED;
            if (Btype != GGML_TYPE_F32)
                return NOT_SUPPORTED;
            tinyBLAS<0, 4, float32x4_t, float32x4_t, ggml_fp16_t, float, TC> tb{
                k, (const ggml_fp16_t*)A, lda, (const float*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#else
            return NOT_SUPPORTED;
#endif
        }

        case GGML_TYPE_Q8_0: {
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_Q8_0)
                return NOT_SUPPORTED;
#if defined(KT_RVV)
            tinyBLAS_Q0_RVV<0, block_q8_0, block_q8_0, TC> tb{
                k, (const block_q8_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX2__) || defined(__AVX512F__)
            tinyBLAS_Q0_AVX2<0, block_q8_0, block_q8_0, TC> tb{
                k, (const block_q8_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__ARM_FEATURE_DOTPROD)
            tinyBLAS_Q0_ARM<0, block_q8_0, block_q8_0, TC> tb{
                k, (const block_q8_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#else
            return NOT_SUPPORTED;
#endif
        }

        case GGML_TYPE_Q4_0: {
            if (Btype == GGML_TYPE_F32)
                return WANT_QUANTIZATION;
            if (Btype != GGML_TYPE_Q8_0)
                return NOT_SUPPORTED;
#if defined(KT_RVV)
            tinyBLAS_Q0_RVV<0, block_q4_0, block_q8_0, TC> tb{
                k, (const block_q4_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__AVX2__) || defined(__AVX512F__)
            tinyBLAS_Q0_AVX2<0, block_q4_0, block_q8_0, TC> tb{
                k, (const block_q4_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#elif defined(__ARM_FEATURE_DOTPROD)
            tinyBLAS_Q0_ARM<0, block_q4_0, block_q8_0, TC> tb{
                k, (const block_q4_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth};
            tb.matmul(m, n, task);
            return true;
#else
            return NOT_SUPPORTED;
#endif
        }

        case GGML_TYPE_MXFP4: {
            if (Btype != GGML_TYPE_Q8_0)
                return NOT_SUPPORTED;
            if (task != GGML_TASK_TYPE_COMPUTE)
                return true;

            const block_mxfp4* a = static_cast<const block_mxfp4*>(A);
            const block_q8_0* b = static_cast<const block_q8_0*>(B);
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            // ARM64 NEON 4-row MXFP4 x Q8_0 microkernel: loads each Q8_0 activation block once
            // across 4 weight rows, uses a branchless 256-entry E8M0->FP32/2 LUT, and preserves
            // the exact 2-block (sumv0 + sumv1) accumulation order of ggml_vec_dot_mxfp4_q8_0.
            static constexpr int8_t kMxfp4Vals[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
            static const float* const kE8m0Half = []() -> const float* {
                alignas(64) static float lut[256];
                for (int e = 0; e < 256; ++e) {
                    uint32_t bits = (e < 2) ? (0x00200000u << e) : (static_cast<uint32_t>(e - 1) << 23);
                    float f;
                    memcpy(&f, &bits, sizeof(float));
                    lut[e] = f;
                }
                return lut;
            }();
            const int8x16_t values = vld1q_s8(kMxfp4Vals);
            const uint8x16_t m4b = vdupq_n_u8(0x0f);
            const long nb = k;
            const long m4 = m & ~3L;
            const long tiles4 = (m4 >> 2) * n;
            const int pf_blocks = (nb >= 32) ? 16 : 0;
            for (long tile = ith; tile < tiles4; tile += nth) {
                const long i = (tile % (m4 >> 2)) << 2;
                const long j = tile / (m4 >> 2);
                const block_mxfp4* __restrict r0 = a + (i + 0) * lda;
                const block_mxfp4* __restrict r1 = a + (i + 1) * lda;
                const block_mxfp4* __restrict r2 = a + (i + 2) * lda;
                const block_mxfp4* __restrict r3 = a + (i + 3) * lda;
                const block_q8_0* __restrict y = b + j * ldb;
                if (pf_blocks == 0 && i + 7 < m) {
                    __builtin_prefetch(a + (i + 4) * lda, 0, 0);
                    __builtin_prefetch(a + (i + 5) * lda, 0, 0);
                    __builtin_prefetch(a + (i + 6) * lda, 0, 0);
                    __builtin_prefetch(a + (i + 7) * lda, 0, 0);
                }
                float32x4_t s0_0 = vdupq_n_f32(0.0f), s0_1 = vdupq_n_f32(0.0f);
                float32x4_t s1_0 = vdupq_n_f32(0.0f), s1_1 = vdupq_n_f32(0.0f);
                float32x4_t s2_0 = vdupq_n_f32(0.0f), s2_1 = vdupq_n_f32(0.0f);
                float32x4_t s3_0 = vdupq_n_f32(0.0f), s3_1 = vdupq_n_f32(0.0f);
                long ib = 0;
                for (; ib + 1 < nb; ib += 2) {
                    if (pf_blocks && ib + pf_blocks < nb) {
                        __builtin_prefetch(r0 + ib + pf_blocks, 0, 0);
                        __builtin_prefetch(r1 + ib + pf_blocks, 0, 0);
                        __builtin_prefetch(r2 + ib + pf_blocks, 0, 0);
                        __builtin_prefetch(r3 + ib + pf_blocks, 0, 0);
                    }
                    const int8x16_t y0_lo = vld1q_s8(y[ib + 0].qs);
                    const int8x16_t y0_hi = vld1q_s8(y[ib + 0].qs + 16);
                    const int8x16_t y1_lo = vld1q_s8(y[ib + 1].qs);
                    const int8x16_t y1_hi = vld1q_s8(y[ib + 1].qs + 16);
                    const float dy0 = GGML_FP16_TO_FP32(y[ib + 0].d);
                    const float dy1 = GGML_FP16_TO_FP32(y[ib + 1].d);

#define KT_MXFP4_ROW_STEP(RP, S0, S1)                                                                   \
    do {                                                                                                \
        const uint8x16_t b0 = vld1q_u8((RP)[ib + 0].qs);                                                \
        const uint8x16_t b1 = vld1q_u8((RP)[ib + 1].qs);                                                \
        const int8x16_t q0_lo = vqtbl1q_s8(values, vandq_u8(b0, m4b));                                  \
        const int8x16_t q0_hi = vqtbl1q_s8(values, vshrq_n_u8(b0, 4));                                  \
        const int8x16_t q1_lo = vqtbl1q_s8(values, vandq_u8(b1, m4b));                                  \
        const int8x16_t q1_hi = vqtbl1q_s8(values, vshrq_n_u8(b1, 4));                                  \
        const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0_lo, y0_lo), q0_hi, y0_hi);          \
        const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q1_lo, y1_lo), q1_hi, y1_hi);          \
        (S0) = vfmaq_n_f32((S0), vcvtq_f32_s32(p0), kE8m0Half[(RP)[ib + 0].e] * dy0);                   \
        (S1) = vfmaq_n_f32((S1), vcvtq_f32_s32(p1), kE8m0Half[(RP)[ib + 1].e] * dy1);                   \
    } while (0)
                    KT_MXFP4_ROW_STEP(r0, s0_0, s0_1);
                    KT_MXFP4_ROW_STEP(r1, s1_0, s1_1);
                    KT_MXFP4_ROW_STEP(r2, s2_0, s2_1);
                    KT_MXFP4_ROW_STEP(r3, s3_0, s3_1);
#undef KT_MXFP4_ROW_STEP
                }
                float res[4] = {
                    vaddvq_f32(vaddq_f32(s0_0, s0_1)),
                    vaddvq_f32(vaddq_f32(s1_0, s1_1)),
                    vaddvq_f32(vaddq_f32(s2_0, s2_1)),
                    vaddvq_f32(vaddq_f32(s3_0, s3_1)),
                };
                if (ib < nb) {
                    const block_mxfp4* rows[4] = {r0, r1, r2, r3};
                    for (int rr = 0; rr < 4; ++rr) {
                        const float d = GGML_FP16_TO_FP32(y[ib].d) * kE8m0Half[rows[rr][ib].e];
                        int sumi1 = 0, sumi2 = 0;
                        for (int q = 0; q < QK_MXFP4 / 2; ++q) {
                            sumi1 += y[ib].qs[q] * kMxfp4Vals[rows[rr][ib].qs[q] & 0xf];
                            sumi2 += y[ib].qs[q + QK_MXFP4 / 2] * kMxfp4Vals[rows[rr][ib].qs[q] >> 4];
                        }
                        res[rr] += d * (sumi1 + sumi2);
                    }
                }
                TC* dst = C + j * ldc + i;
                dst[0] = static_cast<TC>(res[0]);
                dst[1] = static_cast<TC>(res[1]);
                dst[2] = static_cast<TC>(res[2]);
                dst[3] = static_cast<TC>(res[3]);
            }
            if (m4 < m) {
                const long rem_m = m - m4;
                const long rem_jobs = rem_m * n;
                for (long job = ith; job < rem_jobs; job += nth) {
                    const long i = m4 + job % rem_m;
                    const long j = job / rem_m;
                    float value = 0.0f;
                    ggml_vec_dot_mxfp4_q8_0(k * QK_MXFP4, &value, 0, a + i * lda, 0, b + j * ldb, 0, 1);
                    C[j * ldc + i] = static_cast<TC>(value);
                }
            }
            return true;
#else
            const long jobs = m * n;
            for (long job = ith; job < jobs; job += nth) {
                const long i = job % m;
                const long j = job / m;
                float value = 0.0f;
                ggml_vec_dot_mxfp4_q8_0(
                    k * QK_MXFP4,
                    &value,
                    0,
                    a + i * lda,
                    0,
                    b + j * ldb,
                    0,
                    1);
                C[j * ldc + i] = static_cast<TC>(value);
            }
            return true;
#endif
        }

        default:
            return NOT_SUPPORTED;
    }

    (void)m;
    (void)n;
    (void)k;
    (void)A;
    (void)lda;
    (void)B;
    (void)ldb;
    (void)C;
    (void)ldc;
    (void)ith;
    (void)nth;
    (void)Atype;
    (void)Btype;
    (void)precision;
}

}  // namespace

/**
 * Performs optimized matrix multiplication on CPU.
 *
 * This subroutine may compute C = Aᵀ * B with column major ordering.
 * Despite its name, this isn't a generalized implementation. Work is
 * only performed when a handwritten kernel is written and available.
 * Otherwise the caller should fall back to a general matmul routine.
 *
 * For example, for single-threaded single-precision GEMM you can say
 *
 *     llamafile_sgemm(m, n, k, A, lda, B, ldb, C, ldc, 0, 1,
 *                     GGML_TYPE_F32, GGML_TYPE_F32, GGML_TYPE_F32,
 *                     GGML_PREC_DEFAULT);
 *
 * @param m is rows in `A` and `C`
 * @param n is cols in `B` and `C`
 * @param k is cols in `A` and rows in `B`
 * @param A is first input matrix (always transposed)
 * @param lda is row stride of `A`
 * @param B is second input matrix (never transposed)
 * @param ldb is row stride of `B`
 * @param C is input/output array of output matrices
 * @param ldc is row stride of `C`
 * @param ith is thread id (must be less than `nth`)
 * @param nth is number of threads (must be greater than zero)
 * @param Atype is GGML data type of `A`
 * @param Btype is GGML data type of `B`
 * @param Ctype is GGML data type of `C`
 * @param precision may be used to control the internal compute type
 * @return true if this function was able to service the matmul request
 */
bool llamafile_sgemm(long m, long n, long k, const void* A, long lda, const void* B, long ldb, void* C, long ldc, int ith, int nth, int task, int Atype, int Btype, int Ctype, int precision) {
    assert(m >= 0);
    assert(n >= 0);
    assert(k >= 0);
    assert(lda >= k);
    assert(ldb >= k);
    assert(ldc >= m);
    assert(nth > 0);
    assert(ith < nth);

#if QK_K == 256
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__AVX2__) && (defined(__FMA__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__))))
    /* 
    moonll
    more Btype accept
    }*/

    if (Ctype == GGML_TYPE_F32){
        if (iqk_mul_mat(m, n, k * ggml_blck_size(ggml_type(Atype)), Atype, A,lda,Btype, B,ldb, (float*)C, ldc, ith, nth)) {
            return true;
        }
    }

#endif
#elif defined __aarch64__ && defined __ARM_FEATURE_DOTPROD && !defined _MSC_VER
    if (Btype == GGML_TYPE_Q8_K && Ctype == GGML_TYPE_F32) {
        if (iqk_mul_mat(m, n, k * QK_K, Atype, A, B, (float*)C, ldc, ith, nth)) {
            return true;
        }
    }
    if ((Btype == GGML_TYPE_Q8_0 || Btype == GGML_TYPE_Q8_1) && Ctype == GGML_TYPE_F32) {
        // assert(QK8_0 == QK8_1 == QK4_0 == QK4_1 == QK5_0 == QK5_1 == 32);
        assert((QK8_0 == 32) && (QK8_1 == 32) && (QK4_0 == 32) && (QK4_1 == 32) && (QK5_0 == 32) && (QK5_1 == 32));
        if (iqk_mul_mat(m, n, k * QK8_0, Atype, A, B, (float*)C, ldc, ith, nth)) {
            return true;
        }
    }
#endif
#endif

    switch (Ctype) {
        case GGML_TYPE_F32:
            return llamafile_sgemm_impl(m, n, k, A, lda, B, ldb, (float*)C, ldc, ith, nth, task, Atype,
                                        Btype, Ctype, precision);
        default:
            return NOT_SUPPORTED;
    }
}
