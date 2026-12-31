#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "neon_kernels.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace munch::kernels {

inline uint16_t read_u16_le_k(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j] >> 6) << 4));
    }
}

inline void unpack_scales_k4(const uint8_t* q, int32_t d_out[8], int32_t m_out[8]) {
    for (int j = 0; j < 4; ++j) {
        d_out[j] = static_cast<int32_t>(q[j] & 63u);
        m_out[j] = static_cast<int32_t>(q[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        d_out[j] = static_cast<int32_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m_out[j] = static_cast<int32_t>((q[j + 4] >> 4)    | ((q[j] >> 6) << 4));
    }
}

inline void quantize_row_q8_K(const float* x, BlockQ8_K* out, size_t n) {
    const size_t n_blocks = n / 256;
    for (size_t i = 0; i < n_blocks; ++i) {
        const float* src = x + i * 256;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (int j = 0; j < 256; j += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + j)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + j + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;
        const float32x4_t vid = vdupq_n_f32(id);
        const int16x8_t vmin = vdupq_n_s16(-127);
        const int16x8_t vmax = vdupq_n_s16(127);
        for (int g = 0; g < 16; ++g) {
            const float* sp = src + g * 16;
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp +  0), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp +  4), vid));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp +  8), vid));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp + 12), vid));
            int16x8_t s01 = vminq_s16(vmaxq_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)), vmin), vmax);
            int16x8_t s23 = vminq_s16(vmaxq_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)), vmin), vmax);
            int8x16_t qv = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            vst1q_s8(out[i].qs + g * 16, qv);
            out[i].bsums[g] = static_cast<int16_t>(vaddlvq_s8(qv));
        }
#else
        float amax = 0.0f;
        for (int j = 0; j < 256; ++j) {
            const float v = std::fabs(src[j]);
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = d;
        for (int g = 0; g < 16; ++g) {
            int32_t bsum = 0;
            for (int l = 0; l < 16; ++l) {
                int32_t q = static_cast<int32_t>(std::lrintf(src[g * 16 + l] * id));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                out[i].qs[g * 16 + l] = static_cast<int8_t>(q);
                bsum += q;
            }
            out[i].bsums[g] = static_cast<int16_t>(bsum);
        }
#endif
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

// ===================================================================== Q4_K x Q8_K (SDOT)
inline void unpack_scales_k4_u8(const uint8_t* q, uint8_t d_out[8], uint8_t m_out[8]) {
    for (int j = 0; j < 4; ++j) {
        d_out[j] = static_cast<uint8_t>(q[j] & 63u);
        m_out[j] = static_cast<uint8_t>(q[j + 4] & 63u);
    }
    for (int j = 4; j < 8; ++j) {
        d_out[j] = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m_out[j] = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j] >> 6) << 4));
    }
}

inline float dot_q4_k_q8_k_sdot(const uint8_t* row, const BlockQ8_K* y, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8_t* blk = row;
    for (size_t i = 0; i < n_blocks; ++i, blk += 144) {
        if (i + 3 < n_blocks) {
            __builtin_prefetch(blk + 3 * 144, 0, 0);
        }
        uint8_t sc[8], m[8];
        unpack_scales_k4_u8(blk + 4, sc, m);
        const uint8_t* q = blk + 16;
        const int8_t* ys = y[i].qs;
        const int16_t* bs = y[i].bsums;

        int32x4_t acc_i = zero;
        int32_t msum = 0;
        for (int j = 0; j < 4; ++j, q += 32, ys += 64) {
            const uint8x16_t q0 = vld1q_u8(q + 0);
            const uint8x16_t q1 = vld1q_u8(q + 16);

            int32x4_t s_lo = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q0, m0f)), vld1q_s8(ys + 0));
            s_lo = vdotq_s32(s_lo, vreinterpretq_s8_u8(vandq_u8(q1, m0f)), vld1q_s8(ys + 16));

            int32x4_t s_hi = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(ys + 32));
            s_hi = vdotq_s32(s_hi, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(ys + 48));

            acc_i = vmlaq_n_s32(acc_i, s_lo, static_cast<int32_t>(sc[2 * j + 0]));
            acc_i = vmlaq_n_s32(acc_i, s_hi, static_cast<int32_t>(sc[2 * j + 1]));
            msum += static_cast<int32_t>(m[2 * j + 0]) * (bs[4 * j + 0] + bs[4 * j + 1]) +
                    static_cast<int32_t>(m[2 * j + 1]) * (bs[4 * j + 2] + bs[4 * j + 3]);
        }
        const float d = fp16_to_fp32(read_u16_le_k(blk));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 2));
        acc += y[i].d * (d * static_cast<float>(vaddvq_s32(acc_i)) - dmin * static_cast<float>(msum));
    }
    return acc;
}

inline void dot_q4_k_q8_k_sdot_4rows(float out[4], const uint8_t* r0, const uint8_t* r1,
                                     const uint8_t* r2, const uint8_t* r3,
                                     const BlockQ8_K* y, size_t n_blocks) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8_t* b0 = r0;
    const uint8_t* b1 = r1;
    const uint8_t* b2 = r2;
    const uint8_t* b3 = r3;

    for (size_t i = 0; i < n_blocks; ++i, b0 += 144, b1 += 144, b2 += 144, b3 += 144) {
        if (i + 3 < n_blocks) {
            __builtin_prefetch(b0 + 3 * 144, 0, 0);
            __builtin_prefetch(b1 + 3 * 144, 0, 0);
            __builtin_prefetch(b2 + 3 * 144, 0, 0);
            __builtin_prefetch(b3 + 3 * 144, 0, 0);
        }
        uint8_t sc0[8], m0[8], sc1[8], m1[8], sc2[8], m2[8], sc3[8], m3[8];
        unpack_scales_k4_u8(b0 + 4, sc0, m0);
        unpack_scales_k4_u8(b1 + 4, sc1, m1);
        unpack_scales_k4_u8(b2 + 4, sc2, m2);
        unpack_scales_k4_u8(b3 + 4, sc3, m3);

        const uint8_t* q0p = b0 + 16;
        const uint8_t* q1p = b1 + 16;
        const uint8_t* q2p = b2 + 16;
        const uint8_t* q3p = b3 + 16;
        const int8_t* ys = y[i].qs;
        const int16_t* bs = y[i].bsums;

        int32x4_t ai0 = zero, ai1 = zero, ai2 = zero, ai3 = zero;
        int32_t msum0 = 0, msum1 = 0, msum2 = 0, msum3 = 0;
        for (int j = 0; j < 4; ++j, q0p += 32, q1p += 32, q2p += 32, q3p += 32, ys += 64) {
            const int8x16_t y0 = vld1q_s8(ys + 0);
            const int8x16_t y1 = vld1q_s8(ys + 16);
            const int8x16_t y2 = vld1q_s8(ys + 32);
            const int8x16_t y3 = vld1q_s8(ys + 48);

            const int32_t bsum_lo = bs[4 * j + 0] + bs[4 * j + 1];
            const int32_t bsum_hi = bs[4 * j + 2] + bs[4 * j + 3];

            const uint8x16_t a0 = vld1q_u8(q0p + 0), a1 = vld1q_u8(q0p + 16);
            int32x4_t s0l = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(a0, m0f)), y0);
            s0l = vdotq_s32(s0l, vreinterpretq_s8_u8(vandq_u8(a1, m0f)), y1);
            int32x4_t s0h = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8(a0, 4)), y2);
            s0h = vdotq_s32(s0h, vreinterpretq_s8_u8(vshrq_n_u8(a1, 4)), y3);
            ai0 = vmlaq_n_s32(ai0, s0l, static_cast<int32_t>(sc0[2 * j + 0]));
            ai0 = vmlaq_n_s32(ai0, s0h, static_cast<int32_t>(sc0[2 * j + 1]));
            msum0 += static_cast<int32_t>(m0[2 * j + 0]) * bsum_lo + static_cast<int32_t>(m0[2 * j + 1]) * bsum_hi;

            const uint8x16_t c0 = vld1q_u8(q1p + 0), c1 = vld1q_u8(q1p + 16);
            int32x4_t s1l = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(c0, m0f)), y0);
            s1l = vdotq_s32(s1l, vreinterpretq_s8_u8(vandq_u8(c1, m0f)), y1);
            int32x4_t s1h = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8(c0, 4)), y2);
            s1h = vdotq_s32(s1h, vreinterpretq_s8_u8(vshrq_n_u8(c1, 4)), y3);
            ai1 = vmlaq_n_s32(ai1, s1l, static_cast<int32_t>(sc1[2 * j + 0]));
            ai1 = vmlaq_n_s32(ai1, s1h, static_cast<int32_t>(sc1[2 * j + 1]));
            msum1 += static_cast<int32_t>(m1[2 * j + 0]) * bsum_lo + static_cast<int32_t>(m1[2 * j + 1]) * bsum_hi;

            const uint8x16_t e0 = vld1q_u8(q2p + 0), e1 = vld1q_u8(q2p + 16);
            int32x4_t s2l = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(e0, m0f)), y0);
            s2l = vdotq_s32(s2l, vreinterpretq_s8_u8(vandq_u8(e1, m0f)), y1);
            int32x4_t s2h = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8(e0, 4)), y2);
            s2h = vdotq_s32(s2h, vreinterpretq_s8_u8(vshrq_n_u8(e1, 4)), y3);
            ai2 = vmlaq_n_s32(ai2, s2l, static_cast<int32_t>(sc2[2 * j + 0]));
            ai2 = vmlaq_n_s32(ai2, s2h, static_cast<int32_t>(sc2[2 * j + 1]));
            msum2 += static_cast<int32_t>(m2[2 * j + 0]) * bsum_lo + static_cast<int32_t>(m2[2 * j + 1]) * bsum_hi;

            const uint8x16_t g0 = vld1q_u8(q3p + 0), g1 = vld1q_u8(q3p + 16);
            int32x4_t s3l = vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(g0, m0f)), y0);
            s3l = vdotq_s32(s3l, vreinterpretq_s8_u8(vandq_u8(g1, m0f)), y1);
            int32x4_t s3h = vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8(g0, 4)), y2);
            s3h = vdotq_s32(s3h, vreinterpretq_s8_u8(vshrq_n_u8(g1, 4)), y3);
            ai3 = vmlaq_n_s32(ai3, s3l, static_cast<int32_t>(sc3[2 * j + 0]));
            ai3 = vmlaq_n_s32(ai3, s3h, static_cast<int32_t>(sc3[2 * j + 1]));
            msum3 += static_cast<int32_t>(m3[2 * j + 0]) * bsum_lo + static_cast<int32_t>(m3[2 * j + 1]) * bsum_hi;
        }
        const float d8 = y[i].d;
        acc0 += d8 * (fp16_to_fp32(read_u16_le_k(b0)) * static_cast<float>(vaddvq_s32(ai0)) -
                      fp16_to_fp32(read_u16_le_k(b0 + 2)) * static_cast<float>(msum0));
        acc1 += d8 * (fp16_to_fp32(read_u16_le_k(b1)) * static_cast<float>(vaddvq_s32(ai1)) -
                      fp16_to_fp32(read_u16_le_k(b1 + 2)) * static_cast<float>(msum1));
        acc2 += d8 * (fp16_to_fp32(read_u16_le_k(b2)) * static_cast<float>(vaddvq_s32(ai2)) -
                      fp16_to_fp32(read_u16_le_k(b2 + 2)) * static_cast<float>(msum2));
        acc3 += d8 * (fp16_to_fp32(read_u16_le_k(b3)) * static_cast<float>(vaddvq_s32(ai3)) -
                      fp16_to_fp32(read_u16_le_k(b3 + 2)) * static_cast<float>(msum3));
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

// Batched Q4_K row x N tokens (reads weight row ONCE per 4-token tile — huge prefill win!).
inline void dot_q4_k_q8_k_sdot_batch(float* out, size_t out_stride, const uint8_t* row,
                                     const BlockQ8_K* y_batch, size_t y_stride,
                                     size_t n_blocks, int n_tok) {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int t = 0; t < n_tok; ++t) out[static_cast<size_t>(t) * out_stride] = 0.0f;

    const uint8_t* blk = row;
    for (size_t i = 0; i < n_blocks; ++i, blk += 144) {
        if (i + 3 < n_blocks) {
            __builtin_prefetch(blk + 3 * 144, 0, 0);
        }
        const float d = fp16_to_fp32(read_u16_le_k(blk));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 2));
        uint8_t sc[8], m[8];
        unpack_scales_k4_u8(blk + 4, sc, m);
        const uint8_t* q = blk + 16;

        // Pre-unpack 4 chunks of weight nibbles once across all tokens in the batch.
        int8x16_t ql0[4], ql1[4], qh0[4], qh1[4];
        for (int j = 0; j < 4; ++j) {
            const uint8x16_t a = vld1q_u8(q + j * 32 + 0);
            const uint8x16_t b = vld1q_u8(q + j * 32 + 16);
            ql0[j] = vreinterpretq_s8_u8(vandq_u8(a, m0f));
            ql1[j] = vreinterpretq_s8_u8(vandq_u8(b, m0f));
            qh0[j] = vreinterpretq_s8_u8(vshrq_n_u8(a, 4));
            qh1[j] = vreinterpretq_s8_u8(vshrq_n_u8(b, 4));
        }

        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_K& yt = y_batch[static_cast<size_t>(t) * y_stride + i];
            const int8_t* ys = yt.qs;
            const int16_t* bs = yt.bsums;
            int32x4_t acc_i = zero;
            int32_t msum = 0;
            for (int j = 0; j < 4; ++j, ys += 64) {
                int32x4_t s_lo = vdotq_s32(zero, ql0[j], vld1q_s8(ys + 0));
                s_lo = vdotq_s32(s_lo, ql1[j], vld1q_s8(ys + 16));
                int32x4_t s_hi = vdotq_s32(zero, qh0[j], vld1q_s8(ys + 32));
                s_hi = vdotq_s32(s_hi, qh1[j], vld1q_s8(ys + 48));
                acc_i = vmlaq_n_s32(acc_i, s_lo, static_cast<int32_t>(sc[2 * j + 0]));
                acc_i = vmlaq_n_s32(acc_i, s_hi, static_cast<int32_t>(sc[2 * j + 1]));
                msum += static_cast<int32_t>(m[2 * j + 0]) * (bs[4 * j + 0] + bs[4 * j + 1]) +
                        static_cast<int32_t>(m[2 * j + 1]) * (bs[4 * j + 2] + bs[4 * j + 3]);
            }
            out[static_cast<size_t>(t) * out_stride] +=
                yt.d * (d * static_cast<float>(vaddvq_s32(acc_i)) - dmin * static_cast<float>(msum));
        }
    }
}

// ===================================================================== Q5_K x Q8_K (SDOT)
inline float dot_q5_k_q8_k_sdot(const uint8_t* row, const BlockQ8_K* y, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t v16 = vdupq_n_u8(16u);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 176;
        const float d = fp16_to_fp32(read_u16_le_k(blk));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 2));
        int32_t sc[8], m[8];
        unpack_scales_k4(blk + 4, sc, m);
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const int8_t* ys = y[i].qs;
        const int16_t* bs = y[i].bsums;

        const uint8x16_t qh0 = vld1q_u8(qh + 0);
        const uint8x16_t qh1 = vld1q_u8(qh + 16);

        int32_t isum = 0;
        int32_t msum = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const uint8x16_t vu1 = vdupq_n_u8(u1);
            const uint8x16_t vu2 = vdupq_n_u8(u2);
            const uint8x16_t qa = vld1q_u8(ql + 0);
            const uint8x16_t qb = vld1q_u8(ql + 16);

            const uint8x16_t l0 = vorrq_u8(vandq_u8(qa, m0f), vandq_u8(vtstq_u8(qh0, vu1), v16));
            const uint8x16_t l1 = vorrq_u8(vandq_u8(qb, m0f), vandq_u8(vtstq_u8(qh1, vu1), v16));
            const uint8x16_t h0 = vorrq_u8(vshrq_n_u8(qa, 4), vandq_u8(vtstq_u8(qh0, vu2), v16));
            const uint8x16_t h1 = vorrq_u8(vshrq_n_u8(qb, 4), vandq_u8(vtstq_u8(qh1, vu2), v16));

            int32x4_t s_lo = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(l0), vld1q_s8(ys + 0));
            s_lo = vdotq_s32(s_lo, vreinterpretq_s8_u8(l1), vld1q_s8(ys + 16));
            int32x4_t s_hi = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(h0), vld1q_s8(ys + 32));
            s_hi = vdotq_s32(s_hi, vreinterpretq_s8_u8(h1), vld1q_s8(ys + 48));

            isum += sc[2 * j + 0] * vaddvq_s32(s_lo) + sc[2 * j + 1] * vaddvq_s32(s_hi);
            msum += m[2 * j + 0] * (bs[4 * j + 0] + bs[4 * j + 1]) +
                    m[2 * j + 1] * (bs[4 * j + 2] + bs[4 * j + 3]);

            ql += 32;
            ys += 64;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
        const float d8 = y[i].d;
        acc += d8 * (d * static_cast<float>(isum) - dmin * static_cast<float>(msum));
    }
    return acc;
}

// ===================================================================== Q6_K x Q8_K (SDOT)
inline float dot_q6_k_q8_k_sdot(const uint8_t* row, const BlockQ8_K* y, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m03 = vdupq_n_u8(0x03u);
    const int8x16_t sub32 = vdupq_n_s8(-32);
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8_t* blk = row;
    for (size_t i = 0; i < n_blocks; ++i, blk += 210) {
        if (i + 3 < n_blocks) {
            __builtin_prefetch(blk + 3 * 210, 0, 0);
        }
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = fp16_to_fp32(read_u16_le_k(blk + 208));
        const int8_t* ys = y[i].qs;

        int32x4_t acc_i = zero;
        for (int n = 0; n < 2; ++n, ys += 128, ql += 64, qh += 32, sc += 8) {
            for (int is = 0; is < 2; ++is) {
                const int off = is * 16;
                const uint8x16_t qla = vld1q_u8(ql + off);
                const uint8x16_t qlb = vld1q_u8(ql + 32 + off);
                const uint8x16_t qhv = vld1q_u8(qh + off);

                const int8x16_t q1 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), sub32);
                const int8x16_t q2 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), sub32);
                const int8x16_t q3 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), sub32);
                const int8x16_t q4 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), sub32);

                acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q1, vld1q_s8(ys + off +  0)), static_cast<int32_t>(sc[is + 0]));
                acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q2, vld1q_s8(ys + off + 32)), static_cast<int32_t>(sc[is + 2]));
                acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q3, vld1q_s8(ys + off + 64)), static_cast<int32_t>(sc[is + 4]));
                acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q4, vld1q_s8(ys + off + 96)), static_cast<int32_t>(sc[is + 6]));
            }
        }
        acc += (d * y[i].d) * static_cast<float>(vaddvq_s32(acc_i));
    }
    return acc;
}

inline void dot_q6_k_q8_k_sdot_4rows(float out[4], const uint8_t* r0, const uint8_t* r1,
                                     const uint8_t* r2, const uint8_t* r3,
                                     const BlockQ8_K* y, size_t n_blocks) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m03 = vdupq_n_u8(0x03u);
    const int8x16_t sub32 = vdupq_n_s8(-32);
    const int32x4_t zero = vdupq_n_s32(0);
    const uint8_t* b0 = r0;
    const uint8_t* b1 = r1;
    const uint8_t* b2 = r2;
    const uint8_t* b3 = r3;

    for (size_t i = 0; i < n_blocks; ++i, b0 += 210, b1 += 210, b2 += 210, b3 += 210) {
        if (i + 3 < n_blocks) {
            __builtin_prefetch(b0 + 3 * 210, 0, 0);
            __builtin_prefetch(b1 + 3 * 210, 0, 0);
            __builtin_prefetch(b2 + 3 * 210, 0, 0);
            __builtin_prefetch(b3 + 3 * 210, 0, 0);
        }
        int32x4_t ai0 = zero, ai1 = zero, ai2 = zero, ai3 = zero;
        const int8_t* ys = y[i].qs;
        const uint8_t* bs_ptr[4] = {b0, b1, b2, b3};
        int32x4_t* ai_ptr[4] = {&ai0, &ai1, &ai2, &ai3};
        for (int n = 0; n < 2; ++n, ys += 128) {
            for (int is = 0; is < 2; ++is) {
                const int off = is * 16;
                const int8x16_t y1 = vld1q_s8(ys + off +  0);
                const int8x16_t y2 = vld1q_s8(ys + off + 32);
                const int8x16_t y3 = vld1q_s8(ys + off + 64);
                const int8x16_t y4 = vld1q_s8(ys + off + 96);
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* blk = bs_ptr[r];
                    const uint8_t* ql = blk + n * 64 + off;
                    const uint8_t* qh = blk + 128 + n * 32 + off;
                    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + n * 8);

                    const uint8x16_t qla = vld1q_u8(ql);
                    const uint8x16_t qlb = vld1q_u8(ql + 32);
                    const uint8x16_t qhv = vld1q_u8(qh);

                    const int8x16_t q1 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), sub32);
                    const int8x16_t q2 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), sub32);
                    const int8x16_t q3 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), sub32);
                    const int8x16_t q4 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), sub32);

                    int32x4_t a = *ai_ptr[r];
                    a = vmlaq_n_s32(a, vdotq_s32(zero, q1, y1), static_cast<int32_t>(sc[is + 0]));
                    a = vmlaq_n_s32(a, vdotq_s32(zero, q2, y2), static_cast<int32_t>(sc[is + 2]));
                    a = vmlaq_n_s32(a, vdotq_s32(zero, q3, y3), static_cast<int32_t>(sc[is + 4]));
                    a = vmlaq_n_s32(a, vdotq_s32(zero, q4, y4), static_cast<int32_t>(sc[is + 6]));
                    *ai_ptr[r] = a;
                }
            }
        }
        const float d8 = y[i].d;
        acc0 += (fp16_to_fp32(read_u16_le_k(b0 + 208)) * d8) * static_cast<float>(vaddvq_s32(ai0));
        acc1 += (fp16_to_fp32(read_u16_le_k(b1 + 208)) * d8) * static_cast<float>(vaddvq_s32(ai1));
        acc2 += (fp16_to_fp32(read_u16_le_k(b2 + 208)) * d8) * static_cast<float>(vaddvq_s32(ai2));
        acc3 += (fp16_to_fp32(read_u16_le_k(b3 + 208)) * d8) * static_cast<float>(vaddvq_s32(ai3));
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

// Batched Q6_K row x N tokens (reads weight row ONCE per batch — huge prefill win!).
inline void dot_q6_k_q8_k_sdot_batch(float* out, size_t out_stride, const uint8_t* row,
                                     const BlockQ8_K* y_batch, size_t y_stride,
                                     size_t n_blocks, int n_tok) {
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint8x16_t m03 = vdupq_n_u8(0x03u);
    const int8x16_t sub32 = vdupq_n_s8(-32);
    const int32x4_t zero = vdupq_n_s32(0);
    for (int t = 0; t < n_tok; ++t) out[static_cast<size_t>(t) * out_stride] = 0.0f;

    const uint8_t* blk = row;
    for (size_t i = 0; i < n_blocks; ++i, blk += 210) {
        if (i + 3 < n_blocks) {
            __builtin_prefetch(blk + 3 * 210, 0, 0);
        }
        const float d = fp16_to_fp32(read_u16_le_k(blk + 208));
        const int8_t* sc_base = reinterpret_cast<const int8_t*>(blk + 192);
        int8x16_t q1[4], q2[4], q3[4], q4[4];
        for (int n = 0; n < 2; ++n) {
            for (int is = 0; is < 2; ++is) {
                const int idx = n * 2 + is;
                const int off = is * 16;
                const uint8x16_t qla = vld1q_u8(blk + n * 64 + off);
                const uint8x16_t qlb = vld1q_u8(blk + n * 64 + 32 + off);
                const uint8x16_t qhv = vld1q_u8(blk + 128 + n * 32 + off);
                q1[idx] = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), sub32);
                q2[idx] = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), sub32);
                q3[idx] = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), sub32);
                q4[idx] = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), sub32);
            }
        }
        for (int t = 0; t < n_tok; ++t) {
            const BlockQ8_K& yt = y_batch[static_cast<size_t>(t) * y_stride + i];
            const int8_t* ys = yt.qs;
            int32x4_t acc_i = zero;
            for (int n = 0; n < 2; ++n, ys += 128) {
                const int8_t* sc = sc_base + n * 8;
                for (int is = 0; is < 2; ++is) {
                    const int idx = n * 2 + is;
                    const int off = is * 16;
                    acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q1[idx], vld1q_s8(ys + off +  0)), static_cast<int32_t>(sc[is + 0]));
                    acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q2[idx], vld1q_s8(ys + off + 32)), static_cast<int32_t>(sc[is + 2]));
                    acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q3[idx], vld1q_s8(ys + off + 64)), static_cast<int32_t>(sc[is + 4]));
                    acc_i = vmlaq_n_s32(acc_i, vdotq_s32(zero, q4[idx], vld1q_s8(ys + off + 96)), static_cast<int32_t>(sc[is + 6]));
                }
            }
            out[static_cast<size_t>(t) * out_stride] += (d * yt.d) * static_cast<float>(vaddvq_s32(acc_i));
        }
    }
}

// ===================================================================== Q2_K x Q8_K (SDOT)
template <int Shift>
inline uint8x16_t shr_u8_const(uint8x16_t v) {
    if constexpr (Shift == 0) return v;
    else return vshrq_n_u8(v, Shift);
}

template <int Shift>
inline int32_t q2k_sub_dot(const uint8_t* qp, const int8_t* yp) {
    const uint8x16_t qv = vandq_u8(shr_u8_const<Shift>(vld1q_u8(qp)), vdupq_n_u8(3u));
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(qv), vld1q_s8(yp)));
}

inline float dot_q2_k_q8_k_sdot(const uint8_t* row, const BlockQ8_K* y, size_t n_blocks) {
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        const float d = fp16_to_fp32(read_u16_le_k(blk + 80));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 82));
        const int8_t* ys = y[i].qs;
        const int16_t* bs = y[i].bsums;

        int32_t isum = 0;
        int32_t msum = 0;
        int is = 0;
        for (int n = 0; n < 2; ++n) {
            auto step_pair = [&](int d0, int d1) {
                const uint8_t sc0 = scales[is];
                const uint8_t sc1 = scales[is + 1];
                isum += static_cast<int32_t>(sc0 & 0x0Fu) * d0 + static_cast<int32_t>(sc1 & 0x0Fu) * d1;
                msum += static_cast<int32_t>(sc0 >> 4) * bs[is] + static_cast<int32_t>(sc1 >> 4) * bs[is + 1];
                is += 2;
                ys += 32;
            };
            step_pair(q2k_sub_dot<0>(q, ys), q2k_sub_dot<0>(q + 16, ys + 16));
            step_pair(q2k_sub_dot<2>(q, ys), q2k_sub_dot<2>(q + 16, ys + 16));
            step_pair(q2k_sub_dot<4>(q, ys), q2k_sub_dot<4>(q + 16, ys + 16));
            step_pair(q2k_sub_dot<6>(q, ys), q2k_sub_dot<6>(q + 16, ys + 16));
            q += 32;
        }
        const float d8 = y[i].d;
        acc += d8 * (d * static_cast<float>(isum) - dmin * static_cast<float>(msum));
    }
    return acc;
}

// ===================================================================== Q3_K x Q8_K (SDOT)
template <int Shift>
inline int32_t q3k_sub_dot(const uint8_t* qp, const uint8_t* hmp, uint8_t mask, const int8_t* yp) {
    const uint8x16_t lo2 = vandq_u8(shr_u8_const<Shift>(vld1q_u8(qp)), vdupq_n_u8(3u));
    const uint8x16_t hbit = vtstq_u8(vld1q_u8(hmp), vdupq_n_u8(mask));
    const uint8x16_t sub4 = vandq_u8(vmvnq_u8(hbit), vdupq_n_u8(4u));
    const int8x16_t qv = vsubq_s8(vreinterpretq_s8_u8(lo2), vreinterpretq_s8_u8(sub4));
    return vaddvq_s32(vdotq_s32(vdupq_n_s32(0), qv, vld1q_s8(yp)));
}

inline float dot_q3_k_q8_k_sdot(const uint8_t* row, const BlockQ8_K* y, size_t n_blocks) {
    constexpr uint32_t kmask1 = 0x03030303u;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 110;
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32;
        uint32_t aux[4];
        std::memcpy(aux, blk + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = fp16_to_fp32(read_u16_le_k(blk + 108));
        const int8_t* ys = y[i].qs;

        int32_t isum = 0;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 2; ++n) {
            auto step_pair = [&](int32_t d0, int32_t d1) {
                isum += static_cast<int32_t>(scales[is] - 32) * d0 +
                        static_cast<int32_t>(scales[is + 1] - 32) * d1;
                is += 2;
                ys += 32;
                m = static_cast<uint8_t>(m << 1);
            };
            step_pair(q3k_sub_dot<0>(q, hm, m, ys), q3k_sub_dot<0>(q + 16, hm + 16, m, ys + 16));
            step_pair(q3k_sub_dot<2>(q, hm, m, ys), q3k_sub_dot<2>(q + 16, hm + 16, m, ys + 16));
            step_pair(q3k_sub_dot<4>(q, hm, m, ys), q3k_sub_dot<4>(q + 16, hm + 16, m, ys + 16));
            step_pair(q3k_sub_dot<6>(q, hm, m, ys), q3k_sub_dot<6>(q + 16, hm + 16, m, ys + 16));
            q += 32;
        }
        acc += (d_all * y[i].d) * static_cast<float>(isum);
    }
    return acc;
}

#endif // __aarch64__ && __ARM_FEATURE_DOTPROD

// ===================================================================== Portable scalar fallbacks
inline float dot_q2_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        const float d = fp16_to_fp32(read_u16_le_k(blk + 80));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 82));
        const float* xp = x + i * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * static_cast<float>(sc & 0x0Fu);
                float ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    acc += (dl * static_cast<float>((q[l] >> shift) & 3u) - ml) * (*xp++);
                }
                sc = scales[is++];
                dl = d * static_cast<float>(sc & 0x0Fu);
                ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    acc += (dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml) * (*xp++);
                }
                shift += 2;
            }
            q += 32;
        }
    }
    return acc;
}

inline float dot_q3_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 110;
        const uint8_t* hm = blk;
        const uint8_t* q = blk + 32;
        uint32_t aux[4];
        std::memcpy(aux, blk + 96, 12);
        const uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const int8_t* scales = reinterpret_cast<const int8_t*>(aux);
        const float d_all = fp16_to_fp32(read_u16_le_k(blk + 108));
        const float* xp = x + i * 256;
        int is = 0;
        uint8_t m = 1;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int32_t qv = static_cast<int32_t>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    acc += dl * static_cast<float>(qv) * (*xp++);
                }
                dl = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int32_t qv = static_cast<int32_t>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    acc += dl * static_cast<float>(qv) * (*xp++);
                }
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
            q += 32;
        }
    }
    return acc;
}

inline float dot_q4_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 144;
        const float d = fp16_to_fp32(read_u16_le_k(blk));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* q = blk + 16;
        const float* xp = x + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            get_scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            float sum1 = 0.0f, xsum1 = 0.0f, sum2 = 0.0f, xsum2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float x0 = xp[l];
                const float x1 = xp[l + 32];
                sum1 += static_cast<float>(q[l] & 0x0Fu) * x0; xsum1 += x0;
                sum2 += static_cast<float>(q[l] >> 4) * x1;    xsum2 += x1;
            }
            acc += (d1 * sum1 - m1 * xsum1) + (d2 * sum2 - m2 * xsum2);
            q += 32; xp += 64; is += 2;
        }
    }
    return acc;
}

inline float dot_q5_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 176;
        const float d = fp16_to_fp32(read_u16_le_k(blk));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 2));
        const uint8_t* scales = blk + 4;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48;
        const float* xp = x + i * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            get_scale_min_k4(is, scales, sc, m);
            const float d1 = d * static_cast<float>(sc);
            const float m1 = dmin * static_cast<float>(m);
            get_scale_min_k4(is + 1, scales, sc, m);
            const float d2 = d * static_cast<float>(sc);
            const float m2 = dmin * static_cast<float>(m);
            float sum1 = 0.0f, xsum1 = 0.0f, sum2 = 0.0f, xsum2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float x0 = xp[l];
                const float x1 = xp[l + 32];
                const int32_t v0 = (ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                const int32_t v1 = (ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0);
                sum1 += static_cast<float>(v0) * x0; xsum1 += x0;
                sum2 += static_cast<float>(v1) * x1; xsum2 += x1;
            }
            acc += (d1 * sum1 - m1 * xsum1) + (d2 * sum2 - m2 * xsum2);
            ql += 32; xp += 64; is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    return acc;
}

inline float dot_q6_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = fp16_to_fp32(read_u16_le_k(blk + 208));
        const float* xp = x + i * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int32_t q1 = static_cast<int32_t>((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                const int32_t q2 = static_cast<int32_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                const int32_t q3 = static_cast<int32_t>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                const int32_t q4 = static_cast<int32_t>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                acc += d * (
                    static_cast<float>(sc[is + 0] * q1) * xp[l +  0] +
                    static_cast<float>(sc[is + 2] * q2) * xp[l + 32] +
                    static_cast<float>(sc[is + 4] * q3) * xp[l + 64] +
                    static_cast<float>(sc[is + 6] * q4) * xp[l + 96]
                );
            }
            xp += 128; ql += 64; qh += 32; sc += 8;
        }
    }
    return acc;
}

} // namespace munch::kernels
