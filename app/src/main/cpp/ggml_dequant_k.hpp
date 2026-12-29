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
inline float dot_q4_k_q8_k_sdot(const uint8_t* row, const BlockQ8_K* y, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 144;
        const float d = fp16_to_fp32(read_u16_le_k(blk));
        const float dmin = fp16_to_fp32(read_u16_le_k(blk + 2));
        int32_t sc[8], m[8];
        unpack_scales_k4(blk + 4, sc, m);
        const uint8_t* q = blk + 16;
        const int8_t* ys = y[i].qs;
        const int16_t* bs = y[i].bsums;

        int32_t isum = 0;
        int32_t msum = 0;
        for (int j = 0; j < 4; ++j) {
            const uint8x16_t q0 = vld1q_u8(q + 0);
            const uint8x16_t q1 = vld1q_u8(q + 16);

            int32x4_t s_lo = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m0f)), vld1q_s8(ys + 0));
            s_lo = vdotq_s32(s_lo, vreinterpretq_s8_u8(vandq_u8(q1, m0f)), vld1q_s8(ys + 16));

            int32x4_t s_hi = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), vld1q_s8(ys + 32));
            s_hi = vdotq_s32(s_hi, vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), vld1q_s8(ys + 48));

            isum += sc[2 * j + 0] * vaddvq_s32(s_lo) + sc[2 * j + 1] * vaddvq_s32(s_hi);
            msum += m[2 * j + 0] * (bs[4 * j + 0] + bs[4 * j + 1]) +
                    m[2 * j + 1] * (bs[4 * j + 2] + bs[4 * j + 3]);
            q += 32;
            ys += 64;
        }
        const float d8 = y[i].d;
        acc += d8 * (d * static_cast<float>(isum) - dmin * static_cast<float>(msum));
    }
    return acc;
}

inline void dot_q4_k_q8_k_sdot_4rows(float out[4], const uint8_t* r0, const uint8_t* r1,
                                     const uint8_t* r2, const uint8_t* r3,
                                     const BlockQ8_K* y, size_t n_blocks) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    for (size_t i = 0; i < n_blocks; ++i) {
        if (i + 2 < n_blocks) {
            __builtin_prefetch(r0 + (i + 2) * 144, 0, 0);
            __builtin_prefetch(r1 + (i + 2) * 144, 0, 0);
            __builtin_prefetch(r2 + (i + 2) * 144, 0, 0);
            __builtin_prefetch(r3 + (i + 2) * 144, 0, 0);
        }
        const uint8_t* b0 = r0 + i * 144;
        const uint8_t* b1 = r1 + i * 144;
        const uint8_t* b2 = r2 + i * 144;
        const uint8_t* b3 = r3 + i * 144;

        int32_t sc0[8], m0[8], sc1[8], m1[8], sc2[8], m2[8], sc3[8], m3[8];
        unpack_scales_k4(b0 + 4, sc0, m0);
        unpack_scales_k4(b1 + 4, sc1, m1);
        unpack_scales_k4(b2 + 4, sc2, m2);
        unpack_scales_k4(b3 + 4, sc3, m3);

        const uint8_t* q0p = b0 + 16;
        const uint8_t* q1p = b1 + 16;
        const uint8_t* q2p = b2 + 16;
        const uint8_t* q3p = b3 + 16;
        const int8_t* ys = y[i].qs;
        const int16_t* bs = y[i].bsums;

        int32_t isum0 = 0, isum1 = 0, isum2 = 0, isum3 = 0;
        int32_t msum0 = 0, msum1 = 0, msum2 = 0, msum3 = 0;
        for (int j = 0; j < 4; ++j) {
            const int8x16_t y0 = vld1q_s8(ys + 0);
            const int8x16_t y1 = vld1q_s8(ys + 16);
            const int8x16_t y2 = vld1q_s8(ys + 32);
            const int8x16_t y3 = vld1q_s8(ys + 48);

            const int32_t bsum_lo = bs[4 * j + 0] + bs[4 * j + 1];
            const int32_t bsum_hi = bs[4 * j + 2] + bs[4 * j + 3];

            auto step_row = [&](const uint8_t* qp, const int32_t* sc, const int32_t* m,
                                int32_t& isum, int32_t& msum) {
                const uint8x16_t qa = vld1q_u8(qp + 0);
                const uint8x16_t qb = vld1q_u8(qp + 16);
                int32x4_t s_lo = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(qa, m0f)), y0);
                s_lo = vdotq_s32(s_lo, vreinterpretq_s8_u8(vandq_u8(qb, m0f)), y1);
                int32x4_t s_hi = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(qa, 4)), y2);
                s_hi = vdotq_s32(s_hi, vreinterpretq_s8_u8(vshrq_n_u8(qb, 4)), y3);
                isum += sc[2 * j + 0] * vaddvq_s32(s_lo) + sc[2 * j + 1] * vaddvq_s32(s_hi);
                msum += m[2 * j + 0] * bsum_lo + m[2 * j + 1] * bsum_hi;
            };

            step_row(q0p, sc0, m0, isum0, msum0);
            step_row(q1p, sc1, m1, isum1, msum1);
            step_row(q2p, sc2, m2, isum2, msum2);
            step_row(q3p, sc3, m3, isum3, msum3);

            q0p += 32; q1p += 32; q2p += 32; q3p += 32;
            ys += 64;
        }
        const float d8 = y[i].d;
        acc0 += d8 * (fp16_to_fp32(read_u16_le_k(b0)) * static_cast<float>(isum0) -
                      fp16_to_fp32(read_u16_le_k(b0 + 2)) * static_cast<float>(msum0));
        acc1 += d8 * (fp16_to_fp32(read_u16_le_k(b1)) * static_cast<float>(isum1) -
                      fp16_to_fp32(read_u16_le_k(b1 + 2)) * static_cast<float>(msum1));
        acc2 += d8 * (fp16_to_fp32(read_u16_le_k(b2)) * static_cast<float>(isum2) -
                      fp16_to_fp32(read_u16_le_k(b2 + 2)) * static_cast<float>(msum2));
        acc3 += d8 * (fp16_to_fp32(read_u16_le_k(b3)) * static_cast<float>(isum3) -
                      fp16_to_fp32(read_u16_le_k(b3 + 2)) * static_cast<float>(msum3));
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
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
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 210;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        const float d = fp16_to_fp32(read_u16_le_k(blk + 208));
        const int8_t* ys = y[i].qs;

        int32_t isum = 0;
        for (int n = 0; n < 2; ++n) {
            for (int is = 0; is < 2; ++is) {
                const int off = is * 16;
                const uint8x16_t qla = vld1q_u8(ql + off);
                const uint8x16_t qlb = vld1q_u8(ql + 32 + off);
                const uint8x16_t qhv = vld1q_u8(qh + off);

                const int8x16_t q1 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qla, m0f), vshlq_n_u8(vandq_u8(qhv, m03), 4))), sub32);
                const int8x16_t q2 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qlb, m0f), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 2), m03), 4))), sub32);
                const int8x16_t q3 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qla, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 4), m03), 4))), sub32);
                const int8x16_t q4 = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qlb, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(qhv, 6), m03), 4))), sub32);

                const int32_t s1 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, vld1q_s8(ys + off +  0)));
                const int32_t s2 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, vld1q_s8(ys + off + 32)));
                const int32_t s3 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, vld1q_s8(ys + off + 64)));
                const int32_t s4 = vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, vld1q_s8(ys + off + 96)));

                isum += static_cast<int32_t>(sc[is + 0]) * s1 +
                        static_cast<int32_t>(sc[is + 2]) * s2 +
                        static_cast<int32_t>(sc[is + 4]) * s3 +
                        static_cast<int32_t>(sc[is + 6]) * s4;
            }
            ys += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        acc += (d * y[i].d) * static_cast<float>(isum);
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
    const uint8_t* rows[4] = {r0, r1, r2, r3};
    for (size_t i = 0; i < n_blocks; ++i) {
        if (i + 2 < n_blocks) {
            __builtin_prefetch(r0 + (i + 2) * 210, 0, 0);
            __builtin_prefetch(r1 + (i + 2) * 210, 0, 0);
            __builtin_prefetch(r2 + (i + 2) * 210, 0, 0);
            __builtin_prefetch(r3 + (i + 2) * 210, 0, 0);
        }
        int32_t isum[4] = {0, 0, 0, 0};
        const int8_t* ys = y[i].qs;
        for (int n = 0; n < 2; ++n) {
            for (int is = 0; is < 2; ++is) {
                const int off = is * 16;
                const int8x16_t y1 = vld1q_s8(ys + off +  0);
                const int8x16_t y2 = vld1q_s8(ys + off + 32);
                const int8x16_t y3 = vld1q_s8(ys + off + 64);
                const int8x16_t y4 = vld1q_s8(ys + off + 96);
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* blk = rows[r] + i * 210;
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

                    isum[r] += static_cast<int32_t>(sc[is + 0]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q1, y1)) +
                               static_cast<int32_t>(sc[is + 2]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q2, y2)) +
                               static_cast<int32_t>(sc[is + 4]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q3, y3)) +
                               static_cast<int32_t>(sc[is + 6]) * vaddvq_s32(vdotq_s32(vdupq_n_s32(0), q4, y4));
                }
            }
            ys += 128;
        }
        const float d8 = y[i].d;
        acc0 += (fp16_to_fp32(read_u16_le_k(r0 + i * 210 + 208)) * d8) * static_cast<float>(isum[0]);
        acc1 += (fp16_to_fp32(read_u16_le_k(r1 + i * 210 + 208)) * d8) * static_cast<float>(isum[1]);
        acc2 += (fp16_to_fp32(read_u16_le_k(r2 + i * 210 + 208)) * d8) * static_cast<float>(isum[2]);
        acc3 += (fp16_to_fp32(read_u16_le_k(r3 + i * 210 + 208)) * d8) * static_cast<float>(isum[3]);
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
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
