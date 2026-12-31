#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "ggml_dequant_k.hpp"
#include "gguf_loader.hpp"
#include "neon_kernels.hpp"

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace munch::kernels {

inline uint16_t read_u16_le(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t read_u32_le(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float bf16_to_fp32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ===================================================================== ASIMD Q8_0 Quantizer
inline void quantize_row_q8_0(const float* x, BlockQ8_0* out, size_t n) {
    const size_t n_blocks = n / 32;
    for (size_t i = 0; i < n_blocks; ++i) {
        const float* src = x + i * 32;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t vmax0 = vabsq_f32(vld1q_f32(src + 0));
        float32x4_t vmax1 = vabsq_f32(vld1q_f32(src + 4));
        for (int j = 8; j < 32; j += 8) {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src + j)));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src + j + 4)));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = fp32_to_fp16(d);
        const float32x4_t vid = vdupq_n_f32(id);
        const int16x8_t vmin = vdupq_n_s16(-128);
        const int16x8_t vmax = vdupq_n_s16(127);
        for (int g = 0; g < 2; ++g) {
            const float* sp = src + g * 16;
            int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp +  0), vid));
            int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp +  4), vid));
            int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp +  8), vid));
            int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(sp + 12), vid));
            int16x8_t s01 = vminq_s16(vmaxq_s16(vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1)), vmin), vmax);
            int16x8_t s23 = vminq_s16(vmaxq_s16(vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3)), vmin), vmax);
            vst1q_s8(out[i].qs + g * 16, vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23)));
        }
#else
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float v = std::fabs(src[j]);
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = fp32_to_fp16(d);
        for (int j = 0; j < 32; ++j) {
            int32_t q = static_cast<int32_t>(std::lrintf(src[j] * id));
            if (q > 127) q = 127;
            if (q < -128) q = -128;
            out[i].qs[j] = static_cast<int8_t>(q);
        }
#endif
    }
}

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

inline void expand_qh_u32(uint32_t qh, uint8x16_t& lo_bit, uint8x16_t& hi_bit) {
    static const uint8_t kBits[16] = {
        1, 2, 4, 8, 16, 32, 64, 128,
        1, 2, 4, 8, 16, 32, 64, 128,
    };
    const uint8x16_t bit_mask = vld1q_u8(kBits);
    const uint8x16_t v16 = vdupq_n_u8(16u);
    const uint8x16_t b01 = vcombine_u8(vdup_n_u8(static_cast<uint8_t>(qh & 0xFFu)),
                                       vdup_n_u8(static_cast<uint8_t>((qh >> 8) & 0xFFu)));
    const uint8x16_t b23 = vcombine_u8(vdup_n_u8(static_cast<uint8_t>((qh >> 16) & 0xFFu)),
                                       vdup_n_u8(static_cast<uint8_t>((qh >> 24) & 0xFFu)));
    lo_bit = vandq_u8(vtstq_u8(b01, bit_mask), v16);
    hi_bit = vandq_u8(vtstq_u8(b23, bit_mask), v16);
}

// --------------------------------------------------------------------- Q8_0 x Q8_0 (SDOT)
inline float dot_q8_0_q8_0_sdot(const uint8_t* a_bytes, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 34;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const int8_t* qa = reinterpret_cast<const int8_t*>(blk + 2);
        int32x4_t sum = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qa), vld1q_s8(b[i].qs));
        sum = vdotq_s32(sum, vld1q_s8(qa + 16), vld1q_s8(b[i].qs + 16));
        acc += (da * db) * static_cast<float>(vaddvq_s32(sum));
    }
    return acc;
}

inline void dot_q8_0_q8_0_sdot_4rows(float out[4], const uint8_t* r0, const uint8_t* r1,
                                     const uint8_t* r2, const uint8_t* r3,
                                     const BlockQ8_0* b, size_t n_blocks) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        if (i + 4 < n_blocks) {
            __builtin_prefetch(r0 + (i + 4) * 34, 0, 0);
            __builtin_prefetch(r1 + (i + 4) * 34, 0, 0);
            __builtin_prefetch(r2 + (i + 4) * 34, 0, 0);
            __builtin_prefetch(r3 + (i + 4) * 34, 0, 0);
        }
        const int8x16_t y0 = vld1q_s8(b[i].qs);
        const int8x16_t y1 = vld1q_s8(b[i].qs + 16);
        const float db = fp16_to_fp32(b[i].d);

        const uint8_t* b0 = r0 + i * 34;
        const uint8_t* b1 = r1 + i * 34;
        const uint8_t* b2 = r2 + i * 34;
        const uint8_t* b3 = r3 + i * 34;

        auto row_dot = [&](const uint8_t* blk) -> float {
            const int8_t* qa = reinterpret_cast<const int8_t*>(blk + 2);
            int32x4_t s = vdotq_s32(vdupq_n_s32(0), vld1q_s8(qa), y0);
            s = vdotq_s32(s, vld1q_s8(qa + 16), y1);
            return (fp16_to_fp32(read_u16_le(blk)) * db) * static_cast<float>(vaddvq_s32(s));
        };
        acc0 += row_dot(b0);
        acc1 += row_dot(b1);
        acc2 += row_dot(b2);
        acc3 += row_dot(b3);
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

// --------------------------------------------------------------------- Q4_0 x Q8_0 (SDOT)
inline float dot_q4_0_q8_0_sdot(const uint8_t* a_bytes, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset = vdupq_n_s8(-8);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 18;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const uint8x16_t raw = vld1q_u8(blk + 2);
        const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_low)), offset);
        const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), offset);
        int32x4_t sum = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(b[i].qs));
        sum = vdotq_s32(sum, hi, vld1q_s8(b[i].qs + 16));
        acc += (da * db) * static_cast<float>(vaddvq_s32(sum));
    }
    return acc;
}

inline void dot_q4_0_q8_0_sdot_4rows(float out[4], const uint8_t* r0, const uint8_t* r1,
                                     const uint8_t* r2, const uint8_t* r3,
                                     const BlockQ8_0* b, size_t n_blocks) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset = vdupq_n_s8(-8);
    for (size_t i = 0; i < n_blocks; ++i) {
        if (i + 8 < n_blocks) {
            __builtin_prefetch(r0 + (i + 8) * 18, 0, 0);
            __builtin_prefetch(r1 + (i + 8) * 18, 0, 0);
            __builtin_prefetch(r2 + (i + 8) * 18, 0, 0);
            __builtin_prefetch(r3 + (i + 8) * 18, 0, 0);
        }
        const int8x16_t y0 = vld1q_s8(b[i].qs);
        const int8x16_t y1 = vld1q_s8(b[i].qs + 16);
        const float db = fp16_to_fp32(b[i].d);

        auto row_dot = [&](const uint8_t* blk) -> float {
            const uint8x16_t raw = vld1q_u8(blk + 2);
            const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_low)), offset);
            const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), offset);
            int32x4_t s = vdotq_s32(vdupq_n_s32(0), lo, y0);
            s = vdotq_s32(s, hi, y1);
            return (fp16_to_fp32(read_u16_le(blk)) * db) * static_cast<float>(vaddvq_s32(s));
        };
        acc0 += row_dot(r0 + i * 18);
        acc1 += row_dot(r1 + i * 18);
        acc2 += row_dot(r2 + i * 18);
        acc3 += row_dot(r3 + i * 18);
    }
    out[0] = acc0; out[1] = acc1; out[2] = acc2; out[3] = acc3;
}

// --------------------------------------------------------------------- Q4_1 x Q8_0 (SDOT)
inline float dot_q4_1_q8_0_sdot(const uint8_t* row, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 20;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const float m = fp16_to_fp32(read_u16_le(blk + 2));
        const float db = fp16_to_fp32(b[i].d);
        const int8x16_t y0 = vld1q_s8(b[i].qs);
        const int8x16_t y1 = vld1q_s8(b[i].qs + 16);
        const int32_t ysum = static_cast<int32_t>(vaddlvq_s8(y0)) + static_cast<int32_t>(vaddlvq_s8(y1));
        const uint8x16_t raw = vld1q_u8(blk + 4);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(raw, m0f)), y0);
        s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), y1);
        acc += db * (d * static_cast<float>(vaddvq_s32(s)) + m * static_cast<float>(ysum));
    }
    return acc;
}

// --------------------------------------------------------------------- Q5_0 x Q8_0 (SDOT)
inline float dot_q5_0_q8_0_sdot(const uint8_t* row, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8x16_t sub16 = vdupq_n_s8(-16);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 22;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const uint32_t qh = read_u32_le(blk + 2);
        const float db = fp16_to_fp32(b[i].d);
        uint8x16_t lo_h, hi_h;
        expand_qh_u32(qh, lo_h, hi_h);
        const uint8x16_t raw = vld1q_u8(blk + 6);
        const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, m0f), lo_h)), sub16);
        const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw, 4), hi_h)), sub16);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), lo, vld1q_s8(b[i].qs));
        s = vdotq_s32(s, hi, vld1q_s8(b[i].qs + 16));
        acc += (d * db) * static_cast<float>(vaddvq_s32(s));
    }
    return acc;
}

// --------------------------------------------------------------------- Q5_1 x Q8_0 (SDOT)
inline float dot_q5_1_q8_0_sdot(const uint8_t* row, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 24;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const float m = fp16_to_fp32(read_u16_le(blk + 2));
        const uint32_t qh = read_u32_le(blk + 4);
        const float db = fp16_to_fp32(b[i].d);
        uint8x16_t lo_h, hi_h;
        expand_qh_u32(qh, lo_h, hi_h);
        const int8x16_t y0 = vld1q_s8(b[i].qs);
        const int8x16_t y1 = vld1q_s8(b[i].qs + 16);
        const int32_t ysum = static_cast<int32_t>(vaddlvq_s8(y0)) + static_cast<int32_t>(vaddlvq_s8(y1));
        const uint8x16_t raw = vld1q_u8(blk + 8);
        const int8x16_t lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(raw, m0f), lo_h));
        const int8x16_t hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(raw, 4), hi_h));
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), lo, y0);
        s = vdotq_s32(s, hi, y1);
        acc += db * (d * static_cast<float>(vaddvq_s32(s)) + m * static_cast<float>(ysum));
    }
    return acc;
}

#endif // __aarch64__ && __ARM_FEATURE_DOTPROD

// ===================================================================== Float ASIMD kernels
inline float dot_f32_f32(const uint8_t* row, const float* x, size_t cols) {
    const float* w = reinterpret_cast<const float*>(row);
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(w + i), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < cols; ++i) sum += w[i] * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < cols; ++i) sum += w[i] * x[i];
    return sum;
#endif
}

inline void dot_f32_f32_4rows(float out[4], const uint8_t* r0, const uint8_t* r1,
                              const uint8_t* r2, const uint8_t* r3, const float* x, size_t cols) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float* w0 = reinterpret_cast<const float*>(r0);
    const float* w1 = reinterpret_cast<const float*>(r1);
    const float* w2 = reinterpret_cast<const float*>(r2);
    const float* w3 = reinterpret_cast<const float*>(r3);
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= cols; i += 4) {
        const float32x4_t xv = vld1q_f32(x + i);
        a0 = vfmaq_f32(a0, vld1q_f32(w0 + i), xv);
        a1 = vfmaq_f32(a1, vld1q_f32(w1 + i), xv);
        a2 = vfmaq_f32(a2, vld1q_f32(w2 + i), xv);
        a3 = vfmaq_f32(a3, vld1q_f32(w3 + i), xv);
    }
    float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
    for (; i < cols; ++i) {
        const float xv = x[i];
        s0 += w0[i] * xv; s1 += w1[i] * xv; s2 += w2[i] * xv; s3 += w3[i] * xv;
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
#else
    out[0] = dot_f32_f32(r0, x, cols);
    out[1] = dot_f32_f32(r1, x, cols);
    out[2] = dot_f32_f32(r2, x, cols);
    out[3] = dot_f32_f32(r3, x, cols);
#endif
}

inline float dot_f16_f32(const uint8_t* row, const float* x, size_t cols) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    if (has_fp16()) {
        const float16_t* w = reinterpret_cast<const float16_t*>(row);
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        size_t i = 0;
        for (; i + 8 <= cols; i += 8) {
            const float16x8_t wv = vld1q_f16(w + i);
            acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vget_low_f16(wv)), vld1q_f32(x + i));
            acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vget_high_f16(wv)), vld1q_f32(x + i + 4));
        }
        float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; i < cols; ++i) sum += fp16_to_fp32(read_u16_le(row + i * 2)) * x[i];
        return sum;
    }
#endif
    float sum = 0.0f;
    for (size_t i = 0; i < cols; ++i) sum += fp16_to_fp32(read_u16_le(row + i * 2)) * x[i];
    return sum;
}

inline float dot_bf16_f32(const uint8_t* row, const float* x, size_t cols) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const uint16_t* w = reinterpret_cast<const uint16_t*>(row);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        const uint16x8_t wv = vld1q_u16(w + i);
        const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(wv), 16));
        const float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(wv), 16));
        acc0 = vfmaq_f32(acc0, f0, vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, f1, vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < cols; ++i) sum += bf16_to_fp32(read_u16_le(row + i * 2)) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < cols; ++i) sum += bf16_to_fp32(read_u16_le(row + i * 2)) * x[i];
    return sum;
#endif
}

// ===================================================================== Portable integer fallbacks
inline float dot_q8_0_q8_0_scalar(const uint8_t* a_bytes, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 34;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const int8_t* qa = reinterpret_cast<const int8_t*>(blk + 2);
        int32_t sum = 0;
        for (int j = 0; j < 32; ++j) sum += static_cast<int32_t>(qa[j]) * static_cast<int32_t>(b[i].qs[j]);
        acc += (da * db) * static_cast<float>(sum);
    }
    return acc;
}

inline float dot_q4_0_q8_0_scalar(const uint8_t* a_bytes, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 18;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const uint8_t* qs = blk + 2;
        int32_t sum = 0;
        for (int j = 0; j < 16; ++j) {
            sum += (static_cast<int32_t>(qs[j] & 0x0Fu) - 8) * static_cast<int32_t>(b[i].qs[j]);
            sum += (static_cast<int32_t>(qs[j] >> 4) - 8) * static_cast<int32_t>(b[i].qs[j + 16]);
        }
        acc += (da * db) * static_cast<float>(sum);
    }
    return acc;
}

inline float dot_q4_1_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 32;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 20;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const float m = fp16_to_fp32(read_u16_le(blk + 2));
        const uint8_t* qs = blk + 4;
        const float* xp = x + i * 32;
        float sum = 0.0f, xsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float x0 = xp[j], x1 = xp[j + 16];
            sum += static_cast<float>(qs[j] & 0x0Fu) * x0 + static_cast<float>(qs[j] >> 4) * x1;
            xsum += x0 + x1;
        }
        acc += d * sum + m * xsum;
    }
    return acc;
}

inline float dot_q5_0_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 32;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 22;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const uint32_t qh = read_u32_le(blk + 2);
        const uint8_t* qs = blk + 6;
        const float* xp = x + i * 32;
        float sum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            sum += static_cast<float>(static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0) - 16) * xp[j] +
                   static_cast<float>(static_cast<int32_t>((qs[j] >> 4) | xh_1) - 16) * xp[j + 16];
        }
        acc += d * sum;
    }
    return acc;
}

inline float dot_q5_1_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 32;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 24;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const float m = fp16_to_fp32(read_u16_le(blk + 2));
        const uint32_t qh = read_u32_le(blk + 4);
        const uint8_t* qs = blk + 8;
        const float* xp = x + i * 32;
        float sum = 0.0f, xsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            sum += static_cast<float>((qs[j] & 0x0Fu) | xh_0) * xp[j] +
                   static_cast<float>((qs[j] >> 4) | xh_1) * xp[j + 16];
            xsum += xp[j] + xp[j + 16];
        }
        acc += d * sum + m * xsum;
    }
    return acc;
}

// ===================================================================== Dispatch & capabilities
inline bool type_uses_q8(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
            return true;
        default:
            return false;
    }
}

inline bool type_uses_q8_k(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return true;
        default:
            return false;
    }
}

inline bool is_type_supported(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
            return true;
        default:
            return false;
    }
}

inline const char* active_kernel_label(uint32_t type) {
    const bool dp = has_neon_dotprod();
    const bool simd = has_asimd();
    const bool fp16 = has_fp16();
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q4_K: return dp ? "Q4_K x Q8_K · SDOT (4-row)" : "Q4_K · scalar";
        case GgmlType::Q6_K: return dp ? "Q6_K x Q8_K · SDOT (4-row)" : "Q6_K · scalar";
        case GgmlType::Q5_K: return dp ? "Q5_K x Q8_K · SDOT" : "Q5_K · scalar";
        case GgmlType::Q3_K: return dp ? "Q3_K x Q8_K · SDOT" : "Q3_K · scalar";
        case GgmlType::Q2_K: return dp ? "Q2_K x Q8_K · SDOT" : "Q2_K · scalar";
        case GgmlType::Q4_0: return dp ? "Q4_0 x Q8_0 · SDOT (4-row)" : "Q4_0 · scalar";
        case GgmlType::Q8_0: return dp ? "Q8_0 x Q8_0 · SDOT (4-row)" : "Q8_0 · scalar";
        case GgmlType::Q4_1: return dp ? "Q4_1 x Q8_0 · SDOT" : "Q4_1 · scalar";
        case GgmlType::Q5_0: return dp ? "Q5_0 x Q8_0 · SDOT" : "Q5_0 · scalar";
        case GgmlType::Q5_1: return dp ? "Q5_1 x Q8_0 · SDOT" : "Q5_1 · scalar";
        case GgmlType::F16:  return fp16 ? "F16 · ASIMD FP16" : "F16 · scalar";
        case GgmlType::BF16: return simd ? "BF16 · ASIMD" : "BF16 · scalar";
        case GgmlType::F32:  return simd ? "F32 · ASIMD (4-row)" : "F32 · scalar";
        default:             return "scalar";
    }
}

inline float dot_row(uint32_t type, const uint8_t* row, const float* x,
                     const BlockQ8_0* x_q8, const BlockQ8_K* x_q8k, size_t cols) {
    const bool use_dp = has_neon_dotprod();
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:  return dot_f32_f32(row, x, cols);
        case GgmlType::F16:  return dot_f16_f32(row, x, cols);
        case GgmlType::BF16: return dot_bf16_f32(row, x, cols);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        case GgmlType::Q4_0: return use_dp ? dot_q4_0_q8_0_sdot(row, x_q8, cols / 32) : dot_q4_0_q8_0_scalar(row, x_q8, cols / 32);
        case GgmlType::Q8_0: return use_dp ? dot_q8_0_q8_0_sdot(row, x_q8, cols / 32) : dot_q8_0_q8_0_scalar(row, x_q8, cols / 32);
        case GgmlType::Q4_1: return use_dp ? dot_q4_1_q8_0_sdot(row, x_q8, cols / 32) : dot_q4_1_f32(row, x, cols);
        case GgmlType::Q5_0: return use_dp ? dot_q5_0_q8_0_sdot(row, x_q8, cols / 32) : dot_q5_0_f32(row, x, cols);
        case GgmlType::Q5_1: return use_dp ? dot_q5_1_q8_0_sdot(row, x_q8, cols / 32) : dot_q5_1_f32(row, x, cols);
        case GgmlType::Q2_K: return use_dp ? dot_q2_k_q8_k_sdot(row, x_q8k, cols / 256) : dot_q2_k_f32(row, x, cols);
        case GgmlType::Q3_K: return use_dp ? dot_q3_k_q8_k_sdot(row, x_q8k, cols / 256) : dot_q3_k_f32(row, x, cols);
        case GgmlType::Q4_K: return use_dp ? dot_q4_k_q8_k_sdot(row, x_q8k, cols / 256) : dot_q4_k_f32(row, x, cols);
        case GgmlType::Q5_K: return use_dp ? dot_q5_k_q8_k_sdot(row, x_q8k, cols / 256) : dot_q5_k_f32(row, x, cols);
        case GgmlType::Q6_K: return use_dp ? dot_q6_k_q8_k_sdot(row, x_q8k, cols / 256) : dot_q6_k_f32(row, x, cols);
#else
        case GgmlType::Q4_0: (void)use_dp; return dot_q4_0_q8_0_scalar(row, x_q8, cols / 32);
        case GgmlType::Q8_0: (void)use_dp; return dot_q8_0_q8_0_scalar(row, x_q8, cols / 32);
        case GgmlType::Q4_1: return dot_q4_1_f32(row, x, cols);
        case GgmlType::Q5_0: return dot_q5_0_f32(row, x, cols);
        case GgmlType::Q5_1: return dot_q5_1_f32(row, x, cols);
        case GgmlType::Q2_K: (void)x_q8k; return dot_q2_k_f32(row, x, cols);
        case GgmlType::Q3_K: return dot_q3_k_f32(row, x, cols);
        case GgmlType::Q4_K: return dot_q4_k_f32(row, x, cols);
        case GgmlType::Q5_K: return dot_q5_k_f32(row, x, cols);
        case GgmlType::Q6_K: return dot_q6_k_f32(row, x, cols);
#endif
        default: return 0.0f;
    }
}

// High-throughput row range dot-product with 4-row interleaved tiling where profitable.
inline void dot_row_range(uint32_t type, const uint8_t* base, size_t rb, float* out,
                          int r_start, int r_end, const float* x,
                          const BlockQ8_0* x_q8, const BlockQ8_K* x_q8k, size_t cols) {
    int r = r_start;
    const bool use_dp = has_neon_dotprod();
    const GgmlType t = static_cast<GgmlType>(type);

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (use_dp) {
        if (t == GgmlType::Q4_K) {
            const size_t nb = cols / 256;
            for (; r + 4 <= r_end; r += 4) {
                dot_q4_k_q8_k_sdot_4rows(out + r, base + size_t(r) * rb, base + size_t(r + 1) * rb,
                                         base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, x_q8k, nb);
            }
            for (; r < r_end; ++r) out[r] = dot_q4_k_q8_k_sdot(base + size_t(r) * rb, x_q8k, nb);
            return;
        }
        if (t == GgmlType::Q6_K) {
            const size_t nb = cols / 256;
            for (; r + 4 <= r_end; r += 4) {
                dot_q6_k_q8_k_sdot_4rows(out + r, base + size_t(r) * rb, base + size_t(r + 1) * rb,
                                         base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, x_q8k, nb);
            }
            for (; r < r_end; ++r) out[r] = dot_q6_k_q8_k_sdot(base + size_t(r) * rb, x_q8k, nb);
            return;
        }
        if (t == GgmlType::Q4_0) {
            const size_t nb = cols / 32;
            for (; r + 4 <= r_end; r += 4) {
                dot_q4_0_q8_0_sdot_4rows(out + r, base + size_t(r) * rb, base + size_t(r + 1) * rb,
                                         base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, x_q8, nb);
            }
            for (; r < r_end; ++r) out[r] = dot_q4_0_q8_0_sdot(base + size_t(r) * rb, x_q8, nb);
            return;
        }
        if (t == GgmlType::Q8_0) {
            const size_t nb = cols / 32;
            for (; r + 4 <= r_end; r += 4) {
                dot_q8_0_q8_0_sdot_4rows(out + r, base + size_t(r) * rb, base + size_t(r + 1) * rb,
                                         base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, x_q8, nb);
            }
            for (; r < r_end; ++r) out[r] = dot_q8_0_q8_0_sdot(base + size_t(r) * rb, x_q8, nb);
            return;
        }
        if (t == GgmlType::Q5_K) {
            const size_t nb = cols / 256;
            for (; r < r_end; ++r) out[r] = dot_q5_k_q8_k_sdot(base + size_t(r) * rb, x_q8k, nb);
            return;
        }
        if (t == GgmlType::Q3_K) {
            const size_t nb = cols / 256;
            for (; r < r_end; ++r) out[r] = dot_q3_k_q8_k_sdot(base + size_t(r) * rb, x_q8k, nb);
            return;
        }
        if (t == GgmlType::Q2_K) {
            const size_t nb = cols / 256;
            for (; r < r_end; ++r) out[r] = dot_q2_k_q8_k_sdot(base + size_t(r) * rb, x_q8k, nb);
            return;
        }
        if (t == GgmlType::Q4_1) {
            const size_t nb = cols / 32;
            for (; r < r_end; ++r) out[r] = dot_q4_1_q8_0_sdot(base + size_t(r) * rb, x_q8, nb);
            return;
        }
        if (t == GgmlType::Q5_0) {
            const size_t nb = cols / 32;
            for (; r < r_end; ++r) out[r] = dot_q5_0_q8_0_sdot(base + size_t(r) * rb, x_q8, nb);
            return;
        }
        if (t == GgmlType::Q5_1) {
            const size_t nb = cols / 32;
            for (; r < r_end; ++r) out[r] = dot_q5_1_q8_0_sdot(base + size_t(r) * rb, x_q8, nb);
            return;
        }
    }
#endif
    (void)use_dp;
    if (t == GgmlType::F32) {
        for (; r + 4 <= r_end; r += 4) {
            dot_f32_f32_4rows(out + r, base + size_t(r) * rb, base + size_t(r + 1) * rb,
                              base + size_t(r + 2) * rb, base + size_t(r + 3) * rb, x, cols);
        }
        for (; r < r_end; ++r) out[r] = dot_f32_f32(base + size_t(r) * rb, x, cols);
        return;
    }
    for (; r < r_end; ++r) {
        out[r] = dot_row(type, base + size_t(r) * rb, x, x_q8, x_q8k, cols);
    }
}

// Batched row-range dot product: reads each weight matrix row ONCE across n_tok prompt tokens.
// `out` has layout [n_tok, out_stride], `x_batch` [n_tok, cols], `q8_batch` [n_tok, q8_stride],
// and `q8k_batch` [n_tok, q8k_stride].
inline void dot_row_range_batch(uint32_t type, const uint8_t* base, size_t rb,
                                float* out, size_t out_stride, int r_start, int r_end,
                                const float* x_batch, size_t cols,
                                const BlockQ8_0* q8_batch, size_t q8_stride,
                                const BlockQ8_K* q8k_batch, size_t q8k_stride,
                                int n_tok) {
    if (n_tok <= 0) return;
    if (n_tok == 1) {
        dot_row_range(type, base, rb, out, r_start, r_end, x_batch, q8_batch, q8k_batch, cols);
        return;
    }
    const bool use_dp = has_neon_dotprod();
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const GgmlType t = static_cast<GgmlType>(type);
    if (use_dp) {
        if (t == GgmlType::Q4_K) {
            const size_t nb = cols / 256;
            for (int r = r_start; r < r_end; ++r) {
                dot_q4_k_q8_k_sdot_batch(out + r, out_stride, base + size_t(r) * rb,
                                         q8k_batch, q8k_stride, nb, n_tok);
            }
            return;
        }
        if (t == GgmlType::Q6_K) {
            const size_t nb = cols / 256;
            for (int r = r_start; r < r_end; ++r) {
                dot_q6_k_q8_k_sdot_batch(out + r, out_stride, base + size_t(r) * rb,
                                         q8k_batch, q8k_stride, nb, n_tok);
            }
            return;
        }
    }
#endif
    (void)use_dp;
    // Generic fallback keeps the weight row hot in L1/L2 across all tokens in the batch.
    for (int r = r_start; r < r_end; ++r) {
        const uint8_t* wrow = base + size_t(r) * rb;
        for (int tok = 0; tok < n_tok; ++tok) {
            const float* xt = x_batch + size_t(tok) * cols;
            const BlockQ8_0* q8t = q8_batch ? (q8_batch + size_t(tok) * q8_stride) : nullptr;
            const BlockQ8_K* q8kt = q8k_batch ? (q8k_batch + size_t(tok) * q8k_stride) : nullptr;
            out[size_t(tok) * out_stride + r] = dot_row(type, wrow, xt, q8t, q8kt, cols);
        }
    }
}

// ===================================================================== Row dequantization (embeddings/norms)
inline void dequantize_row(uint32_t type, const uint8_t* row, float* out, size_t cols) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:
            std::memcpy(out, row, cols * sizeof(float));
            return;
        case GgmlType::F16:
            for (size_t i = 0; i < cols; ++i) out[i] = fp16_to_fp32(read_u16_le(row + i * 2));
            return;
        case GgmlType::BF16:
            for (size_t i = 0; i < cols; ++i) out[i] = bf16_to_fp32(read_u16_le(row + i * 2));
            return;
        case GgmlType::Q4_0: {
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 18;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const uint8_t* qs = blk + 2;
                float* dst = out + i * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * static_cast<float>(static_cast<int32_t>(qs[j] & 0x0Fu) - 8);
                    dst[j + 16] = d * static_cast<float>(static_cast<int32_t>(qs[j] >> 4) - 8);
                }
            }
            return;
        }
        case GgmlType::Q4_1: {
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 20;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const float m = fp16_to_fp32(read_u16_le(blk + 2));
                const uint8_t* qs = blk + 4;
                float* dst = out + i * 32;
                for (int j = 0; j < 16; ++j) {
                    dst[j]      = d * static_cast<float>(qs[j] & 0x0Fu) + m;
                    dst[j + 16] = d * static_cast<float>(qs[j] >> 4) + m;
                }
            }
            return;
        }
        case GgmlType::Q5_0: {
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 22;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const uint32_t qh = read_u32_le(blk + 2);
                const uint8_t* qs = blk + 6;
                float* dst = out + i * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                    dst[j]      = d * static_cast<float>(static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0) - 16);
                    dst[j + 16] = d * static_cast<float>(static_cast<int32_t>((qs[j] >> 4) | xh_1) - 16);
                }
            }
            return;
        }
        case GgmlType::Q5_1: {
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 24;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const float m = fp16_to_fp32(read_u16_le(blk + 2));
                const uint32_t qh = read_u32_le(blk + 4);
                const uint8_t* qs = blk + 8;
                float* dst = out + i * 32;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
                    const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
                    dst[j]      = d * static_cast<float>((qs[j] & 0x0Fu) | xh_0) + m;
                    dst[j + 16] = d * static_cast<float>((qs[j] >> 4) | xh_1) + m;
                }
            }
            return;
        }
        case GgmlType::Q8_0: {
            const size_t nb = cols / 32;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 34;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                float* dst = out + i * 32;
                for (int j = 0; j < 32; ++j) dst[j] = d * static_cast<float>(qs[j]);
            }
            return;
        }
        case GgmlType::Q2_K: {
            const size_t nb = cols / 256;
            float* y = out;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 84;
                const uint8_t* scales = blk;
                const uint8_t* q = blk + 16;
                const float d = fp16_to_fp32(read_u16_le(blk + 80));
                const float dmin = fp16_to_fp32(read_u16_le(blk + 82));
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * static_cast<float>(sc & 0x0Fu);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = scales[is++];
                        dl = d * static_cast<float>(sc & 0x0Fu);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q3_K: {
            const size_t nb = cols / 256;
            const uint32_t kmask1 = 0x03030303u, kmask2 = 0x0f0f0f0fu;
            float* y = out;
            for (size_t i = 0; i < nb; ++i) {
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
                const float d_all = fp16_to_fp32(read_u16_le(blk + 108));
                int is = 0;
                uint8_t m = 1;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * static_cast<float>(static_cast<int32_t>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l)
                            *y++ = dl * static_cast<float>(static_cast<int32_t>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q += 32;
                }
            }
            return;
        }
        case GgmlType::Q4_K: {
            const size_t nb = cols / 256;
            float* y = out;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 144;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const float dmin = fp16_to_fp32(read_u16_le(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* q = blk + 16;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is, scales, sc, m);
                    const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc), m2 = dmin * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
                    q += 32; is += 2;
                }
            }
            return;
        }
        case GgmlType::Q5_K: {
            const size_t nb = cols / 256;
            float* y = out;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 176;
                const float d = fp16_to_fp32(read_u16_le(blk));
                const float dmin = fp16_to_fp32(read_u16_le(blk + 2));
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* ql = blk + 48;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc, m;
                    get_scale_min_k4(is, scales, sc, m);
                    const float d1 = d * static_cast<float>(sc), m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc), m2 = dmin * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    ql += 32; is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return;
        }
        case GgmlType::Q6_K: {
            const size_t nb = cols / 256;
            float* y = out;
            for (size_t i = 0; i < nb; ++i) {
                const uint8_t* blk = row + i * 210;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                const float d = fp16_to_fp32(read_u16_le(blk + 208));
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int32_t q1 = static_cast<int32_t>((ql[l +  0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                        const int32_t q2 = static_cast<int32_t>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                        const int32_t q3 = static_cast<int32_t>((ql[l +  0] >> 4)    | (((qh[l] >> 4) & 3u) << 4)) - 32;
                        const int32_t q4 = static_cast<int32_t>((ql[l + 32] >> 4)    | (((qh[l] >> 6) & 3u) << 4)) - 32;
                        y[l +  0] = d * static_cast<float>(sc[is + 0] * q1);
                        y[l + 32] = d * static_cast<float>(sc[is + 2] * q2);
                        y[l + 64] = d * static_cast<float>(sc[is + 4] * q3);
                        y[l + 96] = d * static_cast<float>(sc[is + 6] * q4);
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        default:
            std::memset(out, 0, cols * sizeof(float));
            return;
    }
}

} // namespace munch::kernels
