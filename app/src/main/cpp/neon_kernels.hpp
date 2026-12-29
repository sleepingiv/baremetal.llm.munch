#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace munch::kernels {

// Standard GGML Q4_0 block (32 weights, FP16 scale + 16 packed nibble bytes)
struct alignas(2) BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};

// Standard GGML Q8_0 block (32 weights, FP16 scale + 32 int8 weights)
struct alignas(2) BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};

inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 f;
    __builtin_memcpy(&f, &h, sizeof(h));
    return static_cast<float>(f);
#else
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float res = 0.0f;
    __builtin_memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

inline bool has_neon_dotprod() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    return true;
#else
    return false;
#endif
}

inline bool has_fp16() {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return true;
#else
    return false;
#endif
}

/**
 * Q4_0 x Q8_0 block dot product using ARMv8.2-A SDOT when available,
 * with a portable scalar reference fallback.
 */
inline float dot_q4_0_q8_0(const BlockQ4_0* a, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset = vdupq_n_s8(-8);
    for (size_t i = 0; i < n_blocks; ++i) {
        const float da = fp16_to_fp32(a[i].d);
        const float db = fp16_to_fp32(b[i].d);

        const uint8x16_t raw = vld1q_u8(a[i].qs);
        const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_low)), offset);
        const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), offset);

        const int8x16_t y0 = vld1q_s8(b[i].qs);
        const int8x16_t y1 = vld1q_s8(b[i].qs + 16);

        int32x4_t sum = vdupq_n_s32(0);
        sum = vdotq_s32(sum, lo, y0);
        sum = vdotq_s32(sum, hi, y1);
        acc += (da * db) * static_cast<float>(vaddvq_s32(sum));
    }
#else
    for (size_t i = 0; i < n_blocks; ++i) {
        const float da = fp16_to_fp32(a[i].d);
        const float db = fp16_to_fp32(b[i].d);
        int32_t sum = 0;
        for (int j = 0; j < 16; ++j) {
            const int32_t x0 = static_cast<int32_t>(a[i].qs[j] & 0x0Fu) - 8;
            const int32_t x1 = static_cast<int32_t>(a[i].qs[j] >> 4) - 8;
            sum += x0 * static_cast<int32_t>(b[i].qs[j]);
            sum += x1 * static_cast<int32_t>(b[i].qs[j + 16]);
        }
        acc += (da * db) * static_cast<float>(sum);
    }
#endif
    return acc;
}

inline void rms_norm(float* out, const float* x, const float* weight, size_t n, float eps = 1e-5f) {
    float ss = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        acc = vmlaq_f32(acc, v, v);
    }
    ss = vaddvq_f32(acc);
    for (; i < n; ++i) ss += x[i] * x[i];
#else
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
#endif
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * scale * weight[i];
    }
}

inline void silu_mul(float* out, const float* gate, const float* up, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
}

inline void apply_rope(float* qk, size_t head_dim, size_t pos, float freq_base = 10000.0f) {
    const size_t half = head_dim / 2;
    for (size_t i = 0; i < half; ++i) {
        const float freq = 1.0f / std::pow(freq_base, static_cast<float>(2 * i) / static_cast<float>(head_dim));
        const float angle = static_cast<float>(pos) * freq;
        const float cs = std::cos(angle);
        const float sn = std::sin(angle);
        const float x0 = qk[i];
        const float x1 = qk[i + half];
        qk[i] = x0 * cs - x1 * sn;
        qk[i + half] = x0 * sn + x1 * cs;
    }
}

} // namespace munch::kernels
