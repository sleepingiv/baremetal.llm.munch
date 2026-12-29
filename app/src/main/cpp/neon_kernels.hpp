#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "cpu_features.hpp"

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

// Standard GGML Q8_K super-block (256 activations, FP32 scale + 256 int8 + 16x16-elem sums)
struct alignas(4) BlockQ8_K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};

inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    __fp16 f;
    std::memcpy(&f, &h, sizeof(h));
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
    std::memcpy(&res, &out, sizeof(res));
    return res;
#endif
}

inline uint16_t fp32_to_fp16(float f) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC)
    const __fp16 h = static_cast<__fp16>(f);
    uint16_t out = 0;
    std::memcpy(&out, &h, sizeof(out));
    return out;
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
#endif
}

#if defined(__aarch64__) && defined(__ARM_NEON)
// Fast, branchless ASIMD exp(x) using Cody-Waite range reduction + degree-5 polynomial.
// Max relative error ~1e-6 for |x| <= 88, safe for SiLU and attention.
inline float32x4_t neon_exp_f32(float32x4_t x) {
    const float32x4_t lo = vdupq_n_f32(-87.0f);
    const float32x4_t hi = vdupq_n_f32(87.0f);
    x = vmaxq_f32(vminq_f32(x, hi), lo);

    const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
    const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);

    float32x4_t n = vrndnq_f32(vmulq_f32(x, log2e));
    float32x4_t r = vmlsq_f32(x, n, ln2_hi);
    r = vmlsq_f32(r, n, ln2_lo);

    const float32x4_t c0 = vdupq_n_f32(1.0f);
    const float32x4_t c1 = vdupq_n_f32(1.0f);
    const float32x4_t c2 = vdupq_n_f32(0.5f);
    const float32x4_t c3 = vdupq_n_f32(0.16666667163f);
    const float32x4_t c4 = vdupq_n_f32(0.04166666791f);
    const float32x4_t c5 = vdupq_n_f32(0.00833333377f);

    float32x4_t p = vfmaq_f32(c4, c5, r);
    p = vfmaq_f32(c3, p, r);
    p = vfmaq_f32(c2, p, r);
    p = vfmaq_f32(c1, p, r);
    p = vfmaq_f32(c0, p, r);

    int32x4_t ni = vcvtq_s32_f32(n);
    int32x4_t pow2n = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n));
}
#endif

/**
 * Q4_0 x Q8_0 block dot product using ARMv8.2-A SDOT when available,
 * with a portable scalar reference fallback.
 */
inline float dot_q4_0_q8_0(const BlockQ4_0* a, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (has_neon_dotprod()) {
        const uint8x16_t mask_low = vdupq_n_u8(0x0F);
        const int8x16_t offset = vdupq_n_s8(-8);
        size_t i = 0;
        for (; i + 1 < n_blocks; i += 2) {
            const float d0 = fp16_to_fp32(a[i].d) * fp16_to_fp32(b[i].d);
            const float d1 = fp16_to_fp32(a[i + 1].d) * fp16_to_fp32(b[i + 1].d);

            const uint8x16_t r0 = vld1q_u8(a[i].qs);
            const uint8x16_t r1 = vld1q_u8(a[i + 1].qs);

            int32x4_t s0 = vdotq_s32(vdupq_n_s32(0),
                                     vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask_low)), offset),
                                     vld1q_s8(b[i].qs));
            s0 = vdotq_s32(s0,
                           vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), offset),
                           vld1q_s8(b[i].qs + 16));

            int32x4_t s1 = vdotq_s32(vdupq_n_s32(0),
                                     vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r1, mask_low)), offset),
                                     vld1q_s8(b[i + 1].qs));
            s1 = vdotq_s32(s1,
                           vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r1, 4)), offset),
                           vld1q_s8(b[i + 1].qs + 16));

            acc += d0 * static_cast<float>(vaddvq_s32(s0)) + d1 * static_cast<float>(vaddvq_s32(s1));
        }
        for (; i < n_blocks; ++i) {
            const uint8x16_t r0 = vld1q_u8(a[i].qs);
            int32x4_t s0 = vdotq_s32(vdupq_n_s32(0),
                                     vaddq_s8(vreinterpretq_s8_u8(vandq_u8(r0, mask_low)), offset),
                                     vld1q_s8(b[i].qs));
            s0 = vdotq_s32(s0,
                           vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(r0, 4)), offset),
                           vld1q_s8(b[i].qs + 16));
            acc += (fp16_to_fp32(a[i].d) * fp16_to_fp32(b[i].d)) * static_cast<float>(vaddvq_s32(s0));
        }
        return acc;
    }
#endif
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
    return acc;
}

inline void rms_norm(float* out, const float* x, const float* weight, size_t n, float eps = 1e-5f) {
    float ss = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        acc0 = vfmaq_f32(acc0, v0, v0);
        acc1 = vfmaq_f32(acc1, v1, v1);
    }
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        acc0 = vfmaq_f32(acc0, v, v);
    }
    ss = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    const float32x4_t vscale = vdupq_n_f32(scale);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const float32x4_t v0 = vld1q_f32(x + i);
        const float32x4_t v1 = vld1q_f32(x + i + 4);
        const float32x4_t w0 = vld1q_f32(weight + i);
        const float32x4_t w1 = vld1q_f32(weight + i + 4);
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(v0, vscale), w0));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(v1, vscale), w1));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vmulq_f32(vmulq_f32(vld1q_f32(x + i), vscale), vld1q_f32(weight + i)));
    }
    for (; i < n; ++i) {
        out[i] = x[i] * scale * weight[i];
    }
#else
    for (size_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (size_t i = 0; i < n; ++i) {
        out[i] = x[i] * scale * weight[i];
    }
#endif
}

inline void silu_mul(float* out, const float* gate, const float* up, size_t n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t one = vdupq_n_f32(1.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t g = vld1q_f32(gate + i);
        const float32x4_t u = vld1q_f32(up + i);
        const float32x4_t denom = vaddq_f32(one, neon_exp_f32(vnegq_f32(g)));
        const float32x4_t silu = vdivq_f32(g, denom);
        vst1q_f32(out + i, vmulq_f32(silu, u));
    }
    for (; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
#else
    for (size_t i = 0; i < n; ++i) {
        const float g = gate[i];
        out[i] = (g / (1.0f + std::exp(-g))) * up[i];
    }
#endif
}

inline void vec_add_inplace(float* dst, const float* src, size_t n) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#else
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
#endif
}

inline void store_fp16_row(uint16_t* dst, const float* src, size_t n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        vst1q_f16(reinterpret_cast<float16_t*>(dst + i),
                  vcombine_f16(vcvt_f16_f32(vld1q_f32(src + i)),
                               vcvt_f16_f32(vld1q_f32(src + i + 4))));
    }
    for (; i + 4 <= n; i += 4) {
        vst1_f16(reinterpret_cast<float16_t*>(dst + i), vcvt_f16_f32(vld1q_f32(src + i)));
    }
    for (; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
#else
    for (size_t i = 0; i < n; ++i) dst[i] = fp32_to_fp16(src[i]);
#endif
}

inline float dot_f32_f16_head(const float* q, const uint16_t* k, size_t n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float16_t* kp = reinterpret_cast<const float16_t*>(k);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t kv = vld1q_f16(kp + i);
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), vcvt_f32_f16(vget_low_f16(kv)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(q + i + 4), vcvt_f32_f16(vget_high_f16(kv)));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(q + i), vcvt_f32_f16(vld1_f16(kp + i)));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += q[i] * fp16_to_fp32(k[i]);
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) sum += q[i] * fp16_to_fp32(k[i]);
    return sum;
#endif
}

inline void axpy_f16_to_f32_head(float* out, const uint16_t* v, float a, size_t n) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float16_t* vp = reinterpret_cast<const float16_t*>(v);
    const float32x4_t va = vdupq_n_f32(a);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const float16x8_t vv = vld1q_f16(vp + i);
        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), va, vcvt_f32_f16(vget_low_f16(vv))));
        vst1q_f32(out + i + 4, vfmaq_f32(vld1q_f32(out + i + 4), va, vcvt_f32_f16(vget_high_f16(vv))));
    }
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(out + i, vfmaq_f32(vld1q_f32(out + i), va, vcvt_f32_f16(vld1_f16(vp + i))));
    }
    for (; i < n; ++i) out[i] += a * fp16_to_fp32(v[i]);
#else
    for (size_t i = 0; i < n; ++i) out[i] += a * fp16_to_fp32(v[i]);
#endif
}

inline int32_t argmax_f32(const float* x, int32_t n) {
    if (n <= 0) return 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    int32_t best_idx = 0;
    float best_val = x[0];
    int32_t i = 0;
    float32x4_t vmax = vdupq_n_f32(best_val);
    int32x4_t vidx = {0, 1, 2, 3};
    int32x4_t vbest_idx = vdupq_n_s32(0);
    const int32x4_t vfour = vdupq_n_s32(4);
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i);
        const uint32x4_t gt = vcgtq_f32(v, vmax);
        vmax = vbslq_f32(gt, v, vmax);
        vbest_idx = vbslq_s32(gt, vidx, vbest_idx);
        vidx = vaddq_s32(vidx, vfour);
    }
    float vals[4];
    int32_t idxs[4];
    vst1q_f32(vals, vmax);
    vst1q_s32(idxs, vbest_idx);
    for (int j = 0; j < 4; ++j) {
        if (vals[j] > best_val || (vals[j] == best_val && idxs[j] < best_idx)) {
            best_val = vals[j];
            best_idx = idxs[j];
        }
    }
    for (; i < n; ++i) {
        if (x[i] > best_val) {
            best_val = x[i];
            best_idx = i;
        }
    }
    return best_idx;
#else
    int32_t best = 0;
    float best_val = x[0];
    for (int32_t i = 1; i < n; ++i) {
        if (x[i] > best_val) {
            best_val = x[i];
            best = i;
        }
    }
    return best;
#endif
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
