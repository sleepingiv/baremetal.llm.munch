#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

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

inline float fp32_to_fp32(const uint8_t* p) {
    float v = 0.0f;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline float bf16_to_fp32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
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

inline void quantize_row_q8_0(const float* x, BlockQ8_0* out, size_t n) {
    const size_t n_blocks = n / 32;
    for (size_t i = 0; i < n_blocks; ++i) {
        const float* src = x + i * 32;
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
    }
}

inline float dot_q8_0_q8_0(const uint8_t* a_bytes, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 34;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const int8_t* qa = reinterpret_cast<const int8_t*>(blk + 2);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
        int32x4_t sum = vdupq_n_s32(0);
        sum = vdotq_s32(sum, vld1q_s8(qa), vld1q_s8(b[i].qs));
        sum = vdotq_s32(sum, vld1q_s8(qa + 16), vld1q_s8(b[i].qs + 16));
        acc += (da * db) * static_cast<float>(vaddvq_s32(sum));
#else
        int32_t sum = 0;
        for (int j = 0; j < 32; ++j) {
            sum += static_cast<int32_t>(qa[j]) * static_cast<int32_t>(b[i].qs[j]);
        }
        acc += (da * db) * static_cast<float>(sum);
#endif
    }
    return acc;
}

inline float dot_q4_0_q8_0_raw(const uint8_t* a_bytes, const BlockQ8_0* b, size_t n_blocks) {
    float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    const uint8x16_t mask_low = vdupq_n_u8(0x0F);
    const int8x16_t offset = vdupq_n_s8(-8);
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 18;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const uint8x16_t raw = vld1q_u8(blk + 2);
        const int8x16_t lo = vaddq_s8(vreinterpretq_s8_u8(vandq_u8(raw, mask_low)), offset);
        const int8x16_t hi = vaddq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), offset);
        int32x4_t sum = vdupq_n_s32(0);
        sum = vdotq_s32(sum, lo, vld1q_s8(b[i].qs));
        sum = vdotq_s32(sum, hi, vld1q_s8(b[i].qs + 16));
        acc += (da * db) * static_cast<float>(vaddvq_s32(sum));
    }
#else
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = a_bytes + i * 18;
        const float da = fp16_to_fp32(read_u16_le(blk));
        const float db = fp16_to_fp32(b[i].d);
        const uint8_t* qs = blk + 2;
        int32_t sum = 0;
        for (int j = 0; j < 16; ++j) {
            const int32_t x0 = static_cast<int32_t>(qs[j] & 0x0Fu) - 8;
            const int32_t x1 = static_cast<int32_t>(qs[j] >> 4) - 8;
            sum += x0 * static_cast<int32_t>(b[i].qs[j]);
            sum += x1 * static_cast<int32_t>(b[i].qs[j + 16]);
        }
        acc += (da * db) * static_cast<float>(sum);
    }
#endif
    return acc;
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

inline float dot_f16_f32(const uint8_t* row, const float* x, size_t cols) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float16_t* w = reinterpret_cast<const float16_t*>(row);
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= cols; i += 8) {
        acc0 = vfmaq_f32(acc0, vcvt_f32_f16(vld1_f16(w + i)), vld1q_f32(x + i));
        acc1 = vfmaq_f32(acc1, vcvt_f32_f16(vld1_f16(w + i + 4)), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < cols; ++i) sum += fp16_to_fp32(read_u16_le(row + i * 2)) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (size_t i = 0; i < cols; ++i) sum += fp16_to_fp32(read_u16_le(row + i * 2)) * x[i];
    return sum;
#endif
}

inline float dot_bf16_f32(const uint8_t* row, const float* x, size_t cols) {
    float sum = 0.0f;
    for (size_t i = 0; i < cols; ++i) sum += bf16_to_fp32(read_u16_le(row + i * 2)) * x[i];
    return sum;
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
        float sum = 0.0f;
        float xsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float x0 = xp[j];
            const float x1 = xp[j + 16];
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
            const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0) - 16;
            const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh_1) - 16;
            sum += static_cast<float>(x0) * xp[j] + static_cast<float>(x1) * xp[j + 16];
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
        float sum = 0.0f;
        float xsum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t xh_0 = static_cast<uint8_t>(((qh >> j) << 4) & 0x10u);
            const uint8_t xh_1 = static_cast<uint8_t>((qh >> (j + 12)) & 0x10u);
            const int32_t x0 = static_cast<int32_t>((qs[j] & 0x0Fu) | xh_0);
            const int32_t x1 = static_cast<int32_t>((qs[j] >> 4) | xh_1);
            sum += static_cast<float>(x0) * xp[j] + static_cast<float>(x1) * xp[j + 16];
            xsum += xp[j] + xp[j + 16];
        }
        acc += d * sum + m * xsum;
    }
    return acc;
}

inline float dot_q2_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 84;
        const uint8_t* scales = blk;
        const uint8_t* q = blk + 16;
        const float d = fp16_to_fp32(read_u16_le(blk + 80));
        const float dmin = fp16_to_fp32(read_u16_le(blk + 82));
        const float* xp = x + i * 256;
        int is = 0;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = scales[is++];
                float dl = d * static_cast<float>(sc & 0x0Fu);
                float ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const float qv = static_cast<float>((q[l] >> shift) & 3u);
                    acc += (dl * qv - ml) * (*xp++);
                }
                sc = scales[is++];
                dl = d * static_cast<float>(sc & 0x0Fu);
                ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) {
                    const float qv = static_cast<float>((q[l + 16] >> shift) & 3u);
                    acc += (dl * qv - ml) * (*xp++);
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
        const float d_all = fp16_to_fp32(read_u16_le(blk + 108));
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
        const float d = fp16_to_fp32(read_u16_le(blk));
        const float dmin = fp16_to_fp32(read_u16_le(blk + 2));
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

            float sum1 = 0.0f, xsum1 = 0.0f;
            float sum2 = 0.0f, xsum2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float x0 = xp[l];
                const float x1 = xp[l + 32];
                sum1 += static_cast<float>(q[l] & 0x0Fu) * x0;
                xsum1 += x0;
                sum2 += static_cast<float>(q[l] >> 4) * x1;
                xsum2 += x1;
            }
            acc += (d1 * sum1 - m1 * xsum1) + (d2 * sum2 - m2 * xsum2);
            q += 32;
            xp += 64;
            is += 2;
        }
    }
    return acc;
}

inline float dot_q5_k_f32(const uint8_t* row, const float* x, size_t cols) {
    const size_t n_blocks = cols / 256;
    float acc = 0.0f;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t* blk = row + i * 176;
        const float d = fp16_to_fp32(read_u16_le(blk));
        const float dmin = fp16_to_fp32(read_u16_le(blk + 2));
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

            float sum1 = 0.0f, xsum1 = 0.0f;
            float sum2 = 0.0f, xsum2 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float x0 = xp[l];
                const float x1 = xp[l + 32];
                const int32_t v0 = (ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                const int32_t v1 = (ql[l] >> 4)    + ((qh[l] & u2) ? 16 : 0);
                sum1 += static_cast<float>(v0) * x0;
                xsum1 += x0;
                sum2 += static_cast<float>(v1) * x1;
                xsum2 += x1;
            }
            acc += (d1 * sum1 - m1 * xsum1) + (d2 * sum2 - m2 * xsum2);
            ql += 32;
            xp += 64;
            is += 2;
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
        const float d = fp16_to_fp32(read_u16_le(blk + 208));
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
            xp += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return acc;
}

inline float dot_row(uint32_t type, const uint8_t* row, const float* x, const BlockQ8_0* x_q8, size_t cols) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:  return dot_f32_f32(row, x, cols);
        case GgmlType::F16:  return dot_f16_f32(row, x, cols);
        case GgmlType::BF16: return dot_bf16_f32(row, x, cols);
        case GgmlType::Q4_0: return dot_q4_0_q8_0_raw(row, x_q8, cols / 32);
        case GgmlType::Q8_0: return dot_q8_0_q8_0(row, x_q8, cols / 32);
        case GgmlType::Q4_1: return dot_q4_1_f32(row, x, cols);
        case GgmlType::Q5_0: return dot_q5_0_f32(row, x, cols);
        case GgmlType::Q5_1: return dot_q5_1_f32(row, x, cols);
        case GgmlType::Q2_K: return dot_q2_k_f32(row, x, cols);
        case GgmlType::Q3_K: return dot_q3_k_f32(row, x, cols);
        case GgmlType::Q4_K: return dot_q4_k_f32(row, x, cols);
        case GgmlType::Q5_K: return dot_q5_k_f32(row, x, cols);
        case GgmlType::Q6_K: return dot_q6_k_f32(row, x, cols);
        default: return 0.0f;
    }
}

inline bool type_uses_q8(uint32_t type) {
    return static_cast<GgmlType>(type) == GgmlType::Q4_0 ||
           static_cast<GgmlType>(type) == GgmlType::Q8_0;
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
            const uint32_t kmask1 = 0x03030303u;
            const uint32_t kmask2 = 0x0f0f0f0fu;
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
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int32_t>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4));
                        }
                        dl = d_all * static_cast<float>(scales[is++] - 32);
                        for (int l = 0; l < 16; ++l) {
                            *y++ = dl * static_cast<float>(static_cast<int32_t>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4));
                        }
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
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = dmin * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>(q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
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
                    const float d1 = d * static_cast<float>(sc);
                    const float m1 = dmin * static_cast<float>(m);
                    get_scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * static_cast<float>(sc);
                    const float m2 = dmin * static_cast<float>(m);
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
                    }
                    for (int l = 0; l < 32; ++l) {
                        *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
                    }
                    ql += 32;
                    is += 2;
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
                    y += 128;
                    ql += 64;
                    qh += 32;
                    sc += 8;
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
