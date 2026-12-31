#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#if defined(__linux__) || defined(__ANDROID__)
#include <sys/sysinfo.h>
#endif

#include "affinity_pool.hpp"
#include "neon_kernels.hpp"

namespace munch {
namespace qwen35 {

inline uint64_t detect_total_ram_bytes() {
#if defined(__linux__) || defined(__ANDROID__)
    struct sysinfo si;
    std::memset(&si, 0, sizeof(si));
    if (sysinfo(&si) == 0 && si.totalram > 0 && si.mem_unit > 0) {
        return static_cast<uint64_t>(si.totalram) * static_cast<uint64_t>(si.mem_unit);
    }
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (f) {
        char line[128];
        uint64_t kb = 0;
        while (std::fgets(line, sizeof(line), f)) {
            if (std::sscanf(line, "MemTotal: %llu kB",
                            reinterpret_cast<unsigned long long*>(&kb)) == 1) {
                std::fclose(f);
                return kb * 1024ULL;
            }
        }
        std::fclose(f);
    }
#endif
    return 0;
}

inline std::string format_gb(uint64_t bytes) {
    const double gb = static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0);
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", gb);
    return std::string(buf);
}

struct LinearConfig {
    bool active = false;
    int32_t conv_kernel = 4;
    int32_t n_k_heads = 0;
    int32_t n_v_heads = 0;
    int32_t head_k_dim = 0;
    int32_t head_v_dim = 0;
    int32_t key_dim = 0;     // n_k_heads * head_k_dim
    int32_t inner_size = 0;  // n_v_heads * head_v_dim
    int32_t conv_dim = 0;    // 2 * key_dim + inner_size

    size_t conv_state_elems() const {
        if (!active || conv_kernel <= 1) return 0;
        return static_cast<size_t>(conv_dim) * static_cast<size_t>(conv_kernel - 1);
    }

    size_t recurrent_state_elems() const {
        if (!active) return 0;
        return static_cast<size_t>(n_v_heads) *
               static_cast<size_t>(head_v_dim) *
               static_cast<size_t>(head_k_dim);
    }
};

inline float clamp_exp(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 87.0f) x = 87.0f;
    return std::exp(x);
}

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float z = clamp_exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = clamp_exp(x);
    return z / (1.0f + z);
}

inline float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return clamp_exp(x);
    return std::log1p(std::exp(x));
}

inline float silu_f32(float x) {
    return x * sigmoid_f32(x);
}

// Causal depthwise conv1d + SiLU over [conv_dim] channels with rolling state [conv_dim, K-1].
// GGUF ssm_conv1d.weight layout: dims[0] = conv_kernel (contiguous), dims[1] = conv_dim.
inline void conv1d_silu_step(float* qkv, float* conv_state, const float* conv_w,
                             int32_t conv_dim, int32_t conv_kernel) {
    if (conv_kernel <= 1) {
        for (int32_t c = 0; c < conv_dim; ++c) {
            qkv[c] = silu_f32(qkv[c] * conv_w[c]);
        }
        return;
    }

    const int32_t hist = conv_kernel - 1;
    for (int32_t c = 0; c < conv_dim; ++c) {
        float* st = conv_state + static_cast<size_t>(c) * static_cast<size_t>(hist);
        const float* w = conv_w + static_cast<size_t>(c) * static_cast<size_t>(conv_kernel);
        const float cur = qkv[c];

        float acc = 0.0f;
        for (int32_t k = 0; k < hist; ++k) {
            acc += st[k] * w[k];
        }
        acc += cur * w[hist];

        // Shift rolling window left by 1 and append current sample.
        for (int32_t k = 0; k < hist - 1; ++k) {
            st[k] = st[k + 1];
        }
        st[hist - 1] = cur;

        qkv[c] = silu_f32(acc);
    }
}

// L2 normalize each head vector in place and multiply by extra scale factor.
inline void l2_norm_heads(float* vec, int32_t n_heads, int32_t head_dim, float scale, float eps) {
    for (int32_t h = 0; h < n_heads; ++h) {
        float* p = vec + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        float ss = 0.0f;
        int32_t i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        float32x4_t acc = vdupq_n_f32(0.0f);
        for (; i + 4 <= head_dim; i += 4) {
            const float32x4_t v = vld1q_f32(p + i);
            acc = vfmaq_f32(acc, v, v);
        }
        ss = vaddvq_f32(acc);
#endif
        for (; i < head_dim; ++i) {
            ss += p[i] * p[i];
        }
        const float mul = scale / std::sqrt(ss + eps);
        i = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
        const float32x4_t mv = vdupq_n_f32(mul);
        for (; i + 4 <= head_dim; i += 4) {
            vst1q_f32(p + i, vmulq_f32(vld1q_f32(p + i), mv));
        }
#endif
        for (; i < head_dim; ++i) {
            p[i] *= mul;
        }
    }
}

// Multiply attention output elementwise by sigmoid(gate) in place (full-attention gated Q).
inline void apply_sigmoid_gate_inplace(float* out, const float* gate, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] *= sigmoid_f32(gate[i]);
    }
}

// One token step of Gated DeltaNet across all n_v_heads (tiled V->K layout: kh = vh % n_k_heads),
// followed by per-head RMSNorm * SiLU(z).
inline void gated_delta_net_step(
    float* out,
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* z,
    const float* alpha,
    const float* beta_raw,
    const float* ssm_a,
    const float* ssm_dt_bias,
    const float* ssm_norm_w,
    const LinearConfig& cfg,
    float norm_eps,
    AffinityPool& pool
) {
    const int32_t n_k = cfg.n_k_heads;
    const int32_t n_v = cfg.n_v_heads;
    const int32_t dk_dim = cfg.head_k_dim;
    const int32_t dv_dim = cfg.head_v_dim;
    const size_t mat_elems = static_cast<size_t>(dv_dim) * static_cast<size_t>(dk_dim);

    pool.parallel_for(n_v, [&](int vh_start, int vh_end, int) {
        for (int32_t vh = vh_start; vh < vh_end; ++vh) {
            // llama.cpp PR #19468 stores Qwen3.5 V heads in tiled order matching ggml_repeat.
            const int32_t kh = vh % n_k;
            const float* qh = q + static_cast<size_t>(kh) * static_cast<size_t>(dk_dim);
            const float* kh_ptr = k + static_cast<size_t>(kh) * static_cast<size_t>(dk_dim);
            const float* vh_ptr = v + static_cast<size_t>(vh) * static_cast<size_t>(dv_dim);
            const float* zh = z + static_cast<size_t>(vh) * static_cast<size_t>(dv_dim);
            float* oh = out + static_cast<size_t>(vh) * static_cast<size_t>(dv_dim);
            float* sh = state + static_cast<size_t>(vh) * mat_elems;

            // ssm_a in llama.cpp GGUF is already -exp(A_log).
            const float a_val = alpha[vh] + ssm_dt_bias[vh];
            const float g = ssm_a[vh] * softplus_f32(a_val);
            const float decay = clamp_exp(g);
            const float beta = sigmoid_f32(beta_raw[vh]);

            for (int32_t dv = 0; dv < dv_dim; ++dv) {
                float* sr = sh + static_cast<size_t>(dv) * static_cast<size_t>(dk_dim);

                // Pass 1: decay state row and compute kv_mem = <sr, k>.
                float kv_mem = 0.0f;
                int32_t dk = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vd = vdupq_n_f32(decay);
                float32x4_t acc_kv = vdupq_n_f32(0.0f);
                for (; dk + 4 <= dk_dim; dk += 4) {
                    float32x4_t sv = vmulq_f32(vld1q_f32(sr + dk), vd);
                    vst1q_f32(sr + dk, sv);
                    acc_kv = vfmaq_f32(acc_kv, sv, vld1q_f32(kh_ptr + dk));
                }
                kv_mem = vaddvq_f32(acc_kv);
#endif
                for (; dk < dk_dim; ++dk) {
                    const float sv = sr[dk] * decay;
                    sr[dk] = sv;
                    kv_mem += sv * kh_ptr[dk];
                }

                // Pass 2: rank-1 delta write sr += k * delta and read o = <sr, q>.
                const float delta = (vh_ptr[dv] - kv_mem) * beta;
                float o_sum = 0.0f;
                dk = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                const float32x4_t vdel = vdupq_n_f32(delta);
                float32x4_t acc_o = vdupq_n_f32(0.0f);
                for (; dk + 4 <= dk_dim; dk += 4) {
                    float32x4_t sv = vfmaq_f32(vld1q_f32(sr + dk), vld1q_f32(kh_ptr + dk), vdel);
                    vst1q_f32(sr + dk, sv);
                    acc_o = vfmaq_f32(acc_o, sv, vld1q_f32(qh + dk));
                }
                o_sum = vaddvq_f32(acc_o);
#endif
                for (; dk < dk_dim; ++dk) {
                    const float sv = sr[dk] + kh_ptr[dk] * delta;
                    sr[dk] = sv;
                    o_sum += sv * qh[dk];
                }
                oh[dv] = o_sum;
            }

            // RMSNormGated: rms_norm(o_h) * silu(z_h).
            kernels::rms_norm(oh, oh, ssm_norm_w, static_cast<size_t>(dv_dim), norm_eps);
            for (int32_t dv = 0; dv < dv_dim; ++dv) {
                oh[dv] *= silu_f32(zh[dv]);
            }
        }
    });
}

} // namespace qwen35
} // namespace munch
