#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "affinity_pool.hpp"
#include "ggml_dequant.hpp"
#include "gguf_loader.hpp"
#include "neon_kernels.hpp"
#include "qwen35_ops.hpp"
#include "tokenizer.hpp"

namespace munch {

struct LayerWeights {
    bool is_linear = false;
    bool has_q_gate = false;
    int32_t cache_slot = 0; // Index into KV cache (full-attn) or SSM state (linear)

    const GgufTensor* attn_norm = nullptr;
    // Full-attention tensors
    const GgufTensor* attn_q = nullptr;
    const GgufTensor* attn_k = nullptr;
    const GgufTensor* attn_v = nullptr;
    const GgufTensor* attn_q_bias = nullptr;
    const GgufTensor* attn_k_bias = nullptr;
    const GgufTensor* attn_v_bias = nullptr;
    const GgufTensor* attn_q_norm = nullptr;
    const GgufTensor* attn_k_norm = nullptr;
    const GgufTensor* attn_output = nullptr;

    // Gated DeltaNet (linear-attention) tensors (qwen35 / qwen3next)
    const GgufTensor* attn_qkv = nullptr;
    const GgufTensor* attn_gate = nullptr;
    const GgufTensor* ssm_conv1d = nullptr;
    const GgufTensor* ssm_a = nullptr;
    const GgufTensor* ssm_dt_bias = nullptr;
    const GgufTensor* ssm_alpha = nullptr;
    const GgufTensor* ssm_beta = nullptr;
    const GgufTensor* ssm_norm = nullptr;
    const GgufTensor* ssm_out = nullptr;

    // Shared FFN tensors (ffn_norm falls back to post_attention_norm)
    const GgufTensor* ffn_norm = nullptr;
    const GgufTensor* ffn_gate = nullptr;
    const GgufTensor* ffn_up = nullptr;
    const GgufTensor* ffn_down = nullptr;
};

struct TransformerWeights {
    const GgufTensor* token_embd = nullptr;
    const GgufTensor* output_norm = nullptr;
    const GgufTensor* output = nullptr; // Falls back to token_embd when tied
    std::vector<LayerWeights> layers;
    qwen35::LinearConfig linear_cfg;
    int32_t n_kv_layers = 0;
    int32_t n_linear_layers = 0;

    bool bind(const GgufFile& file, std::string* err) {
        const auto& info = file.info();

        constexpr uint64_t kLargeModelThresholdBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL; // 4 GiB
        constexpr uint64_t kMinLargeModelRamBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;    // 8 GiB
        if (info.file_bytes >= kLargeModelThresholdBytes) {
            const uint64_t total_ram = qwen35::detect_total_ram_bytes();
            if (total_ram > 0 && total_ram <= kMinLargeModelRamBytes) {
                if (err) {
                    *err = "Model too large for this device's RAM (" +
                           qwen35::format_gb(info.file_bytes) + " GB model requires >8.0 GB RAM; detected " +
                           qwen35::format_gb(total_ram) + " GB). Use a smaller Q4_K_M model (0.8B-4B) "
                           "or run on a >8 GB RAM device.";
                }
                return false;
            }
        }

        const auto is_unsupported_non_qwen35_hybrid = [](const std::string& a) -> bool {
            return a == "qwen35moe" || a.find("mamba") != std::string::npos ||
                   a == "jamba" || a == "bamba" || a == "nemotron_h" ||
                   a == "falcon_h1" || a == "lfm2" || a == "granitehybrid" ||
                   a.find("rwkv") != std::string::npos;
        };

        if (is_unsupported_non_qwen35_hybrid(info.architecture)) {
            if (err) {
                *err = "Unsupported model architecture '" + info.architecture +
                       "'. Supported architectures: llama, qwen2, qwen3, qwen35, mistral, gemma, phi, and smollm.";
            }
            return false;
        }

        if (info.dim <= 0 || info.hidden_dim <= 0 || info.n_layers <= 0 ||
            info.n_heads <= 0 || info.n_kv_heads <= 0 || info.head_dim <= 0 ||
            info.vocab_size <= 0) {
            if (err) *err = "Unsupported or incomplete GGUF transformer hyperparameters (arch=" + info.architecture + ")";
            return false;
        }
        if (info.n_heads % info.n_kv_heads != 0) {
            if (err) *err = "Invalid GQA ratio (n_heads must be divisible by n_kv_heads)";
            return false;
        }

        if (file.find_tensor("blk.0.ffn_gate_exps.weight") != nullptr ||
            file.find_tensor("blk.0.ffn_gate_inp.weight") != nullptr) {
            if (err) {
                *err = "Unsupported model architecture '" + info.architecture +
                       "': Mixture-of-Experts (MoE) layers are not yet supported by the built-in executor. "
                       "Supported dense/hybrid architectures: llama, qwen2, qwen3, qwen35, mistral, gemma, phi, and smollm.";
            }
            return false;
        }

        token_embd = file.find_tensor("token_embd.weight");
        output_norm = file.find_tensor("output_norm.weight");
        output = file.find_tensor("output.weight");
        if (!output) output = token_embd;

        auto check_tensor = [&](const GgufTensor* t, const std::string& label, bool is_matrix = false) -> bool {
            if (!t) {
                if (err) *err = "Missing required GGUF tensor: " + label + " (arch=" + info.architecture + ")";
                return false;
            }
            if (!kernels::is_type_supported(t->type)) {
                if (err) *err = "Unsupported tensor quantization " + std::string(ggml_type_name(t->type)) +
                                " in " + t->name;
                return false;
            }
            if (is_matrix && t->row_bytes() == 0) {
                if (err) *err = "Incompatible tensor shape/alignment in " + t->name +
                                " (type=" + std::string(ggml_type_name(t->type)) + ")";
                return false;
            }
            return true;
        };

        if (!check_tensor(token_embd, "token_embd.weight", true)) return false;
        if (!check_tensor(output_norm, "output_norm.weight", false)) return false;
        if (!check_tensor(output, "output.weight", true)) return false;

        const int64_t q_dim = static_cast<int64_t>(info.n_heads) * static_cast<int64_t>(info.head_dim);
        const int64_t kv_dim = static_cast<int64_t>(info.n_kv_heads) * static_cast<int64_t>(info.head_dim);

        layers.assign(static_cast<size_t>(info.n_layers), LayerWeights{});
        linear_cfg = qwen35::LinearConfig{};
        n_kv_layers = 0;
        n_linear_layers = 0;

        for (int32_t l = 0; l < info.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerWeights& lw = layers[static_cast<size_t>(l)];
            lw.attn_norm = file.find_tensor(p + "attn_norm.weight");
            lw.ffn_norm  = file.find_tensor(p + "ffn_norm.weight");
            if (!lw.ffn_norm) lw.ffn_norm = file.find_tensor(p + "post_attention_norm.weight");
            lw.ffn_gate  = file.find_tensor(p + "ffn_gate.weight");
            lw.ffn_up    = file.find_tensor(p + "ffn_up.weight");
            lw.ffn_down  = file.find_tensor(p + "ffn_down.weight");

            if (!check_tensor(lw.attn_norm, p + "attn_norm.weight", false) ||
                !check_tensor(lw.ffn_norm, p + "ffn_norm.weight", false) ||
                !check_tensor(lw.ffn_gate, p + "ffn_gate.weight", true) ||
                !check_tensor(lw.ffn_up, p + "ffn_up.weight", true) ||
                !check_tensor(lw.ffn_down, p + "ffn_down.weight", true)) {
                return false;
            }

            const GgufTensor* conv_t = file.find_tensor(p + "ssm_conv1d.weight");
            const GgufTensor* qkv_t  = file.find_tensor(p + "attn_qkv.weight");
            if (conv_t != nullptr && qkv_t != nullptr) {
                lw.is_linear   = true;
                lw.cache_slot  = n_linear_layers++;
                lw.attn_qkv    = qkv_t;
                lw.attn_gate   = file.find_tensor(p + "attn_gate.weight");
                lw.ssm_conv1d  = conv_t;
                lw.ssm_a       = file.find_tensor(p + "ssm_a");
                lw.ssm_dt_bias = file.find_tensor(p + "ssm_dt.bias");
                if (!lw.ssm_dt_bias) lw.ssm_dt_bias = file.find_tensor(p + "ssm_dt");
                lw.ssm_alpha   = file.find_tensor(p + "ssm_alpha.weight");
                lw.ssm_beta    = file.find_tensor(p + "ssm_beta.weight");
                lw.ssm_norm    = file.find_tensor(p + "ssm_norm.weight");
                lw.ssm_out     = file.find_tensor(p + "ssm_out.weight");

                if (!check_tensor(lw.attn_qkv, p + "attn_qkv.weight", true) ||
                    !check_tensor(lw.attn_gate, p + "attn_gate.weight", true) ||
                    !check_tensor(lw.ssm_conv1d, p + "ssm_conv1d.weight", true) ||
                    !check_tensor(lw.ssm_a, p + "ssm_a", false) ||
                    !check_tensor(lw.ssm_dt_bias, p + "ssm_dt.bias", false) ||
                    !check_tensor(lw.ssm_alpha, p + "ssm_alpha.weight", true) ||
                    !check_tensor(lw.ssm_beta, p + "ssm_beta.weight", true) ||
                    !check_tensor(lw.ssm_norm, p + "ssm_norm.weight", false) ||
                    !check_tensor(lw.ssm_out, p + "ssm_out.weight", true)) {
                    return false;
                }

                if (!linear_cfg.active) {
                    const int32_t ck = (info.ssm_conv_kernel > 0)
                                       ? info.ssm_conv_kernel
                                       : static_cast<int32_t>(lw.ssm_conv1d->ne(0));
                    const int32_t nv = (info.ssm_time_step_rank > 0)
                                       ? info.ssm_time_step_rank
                                       : static_cast<int32_t>(lw.ssm_a->ne(0));
                    const int32_t nk = (info.ssm_group_count > 0) ? info.ssm_group_count : nv;
                    const int32_t dkh = (info.ssm_state_size > 0)
                                        ? info.ssm_state_size
                                        : static_cast<int32_t>(lw.ssm_norm->ne(0));
                    const int32_t inner = (info.ssm_inner_size > 0)
                                          ? info.ssm_inner_size
                                          : static_cast<int32_t>(lw.attn_gate->ne(1));
                    if (nv <= 0 || nk <= 0 || nv % nk != 0 || dkh <= 0 || inner <= 0 ||
                        inner % nv != 0 || ck < 1) {
                        if (err) *err = "Invalid Qwen3.5 Gated DeltaNet metadata/shapes in " + p;
                        return false;
                    }
                    linear_cfg.active = true;
                    linear_cfg.conv_kernel = ck;
                    linear_cfg.n_k_heads = nk;
                    linear_cfg.n_v_heads = nv;
                    linear_cfg.head_k_dim = dkh;
                    linear_cfg.head_v_dim = inner / nv;
                    linear_cfg.key_dim = nk * dkh;
                    linear_cfg.inner_size = inner;
                    linear_cfg.conv_dim = 2 * linear_cfg.key_dim + inner;
                }

                if (lw.attn_qkv->ne(0) != info.dim ||
                    lw.attn_qkv->ne(1) != linear_cfg.conv_dim ||
                    lw.ssm_conv1d->ne(0) != linear_cfg.conv_kernel ||
                    lw.ssm_conv1d->ne(1) != linear_cfg.conv_dim ||
                    lw.attn_gate->ne(0) != info.dim ||
                    lw.attn_gate->ne(1) != linear_cfg.inner_size ||
                    lw.ssm_alpha->ne(0) != info.dim ||
                    lw.ssm_alpha->ne(1) != linear_cfg.n_v_heads ||
                    lw.ssm_beta->ne(0) != info.dim ||
                    lw.ssm_beta->ne(1) != linear_cfg.n_v_heads ||
                    lw.ssm_a->ne(0) != linear_cfg.n_v_heads ||
                    lw.ssm_dt_bias->ne(0) != linear_cfg.n_v_heads ||
                    lw.ssm_norm->ne(0) != linear_cfg.head_v_dim ||
                    lw.ssm_out->ne(0) != linear_cfg.inner_size ||
                    lw.ssm_out->ne(1) != info.dim) {
                    if (err) {
                        *err = "Unexpected Qwen3.5 tensor shape in " + p +
                               " (conv_dim=" + std::to_string(linear_cfg.conv_dim) +
                               ", qkv_rows=" + std::to_string(lw.attn_qkv->ne(1)) +
                               ", conv_k=" + std::to_string(lw.ssm_conv1d->ne(0)) + ")";
                    }
                    return false;
                }
            } else {
                lw.is_linear   = false;
                lw.cache_slot  = n_kv_layers++;
                lw.attn_q      = file.find_tensor(p + "attn_q.weight");
                lw.attn_k      = file.find_tensor(p + "attn_k.weight");
                lw.attn_v      = file.find_tensor(p + "attn_v.weight");
                lw.attn_q_bias = file.find_tensor(p + "attn_q.bias");
                lw.attn_k_bias = file.find_tensor(p + "attn_k.bias");
                lw.attn_v_bias = file.find_tensor(p + "attn_v.bias");
                lw.attn_q_norm = file.find_tensor(p + "attn_q_norm.weight");
                lw.attn_k_norm = file.find_tensor(p + "attn_k_norm.weight");
                lw.attn_output = file.find_tensor(p + "attn_output.weight");

                if (!check_tensor(lw.attn_q, p + "attn_q.weight", true) ||
                    !check_tensor(lw.attn_k, p + "attn_k.weight", true) ||
                    !check_tensor(lw.attn_v, p + "attn_v.weight", true) ||
                    !check_tensor(lw.attn_output, p + "attn_output.weight", true)) {
                    return false;
                }

                if (lw.attn_q->ne(1) == 2 * q_dim) {
                    lw.has_q_gate = true;
                } else if (lw.attn_q->ne(1) != q_dim) {
                    if (err) {
                        *err = "Unsupported attn_q shape in " + p +
                               " (rows=" + std::to_string(lw.attn_q->ne(1)) +
                               ", expected " + std::to_string(q_dim) +
                               " or " + std::to_string(2 * q_dim) + ")";
                    }
                    return false;
                }
                if (lw.attn_k->ne(1) != kv_dim || lw.attn_v->ne(1) != kv_dim) {
                    if (err) *err = "Unsupported attn_k/attn_v shape in " + p;
                    return false;
                }
            }
        }
        return true;
    }
};

struct LoadedModel {
    GgufFile file;
    GgufTokenizer tokenizer;
    TransformerWeights weights;
    std::string requested_backend = "aarch64";
    std::string effective_backend = "aarch64";
    std::string active_kernel = "scalar";
    int64_t load_ns = 0;
    std::vector<float> output_norm_f32;
    std::vector<std::vector<float>> attn_norm_f32;
    std::vector<std::vector<float>> ffn_norm_f32;
    std::vector<std::vector<float>> q_norm_f32;
    std::vector<std::vector<float>> k_norm_f32;
    std::vector<std::vector<float>> q_bias_f32;
    std::vector<std::vector<float>> k_bias_f32;
    std::vector<std::vector<float>> v_bias_f32;
    std::vector<std::vector<float>> ssm_conv_w_f32;
    std::vector<std::vector<float>> ssm_a_f32;
    std::vector<std::vector<float>> ssm_dt_bias_f32;
    std::vector<std::vector<float>> ssm_norm_f32;
    std::vector<float> inv_freq;

    bool load(const std::string& path, const std::string& backend, std::string* err) {
        requested_backend = backend.empty() ? "aarch64" : backend;
        if (kernels::has_neon_dotprod()) {
            effective_backend = "aarch64-neon-dotprod";
        } else if (kernels::has_asimd()) {
            effective_backend = "aarch64-asimd";
        } else {
            effective_backend = "aarch64";
        }
        if (!file.open(path, err)) return false;
        if (!tokenizer.init(file, err)) return false;
        if (!weights.bind(file, err)) return false;

        if (!weights.layers.empty() && weights.layers[0].ffn_gate) {
            active_kernel = kernels::active_kernel_label(weights.layers[0].ffn_gate->type);
        }

        auto to_f32 = [](const GgufTensor* t, std::vector<float>& dst) {
            if (!t) return;
            const size_t n = static_cast<size_t>(t->ne(0));
            dst.resize(n);
            kernels::dequantize_row(t->type, t->data, dst.data(), n);
        };
        auto mat_to_f32 = [](const GgufTensor* t, std::vector<float>& dst) {
            if (!t) return;
            const size_t cols = static_cast<size_t>(t->ne(0));
            const size_t rows = static_cast<size_t>(t->ne(1));
            dst.resize(cols * rows);
            for (size_t r = 0; r < rows; ++r) {
                kernels::dequantize_row(t->type, t->row_ptr(r), dst.data() + r * cols, cols);
            }
        };

        to_f32(weights.output_norm, output_norm_f32);
        const size_t nl = static_cast<size_t>(file.info().n_layers);
        attn_norm_f32.resize(nl);
        ffn_norm_f32.resize(nl);
        q_norm_f32.resize(nl);
        k_norm_f32.resize(nl);
        q_bias_f32.resize(nl);
        k_bias_f32.resize(nl);
        v_bias_f32.resize(nl);
        ssm_conv_w_f32.resize(nl);
        ssm_a_f32.resize(nl);
        ssm_dt_bias_f32.resize(nl);
        ssm_norm_f32.resize(nl);
        for (size_t l = 0; l < nl; ++l) {
            const auto& lw = weights.layers[l];
            to_f32(lw.attn_norm, attn_norm_f32[l]);
            to_f32(lw.ffn_norm, ffn_norm_f32[l]);
            if (lw.is_linear) {
                mat_to_f32(lw.ssm_conv1d, ssm_conv_w_f32[l]);
                to_f32(lw.ssm_a, ssm_a_f32[l]);
                to_f32(lw.ssm_dt_bias, ssm_dt_bias_f32[l]);
                to_f32(lw.ssm_norm, ssm_norm_f32[l]);
            } else {
                to_f32(lw.attn_q_norm, q_norm_f32[l]);
                to_f32(lw.attn_k_norm, k_norm_f32[l]);
                to_f32(lw.attn_q_bias, q_bias_f32[l]);
                to_f32(lw.attn_k_bias, k_bias_f32[l]);
                to_f32(lw.attn_v_bias, v_bias_f32[l]);
            }
        }

        const int32_t rdim = std::max(2, file.info().rope_dim);
        const size_t half = static_cast<size_t>(rdim / 2);
        inv_freq.resize(half);
        const float base = file.info().rope_freq_base > 0.0f ? file.info().rope_freq_base : 10000.0f;
        for (size_t i = 0; i < half; ++i) {
            inv_freq[i] = 1.0f / std::pow(base, static_cast<float>(2 * i) / static_cast<float>(rdim));
        }
        return true;
    }
};

struct XorShift64 {
    uint64_t state;
    explicit XorShift64(uint64_t seed) : state(seed == 0 ? 0x9E3779B97F4A7C15ULL : seed) {}
    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }
    float next_f32() {
        return static_cast<float>((next_u64() >> 40) & 0xFFFFFFu) / static_cast<float>(1u << 24);
    }
};

class InferenceSession {
public:
    bool init(const LoadedModel* model, int32_t ctx_len, int32_t workers, const std::string& backend,
              std::string* err) {
        model_ = model;
        if (!model_) {
            if (err) *err = "Null model";
            return false;
        }
        const auto& info = model_->file.info();
        context_len_ = std::max(16, std::min(ctx_len, info.max_seq_len));
        workers_ = std::max(1, std::min(workers, 16));
        backend_ = backend.empty() ? model_->requested_backend : backend;

        const size_t dim = static_cast<size_t>(info.dim);
        const size_t hdim = static_cast<size_t>(info.hidden_dim);
        const size_t q_dim = static_cast<size_t>(info.n_heads) * static_cast<size_t>(info.head_dim);
        const size_t kv_dim = static_cast<size_t>(info.n_kv_heads) * static_cast<size_t>(info.head_dim);
        const size_t n_kv_layers = static_cast<size_t>(model_->weights.n_kv_layers);
        const size_t n_lin_layers = static_cast<size_t>(model_->weights.n_linear_layers);
        const auto& lin_cfg = model_->weights.linear_cfg;
        const size_t vocab = static_cast<size_t>(info.vocab_size);

        // FP16 KV cache allocated only for full-attention layers (saves 75% on Qwen3.5).
        const size_t kv_elems = n_kv_layers * static_cast<size_t>(context_len_) * kv_dim;
        k_cache_.assign(kv_elems, 0);
        v_cache_.assign(kv_elems, 0);

        // Recurrent + causal conv1d state for Gated DeltaNet layers.
        const size_t conv_state_elems = n_lin_layers * lin_cfg.conv_state_elems();
        const size_t rec_state_elems = n_lin_layers * lin_cfg.recurrent_state_elems();
        conv_states_.assign(conv_state_elems, 0.0f);
        recurrent_states_.assign(rec_state_elems, 0.0f);

        any_q_gate_ = false;
        for (const auto& lw : model_->weights.layers) {
            if (lw.has_q_gate) { any_q_gate_ = true; break; }
        }

        x_.assign(dim, 0.0f);
        xb_.assign(dim, 0.0f);
        xb2_.assign(dim, 0.0f);
        q_.assign(q_dim, 0.0f);
        q_gate_.assign(any_q_gate_ ? (2 * q_dim) : 0, 0.0f);
        attn_out_gate_.assign(any_q_gate_ ? q_dim : 0, 0.0f);
        k_.assign(kv_dim, 0.0f);
        v_.assign(kv_dim, 0.0f);
        worker_att_.assign(static_cast<size_t>(workers_) * static_cast<size_t>(context_len_), 0.0f);
        att_out_.assign(q_dim, 0.0f);
        hb_.assign(hdim, 0.0f);
        hb2_.assign(hdim, 0.0f);
        logits_.assign(vocab, 0.0f);

        if (lin_cfg.active) {
            ssm_qkv_.assign(static_cast<size_t>(lin_cfg.conv_dim), 0.0f);
            ssm_z_.assign(static_cast<size_t>(lin_cfg.inner_size), 0.0f);
            ssm_alpha_.assign(static_cast<size_t>(lin_cfg.n_v_heads), 0.0f);
            ssm_beta_.assign(static_cast<size_t>(lin_cfg.n_v_heads), 0.0f);
            ssm_out_.assign(static_cast<size_t>(lin_cfg.inner_size), 0.0f);
        } else {
            ssm_qkv_.clear();
            ssm_z_.clear();
            ssm_alpha_.clear();
            ssm_beta_.clear();
            ssm_out_.clear();
        }

        const size_t max_cols = std::max({dim, q_dim, hdim,
                                          static_cast<size_t>(lin_cfg.inner_size)});
        q8_stride_ = (max_cols + 31) / 32;
        q8k_stride_ = (max_cols + 255) / 256;
        x_q8_.resize(q8_stride_);
        x_q8k_.resize(q8k_stride_);
        clear_batch_buffers();

        kv_cache_bytes_ = static_cast<uint64_t>(kv_elems * 2 * sizeof(uint16_t));
        scratch_bytes_ = static_cast<uint64_t>(
            (x_.size() + xb_.size() + xb2_.size() + q_.size() + q_gate_.size() +
             attn_out_gate_.size() + k_.size() + v_.size() + worker_att_.size() +
             att_out_.size() + hb_.size() + hb2_.size() + logits_.size() +
             conv_states_.size() + recurrent_states_.size() + ssm_qkv_.size() +
             ssm_z_.size() + ssm_alpha_.size() + ssm_beta_.size() + ssm_out_.size()) * sizeof(float) +
            x_q8_.size() * sizeof(kernels::BlockQ8_0) +
            x_q8k_.size() * sizeof(kernels::BlockQ8_K));

        position_ = 0;
        turns_seen_ = 0;
        last_token_was_eos_ = false;
        cancel_requested_.store(false, std::memory_order_release);
        return true;
    }

    void reset() {
        position_ = 0;
        turns_seen_ = 0;
        last_token_was_eos_ = false;
        if (!conv_states_.empty()) {
            std::fill(conv_states_.begin(), conv_states_.end(), 0.0f);
        }
        if (!recurrent_states_.empty()) {
            std::fill(recurrent_states_.begin(), recurrent_states_.end(), 0.0f);
        }
        cancel_requested_.store(false, std::memory_order_release);
    }

    void request_cancel() { cancel_requested_.store(true, std::memory_order_release); }
    void clear_cancel() { cancel_requested_.store(false, std::memory_order_release); }
    bool is_cancelled() const { return cancel_requested_.load(std::memory_order_acquire); }

    int32_t context_len() const { return context_len_; }
    int32_t workers() const { return workers_; }
    int32_t position() const { return position_; }
    void set_position(int32_t p) { position_ = std::max(0, std::min(p, context_len_)); }
    uint64_t kv_cache_bytes() const { return kv_cache_bytes_; }
    uint64_t scratch_bytes() const { return scratch_bytes_; }
    const std::string& backend() const { return backend_; }
    std::atomic<uint64_t>& cpu_ops() { return cpu_ops_; }

    std::string format_prompt(const std::string& user_text, bool thinking_enabled) const {
        const auto& kind = model_->file.info().chat_template_kind;
        if (kind == "chatml") {
            std::string s;
            if (turns_seen_ > 0 && !last_token_was_eos_) {
                s += "<|im_end|>\n";
            } else if (turns_seen_ > 0) {
                s += "\n";
            }
            s += "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
            if (!thinking_enabled && model_->file.info().qwen35) {
                s += "<think>\n\n</think>\n\n";
            }
            return s;
        }
        if (kind == "llama3") {
            std::string s;
            if (turns_seen_ > 0 && !last_token_was_eos_) {
                s += "<|eot_id|>";
            }
            s += "<|start_header_id|>user<|end_header_id|>\n\n" + user_text +
                 "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
            return s;
        }
        if (kind == "mistral") {
            return "[INST] " + user_text + " [/INST]";
        }
        if (kind == "gemma") {
            std::string s;
            if (turns_seen_ > 0) s += "<end_of_turn>\n";
            s += "<start_of_turn>user\n" + user_text + "<end_of_turn>\n<start_of_turn>model\n";
            return s;
        }
        return user_text;
    }

    void note_turn_finished(bool hit_eos) {
        ++turns_seen_;
        last_token_was_eos_ = hit_eos;
    }

    bool forward(int32_t token, int32_t pos, bool compute_logits, AffinityPool& pool) {
        const auto& info = model_->file.info();
        const int32_t dim = info.dim;
        const int32_t hdim = info.hidden_dim;
        const int32_t n_heads = info.n_heads;
        const int32_t n_kv_heads = info.n_kv_heads;
        const int32_t head_dim = info.head_dim;
        const int32_t kv_dim = n_kv_heads * head_dim;
        const int32_t q_dim = n_heads * head_dim;
        const int32_t kv_mul = n_heads / n_kv_heads;
        const float eps = info.rms_norm_eps;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int32_t rdim = std::min(info.rope_dim, head_dim);
        const int32_t rope_half = rdim / 2;
        const bool use_dp = kernels::has_neon_dotprod();

        if (token < 0 || token >= info.vocab_size || pos < 0 || pos >= context_len_) {
            return false;
        }

        // 1. Embedding lookup
        const auto* emb = model_->weights.token_embd;
        kernels::dequantize_row(emb->type, emb->row_ptr(static_cast<size_t>(token)),
                                x_.data(), static_cast<size_t>(dim));
        cpu_ops_.fetch_add(1, std::memory_order_relaxed);

        // 2. Transformer blocks
        for (int32_t l = 0; l < info.n_layers; ++l) {
            const auto& lw = model_->weights.layers[static_cast<size_t>(l)];
            const size_t ls = static_cast<size_t>(l);

            // Attention RMSNorm (ASIMD vectorized)
            kernels::rms_norm(xb_.data(), x_.data(), model_->attn_norm_f32[ls].data(),
                              static_cast<size_t>(dim), eps);

            if (lw.is_linear) {
                const auto& lc = model_->weights.linear_cfg;
                const int32_t conv_dim = lc.conv_dim;
                const int32_t inner = lc.inner_size;
                const int32_t nv = lc.n_v_heads;
                const int32_t nk = lc.n_k_heads;
                const int32_t key_dim = lc.key_dim;

                if (use_dp) {
                    const bool need_q8 = kernels::type_uses_q8(lw.attn_qkv->type) ||
                                         kernels::type_uses_q8(lw.attn_gate->type) ||
                                         kernels::type_uses_q8(lw.ssm_alpha->type) ||
                                         kernels::type_uses_q8(lw.ssm_beta->type);
                    const bool need_q8k = kernels::type_uses_q8_k(lw.attn_qkv->type) ||
                                          kernels::type_uses_q8_k(lw.attn_gate->type) ||
                                          kernels::type_uses_q8_k(lw.ssm_alpha->type) ||
                                          kernels::type_uses_q8_k(lw.ssm_beta->type);
                    if (need_q8) kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
                    if (need_q8k) kernels::quantize_row_q8_K(xb_.data(), x_q8k_.data(), static_cast<size_t>(dim));
                }

                // Fused attn_qkv + attn_gate + ssm_alpha + ssm_beta (1 barrier instead of 4!)
                const int32_t z_base = conv_dim;
                const int32_t a_base = z_base + inner;
                const int32_t b_base = a_base + nv;
                const int32_t total_lin = b_base + nv;
                pool.parallel_for(total_lin, [&](int s, int e, int) {
                    if (s < conv_dim) {
                        kernels::dot_row_range(lw.attn_qkv->type, lw.attn_qkv->data, lw.attn_qkv->row_bytes(),
                                               ssm_qkv_.data(), s, std::min(e, conv_dim),
                                               xb_.data(), x_q8_.data(), x_q8k_.data(), static_cast<size_t>(dim));
                    }
                    const int z_lo = std::max(s, z_base) - z_base;
                    const int z_hi = std::min(e, a_base) - z_base;
                    if (z_lo < z_hi) {
                        kernels::dot_row_range(lw.attn_gate->type, lw.attn_gate->data, lw.attn_gate->row_bytes(),
                                               ssm_z_.data(), z_lo, z_hi,
                                               xb_.data(), x_q8_.data(), x_q8k_.data(), static_cast<size_t>(dim));
                    }
                    const int a_lo = std::max(s, a_base) - a_base;
                    const int a_hi = std::min(e, b_base) - a_base;
                    if (a_lo < a_hi) {
                        kernels::dot_row_range(lw.ssm_alpha->type, lw.ssm_alpha->data, lw.ssm_alpha->row_bytes(),
                                               ssm_alpha_.data(), a_lo, a_hi,
                                               xb_.data(), x_q8_.data(), x_q8k_.data(), static_cast<size_t>(dim));
                    }
                    const int b_lo = std::max(s, b_base) - b_base;
                    const int b_hi = e - b_base;
                    if (b_lo < b_hi) {
                        kernels::dot_row_range(lw.ssm_beta->type, lw.ssm_beta->data, lw.ssm_beta->row_bytes(),
                                               ssm_beta_.data(), b_lo, b_hi,
                                               xb_.data(), x_q8_.data(), x_q8k_.data(), static_cast<size_t>(dim));
                    }
                });
                cpu_ops_.fetch_add(4, std::memory_order_relaxed);

                float* conv_st = conv_states_.data() + static_cast<size_t>(lw.cache_slot) * lc.conv_state_elems();
                float* rec_st  = recurrent_states_.data() + static_cast<size_t>(lw.cache_slot) * lc.recurrent_state_elems();

                qwen35::conv1d_silu_step(ssm_qkv_.data(), conv_st, model_->ssm_conv_w_f32[ls].data(),
                                         conv_dim, lc.conv_kernel);

                float* q_lin = ssm_qkv_.data();
                float* k_lin = ssm_qkv_.data() + key_dim;
                const float* v_lin = ssm_qkv_.data() + 2 * key_dim;

                const float q_scale = 1.0f / std::sqrt(static_cast<float>(lc.head_k_dim));
                qwen35::l2_norm_heads(q_lin, nk, lc.head_k_dim, q_scale, 1e-6f);
                qwen35::l2_norm_heads(k_lin, nk, lc.head_k_dim, 1.0f, 1e-6f);

                qwen35::gated_delta_net_step(
                    ssm_out_.data(), rec_st,
                    q_lin, k_lin, v_lin, ssm_z_.data(),
                    ssm_alpha_.data(), ssm_beta_.data(),
                    model_->ssm_a_f32[ls].data(),
                    model_->ssm_dt_bias_f32[ls].data(),
                    model_->ssm_norm_f32[ls].data(),
                    lc, eps, pool);

                if (use_dp) {
                    if (kernels::type_uses_q8(lw.ssm_out->type)) {
                        kernels::quantize_row_q8_0(ssm_out_.data(), x_q8_.data(), static_cast<size_t>(inner));
                    } else if (kernels::type_uses_q8_k(lw.ssm_out->type)) {
                        kernels::quantize_row_q8_K(ssm_out_.data(), x_q8k_.data(), static_cast<size_t>(inner));
                    }
                }
                matmul(xb2_.data(), *lw.ssm_out, ssm_out_.data(), static_cast<size_t>(inner),
                       static_cast<size_t>(dim), pool);
                kernels::vec_add_inplace(x_.data(), xb2_.data(), static_cast<size_t>(dim));
            } else {
                // Full-attention layer (standard or Qwen3.5 gated Q)
                const int32_t q_proj_dim = lw.has_q_gate ? (2 * q_dim) : q_dim;
                float* q_dst = lw.has_q_gate ? q_gate_.data() : q_.data();

                if (use_dp) {
                    const bool need_q8 = kernels::type_uses_q8(lw.attn_q->type) ||
                                         kernels::type_uses_q8(lw.attn_k->type) ||
                                         kernels::type_uses_q8(lw.attn_v->type);
                    const bool need_q8k = kernels::type_uses_q8_k(lw.attn_q->type) ||
                                          kernels::type_uses_q8_k(lw.attn_k->type) ||
                                          kernels::type_uses_q8_k(lw.attn_v->type);
                    if (need_q8) kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
                    if (need_q8k) kernels::quantize_row_q8_K(xb_.data(), x_q8k_.data(), static_cast<size_t>(dim));
                }

                // Fused Q(+gate) + K + V projection (1 barrier instead of 3!)
                const int32_t total_qkv = q_proj_dim + kv_dim + kv_dim;
                pool.parallel_for(total_qkv, [&](int s, int e, int) {
                    if (s < q_proj_dim) {
                        const int qe = std::min(e, q_proj_dim);
                        kernels::dot_row_range(lw.attn_q->type, lw.attn_q->data, lw.attn_q->row_bytes(),
                                               q_dst, s, qe, xb_.data(), x_q8_.data(), x_q8k_.data(),
                                               static_cast<size_t>(dim));
                    }
                    const int k_lo = std::max(s, q_proj_dim) - q_proj_dim;
                    const int k_hi = std::min(e, q_proj_dim + kv_dim) - q_proj_dim;
                    if (k_lo < k_hi) {
                        kernels::dot_row_range(lw.attn_k->type, lw.attn_k->data, lw.attn_k->row_bytes(),
                                               k_.data(), k_lo, k_hi, xb_.data(), x_q8_.data(), x_q8k_.data(),
                                               static_cast<size_t>(dim));
                    }
                    const int v_base = q_proj_dim + kv_dim;
                    const int v_lo = std::max(s, v_base) - v_base;
                    const int v_hi = e - v_base;
                    if (v_lo < v_hi) {
                        kernels::dot_row_range(lw.attn_v->type, lw.attn_v->data, lw.attn_v->row_bytes(),
                                               v_.data(), v_lo, v_hi, xb_.data(), x_q8_.data(), x_q8k_.data(),
                                               static_cast<size_t>(dim));
                    }
                });
                cpu_ops_.fetch_add(3, std::memory_order_relaxed);

                if (lw.has_q_gate) {
                    // Split interleaved per-head [q_h, gate_h] from q_gate_ into q_ and attn_out_gate_.
                    const size_t hd = static_cast<size_t>(head_dim);
                    for (int32_t h = 0; h < n_heads; ++h) {
                        const float* src = q_gate_.data() + static_cast<size_t>(h) * (2 * hd);
                        std::memcpy(q_.data() + static_cast<size_t>(h) * hd, src, hd * sizeof(float));
                        std::memcpy(attn_out_gate_.data() + static_cast<size_t>(h) * hd, src + hd, hd * sizeof(float));
                    }
                }

                // Optional biases (ASIMD vectorized)
                if (!model_->q_bias_f32[ls].empty()) {
                    kernels::vec_add_inplace(q_.data(), model_->q_bias_f32[ls].data(), static_cast<size_t>(q_dim));
                }
                if (!model_->k_bias_f32[ls].empty()) {
                    kernels::vec_add_inplace(k_.data(), model_->k_bias_f32[ls].data(), static_cast<size_t>(kv_dim));
                }
                if (!model_->v_bias_f32[ls].empty()) {
                    kernels::vec_add_inplace(v_.data(), model_->v_bias_f32[ls].data(), static_cast<size_t>(kv_dim));
                }

                // Optional Q/K RMSNorm (Qwen3 / Qwen3.5 / Gemma3)
                if (!model_->q_norm_f32[ls].empty() &&
                    model_->q_norm_f32[ls].size() == static_cast<size_t>(head_dim)) {
                    for (int32_t h = 0; h < n_heads; ++h) {
                        float* qh = q_.data() + h * head_dim;
                        kernels::rms_norm(qh, qh, model_->q_norm_f32[ls].data(),
                                          static_cast<size_t>(head_dim), eps);
                    }
                }
                if (!model_->k_norm_f32[ls].empty() &&
                    model_->k_norm_f32[ls].size() == static_cast<size_t>(head_dim)) {
                    for (int32_t h = 0; h < n_kv_heads; ++h) {
                        float* kh = k_.data() + h * head_dim;
                        kernels::rms_norm(kh, kh, model_->k_norm_f32[ls].data(),
                                          static_cast<size_t>(head_dim), eps);
                    }
                }

                // RoPE (supports partial NeoX RoPE when info.rope_dim < head_dim)
                apply_rope_heads(q_.data(), n_heads, head_dim, rope_half, pos, info.neox_rope);
                apply_rope_heads(k_.data(), n_kv_heads, head_dim, rope_half, pos, info.neox_rope);

                // Store K, V into compressed FP16 KV cache indexed by cache_slot
                const size_t layer_base = static_cast<size_t>(lw.cache_slot) *
                                          static_cast<size_t>(context_len_) * static_cast<size_t>(kv_dim);
                const size_t kv_off = layer_base + static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
                kernels::store_fp16_row(k_cache_.data() + kv_off, k_.data(), static_cast<size_t>(kv_dim));
                kernels::store_fp16_row(v_cache_.data() + kv_off, v_.data(), static_cast<size_t>(kv_dim));

                // Multi-head attention (GQA-aware, preallocated scratch, ASIMD FP16)
                const int32_t seq_len = pos + 1;
                pool.parallel_for(n_heads, [&](int h_start, int h_end, int tid) {
                    const size_t safe_tid = (tid >= 0 && tid < workers_) ? static_cast<size_t>(tid) : 0;
                    float* local_att = worker_att_.data() + safe_tid * static_cast<size_t>(context_len_);
                    for (int32_t h = h_start; h < h_end; ++h) {
                        const float* qh = q_.data() + h * head_dim;
                        const int32_t kv_h = h / kv_mul;
                        const size_t kv_h_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

                        float max_s = -std::numeric_limits<float>::infinity();
                        for (int32_t t = 0; t < seq_len; ++t) {
                            const uint16_t* kh = k_cache_.data() + layer_base +
                                                 static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h_off;
                            const float s = kernels::dot_f32_f16_head(qh, kh, static_cast<size_t>(head_dim)) * attn_scale;
                            local_att[t] = s;
                            if (s > max_s) max_s = s;
                        }

                        float sum_e = 0.0f;
                        for (int32_t t = 0; t < seq_len; ++t) {
                            const float e = std::exp(local_att[t] - max_s);
                            local_att[t] = e;
                            sum_e += e;
                        }
                        const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

                        float* oh = att_out_.data() + h * head_dim;
                        std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
                        for (int32_t t = 0; t < seq_len; ++t) {
                            const float a = local_att[t] * inv_sum;
                            const uint16_t* vh = v_cache_.data() + layer_base +
                                                 static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h_off;
                            kernels::axpy_f16_to_f32_head(oh, vh, a, static_cast<size_t>(head_dim));
                        }
                    }
                });

                if (lw.has_q_gate) {
                    qwen35::apply_sigmoid_gate_inplace(att_out_.data(), attn_out_gate_.data(),
                                                       static_cast<size_t>(q_dim));
                }

                // Output projection + residual (ASIMD vectorized)
                if (use_dp) {
                    if (kernels::type_uses_q8(lw.attn_output->type)) {
                        kernels::quantize_row_q8_0(att_out_.data(), x_q8_.data(), static_cast<size_t>(q_dim));
                    } else if (kernels::type_uses_q8_k(lw.attn_output->type)) {
                        kernels::quantize_row_q8_K(att_out_.data(), x_q8k_.data(), static_cast<size_t>(q_dim));
                    }
                }
                matmul(xb2_.data(), *lw.attn_output, att_out_.data(), static_cast<size_t>(q_dim),
                       static_cast<size_t>(dim), pool);
                kernels::vec_add_inplace(x_.data(), xb2_.data(), static_cast<size_t>(dim));
            }

            // FFN RMSNorm (ASIMD vectorized)
            kernels::rms_norm(xb_.data(), x_.data(), model_->ffn_norm_f32[ls].data(),
                              static_cast<size_t>(dim), eps);

            // Quantize activation once for Gate + Up projections.
            if (use_dp) {
                const bool need_q8 = kernels::type_uses_q8(lw.ffn_gate->type) ||
                                     kernels::type_uses_q8(lw.ffn_up->type);
                const bool need_q8k = kernels::type_uses_q8_k(lw.ffn_gate->type) ||
                                      kernels::type_uses_q8_k(lw.ffn_up->type);
                if (need_q8) kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
                if (need_q8k) kernels::quantize_row_q8_K(xb_.data(), x_q8k_.data(), static_cast<size_t>(dim));
            }

            // Fused Gate + Up projection (1 barrier instead of 2!)
            const int32_t total_gu = hdim + hdim;
            pool.parallel_for(total_gu, [&](int s, int e, int) {
                if (s < hdim) {
                    const int ge = std::min(e, hdim);
                    kernels::dot_row_range(lw.ffn_gate->type, lw.ffn_gate->data, lw.ffn_gate->row_bytes(),
                                           hb_.data(), s, ge, xb_.data(), x_q8_.data(), x_q8k_.data(),
                                           static_cast<size_t>(dim));
                }
                const int u_lo = std::max(s, hdim) - hdim;
                const int u_hi = e - hdim;
                if (u_lo < u_hi) {
                    kernels::dot_row_range(lw.ffn_up->type, lw.ffn_up->data, lw.ffn_up->row_bytes(),
                                           hb2_.data(), u_lo, u_hi, xb_.data(), x_q8_.data(), x_q8k_.data(),
                                           static_cast<size_t>(dim));
                }
            });
            cpu_ops_.fetch_add(2, std::memory_order_relaxed);

            // ASIMD SwiGLU activation
            kernels::silu_mul(hb_.data(), hb_.data(), hb2_.data(), static_cast<size_t>(hdim));

            // Down projection + residual
            if (use_dp) {
                if (kernels::type_uses_q8(lw.ffn_down->type)) {
                    kernels::quantize_row_q8_0(hb_.data(), x_q8_.data(), static_cast<size_t>(hdim));
                } else if (kernels::type_uses_q8_k(lw.ffn_down->type)) {
                    kernels::quantize_row_q8_K(hb_.data(), x_q8k_.data(), static_cast<size_t>(hdim));
                }
            }
            matmul(xb2_.data(), *lw.ffn_down, hb_.data(), static_cast<size_t>(hdim),
                   static_cast<size_t>(dim), pool);
            kernels::vec_add_inplace(x_.data(), xb2_.data(), static_cast<size_t>(dim));
        }

        position_ = pos + 1;
        if (!compute_logits) return true;

        // 3. Final RMSNorm + LM head
        kernels::rms_norm(xb_.data(), x_.data(), model_->output_norm_f32.data(),
                          static_cast<size_t>(dim), eps);
        const auto* lm = model_->weights.output;
        if (use_dp) {
            if (kernels::type_uses_q8(lm->type)) {
                kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
            } else if (kernels::type_uses_q8_k(lm->type)) {
                kernels::quantize_row_q8_K(xb_.data(), x_q8k_.data(), static_cast<size_t>(dim));
            }
        }
        matmul(logits_.data(), *lm, xb_.data(), static_cast<size_t>(dim),
               static_cast<size_t>(info.vocab_size), pool);
        return true;
    }

    // Batched prompt prefill: reads each weight matrix row ONCE per kMaxBatch (16) tokens.
    // Recurrent Gated DeltaNet state and causal attention remain strictly sequential per token.
    bool forward_batch(const int32_t* tokens, int32_t count, int32_t start_pos,
                       bool compute_last_logits, AffinityPool& pool) {
        if (count <= 0) return true;
        if (count == 1) return forward(tokens[0], start_pos, compute_last_logits, pool);

        const auto& info = model_->file.info();
        if (start_pos < 0 || start_pos + count > context_len_) {
            return false;
        }
        for (int32_t t = 0; t < count; ++t) {
            if (tokens[t] < 0 || tokens[t] >= info.vocab_size) return false;
        }

        constexpr int32_t kMaxBatch = 16;
        int32_t offset = 0;
        while (offset < count) {
            const int32_t b = std::min(kMaxBatch, count - offset);
            const bool is_last_chunk = (offset + b == count);
            if (!forward_batch_chunk(tokens + offset, b, start_pos + offset,
                                     compute_last_logits && is_last_chunk, pool)) {
                return false;
            }
            offset += b;
        }
        return true;
    }

    int32_t sample(float temperature, int32_t top_k, float top_p, XorShift64& rng) const {
        const int32_t n = static_cast<int32_t>(logits_.size());
        if (n <= 0) return 0;

        if (temperature <= 1e-5f || top_k == 1) {
            return kernels::argmax_f32(logits_.data(), n);
        }

        struct Cand { float val; int32_t id; };
        const int32_t k = (top_k > 0 && top_k < n) ? top_k : std::min(n, 256);
        std::vector<Cand> cands(static_cast<size_t>(n));
        const float inv_t = 1.0f / temperature;
        for (int32_t i = 0; i < n; ++i) {
            cands[static_cast<size_t>(i)] = {logits_[static_cast<size_t>(i)] * inv_t, i};
        }
        std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                          [](const Cand& a, const Cand& b) { return a.val > b.val; });

        const float max_v = cands[0].val;
        float sum = 0.0f;
        for (int32_t i = 0; i < k; ++i) {
            cands[static_cast<size_t>(i)].val = std::exp(cands[static_cast<size_t>(i)].val - max_v);
            sum += cands[static_cast<size_t>(i)].val;
        }
        if (sum <= 0.0f) return cands[0].id;

        int32_t active = k;
        if (top_p > 0.0f && top_p < 1.0f) {
            float cum = 0.0f, kept_sum = 0.0f;
            for (int32_t i = 0; i < k; ++i) {
                cum += cands[static_cast<size_t>(i)].val / sum;
                kept_sum += cands[static_cast<size_t>(i)].val;
                active = i + 1;
                if (cum >= top_p) break;
            }
            sum = kept_sum;
        }

        float r = rng.next_f32() * sum;
        for (int32_t i = 0; i < active; ++i) {
            r -= cands[static_cast<size_t>(i)].val;
            if (r <= 0.0f) return cands[static_cast<size_t>(i)].id;
        }
        return cands[static_cast<size_t>(active - 1)].id;
    }

private:
    void apply_rope_heads(float* vec, int32_t n_heads, int32_t head_dim, int32_t rope_half,
                          int32_t pos, bool neox) const {
        const auto& inv = model_->inv_freq;
        const int32_t pairs = std::min(rope_half, static_cast<int32_t>(inv.size()));
        for (int32_t i = 0; i < pairs; ++i) {
            const float angle = static_cast<float>(pos) * inv[static_cast<size_t>(i)];
            const float cs = std::cos(angle);
            const float sn = std::sin(angle);
            for (int32_t h = 0; h < n_heads; ++h) {
                float* p = vec + h * head_dim;
                if (neox) {
                    const float x0 = p[i];
                    const float x1 = p[i + rope_half];
                    p[i]             = x0 * cs - x1 * sn;
                    p[i + rope_half] = x0 * sn + x1 * cs;
                } else {
                    const float x0 = p[2 * i];
                    const float x1 = p[2 * i + 1];
                    p[2 * i]     = x0 * cs - x1 * sn;
                    p[2 * i + 1] = x0 * sn + x1 * cs;
                }
            }
        }
    }

    void matmul(float* out, const GgufTensor& w, const float* x, size_t cols, size_t rows,
                AffinityPool& pool) {
        const size_t rb = w.row_bytes();
        const uint8_t* base = w.data;
        const uint32_t type = w.type;
        const kernels::BlockQ8_0* xq = x_q8_.data();
        const kernels::BlockQ8_K* xqk = x_q8k_.data();
        pool.parallel_for(static_cast<int>(rows), [&](int r_start, int r_end, int) {
            kernels::dot_row_range(type, base, rb, out, r_start, r_end, x, xq, xqk, cols);
        });
        cpu_ops_.fetch_add(1, std::memory_order_relaxed);
    }

    void matmul_batch(float* out, size_t out_stride, const GgufTensor& w,
                      const float* x_batch, size_t cols, size_t rows,
                      int32_t n_tok, AffinityPool& pool) {
        const size_t rb = w.row_bytes();
        const uint8_t* base = w.data;
        const uint32_t type = w.type;
        const kernels::BlockQ8_0* xq = bx_q8_.data();
        const kernels::BlockQ8_K* xqk = bx_q8k_.data();
        const size_t q8s = q8_stride_;
        const size_t q8ks = q8k_stride_;
        pool.parallel_for(static_cast<int>(rows), [&](int r_start, int r_end, int) {
            kernels::dot_row_range_batch(type, base, rb, out, out_stride, r_start, r_end,
                                         x_batch, cols, xq, q8s, xqk, q8ks, n_tok);
        });
        cpu_ops_.fetch_add(static_cast<uint64_t>(n_tok), std::memory_order_relaxed);
    }

    void clear_batch_buffers() {
        batch_cap_ = 0;
        bx_.clear(); bxb_.clear(); bxb2_.clear();
        bq_.clear(); bq_gate_.clear(); b_out_gate_.clear();
        bk_.clear(); bv_.clear(); batt_out_.clear();
        bhb_.clear(); bhb2_.clear();
        b_qkv_.clear(); b_z_.clear(); b_alpha_.clear(); b_beta_.clear(); b_ssm_out_.clear();
        bx_q8_.clear(); bx_q8k_.clear();
    }

    void ensure_batch_buffers(int32_t needed) {
        if (batch_cap_ >= needed) return;
        const auto& info = model_->file.info();
        const size_t b = static_cast<size_t>(needed);
        const size_t dim = static_cast<size_t>(info.dim);
        const size_t hdim = static_cast<size_t>(info.hidden_dim);
        const size_t q_dim = static_cast<size_t>(info.n_heads) * static_cast<size_t>(info.head_dim);
        const size_t kv_dim = static_cast<size_t>(info.n_kv_heads) * static_cast<size_t>(info.head_dim);
        const auto& lin_cfg = model_->weights.linear_cfg;

        bx_.resize(b * dim);
        bxb_.resize(b * dim);
        bxb2_.resize(b * dim);
        bq_.resize(b * q_dim);
        bq_gate_.resize(any_q_gate_ ? (b * 2 * q_dim) : 0);
        b_out_gate_.resize(any_q_gate_ ? (b * q_dim) : 0);
        bk_.resize(b * kv_dim);
        bv_.resize(b * kv_dim);
        batt_out_.resize(b * q_dim);
        bhb_.resize(b * hdim);
        bhb2_.resize(b * hdim);
        if (lin_cfg.active) {
            b_qkv_.resize(b * static_cast<size_t>(lin_cfg.conv_dim));
            b_z_.resize(b * static_cast<size_t>(lin_cfg.inner_size));
            b_alpha_.resize(b * static_cast<size_t>(lin_cfg.n_v_heads));
            b_beta_.resize(b * static_cast<size_t>(lin_cfg.n_v_heads));
            b_ssm_out_.resize(b * static_cast<size_t>(lin_cfg.inner_size));
        }
        bx_q8_.resize(b * q8_stride_);
        bx_q8k_.resize(b * q8k_stride_);
        batch_cap_ = needed;
    }

    void quantize_batch(const float* src, size_t cols, int32_t n_tok,
                        bool need_q8, bool need_q8k) {
        if (!need_q8 && !need_q8k) return;
        for (int32_t t = 0; t < n_tok; ++t) {
            const float* row = src + static_cast<size_t>(t) * cols;
            if (need_q8) {
                kernels::quantize_row_q8_0(row, bx_q8_.data() + static_cast<size_t>(t) * q8_stride_, cols);
            }
            if (need_q8k) {
                kernels::quantize_row_q8_K(row, bx_q8k_.data() + static_cast<size_t>(t) * q8k_stride_, cols);
            }
        }
    }

    bool forward_batch_chunk(const int32_t* tokens, int32_t n_tok, int32_t start_pos,
                             bool compute_last_logits, AffinityPool& pool) {
        const auto& info = model_->file.info();
        const int32_t dim = info.dim;
        const int32_t hdim = info.hidden_dim;
        const int32_t n_heads = info.n_heads;
        const int32_t n_kv_heads = info.n_kv_heads;
        const int32_t head_dim = info.head_dim;
        const int32_t kv_dim = n_kv_heads * head_dim;
        const int32_t q_dim = n_heads * head_dim;
        const int32_t kv_mul = n_heads / n_kv_heads;
        const float eps = info.rms_norm_eps;
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
        const int32_t rdim = std::min(info.rope_dim, head_dim);
        const int32_t rope_half = rdim / 2;
        const bool use_dp = kernels::has_neon_dotprod();
        const size_t q8s = q8_stride_;
        const size_t q8ks = q8k_stride_;

        ensure_batch_buffers(n_tok);

        // 1. Embedding lookup for all tokens in the chunk.
        const auto* emb = model_->weights.token_embd;
        for (int32_t t = 0; t < n_tok; ++t) {
            kernels::dequantize_row(emb->type, emb->row_ptr(static_cast<size_t>(tokens[t])),
                                    bx_.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                                    static_cast<size_t>(dim));
        }
        cpu_ops_.fetch_add(static_cast<uint64_t>(n_tok), std::memory_order_relaxed);

        // 2. Transformer blocks: every weight matrix is read ONCE per chunk.
        for (int32_t l = 0; l < info.n_layers; ++l) {
            const auto& lw = model_->weights.layers[static_cast<size_t>(l)];
            const size_t ls = static_cast<size_t>(l);

            for (int32_t t = 0; t < n_tok; ++t) {
                kernels::rms_norm(bxb_.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                                  bx_.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                                  model_->attn_norm_f32[ls].data(),
                                  static_cast<size_t>(dim), eps);
            }

            if (lw.is_linear) {
                const auto& lc = model_->weights.linear_cfg;
                const int32_t conv_dim = lc.conv_dim;
                const int32_t inner = lc.inner_size;
                const int32_t nv = lc.n_v_heads;
                const int32_t nk = lc.n_k_heads;
                const int32_t key_dim = lc.key_dim;

                if (use_dp) {
                    const bool need_q8 = kernels::type_uses_q8(lw.attn_qkv->type) ||
                                         kernels::type_uses_q8(lw.attn_gate->type) ||
                                         kernels::type_uses_q8(lw.ssm_alpha->type) ||
                                         kernels::type_uses_q8(lw.ssm_beta->type);
                    const bool need_q8k = kernels::type_uses_q8_k(lw.attn_qkv->type) ||
                                          kernels::type_uses_q8_k(lw.attn_gate->type) ||
                                          kernels::type_uses_q8_k(lw.ssm_alpha->type) ||
                                          kernels::type_uses_q8_k(lw.ssm_beta->type);
                    quantize_batch(bxb_.data(), static_cast<size_t>(dim), n_tok, need_q8, need_q8k);
                }

                // Fused batched attn_qkv + attn_gate + ssm_alpha + ssm_beta (1 barrier, 1 weight pass)
                const int32_t z_base = conv_dim;
                const int32_t a_base = z_base + inner;
                const int32_t b_base = a_base + nv;
                const int32_t total_lin = b_base + nv;
                pool.parallel_for(total_lin, [&](int s, int e, int) {
                    if (s < conv_dim) {
                        kernels::dot_row_range_batch(
                            lw.attn_qkv->type, lw.attn_qkv->data, lw.attn_qkv->row_bytes(),
                            b_qkv_.data(), static_cast<size_t>(conv_dim), s, std::min(e, conv_dim),
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                    const int z_lo = std::max(s, z_base) - z_base;
                    const int z_hi = std::min(e, a_base) - z_base;
                    if (z_lo < z_hi) {
                        kernels::dot_row_range_batch(
                            lw.attn_gate->type, lw.attn_gate->data, lw.attn_gate->row_bytes(),
                            b_z_.data(), static_cast<size_t>(inner), z_lo, z_hi,
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                    const int a_lo = std::max(s, a_base) - a_base;
                    const int a_hi = std::min(e, b_base) - a_base;
                    if (a_lo < a_hi) {
                        kernels::dot_row_range_batch(
                            lw.ssm_alpha->type, lw.ssm_alpha->data, lw.ssm_alpha->row_bytes(),
                            b_alpha_.data(), static_cast<size_t>(nv), a_lo, a_hi,
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                    const int b_lo = std::max(s, b_base) - b_base;
                    const int b_hi = e - b_base;
                    if (b_lo < b_hi) {
                        kernels::dot_row_range_batch(
                            lw.ssm_beta->type, lw.ssm_beta->data, lw.ssm_beta->row_bytes(),
                            b_beta_.data(), static_cast<size_t>(nv), b_lo, b_hi,
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                });
                cpu_ops_.fetch_add(static_cast<uint64_t>(4 * n_tok), std::memory_order_relaxed);

                float* conv_st = conv_states_.data() + static_cast<size_t>(lw.cache_slot) * lc.conv_state_elems();
                float* rec_st  = recurrent_states_.data() + static_cast<size_t>(lw.cache_slot) * lc.recurrent_state_elems();
                const float q_scale = 1.0f / std::sqrt(static_cast<float>(lc.head_k_dim));

                // Strict causal order for conv1d + Gated DeltaNet recurrent state.
                for (int32_t t = 0; t < n_tok; ++t) {
                    float* qkv_t = b_qkv_.data() + static_cast<size_t>(t) * static_cast<size_t>(conv_dim);
                    const float* z_t = b_z_.data() + static_cast<size_t>(t) * static_cast<size_t>(inner);
                    const float* a_t = b_alpha_.data() + static_cast<size_t>(t) * static_cast<size_t>(nv);
                    const float* b_t = b_beta_.data() + static_cast<size_t>(t) * static_cast<size_t>(nv);
                    float* out_t = b_ssm_out_.data() + static_cast<size_t>(t) * static_cast<size_t>(inner);

                    qwen35::conv1d_silu_step(qkv_t, conv_st, model_->ssm_conv_w_f32[ls].data(),
                                             conv_dim, lc.conv_kernel);
                    float* q_lin = qkv_t;
                    float* k_lin = qkv_t + key_dim;
                    const float* v_lin = qkv_t + 2 * key_dim;
                    qwen35::l2_norm_heads(q_lin, nk, lc.head_k_dim, q_scale, 1e-6f);
                    qwen35::l2_norm_heads(k_lin, nk, lc.head_k_dim, 1.0f, 1e-6f);
                    qwen35::gated_delta_net_step(
                        out_t, rec_st,
                        q_lin, k_lin, v_lin, z_t, a_t, b_t,
                        model_->ssm_a_f32[ls].data(),
                        model_->ssm_dt_bias_f32[ls].data(),
                        model_->ssm_norm_f32[ls].data(),
                        lc, eps, pool);
                }

                if (use_dp) {
                    quantize_batch(b_ssm_out_.data(), static_cast<size_t>(inner), n_tok,
                                   kernels::type_uses_q8(lw.ssm_out->type),
                                   kernels::type_uses_q8_k(lw.ssm_out->type));
                }
                matmul_batch(bxb2_.data(), static_cast<size_t>(dim), *lw.ssm_out,
                             b_ssm_out_.data(), static_cast<size_t>(inner),
                             static_cast<size_t>(dim), n_tok, pool);
                kernels::vec_add_inplace(bx_.data(), bxb2_.data(),
                                         static_cast<size_t>(n_tok) * static_cast<size_t>(dim));
            } else {
                const int32_t q_proj_dim = lw.has_q_gate ? (2 * q_dim) : q_dim;
                float* q_dst_batch = lw.has_q_gate ? bq_gate_.data() : bq_.data();

                if (use_dp) {
                    const bool need_q8 = kernels::type_uses_q8(lw.attn_q->type) ||
                                         kernels::type_uses_q8(lw.attn_k->type) ||
                                         kernels::type_uses_q8(lw.attn_v->type);
                    const bool need_q8k = kernels::type_uses_q8_k(lw.attn_q->type) ||
                                          kernels::type_uses_q8_k(lw.attn_k->type) ||
                                          kernels::type_uses_q8_k(lw.attn_v->type);
                    quantize_batch(bxb_.data(), static_cast<size_t>(dim), n_tok, need_q8, need_q8k);
                }

                // Fused batched Q(+gate) + K + V projection (1 barrier, 1 weight pass)
                const int32_t total_qkv = q_proj_dim + kv_dim + kv_dim;
                pool.parallel_for(total_qkv, [&](int s, int e, int) {
                    if (s < q_proj_dim) {
                        kernels::dot_row_range_batch(
                            lw.attn_q->type, lw.attn_q->data, lw.attn_q->row_bytes(),
                            q_dst_batch, static_cast<size_t>(q_proj_dim), s, std::min(e, q_proj_dim),
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                    const int k_lo = std::max(s, q_proj_dim) - q_proj_dim;
                    const int k_hi = std::min(e, q_proj_dim + kv_dim) - q_proj_dim;
                    if (k_lo < k_hi) {
                        kernels::dot_row_range_batch(
                            lw.attn_k->type, lw.attn_k->data, lw.attn_k->row_bytes(),
                            bk_.data(), static_cast<size_t>(kv_dim), k_lo, k_hi,
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                    const int v_base = q_proj_dim + kv_dim;
                    const int v_lo = std::max(s, v_base) - v_base;
                    const int v_hi = e - v_base;
                    if (v_lo < v_hi) {
                        kernels::dot_row_range_batch(
                            lw.attn_v->type, lw.attn_v->data, lw.attn_v->row_bytes(),
                            bv_.data(), static_cast<size_t>(kv_dim), v_lo, v_hi,
                            bxb_.data(), static_cast<size_t>(dim),
                            bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                    }
                });
                cpu_ops_.fetch_add(static_cast<uint64_t>(3 * n_tok), std::memory_order_relaxed);

                const size_t layer_base = static_cast<size_t>(lw.cache_slot) *
                                          static_cast<size_t>(context_len_) * static_cast<size_t>(kv_dim);
                const bool has_q_norm = !model_->q_norm_f32[ls].empty() &&
                                        model_->q_norm_f32[ls].size() == static_cast<size_t>(head_dim);
                const bool has_k_norm = !model_->k_norm_f32[ls].empty() &&
                                        model_->k_norm_f32[ls].size() == static_cast<size_t>(head_dim);

                // First populate K/V cache across the chunk in causal order, then attend.
                for (int32_t t = 0; t < n_tok; ++t) {
                    const int32_t pos = start_pos + t;
                    float* qt = bq_.data() + static_cast<size_t>(t) * static_cast<size_t>(q_dim);
                    float* kt = bk_.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);
                    float* vt = bv_.data() + static_cast<size_t>(t) * static_cast<size_t>(kv_dim);

                    if (lw.has_q_gate) {
                        const float* qgt = bq_gate_.data() + static_cast<size_t>(t) * static_cast<size_t>(2 * q_dim);
                        float* gt = b_out_gate_.data() + static_cast<size_t>(t) * static_cast<size_t>(q_dim);
                        const size_t hd = static_cast<size_t>(head_dim);
                        for (int32_t h = 0; h < n_heads; ++h) {
                            const float* src = qgt + static_cast<size_t>(h) * (2 * hd);
                            std::memcpy(qt + static_cast<size_t>(h) * hd, src, hd * sizeof(float));
                            std::memcpy(gt + static_cast<size_t>(h) * hd, src + hd, hd * sizeof(float));
                        }
                    }

                    if (!model_->q_bias_f32[ls].empty()) {
                        kernels::vec_add_inplace(qt, model_->q_bias_f32[ls].data(), static_cast<size_t>(q_dim));
                    }
                    if (!model_->k_bias_f32[ls].empty()) {
                        kernels::vec_add_inplace(kt, model_->k_bias_f32[ls].data(), static_cast<size_t>(kv_dim));
                    }
                    if (!model_->v_bias_f32[ls].empty()) {
                        kernels::vec_add_inplace(vt, model_->v_bias_f32[ls].data(), static_cast<size_t>(kv_dim));
                    }

                    if (has_q_norm) {
                        for (int32_t h = 0; h < n_heads; ++h) {
                            float* qh = qt + h * head_dim;
                            kernels::rms_norm(qh, qh, model_->q_norm_f32[ls].data(),
                                              static_cast<size_t>(head_dim), eps);
                        }
                    }
                    if (has_k_norm) {
                        for (int32_t h = 0; h < n_kv_heads; ++h) {
                            float* kh = kt + h * head_dim;
                            kernels::rms_norm(kh, kh, model_->k_norm_f32[ls].data(),
                                              static_cast<size_t>(head_dim), eps);
                        }
                    }

                    apply_rope_heads(qt, n_heads, head_dim, rope_half, pos, info.neox_rope);
                    apply_rope_heads(kt, n_kv_heads, head_dim, rope_half, pos, info.neox_rope);

                    const size_t kv_off = layer_base + static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
                    kernels::store_fp16_row(k_cache_.data() + kv_off, kt, static_cast<size_t>(kv_dim));
                    kernels::store_fp16_row(v_cache_.data() + kv_off, vt, static_cast<size_t>(kv_dim));
                }

                // Parallel causal attention over all heads (each head processes all n_tok causally).
                pool.parallel_for(n_heads, [&](int h_start, int h_end, int tid) {
                    const size_t safe_tid = (tid >= 0 && tid < workers_) ? static_cast<size_t>(tid) : 0;
                    float* local_att = worker_att_.data() + safe_tid * static_cast<size_t>(context_len_);
                    for (int32_t h = h_start; h < h_end; ++h) {
                        const int32_t kv_h = h / kv_mul;
                        const size_t kv_h_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);
                        for (int32_t tok = 0; tok < n_tok; ++tok) {
                            const int32_t seq_len = start_pos + tok + 1;
                            const float* qh = bq_.data() +
                                              static_cast<size_t>(tok) * static_cast<size_t>(q_dim) +
                                              static_cast<size_t>(h) * static_cast<size_t>(head_dim);

                            float max_s = -std::numeric_limits<float>::infinity();
                            for (int32_t p = 0; p < seq_len; ++p) {
                                const uint16_t* kh = k_cache_.data() + layer_base +
                                                     static_cast<size_t>(p) * static_cast<size_t>(kv_dim) + kv_h_off;
                                const float s = kernels::dot_f32_f16_head(qh, kh, static_cast<size_t>(head_dim)) * attn_scale;
                                local_att[p] = s;
                                if (s > max_s) max_s = s;
                            }

                            float sum_e = 0.0f;
                            for (int32_t p = 0; p < seq_len; ++p) {
                                const float e = std::exp(local_att[p] - max_s);
                                local_att[p] = e;
                                sum_e += e;
                            }
                            const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

                            float* oh = batt_out_.data() +
                                        static_cast<size_t>(tok) * static_cast<size_t>(q_dim) +
                                        static_cast<size_t>(h) * static_cast<size_t>(head_dim);
                            std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
                            for (int32_t p = 0; p < seq_len; ++p) {
                                const float a = local_att[p] * inv_sum;
                                const uint16_t* vh = v_cache_.data() + layer_base +
                                                     static_cast<size_t>(p) * static_cast<size_t>(kv_dim) + kv_h_off;
                                kernels::axpy_f16_to_f32_head(oh, vh, a, static_cast<size_t>(head_dim));
                            }
                        }
                    }
                });

                if (lw.has_q_gate) {
                    qwen35::apply_sigmoid_gate_inplace(batt_out_.data(), b_out_gate_.data(),
                                                       static_cast<size_t>(n_tok) * static_cast<size_t>(q_dim));
                }

                if (use_dp) {
                    quantize_batch(batt_out_.data(), static_cast<size_t>(q_dim), n_tok,
                                   kernels::type_uses_q8(lw.attn_output->type),
                                   kernels::type_uses_q8_k(lw.attn_output->type));
                }
                matmul_batch(bxb2_.data(), static_cast<size_t>(dim), *lw.attn_output,
                             batt_out_.data(), static_cast<size_t>(q_dim),
                             static_cast<size_t>(dim), n_tok, pool);
                kernels::vec_add_inplace(bx_.data(), bxb2_.data(),
                                         static_cast<size_t>(n_tok) * static_cast<size_t>(dim));
            }

            // Shared FFN RMSNorm + fused batched Gate+Up + SwiGLU + Down
            for (int32_t t = 0; t < n_tok; ++t) {
                kernels::rms_norm(bxb_.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                                  bx_.data() + static_cast<size_t>(t) * static_cast<size_t>(dim),
                                  model_->ffn_norm_f32[ls].data(),
                                  static_cast<size_t>(dim), eps);
            }
            if (use_dp) {
                const bool need_q8 = kernels::type_uses_q8(lw.ffn_gate->type) ||
                                     kernels::type_uses_q8(lw.ffn_up->type);
                const bool need_q8k = kernels::type_uses_q8_k(lw.ffn_gate->type) ||
                                      kernels::type_uses_q8_k(lw.ffn_up->type);
                quantize_batch(bxb_.data(), static_cast<size_t>(dim), n_tok, need_q8, need_q8k);
            }

            const int32_t total_gu = hdim + hdim;
            pool.parallel_for(total_gu, [&](int s, int e, int) {
                if (s < hdim) {
                    kernels::dot_row_range_batch(
                        lw.ffn_gate->type, lw.ffn_gate->data, lw.ffn_gate->row_bytes(),
                        bhb_.data(), static_cast<size_t>(hdim), s, std::min(e, hdim),
                        bxb_.data(), static_cast<size_t>(dim),
                        bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                }
                const int u_lo = std::max(s, hdim) - hdim;
                const int u_hi = e - hdim;
                if (u_lo < u_hi) {
                    kernels::dot_row_range_batch(
                        lw.ffn_up->type, lw.ffn_up->data, lw.ffn_up->row_bytes(),
                        bhb2_.data(), static_cast<size_t>(hdim), u_lo, u_hi,
                        bxb_.data(), static_cast<size_t>(dim),
                        bx_q8_.data(), q8s, bx_q8k_.data(), q8ks, n_tok);
                }
            });
            cpu_ops_.fetch_add(static_cast<uint64_t>(2 * n_tok), std::memory_order_relaxed);

            kernels::silu_mul(bhb_.data(), bhb_.data(), bhb2_.data(),
                              static_cast<size_t>(n_tok) * static_cast<size_t>(hdim));

            if (use_dp) {
                quantize_batch(bhb_.data(), static_cast<size_t>(hdim), n_tok,
                               kernels::type_uses_q8(lw.ffn_down->type),
                               kernels::type_uses_q8_k(lw.ffn_down->type));
            }
            matmul_batch(bxb2_.data(), static_cast<size_t>(dim), *lw.ffn_down,
                         bhb_.data(), static_cast<size_t>(hdim),
                         static_cast<size_t>(dim), n_tok, pool);
            kernels::vec_add_inplace(bx_.data(), bxb2_.data(),
                                     static_cast<size_t>(n_tok) * static_cast<size_t>(dim));
        }

        position_ = start_pos + n_tok;
        if (!compute_last_logits) return true;

        // 3. Final RMSNorm + LM head on the last token only (reads LM head once).
        const float* last_x = bx_.data() + static_cast<size_t>(n_tok - 1) * static_cast<size_t>(dim);
        kernels::rms_norm(xb_.data(), last_x, model_->output_norm_f32.data(),
                          static_cast<size_t>(dim), eps);
        const auto* lm = model_->weights.output;
        if (use_dp) {
            if (kernels::type_uses_q8(lm->type)) {
                kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
            } else if (kernels::type_uses_q8_k(lm->type)) {
                kernels::quantize_row_q8_K(xb_.data(), x_q8k_.data(), static_cast<size_t>(dim));
            }
        }
        matmul(logits_.data(), *lm, xb_.data(), static_cast<size_t>(dim),
               static_cast<size_t>(info.vocab_size), pool);
        return true;
    }

    const LoadedModel* model_ = nullptr;
    int32_t context_len_ = 512;
    int32_t workers_ = 4;
    int32_t position_ = 0;
    int32_t turns_seen_ = 0;
    bool last_token_was_eos_ = false;
    std::string backend_ = "aarch64";
    std::atomic<bool> cancel_requested_{false};
    std::atomic<uint64_t> cpu_ops_{0};

    uint64_t kv_cache_bytes_ = 0;
    uint64_t scratch_bytes_ = 0;

    std::vector<uint16_t> k_cache_;
    std::vector<uint16_t> v_cache_;
    std::vector<float> conv_states_;
    std::vector<float> recurrent_states_;

    std::vector<float> x_;
    std::vector<float> xb_;
    std::vector<float> xb2_;
    std::vector<float> q_;
    std::vector<float> q_gate_;
    std::vector<float> attn_out_gate_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> worker_att_;
    std::vector<float> att_out_;
    std::vector<float> hb_;
    std::vector<float> hb2_;
    std::vector<float> logits_;
    std::vector<float> ssm_qkv_;
    std::vector<float> ssm_z_;
    std::vector<float> ssm_alpha_;
    std::vector<float> ssm_beta_;
    std::vector<float> ssm_out_;
    std::vector<kernels::BlockQ8_0> x_q8_;
    std::vector<kernels::BlockQ8_K> x_q8k_;

    // Lazy batched prefill scratch (only allocated on first multi-token prompt).
    bool any_q_gate_ = false;
    size_t q8_stride_ = 0;
    size_t q8k_stride_ = 0;
    int32_t batch_cap_ = 0;
    std::vector<float> bx_;
    std::vector<float> bxb_;
    std::vector<float> bxb2_;
    std::vector<float> bq_;
    std::vector<float> bq_gate_;
    std::vector<float> b_out_gate_;
    std::vector<float> bk_;
    std::vector<float> bv_;
    std::vector<float> batt_out_;
    std::vector<float> bhb_;
    std::vector<float> bhb2_;
    std::vector<float> b_qkv_;
    std::vector<float> b_z_;
    std::vector<float> b_alpha_;
    std::vector<float> b_beta_;
    std::vector<float> b_ssm_out_;
    std::vector<kernels::BlockQ8_0> bx_q8_;
    std::vector<kernels::BlockQ8_K> bx_q8k_;
};

} // namespace munch
