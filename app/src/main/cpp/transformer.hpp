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
#include "tokenizer.hpp"

namespace munch {

struct LayerWeights {
    const GgufTensor* attn_norm = nullptr;
    const GgufTensor* attn_q = nullptr;
    const GgufTensor* attn_k = nullptr;
    const GgufTensor* attn_v = nullptr;
    const GgufTensor* attn_q_bias = nullptr;
    const GgufTensor* attn_k_bias = nullptr;
    const GgufTensor* attn_v_bias = nullptr;
    const GgufTensor* attn_q_norm = nullptr;
    const GgufTensor* attn_k_norm = nullptr;
    const GgufTensor* attn_output = nullptr;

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

    bool bind(const GgufFile& file, std::string* err) {
        const auto& info = file.info();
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

        token_embd = file.find_tensor("token_embd.weight");
        output_norm = file.find_tensor("output_norm.weight");
        output = file.find_tensor("output.weight");
        if (!output) output = token_embd; // tied embeddings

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

        layers.resize(static_cast<size_t>(info.n_layers));
        for (int32_t l = 0; l < info.n_layers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            LayerWeights& lw = layers[static_cast<size_t>(l)];
            lw.attn_norm   = file.find_tensor(p + "attn_norm.weight");
            lw.attn_q      = file.find_tensor(p + "attn_q.weight");
            lw.attn_k      = file.find_tensor(p + "attn_k.weight");
            lw.attn_v      = file.find_tensor(p + "attn_v.weight");
            lw.attn_q_bias = file.find_tensor(p + "attn_q.bias");
            lw.attn_k_bias = file.find_tensor(p + "attn_k.bias");
            lw.attn_v_bias = file.find_tensor(p + "attn_v.bias");
            lw.attn_q_norm = file.find_tensor(p + "attn_q_norm.weight");
            lw.attn_k_norm = file.find_tensor(p + "attn_k_norm.weight");
            lw.attn_output = file.find_tensor(p + "attn_output.weight");
            lw.ffn_norm    = file.find_tensor(p + "ffn_norm.weight");
            lw.ffn_gate    = file.find_tensor(p + "ffn_gate.weight");
            lw.ffn_up      = file.find_tensor(p + "ffn_up.weight");
            lw.ffn_down    = file.find_tensor(p + "ffn_down.weight");

            if (!check_tensor(lw.attn_norm, p + "attn_norm.weight", false) ||
                !check_tensor(lw.attn_q, p + "attn_q.weight", true) ||
                !check_tensor(lw.attn_k, p + "attn_k.weight", true) ||
                !check_tensor(lw.attn_v, p + "attn_v.weight", true) ||
                !check_tensor(lw.attn_output, p + "attn_output.weight", true) ||
                !check_tensor(lw.ffn_norm, p + "ffn_norm.weight", false) ||
                !check_tensor(lw.ffn_gate, p + "ffn_gate.weight", true) ||
                !check_tensor(lw.ffn_up, p + "ffn_up.weight", true) ||
                !check_tensor(lw.ffn_down, p + "ffn_down.weight", true)) {
                return false;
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
    int64_t load_ns = 0;
    std::vector<float> output_norm_f32;
    std::vector<std::vector<float>> attn_norm_f32;
    std::vector<std::vector<float>> ffn_norm_f32;
    std::vector<std::vector<float>> q_norm_f32;
    std::vector<std::vector<float>> k_norm_f32;
    std::vector<std::vector<float>> q_bias_f32;
    std::vector<std::vector<float>> k_bias_f32;
    std::vector<std::vector<float>> v_bias_f32;
    std::vector<float> inv_freq;

    bool load(const std::string& path, const std::string& backend, std::string* err) {
        requested_backend = backend.empty() ? "aarch64" : backend;
        if (kernels::has_neon_dotprod()) {
            effective_backend = "aarch64-neon-dotprod";
        } else {
            effective_backend = "aarch64";
        }
        if (!file.open(path, err)) return false;
        if (!tokenizer.init(file, err)) return false;
        if (!weights.bind(file, err)) return false;

        // Pre-dequantize tiny 1D norm & bias vectors once for fast zero-overhead access.
        auto to_f32 = [](const GgufTensor* t, std::vector<float>& dst) {
            if (!t) return;
            const size_t n = static_cast<size_t>(t->ne(0));
            dst.resize(n);
            kernels::dequantize_row(t->type, t->data, dst.data(), n);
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
        for (size_t l = 0; l < nl; ++l) {
            const auto& lw = weights.layers[l];
            to_f32(lw.attn_norm, attn_norm_f32[l]);
            to_f32(lw.ffn_norm, ffn_norm_f32[l]);
            to_f32(lw.attn_q_norm, q_norm_f32[l]);
            to_f32(lw.attn_k_norm, k_norm_f32[l]);
            to_f32(lw.attn_q_bias, q_bias_f32[l]);
            to_f32(lw.attn_k_bias, k_bias_f32[l]);
            to_f32(lw.attn_v_bias, v_bias_f32[l]);
        }

        // Precompute RoPE inverse frequencies.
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
        const size_t nl = static_cast<size_t>(info.n_layers);
        const size_t vocab = static_cast<size_t>(info.vocab_size);

        // FP16 KV cache cuts RAM usage 2x on phone devices.
        const size_t kv_elems = nl * static_cast<size_t>(context_len_) * kv_dim;
        k_cache_.assign(kv_elems, 0);
        v_cache_.assign(kv_elems, 0);

        x_.assign(dim, 0.0f);
        xb_.assign(dim, 0.0f);
        xb2_.assign(dim, 0.0f);
        q_.assign(q_dim, 0.0f);
        k_.assign(kv_dim, 0.0f);
        v_.assign(kv_dim, 0.0f);
        att_.assign(static_cast<size_t>(context_len_), 0.0f);
        att_out_.assign(q_dim, 0.0f);
        hb_.assign(hdim, 0.0f);
        hb2_.assign(hdim, 0.0f);
        logits_.assign(vocab, 0.0f);

        const size_t max_q8_cols = std::max({dim, q_dim, hdim});
        x_q8_.resize((max_q8_cols + 31) / 32);

        kv_cache_bytes_ = static_cast<uint64_t>(kv_elems * 2 * sizeof(uint16_t));
        scratch_bytes_ = static_cast<uint64_t>(
            (x_.size() + xb_.size() + xb2_.size() + q_.size() + k_.size() + v_.size() +
             att_.size() + att_out_.size() + hb_.size() + hb2_.size() + logits_.size()) * sizeof(float) +
            x_q8_.size() * sizeof(kernels::BlockQ8_0));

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
        cancel_requested_.store(false, std::memory_order_release);
    }

    void request_cancel() {
        cancel_requested_.store(true, std::memory_order_release);
    }

    void clear_cancel() {
        cancel_requested_.store(false, std::memory_order_release);
    }

    bool is_cancelled() const {
        return cancel_requested_.load(std::memory_order_acquire);
    }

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

            // Attention RMSNorm
            kernels::rms_norm(xb_.data(), x_.data(), model_->attn_norm_f32[ls].data(),
                              static_cast<size_t>(dim), eps);

            // Quantize activation once if any Q/K/V weight uses Q8_0 dot product.
            const bool need_q8 = kernels::type_uses_q8(lw.attn_q->type) ||
                                 kernels::type_uses_q8(lw.attn_k->type) ||
                                 kernels::type_uses_q8(lw.attn_v->type);
            if (need_q8) {
                kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
            }

            matmul(q_.data(), *lw.attn_q, xb_.data(), static_cast<size_t>(dim),
                   static_cast<size_t>(q_dim), pool);
            matmul(k_.data(), *lw.attn_k, xb_.data(), static_cast<size_t>(dim),
                   static_cast<size_t>(kv_dim), pool);
            matmul(v_.data(), *lw.attn_v, xb_.data(), static_cast<size_t>(dim),
                   static_cast<size_t>(kv_dim), pool);

            // Optional biases (Qwen2/Qwen2.5)
            if (!model_->q_bias_f32[ls].empty()) {
                for (int32_t i = 0; i < q_dim; ++i) q_[static_cast<size_t>(i)] += model_->q_bias_f32[ls][static_cast<size_t>(i)];
            }
            if (!model_->k_bias_f32[ls].empty()) {
                for (int32_t i = 0; i < kv_dim; ++i) k_[static_cast<size_t>(i)] += model_->k_bias_f32[ls][static_cast<size_t>(i)];
            }
            if (!model_->v_bias_f32[ls].empty()) {
                for (int32_t i = 0; i < kv_dim; ++i) v_[static_cast<size_t>(i)] += model_->v_bias_f32[ls][static_cast<size_t>(i)];
            }

            // Optional Q/K RMSNorm (Qwen3 / Gemma3)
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

            // RoPE on Q and K
            apply_rope_heads(q_.data(), n_heads, head_dim, rope_half, pos, info.neox_rope);
            apply_rope_heads(k_.data(), n_kv_heads, head_dim, rope_half, pos, info.neox_rope);

            // Store K, V in FP16 KV cache
            const size_t layer_base = ls * static_cast<size_t>(context_len_) * static_cast<size_t>(kv_dim);
            const size_t kv_off = layer_base + static_cast<size_t>(pos) * static_cast<size_t>(kv_dim);
            for (int32_t i = 0; i < kv_dim; ++i) {
                k_cache_[kv_off + static_cast<size_t>(i)] = kernels::fp32_to_fp16(k_[static_cast<size_t>(i)]);
                v_cache_[kv_off + static_cast<size_t>(i)] = kernels::fp32_to_fp16(v_[static_cast<size_t>(i)]);
            }

            // Multi-head attention (GQA-aware)
            const int32_t seq_len = pos + 1;
            pool.parallel_for(n_heads, [&](int h_start, int h_end, int) {
                std::vector<float> local_att(static_cast<size_t>(seq_len));
                for (int32_t h = h_start; h < h_end; ++h) {
                    const float* qh = q_.data() + h * head_dim;
                    const int32_t kv_h = h / kv_mul;
                    const size_t kv_h_off = static_cast<size_t>(kv_h) * static_cast<size_t>(head_dim);

                    float max_s = -std::numeric_limits<float>::infinity();
                    for (int32_t t = 0; t < seq_len; ++t) {
                        const uint16_t* kh = k_cache_.data() + layer_base +
                                             static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h_off;
                        float dot = 0.0f;
                        for (int32_t d = 0; d < head_dim; ++d) {
                            dot += qh[d] * kernels::fp16_to_fp32(kh[d]);
                        }
                        const float s = dot * attn_scale;
                        local_att[static_cast<size_t>(t)] = s;
                        if (s > max_s) max_s = s;
                    }

                    float sum_e = 0.0f;
                    for (int32_t t = 0; t < seq_len; ++t) {
                        const float e = std::exp(local_att[static_cast<size_t>(t)] - max_s);
                        local_att[static_cast<size_t>(t)] = e;
                        sum_e += e;
                    }
                    const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;

                    float* oh = att_out_.data() + h * head_dim;
                    std::memset(oh, 0, static_cast<size_t>(head_dim) * sizeof(float));
                    for (int32_t t = 0; t < seq_len; ++t) {
                        const float a = local_att[static_cast<size_t>(t)] * inv_sum;
                        const uint16_t* vh = v_cache_.data() + layer_base +
                                             static_cast<size_t>(t) * static_cast<size_t>(kv_dim) + kv_h_off;
                        for (int32_t d = 0; d < head_dim; ++d) {
                            oh[d] += a * kernels::fp16_to_fp32(vh[d]);
                        }
                    }
                }
            });

            // Output projection + residual
            if (kernels::type_uses_q8(lw.attn_output->type)) {
                kernels::quantize_row_q8_0(att_out_.data(), x_q8_.data(), static_cast<size_t>(q_dim));
            }
            matmul(xb2_.data(), *lw.attn_output, att_out_.data(), static_cast<size_t>(q_dim),
                   static_cast<size_t>(dim), pool);
            for (int32_t i = 0; i < dim; ++i) x_[static_cast<size_t>(i)] += xb2_[static_cast<size_t>(i)];

            // FFN RMSNorm
            kernels::rms_norm(xb_.data(), x_.data(), model_->ffn_norm_f32[ls].data(),
                              static_cast<size_t>(dim), eps);

            // SwiGLU FFN
            if (kernels::type_uses_q8(lw.ffn_gate->type) || kernels::type_uses_q8(lw.ffn_up->type)) {
                kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
            }
            matmul(hb_.data(), *lw.ffn_gate, xb_.data(), static_cast<size_t>(dim),
                   static_cast<size_t>(hdim), pool);
            matmul(hb2_.data(), *lw.ffn_up, xb_.data(), static_cast<size_t>(dim),
                   static_cast<size_t>(hdim), pool);
            kernels::silu_mul(hb_.data(), hb_.data(), hb2_.data(), static_cast<size_t>(hdim));

            // Down projection + residual
            if (kernels::type_uses_q8(lw.ffn_down->type)) {
                kernels::quantize_row_q8_0(hb_.data(), x_q8_.data(), static_cast<size_t>(hdim));
            }
            matmul(xb2_.data(), *lw.ffn_down, hb_.data(), static_cast<size_t>(hdim),
                   static_cast<size_t>(dim), pool);
            for (int32_t i = 0; i < dim; ++i) x_[static_cast<size_t>(i)] += xb2_[static_cast<size_t>(i)];
        }

        position_ = pos + 1;

        if (!compute_logits) return true;

        // 3. Final RMSNorm + LM head
        kernels::rms_norm(xb_.data(), x_.data(), model_->output_norm_f32.data(),
                          static_cast<size_t>(dim), eps);
        const auto* lm = model_->weights.output;
        if (kernels::type_uses_q8(lm->type)) {
            kernels::quantize_row_q8_0(xb_.data(), x_q8_.data(), static_cast<size_t>(dim));
        }
        matmul(logits_.data(), *lm, xb_.data(), static_cast<size_t>(dim),
               static_cast<size_t>(info.vocab_size), pool);
        return true;
    }

    int32_t sample(float temperature, int32_t top_k, float top_p, XorShift64& rng) const {
        const int32_t n = static_cast<int32_t>(logits_.size());
        if (n <= 0) return 0;

        if (temperature <= 1e-5f || top_k == 1) {
            int32_t best = 0;
            float best_val = logits_[0];
            for (int32_t i = 1; i < n; ++i) {
                if (logits_[static_cast<size_t>(i)] > best_val) {
                    best_val = logits_[static_cast<size_t>(i)];
                    best = i;
                }
            }
            return best;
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
            float cum = 0.0f;
            float kept_sum = 0.0f;
            for (int32_t i = 0; i < k; ++i) {
                const float p = cands[static_cast<size_t>(i)].val / sum;
                cum += p;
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
        pool.parallel_for(static_cast<int>(rows), [&](int r_start, int r_end, int) {
            for (int r = r_start; r < r_end; ++r) {
                out[r] = kernels::dot_row(type, base + static_cast<size_t>(r) * rb, x, xq, cols);
            }
        });
        cpu_ops_.fetch_add(1, std::memory_order_relaxed);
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

    std::vector<float> x_;
    std::vector<float> xb_;
    std::vector<float> xb2_;
    std::vector<float> q_;
    std::vector<float> k_;
    std::vector<float> v_;
    std::vector<float> att_;
    std::vector<float> att_out_;
    std::vector<float> hb_;
    std::vector<float> hb2_;
    std::vector<float> logits_;
    std::vector<kernels::BlockQ8_0> x_q8_;
};

} // namespace munch
