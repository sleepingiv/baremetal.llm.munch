#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "affinity_pool.hpp"
#include "gguf_loader.hpp"
#include "neon_kernels.hpp"
#include "transformer.hpp"
#include "vulkan_backend.hpp"

#define LOG_TAG "munch_engine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

using SteadyClock = std::chrono::steady_clock;

int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               SteadyClock::now().time_since_epoch())
        .count();
}

struct SessionEntry {
    std::shared_ptr<munch::LoadedModel> model;
    std::unique_ptr<munch::InferenceSession> session;
    std::atomic<bool> thinking{false};
    std::atomic<bool> template_history{false};
};

std::mutex g_state_mutex;
std::atomic<int64_t> g_next_handle{1};
std::unordered_map<int64_t, std::shared_ptr<munch::LoadedModel>> g_models;
std::unordered_map<int64_t, std::shared_ptr<SessionEntry>> g_sessions;
munch::AffinityPool g_pool(4, 0xF0ULL);
std::atomic<bool> g_bench_cancel{false};

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (char c : input) {
        const unsigned char uc = static_cast<unsigned char>(c);
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (uc < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", uc);
                    out += buf;
                } else {
                    out.push_back(c);
                }
                break;
        }
    }
    return out;
}

std::string jstring_to_std(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* chars = env->GetStringUTFChars(s, nullptr);
    if (!chars) return "";
    std::string res(chars);
    env->ReleaseStringUTFChars(s, chars);
    return res;
}

// Converts standard UTF-8 (including 4-byte emoji codepoints) to a Java String via UTF-16
// surrogate pairs. Never triggers CheckJNI Modified-UTF-8 aborts.
jstring new_java_string_utf8(JNIEnv* env, const std::string& utf8) {
    std::vector<jchar> u16;
    u16.reserve(utf8.size());
    size_t i = 0;
    const size_t n = utf8.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(utf8[i]);
        uint32_t cp = 0xFFFDu;
        size_t step = 1;
        if (b0 < 0x80u) {
            cp = b0;
            step = 1;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            const uint8_t b1 = static_cast<uint8_t>(utf8[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                step = 2;
            }
        } else if ((b0 & 0xF0u) == 0xE0u && i + 2 < n) {
            const uint8_t b1 = static_cast<uint8_t>(utf8[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(utf8[i + 2]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                step = 3;
            }
        } else if ((b0 & 0xF8u) == 0xF0u && i + 3 < n) {
            const uint8_t b1 = static_cast<uint8_t>(utf8[i + 1]);
            const uint8_t b2 = static_cast<uint8_t>(utf8[i + 2]);
            const uint8_t b3 = static_cast<uint8_t>(utf8[i + 3]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                cp = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                     ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                step = 4;
            }
        }
        i += step;
        if (cp <= 0xFFFFu) {
            if (cp >= 0xD800u && cp <= 0xDFFFu) cp = 0xFFFDu;
            u16.push_back(static_cast<jchar>(cp));
        } else if (cp <= 0x10FFFFu) {
            cp -= 0x10000u;
            u16.push_back(static_cast<jchar>(0xD800u + (cp >> 10)));
            u16.push_back(static_cast<jchar>(0xDC00u + (cp & 0x3FFu)));
        } else {
            u16.push_back(static_cast<jchar>(0xFFFDu));
        }
    }
    if (u16.empty()) {
        static const jchar kEmpty = 0;
        return env->NewString(&kEmpty, 0);
    }
    return env->NewString(u16.data(), static_cast<jsize>(u16.size()));
}

void throw_illegal_state(JNIEnv* env, const std::string& msg) {
    jclass cls = env->FindClass("java/lang/IllegalStateException");
    if (cls) env->ThrowNew(cls, msg.c_str());
}

int64_t read_cpu_khz(int cpu) {
    std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                       "/cpufreq/scaling_cur_freq";
    std::ifstream f(path);
    int64_t khz = -1;
    if (f >> khz) return khz;
    return -1;
}

bool read_cpu_online(int cpu) {
    if (cpu == 0) return true;
    std::string path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/online";
    std::ifstream f(path);
    int val = 1;
    if (f >> val) return val != 0;
    return true;
}

std::string build_cpus_json() {
    const int n = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    std::ostringstream os;
    os << "[";
    for (int i = 0; i < n; ++i) {
        if (i > 0) os << ",";
        const bool online = read_cpu_online(i);
        const int64_t khz = read_cpu_khz(i);
        os << "{\"id\":" << i
           << ",\"online\":" << (online ? "true" : "false")
           << ",\"cur_khz\":";
        if (khz >= 0) os << khz; else os << "null";
        os << ",\"policy\":null}";
    }
    os << "]";
    return os.str();
}

std::string build_isa_json() {
    const auto& f = munch::kernels::cpu_features();
    std::ostringstream os;
    os << "{\"asimd\":" << (munch::kernels::has_asimd() ? "true" : "false")
       << ",\"dotprod\":" << (munch::kernels::has_neon_dotprod() ? "true" : "false")
       << ",\"fp16\":" << (munch::kernels::has_fp16() ? "true" : "false")
       << ",\"fphp\":" << ((f.compiled_fp16 && f.fphp) ? "true" : "false")
       << ",\"hwcap_source\":\"" << json_escape(f.hwcap_source) << "\"}";
    return os.str();
}

std::string build_provenance_json(const std::string& requested,
                                  const std::string& effective,
                                  const std::string& active_kernel,
                                  uint64_t cpu_ops) {
    const auto& f = munch::kernels::cpu_features();
    std::ostringstream os;
    os << "{\"requested_backend\":\"" << json_escape(requested) << "\""
       << ",\"effective_backend\":\"" << json_escape(effective) << "\""
       << ",\"active_kernel_path\":\"" << json_escape(active_kernel) << "\""
       << ",\"pool_mode\":\"" << munch::AffinityPool::kPoolMode << "\""
       << ",\"asimd\":" << (munch::kernels::has_asimd() ? "true" : "false")
       << ",\"dotprod\":" << (munch::kernels::has_neon_dotprod() ? "true" : "false")
       << ",\"fp16\":" << (munch::kernels::has_fp16() ? "true" : "false")
       << ",\"hwcap_source\":\"" << json_escape(f.hwcap_source) << "\""
       << ",\"accelerator_device_class\":null"
       << ",\"accelerator_ops\":0"
       << ",\"cpu_ops\":" << cpu_ops
       << ",\"fallback_ops\":0"
       << ",\"last_fallback_reason\":null}";
    return os.str();
}

double percentile_ms(std::vector<int64_t>& samples_ns, double p) {
    if (samples_ns.empty()) return 0.0;
    std::sort(samples_ns.begin(), samples_ns.end());
    const double idx = p * static_cast<double>(samples_ns.size() - 1);
    const size_t lo = static_cast<size_t>(idx);
    const size_t hi = std::min(lo + 1, samples_ns.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    const double val = static_cast<double>(samples_ns[lo]) * (1.0 - frac) +
                       static_cast<double>(samples_ns[hi]) * frac;
    return val / 1e6;
}

std::shared_ptr<munch::LoadedModel> get_model(int64_t handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    auto it = g_models.find(handle);
    return (it != g_models.end()) ? it->second : nullptr;
}

std::shared_ptr<SessionEntry> get_session(int64_t handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    auto it = g_sessions.find(handle);
    return (it != g_sessions.end()) ? it->second : nullptr;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModelWithBackend(
    JNIEnv* env, jclass, jstring path, jstring backend) {
    const std::string p = jstring_to_std(env, path);
    const std::string b = jstring_to_std(env, backend);

    const int64_t t0 = now_ns();
    auto model = std::make_shared<munch::LoadedModel>();
    std::string err;
    if (!model->load(p, b, &err)) {
        LOGE("Failed to load GGUF model %s: %s", p.c_str(), err.c_str());
        throw_illegal_state(env, err.empty() ? "Failed to load GGUF model" : err);
        return 0L;
    }
    const int64_t load_ns = std::max<int64_t>(0, now_ns() - t0);
    model->load_ns = load_ns;

    const int64_t h = g_next_handle.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_models[h] = std::move(model);
    }
    LOGI("Loaded GGUF model handle %lld (%s) in %.1f ms",
         static_cast<long long>(h), p.c_str(), load_ns / 1e6);
    return h;
}

JNIEXPORT jlong JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModel(
    JNIEnv* env, jclass cls, jstring path) {
    jstring backend = env->NewStringUTF("aarch64");
    jlong res = Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModelWithBackend(
        env, cls, path, backend);
    env->DeleteLocalRef(backend);
    return res;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeFreeModel(JNIEnv*, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_models.erase(handle);
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeModelInfo(JNIEnv* env, jclass, jlong handle) {
    auto model = get_model(handle);
    if (!model) {
        throw_illegal_state(env, "Unknown model handle");
        return env->NewStringUTF("{}");
    }
    const auto& info = model->file.info();
    std::ostringstream os;
    os << "{\"name\":\"" << json_escape(info.name) << "\""
       << ",\"path\":\"" << json_escape(info.path) << "\""
       << ",\"architecture\":\"" << json_escape(info.architecture) << "\""
       << ",\"gguf_version\":" << info.gguf_version
       << ",\"tensor_count\":" << info.tensor_count
       << ",\"quantization\":\"" << json_escape(info.quantization) << "\""
       << ",\"vocab_size\":" << info.vocab_size
       << ",\"bos\":";
    if (info.has_bos) os << info.bos_id; else os << "null";
    os << ",\"eos\":";
    if (info.has_eos) os << info.eos_id; else os << "null";
    os << ",\"add_bos\":" << (info.add_bos ? "true" : "false")
       << ",\"weight_bytes\":" << info.weight_bytes
       << ",\"file_bytes\":" << info.file_bytes
       << ",\"load_ns\":" << model->load_ns
       << ",\"sha256\":null"
       << ",\"license_name\":";
    if (!info.license_name.empty()) os << "\"" << json_escape(info.license_name) << "\""; else os << "null";
    os << ",\"license_link\":";
    if (!info.license_link.empty()) os << "\"" << json_escape(info.license_link) << "\""; else os << "null";
    os << ",\"chat_template\":\"" << json_escape(info.chat_template_kind) << "\""
       << ",\"qwen35\":" << (info.qwen35 ? "true" : "false")
       << ",\"config\":{"
       << "\"dim\":" << info.dim
       << ",\"hidden_dim\":" << info.hidden_dim
       << ",\"n_layers\":" << info.n_layers
       << ",\"n_heads\":" << info.n_heads
       << ",\"n_kv_heads\":" << info.n_kv_heads
       << ",\"max_seq_len\":" << info.max_seq_len
       << "}}";
    return new_java_string_utf8(env, os.str());
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeBackendCapabilities(JNIEnv* env, jclass) {
    const auto vk = munch::probe_vulkan_runtime();
    const auto& f = munch::kernels::cpu_features();
    const bool has_dp = munch::kernels::has_neon_dotprod();
    const bool has_simd = munch::kernels::has_asimd();
    const bool has_hp = munch::kernels::has_fp16();
    std::ostringstream os;
    os << "{\"backends\":[\"aarch64\"";
    if (vk.available) os << ",\"vulkan\"";
    os << ",\"scalar\"],\"accelerator_device_class\":null"
       << ",\"asimd\":" << (has_simd ? "true" : "false")
       << ",\"dotprod\":" << (has_dp ? "true" : "false")
       << ",\"neon_dotprod\":" << (has_dp ? "true" : "false")
       << ",\"fp16\":" << (has_hp ? "true" : "false")
       << ",\"fphp\":" << ((f.compiled_fp16 && f.fphp) ? "true" : "false")
       << ",\"hwcap_source\":\"" << json_escape(f.hwcap_source) << "\""
       << ",\"pool_mode\":\"" << munch::AffinityPool::kPoolMode << "\""
       << ",\"vulkan_api\":\"" << json_escape(vk.device_name) << "\"}";
    return new_java_string_utf8(env, os.str());
}

JNIEXPORT jintArray JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeTokenize(
    JNIEnv* env, jclass, jlong handle, jstring text, jboolean add_bos) {
    auto model = get_model(handle);
    if (!model) {
        return env->NewIntArray(0);
    }
    const std::string input = jstring_to_std(env, text);
    const auto ids = model->tokenizer.encode(input, add_bos == JNI_TRUE);
    jintArray out = env->NewIntArray(static_cast<jsize>(ids.size()));
    if (!out) return nullptr;
    if (!ids.empty()) {
        env->SetIntArrayRegion(out, 0, static_cast<jsize>(ids.size()),
                               reinterpret_cast<const jint*>(ids.data()));
    }
    return out;
}

JNIEXPORT jlong JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeCreateSession(
    JNIEnv* env, jclass, jlong model_handle, jint context_len, jint workers, jstring backend) {
    auto model = get_model(model_handle);
    if (!model) {
        throw_illegal_state(env, "Cannot create session: model handle not loaded");
        return 0L;
    }
    const std::string b = jstring_to_std(env, backend);
    auto entry = std::make_shared<SessionEntry>();
    entry->model = model;
    entry->session = std::make_unique<munch::InferenceSession>();

    std::string err;
    if (!entry->session->init(model.get(), context_len, workers, b, &err)) {
        throw_illegal_state(env, err.empty() ? "Failed to initialize inference session" : err);
        return 0L;
    }
    g_pool.resize(entry->session->workers());

    const int64_t sh = g_next_handle.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        g_sessions[sh] = std::move(entry);
    }
    return sh;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeFreeSession(JNIEnv*, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_sessions.erase(handle);
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeGenerate(
    JNIEnv* env, jclass, jlong session_handle, jstring prompt_j, jint max_tokens,
    jfloat temperature, jint top_k, jfloat top_p, jlong seed, jboolean stop_at_eos,
    jobject callback) {
    auto entry = get_session(session_handle);
    if (!entry || !entry->session || !entry->model) {
        throw_illegal_state(env, "No active inference session");
        return env->NewStringUTF("{}");
    }

    auto& sess = *entry->session;
    const auto& model = *entry->model;
    const auto& tok = model.tokenizer;
    sess.clear_cancel();

    const std::string user_prompt = jstring_to_std(env, prompt_j);
    const bool thinking_enabled = entry->thinking.load(std::memory_order_acquire);
    const std::string formatted = sess.format_prompt(user_prompt, thinking_enabled);

    const int32_t turn_start_pos = sess.position();
    const bool add_bos = (turn_start_pos == 0) && tok.add_bos();
    std::vector<int32_t> prompt_tokens = tok.encode(formatted, add_bos);
    if (prompt_tokens.empty()) {
        if (tok.bos_id() >= 0) prompt_tokens.push_back(tok.bos_id());
        else prompt_tokens.push_back(0);
    }

    const int32_t ctx_limit = sess.context_len();
    const int32_t remaining = ctx_limit - turn_start_pos;
    bool context_exhausted = false;
    if (remaining <= 0) {
        context_exhausted = true;
    } else if (static_cast<int32_t>(prompt_tokens.size()) >= remaining) {
        // Reserve at least 1 slot to decode when possible, or trim prompt head cleanly.
        const int32_t keep = std::max(1, remaining - 1);
        if (static_cast<int32_t>(prompt_tokens.size()) > keep) {
            prompt_tokens.erase(prompt_tokens.begin(),
                                prompt_tokens.begin() +
                                    (static_cast<ptrdiff_t>(prompt_tokens.size()) - keep));
        }
        context_exhausted = true;
    }

    jmethodID on_token_mid = nullptr;
    jmethodID on_token_part_mid = nullptr;
    if (callback != nullptr) {
        jclass cb_cls = env->GetObjectClass(callback);
        if (cb_cls) {
            on_token_mid = env->GetMethodID(cb_cls, "onToken", "(ILjava/lang/String;JIJIJI)V");
            on_token_part_mid = env->GetMethodID(cb_cls, "onTokenPart", "(ILjava/lang/String;IJIJIJI)V");
            env->DeleteLocalRef(cb_cls);
        }
    }

    const int64_t turn_start_ns = now_ns();
    int64_t prefill_ns = 0;
    int64_t decode_ns = 0;
    int64_t ttft_ns = 0;
    int32_t prefill_tokens = 0;
    int32_t decode_tokens = 0;
    bool cancelled = false;
    bool hit_eos = false;
    std::vector<int64_t> itl_samples_ns;

    // 1. Batched prefill (reads each weight matrix row once per 16-token chunk)
    if (remaining > 0) {
        const int64_t pf_t0 = now_ns();
        constexpr int32_t kPrefillChunk = 16;
        size_t idx = 0;
        while (idx < prompt_tokens.size()) {
            if (sess.is_cancelled()) {
                cancelled = true;
                break;
            }
            const int32_t rem = static_cast<int32_t>(prompt_tokens.size() - idx);
            const int32_t chunk = std::min(rem, kPrefillChunk);
            const bool is_last = (idx + static_cast<size_t>(chunk) == prompt_tokens.size());
            const int32_t pos = turn_start_pos + static_cast<int32_t>(idx);
            if (!sess.forward_batch(prompt_tokens.data() + idx, chunk, pos, is_last, g_pool)) {
                throw_illegal_state(env, "Prefill forward pass failed (index out of bounds)");
                return env->NewStringUTF("{}");
            }
            prefill_tokens += chunk;
            idx += static_cast<size_t>(chunk);
        }
        prefill_ns = std::max<int64_t>(0, now_ns() - pf_t0);
    }

    // 2. Decode loop
    munch::XorShift64 rng(static_cast<uint64_t>(seed));
    std::string utf8_buf;
    int64_t prev_tok_ns = now_ns();
    int32_t in_thinking = 0;
    const int32_t gen_limit = std::max(0, std::min<int32_t>(max_tokens, ctx_limit - sess.position()));

    if (!cancelled && remaining > 0 && gen_limit > 0) {
        for (int32_t step = 0; step < gen_limit; ++step) {
            if (sess.is_cancelled()) {
                cancelled = true;
                break;
            }

            const int32_t next_id = sess.sample(temperature, top_k, top_p, rng);
            const int64_t tok_done_ns = now_ns();
            if (decode_tokens == 0) {
                ttft_ns = std::max<int64_t>(0, tok_done_ns - turn_start_ns);
            } else {
                itl_samples_ns.push_back(std::max<int64_t>(0, tok_done_ns - prev_tok_ns));
            }
            prev_tok_ns = tok_done_ns;

            if (stop_at_eos == JNI_TRUE && tok.is_eos(next_id)) {
                hit_eos = true;
                break;
            }

            ++decode_tokens;
            decode_ns = std::max<int64_t>(0, tok_done_ns - (turn_start_ns + prefill_ns));

            std::string raw = tok.decode_token_bytes(next_id);
            if (!raw.empty()) {
                utf8_buf += raw;
                const size_t complete = munch::GgufTokenizer::utf8_complete_prefix_len(utf8_buf);
                if (complete > 0 && callback != nullptr) {
                    const std::string piece = utf8_buf.substr(0, complete);
                    utf8_buf.erase(0, complete);
                    jstring piece_j = new_java_string_utf8(env, piece);
                    if (piece_j) {
                        if (thinking_enabled && in_thinking == 1 && on_token_part_mid) {
                            env->CallVoidMethod(
                                callback, on_token_part_mid,
                                static_cast<jint>(next_id), piece_j, static_cast<jint>(1),
                                static_cast<jlong>(ttft_ns),
                                static_cast<jint>(prefill_tokens), static_cast<jlong>(prefill_ns),
                                static_cast<jint>(decode_tokens), static_cast<jlong>(decode_ns),
                                static_cast<jint>(sess.position()));
                        } else if (on_token_mid) {
                            env->CallVoidMethod(
                                callback, on_token_mid,
                                static_cast<jint>(next_id), piece_j,
                                static_cast<jlong>(ttft_ns),
                                static_cast<jint>(prefill_tokens), static_cast<jlong>(prefill_ns),
                                static_cast<jint>(decode_tokens), static_cast<jlong>(decode_ns),
                                static_cast<jint>(sess.position()));
                        }
                        env->DeleteLocalRef(piece_j);
                        if (env->ExceptionCheck()) {
                            cancelled = true;
                            break;
                        }
                    }
                }
            }

            if (step + 1 < gen_limit && sess.position() < ctx_limit) {
                if (!sess.forward(next_id, sess.position(), true, g_pool)) {
                    context_exhausted = true;
                    break;
                }
            } else if (sess.position() >= ctx_limit) {
                context_exhausted = true;
                break;
            }
        }
        // Flush any remaining UTF-8 bytes
        if (!utf8_buf.empty() && callback != nullptr && on_token_mid && !env->ExceptionCheck()) {
            jstring piece_j = new_java_string_utf8(env, utf8_buf);
            if (piece_j) {
                env->CallVoidMethod(
                    callback, on_token_mid,
                    static_cast<jint>(0), piece_j,
                    static_cast<jlong>(ttft_ns),
                    static_cast<jint>(prefill_tokens), static_cast<jlong>(prefill_ns),
                    static_cast<jint>(decode_tokens), static_cast<jlong>(decode_ns),
                    static_cast<jint>(sess.position()));
                env->DeleteLocalRef(piece_j);
            }
        }
    }

    const char* cancel_outcome = nullptr;
    if (cancelled) {
        if (decode_tokens == 0) {
            sess.set_position(turn_start_pos);
            cancel_outcome = "rolled_back";
        } else {
            sess.note_turn_finished(false);
            cancel_outcome = "committed_partial";
        }
    } else {
        sess.note_turn_finished(hit_eos);
    }

    const double prefill_tok_s = (prefill_ns > 0) ? (prefill_tokens * 1e9 / static_cast<double>(prefill_ns)) : 0.0;
    const double decode_tok_s = (decode_ns > 0) ? (decode_tokens * 1e9 / static_cast<double>(decode_ns)) : 0.0;
    const bool has_itl = !itl_samples_ns.empty();
    const double itl_p50 = has_itl ? percentile_ms(itl_samples_ns, 0.50) : 0.0;
    const double itl_p95 = has_itl ? percentile_ms(itl_samples_ns, 0.95) : 0.0;

    std::ostringstream os;
    os << "{\"backend\":\"" << json_escape(model.effective_backend) << "\""
       << ",\"position\":" << sess.position()
       << ",\"context_len\":" << ctx_limit
       << ",\"generated\":" << decode_tokens
       << ",\"prefill_tokens\":" << prefill_tokens
       << ",\"prefill_ns\":" << prefill_ns
       << ",\"decode_ns\":" << decode_ns
       << ",\"ttft_ns\":" << ttft_ns
       << ",\"prefill_tok_s\":" << prefill_tok_s
       << ",\"decode_tok_s\":" << decode_tok_s
       << ",\"itl_p50_ms\":";
    if (has_itl) os << itl_p50; else os << "null";
    os << ",\"itl_p95_ms\":";
    if (has_itl) os << itl_p95; else os << "null";
    os << ",\"cancelled\":" << (cancelled ? "true" : "false")
       << ",\"cancel_outcome\":";
    if (cancel_outcome) os << "\"" << cancel_outcome << "\""; else os << "null";
    os << ",\"cancel_assistant_tokens\":" << (cancelled ? decode_tokens : 0)
       << ",\"context_exhausted\":" << (context_exhausted ? "true" : "false")
       << ",\"history_reset\":false"
       << ",\"kv_cache_bytes\":" << sess.kv_cache_bytes()
       << ",\"scratch_bytes\":" << sess.scratch_bytes()
       << ",\"weight_bytes\":" << model.file.info().weight_bytes
       << ",\"execution_provenance\":"
       << build_provenance_json(sess.backend(), model.effective_backend, model.active_kernel,
                                sess.cpu_ops().load(std::memory_order_relaxed))
       << "}";
    return new_java_string_utf8(env, os.str());
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeCancel(JNIEnv*, jclass, jlong handle) {
    auto entry = get_session(handle);
    if (entry && entry->session) {
        entry->session->request_cancel();
    }
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeSetThinking(
    JNIEnv*, jclass, jlong handle, jboolean enabled) {
    auto entry = get_session(handle);
    if (entry) entry->thinking.store(enabled == JNI_TRUE, std::memory_order_release);
}

JNIEXPORT jboolean JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeGetThinking(JNIEnv*, jclass, jlong handle) {
    auto entry = get_session(handle);
    return (entry && entry->thinking.load(std::memory_order_acquire)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeSetTemplateHistory(
    JNIEnv*, jclass, jlong handle, jboolean enabled) {
    auto entry = get_session(handle);
    if (entry) entry->template_history.store(enabled == JNI_TRUE, std::memory_order_release);
}

JNIEXPORT jboolean JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeGetTemplateHistory(
    JNIEnv*, jclass, jlong handle) {
    auto entry = get_session(handle);
    return (entry && entry->template_history.load(std::memory_order_acquire)) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeReset(JNIEnv*, jclass, jlong handle) {
    auto entry = get_session(handle);
    if (entry && entry->session) entry->session->reset();
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeStats(JNIEnv* env, jclass, jlong handle) {
    auto entry = get_session(handle);
    if (!entry || !entry->session || !entry->model) {
        return new_java_string_utf8(
            env, "{\"backend\":\"aarch64\",\"position\":0,\"context_len\":0,"
                 "\"kv_cache_bytes\":0,\"scratch_bytes\":0,\"weight_bytes\":0}");
    }
    const auto& sess = *entry->session;
    const auto& model = *entry->model;
    std::ostringstream os;
    os << "{\"backend\":\"" << json_escape(model.effective_backend) << "\""
       << ",\"position\":" << sess.position()
       << ",\"context_len\":" << sess.context_len()
       << ",\"kv_cache_bytes\":" << sess.kv_cache_bytes()
       << ",\"scratch_bytes\":" << sess.scratch_bytes()
       << ",\"weight_bytes\":" << model.file.info().weight_bytes
       << ",\"execution_provenance\":"
       << build_provenance_json(sess.backend(), model.effective_backend, model.active_kernel,
                                entry->session->cpu_ops().load(std::memory_order_relaxed))
       << "}";
    return new_java_string_utf8(env, os.str());
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeMetrics(JNIEnv* env, jclass, jlong handle) {
    auto entry = get_session(handle);
    std::string req_backend = "aarch64";
    std::string eff_backend = munch::kernels::has_neon_dotprod()
        ? "aarch64-neon-dotprod"
        : (munch::kernels::has_asimd() ? "aarch64-asimd" : "aarch64");
    std::string active_kernel = munch::kernels::has_neon_dotprod()
        ? "SDOT ready (no model loaded)"
        : (munch::kernels::has_asimd() ? "ASIMD ready (no model loaded)" : "scalar");
    int workers = g_pool.worker_count();
    int ctx = 0;
    int pos = 0;
    bool active = false;
    uint64_t cpu_ops = 0;
    if (entry && entry->session && entry->model) {
        active = true;
        req_backend = entry->session->backend();
        eff_backend = entry->model->effective_backend;
        active_kernel = entry->model->active_kernel;
        workers = entry->session->workers();
        ctx = entry->session->context_len();
        pos = entry->session->position();
        cpu_ops = entry->session->cpu_ops().load(std::memory_order_relaxed);
    }
    std::ostringstream os;
    os << "{\"session_active\":" << (active ? "true" : "false")
       << ",\"backend\":\"" << json_escape(eff_backend) << "\""
       << ",\"pool_mode\":\"" << munch::AffinityPool::kPoolMode << "\""
       << ",\"active_kernel_path\":\"" << json_escape(active_kernel) << "\""
       << ",\"isa\":" << build_isa_json()
       << ",\"workers\":" << workers
       << ",\"position\":" << pos
       << ",\"context_len\":" << ctx
       << ",\"inference\":{\"active_workers\":" << (active ? workers : 0)
       << ",\"context_used\":" << pos
       << ",\"context_limit\":" << ctx
       << ",\"generated_tokens\":0}"
       << ",\"memory\":{}"
       << ",\"cpus\":" << build_cpus_json()
       << ",\"affinity_mask\":" << g_pool.affinity_mask()
       << ",\"execution_provenance\":"
       << build_provenance_json(req_backend, eff_backend, active_kernel, cpu_ops)
       << "}";
    return new_java_string_utf8(env, os.str());
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeRunBenchmark(
    JNIEnv* env, jclass, jlong model_handle, jint context_len, jint workers, jstring backend_j,
    jint prompt_tokens_n, jint output_tokens_n, jint warmup_runs, jint measured_runs,
    jfloat temperature, jint top_k, jfloat top_p, jlong seed, jboolean stop_at_eos,
    jobject thermal_provider, jstring device_label_j, jstring hw_variant_j, jstring firmware_j,
    jboolean is_emulator, jlong system_avail_bytes) {
    g_bench_cancel.store(false, std::memory_order_release);

    auto model = get_model(model_handle);
    if (!model) {
        throw_illegal_state(env, "Benchmark failed: model handle not loaded");
        return env->NewStringUTF("{\"failure\":\"model not loaded\"}");
    }

    const std::string req_backend = jstring_to_std(env, backend_j);
    const std::string device_label = jstring_to_std(env, device_label_j);
    const std::string hw_variant = jstring_to_std(env, hw_variant_j);
    const std::string firmware = jstring_to_std(env, firmware_j);

    const int64_t init_t0 = now_ns();
    munch::InferenceSession sess;
    std::string err;
    if (!sess.init(model.get(), context_len, workers, req_backend, &err)) {
        std::ostringstream fail;
        fail << "{\"failure\":\"" << json_escape(err) << "\"}";
        return new_java_string_utf8(env, fail.str());
    }
    const int64_t init_ns = std::max<int64_t>(0, now_ns() - init_t0);
    g_pool.resize(sess.workers());

    jmethodID temp_mid = nullptr;
    if (thermal_provider != nullptr) {
        jclass cls = env->GetObjectClass(thermal_provider);
        if (cls) {
            temp_mid = env->GetMethodID(cls, "batteryTempMillicelsius", "()I");
            env->DeleteLocalRef(cls);
        }
    }
    auto read_temp_mc = [&]() -> int32_t {
        if (!thermal_provider || !temp_mid) return -1;
        return static_cast<int32_t>(env->CallIntMethod(thermal_provider, temp_mid));
    };

    const int32_t p_count = std::max(1, std::min<int32_t>(prompt_tokens_n, sess.context_len() - 1));
    const int32_t o_count = std::max(1, std::min<int32_t>(output_tokens_n, sess.context_len() - p_count));
    std::vector<int32_t> prompt_ids(static_cast<size_t>(p_count),
                                    model->tokenizer.bos_id() >= 0 ? model->tokenizer.bos_id() : 1);
    for (int32_t i = 1; i < p_count; ++i) {
        prompt_ids[static_cast<size_t>(i)] = 100 + (i % std::max(1, model->file.info().vocab_size - 100));
    }

    auto execute_one = [&](int64_t& prefill_ns, int64_t& ttft_ns,
                           std::vector<int64_t>& lat_ns, bool& run_cancelled) {
        sess.reset();
        run_cancelled = false;
        lat_ns.clear();
        munch::XorShift64 rng(static_cast<uint64_t>(seed));
        const int64_t pf_t0 = now_ns();
        for (int32_t i = 0; i < p_count; ++i) {
            if (g_bench_cancel.load(std::memory_order_acquire)) {
                run_cancelled = true;
                return;
            }
            if (!sess.forward(prompt_ids[static_cast<size_t>(i)], i, (i + 1 == p_count), g_pool)) {
                run_cancelled = true;
                return;
            }
        }
        prefill_ns = std::max<int64_t>(0, now_ns() - pf_t0);
        int64_t step_start = now_ns();
        for (int32_t s = 0; s < o_count; ++s) {
            if (g_bench_cancel.load(std::memory_order_acquire)) {
                run_cancelled = true;
                return;
            }
            const int32_t tok_id = sess.sample(temperature, top_k, top_p, rng);
            const int64_t tok_done = now_ns();
            if (s == 0) ttft_ns = std::max<int64_t>(0, tok_done - pf_t0);
            lat_ns.push_back(std::max<int64_t>(0, tok_done - step_start));
            step_start = tok_done;
            if (stop_at_eos == JNI_TRUE && model->tokenizer.is_eos(tok_id)) break;
            if (s + 1 < o_count && sess.position() < sess.context_len()) {
                sess.forward(tok_id, sess.position(), true, g_pool);
            }
        }
    };

    bool cancelled = false;
    for (int32_t w = 0; w < std::max(0, warmup_runs); ++w) {
        int64_t pf = 0, ttft = 0;
        std::vector<int64_t> lats;
        execute_one(pf, ttft, lats, cancelled);
        if (cancelled) break;
    }

    std::ostringstream runs_os;
    runs_os << "[";
    const int32_t n_meas = std::max(1, measured_runs);
    int32_t emitted = 0;
    if (!cancelled) {
        for (int32_t r = 0; r < n_meas; ++r) {
            const int32_t t_start = read_temp_mc();
            const int64_t cpu_start = read_cpu_khz(7);
            int64_t pf = 0, ttft = 0;
            std::vector<int64_t> lats;
            bool rc = false;
            execute_one(pf, ttft, lats, rc);
            const int32_t t_end = read_temp_mc();
            const int64_t cpu_end = read_cpu_khz(7);
            if (emitted > 0) runs_os << ",";
            runs_os << "{\"prefill_ns\":" << pf
                    << ",\"ttft_ns\":" << ttft
                    << ",\"token_latencies_ns\":[";
            for (size_t j = 0; j < lats.size(); ++j) {
                if (j > 0) runs_os << ",";
                runs_os << lats[j];
            }
            runs_os << "],\"temperature_start_mc\":";
            if (t_start >= 0) runs_os << t_start; else runs_os << "null";
            runs_os << ",\"temperature_end_mc\":";
            if (t_end >= 0) runs_os << t_end; else runs_os << "null";
            runs_os << ",\"cpu_khz_start\":";
            if (cpu_start >= 0) runs_os << cpu_start; else runs_os << "null";
            runs_os << ",\"cpu_khz_end\":";
            if (cpu_end >= 0) runs_os << cpu_end; else runs_os << "null";
            runs_os << ",\"cancelled\":" << (rc ? "true" : "false") << "}";
            ++emitted;
            if (rc) {
                cancelled = true;
                break;
            }
        }
    }
    runs_os << "]";

    std::ostringstream os;
    os << "{\"schema_version\":1"
       << ",\"device\":\"" << json_escape(device_label) << "\""
       << ",\"hardware_variant\":\"" << json_escape(hw_variant) << "\""
       << ",\"boot_env\":\"" << (is_emulator == JNI_TRUE ? "android-emulator" : "android-device") << "\""
       << ",\"firmware\":\"" << json_escape(firmware) << "\""
       << ",\"backend\":\"" << json_escape(model->effective_backend) << "\""
       << ",\"model_arch\":\"" << json_escape(model->file.info().architecture) << "\""
       << ",\"quantization\":\"" << json_escape(model->file.info().quantization) << "\""
       << ",\"engine_init_ns\":" << init_ns
       << ",\"model_load_ns\":" << model->load_ns
       << ",\"weight_bytes\":" << model->file.info().weight_bytes
       << ",\"kv_cache_bytes\":" << sess.kv_cache_bytes()
       << ",\"scratch_bytes\":" << sess.scratch_bytes()
       << ",\"system_available_bytes\":" << system_avail_bytes
       << ",\"evidence\":\"" << (is_emulator == JNI_TRUE ? "emulator" : "on-device") << "\""
       << ",\"failure\":" << (cancelled ? "\"cancelled\"" : "null")
       << ",\"config\":{"
       << "\"prompt_tokens\":[";
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        if (i > 0) os << ",";
        os << prompt_ids[i];
    }
    os << "],\"output_tokens\":" << o_count
       << ",\"context_len\":" << sess.context_len()
       << ",\"workers\":" << sess.workers()
       << ",\"warmup_runs\":" << std::max(0, warmup_runs)
       << ",\"measured_runs\":" << n_meas
       << ",\"stop_at_eos\":" << (stop_at_eos == JNI_TRUE ? "true" : "false")
       << ",\"ui_enabled\":false"
       << ",\"sampler\":{\"temperature\":" << temperature
       << ",\"top_k\":" << top_k
       << ",\"top_p\":" << top_p
       << ",\"seed\":" << seed << "}}"
       << ",\"runs\":" << runs_os.str()
       << ",\"execution_provenance\":"
       << build_provenance_json(req_backend, model->effective_backend, model->active_kernel,
                                sess.cpu_ops().load(std::memory_order_relaxed))
       << "}";
    return new_java_string_utf8(env, os.str());
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeCancelBenchmark(JNIEnv*, jclass) {
    g_bench_cancel.store(true, std::memory_order_release);
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeSetAffinityMask(JNIEnv*, jclass, jlong mask) {
    g_pool.set_affinity_mask(static_cast<uint64_t>(mask));
    LOGI("Updated SM8250-AC worker affinity mask to 0x%llx",
         static_cast<unsigned long long>(g_pool.affinity_mask()));
}

} // extern "C"
