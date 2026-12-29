#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>

#include "affinity_pool.hpp"
#include "neon_kernels.hpp"
#include "vulkan_backend.hpp"

#define LOG_TAG "munch_engine"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)

namespace {

struct ModelEntry {
    std::string path;
    std::string backend;
};

struct SessionEntry {
    int64_t model_handle = 0;
    int32_t context_len = 512;
    int32_t workers = 4;
    std::string backend = "aarch64";
    std::atomic<bool> cancel_requested{false};
};

std::mutex g_state_mutex;
std::atomic<int64_t> g_next_handle{1};
std::unordered_map<int64_t, ModelEntry> g_models;
std::unordered_map<int64_t, std::shared_ptr<SessionEntry>> g_sessions;
munch::AffinityPool g_pool(4, 0xF0ULL);
std::atomic<bool> g_bench_cancel{false};

std::string json_escape(const std::string& input) {
    std::string out;
    out.reserve(input.size() + 8);
    for (char c : input) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out.push_back(c); break;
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

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModel(
    JNIEnv* env, jclass, jstring path) {
    const std::string p = jstring_to_std(env, path);
    const int64_t h = g_next_handle.fetch_add(1);
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_models[h] = ModelEntry{p, "aarch64"};
    LOGI("Opened model handle %lld (%s)", static_cast<long long>(h), p.c_str());
    return h;
}

JNIEXPORT jlong JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModelWithBackend(
    JNIEnv* env, jclass, jstring path, jstring backend) {
    const std::string p = jstring_to_std(env, path);
    const std::string b = jstring_to_std(env, backend);
    const int64_t h = g_next_handle.fetch_add(1);
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_models[h] = ModelEntry{p, b.empty() ? "aarch64" : b};
    return h;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeFreeModel(JNIEnv*, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_models.erase(handle);
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeModelInfo(JNIEnv* env, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    auto it = g_models.find(handle);
    if (it == g_models.end()) {
        throw_illegal_state(env, "Unknown model handle");
        return env->NewStringUTF("{}");
    }
    const std::string& p = it->second.path;
    const auto slash = p.find_last_of('/');
    const std::string name = (slash == std::string::npos) ? p : p.substr(slash + 1);
    std::ostringstream os;
    os << "{\"name\":\"" << json_escape(name) << "\""
       << ",\"path\":\"" << json_escape(p) << "\""
       << ",\"quantization\":\"unknown\",\"vocab_size\":0,\"add_bos\":false"
       << ",\"weight_bytes\":0,\"file_bytes\":0,\"load_ns\":0"
       << ",\"config\":{\"dim\":0,\"hidden_dim\":0,\"n_layers\":0,\"n_heads\":0,\"n_kv_heads\":0,\"max_seq_len\":512}"
       << ",\"chat_template\":\"raw\",\"qwen35\":false}";
    return env->NewStringUTF(os.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeBackendCapabilities(JNIEnv* env, jclass) {
    const auto vk = munch::probe_vulkan_runtime();
    std::ostringstream os;
    os << "{\"backends\":[\"aarch64\"";
    if (vk.available) os << ",\"vulkan\"";
    os << ",\"scalar\"],\"accelerator_device_class\":null"
       << ",\"neon_dotprod\":" << (munch::kernels::has_neon_dotprod() ? "true" : "false")
       << ",\"fp16\":" << (munch::kernels::has_fp16() ? "true" : "false")
       << ",\"vulkan_api\":\"" << json_escape(vk.device_name) << "\"}";
    return env->NewStringUTF(os.str().c_str());
}

JNIEXPORT jintArray JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeTokenize(
    JNIEnv* env, jclass, jlong, jstring, jboolean) {
    return env->NewIntArray(0);
}

JNIEXPORT jlong JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeCreateSession(
    JNIEnv* env, jclass, jlong model, jint context_len, jint workers, jstring backend) {
    const std::string b = jstring_to_std(env, backend);
    std::lock_guard<std::mutex> lock(g_state_mutex);
    if (g_models.find(model) == g_models.end()) {
        throw_illegal_state(env, "Cannot create session: model handle not loaded");
        return 0L;
    }
    const int64_t sh = g_next_handle.fetch_add(1);
    auto session = std::make_shared<SessionEntry>();
    session->model_handle = model;
    session->context_len = context_len > 0 ? context_len : 512;
    session->workers = workers > 0 ? workers : 4;
    session->backend = b.empty() ? "aarch64" : b;
    g_pool.resize(session->workers);
    g_sessions[sh] = std::move(session);
    return sh;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeFreeSession(JNIEnv*, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    g_sessions.erase(handle);
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeGenerate(
    JNIEnv* env, jclass, jlong, jstring, jint, jfloat, jint, jfloat, jlong, jboolean, jobject) {
    throw_illegal_state(
        env,
        "libmunch_engine.so kernel/affinity layer is active, but the full GGUF transformer "
        "graph executor is not yet linked. Supply libbmllm_android.so or integrate the "
        "transformer forward pass to run token generation.");
    return env->NewStringUTF("{}");
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeCancel(JNIEnv*, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    auto it = g_sessions.find(handle);
    if (it != g_sessions.end()) {
        it->second->cancel_requested.store(true, std::memory_order_release);
    }
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeSetThinking(JNIEnv*, jclass, jlong, jboolean) {}

JNIEXPORT jboolean JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeGetThinking(JNIEnv*, jclass, jlong) {
    return JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeSetTemplateHistory(
    JNIEnv*, jclass, jlong, jboolean) {}

JNIEXPORT jboolean JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeGetTemplateHistory(JNIEnv*, jclass, jlong) {
    return JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeReset(JNIEnv*, jclass, jlong) {}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeStats(JNIEnv* env, jclass, jlong handle) {
    std::lock_guard<std::mutex> lock(g_state_mutex);
    auto it = g_sessions.find(handle);
    const std::string backend = (it != g_sessions.end()) ? it->second->backend : "aarch64";
    const int ctx = (it != g_sessions.end()) ? it->second->context_len : 0;
    std::ostringstream os;
    os << "{\"backend\":\"" << json_escape(backend) << "\""
       << ",\"position\":0,\"context_len\":" << ctx
       << ",\"kv_cache_bytes\":0,\"scratch_bytes\":0,\"weight_bytes\":0}";
    return env->NewStringUTF(os.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeMetrics(JNIEnv* env, jclass, jlong handle) {
    std::string backend = "aarch64";
    int workers = g_pool.worker_count();
    int ctx = 0;
    bool active = false;
    {
        std::lock_guard<std::mutex> lock(g_state_mutex);
        auto it = g_sessions.find(handle);
        if (it != g_sessions.end()) {
            active = true;
            backend = it->second->backend;
            workers = it->second->workers;
            ctx = it->second->context_len;
        }
    }
    std::ostringstream os;
    os << "{\"session_active\":" << (active ? "true" : "false")
       << ",\"backend\":\"" << json_escape(backend) << "\""
       << ",\"workers\":" << workers
       << ",\"position\":0,\"context_len\":" << ctx
       << ",\"inference\":{\"active_workers\":" << (active ? workers : 0)
       << ",\"context_used\":0,\"context_limit\":" << ctx << ",\"generated_tokens\":0}"
       << ",\"memory\":{}"
       << ",\"cpus\":" << build_cpus_json()
       << ",\"affinity_mask\":" << g_pool.affinity_mask()
       << "}";
    return env->NewStringUTF(os.str().c_str());
}

JNIEXPORT jstring JNICALL
Java_org_baremetal_llm_engine_NativeBridge_nativeRunBenchmark(
    JNIEnv* env, jclass, jlong, jint, jint, jstring, jint, jint, jint, jint,
    jfloat, jint, jfloat, jlong, jboolean, jobject, jstring, jstring, jstring, jboolean, jlong) {
    g_bench_cancel.store(false, std::memory_order_release);
    throw_illegal_state(
        env,
        "Full GGUF benchmark execution requires libbmllm_android.so or the linked transformer "
        "graph executor in libmunch_engine.so.");
    return env->NewStringUTF("{}");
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
