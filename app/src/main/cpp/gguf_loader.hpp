#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace munch {

enum class GgmlType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
};

inline bool ggml_type_info(uint32_t type, size_t* block_size, size_t* type_bytes) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:  *block_size = 1;   *type_bytes = 4;   return true;
        case GgmlType::F16:  *block_size = 1;   *type_bytes = 2;   return true;
        case GgmlType::BF16: *block_size = 1;   *type_bytes = 2;   return true;
        case GgmlType::Q4_0: *block_size = 32;  *type_bytes = 18;  return true;
        case GgmlType::Q4_1: *block_size = 32;  *type_bytes = 20;  return true;
        case GgmlType::Q5_0: *block_size = 32;  *type_bytes = 22;  return true;
        case GgmlType::Q5_1: *block_size = 32;  *type_bytes = 24;  return true;
        case GgmlType::Q8_0: *block_size = 32;  *type_bytes = 34;  return true;
        case GgmlType::Q8_1: *block_size = 32;  *type_bytes = 36;  return true;
        case GgmlType::Q2_K: *block_size = 256; *type_bytes = 84;  return true;
        case GgmlType::Q3_K: *block_size = 256; *type_bytes = 110; return true;
        case GgmlType::Q4_K: *block_size = 256; *type_bytes = 144; return true;
        case GgmlType::Q5_K: *block_size = 256; *type_bytes = 176; return true;
        case GgmlType::Q6_K: *block_size = 256; *type_bytes = 210; return true;
        case GgmlType::Q8_K: *block_size = 256; *type_bytes = 292; return true;
        default: return false;
    }
}

inline const char* ggml_type_name(uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:  return "F32";
        case GgmlType::F16:  return "F16";
        case GgmlType::BF16: return "BF16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        default: return "UNKNOWN";
    }
}

struct GgufTensor {
    std::string name;
    std::vector<int64_t> dims; // GGUF order: dims[0] = inner (cols), dims[1] = rows
    uint32_t type = 0;
    uint64_t offset = 0;       // Relative to tensor data start
    const uint8_t* data = nullptr;
    size_t n_bytes = 0;

    int64_t ne(size_t i) const { return (i < dims.size()) ? dims[i] : 1; }
    size_t row_bytes() const {
        size_t bs = 1, tb = 0;
        if (!ggml_type_info(type, &bs, &tb) || dims.empty()) return 0;
        const size_t cols = static_cast<size_t>(dims[0]);
        if (cols % bs != 0) return 0;
        return (cols / bs) * tb;
    }
    const uint8_t* row_ptr(size_t row) const {
        return data + row * row_bytes();
    }
};

struct GgufModelInfo {
    std::string path;
    std::string name;
    std::string architecture = "llama";
    std::string quantization = "unknown";
    std::string chat_template_kind = "raw";
    std::string chat_template_raw;
    std::string license_name;
    std::string license_link;
    std::string tokenizer_model;

    uint32_t gguf_version = 0;
    uint64_t tensor_count = 0;
    uint64_t file_bytes = 0;
    uint64_t weight_bytes = 0;
    int64_t load_ns = 0;

    int32_t dim = 0;
    int32_t hidden_dim = 0;
    int32_t n_layers = 0;
    int32_t n_heads = 0;
    int32_t n_kv_heads = 0;
    int32_t head_dim = 0;
    int32_t max_seq_len = 2048;
    int32_t vocab_size = 0;
    int32_t rope_dim = 0;
    int32_t v_head_dim = 0;
    int32_t full_attention_interval = 4;
    int32_t ssm_conv_kernel = 0;
    int32_t ssm_state_size = 0;
    int32_t ssm_group_count = 0;
    int32_t ssm_time_step_rank = 0;
    int32_t ssm_inner_size = 0;
    float rms_norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;

    bool has_bos = false;
    bool has_eos = false;
    int32_t bos_id = 1;
    int32_t eos_id = 2;
    bool add_bos = false;
    bool qwen35 = false;
    bool neox_rope = false;
};

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile() { close(); }

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    GgufFile(GgufFile&& other) noexcept { move_from(std::move(other)); }
    GgufFile& operator=(GgufFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(std::move(other));
        }
        return *this;
    }

    void close() {
#if defined(__linux__) || defined(__ANDROID__)
        if (base_ != nullptr && file_size_ > 0) {
            munmap(const_cast<uint8_t*>(base_), file_size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
        }
#endif
        base_ = nullptr;
        file_size_ = 0;
        fd_ = -1;
        data_offset_ = 0;
        tensors_.clear();
        tensor_index_.clear();
        tokens_.clear();
        scores_.clear();
        token_types_.clear();
        merges_.clear();
    }

    bool open(const std::string& path, std::string* err) {
        close();
#if defined(__linux__) || defined(__ANDROID__)
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            if (err) *err = "Failed to open GGUF file: " + path;
            return false;
        }
        struct stat st{};
        if (fstat(fd_, &st) != 0 || st.st_size < 24) {
            if (err) *err = "Invalid or empty GGUF file: " + path;
            close();
            return false;
        }
        if (static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            if (err) *err = "GGUF file too large to mmap on this 32-bit ABI";
            close();
            return false;
        }
        file_size_ = static_cast<size_t>(st.st_size);
        void* mapped = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED) {
            if (err) *err = "mmap failed for GGUF file (insufficient virtual address space or permission)";
            close();
            return false;
        }
        base_ = static_cast<const uint8_t*>(mapped);
        // MADV_SEQUENTIAL causes Linux to drop behind recently read layers on >4 GB
        // models, thrashing back to flash storage every token. Keep pages hot instead.
        madvise(mapped, file_size_, MADV_NORMAL);
#if defined(MADV_HUGEPAGE)
        madvise(mapped, file_size_, MADV_HUGEPAGE);
#endif
        {
            uint64_t avail_bytes = 0;
            FILE* mf = std::fopen("/proc/meminfo", "r");
            if (mf) {
                char line[128];
                unsigned long long kb = 0;
                while (std::fgets(line, sizeof(line), mf)) {
                    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                        avail_bytes = static_cast<uint64_t>(kb) * 1024ULL;
                        break;
                    }
                }
                std::fclose(mf);
            }
            constexpr uint64_t kHeadroom = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB
            if (avail_bytes >= static_cast<uint64_t>(file_size_) + kHeadroom) {
                madvise(mapped, file_size_, MADV_WILLNEED);
            }
        }
#else
        (void)path;
        if (err) *err = "mmap GGUF loader is only supported on Android/Linux";
        return false;
#endif

        info_ = GgufModelInfo{};
        info_.path = path;
        const auto slash = path.find_last_of('/');
        info_.name = (slash == std::string::npos) ? path : path.substr(slash + 1);
        info_.file_bytes = static_cast<uint64_t>(file_size_);

        if (!parse(err)) {
            close();
            return false;
        }
        return true;
    }

    const GgufModelInfo& info() const { return info_; }
    const GgufTensor* find_tensor(const std::string& name) const {
        auto it = tensor_index_.find(name);
        if (it == tensor_index_.end()) return nullptr;
        return &tensors_[it->second];
    }
    const std::vector<std::string>& tokens() const { return tokens_; }
    const std::vector<float>& scores() const { return scores_; }
    const std::vector<int32_t>& token_types() const { return token_types_; }
    const std::vector<std::string>& merges() const { return merges_; }
    const std::vector<GgufTensor>& tensors() const { return tensors_; }

private:
    enum GgufValType : uint32_t {
        VAL_UINT8 = 0,
        VAL_INT8 = 1,
        VAL_UINT16 = 2,
        VAL_INT16 = 3,
        VAL_UINT32 = 4,
        VAL_INT32 = 5,
        VAL_FLOAT32 = 6,
        VAL_BOOL = 7,
        VAL_STRING = 8,
        VAL_ARRAY = 9,
        VAL_UINT64 = 10,
        VAL_INT64 = 11,
        VAL_FLOAT64 = 12,
    };

    void move_from(GgufFile&& o) noexcept {
        fd_ = o.fd_;
        base_ = o.base_;
        file_size_ = o.file_size_;
        data_offset_ = o.data_offset_;
        info_ = std::move(o.info_);
        tensors_ = std::move(o.tensors_);
        tensor_index_ = std::move(o.tensor_index_);
        tokens_ = std::move(o.tokens_);
        scores_ = std::move(o.scores_);
        token_types_ = std::move(o.token_types_);
        merges_ = std::move(o.merges_);
        o.fd_ = -1;
        o.base_ = nullptr;
        o.file_size_ = 0;
        o.data_offset_ = 0;
    }

    template <typename T>
    bool read_pod(size_t& pos, T& out) const {
        if (pos > file_size_ || sizeof(T) > file_size_ - pos) return false;
        std::memcpy(&out, base_ + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(size_t& pos, std::string& out) const {
        uint64_t len = 0;
        if (!read_pod(pos, len)) return false;
        if (len > file_size_ - pos) return false;
        out.assign(reinterpret_cast<const char*>(base_ + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool skip_string(size_t& pos) const {
        uint64_t len = 0;
        if (!read_pod(pos, len)) return false;
        if (len > file_size_ - pos) return false;
        pos += static_cast<size_t>(len);
        return true;
    }

    static size_t scalar_size(uint32_t vt) {
        switch (vt) {
            case VAL_UINT8:
            case VAL_INT8:
            case VAL_BOOL:    return 1;
            case VAL_UINT16:
            case VAL_INT16:   return 2;
            case VAL_UINT32:
            case VAL_INT32:
            case VAL_FLOAT32: return 4;
            case VAL_UINT64:
            case VAL_INT64:
            case VAL_FLOAT64: return 8;
            default:          return 0;
        }
    }

    bool skip_value(size_t& pos, uint32_t vt) const {
        if (vt == VAL_STRING) return skip_string(pos);
        if (vt == VAL_ARRAY) {
            uint32_t elem_type = 0;
            uint64_t count = 0;
            if (!read_pod(pos, elem_type) || !read_pod(pos, count)) return false;
            if (elem_type == VAL_STRING) {
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_string(pos)) return false;
                }
                return true;
            }
            if (elem_type == VAL_ARRAY) {
                for (uint64_t i = 0; i < count; ++i) {
                    if (!skip_value(pos, VAL_ARRAY)) return false;
                }
                return true;
            }
            const size_t sz = scalar_size(elem_type);
            if (sz == 0 || count > (file_size_ - pos) / sz) return false;
            pos += static_cast<size_t>(count) * sz;
            return true;
        }
        const size_t sz = scalar_size(vt);
        if (sz == 0 || sz > file_size_ - pos) return false;
        pos += sz;
        return true;
    }

    bool read_num_as_i64(size_t& pos, uint32_t vt, int64_t& out) const {
        switch (vt) {
            case VAL_UINT8:  { uint8_t v;  if (!read_pod(pos, v)) return false; out = v; return true; }
            case VAL_INT8:   { int8_t v;   if (!read_pod(pos, v)) return false; out = v; return true; }
            case VAL_UINT16: { uint16_t v; if (!read_pod(pos, v)) return false; out = v; return true; }
            case VAL_INT16:  { int16_t v;  if (!read_pod(pos, v)) return false; out = v; return true; }
            case VAL_UINT32: { uint32_t v; if (!read_pod(pos, v)) return false; out = v; return true; }
            case VAL_INT32:  { int32_t v;  if (!read_pod(pos, v)) return false; out = v; return true; }
            case VAL_UINT64: { uint64_t v; if (!read_pod(pos, v)) return false; out = static_cast<int64_t>(v); return true; }
            case VAL_INT64:  { int64_t v;  if (!read_pod(pos, v)) return false; out = v; return true; }
            default: return false;
        }
    }

    bool read_num_as_f32(size_t& pos, uint32_t vt, float& out) const {
        if (vt == VAL_FLOAT32) return read_pod(pos, out);
        if (vt == VAL_FLOAT64) {
            double d = 0.0;
            if (!read_pod(pos, d)) return false;
            out = static_cast<float>(d);
            return true;
        }
        return false;
    }

    static std::string to_lower(std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        return s;
    }

    static std::string quant_label_from_file_type(int64_t ft, const std::string& filename) {
        switch (ft) {
            case 0:  return "F32";
            case 1:  return "F16";
            case 2:  return "Q4_0";
            case 3:  return "Q4_1";
            case 7:  return "Q8_0";
            case 8:  return "Q8_1";
            case 10: return "Q2_K";
            case 11: return "Q3_K_S";
            case 12: return "Q3_K_M";
            case 13: return "Q3_K_L";
            case 14: return "Q4_K_S";
            case 15: return "Q4_K_M";
            case 16: return "Q5_K_S";
            case 17: return "Q5_K_M";
            case 18: return "Q6_K";
            case 30: return "BF16";
            default: break;
        }
        std::string up = filename;
        std::transform(up.begin(), up.end(), up.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });
        const char* known[] = {"Q4_K_M", "Q4_K_S", "Q5_K_M", "Q5_K_S", "Q6_K", "Q8_0", "Q4_0", "Q4_1", "Q3_K", "Q2_K", "BF16", "F16", "F32"};
        for (const char* k : known) {
            if (up.find(k) != std::string::npos) return k;
        }
        return "unknown";
    }

    bool parse(std::string* err) {
        size_t pos = 0;
        uint32_t magic = 0;
        uint32_t version = 0;
        uint64_t tensor_count = 0;
        uint64_t kv_count = 0;
        if (!read_pod(pos, magic) || !read_pod(pos, version) ||
            !read_pod(pos, tensor_count) || !read_pod(pos, kv_count)) {
            if (err) *err = "Truncated GGUF header";
            return false;
        }
        if (magic != 0x46554747u) {
            if (err) *err = "Not a valid GGUF file (bad magic header)";
            return false;
        }
        if (version < 2 || version > 3) {
            if (err) *err = "Unsupported GGUF version " + std::to_string(version);
            return false;
        }
        info_.gguf_version = version;
        info_.tensor_count = tensor_count;

        uint64_t alignment = 32;
        int64_t file_type = -1;
        std::unordered_map<std::string, int64_t> kv_int;
        std::unordered_map<std::string, float> kv_flt;

        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!read_string(pos, key) || !read_pod(pos, vt)) {
                if (err) *err = "Truncated GGUF KV header";
                return false;
            }
            if (key == "tokenizer.ggml.tokens" && vt == VAL_ARRAY) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!read_pod(pos, et) || !read_pod(pos, cnt) || et != VAL_STRING || cnt > 1000000ULL) {
                    if (err) *err = "Invalid tokenizer.ggml.tokens array";
                    return false;
                }
                tokens_.resize(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_string(pos, tokens_[static_cast<size_t>(j)])) {
                        if (err) *err = "Truncated tokenizer token string";
                        return false;
                    }
                }
                continue;
            }
            if (key == "tokenizer.ggml.scores" && vt == VAL_ARRAY) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!read_pod(pos, et) || !read_pod(pos, cnt) || et != VAL_FLOAT32 || cnt > 1000000ULL) {
                    if (err) *err = "Invalid tokenizer.ggml.scores array";
                    return false;
                }
                scores_.resize(static_cast<size_t>(cnt));
                if (cnt * sizeof(float) > file_size_ - pos) return false;
                if (cnt > 0) {
                    std::memcpy(scores_.data(), base_ + pos, static_cast<size_t>(cnt) * sizeof(float));
                }
                pos += static_cast<size_t>(cnt) * sizeof(float);
                continue;
            }
            if (key == "tokenizer.ggml.token_type" && vt == VAL_ARRAY) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!read_pod(pos, et) || !read_pod(pos, cnt) || et != VAL_INT32 || cnt > 1000000ULL) {
                    if (err) *err = "Invalid tokenizer.ggml.token_type array";
                    return false;
                }
                token_types_.resize(static_cast<size_t>(cnt));
                if (cnt * sizeof(int32_t) > file_size_ - pos) return false;
                if (cnt > 0) {
                    std::memcpy(token_types_.data(), base_ + pos, static_cast<size_t>(cnt) * sizeof(int32_t));
                }
                pos += static_cast<size_t>(cnt) * sizeof(int32_t);
                continue;
            }
            if (key == "tokenizer.ggml.merges" && vt == VAL_ARRAY) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!read_pod(pos, et) || !read_pod(pos, cnt) || et != VAL_STRING || cnt > 1500000ULL) {
                    if (err) *err = "Invalid tokenizer.ggml.merges array";
                    return false;
                }
                merges_.resize(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!read_string(pos, merges_[static_cast<size_t>(j)])) {
                        if (err) *err = "Truncated tokenizer merge string";
                        return false;
                    }
                }
                continue;
            }
            if (vt == VAL_STRING) {
                std::string val;
                if (!read_string(pos, val)) return false;
                if (key == "general.architecture") info_.architecture = to_lower(val);
                else if (key == "general.license.name" || (key == "general.license" && info_.license_name.empty()))
                    info_.license_name = val;
                else if (key == "general.license.link") info_.license_link = val;
                else if (key == "tokenizer.ggml.model") info_.tokenizer_model = to_lower(val);
                else if (key == "tokenizer.chat_template") info_.chat_template_raw = val;
                continue;
            }
            if (vt == VAL_BOOL) {
                uint8_t b = 0;
                if (!read_pod(pos, b)) return false;
                if (key == "tokenizer.ggml.add_bos_token") info_.add_bos = (b != 0);
                continue;
            }
            if (vt == VAL_FLOAT32 || vt == VAL_FLOAT64) {
                float f = 0.0f;
                if (!read_num_as_f32(pos, vt, f)) return false;
                kv_flt[key] = f;
                continue;
            }
            if (vt != VAL_ARRAY) {
                int64_t iv = 0;
                if (!read_num_as_i64(pos, vt, iv)) return false;
                if (key == "general.alignment" && iv > 0 && (iv & (iv - 1)) == 0) {
                    alignment = static_cast<uint64_t>(iv);
                } else if (key == "general.file_type") {
                    file_type = iv;
                } else if (key == "tokenizer.ggml.bos_token_id") {
                    info_.has_bos = true;
                    info_.bos_id = static_cast<int32_t>(iv);
                } else if (key == "tokenizer.ggml.eos_token_id") {
                    info_.has_eos = true;
                    info_.eos_id = static_cast<int32_t>(iv);
                } else {
                    kv_int[key] = iv;
                }
                continue;
            }
            if (!skip_value(pos, vt)) {
                if (err) *err = "Failed skipping GGUF array value for key: " + key;
                return false;
            }
        }

        const std::string& arch = info_.architecture;
        auto get_int = [&](const std::string& suffix, int32_t def) -> int32_t {
            auto it = kv_int.find(arch + "." + suffix);
            return (it != kv_int.end()) ? static_cast<int32_t>(it->second) : def;
        };
        auto get_flt = [&](const std::string& suffix, float def) -> float {
            auto it = kv_flt.find(arch + "." + suffix);
            return (it != kv_flt.end()) ? it->second : def;
        };

        info_.dim = get_int("embedding_length", 0);
        info_.hidden_dim = get_int("feed_forward_length", 0);
        info_.n_layers = get_int("block_count", 0);
        info_.n_heads = get_int("attention.head_count", 0);
        info_.n_kv_heads = get_int("attention.head_count_kv", info_.n_heads);
        info_.max_seq_len = std::max(1, get_int("context_length", 2048));
        const int32_t key_len = get_int("attention.key_length", 0);
        if (key_len > 0) {
            info_.head_dim = key_len;
        } else if (info_.n_heads > 0) {
            info_.head_dim = info_.dim / info_.n_heads;
        }
        info_.rope_dim = get_int("rope.dimension_count", info_.head_dim);
        if (info_.rope_dim <= 0) info_.rope_dim = info_.head_dim;
        info_.v_head_dim = get_int("attention.value_length", info_.head_dim);
        if (info_.v_head_dim <= 0) info_.v_head_dim = info_.head_dim;
        info_.full_attention_interval = get_int("full_attention_interval", 4);
        info_.ssm_conv_kernel = get_int("ssm.conv_kernel", 0);
        info_.ssm_state_size = get_int("ssm.state_size", 0);
        info_.ssm_group_count = get_int("ssm.group_count", 0);
        info_.ssm_time_step_rank = get_int("ssm.time_step_rank", 0);
        info_.ssm_inner_size = get_int("ssm.inner_size", 0);
        info_.rms_norm_eps = get_flt("attention.layer_norm_rms_epsilon", 1e-5f);
        info_.rope_freq_base = get_flt("rope.freq_base", 10000.0f);
        info_.vocab_size = static_cast<int32_t>(tokens_.size());
        info_.quantization = quant_label_from_file_type(file_type, info_.name);

        if (info_.chat_template_raw.empty()) {
            info_.chat_template_kind = "raw";
        } else if (info_.chat_template_raw.find("<|im_start|>") != std::string::npos) {
            info_.chat_template_kind = "chatml";
        } else if (info_.chat_template_raw.find("<|start_header_id|>") != std::string::npos) {
            info_.chat_template_kind = "llama3";
        } else if (info_.chat_template_raw.find("[INST]") != std::string::npos) {
            info_.chat_template_kind = "mistral";
        } else if (info_.chat_template_raw.find("<start_of_turn>") != std::string::npos) {
            info_.chat_template_kind = "gemma";
        } else {
            info_.chat_template_kind = "embedded";
        }

        const std::string lower_name = to_lower(info_.name);
        info_.qwen35 = (arch.find("qwen35") != std::string::npos) ||
                       (lower_name.find("qwen3.5") != std::string::npos) ||
                       (lower_name.find("qwen35") != std::string::npos);

        // Architectures converted to GGUF with split-half (NeoX) RoPE vs interleaved (norm) RoPE.
        info_.neox_rope = (arch.find("qwen") != std::string::npos) ||
                          (arch.find("phi") != std::string::npos) ||
                          (arch.find("gemma") != std::string::npos) ||
                          (arch.find("stablelm") != std::string::npos) ||
                          (arch.find("starcoder") != std::string::npos) ||
                          (arch.find("granite") != std::string::npos) ||
                          (arch.find("command-r") != std::string::npos);

        // Parse tensor infos
        tensors_.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 100000ULL)));
        tensor_index_.reserve(static_cast<size_t>(std::min<uint64_t>(tensor_count, 100000ULL)));

        for (uint64_t i = 0; i < tensor_count; ++i) {
            GgufTensor t;
            uint32_t n_dims = 0;
            if (!read_string(pos, t.name) || !read_pod(pos, n_dims)) {
                if (err) *err = "Truncated GGUF tensor header";
                return false;
            }
            if (n_dims > 8) {
                if (err) *err = "Unsupported tensor rank in " + t.name;
                return false;
            }
            t.dims.resize(n_dims);
            for (uint32_t d = 0; d < n_dims; ++d) {
                uint64_t dim_val = 0;
                if (!read_pod(pos, dim_val)) {
                    if (err) *err = "Truncated tensor dimension";
                    return false;
                }
                t.dims[d] = static_cast<int64_t>(dim_val);
            }
            if (!read_pod(pos, t.type) || !read_pod(pos, t.offset)) {
                if (err) *err = "Truncated tensor type/offset";
                return false;
            }
            const size_t idx = tensors_.size();
            tensor_index_[t.name] = idx;
            tensors_.push_back(std::move(t));
        }

        // Align tensor data offset
        const uint64_t rem = static_cast<uint64_t>(pos) % alignment;
        const uint64_t aligned_pos = (rem == 0) ? static_cast<uint64_t>(pos)
                                                : (static_cast<uint64_t>(pos) + (alignment - rem));
        if (aligned_pos > file_size_) {
            if (err) *err = "GGUF tensor data offset exceeds file size";
            return false;
        }
        data_offset_ = static_cast<size_t>(aligned_pos);
        info_.weight_bytes = static_cast<uint64_t>(file_size_ - data_offset_);

        for (auto& t : tensors_) {
            size_t bs = 1, tb = 0;
            uint64_t n_elem = 1;
            for (int64_t d : t.dims) {
                if (d < 0) continue;
                n_elem *= static_cast<uint64_t>(d);
            }
            if (ggml_type_info(t.type, &bs, &tb) && (n_elem % bs == 0)) {
                t.n_bytes = static_cast<size_t>((n_elem / bs) * tb);
            }
            const size_t abs_off = data_offset_ + static_cast<size_t>(t.offset);
            if (t.offset > file_size_ - data_offset_ || t.n_bytes > file_size_ - abs_off) {
                if (err) *err = "Tensor out of file bounds: " + t.name;
                return false;
            }
            t.data = base_ + abs_off;
        }
        return true;
    }

    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;

    GgufModelInfo info_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<int32_t> token_types_;
    std::vector<std::string> merges_;
};

} // namespace munch
