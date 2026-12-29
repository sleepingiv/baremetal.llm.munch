#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gguf_loader.hpp"

namespace munch {

class GgufTokenizer {
public:
    enum class Mode {
        SentencePiece,
        ByteBpe,
    };

    bool init(const GgufFile& file, std::string* err) {
        const auto& toks = file.tokens();
        if (toks.empty()) {
            if (err) *err = "GGUF model does not contain tokenizer.ggml.tokens";
            return false;
        }
        tokens_ = toks;
        scores_ = file.scores();
        token_types_ = file.token_types();
        vocab_size_ = static_cast<int32_t>(tokens_.size());
        bos_id_ = file.info().has_bos ? file.info().bos_id : -1;
        eos_id_ = file.info().has_eos ? file.info().eos_id : -1;
        add_bos_ = file.info().add_bos;

        if (file.info().tokenizer_model == "gpt2" || !file.merges().empty()) {
            mode_ = Mode::ByteBpe;
        } else {
            mode_ = Mode::SentencePiece;
        }

        build_gpt2_byte_tables();

        token_to_id_.clear();
        token_to_id_.reserve(tokens_.size() * 2);
        special_tokens_.clear();
        eos_ids_.clear();
        if (eos_id_ >= 0 && eos_id_ < vocab_size_) eos_ids_.insert(eos_id_);

        static const char* kKnownSpecials[] = {
            "<|im_start|>", "<|im_end|>", "<|eot_id|>",
            "<|start_header_id|>", "<|end_header_id|>",
            "<|begin_of_text|>", "<|end_of_text|>", "<|endoftext|>",
            "<start_of_turn>", "<end_of_turn>",
            "<s>", "</s>", "<think>", "</think>",
            "[INST]", "[/INST]",
        };
        static const char* kKnownEos[] = {
            "<|im_end|>", "<|eot_id|>", "<|end_of_text|>",
            "<|endoftext|>", "<end_of_turn>", "</s>",
        };

        std::unordered_set<std::string> known_special_set;
        for (const char* s : kKnownSpecials) known_special_set.insert(s);
        std::unordered_set<std::string> known_eos_set;
        for (const char* s : kKnownEos) known_eos_set.insert(s);

        for (int32_t i = 0; i < vocab_size_; ++i) {
            const std::string& t = tokens_[static_cast<size_t>(i)];
            if (token_to_id_.find(t) == token_to_id_.end()) {
                token_to_id_[t] = i;
            }
            const int32_t tt = (static_cast<size_t>(i) < token_types_.size())
                                   ? token_types_[static_cast<size_t>(i)]
                                   : 1;
            const bool is_special = (tt == 3 || tt == 4) || (known_special_set.count(t) > 0);
            if (is_special && !t.empty()) {
                special_tokens_.emplace_back(t, i);
            }
            if (known_eos_set.count(t) > 0) {
                eos_ids_.insert(i);
            }
        }

        // Longest special tokens first for greedy matching.
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        // Build byte fallback table for SentencePiece (<0xXX>)
        byte_tokens_.fill(-1);
        for (int b = 0; b < 256; ++b) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
            auto it = token_to_id_.find(buf);
            if (it != token_to_id_.end()) {
                byte_tokens_[static_cast<size_t>(b)] = it->second;
            }
        }

        // Build BPE merge ranks table
        merge_ranks_.clear();
        const auto& merges = file.merges();
        if (!merges.empty()) {
            merge_ranks_.reserve(merges.size() * 2);
            for (size_t i = 0; i < merges.size(); ++i) {
                merge_ranks_[merges[i]] = static_cast<int32_t>(i);
            }
        }
        return true;
    }

    Mode mode() const { return mode_; }
    int32_t vocab_size() const { return vocab_size_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    bool add_bos() const { return add_bos_; }

    bool is_eos(int32_t id) const {
        return eos_ids_.count(id) > 0;
    }

    bool is_control_token(int32_t id) const {
        if (id < 0 || id >= vocab_size_) return true;
        if (static_cast<size_t>(id) < token_types_.size()) {
            const int32_t tt = token_types_[static_cast<size_t>(id)];
            if (tt == 3 || tt == 4) return true;
        }
        return eos_ids_.count(id) > 0;
    }

    std::vector<int32_t> encode(const std::string& text, bool add_bos) const {
        std::vector<int32_t> out;
        if (add_bos && bos_id_ >= 0 && bos_id_ < vocab_size_) {
            out.push_back(bos_id_);
        }
        if (text.empty()) return out;

        // Scan for special/control tokens first so chat templates tokenize cleanly.
        size_t pos = 0;
        size_t plain_start = 0;
        while (pos < text.size()) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            if (text[pos] == '<' || text[pos] == '[') {
                for (const auto& sp : special_tokens_) {
                    const std::string& tok = sp.first;
                    if (tok.size() <= text.size() - pos &&
                        std::memcmp(text.data() + pos, tok.data(), tok.size()) == 0) {
                        matched_id = sp.second;
                        matched_len = tok.size();
                        break;
                    }
                }
            }
            if (matched_id >= 0) {
                if (pos > plain_start) {
                    encode_plain(text.substr(plain_start, pos - plain_start), out);
                }
                out.push_back(matched_id);
                pos += matched_len;
                plain_start = pos;
            } else {
                ++pos;
            }
        }
        if (plain_start < text.size()) {
            encode_plain(text.substr(plain_start), out);
        }
        return out;
    }

    std::string decode_token_bytes(int32_t id) const {
        if (id < 0 || id >= vocab_size_) return "";
        if (static_cast<size_t>(id) < token_types_.size()) {
            const int32_t tt = token_types_[static_cast<size_t>(id)];
            if (tt == 3) return ""; // control token (e.g. <|im_end|>, <|eot_id|>)
            if (tt == 4) return ""; // user-defined special token
        }
        if (eos_ids_.count(id) > 0) return "";
        const std::string& piece = tokens_[static_cast<size_t>(id)];
        if (piece.empty()) return "";

        // SentencePiece byte token <0xXX>
        if (piece.size() == 6 && piece[0] == '<' && piece[1] == '0' &&
            (piece[2] == 'x' || piece[2] == 'X') && piece[5] == '>') {
            unsigned int val = 0;
            if (std::sscanf(piece.c_str(), "<0x%02X>", &val) == 1 ||
                std::sscanf(piece.c_str(), "<0x%02x>", &val) == 1) {
                return std::string(1, static_cast<char>(val & 0xFFu));
            }
        }

        if (mode_ == Mode::ByteBpe) {
            std::string out;
            out.reserve(piece.size());
            size_t i = 0;
            while (i < piece.size()) {
                uint32_t cp = 0;
                const size_t n = decode_utf8_char(piece, i, cp);
                if (n == 0) break;
                auto it = unicode_to_byte_.find(cp);
                if (it != unicode_to_byte_.end()) {
                    out.push_back(static_cast<char>(it->second));
                } else {
                    out.append(piece, i, n);
                }
                i += n;
            }
            return out;
        }

        // SentencePiece: replace UTF-8 U+2581 (\xe2\x96\x81) with ASCII space ' '
        std::string out;
        out.reserve(piece.size());
        size_t i = 0;
        while (i < piece.size()) {
            if (i + 3 <= piece.size() &&
                static_cast<uint8_t>(piece[i]) == 0xE2 &&
                static_cast<uint8_t>(piece[i + 1]) == 0x96 &&
                static_cast<uint8_t>(piece[i + 2]) == 0x81) {
                out.push_back(' ');
                i += 3;
            } else {
                out.push_back(piece[i]);
                ++i;
            }
        }
        return out;
    }

    // Longest prefix of buf that ends on a complete UTF-8 codepoint boundary.
    static size_t utf8_complete_prefix_len(const std::string& buf) {
        if (buf.empty()) return 0;
        size_t len = buf.size();
        size_t back = 0;
        while (back < len && back < 4) {
            const uint8_t b = static_cast<uint8_t>(buf[len - 1 - back]);
            if ((b & 0xC0u) == 0x80u) {
                ++back;
                continue;
            }
            size_t expected = 1;
            if ((b & 0x80u) == 0x00u) expected = 1;
            else if ((b & 0xE0u) == 0xC0u) expected = 2;
            else if ((b & 0xF0u) == 0xE0u) expected = 3;
            else if ((b & 0xF8u) == 0xF0u) expected = 4;
            else return len; // invalid lead byte, flush it
            const size_t have = back + 1;
            return (have >= expected) ? len : (len - have);
        }
        return len;
    }

private:
    static size_t decode_utf8_char(const std::string& s, size_t pos, uint32_t& cp) {
        if (pos >= s.size()) return 0;
        const uint8_t b0 = static_cast<uint8_t>(s[pos]);
        if ((b0 & 0x80u) == 0) {
            cp = b0;
            return 1;
        }
        if ((b0 & 0xE0u) == 0xC0u && pos + 2 <= s.size()) {
            cp = ((b0 & 0x1Fu) << 6) | (static_cast<uint8_t>(s[pos + 1]) & 0x3Fu);
            return 2;
        }
        if ((b0 & 0xF0u) == 0xE0u && pos + 3 <= s.size()) {
            cp = ((b0 & 0x0Fu) << 12) |
                 ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[pos + 2]) & 0x3Fu);
            return 3;
        }
        if ((b0 & 0xF8u) == 0xF0u && pos + 4 <= s.size()) {
            cp = ((b0 & 0x07u) << 18) |
                 ((static_cast<uint8_t>(s[pos + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[pos + 2]) & 0x3Fu) << 6) |
                 (static_cast<uint8_t>(s[pos + 3]) & 0x3Fu);
            return 4;
        }
        cp = b0;
        return 1;
    }

    static std::string encode_utf8_cp(uint32_t cp) {
        std::string out;
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
        return out;
    }

    void build_gpt2_byte_tables() {
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
            const uint32_t cp = direct ? static_cast<uint32_t>(b) : (256u + n++);
            byte_to_utf8_[static_cast<size_t>(b)] = encode_utf8_cp(cp);
            unicode_to_byte_[cp] = static_cast<uint8_t>(b);
        }
    }

    static bool is_ascii_letter(unsigned char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
    }

    static bool is_ascii_digit(unsigned char c) {
        return c >= '0' && c <= '9';
    }

    static bool is_space(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    void encode_plain(const std::string& text, std::vector<int32_t>& out) const {
        if (mode_ == Mode::ByteBpe) {
            encode_byte_bpe(text, out);
        } else {
            encode_sentencepiece(text, out);
        }
    }

    void encode_byte_bpe(const std::string& text, std::vector<int32_t>& out) const {
        // Coarse GPT-2-style pre-tokenization into chunks.
        size_t i = 0;
        while (i < text.size()) {
            size_t start = i;
            const unsigned char c0 = static_cast<unsigned char>(text[i]);
            if (c0 == '\r' || c0 == '\n') {
                while (i < text.size() && (text[i] == '\r' || text[i] == '\n')) ++i;
            } else if (c0 == ' ' || c0 == '\t') {
                if (i + 1 < text.size() && is_ascii_letter(static_cast<unsigned char>(text[i + 1]))) {
                    ++i;
                    while (i < text.size() && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
                } else {
                    while (i < text.size() && (text[i] == ' ' || text[i] == '\t')) ++i;
                }
            } else if (is_ascii_letter(c0)) {
                while (i < text.size() && is_ascii_letter(static_cast<unsigned char>(text[i]))) ++i;
            } else if (is_ascii_digit(c0)) {
                // Single or small digit run (Llama3/Qwen prefer short digit chunks)
                ++i;
            } else {
                while (i < text.size()) {
                    const unsigned char ck = static_cast<unsigned char>(text[i]);
                    if (is_space(ck) || is_ascii_letter(ck) || is_ascii_digit(ck)) break;
                    ++i;
                }
            }

            std::vector<std::string> symbols;
            symbols.reserve(i - start);
            for (size_t j = start; j < i; ++j) {
                symbols.push_back(byte_to_utf8_[static_cast<uint8_t>(text[j])]);
            }

            // Iteratively merge the lowest-rank pair.
            while (symbols.size() > 1) {
                int32_t best_rank = INT32_MAX;
                size_t best_idx = 0;
                for (size_t j = 0; j + 1 < symbols.size(); ++j) {
                    std::string pair = symbols[j];
                    pair.push_back(' ');
                    pair += symbols[j + 1];
                    auto it = merge_ranks_.find(pair);
                    if (it != merge_ranks_.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_idx = j;
                    }
                }
                if (best_rank == INT32_MAX) break;
                symbols[best_idx] += symbols[best_idx + 1];
                symbols.erase(symbols.begin() + static_cast<ptrdiff_t>(best_idx + 1));
            }

            for (const auto& sym : symbols) {
                auto it = token_to_id_.find(sym);
                if (it != token_to_id_.end()) {
                    out.push_back(it->second);
                } else {
                    // Fallback: individual UTF-8 bytes via byte map
                    for (unsigned char ch : sym) {
                        auto bit = token_to_id_.find(byte_to_utf8_[ch]);
                        if (bit != token_to_id_.end()) out.push_back(bit->second);
                    }
                }
            }
        }
    }

    void encode_sentencepiece(const std::string& text, std::vector<int32_t>& out) const {
        std::string norm;
        norm.reserve(text.size() + 16);
        if (!text.empty() && text[0] != '\n') {
            norm += "\xe2\x96\x81";
        }
        for (char c : text) {
            if (c == ' ') norm += "\xe2\x96\x81";
            else norm.push_back(c);
        }

        std::vector<int32_t> ids;
        size_t i = 0;
        while (i < norm.size()) {
            uint32_t cp = 0;
            const size_t n = decode_utf8_char(norm, i, cp);
            if (n == 0) break;
            std::string ch = norm.substr(i, n);
            auto it = token_to_id_.find(ch);
            if (it != token_to_id_.end()) {
                ids.push_back(it->second);
            } else {
                for (size_t k = 0; k < n; ++k) {
                    const uint8_t b = static_cast<uint8_t>(ch[k]);
                    const int32_t bid = byte_tokens_[b];
                    if (bid >= 0) ids.push_back(bid);
                }
            }
            i += n;
        }

        // Greedy highest-score pair merge.
        while (ids.size() > 1) {
            float best_score = -1e30f;
            int32_t best_id = -1;
            size_t best_idx = 0;
            for (size_t j = 0; j + 1 < ids.size(); ++j) {
                std::string merged = tokens_[static_cast<size_t>(ids[j])] +
                                     tokens_[static_cast<size_t>(ids[j + 1])];
                auto it = token_to_id_.find(merged);
                if (it != token_to_id_.end()) {
                    const int32_t mid = it->second;
                    const float sc = (static_cast<size_t>(mid) < scores_.size())
                                         ? scores_[static_cast<size_t>(mid)]
                                         : 0.0f;
                    if (sc > best_score) {
                        best_score = sc;
                        best_id = mid;
                        best_idx = j;
                    }
                }
            }
            if (best_id < 0) break;
            ids[best_idx] = best_id;
            ids.erase(ids.begin() + static_cast<ptrdiff_t>(best_idx + 1));
        }

        out.insert(out.end(), ids.begin(), ids.end());
    }

    Mode mode_ = Mode::SentencePiece;
    int32_t vocab_size_ = 0;
    int32_t bos_id_ = -1;
    int32_t eos_id_ = -1;
    bool add_bos_ = false;

    std::vector<std::string> tokens_;
    std::vector<float> scores_;
    std::vector<int32_t> token_types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::unordered_set<int32_t> eos_ids_;
    std::array<int32_t, 256> byte_tokens_{};
    std::array<std::string, 256> byte_to_utf8_{};
    std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;
};

} // namespace munch
