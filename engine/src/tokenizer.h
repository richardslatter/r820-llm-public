#pragma once
// Byte-level BPE of DeepSeek V4.1 (tokenizer.ggml.model gpt2, pre joyai-llm), read from the GGUF.
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace rx {

class Tokenizer {
public:
    // gguf: the first shard (the metadata)
    static std::unique_ptr<Tokenizer> load(const std::string & gguf);
    virtual ~Tokenizer() = default;
    // parse_special: text of special tokens (<｜User｜> ...) becomes their id; otherwise it is plain text
    virtual std::vector<int32_t> encode(std::string_view text, bool parse_special) const = 0;
    // bytes of one token; may be part of a UTF-8 character. special: also the text of special (control) tokens, else ""
    virtual std::string piece(int32_t tok, bool special) const = 0;
    std::string decode(const std::vector<int32_t> & t, bool special) const { std::string s; for (int32_t x : t) s += piece(x, special); return s; }
    virtual int32_t find(std::string_view text) const = 0; // id of a token by its exact text, -1 if none
    virtual int size() const = 0;
    virtual int32_t bos() const = 0;
    virtual int32_t eos() const = 0;
    virtual bool is_eog(int32_t tok) const = 0;            // ends a generation
    virtual bool is_control(int32_t tok) const = 0;
};

} // namespace rx
