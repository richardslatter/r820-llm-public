#pragma once
// Stand-ins for the tests: a tokenizer without a model file, and a constraint that allows a set of tokens.
#include "../src/tokenizer.h"
#include "../src/constraint.h"
#include <algorithm>
#include <set>

namespace rx {

// ids 0/1: BOS/EOS, 2..: control tokens, 16..271: single bytes, then made-up words
struct StubTok : Tokenizer {
    std::vector<std::string> t;
    explicit StubTok(int n) {
        t = {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<think>", "</think>", "｜DSML｜", "<｜User｜>", "<｜Assistant｜>", "<｜System｜>", "<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"};
        while (t.size() < 16) t.push_back("<ctl" + std::to_string(t.size()) + ">");
        for (int b = 0; b < 256; ++b) t.push_back(std::string(1, (char) b));
        static const char * parts[] = {"al", "be", " the", "\n", ": ", "x\"", "*", "ing", " a", "co", "é", "ti", "🙂", " of", "on", "ra"};
        for (unsigned i = 0; (int) t.size() < n; ++i) { std::string s; for (unsigned k = i + 16; k; k /= 16) s += parts[k % 16]; t.push_back(s + (i % 7 ? "" : ":")); }
        t.resize((size_t) n);
    }
    std::vector<int32_t> encode(std::string_view s, bool special) const override {
        std::vector<int32_t> o;
        for (size_t i = 0; i < s.size();) {
            size_t len = 1; int32_t id = 16 + (unsigned char) s[i];
            if (special) for (int32_t k = 0; k < 16; ++k) if (s.substr(i, t[(size_t) k].size()) == t[(size_t) k]) { id = k; len = t[(size_t) k].size(); }
            o.push_back(id); i += len;
        }
        return o;
    }
    std::string piece(int32_t k, bool special) const override { return k < 0 || k >= size() || (k < 16 && !special) ? "" : t[(size_t) k]; }
    int32_t find(std::string_view s) const override { const auto it = std::find(t.begin(), t.end(), s); return it == t.end() ? -1 : (int32_t) (it - t.begin()); }
    int size() const override { return (int) t.size(); }
    int32_t bos() const override { return 0; }
    int32_t eos() const override { return 1; }
    bool is_eog(int32_t k) const override { return k == 1; }
    bool is_control(int32_t k) const override { return k < 16; }
};

struct AllowSet : Constraint {
    std::set<int32_t> ok; bool on = true; int masks = 0;
    bool active() const override { return on; }
    bool allows(int32_t t) override { return ok.count(t) != 0; }
    void mask(float * l, int n) override { ++masks; for (int i = 0; i < n; ++i) if (!ok.count(i)) l[i] = -INFINITY; }
    void accept(int32_t) override {}
    std::unique_ptr<Constraint> clone() const override { return std::make_unique<AllowSet>(*this); }
};

} // namespace rx
