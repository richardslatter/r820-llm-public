#include "tokenizer.h"
#include "text_unicode.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rx {
namespace {

[[noreturn]] void fail(const std::string & m) { throw std::runtime_error("tokenizer: " + m); }

struct Mapped {
    const uint8_t * p = nullptr; size_t n = 0;
    explicit Mapped(const std::string & path) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 24) { if (fd >= 0) close(fd); fail("cannot read " + path); }
        n = (size_t) st.st_size;
        void * m = mmap(nullptr, n, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (m == MAP_FAILED) fail("cannot map " + path);
        p = (const uint8_t *) m;
    }
    ~Mapped() { munmap((void *) p, n); }
    Mapped(const Mapped &) = delete;
    Mapped & operator=(const Mapped &) = delete;
};

struct Reader {
    const uint8_t * c, * e;
    template <class T> T get() { if ((size_t) (e - c) < sizeof(T)) fail("truncated GGUF"); T v; memcpy(&v, c, sizeof(T)); c += sizeof(T); return v; }
    std::string_view str() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t) (e - c)) fail("truncated GGUF");
        std::string_view s((const char *) c, n); c += n; return s;
    }
    void skip(uint32_t type) {
        static const uint8_t size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type == 8) { str(); return; }
        if (type == 9) {
            const uint32_t t = get<uint32_t>(); uint64_t n = get<uint64_t>();
            if (t < 13 && size[t]) { if (n > (uint64_t) (e - c) / size[t]) fail("truncated GGUF"); c += n * size[t]; }
            else while (n--) skip(t);
            return;
        }
        if (type > 12) fail("unknown GGUF value type");
        if ((size_t) (e - c) < size[type]) fail("truncated GGUF");
        c += size[type];
    }
};

// what the pre-tokenizer asks of a character
enum : uint8_t { WS = 1, NL = 2, NUM = 4, WORD = 8, PUNCT = 16, ALPHA = 32, CJK = 64 }; // WORD: letters and marks. PUNCT: P and S

struct Classes {
    std::array<uint8_t, 256> ascii{};
    std::array<uint16_t, 0x1100> page{};
    std::vector<std::array<uint8_t, 256>> pages;
    Classes() {
        std::vector<uint8_t> all(0x110000);
        static const uint8_t of[] = {0, WS, NUM, WORD, WORD, PUNCT, PUNCT};
        const size_t n = std::size(unicode_runs);
        for (size_t i = 0; i < n; ++i)
            std::fill(all.begin() + (unicode_runs[i] >> 3), i + 1 < n ? all.begin() + (unicode_runs[i + 1] >> 3) : all.end(), of[unicode_runs[i] & 7]);
        all['\r'] |= NL; all['\n'] |= NL;
        for (int c = 0; c < 26; ++c) all[(size_t) ('a' + c)] |= ALPHA, all[(size_t) ('A' + c)] |= ALPHA;
        for (uint32_t c = 0x3040; c <= 0x9fa5; ++c) if (c <= 0x30ff || c >= 0x4e00) all[c] |= CJK;
        std::copy_n(all.begin(), 256, ascii.begin());
        for (size_t p = 0; p < 0x1100; ++p) {
            std::array<uint8_t, 256> a;
            std::copy_n(all.begin() + (long) (p * 256), 256, a.begin());
            size_t k = 0;
            while (k < pages.size() && pages[k] != a) ++k;
            if (k == pages.size()) pages.push_back(a);
            page[p] = (uint16_t) k;
        }
    }
    uint8_t of(uint32_t cp) const { return pages[page[cp >> 8]][cp & 255]; }
};

struct Ch { uint8_t cls; uint8_t len; }; // len 0: end of the text

uint64_t hash_bytes(const char * p, size_t n) {
    uint64_t h = n * 0x9e3779b97f4a7c15ull;
    auto mix = [&](uint64_t v) { const auto m = (unsigned __int128) (h ^ v) * 0xd6e8feb86659fd93ull; h = (uint64_t) m ^ (uint64_t) (m >> 64); };
    uint64_t v;
    while (n > 8) { memcpy(&v, p, 8); mix(v); p += 8; n -= 8; }
    v = 0; if (n) memcpy(&v, p, n); mix(v);
    return h;
}

// length of a valid sequence at p, 0 if there is none. Accepts what the old engine accepted: overlong forms and surrogates too
int utf8_at(const uint8_t * p, const uint8_t * e, uint32_t & cp) {
    const auto cont = [&](int i) { return p + i < e && (p[i] & 0xc0) == 0x80; };
    if (p[0] < 0x80) { cp = p[0]; return 1; }
    if (p[0] < 0xc0) return 0;
    if (p[0] < 0xe0) { if (!cont(1)) return 0; cp = (p[0] & 31u) << 6 | (p[1] & 63u); return 2; }
    if (p[0] < 0xf0) { if (!cont(1) || !cont(2)) return 0; cp = (p[0] & 15u) << 12 | (p[1] & 63u) << 6 | (p[2] & 63u); return 3; }
    if (p[0] >= 0xf8 || !cont(1) || !cont(2) || !cont(3)) return 0;
    cp = (p[0] & 7u) << 18 | (p[1] & 63u) << 12 | (p[2] & 63u) << 6 | (p[3] & 63u);
    return cp < 0x110000 ? 4 : 0;
}

bool clean_utf8(const uint8_t * p, const uint8_t * e) {
    while (p < e) {
        uint64_t v;
        while (e - p >= 8 && (memcpy(&v, p, 8), !(v & 0x8080808080808080ull))) p += 8;
        if (p >= e) break;
        uint32_t cp; const int n = utf8_at(p, e, cp);
        if (n == 0 || (n == 2 && cp < 0x80) || (n == 3 && cp < 0x800) || (n == 4 && cp < 0x10000)) return false;
        p += n;
    }
    return true;
}

void put_utf8(std::string & o, uint32_t c) {
    if (c < 0x80) o += (char) c;
    else if (c < 0x800) { o += (char) (0xc0 | c >> 6); o += (char) (0x80 | (c & 63)); }
    else if (c < 0x10000) { o += (char) (0xe0 | c >> 12); o += (char) (0x80 | (c >> 6 & 63)); o += (char) (0x80 | (c & 63)); }
    else { o += (char) (0xf0 | c >> 18); o += (char) (0x80 | (c >> 12 & 63)); o += (char) (0x80 | (c >> 6 & 63)); o += (char) (0x80 | (c & 63)); }
}

class Bpe final : public Tokenizer {
public:
    explicit Bpe(const std::string & gguf) {
        const Mapped file(gguf);
        Reader r{file.p, file.p + file.n};
        if (r.get<uint32_t>() != 0x46554747) fail(gguf + " is not a GGUF file");
        r.get<uint32_t>(); r.get<uint64_t>();
        std::vector<std::string_view> text, merge;
        std::vector<int32_t> type;
        std::string_view pre;
        for (uint64_t kv = r.get<uint64_t>(); kv > 0; --kv) {
            const std::string_view key = r.str();
            const uint32_t t = r.get<uint32_t>();
            const auto strings = [&](std::vector<std::string_view> & v) {
                if (t != 9 || r.get<uint32_t>() != 8) fail(std::string(key) + " is not an array of strings");
                const uint64_t n = r.get<uint64_t>();
                if (n > 1u << 20) fail(std::string(key) + " is too long");
                v.resize(n); for (auto & s : v) s = r.str();
            };
            if (key == "tokenizer.ggml.tokens") strings(text);
            else if (key == "tokenizer.ggml.merges") strings(merge);
            else if (key == "tokenizer.ggml.token_type") {
                if (t != 9 || r.get<uint32_t>() != 5) fail("token types are not int32");
                const uint64_t n = r.get<uint64_t>();
                if (n > 1u << 20) fail("too many token types");
                type.resize(n); for (auto & x : type) x = r.get<int32_t>();
            }
            else if (key == "tokenizer.ggml.pre" && t == 8) pre = r.str();
            else if (key == "tokenizer.ggml.bos_token_id" && t == 4) bos_ = (int32_t) r.get<uint32_t>();
            else if (key == "tokenizer.ggml.eos_token_id" && t == 4) eos_ = (int32_t) r.get<uint32_t>();
            else r.skip(t);
        }
        if (pre != "joyai-llm") fail("pre-tokenizer '" + std::string(pre) + "' is not the one built in");
        if (text.empty() || text.size() != type.size() || text.size() >= 1u << 17) fail("bad vocabulary");
        n_ = (int) text.size();
        if (eos_ < 0 || eos_ >= n_) fail("missing or invalid eos_token_id");
        build(text, type, merge);
    }

    std::vector<int32_t> encode(std::string_view s, bool parse_special) const override {
        std::vector<int32_t> out;
        out.reserve(s.size() / 3 + 8);
        if (!parse_special) { fragment(s, out); return out; }
        size_t from = 0;
        for (size_t i = 0; i < s.size();) {
            if (!special_first_[(uint8_t) s[i]]) { ++i; continue; }
            const int32_t t = special_at(s.substr(i), parse_special);
            if (t < 0) { ++i; continue; }
            fragment(s.substr(from, i - from), out);
            out.push_back(t);
            i += bytes(t).size(); from = i;
        }
        fragment(s.substr(from), out);
        return out;
    }

    std::string piece(int32_t t, bool special) const override {
        if (t < 0 || t >= n_ || (!special && (flag_[(size_t) t] & CONTROL))) return {};
        return std::string(bytes(t));
    }
    int32_t find(std::string_view s) const override { return lookup(s.data(), s.size()); }
    int size() const override { return n_; }
    int32_t bos() const override { return bos_; }
    int32_t eos() const override { return eos_; }
    bool is_eog(int32_t t) const override { return t == eos_; }
    bool is_control(int32_t t) const override { return t >= 0 && t < n_ && (flag_[(size_t) t] & CONTROL); }

private:
    enum : uint8_t { CONTROL = 1, WHOLE = 2, SPECIAL = 4 }; // WHOLE: the merges of its own bytes end at this token. SPECIAL: not made by merges
    struct Special { uint32_t head; std::vector<size_t> sizes; }; // special tokens with the same first 4 bytes: their lengths, longest first
    struct Slot { uint32_t tag; int32_t id; };

    int n_ = 0;
    int32_t bos_ = -1, eos_ = -1;
    std::string pool_;
    std::vector<uint32_t> at_;           // n + 1 offsets into pool_
    std::vector<uint8_t> flag_;
    std::vector<Slot> words_;            // open addressing, bytes -> id
    std::vector<uint64_t> pairs_;        // open addressing, left << 34 | right << 17 | merged
    size_t words_mask_ = 0, pairs_mask_ = 0;
    std::array<int32_t, 256> byte_id_{};
    std::array<bool, 256> special_first_{};
    std::vector<Special> special_;
    const Classes cls_;

    int32_t special_at(std::string_view s, bool control) const {
        uint32_t head;
        if (s.size() < 4) return -1;
        memcpy(&head, s.data(), 4);
        for (const Special & g : special_) {
            if (g.head != head) continue;
            for (const size_t n : g.sizes) {
                if (n > s.size()) continue;
                const int32_t t = lookup(s.data(), n);
                if (t >= 0 && (flag_[(size_t) t] & SPECIAL) && (control || !(flag_[(size_t) t] & CONTROL))) return t;
            }
        }
        return -1;
    }

    static constexpr uint64_t EMPTY = ~0ull;
    static constexpr int32_t NONE = INT32_MAX;

    std::string_view bytes(int32_t t) const { return {pool_.data() + at_[(size_t) t], at_[(size_t) t + 1] - at_[(size_t) t]}; }

    int32_t lookup(const char * p, size_t n) const {
        const uint64_t h = hash_bytes(p, n);
        const uint32_t tag = (uint32_t) (h >> 32);
        for (size_t i = h & words_mask_;; i = (i + 1) & words_mask_) {
            const Slot & s = words_[i];
            if (s.id < 0) return -1;
            if (s.tag == tag) { const auto b = bytes(s.id); if (b.size() == n && !memcmp(b.data(), p, n)) return s.id; }
        }
    }

    static uint64_t pair_hash(uint64_t k) { k *= 0x9e3779b97f4a7c15ull; return k ^ k >> 32; }

    // the merged token, NONE if the two do not merge. Token ids are in the order of the merges: the id is the priority
    int32_t merged(int32_t l, int32_t r) const {
        const uint64_t k = (uint64_t) l << 17 | (uint64_t) r;
        for (size_t i = pair_hash(k) & pairs_mask_;; i = (i + 1) & pairs_mask_) {
            if (pairs_[i] == EMPTY) return NONE;
            if (pairs_[i] >> 17 == k) return (int32_t) (pairs_[i] & 0x1ffff);
        }
    }

    void build(const std::vector<std::string_view> & text, const std::vector<int32_t> & type, const std::vector<std::string_view> & merge) {
        std::array<int, 512> byte_of; byte_of.fill(-1); // vocabulary text spells a byte as a printable character
        for (int b = 0, k = 256; b < 256; ++b) byte_of[(size_t) ((b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae ? b : k++)] = b;
        const auto unspell = [&](std::string_view s, std::string & o) {
            const uint8_t * p = (const uint8_t *) s.data(), * e = p + s.size();
            while (p < e) {
                uint32_t cp; const int n = utf8_at(p, e, cp);
                if (n == 0 || cp >= 512 || byte_of[cp] < 0) fail("token text is not byte-level: " + std::string(s));
                o += (char) byte_of[cp]; p += n;
            }
        };
        const size_t n = text.size();
        at_.resize(n + 1); flag_.assign(n, 0);
        for (size_t i = 0; i < n; ++i) {
            at_[i] = (uint32_t) pool_.size();
            if (type[i] == 1) unspell(text[i], pool_);
            else if (type[i] == 3 || type[i] == 4) {
                pool_ += text[i];
                if (text[i].size() < 4) fail("special token of less than 4 bytes");
                flag_[i] = type[i] == 3 ? SPECIAL | CONTROL : SPECIAL;
                special_first_[(uint8_t) text[i][0]] = true;
                uint32_t head; memcpy(&head, text[i].data(), 4);
                auto g = std::find_if(special_.begin(), special_.end(), [&](auto & x) { return x.head == head; });
                if (g == special_.end()) g = special_.insert(g, {head, {}});
                if (std::find(g->sizes.begin(), g->sizes.end(), text[i].size()) == g->sizes.end()) g->sizes.push_back(text[i].size());
            }
            else fail("token type " + std::to_string(type[i]) + " is not supported");
        }
        at_[n] = (uint32_t) pool_.size();
        for (auto & g : special_) std::sort(g.sizes.begin(), g.sizes.end(), std::greater<>());

        size_t cap = 1; while (cap < n * 2) cap <<= 1;
        words_.assign(cap, {0, -1}); words_mask_ = cap - 1;
        for (size_t i = 0; i < n; ++i) {
            const auto b = bytes((int32_t) i);
            const uint64_t h = hash_bytes(b.data(), b.size());
            size_t k = h & words_mask_; while (words_[k].id >= 0) k = (k + 1) & words_mask_;
            words_[k] = {(uint32_t) (h >> 32), (int32_t) i};
        }
        for (int b = 0; b < 256; ++b) {
            const char c = (char) b;
            byte_id_[(size_t) b] = lookup(&c, 1);
            if (byte_id_[(size_t) b] < 0) fail("no token for byte " + std::to_string(b));
        }
        cap = 1; while (cap < merge.size() * 2) cap <<= 1;
        pairs_.assign(cap, EMPTY); pairs_mask_ = cap - 1;
        int32_t last = -1; std::string l, r;
        for (const auto m : merge) {
            const size_t sp = m.find(' ', 1);
            if (sp == std::string_view::npos) fail("bad merge");
            l.clear(); r.clear(); unspell(m.substr(0, sp), l); unspell(m.substr(sp + 1), r);
            const int32_t a = find(l), b = find(r), t = find(l + r);
            if (a < 0 || b < 0 || t <= last) fail("merge of unknown or unordered tokens: " + std::string(m));
            last = t;
            const uint64_t k = (uint64_t) a << 17 | (uint64_t) b;
            size_t i = pair_hash(k) & pairs_mask_; while (pairs_[i] != EMPTY) i = (i + 1) & pairs_mask_;
            pairs_[i] = k << 17 | (uint64_t) t;
        }
        std::vector<int32_t> v;
        for (size_t i = 0; i < n; ++i) {
            if (type[i] != 1) continue;
            v.clear(); bpe(bytes((int32_t) i), v);
            if (v.size() == 1) flag_[i] |= WHOLE;
        }
    }

    void bpe(std::string_view w, std::vector<int32_t> & out) const {
        if (w.size() > 64) { bpe_long(w, out); return; }
        int32_t tok[65], up[65]; // up[i]: what tok[i] and tok[i+1] merge to
        int n = (int) w.size();
        for (int i = 0; i < n; ++i) tok[i] = byte_id_[(uint8_t) w[(size_t) i]];
        for (int i = 0; i + 1 < n; ++i) up[i] = merged(tok[i], tok[i + 1]);
        while (n > 1) {
            int b = 0;
            for (int i = 1; i < n - 1; ++i) if (up[i] < up[b]) b = i;
            if (up[b] == NONE) break;
            tok[b] = up[b];
            for (int i = b + 1; i < n - 1; ++i) { tok[i] = tok[i + 1]; up[i] = up[i + 1]; }
            --n;
            if (b > 0) up[b - 1] = merged(tok[b - 1], tok[b]);
            if (b < n - 1) up[b] = merged(tok[b], tok[b + 1]);
        }
        out.insert(out.end(), tok, tok + n);
    }

    void bpe_long(std::string_view w, std::vector<int32_t> & out) const {
        struct Sym { int32_t tok, prev, next; };
        const int32_t n = (int32_t) w.size();
        std::vector<Sym> s((size_t) n);
        std::vector<uint64_t> heap; // merged << 32 | position: lowest merge first, then leftmost
        const auto later = std::greater<uint64_t>();
        const auto add = [&](int32_t i) {
            if (i < 0 || s[(size_t) i].next < 0) return;
            const int32_t m = merged(s[(size_t) i].tok, s[(size_t) s[(size_t) i].next].tok);
            if (m != NONE) { heap.push_back((uint64_t) m << 32 | (uint32_t) i); std::push_heap(heap.begin(), heap.end(), later); }
        };
        for (int32_t i = 0; i < n; ++i) s[(size_t) i] = {byte_id_[(uint8_t) w[(size_t) i]], i - 1, i + 1 < n ? i + 1 : -1};
        for (int32_t i = 0; i + 1 < n; ++i) add(i);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later);
            const uint64_t h = heap.back(); heap.pop_back();
            const int32_t m = (int32_t) (h >> 32), i = (int32_t) (uint32_t) h;
            Sym & a = s[(size_t) i];
            if (a.tok < 0 || a.next < 0 || merged(a.tok, s[(size_t) a.next].tok) != m) continue; // outdated
            Sym & b = s[(size_t) a.next];
            a.tok = m; b.tok = -1; a.next = b.next;
            if (a.next >= 0) s[(size_t) a.next].prev = i;
            add(a.prev); add(i);
        }
        for (int32_t i = 0; i >= 0; i = s[(size_t) i].next) out.push_back(s[(size_t) i].tok);
    }

    void word(const char * a, const char * b, std::vector<int32_t> & out) const {
        const int32_t t = lookup(a, (size_t) (b - a));
        if (t >= 0 && (flag_[(size_t) t] & WHOLE)) out.push_back(t); else bpe({a, (size_t) (b - a)}, out);
    }

    void fragment(std::string_view s, std::vector<int32_t> & out) const {
        if (s.empty()) return;
        const uint8_t * p = (const uint8_t *) s.data(), * e = p + s.size();
        if (clean_utf8(p, e)) { split(s, out); return; }
        std::string t;
        while (p < e) { uint32_t cp; const int n = utf8_at(p, e, cp); put_utf8(t, n ? cp : 0xfffd); p += n ? n : 1; }
        split(t, out);
    }

    // The pre-tokenizer: groups of 1-3 digits, runs of Han and kana, and in what lies between them, first match wins:
    //   1 one of !..~ and the ASCII letters after it      4 white space up to its last line break
    //   2 [other than line breaks, L, P, S]? [L M]+       5 white space but for the last one before a visible character
    //   3 ' '? [P S]+ and the line breaks after it        6 white space
    // A character no rule takes joins the piece of its unmatched neighbours.
    void split(std::string_view s, std::vector<int32_t> & out) const {
        const char * const base = s.data(), * const e = base + s.size();
        const auto at = [&](const char * p) -> Ch {
            if (p >= e) return {0, 0};
            const uint8_t c = (uint8_t) *p;
            if (c < 0x80) return {cls_.ascii[c], 1};
            uint32_t cp = 0; const int n = utf8_at((const uint8_t *) p, (const uint8_t *) e, cp);
            return {cls_.of(cp), (uint8_t) n};
        };
        const char * gap = nullptr; uint8_t gap_seg = 0;
        const auto flush = [&](const char * to) { if (gap) { word(gap, to, out); gap = nullptr; } };
        const auto emit = [&](const char * a, const char * b) { flush(a); word(a, b, out); };

        for (const char * p = base; p < e;) {
            const Ch c = at(p);
            if (c.cls & NUM) {
                flush(p);
                const char * q = p + c.len;
                for (int i = 1; i < 3; ++i) { const Ch d = at(q); if (!(d.cls & NUM)) break; q += d.len; }
                word(p, q, out); p = q;
                continue;
            }
            // the run rules stop where the segment does: at a digit or at a change into or out of Han and kana
            const uint8_t seg = c.cls & CJK;
            const auto is = [&](Ch x, uint8_t want) { return (x.cls & want) && (x.cls & CJK) == seg; };
            const auto run = [&](const char * q, uint8_t want) { for (Ch x = at(q); is(x, want); x = at(q)) q += x.len; return q; };
            if (gap && seg != gap_seg) flush(p);

            const Ch d = at(p + c.len);
            if ((uint8_t) *p > 0x20 && (uint8_t) *p < 0x80 && (c.cls & PUNCT) && (d.cls & ALPHA)) {
                const char * q = p + 1;
                while (q < e && (uint8_t) *q < 0x80 && (cls_.ascii[(uint8_t) *q] & ALPHA)) ++q;
                emit(p, q); p = q;
            }
            else if (c.cls & WORD) { const char * q = run(p + c.len, WORD); emit(p, q); p = q; }
            else if (!(c.cls & (NL | PUNCT)) && is(d, WORD)) { const char * q = run(p + c.len + d.len, WORD); emit(p, q); p = q; }
            else if ((c.cls & PUNCT) || (*p == ' ' && is(d, PUNCT))) {
                const char * q = run(p + c.len, PUNCT);
                while (q < e && (*q == '\n' || *q == '\r') && !seg) ++q;
                emit(p, q); p = q;
            }
            else if (c.cls & WS) {
                const char * q = p, * brk = nullptr, * last = p;
                for (Ch x = c; x.cls & WS; x = at(q)) { last = q; q += x.len; if (x.cls & NL) brk = q; }
                if (brk) q = brk;
                else if (last > p && q < e && !(at(q).cls & (NUM | CJK))) q = last;
                emit(p, q); p = q;
            }
            else { if (!gap) gap = p, gap_seg = seg; p += c.len; }
        }
        flush(e);
    }
};

} // namespace

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string & gguf) { return std::make_unique<Bpe>(gguf); }

} // namespace rx
