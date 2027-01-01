// Constraints: GBNF -> a network of byte ranges -> states made on demand, each with a table of 256 successors.
// A state is a set of stacks; equal stacks and equal sets are stored once, so a state is a number and its token mask is kept.
#include "chat.h"
#include "text_schema.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <unordered_map>

namespace rx {
namespace {

[[noreturn]] void fail(const std::string & m) { throw std::runtime_error(m); }

struct Range { uint32_t lo, hi; bool operator<(const Range & b) const { return lo < b.lo; } };
constexpr uint32_t MAX_CP = 0x10ffff;

// ---------------------------------------------------------------- GBNF text -> rules

struct Elem { enum Type { Chars, Rule, Token, NotToken } type; int x; }; // x: class, rule, token id
using Seq = std::vector<Elem>;

struct Rules {
    std::vector<std::vector<Seq>> rules;
    std::vector<std::vector<Range>> classes;
    std::vector<std::string> literals;
    int root = -1;
};

class GbnfParser {
public:
    GbnfParser(const Tokenizer & tok, const std::string & text) : tok_(tok), c_(text.c_str()), e_(c_ + text.size()) {
        space(true);
        while (c_ < e_) rule();
        for (const auto & [name, id] : ids_) if (!defined_[(size_t) id]) fail("grammar: undefined rule '" + name + "'");
        const auto r = ids_.find("root");
        if (r == ids_.end()) fail("grammar: no rule 'root'");
        out.root = r->second;
    }
    Rules out;

private:
    static constexpr uint64_t NO_MAX = ~0ull, MOST = 2000; // repetitions
    static constexpr size_t MOST_RULES = 200000;
    const Tokenizer & tok_;
    const char * c_, * e_;
    std::map<std::string, int> ids_;
    std::vector<bool> defined_;
    std::map<std::vector<std::pair<uint32_t, uint32_t>>, int> class_ids_;
    int depth_ = 0;

    char at(size_t k = 0) const { return c_ + k < e_ ? c_[k] : '\0'; }
    [[noreturn]] void bad(const std::string & m) const { fail("grammar: " + m + " at '" + std::string(c_, std::min<size_t>(40, (size_t) (e_ - c_))) + "'"); }
    static bool digit(char c) { return c >= '0' && c <= '9'; }
    static bool name_char(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || digit(c) || c == '-'; }

    void space(bool lines) {
        for (;; ++c_) {
            if (at() == '#') while (c_ < e_ && *c_ != '\n' && *c_ != '\r') ++c_;
            if (!(at() == ' ' || at() == '\t' || (lines && (at() == '\n' || at() == '\r')))) return;
        }
    }
    int new_rule() { out.rules.emplace_back(); defined_.push_back(true); if (out.rules.size() > MOST_RULES) bad("too many rules"); return (int) out.rules.size() - 1; }
    int named(const std::string & n) {
        const auto [it, fresh] = ids_.emplace(n, 0);
        if (fresh) { it->second = new_rule(); defined_[(size_t) it->second] = false; }
        return it->second;
    }
    std::string name() {
        const char * a = c_;
        while (name_char(at())) ++c_;
        if (c_ == a) bad("expected a name");
        return {a, (size_t) (c_ - a)};
    }
    void rule() {
        const int id = named(name());
        space(false);
        if (at() != ':' || at(1) != ':' || at(2) != '=') bad("expected ::=");
        c_ += 3; space(true);
        auto alts = alternatives(false);
        out.rules[(size_t) id] = std::move(alts); defined_[(size_t) id] = true;
        if (c_ < e_ && at() != '\n' && at() != '\r') bad("expected the end of the rule");
        space(true);
    }
    std::vector<Seq> alternatives(bool nested) {
        if (++depth_ > 500) bad("nested too deep");
        std::vector<Seq> a{sequence(nested)};
        while (at() == '|') { ++c_; space(true); a.push_back(sequence(nested)); }
        --depth_;
        return a;
    }

    uint32_t hex(int n) {
        uint32_t v = 0;
        for (int i = 0; i < n; ++i, ++c_) {
            const char h = at();
            if (!isxdigit((unsigned char) h)) bad("expected " + std::to_string(n) + " hex digits");
            v = v << 4 | (uint32_t) (digit(h) ? h - '0' : (h | 32) - 'a' + 10);
        }
        return v;
    }
    uint32_t character() {
        if (c_ >= e_) bad("unexpected end");
        if (*c_ == '\\') {
            const char k = at(1);
            c_ += 2;
            switch (k) {
                case 'x': return hex(2);
                case 'u': return hex(4);
                case 'U': return hex(8);
                case 't': return '\t';
                case 'r': return '\r';
                case 'n': return '\n';
                case '\\': case '"': case '[': case ']': return (uint32_t) k;
                default: c_ -= 2; bad("unknown escape");
            }
        }
        uint32_t cp; const int n = Json::utf8({c_, (size_t) (e_ - c_)}, 0, cp);
        if (n == 0) bad("invalid UTF-8");
        c_ += n;
        return cp;
    }
    Elem chars(std::vector<Range> r, bool inverse) {
        std::sort(r.begin(), r.end());
        std::vector<std::pair<uint32_t, uint32_t>> v;
        for (const Range & x : r) {
            if (x.lo > x.hi || x.lo > MAX_CP) continue;
            if (!v.empty() && x.lo <= v.back().second + 1) v.back().second = std::max(v.back().second, std::min(x.hi, MAX_CP));
            else v.push_back({x.lo, std::min(x.hi, MAX_CP)});
        }
        if (inverse) { // never NUL: it ends the text for some clients
            std::vector<std::pair<uint32_t, uint32_t>> w; uint32_t from = 1;
            for (auto & [a, b] : v) { if (a > from) w.push_back({from, a - 1}); from = std::max(from, b + 1); }
            if (from <= MAX_CP) w.push_back({from, MAX_CP});
            v = w;
        }
        const auto [it, fresh] = class_ids_.emplace(v, (int) out.classes.size());
        if (fresh) { out.classes.emplace_back(); for (auto & [a, b] : v) out.classes.back().push_back({a, b}); }
        return {Elem::Chars, it->second};
    }
    int token() { // <[id]> or <text>
        const char * a = c_;
        if (at() != '<') bad("expected '<'");
        if (at(1) == '[') {
            c_ += 2;
            const int64_t id = (int64_t) number();
            if (at() != ']' || at(1) != '>') bad("expected ']>'");
            c_ += 2;
            if (id >= tok_.size()) bad("no such token");
            return (int) id;
        }
        while (c_ < e_ && *c_ != '>') ++c_;
        if (c_ >= e_) bad("expected '>'");
        ++c_;
        const std::string t(a, (size_t) (c_ - a));
        const auto ids = tok_.encode(t, true);
        if (ids.size() != 1) fail("grammar: '" + t + "' is not one token");
        return ids[0];
    }
    uint64_t number() {
        if (!digit(at())) bad("expected a number");
        uint64_t v = 0;
        for (; digit(at()); ++c_) v = std::min<uint64_t>(v * 10 + (uint64_t) (*c_ - '0'), 1ull << 40);
        return v;
    }

    Seq sequence(bool nested) {
        Seq s;
        size_t last = 0; // where the item a repetition applies to starts
        uint64_t weight = 0; // copies the last item already stands for; 0: nothing to repeat
        const auto repeat = [&](uint64_t lo, uint64_t hi) {
            if (!weight) bad("nothing to repeat");
            if (lo > MOST || (hi != NO_MAX && hi > MOST)) bad("too many repetitions");
            if (hi < lo) bad("bad repetition");
            const uint64_t n = std::max<uint64_t>(1, hi != NO_MAX && hi > 0 ? hi : lo);
            if (weight * n >= MOST * 10) bad("too many repetitions");
            const Seq item(s.begin() + (long) last, s.end());
            s.resize(last);
            for (uint64_t i = 0; i < lo; ++i) s.insert(s.end(), item.begin(), item.end());
            int next = -1;
            if (hi == NO_MAX) { next = new_rule(); Seq a = item; a.push_back({Elem::Rule, next}); out.rules[(size_t) next] = {std::move(a), {}}; }
            else for (uint64_t i = lo; i < hi; ++i) {
                const int r = new_rule();
                Seq a = item; if (next >= 0) a.push_back({Elem::Rule, next});
                out.rules[(size_t) r] = {std::move(a), {}}; next = r;
            }
            if (next >= 0) s.push_back({Elem::Rule, next});
            weight *= n;
        };
        for (;;) {
            const char c = at();
            if (c == '"') {
                ++c_; last = s.size(); weight = 1;
                std::string lit;
                while (at() != '"' || c_ >= e_) { const uint32_t cp = character(); s.push_back(chars({{cp, cp}}, false)); Json::put_utf8(lit, cp); }
                ++c_; out.literals.push_back(std::move(lit));
                if (last == s.size()) { s.push_back({Elem::Rule, empty_rule()}); }
            }
            else if (c == '[') {
                ++c_; last = s.size(); weight = 1;
                const bool inverse = at() == '^';
                if (inverse) ++c_;
                std::vector<Range> r;
                while (at() != ']' || c_ >= e_) {
                    const uint32_t a = character();
                    if (at() == '-' && at(1) != ']') { ++c_; r.push_back({a, character()}); } else r.push_back({a, a});
                }
                ++c_; s.push_back(chars(std::move(r), inverse));
            }
            else if (c == '<' || c == '!') {
                if (c == '!') ++c_;
                last = s.size(); weight = 1;
                s.push_back({c == '!' ? Elem::NotToken : Elem::Token, token()});
            }
            else if (name_char(c)) { last = s.size(); weight = 1; s.push_back({Elem::Rule, named(name())}); }
            else if (c == '(') {
                ++c_; space(true);
                const size_t before = out.rules.size();
                auto a = alternatives(true);
                if (at() != ')') bad("expected ')'");
                ++c_;
                const int r = new_rule(); out.rules[(size_t) r] = std::move(a);
                last = s.size(); weight = out.rules.size() - before;
                s.push_back({Elem::Rule, r});
            }
            else if (c == '.') { ++c_; last = s.size(); weight = 1; s.push_back(chars({}, true)); }
            else if (c == '*') { ++c_; repeat(0, NO_MAX); }
            else if (c == '+') { ++c_; repeat(1, NO_MAX); }
            else if (c == '?') { ++c_; repeat(0, 1); }
            else if (c == '{') {
                ++c_; space(nested);
                const uint64_t lo = number(); uint64_t hi = lo;
                space(nested);
                if (at() == ',') { ++c_; space(nested); hi = digit(at()) ? number() : NO_MAX; space(nested); }
                if (at() != '}') bad("expected '}'");
                ++c_; repeat(lo, hi);
            }
            else return s;
            space(nested);
        }
    }
    int empty_ = -1;
    int empty_rule() { if (empty_ < 0) { empty_ = new_rule(); out.rules[(size_t) empty_] = {{}}; } return empty_; }
};

// ---------------------------------------------------------------- rules -> network

struct ByteRange { uint8_t lo, hi; bool operator<(const ByteRange & b) const { return lo != b.lo ? lo < b.lo : hi < b.hi; } bool operator==(const ByteRange &) const = default; };
struct ByteStep { uint8_t lo, hi; int to; }; // to: a byte node, -1 when the character is complete

struct Network {
    struct Node { Elem::Type type; int x; int next; }; // Chars: x is a byte node. next: -1 at the end of the rule
    std::vector<Node> nodes;
    std::vector<std::vector<int>> starts;  // per rule: the first node of each alternative, -1 for an empty one
    std::vector<std::vector<ByteStep>> bytes;
    int root;
    std::vector<int32_t> spelled;          // control tokens written out in the grammar: the only ones it may produce

    Network(const Rules & r, const Tokenizer & tok) : root(r.root) {
        std::vector<int> cls;
        for (const auto & c : r.classes) cls.push_back(byte_node(c));
        starts.resize(r.rules.size());
        for (size_t i = 0; i < r.rules.size(); ++i)
            for (const Seq & s : r.rules[i]) {
                int next = -1;
                for (size_t k = s.size(); k-- > 0;) { nodes.push_back({s[k].type, s[k].type == Elem::Chars ? cls[(size_t) s[k].x] : s[k].x, next}); next = (int) nodes.size() - 1; }
                starts[i].push_back(next);
            }
        no_left_recursion();
        std::set<int32_t> sp;
        for (const std::string & l : r.literals) if (l.find('<') != l.npos) for (int32_t t : tok.encode(l, true)) if (tok.is_control(t)) sp.insert(t);
        spelled.assign(sp.begin(), sp.end());
    }

private:
    using Bytes = std::vector<ByteRange>;
    std::map<std::vector<Bytes>, int> memo_;

    static void utf8(uint32_t lo, uint32_t hi, std::vector<Bytes> & out) {
        static const uint32_t top[] = {0x7f, 0x7ff, 0xd7ff, 0xdfff, 0xffff};
        for (const uint32_t t : top) if (lo <= t && hi > t) { utf8(lo, t, out); utf8(t + 1, hi, out); return; }
        if (lo >= 0xd800 && hi <= 0xdfff) return;
        const int n = hi <= 0x7f ? 1 : hi <= 0x7ff ? 2 : hi <= 0xffff ? 3 : 4;
        for (int i = 1; i < n; ++i) {
            const uint32_t m = (1u << (6 * i)) - 1;
            if ((lo & ~m) == (hi & ~m)) continue;
            if (lo & m) { utf8(lo, lo | m, out); utf8((lo | m) + 1, hi, out); return; }
            if ((hi & m) != m) { utf8(lo, (hi & ~m) - 1, out); utf8(hi & ~m, hi, out); return; }
        }
        std::string a, b; Json::put_utf8(a, lo); Json::put_utf8(b, hi);
        Bytes s;
        for (int i = 0; i < n; ++i) s.push_back({(uint8_t) a[(size_t) i], (uint8_t) b[(size_t) i]});
        out.push_back(s);
    }
    int byte_node(const std::vector<Range> & c) {
        std::vector<Bytes> s;
        for (const Range & r : c) utf8(r.lo, r.hi, s);
        return byte_node(std::move(s));
    }
    int byte_node(std::vector<Bytes> s) {
        std::sort(s.begin(), s.end());
        s.erase(std::unique(s.begin(), s.end()), s.end());
        if (const auto it = memo_.find(s); it != memo_.end()) return it->second;
        std::array<bool, 257> cut{};
        for (const Bytes & b : s) cut[b[0].lo] = cut[b[0].hi + 1u] = true;
        std::vector<ByteStep> steps;
        for (int a = 0; a < 256;) {
            int e = a + 1; while (e < 256 && !cut[(size_t) e]) ++e;
            std::vector<Bytes> rest; bool done = false;
            for (const Bytes & b : s) if (b[0].lo <= a && a <= b[0].hi) { if (b.size() == 1) done = true; else rest.emplace_back(b.begin() + 1, b.end()); }
            if (done || !rest.empty()) {
                const int to = done ? -1 : byte_node(std::move(rest));
                if (!steps.empty() && steps.back().to == to && steps.back().hi + 1 == a) steps.back().hi = (uint8_t) (e - 1);
                else steps.push_back({(uint8_t) a, (uint8_t) (e - 1), to});
            }
            a = e;
        }
        bytes.push_back(std::move(steps));
        memo_[s] = (int) bytes.size() - 1;
        return (int) bytes.size() - 1;
    }

    // A rule that starts with itself would pile up stacks without reading anything. Loops through a last position do not grow
    void no_left_recursion() const {
        const size_t n = starts.size();
        std::vector<bool> empty(n);
        for (bool more = true; more;) {
            more = false;
            for (size_t i = 0; i < n; ++i) if (!empty[i]) for (int k : starts[i]) {
                while (k >= 0 && nodes[(size_t) k].type == Elem::Rule && empty[(size_t) nodes[(size_t) k].x]) k = nodes[(size_t) k].next;
                if (k < 0) { empty[i] = more = true; break; }
            }
        }
        struct Edge { int to; bool grows; };
        std::vector<std::vector<Edge>> g(n);
        for (size_t i = 0; i < n; ++i) for (int k : starts[i])
            for (; k >= 0 && nodes[(size_t) k].type == Elem::Rule; k = nodes[(size_t) k].next) {
                g[i].push_back({nodes[(size_t) k].x, nodes[(size_t) k].next >= 0});
                if (!empty[(size_t) nodes[(size_t) k].x]) break;
            }
        // strongly connected components (Tarjan, without recursion): a growing edge inside one is the fault
        std::vector<int> num(n, -1), low(n), comp(n, -1), st;
        int t = 0, nc = 0;
        std::vector<std::pair<int, size_t>> call;
        for (size_t r = 0; r < n; ++r) {
            if (num[r] >= 0) continue;
            call.push_back({(int) r, 0});
            while (!call.empty()) {
                auto & [v, i] = call.back();
                const size_t u = (size_t) v;
                if (i == 0 && num[u] < 0) { num[u] = low[u] = t++; st.push_back(v); }
                if (i < g[u].size()) {
                    const size_t w = (size_t) g[u][i++].to;
                    if (num[w] < 0) call.push_back({(int) w, 0}); else if (comp[w] < 0) low[u] = std::min(low[u], num[w]);
                    continue;
                }
                if (low[u] == num[u]) { for (int w = -1; w != (int) u;) { w = st.back(); st.pop_back(); comp[(size_t) w] = nc; } ++nc; }
                const int lo = low[u];
                call.pop_back();
                if (!call.empty()) low[(size_t) call.back().first] = std::min(low[(size_t) call.back().first], lo);
            }
        }
        for (size_t i = 0; i < n; ++i) for (const Edge & e : g[i]) if (e.grows && comp[i] == comp[(size_t) e.to]) fail("grammar: left recursion");
    }
};

// ---------------------------------------------------------------- the vocabulary as a tree of bytes

struct Trie { // nodes in depth-first order
    std::vector<uint8_t> byte, depth, flags, longest;              // of the edge into the node; longest: bytes from it to the end of a token
    std::vector<uint32_t> skip, first;                             // the node after the subtree; first token of the subtree in `order`
    std::vector<std::array<uint64_t, 2>> ascii;                    // bytes below 0x80 in the subtree, this edge included
    std::vector<int32_t> order;                                    // token ids sorted by their bytes
    std::vector<uint64_t> all;                                     // the set of them
    std::vector<int32_t> eog;
    int32_t nul = -1;                                              // the token of a zero byte: never allowed
    int size = 0;
    enum : uint8_t { TOKEN = 1, HIGH = 2, SPLIT = 4 };             // a token ends here; bytes above 0x7f; and not only whole characters

    explicit Trie(const Tokenizer & tok) : nul(tok.find(std::string_view("", 1))), size(tok.size()) {
        std::vector<std::string> text((size_t) size);
        for (int32_t t = 0; t < size; ++t) {
            if (tok.is_eog(t)) { eog.push_back(t); continue; }
            if (tok.is_control(t)) continue;
            text[(size_t) t] = tok.piece(t, true);
            if (!text[(size_t) t].empty()) order.push_back(t);
        }
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return text[(size_t) a] < text[(size_t) b]; });
        all.assign(((size_t) size + 63) / 64, 0);
        for (int32_t t : order) all[(size_t) t >> 6] |= 1ull << (t & 63);
        std::vector<uint32_t> open;
        std::string_view prev;
        const auto close = [&](size_t to) {
            while (open.size() > to) {
                const uint32_t i = open.back(); open.pop_back();
                skip[i] = (uint32_t) byte.size();
                if (!open.empty()) { const uint32_t up = open.back(); ascii[up][0] |= ascii[i][0]; ascii[up][1] |= ascii[i][1]; longest[up] = std::max<uint8_t>(longest[up], (uint8_t) (longest[i] + 1)); }
            }
        };
        for (uint32_t k = 0; k < order.size(); ++k) {
            const std::string & s = text[(size_t) order[k]];
            if (s.size() > 255) fail("grammar: a token of more than 255 bytes");
            size_t same = 0; while (same < s.size() && same < prev.size() && s[same] == prev[same]) ++same;
            close(same);
            for (size_t d = same; d < s.size(); ++d) {
                const uint8_t b = (uint8_t) s[d];
                open.push_back((uint32_t) byte.size());
                byte.push_back(b); depth.push_back((uint8_t) d); flags.push_back(0); longest.push_back(1); skip.push_back(0); first.push_back(k);
                ascii.push_back(b < 0x80 ? std::array<uint64_t, 2>{b < 64 ? 1ull << b : 0, b >= 64 ? 1ull << (b - 64) : 0} : std::array<uint64_t, 2>{});
            }
            flags[open.back()] |= TOKEN;
            prev = s;
        }
        close(0);
        // for the text of each token seen from each of its nodes: is it characters, the last one perhaps cut?
        open.clear();
        for (uint32_t i = 0; i < byte.size(); ++i) {
            open.resize(depth[i]); open.push_back(i);
            if (!(flags[i] & TOKEN)) continue;
            const std::string & s = text[(size_t) order[first[i]]];
            std::vector<uint8_t> f(s.size() + 1);
            for (size_t d = s.size(); d-- > 0;) {
                const uint8_t b = (uint8_t) s[d];
                if (b < 0x80) { f[d] = f[d + 1]; continue; }
                const size_t n = b >= 0xc2 && b < 0xe0 ? 2 : b >= 0xe0 && b < 0xf0 ? 3 : b >= 0xf0 && b < 0xf5 ? 4 : 0;
                bool ok = n > 0;
                for (size_t j = 1; ok && j < n && d + j < s.size(); ++j) ok = ((uint8_t) s[d + j] & 0xc0) == 0x80;
                if (ok && d + 1 < s.size()) { const uint8_t c = (uint8_t) s[d + 1]; ok = !(b == 0xe0 && c < 0xa0) && !(b == 0xed && c >= 0xa0) && !(b == 0xf0 && c < 0x90) && !(b == 0xf4 && c >= 0x90); }
                f[d] = HIGH | (ok ? f[std::min(d + n, s.size())] & SPLIT : SPLIT);
            }
            for (size_t d = 0; d < s.size(); ++d) flags[open[d]] |= f[d];
        }
    }
    uint32_t last(uint32_t i) const { return skip[i] < byte.size() ? first[skip[i]] : (uint32_t) order.size(); }

    static std::shared_ptr<const Trie> of(const Tokenizer & tok) { // built once: 30 ms
        static std::mutex m; static const Tokenizer * owner = nullptr; static std::shared_ptr<const Trie> t;
        const std::lock_guard<std::mutex> l(m);
        if (owner != &tok || !t || t->size != tok.size()) { t = std::make_shared<Trie>(tok); owner = &tok; }
        return t;
    }
};

// ---------------------------------------------------------------- states

class Machine {
public:
    Machine(std::shared_ptr<const Network> n, std::shared_ptr<const Trie> t) : net(std::move(n)), trie(std::move(t)) {
        frames_.push_back({0, -1}); // 0: everything read, the text may end here
        std::vector<int> f; std::vector<uint64_t> seen;
        for (int s : net->starts[(size_t) net->root]) close(s, -1, f, seen);
        start = intern(f);
    }
    const std::shared_ptr<const Network> net;
    const std::shared_ptr<const Trie> trie;
    int start;                                                  // -1: nothing can be generated

    bool full() const { return states_.size() > 60000 || frames_.size() > 4000000; }
    bool can_end(int s) const { return states_[(size_t) s].end; }
    int step(int s, uint8_t b) {
        State & x = states_[(size_t) s];
        if (!x.to) fill(s);
        return (*states_[(size_t) s].to)[b];
    }
    int walk(int s, std::string_view t) { for (size_t i = 0; s >= 0 && i < t.size(); ++i) s = step(s, (uint8_t) t[i]); return s; }

    // the state after a token of this text, -1 if it cannot come. text_ok false: only where the grammar names the token itself
    int token(int s, int32_t t, std::string_view text, bool text_ok) {
        const int w = text_ok && !text.empty() ? walk(s, text) : -1;
        if (!states_[(size_t) s].tokens) return w;
        std::vector<int> f; std::vector<uint64_t> seen;
        if (w >= 0) f = states_[(size_t) w].frames;
        const std::vector<int> from = states_[(size_t) s].frames;
        for (int i : from) {
            if (i == 0) continue;
            const Pos p = pos_[(size_t) frames_[(size_t) i].at];
            if (p.type == Elem::Token ? p.x == t : p.type == Elem::NotToken && p.x != t && t != trie->nul) close(p.next, frames_[(size_t) i].parent, f, seen);
        }
        return intern(f);
    }

    // the set of allowed tokens, one bit each
    const std::vector<uint64_t> & mask(int s, const Tokenizer & tok) {
        if (const auto it = masks_.find(s); it != masks_.end()) return it->second;
        if (masks_.size() >= 512) masks_.clear();
        return masks_[s] = make_mask(s, tok);
    }

    // the same state in a machine without history
    static int move(const Machine & a, int s, Machine & b) {
        std::unordered_map<int, int> done{{0, 0}, {-1, -1}};
        std::vector<int> f;
        for (int i : a.states_[(size_t) s].frames) {
            std::vector<int> path;
            for (int k = i; !done.contains(k); k = a.frames_[(size_t) k].parent) path.push_back(k);
            for (size_t j = path.size(); j-- > 0;) {
                const Frame & x = a.frames_[(size_t) path[j]];
                const int up = done.at(x.parent);
                done[path[j]] = x.at < 0 ? b.frame(x.at, up) : b.top(a.pos_[(size_t) x.at], up);
            }
            f.push_back(done.at(i));
        }
        return b.intern(f);
    }

private:
    struct Pos { Elem::Type type; int x, next; };               // what is read next: a byte node or a token, and the node after it
    struct Frame { int at, parent; };                            // at >= 0: a Pos, the top of a stack. < 0: ~node to go on with after a rule
    struct State {
        std::vector<int> frames;
        std::unique_ptr<std::array<int, 256>> to;
        bool end = false, tokens = false;
        // most characters lead to the same state: which one, and which characters (`high`: all above 0x7f)
        int usual = -2; bool usual_high = false; std::array<uint64_t, 2> usual_ascii{};
        // so texts of these bytes, up to a length, are allowed without a walk
        int run = -1; bool run_high = false; std::array<uint64_t, 2> run_ascii{};
    };
    struct VecHash { size_t operator()(const std::vector<int> & v) const { uint64_t h = v.size(); for (int x : v) h = (h ^ (uint32_t) x) * 0x9e3779b97f4a7c15ull, h ^= h >> 29; return h; } };

    std::vector<Pos> pos_;
    std::vector<Frame> frames_;
    std::vector<State> states_;
    std::map<std::array<int, 3>, int> pos_ids_;
    std::unordered_map<uint64_t, int> frame_ids_;
    std::unordered_map<std::vector<int>, int, VecHash> state_ids_;
    std::unordered_map<int, std::vector<uint64_t>> masks_;

    int frame(int at, int parent) {
        const auto [it, fresh] = frame_ids_.emplace((uint64_t) (uint32_t) at << 32 | (uint32_t) parent, (int) frames_.size());
        if (fresh) {
            if (frames_.size() > 16000000) throw std::runtime_error("grammar too complex");
            frames_.push_back({at, parent});
        }
        return it->second;
    }
    int top(const Pos & p, int parent) {
        const auto [it, fresh] = pos_ids_.emplace(std::array<int, 3>{p.type, p.x, p.next}, (int) pos_.size());
        if (fresh) pos_.push_back(p);
        return frame(it->second, parent);
    }
    // the stacks that `node` on top of `parent` stands for, rules entered and left until something has to be read
    void close(int node, int parent, std::vector<int> & out, std::vector<uint64_t> & seen) {
        std::vector<std::pair<int, int>> work{{node, parent}};
        while (!work.empty()) {
            auto [cur, par] = work.back(); work.pop_back();
            for (;;) {
                if (cur < 0) {
                    if (par < 0) { out.push_back(0); break; }
                    const Frame f = frames_[(size_t) par];
                    cur = ~f.at; par = f.parent;
                    continue;
                }
                const Network::Node n = net->nodes[(size_t) cur];
                if (n.type != Elem::Rule) { out.push_back(top({n.type, n.x, n.next}, par)); break; }
                const int up = n.next < 0 ? par : frame(~n.next, par);
                const uint64_t key = (uint64_t) (uint32_t) n.x << 32 | (uint32_t) up;
                if (std::find(seen.begin(), seen.end(), key) != seen.end()) break;
                if (seen.size() > 50000) throw std::runtime_error("grammar too complex"); // the search above is linear: an ambiguous grammar would take hours
                seen.push_back(key);
                const auto & alts = net->starts[(size_t) n.x];
                for (size_t i = alts.size(); i-- > 1;) work.emplace_back(alts[i], up);
                cur = alts[0]; par = up;
            }
        }
    }
    int intern(std::vector<int> & f) {
        if (f.empty()) return -1;
        std::sort(f.begin(), f.end());
        f.erase(std::unique(f.begin(), f.end()), f.end());
        const auto [it, fresh] = state_ids_.emplace(f, (int) states_.size());
        if (fresh) {
            if (states_.size() > 500000) throw std::runtime_error("grammar too complex");
            State s; s.frames = f; s.end = f[0] == 0;
            for (int i : f) if (i) s.tokens = s.tokens || pos_[(size_t) frames_[(size_t) i].at].type != Elem::Chars;
            states_.push_back(std::move(s));
        }
        return it->second;
    }

    void fill(int s) {
        const std::vector<int> f = states_[(size_t) s].frames;
        auto to = std::make_unique<std::array<int, 256>>(); to->fill(-1);
        std::array<bool, 257> cut{};
        for (int i : f) {
            if (!i) continue;
            const Pos & p = pos_[(size_t) frames_[(size_t) i].at];
            if (p.type == Elem::Chars) for (const ByteStep & b : net->bytes[(size_t) p.x]) cut[b.lo] = cut[b.hi + 1u] = true;
        }
        std::vector<int> out; std::vector<uint64_t> seen;
        for (int a = 0; a < 256;) {
            int e = a + 1; while (e < 256 && !cut[(size_t) e]) ++e;
            out.clear(); seen.clear();
            for (int i : f) {
                if (!i) continue;
                const Frame fr = frames_[(size_t) i]; const Pos p = pos_[(size_t) fr.at];
                if (p.type != Elem::Chars) continue;
                for (const ByteStep & b : net->bytes[(size_t) p.x]) {
                    if (a < b.lo || a > b.hi) continue;
                    if (b.to < 0) close(p.next, fr.parent, out, seen); else out.push_back(top({Elem::Chars, b.to, p.next}, fr.parent));
                    break;
                }
            }
            const int t = intern(out);
            std::fill(to->begin() + a, to->begin() + e, t);
            a = e;
        }
        states_[(size_t) s].to = std::move(to);
    }

    // does every character of n more bytes lead from s to `home`?
    bool leads(int s, int n, int lo, int hi, int home, std::vector<int> & known) {
        if (s < 0) return false;
        for (int b = lo; b <= hi; ++b) {
            const int t = step(s, (uint8_t) b);
            if (n == 1) { if (t != home) return false; continue; }
            if (t < 0) return false;
            if (std::find(known.begin(), known.end(), t * 4 + n - 1) != known.end()) continue;
            if (!leads(t, n - 1, 0x80, 0xbf, home, known)) return false;
            known.push_back(t * 4 + n - 1);
        }
        return true;
    }
    void find_usual(int s) {
        const int home = step(s, 'a');
        std::array<uint64_t, 2> l{};
        bool high = false;
        if (home >= 0) {
            for (int b = 0; b < 128; ++b) if (step(s, (uint8_t) b) == home) l[(size_t) b >> 6] |= 1ull << (b & 63);
            std::vector<int> known;
            const auto from = [&](int a, int b, int n, int lo, int hi) { for (int x = a; x <= b; ++x) if (!leads(step(s, (uint8_t) x), n, lo, hi, home, known)) return false; return true; };
            high = step(s, 0xe4) >= 0 && from(0xc2, 0xdf, 1, 0x80, 0xbf) && from(0xe0, 0xe0, 2, 0xa0, 0xbf) && from(0xe1, 0xec, 2, 0x80, 0xbf) && from(0xed, 0xed, 2, 0x80, 0x9f) &&
                   from(0xee, 0xef, 2, 0x80, 0xbf) && from(0xf0, 0xf0, 3, 0x90, 0xbf) && from(0xf1, 0xf3, 3, 0x80, 0xbf) && from(0xf4, 0xf4, 3, 0x80, 0x8f);
        }
        State & x = states_[(size_t) s];
        x.usual = home; x.usual_ascii = l; x.usual_high = high;
    }
    void find_run(int s) {
        std::array<uint64_t, 2> l{}; bool high = false; int n = 0;
        for (int at = s; at >= 0 && n < 16;) { // most tokens are shorter
            if (states_[(size_t) at].usual == -2) find_usual(at);
            const State & x = states_[(size_t) at];
            if (x.usual < 0) break;
            if (n > 0) {
                const std::array<uint64_t, 2> both{l[0] & x.usual_ascii[0], l[1] & x.usual_ascii[1]};
                const int less = __builtin_popcountll(l[0]) + __builtin_popcountll(l[1]) - __builtin_popcountll(both[0]) - __builtin_popcountll(both[1]);
                if (less > 8 || (high && !x.usual_high)) break; // rather a shorter run of more characters
                l = both;
            }
            else { l = x.usual_ascii; high = x.usual_high; }
            if (x.usual == at) { n = 255; break; }
            ++n; at = x.usual;
        }
        State & x = states_[(size_t) s];
        x.run = n; x.run_ascii = l; x.run_high = high;
    }

    std::vector<uint64_t> make_mask(int s, const Tokenizer & tok) {
        const Trie & t = *trie;
        std::vector<std::pair<uint32_t, uint32_t>> runs; // of `order`, allowed
        size_t n_ok = 0;
        const auto add = [&](uint32_t a, uint32_t b) { n_ok += b - a; if (!runs.empty() && runs.back().second == a) runs.back().second = b; else runs.push_back({a, b}); };
        std::array<int, 257> at; at[0] = s;
        for (uint32_t i = 0; i < t.byte.size();) {
            const int from = at[t.depth[i]];
            if (states_[(size_t) from].run < 0) find_run(from);
            const State & x = states_[(size_t) from];
            if (t.longest[i] <= x.run && !(t.ascii[i][0] & ~x.run_ascii[0]) && !(t.ascii[i][1] & ~x.run_ascii[1]) && (!(t.flags[i] & Trie::HIGH) || (x.run_high && !(t.flags[i] & Trie::SPLIT)))) {
                add(t.first[i], t.last(i)); i = t.skip[i];
                continue;
            }
            const int to = step(from, t.byte[i]);
            if (to < 0) { i = t.skip[i]; continue; }
            if (t.flags[i] & Trie::TOKEN) add(t.first[i], t.first[i] + 1);
            at[t.depth[i] + 1u] = to; ++i;
        }
        std::vector<uint64_t> m;
        const auto flip = [&](uint32_t a, uint32_t b) { for (; a < b; ++a) { const uint32_t id = (uint32_t) t.order[a]; m[id >> 6] ^= 1ull << (id & 63); } };
        if (n_ok * 2 > t.order.size()) {
            m = t.all; uint32_t a = 0;
            for (auto & [b, e] : runs) { flip(a, b); a = e; }
            flip(a, (uint32_t) t.order.size());
        }
        else { m.assign(t.all.size(), 0); for (auto & [b, e] : runs) flip(b, e); }
        const auto set = [&](int32_t id) { m[(size_t) id >> 6] |= 1ull << (id & 63); };
        for (int32_t c : net->spelled) if (walk(s, tok.piece(c, true)) >= 0) set(c);
        if (states_[(size_t) s].tokens) for (int i : states_[(size_t) s].frames) {
            if (!i) continue;
            const Pos p = pos_[(size_t) frames_[(size_t) i].at];
            if (p.type == Elem::Token) set(p.x);
            if (p.type == Elem::NotToken) for (int32_t id = 0; id < t.size; ++id) if (id != p.x && id != t.nul) set(id);
        }
        for (int32_t e : t.eog) m[(size_t) e >> 6] = can_end(s) ? m[(size_t) e >> 6] | 1ull << (e & 63) : m[(size_t) e >> 6] & ~(1ull << (e & 63));
        return m;
    }
};

// ---------------------------------------------------------------- the constraint
// A constraint and its clones share the machine: they belong to one thread.

class Grammar final : public Constraint {
public:
    enum Phase { Reasoning, Waiting, On, Off }; // Off: a token came that the grammar does not know, it gives up

    Grammar(const Tokenizer & tok, const std::string & gbnf) : tok_(tok) {
        const GbnfParser p(tok, gbnf);
        m_ = std::make_shared<Machine>(std::make_shared<const Network>(p.out, tok), Trie::of(tok));
        s_ = m_->start;
        if (s_ < 0) fail("grammar: it matches nothing");
    }
    // reasoning: wait for </think> first. trigger: then wait for this text, which the grammar starts with; empty: at once
    void wait_for(bool reasoning, std::string trigger) {
        trigger_ = std::move(trigger);
        phase_ = reasoning ? Reasoning : trigger_.empty() ? On : Waiting;
        at_start_ = phase_ == Waiting;
    }

    bool active() const override { return phase_ == On; }
    bool allows(int32_t t) override {
        if (phase_ != On || t < 0) return true;
        if (tok_.is_eog(t)) return m_->can_end(s_);
        return m_->token(s_, t, tok_.piece(t, true), text_ok(t)) >= 0;
    }
    void mask(float * logits, int n) override {
        if (phase_ != On) return;
        const auto & m = m_->mask(s_, tok_);
        const float no = -std::numeric_limits<float>::infinity();
        const int size = std::min(n, m_->trie->size);
        for (int w = 0; w * 64 < size; ++w) {
            const uint64_t bits = m[(size_t) w];
            float * l = logits + w * 64;
            const int k = std::min(64, size - w * 64);
            if (bits == ~0ull) continue;
            if (bits == 0) { std::fill(l, l + k, no); continue; }
            uint64_t off = ~bits & (k == 64 ? ~0ull : ((1ull << k) - 1));
            for (; off; off &= off - 1) l[__builtin_ctzll(off)] = no;
        }
        for (int i = size; i < n; ++i) logits[i] = no;
    }
    void accept(int32_t t) override {
        if (phase_ == Off || tok_.is_eog(t)) return;
        if (phase_ == On) {
            const int s = m_->token(s_, t, tok_.piece(t, true), text_ok(t));
            if (s < 0) { phase_ = Off; return; }
            s_ = s;
            if (m_->full()) { auto fresh = std::make_shared<Machine>(m_->net, m_->trie); s_ = Machine::move(*m_, s_, *fresh); m_ = std::move(fresh); }
            return;
        }
        seen_ += tok_.piece(t, true);
        if (phase_ == Reasoning) {
            const size_t k = seen_.find("</think>");
            if (k == seen_.npos) { keep(8); return; }
            seen_.erase(0, k + 8);
            phase_ = Waiting; at_start_ = false;
            if (trigger_.empty()) { begin(seen_); return; }
        }
        if (at_start_) { // the model may open a reasoning of its own
            const size_t k = seen_.find_first_not_of(" \t\r\n\v\f");
            if (k == seen_.npos) return;
            const std::string_view s = std::string_view(seen_).substr(k);
            if (s.size() < 7 && std::string_view("<think>").substr(0, s.size()) == s) return;
            at_start_ = false;
            if (s.substr(0, 7) == "<think>") { seen_ = s.substr(7); phase_ = Reasoning; return; }
        }
        for (size_t k = seen_.find(trigger_); k != seen_.npos; k = seen_.find(trigger_, k + 1)) if (begin(std::string_view(seen_).substr(k))) return;
        keep(trigger_.size());
    }
    std::unique_ptr<Constraint> clone() const override { return std::make_unique<Grammar>(*this); }

private:
    const Tokenizer & tok_;
    std::shared_ptr<Machine> m_;
    int s_;
    Phase phase_ = On;
    bool at_start_ = false;
    std::string trigger_, seen_;

    bool text_ok(int32_t t) const { return !tok_.is_control(t) || std::binary_search(m_->net->spelled.begin(), m_->net->spelled.end(), t); }
    void keep(size_t n) { if (seen_.size() >= n) seen_.erase(0, seen_.size() - n + 1); }
    bool begin(std::string_view t) {
        const int s = m_->walk(m_->start, t);
        if (s < 0) { if (trigger_.empty()) phase_ = Off; return false; }
        s_ = s; phase_ = On;
        return true;
    }
};

// ---------------------------------------------------------------- JSON schema -> GBNF

std::string literal(std::string_view s) {
    std::string o = "\"";
    for (char c : s) { if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else { if (c == '"' || c == '\\') o += '\\'; o += c; } }
    return o + "\"";
}
std::string json_literal(const Json & v) { return literal(v.dump()); }

std::string class_char(uint32_t c) {
    char b[12];
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) return std::string(1, (char) c);
    snprintf(b, sizeof b, c < 0x100 ? "\\x%02X" : c < 0x10000 ? "\\u%04X" : "\\U%08X", c);
    return b;
}

using Ranges = std::vector<Range>;
Ranges sorted(Ranges r) {
    std::sort(r.begin(), r.end());
    Ranges o;
    for (const Range & x : r) if (!o.empty() && x.lo <= o.back().hi + 1) o.back().hi = std::max(o.back().hi, x.hi); else o.push_back(x);
    return o;
}
Ranges inverse(const Ranges & r) {
    Ranges o; uint32_t from = 0;
    for (const Range & x : sorted(r)) { if (x.lo > from) o.push_back({from, x.lo - 1}); from = x.hi + 1; }
    if (from <= MAX_CP) o.push_back({from, MAX_CP});
    return o;
}
// one of these characters as it stands in a JSON string
std::string json_chars(const Ranges & set) {
    std::string plain, escaped;
    const auto has = [&](uint32_t c) { return std::any_of(set.begin(), set.end(), [&](const Range & r) { return r.lo <= c && c <= r.hi; }); };
    static const Ranges bare = inverse({{0, 0x1f}, {'"', '"'}, {'\\', '\\'}, {0x7f, 0x7f}, {0xd800, 0xdfff}});
    for (const Range & a : sorted(set)) for (const Range & b : bare) {
        const uint32_t lo = std::max(a.lo, b.lo), hi = std::min(a.hi, b.hi);
        if (lo > hi) continue;
        plain += class_char(lo);
        if (hi > lo) plain += "-" + class_char(hi);
    }
    for (const auto & [c, e] : {std::pair{'"', '"'}, {'\\', '\\'}, {'\n', 'n'}, {'\r', 'r'}, {'\t', 't'}, {'\b', 'b'}, {'\f', 'f'}}) if (has((uint32_t) c)) escaped += class_char((uint32_t) e);
    if (plain.empty() && escaped.empty()) fail("pattern: a class without characters");
    if (escaped.empty()) return "[" + plain + "]";
    if (plain.empty()) return "(\"\\\\\" [" + escaped + "])";
    return "([" + plain + "] | \"\\\\\" [" + escaped + "])";
}

class PatternWriter { // ECMAScript regular expression -> GBNF of the JSON string's inside
public:
    explicit PatternWriter(const std::string & p) : p_(p) {}
    std::string write() {
        std::string s = alternation();
        if (i_ < p_.size()) fail("pattern: unbalanced parentheses");
        return s;
    }
private:
    const std::string & p_;
    size_t i_ = 0;
    int depth_ = 0;

    bool more() const { return i_ < p_.size(); }
    // not anchored: anything may stand before or after
    std::string alternation() {
        if (++depth_ > 100) fail("pattern: nested too deep");
        const bool outer = depth_ == 1;
        std::string o; bool any = false;
        do {
            if (any) { o += " | "; ++i_; }
            any = true;
            bool head = false, tail = false;
            while (more() && p_[i_] == '^') { head = true; ++i_; }
            std::string s;
            while (more() && p_[i_] != '|' && p_[i_] != ')') {
                if (p_[i_] == '$') { tail = true; ++i_; continue; }
                s += (s.empty() ? "" : " ") + quantified();
            }
            if (outer && !head) s = "char* " + s;
            if (outer && !tail) s += " char*";
            o += s.empty() ? "\"\"" : s;
        } while (more() && p_[i_] == '|');
        --depth_;
        return o;
    }
    std::string quantified() {
        const std::string a = atom();
        if (!more()) return a;
        std::string q;
        const char c = p_[i_];
        if (c == '*' || c == '+' || c == '?') { q = c; ++i_; }
        else if (c == '{') {
            const size_t e = p_.find('}', i_);
            const std::string in = e == p_.npos ? "" : p_.substr(i_ + 1, e - i_ - 1);
            if (in.empty() || in.find_first_not_of("0123456789,") != in.npos || in[0] == ',' || std::count(in.begin(), in.end(), ',') > 1) fail("pattern: bad repetition");
            const size_t comma = in.find(',');
            const auto num = [&](std::string_view s) { uint64_t v = 0; for (char ch : s) { v = v * 10 + (uint64_t) (ch - '0'); if (v > 2000) fail("pattern: too many repetitions"); } return v; };
            if (comma == in.npos) (void) num(in);
            else { const uint64_t lo = num(std::string_view(in).substr(0, comma)); if (comma + 1 < in.size() && num(std::string_view(in).substr(comma + 1)) < lo) fail("pattern: bad repetition"); }
            q = "{" + in + "}"; i_ = e + 1;
        }
        else return a;
        if (more() && (p_[i_] == '?' || p_[i_] == '+')) ++i_; // lazy or possessive: the same texts
        return a.empty() ? a : a + q;
    }
    std::string atom() {
        const char c = p_[i_];
        if (c == '(') {
            ++i_;
            bool look = false;
            if (p_.compare(i_, 2, "?:") == 0) i_ += 2;
            else if (p_.compare(i_, 2, "?=") == 0 || p_.compare(i_, 2, "?!") == 0) { look = true; i_ += 2; }
            else if (p_.compare(i_, 3, "?<=") == 0 || p_.compare(i_, 3, "?<!") == 0) { look = true; i_ += 3; }
            else if (p_.compare(i_, 2, "?<") == 0) { i_ = p_.find('>', i_); if (i_ == p_.npos) fail("pattern: bad group"); ++i_; }
            const std::string s = alternation();
            if (!more() || p_[i_] != ')') fail("pattern: unbalanced parentheses");
            ++i_;
            return look ? "" : "(" + s + ")"; // a look around is not checked
        }
        if (c == '[') return json_chars(set());
        if (c == '.') { ++i_; return json_chars(inverse({{'\n', '\n'}, {'\r', '\r'}})); }
        if (c == '*' || c == '+' || c == '?' || c == '{') fail("pattern: nothing to repeat");
        if (c == '\\' && i_ + 1 < p_.size() && (p_[i_ + 1] == 'b' || p_[i_ + 1] == 'B')) { i_ += 2; return ""; }
        return json_chars(one());
    }
    Ranges one() { // a character or an escape for a set
        if (p_[i_] != '\\') { uint32_t cp; const int n = Json::utf8(p_, i_, cp); if (!n) fail("pattern: invalid UTF-8"); i_ += (size_t) n; return {{cp, cp}}; }
        if (i_ + 1 >= p_.size()) fail("pattern: ends in a backslash");
        const char e = p_[i_ + 1]; i_ += 2;
        static const Ranges d = {{'0', '9'}}, w = {{'0', '9'}, {'A', 'Z'}, {'_', '_'}, {'a', 'z'}}, s = {{9, 13}, {' ', ' '}, {0xa0, 0xa0}, {0x1680, 0x1680}, {0x2000, 0x200a}, {0x2028, 0x2029}, {0x202f, 0x202f}, {0x205f, 0x205f}, {0x3000, 0x3000}, {0xfeff, 0xfeff}};
        const auto hex = [&](size_t n) { uint32_t v = 0; for (size_t k = 0; k < n; ++k, ++i_) { if (!more() || !isxdigit((unsigned char) p_[i_])) fail("pattern: bad escape"); const char h = p_[i_]; v = v << 4 | (uint32_t) (h <= '9' ? h - '0' : (h | 32) - 'a' + 10); } return v; };
        uint32_t c;
        switch (e) {
            case 'd': return d; case 'D': return inverse(d);
            case 'w': return w; case 'W': return inverse(w);
            case 's': return s; case 'S': return inverse(s);
            case 'n': c = '\n'; break; case 'r': c = '\r'; break; case 't': c = '\t'; break; case 'f': c = '\f'; break; case 'v': c = '\v'; break; case '0': c = 0; break;
            case 'x': c = hex(2); break;
            case 'u':
                if (more() && p_[i_] == '{') { const size_t z = p_.find('}', i_); if (z == p_.npos || z - i_ > 7) fail("pattern: bad escape"); ++i_; c = hex(z - i_); ++i_; }
                else c = hex(4);
                break;
            default:
                if (isalnum((unsigned char) e)) fail("pattern: unsupported escape");
                --i_; { uint32_t cp; const int n = Json::utf8(p_, i_, cp); if (!n) fail("pattern: invalid UTF-8"); i_ += (size_t) n; c = cp; }
        }
        return {{c, c}};
    }
    Ranges set() {
        ++i_;
        const bool inv = more() && p_[i_] == '^';
        if (inv) ++i_;
        Ranges r;
        while (more() && p_[i_] != ']') {
            Ranges a;
            if (p_.compare(i_, 2, "\\b") == 0) { a.push_back({'\b', '\b'}); i_ += 2; } else a = one();
            if (a.size() == 1 && a[0].lo == a[0].hi && i_ + 1 < p_.size() && p_[i_] == '-' && p_[i_ + 1] != ']') {
                const size_t back = i_++;
                const Ranges b = one();
                if (b.size() == 1 && b[0].lo == b[0].hi) { if (b[0].lo < a[0].lo) fail("pattern: bad range"); a[0].hi = b[0].hi; } else i_ = back + 1, r.push_back({'-', '-'});
            }
            r.insert(r.end(), a.begin(), a.end());
        }
        if (!more()) fail("pattern: unbalanced brackets");
        ++i_;
        return inv ? inverse(r) : sorted(r);
    }
};

// rules for the numbers lo..hi, 0 <= lo <= hi, without leading zeros
std::string number_range(uint64_t lo, uint64_t hi) {
    const auto cls = [](char a, char b) { return a == b ? "[" + std::string(1, a) + "]" : "[" + std::string(1, a) + "-" + b + "]"; };
    const auto digits = [](size_t n) { return n == 0 ? std::string() : n == 1 ? std::string(" [0-9]") : " [0-9]{" + std::to_string(n) + "}"; };
    // same number of digits
    const auto same = [&](auto && self, const std::string & a, const std::string & b) -> std::string {
        if (a.size() == 1) return cls(a[0], b[0]);
        const std::string ra = a.substr(1), rb = b.substr(1), zeros(ra.size(), '0'), nines(ra.size(), '9');
        if (a[0] == b[0]) return cls(a[0], a[0]) + " (" + self(self, ra, rb) + ")";
        std::vector<std::string> alt;
        char from = a[0], to = b[0];
        if (ra != zeros) { alt.push_back(cls(from, from) + " (" + self(self, ra, nines) + ")"); ++from; }
        if (rb != nines) --to;
        if (from <= to) alt.push_back(cls(from, to) + digits(ra.size()));
        if (rb != nines) alt.push_back(cls(b[0], b[0]) + " (" + self(self, zeros, rb) + ")");
        std::string o; for (auto & x : alt) o += (o.empty() ? "" : " | ") + x;
        return o;
    };
    std::string o, a = std::to_string(lo);
    const std::string b = std::to_string(hi);
    for (size_t n = a.size(); n <= b.size(); ++n) {
        if (n > a.size()) a = "1" + std::string(n - 1, '0');
        if (!o.empty()) o += " | ";
        o += same(same, a, n < b.size() ? std::string(n, '9') : b);
    }
    return o;
}

class SchemaWriter {
public:
    std::string text;            // the rules so far

    // returns the name of a rule for a value of the schema; the rule takes white space after it
    std::string value(const Json & schema, const Json & root) { root_ = &root; return visit(schema); }
    std::string any_object() { return prim("object"); }
    std::string any_value() { return prim("value"); }
    std::string add(const std::string & body) { const std::string n = "r" + std::to_string(n_++); text += n + " ::= " + body + "\n"; return n; }
    std::string prim(const std::string & name) {
        static const std::map<std::string, std::pair<const char *, std::vector<const char *>>> rules = {
            {"ws", {R"(| " " | "\n"{1,2} [ \t]{0,20})", {}}},
            {"boolean", {R"(("true" | "false") ws)", {"ws"}}},
            {"null", {R"("null" ws)", {"ws"}}},
            {"int-part", {R"([0] | [1-9] [0-9]{0,19})", {}}},
            {"integer", {R"("-"? int-part ws)", {"int-part", "ws"}}},
            {"number", {R"("-"? int-part ("." [0-9]{1,20})? ([eE] [-+]? [0-9]{1,3})? ws)", {"int-part", "ws"}}},
            {"char", {R"([^"\\\x7F\x00-\x1F] | "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4}))", {}}},
            {"string", {R"("\"" char* "\"" ws)", {"char", "ws"}}},
            {"value", {R"(object | array | string | number | boolean | null)", {"object", "array", "string", "number", "boolean", "null"}}},
            {"object", {R"("{" ws (string ":" ws value ("," ws string ":" ws value)*)? "}" ws)", {"string", "value"}}},
            {"array", {R"("[" ws (value ("," ws value)*)? "]" ws)", {"value"}}},
            {"uuid", {R"("\"" [0-9a-fA-F]{8} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{4} "-" [0-9a-fA-F]{12} "\"" ws)", {"ws"}}},
            {"date-part", {R"([0-9]{4} "-" ("0" [1-9] | "1" [0-2]) "-" ("0" [1-9] | [1-2] [0-9] | "3" [0-1]))", {}}},
            {"time-part", {R"(([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9] ":" [0-5] [0-9] ("." [0-9]{3})? ("Z" | [-+] ([01] [0-9] | "2" [0-3]) ":" [0-5] [0-9]))", {}}},
            {"date", {R"("\"" date-part "\"" ws)", {"date-part", "ws"}}},
            {"time", {R"("\"" time-part "\"" ws)", {"time-part", "ws"}}},
            {"date-time", {R"("\"" date-part "T" time-part "\"" ws)", {"date-part", "time-part", "ws"}}},
        };
        if (have_.insert(name).second) {
            const auto & r = rules.at(name);
            text += name + " ::= " + r.first + "\n";
            for (const char * d : r.second) prim(d);
        }
        return name;
    }

private:
    static constexpr int64_t MOST = 2000; // repetitions; a higher bound is not checked
    const Json * root_ = nullptr;
    std::set<std::string> have_;
    std::map<std::pair<const Json *, std::string>, std::string> refs_;
    std::map<std::string, std::string> made_;
    int n_ = 0, depth_ = 0;

    static std::string bounds(int64_t lo, int64_t hi) { lo = std::clamp<int64_t>(lo, 0, MOST); return "{" + std::to_string(lo) + "," + (hi > MOST ? "" : std::to_string(std::max(lo, hi))) + "}"; }
    static int64_t bound(const Json & s, const char * k, int64_t d) { const Json * p = s.find(k); return p && p->is_num() ? (int64_t) std::clamp(p->as_num(), -1e15, 1e15) : d; }

    // the schema that asks for both
    Json merged(const Json & a, const Json & b0) {
        const Json * bp = &b0;
        for (int i = 0; i < 32 && bp->is_obj() && bp->has("$ref"); ++i) bp = &target(bp->at("$ref"));
        const Json & b = *bp;
        if (!b.is_obj()) return a;
        if (!a.is_obj()) return b;
        Json o = a;
        for (const auto & [k, v] : b.obj()) {
            Json * have = nullptr;
            for (auto & m : o.obj()) if (m.first == k) have = &m.second;
            if (!have) { o[k] = v; continue; }
            if (k == "properties" && v.is_obj() && have->is_obj()) { for (const auto & [n, s] : v.obj()) (*have)[n] = have->has(n) ? merged(have->at(n), s) : s; }
            else if (k == "required" && v.is_arr() && have->is_arr()) { for (const Json & x : v.arr()) if (std::find(have->arr().begin(), have->arr().end(), x) == have->arr().end()) have->push(x); }
            else if (k == "enum" && v.is_arr() && have->is_arr()) { Json e = Json::array(); for (const Json & x : have->arr()) if (std::find(v.arr().begin(), v.arr().end(), x) != v.arr().end()) e.push(x); *have = e; }
            else if (k == "allOf" && v.is_arr() && have->is_arr()) { for (const Json & x : v.arr()) if (std::find(have->arr().begin(), have->arr().end(), x) == have->arr().end()) have->push(x); }
            else if ((k == "minimum" || k == "minLength" || k == "minItems") && v.is_num() && have->is_num()) { if (v.as_num() > have->as_num()) *have = v; }
            else if ((k == "maximum" || k == "maxLength" || k == "maxItems") && v.is_num() && have->is_num()) { if (v.as_num() < have->as_num()) *have = v; }
            else if (k == "type" || k == "additionalProperties" || k == "minimum" || k == "maximum" || k == "minLength" || k == "maxLength" || k == "minItems" || k == "maxItems" || k == "items") *have = v;
        }
        return o;
    }
    const Json & target(const Json & ref) {
        const Json * t = ref.is_str() ? schema_ref(*root_, ref.as_str()) : nullptr;
        if (!t) fail("JSON schema conversion failed:\nError resolving ref " + ref.dump());
        return *t;
    }
    std::string any_of(const std::vector<std::string> & v) { std::string o; for (auto & x : v) o += (o.empty() ? "" : " | ") + x; return o; }

    // a schema made here: one that comes back inside itself is the same rule again
    std::string visit_made(const Json & s) {
        const std::string key = s.dump();
        if (const auto it = made_.find(key); it != made_.end()) return it->second;
        if (made_.size() > 2000) fail("JSON schema conversion failed:\ntoo many combinations");
        const std::string n = "made" + std::to_string(n_++); made_[key] = n;
        const std::string v = visit(s);
        if (v == n) fail("JSON schema conversion failed:\na schema that is only itself");
        text += n + " ::= " + v + "\n";
        return n;
    }

    std::string visit(const Json & s) {
        struct D { int & d; ~D() { --d; } } d{++depth_};
        if (depth_ > 200) fail("JSON schema conversion failed:\nnested too deep");
        if (s.is_bool() && s.as_bool()) return prim("value");
        if (!s.is_obj()) fail("JSON schema conversion failed:\nUnrecognized schema: " + s.dump());
        if (const Json * r = s.find("$ref")) {
            const Json & t = target(*r);
            const auto key = std::pair{root_, r->as_str()};
            if (const auto it = refs_.find(key); it != refs_.end()) return it->second;
            const std::string n = "ref" + std::to_string(n_++);
            refs_[key] = n;
            const std::string v = visit(t);
            if (v == n) fail("JSON schema conversion failed:\n$ref to itself");
            text += n + " ::= " + v + "\n";
            return n;
        }
        if (const Json * all = s.find("allOf"); all && all->is_arr()) {
            Json o = s; o.erase("allOf");
            for (const Json & p : all->arr()) {
                const Json * alt = p.find("anyOf");
                if (!alt || !alt->is_arr()) { o = merged(o, p); continue; }
                for (Json x : alt->arr()) { if (x.is_obj() && x.has("$ref")) x = target(x.at("$ref")); if (x.is_obj()) x.erase("required"); o = merged(o, x); }
            }
            return visit_made(o);
        }
        for (const char * k : {"oneOf", "anyOf"}) {
            const Json * alts = s.find(k);
            if (!alts || !alts->is_arr()) continue;
            Json base = s; base.erase(k);
            for (const char * note : {"description", "title", "default", "examples", "$schema", "$defs", "definitions"}) base.erase(note);
            std::vector<std::string> v;
            for (const Json & a : alts->arr()) v.push_back(base.size() && a.is_obj() ? visit_made(merged(base, a)) : visit(a));
            if (v.empty()) fail("JSON schema conversion failed:\nempty " + std::string(k));
            return add(any_of(v));
        }
        if (const Json * c = s.find("const")) return add(json_literal(*c) + " " + prim("ws"));
        if (const Json * e = s.find("enum"); e && e->is_arr()) {
            std::vector<std::string> v; for (const Json & x : e->arr()) v.push_back(json_literal(x));
            if (v.empty()) fail("JSON schema conversion failed:\nempty enum");
            return add("(" + any_of(v) + ") " + prim("ws"));
        }
        const Json * type = s.find("type");
        if (type && type->is_arr()) {
            std::vector<std::string> v;
            for (const Json & t : type->arr()) { Json x = s; x["type"] = t; v.push_back(visit(x)); }
            if (v.empty()) fail("JSON schema conversion failed:\nempty type");
            return add(any_of(v));
        }
        const std::string t = type && type->is_str() ? type->as_str() : "";
        const auto is = [&](const char * x) { return t.empty() || t == x; };
        const Json * extra = s.find("additionalProperties"), * props = s.find("properties");
        static const Json any(true); if (s.has("patternProperties")) extra = &any; // these names are not checked, but they have to be possible
        if (is("object") && ((props && props->is_obj()) || (extra && !(extra->is_bool() && extra->as_bool())))) return object(s, props, extra);
        if (is("array") && (s.has("items") || s.has("prefixItems"))) return array(s);
        if (is("string")) {
            const std::string f = s.has("format") && s.at("format").is_str() ? s.at("format").as_str() : "";
            if (const Json * p = s.find("pattern"); p && p->is_str()) {
                prim("ws"); prim("char");
                try { return add("\"\\\"\" (" + PatternWriter(p->as_str()).write() + ") \"\\\"\" ws"); }
                catch (const std::exception &) { return prim("string"); } // an expression it cannot read is not checked
            }
            if (f.compare(0, 4, "uuid") == 0 && (f.size() == 4 || (f.size() == 5 && f[4] >= '1' && f[4] <= '5'))) return prim("uuid");
            if (f == "date" || f == "time" || f == "date-time") return prim(f);
            if (s.has("minLength") || s.has("maxLength")) return add("\"\\\"\" " + prim("char") + bounds(bound(s, "minLength", 0), bound(s, "maxLength", INT64_MAX)) + " \"\\\"\" " + prim("ws"));
        }
        if (t == "integer" && (s.has("minimum") || s.has("maximum") || s.has("exclusiveMinimum") || s.has("exclusiveMaximum"))) return integer(s);
        if (t.empty()) return prim("value");
        if (t == "object" || t == "array" || t == "string" || t == "integer" || t == "number" || t == "boolean" || t == "null") return prim(t);
        fail("JSON schema conversion failed:\nUnrecognized schema: " + s.dump());
    }

    std::string integer(const Json & s) {
        constexpr int64_t BIG = INT64_MAX;
        int64_t lo = -BIG, hi = BIG;
        const auto num = [&](const char * k) { const Json * p = s.find(k); return p && p->is_num() ? p : nullptr; };
        const auto down = [](double v) { return (int64_t) std::clamp(std::floor(v), -9e18, 9e18); };
        const auto up = [](double v) { return (int64_t) std::clamp(std::ceil(v), -9e18, 9e18); };
        if (auto * p = num("minimum")) lo = std::max(lo, p->is_int() ? p->as_int() : up(p->as_num()));
        if (auto * q = num("exclusiveMinimum")) {
            if (q->is_int() && q->as_int() == INT64_MAX) fail("JSON schema conversion failed:\nno integer between the bounds: " + s.dump());
            lo = std::max(lo, q->is_int() ? q->as_int() + 1 : down(q->as_num()) + 1);
        }
        if (auto * p = num("maximum")) hi = std::min(hi, p->is_int() ? p->as_int() : down(p->as_num()));
        if (auto * q = num("exclusiveMaximum")) {
            if (q->is_int() && q->as_int() == INT64_MIN) fail("JSON schema conversion failed:\nno integer between the bounds: " + s.dump());
            hi = std::min(hi, q->is_int() ? q->as_int() - 1 : up(q->as_num()) - 1);
        }
        if (lo > hi && hi == BIG) hi = INT64_MAX;
        if (lo > hi && lo == -BIG) lo = INT64_MIN + 1;
        if (lo > hi) fail("JSON schema conversion failed:\nno integer between the bounds: " + s.dump());
        const auto mag = [](int64_t v) { return v < 0 ? 0 - (uint64_t) v : (uint64_t) v; };
        std::string o;
        if (lo < 0) o = "\"-\" (" + number_range(hi < 0 ? mag(hi) : 1, mag(lo)) + ")";
        if (hi >= 0) o += (o.empty() ? "" : " | ") + number_range(lo < 0 ? 0 : (uint64_t) lo, (uint64_t) hi);
        return add("(" + o + ") " + prim("ws"));
    }

    std::string array(const Json & s) {
        prim("ws");
        const Json * items = s.find("items"), * prefix = s.find("prefixItems");
        if (items && items->is_arr()) { prefix = items; items = nullptr; }
        int64_t lo = bound(s, "minItems", 0); const int64_t hi = bound(s, "maxItems", INT64_MAX);
        std::string o = "\"[\" ws";
        if (prefix && prefix->is_arr() && prefix->size()) {
            bool sep = false;
            for (const Json & p : prefix->arr()) { if (sep) o += " \",\" ws"; sep = true; o += " " + visit(p); }
            if (items && !(items->is_bool() && !items->as_bool())) {
                const int64_t n = (int64_t) prefix->size();
                if (hi > n) o += " (\",\" ws " + visit(*items) + ")" + bounds(lo - n, hi == INT64_MAX ? hi : hi - n);
            }
            return add(o + " \"]\" ws");
        }
        if (!items) return prim("array");
        if (hi > 0 && !(items->is_bool() && !items->as_bool())) {
            const std::string item = visit(*items);
            const std::string more = item + " (\",\" ws " + item + ")" + bounds(lo - 1, hi == INT64_MAX ? hi : hi - 1);
            o += lo > 0 ? " " + more : " (" + more + ")?";
        }
        return add(o + " \"]\" ws");
    }

    // a key that is none of the names, quotes included
    std::string other_key(const std::vector<std::string> & names) {
        struct Node { std::map<uint32_t, size_t> next; bool end = false; };
        std::vector<Node> t(1);
        for (const std::string & n : names) {
            size_t at = 0; bool ok = true;
            std::vector<uint32_t> cps;
            for (size_t i = 0; i < n.size();) { uint32_t cp; const int k = Json::utf8(n, i, cp); if (!k || cp < 0x20 || cp == '"' || cp == '\\' || cp == 0x7f) { ok = false; break; } cps.push_back(cp); i += (size_t) k; }
            if (!ok) continue;
            for (uint32_t c : cps) { const auto it = t[at].next.find(c); if (it != t[at].next.end()) { at = it->second; continue; } t[at].next[c] = t.size(); at = t.size(); t.emplace_back(); }
            t[at].end = true;
        }
        prim("char");
        std::vector<std::string> rule(t.size());
        for (size_t i = t.size(); i-- > 0;) {
            std::string o, no;
            for (const auto & [c, to] : t[i].next) { o += "[" + class_char(c) + "] " + rule[to] + " | "; no += class_char(c); }
            o += "[^\"\\\\\\x7F\\x00-\\x1F" + no + "] char* \"\\\"\" | \"\\\\\" ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}) char* \"\\\"\"";
            if (!t[i].end) o += " | \"\\\"\"";
            rule[i] = add(o);
        }
        return "\"\\\"\" " + rule[0];
    }

    std::string object(const Json & s, const Json * props, const Json * extra) {
        prim("ws");
        std::vector<std::string> need, may, names;
        const Json * req = s.find("required");
        if (props && props->is_obj()) for (const auto & [k, v] : props->obj()) {
            const std::string kv = add(json_literal(Json(k)) + " ws \":\" ws " + visit(v));
            const bool required = req && req->is_arr() && std::find(req->arr().begin(), req->arr().end(), Json(k)) != req->arr().end();
            (required ? need : may).push_back(kv);
            names.push_back(k);
        }
        std::string more; // properties not named in the schema
        if (extra && (extra->is_obj() || (extra->is_bool() && extra->as_bool()))) {
            const std::string v = extra->is_obj() ? visit(*extra) : prim("value");
            more = add(other_key(names) + " ws \":\" ws " + v);
        }
        // rest[i]: any of may[i..] in this order, each after a comma, then others
        std::vector<std::string> rest(may.size() + 1);
        if (!more.empty()) rest.back() = add("(\",\" ws " + more + ")*");
        for (size_t i = may.size(); i-- > 0;) rest[i] = add("(\",\" ws " + may[i] + ")?" + (rest[i + 1].empty() ? "" : " " + rest[i + 1]));
        std::string o = "\"{\" ws";
        for (size_t i = 0; i < need.size(); ++i) o += (i ? " \",\" ws " : " ") + need[i];
        if (!need.empty()) { if (!rest[0].empty()) o += " " + rest[0]; }
        else {
            std::vector<std::string> first;
            for (size_t i = 0; i < may.size(); ++i) first.push_back(may[i] + (rest[i + 1].empty() ? "" : " " + rest[i + 1]));
            if (!more.empty()) first.push_back(more + " " + rest.back());
            if (!first.empty()) o += " (" + any_of(first) + ")?";
        }
        return add(o + " \"}\" ws");
    }
};

// text up to and with `end`, an end that is followed by anything but white space or '<' being text
std::string text_until(SchemaWriter & w, const std::string & end) {
    std::vector<uint32_t> p;
    for (size_t i = 0; i < end.size();) { uint32_t cp; i += (size_t) std::max(1, Json::utf8(end, i, cp)); p.push_back(cp); }
    const size_t n = p.size();
    std::vector<size_t> back(n + 1);
    for (size_t i = 1; i < n; ++i) { size_t k = back[i]; while (k && p[k] != p[i]) k = back[k]; back[i + 1] = p[k] == p[i] ? k + 1 : 0; }
    const std::string name = "until-";
    const std::string s0 = name + "0";
    for (size_t i = 0; i < n; ++i) { // i characters of `end` have been read
        std::map<uint32_t, size_t> to;
        for (size_t k = i;; k = back[k]) { to.emplace(p[k], k + 1); if (!k) break; }
        std::string o, no;
        for (const auto & [c, t] : to) { o += "[" + class_char(c) + "] " + name + std::to_string(t) + " | "; no += class_char(c); }
        w.text += name + std::to_string(i) + " ::= " + o + "[^" + no + "] " + s0 + "\n";
    }
    w.text += name + std::to_string(n) + " ::= | [^\\x09-\\x0D\\x20\\x3C] " + s0 + "\n";
    return s0;
}

// the values of a schema that lists its strings, as alternatives; empty: any string goes
std::string strings_only(const Json & s0, const Json & root) {
    const Json * s = &s0;
    for (int i = 0; i < 32 && s && s->is_obj() && s->has("$ref"); ++i) s = s->at("$ref").is_str() ? schema_ref(root, s->at("$ref").as_str()) : nullptr;
    if (!s || !s->is_obj()) return "";
    if (const Json * c = s->find("const")) return c->is_str() ? literal(c->as_str()) : "";
    const Json * e = s->find("enum"); if (!e || !e->is_arr()) return "";
    std::string o; for (const Json & x : e->arr()) if (x.is_str()) o += (o.empty() ? "" : " | ") + literal(x.as_str());
    return o;
}

constexpr const char * CALLS = "<｜DSML｜ calls>\n";

// a <calls> block for these tools. only: the one tool to call
std::string calls_rule(SchemaWriter & w, const Json & tools, bool parallel, const std::string & only) {
    w.prim("ws");
    const std::string text = text_until(w, "</｜DSML｜ parameter>");
    std::vector<std::string> calls;
    static const Json none = Json::object();
    for (const Json & t : tools.arr()) {
        const Json * f = t.find("function");
        const Json & fn = f ? *f : t;
        const std::string name = fn.at("name").as_str();
        if (!only.empty() && name != only) continue;
        const Json * ps = fn.find("parameters");
        const Json & schema = ps && ps->is_obj() ? *ps : none;
        const Json * props = schema.find("properties"), * req = schema.find("required"), * extra = schema.find("additionalProperties");
        const auto open = [](const std::string & n, bool str) { return literal("<｜DSML｜ parameter name=\"" + n + "\" string=\"" + (str ? "true" : "false") + "\">"); };
        const auto json = [&](const std::string & rule) { return " ws " + rule + " " + literal("</｜DSML｜ parameter>"); };
        std::string need; std::vector<std::string> may;
        if (props && props->is_obj()) for (const auto & [k, v] : props->obj()) {
            const Json * type = v.find("type");
            const bool str = schema_takes_string(v, schema), only_str = str && type && type->is_str();
            std::string o;
            if (str) { const std::string only = strings_only(v, schema); o = open(k, true) + " " + (only.empty() ? text : "(" + only + ") " + literal("</｜DSML｜ parameter>")); }
            if (!only_str) o += (o.empty() ? "" : " | ") + open(k, false) + json(w.value(v, schema));
            const std::string r = w.add(o);
            if (req && req->is_arr() && std::find(req->arr().begin(), req->arr().end(), Json(k)) != req->arr().end()) need += " " + r + " ws"; else may.push_back(r);
        }
        if (extra ? !extra->is_bool() || extra->as_bool() : !props && schema.size()) // free arguments: any other name
            may.push_back(w.add(literal("<｜DSML｜ parameter name=\"") + " [^\"<>\\x00-\\x1F]{1,200} " + "(" + literal("\" string=\"true\">") + " " + text + " | " + literal("\" string=\"false\">") + json(w.any_value()) + ")"));
        std::string o = literal("<｜DSML｜ invoke name=\"" + name + "\">\n") + " ws" + need;
        if (!may.empty()) { o += " ((" + may[0]; for (size_t i = 1; i < may.size(); ++i) o += " | " + may[i]; o += ") ws)*"; }
        calls.push_back(w.add(o + " " + literal("</｜DSML｜ invoke>")));
    }
    if (calls.empty()) fail("tool_choice names a tool that is not in the request: " + only);
    std::string one = calls[0]; for (size_t i = 1; i < calls.size(); ++i) one += " | " + calls[i];
    const std::string call = w.add(one);
    return w.add(literal(CALLS) + " ws " + call + " ws " + (parallel ? "(" + call + " ws)* " : "") + literal("</｜DSML｜ calls>"));
}

} // namespace

const Json * schema_ref(const Json & root, std::string_view ref) {
    if (ref.empty() || ref[0] != '#') return nullptr;
    const Json * at = &root;
    for (size_t i = 1; i < ref.size();) {
        if (ref[i] != '/') return nullptr;
        const size_t e = std::min(ref.find('/', i + 1), ref.size());
        std::string key;
        for (size_t k = i + 1; k < e; ++k) {
            if (ref[k] == '~' && k + 1 < e && (ref[k + 1] == '0' || ref[k + 1] == '1')) key += ref[++k] == '0' ? '~' : '/';
            else if (ref[k] == '%' && k + 2 < e && isxdigit((unsigned char) ref[k + 1]) && isxdigit((unsigned char) ref[k + 2])) { key += (char) strtol(std::string(ref.substr(k + 1, 2)).c_str(), nullptr, 16); k += 2; }
            else key += ref[k];
        }
        if (at->is_obj()) at = at->find(key);
        else if (at->is_arr() && !key.empty() && key.size() < 9 && key.find_first_not_of("0123456789") == key.npos) { const size_t n = (size_t) atoi(key.c_str()); at = n < at->size() ? &at->arr()[n] : nullptr; }
        else at = nullptr;
        if (!at) return nullptr;
        i = e;
    }
    return at;
}

bool schema_takes_string(const Json & schema, const Json & root) {
    const auto check = [&](auto && self, const Json & s, int depth) -> bool {
        if (s.is_bool()) return s.as_bool();
        if (!s.is_obj() || depth > 50) return false;
        if (const Json * r = s.find("$ref")) { const Json * t = r->is_str() ? schema_ref(root, r->as_str()) : nullptr; return t && self(self, *t, depth + 1); }
        const Json string("string");
        if (const Json * t = s.find("type")) if (*t == string || (t->is_arr() && std::find(t->arr().begin(), t->arr().end(), string) != t->arr().end())) return true;
        for (const char * k : {"oneOf", "anyOf"}) if (const Json * a = s.find(k); a && a->is_arr()) for (const Json & x : a->arr()) if (self(self, x, depth + 1)) return true;
        if (const Json * a = s.find("allOf"); a && a->is_arr() && std::all_of(a->arr().begin(), a->arr().end(), [&](const Json & x) { return self(self, x, depth + 1); })) return true;
        if (const Json * c = s.find("const"); c && c->is_str()) return true;
        if (const Json * e = s.find("enum"); e && e->is_arr() && std::any_of(e->arr().begin(), e->arr().end(), [](const Json & x) { return x.is_str(); })) return true;
        if (s.has("pattern") || s.has("minLength") || s.has("maxLength")) return true;
        if (std::none_of(s.obj().begin(), s.obj().end(), [](const auto & m) { for (const char * k : {"type", "$ref", "oneOf", "anyOf", "allOf", "const", "enum", "properties", "items", "prefixItems", "additionalProperties"}) if (m.first == k) return true; return false; })) return true; // says nothing about the type
        if (const Json * f = s.find("format"); f && f->is_str())
            for (const char * k : {"date", "time", "date-time", "uri", "email", "hostname", "ipv4", "ipv6", "uuid"}) if (f->as_str() == k || (f->as_str().compare(0, 4, "uuid") == 0)) return true;
        return false;
    };
    return check(check, schema, 0);
}

std::unique_ptr<Constraint> gbnf_constraint(const Tokenizer & tok, const std::string & gbnf) { return std::make_unique<Grammar>(tok, gbnf); }

std::unique_ptr<Constraint> schema_constraint(const Tokenizer & tok, const Json & schema) {
    SchemaWriter w;
    const std::string v = schema.is_obj() && schema.size() == 0 ? w.any_object() : w.value(schema, schema);
    return std::make_unique<Grammar>(tok, w.text + "root ::= " + v + "\n");
}

std::unique_ptr<Constraint> chat_constraint(const Tokenizer & tok, const ChatRequest & r, bool thinking_open) {
    const Json * type = r.response_format.is_obj() ? r.response_format.find("type") : nullptr;
    const std::string format = type && type->is_str() ? type->as_str() : "";
    const bool json = format == "json_object" || format == "json_schema";
    const bool named = r.tool_choice.is_obj(), required = named || r.tool_choice == Json("required");
    const bool tools = r.tools.is_arr() && r.tools.size() > 0 && !(r.tool_choice == Json("none"));
    if (!json && !tools) return nullptr;

    SchemaWriter w;
    std::string root;
    if (tools) {
        std::string only;
        if (named) { const Json * f = r.tool_choice.find("function"); only = (f ? *f : r.tool_choice).at("name").as_str(); }
        root = calls_rule(w, r.tools, r.parallel_tool_calls, only);
        if (json || required) root = "\"\\n\"{0,2} " + root;
    }
    if (json && !required) {
        static const Json none = Json::object();
        const Json * s = r.response_format.find("schema");
        if (format == "json_schema") { const Json * j = r.response_format.find("json_schema"); s = j ? j->find("schema") : nullptr; }
        if (!s || s->is_null()) s = &none;
        w.prim("ws");
        const std::string v = "ws " + (s->is_obj() && s->size() == 0 ? w.any_object() : w.value(*s, *s));
        root = root.empty() ? v : v + " | " + root;
    }
    auto g = std::make_unique<Grammar>(tok, w.text + "root ::= " + root + "\n");
    g->wait_for(thinking_open, json || required ? "" : CALLS);
    return g;
}

} // namespace rx
