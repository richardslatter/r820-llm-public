#pragma once
// Ordered JSON value, parser and writer. Objects keep insertion order (tool schemas are shown to the model as sent).
#include <charconv>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
#include <vector>

namespace rx {

struct JsonError : std::runtime_error { using std::runtime_error::runtime_error; };

class Json {
public:
    enum Type : uint8_t { Null, Bool, Int, Real, Str, Arr, Obj };
    using Member = std::pair<std::string, Json>;

    Json() = default;
    Json(std::nullptr_t) {}
    Json(bool b) : t_(Bool), i_(b) {}
    Json(int v) : t_(Int), i_(v) {}
    Json(unsigned v) : t_(Int), i_(v) {}
    Json(long v) : t_(Int), i_(v) {}
    Json(long long v) : t_(Int), i_(v) {}
    Json(unsigned long v) : t_(Int), i_((int64_t) v) {}
    Json(double v) : t_(Real), d_(v) {}
    Json(float v) : t_(Real), d_(v) {}
    Json(const char * s) : t_(Str), s_(s) {}
    Json(std::string s) : t_(Str), s_(std::move(s)) {}
    Json(std::string_view s) : t_(Str), s_(s) {}
    static Json array() { Json j; j.t_ = Arr; return j; }
    static Json array(std::vector<Json> v) { Json j; j.t_ = Arr; j.a_ = std::move(v); return j; }
    static Json object() { Json j; j.t_ = Obj; return j; }
    static Json object(std::vector<Member> v) { Json j; j.t_ = Obj; j.o_ = std::move(v); return j; }

    Type type() const { return t_; }
    bool is_null() const { return t_ == Null; }
    bool is_bool() const { return t_ == Bool; }
    bool is_int() const { return t_ == Int; }
    bool is_num() const { return t_ == Int || t_ == Real; }
    bool is_str() const { return t_ == Str; }
    bool is_arr() const { return t_ == Arr; }
    bool is_obj() const { return t_ == Obj; }

    bool as_bool() const { need(Bool, "a boolean"); return i_ != 0; }
    int64_t as_int() const { if (t_ == Real && std::isfinite(d_) && d_ == std::floor(d_) && d_ >= -9223372036854775808.0 && d_ < 9223372036854775808.0) return (int64_t) d_; need(Int, "an integer"); return i_; }
    double as_num() const { if (t_ == Int) return (double) i_; need(Real, "a number"); return d_; }
    const std::string & as_str() const { need(Str, "a string"); return s_; }
    std::string & str() { need(Str, "a string"); return s_; }

    // arrays
    std::vector<Json> & arr() { need(Arr, "an array"); return a_; }
    const std::vector<Json> & arr() const { need(Arr, "an array"); return a_; }
    void push(Json v) { if (t_ == Null) t_ = Arr; arr().push_back(std::move(v)); }
    size_t size() const { return t_ == Arr ? a_.size() : t_ == Obj ? o_.size() : 0; }
    const Json & operator[](size_t i) const { return arr().at(i); }

    // objects
    std::vector<Member> & obj() { need(Obj, "an object"); return o_; }
    const std::vector<Member> & obj() const { need(Obj, "an object"); return o_; }
    const Json * find(std::string_view k) const { // nullptr when absent or not an object
        if (t_ != Obj) return nullptr;
        for (auto & m : o_) if (m.first == k) return &m.second;
        return nullptr;
    }
    bool has(std::string_view k) const { return find(k) != nullptr; }
    bool has_value(std::string_view k) const { auto * p = find(k); return p && !p->is_null(); }
    const Json & at(std::string_view k) const {
        auto * p = find(k);
        if (!p) throw JsonError("missing field '" + std::string(k) + "'");
        return *p;
    }
    Json & operator[](std::string_view k) { // inserts null
        if (t_ == Null) t_ = Obj;
        for (auto & m : obj()) if (m.first == k) return m.second;
        o_.emplace_back(std::string(k), Json());
        return o_.back().second;
    }
    void erase(std::string_view k) { for (size_t i = 0; i < o_.size(); ++i) if (o_[i].first == k) { o_.erase(o_.begin() + (long) i); return; } }
    // field with a default; null counts as absent
    bool get(std::string_view k, bool d) const { auto * p = find(k); return p && !p->is_null() ? p->as_bool() : d; }
    int64_t get(std::string_view k, int64_t d) const { auto * p = find(k); return p && !p->is_null() ? p->as_int() : d; }
    int get(std::string_view k, int d) const { return (int) get(k, (int64_t) d); }
    double get(std::string_view k, double d) const { auto * p = find(k); return p && !p->is_null() ? p->as_num() : d; }
    std::string get(std::string_view k, const char * d) const { auto * p = find(k); return p && !p->is_null() ? p->as_str() : std::string(d); }

    bool operator==(const Json & b) const {
        if (is_num() && b.is_num()) return t_ == Int && b.t_ == Int ? i_ == b.i_ : as_num() == b.as_num();
        if (t_ != b.t_) return false;
        switch (t_) {
            case Null: return true;
            case Bool: return i_ == b.i_;
            case Str:  return s_ == b.s_;
            case Arr:  return a_ == b.a_;
            case Obj:
                if (o_.size() != b.o_.size()) return false;
                for (auto & m : o_) { auto * p = b.find(m.first); if (!p || !(*p == m.second)) return false; }
                return true;
            default: return false;
        }
    }

    static Json parse(std::string_view s) {
        P p{s.data(), s.data() + s.size(), s.data(), 0};
        Json j = p.value();
        p.ws();
        if (p.c != p.e) p.fail("trailing characters");
        return j;
    }

    // sep_item/sep_key: ","/":" compact; ", "/": " as Python's json.dumps. ascii: \u escapes above 0x7f
    std::string dump(const char * sep_item = ",", const char * sep_key = ":", bool ascii = false) const {
        std::string o; write(o, sep_item, sep_key, ascii); return o;
    }
    std::string dump_py() const { return dump(", ", ": "); }

    static void quote(std::string & o, std::string_view s, bool ascii = false) {
        static const char * hex = "0123456789abcdef";
        o += '"';
        for (size_t i = 0; i < s.size(); ++i) {
            const unsigned char c = (unsigned char) s[i];
            switch (c) {
                case '"':  o += "\\\""; break;
                case '\\': o += "\\\\"; break;
                case '\n': o += "\\n"; break;
                case '\r': o += "\\r"; break;
                case '\t': o += "\\t"; break;
                case '\b': o += "\\b"; break;
                case '\f': o += "\\f"; break;
                default:
                    if (c < 0x20) { o += "\\u00"; o += hex[c >> 4]; o += hex[c & 15]; break; }
                    if (c < 0x80) { o += (char) c; break; }
                    uint32_t cp; const int n = utf8(s, i, cp);
                    if (n == 0) { o += ascii ? "\\ufffd" : "\xef\xbf\xbd"; break; } // invalid byte
                    if (!ascii) { o.append(s.data() + i, (size_t) n); i += (size_t) n - 1; break; }
                    auto u4 = [&](uint32_t v) { o += "\\u"; for (int k = 12; k >= 0; k -= 4) o += hex[(v >> k) & 15]; };
                    if (cp >= 0x10000) { cp -= 0x10000; u4(0xd800 + (cp >> 10)); u4(0xdc00 + (cp & 0x3ff)); } else u4(cp);
                    i += (size_t) n - 1;
            }
        }
        o += '"';
    }

    // length of the valid UTF-8 sequence at i, 0 if invalid or cut
    static int utf8(std::string_view s, size_t i, uint32_t & cp) {
        const auto b = [&](size_t k) { return k < s.size() ? (unsigned char) s[k] : 0u; };
        const unsigned c = b(i);
        const auto cont = [](unsigned x) { return (x & 0xc0) == 0x80; };
        if (c < 0x80) { cp = c; return 1; }
        if (c >= 0xc2 && c < 0xe0 && cont(b(i + 1))) { cp = (c & 31) << 6 | (b(i + 1) & 63); return 2; }
        if (c >= 0xe0 && c < 0xf0 && cont(b(i + 1)) && cont(b(i + 2))) {
            cp = (c & 15) << 12 | (b(i + 1) & 63) << 6 | (b(i + 2) & 63);
            return cp >= 0x800 && !(cp >= 0xd800 && cp < 0xe000) ? 3 : 0;
        }
        if (c >= 0xf0 && c < 0xf5 && cont(b(i + 1)) && cont(b(i + 2)) && cont(b(i + 3))) {
            cp = (c & 7) << 18 | (b(i + 1) & 63) << 12 | (b(i + 2) & 63) << 6 | (b(i + 3) & 63);
            return cp >= 0x10000 && cp < 0x110000 ? 4 : 0;
        }
        return 0;
    }
    static void put_utf8(std::string & o, uint32_t c) {
        if (c < 0x80) o += (char) c;
        else if (c < 0x800) { o += (char) (0xc0 | c >> 6); o += (char) (0x80 | (c & 63)); }
        else if (c < 0x10000) { o += (char) (0xe0 | c >> 12); o += (char) (0x80 | (c >> 6 & 63)); o += (char) (0x80 | (c & 63)); }
        else { o += (char) (0xf0 | c >> 18); o += (char) (0x80 | (c >> 12 & 63)); o += (char) (0x80 | (c >> 6 & 63)); o += (char) (0x80 | (c & 63)); }
    }

private:
    Type t_ = Null;
    union { int64_t i_ = 0; double d_; };
    std::string s_;
    std::vector<Json> a_;
    std::vector<Member> o_;

    void need(Type t, const char * what) const { if (t_ != t) throw JsonError(std::string("expected ") + what); }

    void write(std::string & o, const char * si, const char * sk, bool ascii) const {
        char b[40];
        switch (t_) {
            case Null: o += "null"; break;
            case Bool: o += i_ ? "true" : "false"; break;
            case Int:  snprintf(b, sizeof b, "%lld", (long long) i_); o += b; break;
            case Real: { // as Python prints it: the shortest digits, plain from 1e-4 to below 1e16
                if (!s_.empty()) { o += s_; break; }
                if (!std::isfinite(d_)) { o += "null"; break; }
                char * z = std::to_chars(b, b + sizeof b - 1, d_, std::chars_format::scientific).ptr; *z = 0;
                const int x = atoi(strchr(b, 'e') + 1); const bool plain = x >= -4 && x < 16;
                if (plain) z = std::to_chars(b, b + sizeof b, d_, std::chars_format::fixed).ptr;
                o.append(b, z);
                if (plain && !memchr(b, '.', (size_t) (z - b))) o += ".0";
                break;
            }
            case Str: quote(o, s_, ascii); break;
            case Arr:
                o += '[';
                for (size_t i = 0; i < a_.size(); ++i) { if (i) o += si; a_[i].write(o, si, sk, ascii); }
                o += ']';
                break;
            case Obj:
                o += '{';
                for (size_t i = 0; i < o_.size(); ++i) { if (i) o += si; quote(o, o_[i].first, ascii); o += sk; o_[i].second.write(o, si, sk, ascii); }
                o += '}';
                break;
        }
    }

    struct P {
        const char * c, * e, * b; int depth;
        [[noreturn]] void fail(const char * m) const { throw JsonError("JSON at byte " + std::to_string(c - b) + ": " + m); }
        void ws() { while (c < e && (*c == ' ' || *c == '\n' || *c == '\t' || *c == '\r')) ++c; }
        bool lit(const char * w) { const size_t n = strlen(w); if ((size_t) (e - c) >= n && !memcmp(c, w, n)) { c += n; return true; } return false; }
        uint32_t hex4() {
            if (e - c < 4) fail("bad \\u escape");
            uint32_t v = 0;
            for (int i = 0; i < 4; ++i, ++c) {
                const char h = *c;
                v = v << 4 | (uint32_t) (h >= '0' && h <= '9' ? h - '0' : h >= 'a' && h <= 'f' ? h - 'a' + 10 : h >= 'A' && h <= 'F' ? h - 'A' + 10 : (fail("bad \\u escape"), 0));
            }
            return v;
        }
        std::string string() {
            std::string o; ++c;
            for (;;) {
                const char * s = c;
                while (c < e && *c != '"' && *c != '\\' && (unsigned char) *c >= 0x20) ++c;
                o.append(s, (size_t) (c - s));
                if (c >= e) fail("unterminated string");
                if (*c == '"') { ++c; return o; }
                if (*c != '\\') fail("control character in string");
                if (++c >= e) fail("unterminated string");
                switch (*c++) {
                    case '"': o += '"'; break; case '\\': o += '\\'; break; case '/': o += '/'; break;
                    case 'n': o += '\n'; break; case 'r': o += '\r'; break; case 't': o += '\t'; break;
                    case 'b': o += '\b'; break; case 'f': o += '\f'; break;
                    case 'u': {
                        uint32_t u = hex4();
                        if (u >= 0xd800 && u < 0xdc00 && e - c >= 6 && c[0] == '\\' && c[1] == 'u') {
                            const char * back = c; c += 2; const uint32_t lo = hex4();
                            if (lo >= 0xdc00 && lo < 0xe000) u = 0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00); else c = back;
                        }
                        put_utf8(o, u >= 0xd800 && u < 0xe000 ? 0xfffd : u);
                        break;
                    }
                    default: fail("bad escape");
                }
            }
        }
        Json value() {
            if (++depth > 512) fail("nested too deep");
            struct D { int & d; ~D() { --d; } } d{depth};
            ws();
            if (c >= e) fail("unexpected end");
            switch (*c) {
                case '{': {
                    Json j = object(); ++c; ws(); std::unordered_map<std::string, size_t> at; // of a large object: the places of its keys
                    if (c < e && *c == '}') { ++c; return j; }
                    for (;;) {
                        ws(); if (c >= e || *c != '"') fail("expected a key");
                        std::string k = string(); ws();
                        if (c >= e || *c != ':') fail("expected ':'");
                        ++c; Json v = value();
                        if (j.o_.size() < 32) j[k] = std::move(v);
                        else {
                            if (at.empty()) for (size_t i = 0; i < j.o_.size(); ++i) at.emplace(j.o_[i].first, i);
                            if (const auto [it, fresh] = at.emplace(k, j.o_.size()); fresh) j.o_.emplace_back(std::move(k), std::move(v)); else j.o_[it->second].second = std::move(v);
                        }
                        ws();
                        if (c < e && *c == ',') { ++c; continue; }
                        if (c < e && *c == '}') { ++c; return j; }
                        fail("expected ',' or '}'");
                    }
                }
                case '[': {
                    Json j = array(); ++c; ws();
                    if (c < e && *c == ']') { ++c; return j; }
                    for (;;) {
                        j.a_.push_back(value()); ws();
                        if (c < e && *c == ',') { ++c; continue; }
                        if (c < e && *c == ']') { ++c; return j; }
                        fail("expected ',' or ']'");
                    }
                }
                case '"': return Json(string());
                case 't': if (lit("true")) return Json(true); break;
                case 'f': if (lit("false")) return Json(false); break;
                case 'n': if (lit("null")) return Json(); break;
                default: break;
            }
            const char * s = c;
            if (c < e && *c == '-') ++c;
            const char * dg = c;
            while (c < e && *c >= '0' && *c <= '9') ++c;
            if (c == dg || (*dg == '0' && c - dg > 1)) { c = s; fail("unexpected character"); }
            bool real = false;
            if (c < e && *c == '.') { real = true; const char * f = ++c; while (c < e && *c >= '0' && *c <= '9') ++c; if (c == f) fail("bad number"); }
            if (c < e && (*c == 'e' || *c == 'E')) {
                real = true; ++c; if (c < e && (*c == '+' || *c == '-')) ++c;
                const char * f = c; while (c < e && *c >= '0' && *c <= '9') ++c; if (c == f) fail("bad number");
            }
            const std::string n(s, (size_t) (c - s));
            if (!real) { errno = 0; const long long v = strtoll(n.c_str(), nullptr, 10); if (errno == 0) return Json(v); }
            const double v = strtod(n.c_str(), nullptr);
            if (!std::isfinite(v)) fail("number out of range");
            Json j(v); if (!real) j.s_ = n; // an integer past 64 bits keeps its digits
            return j;
        }
    };
};

} // namespace rx
