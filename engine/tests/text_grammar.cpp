// Grammars against the old engine's verdicts and masks, the chat grammars, and speed. usage: text_grammar <ref dir>
#include "../src/chat.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>

using namespace rx;
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point a) { return std::chrono::duration<double, std::micro>(Clock::now() - a).count(); }
static int bad = 0;
static std::unique_ptr<Tokenizer> tok;
static std::mt19937 rng(9);

static std::vector<bool> mask_of(Constraint & c) {
    static std::vector<float> l((size_t) tok->size());
    std::fill(l.begin(), l.end(), 0.f);
    c.mask(l.data(), tok->size());
    std::vector<bool> m(l.size()); for (size_t i = 0; i < l.size(); ++i) m[i] = l[i] == 0.f;
    return m;
}

// 0: rejected, 1: could go on, 2: may end here
static int judge(const Constraint & start, const std::vector<int32_t> & t, bool deep = false) {
    auto c = start.clone();
    for (int32_t x : t) {
        const bool ok = c->allows(x);
        if (deep && c->active() && mask_of(*c)[(size_t) x] != ok) { ++bad; std::cout << "mask and allows differ for token " << x << "\n"; }
        if (!ok) return 0;
        c->accept(x);
    }
    return c->active() && c->allows(tok->eos()) ? 2 : 1;
}
static std::vector<int32_t> bytewise(const std::string & s) { // one token a byte: another way through the same grammar
    std::vector<int32_t> v; for (char c : s) v.push_back(tok->find(std::string_view(&c, 1))); return v;
}

static void verdicts(const std::string & file, const char * key) {
    std::ifstream f(file); std::string line;
    size_t n = 0, ok = 0, en = 0, eok = 0, wider = 0, zero = 0;
    while (std::getline(f, line)) {
        const Json r = Json::parse(line);
        std::unique_ptr<Constraint> c; std::string err;
        try { c = r.has("schema") ? schema_constraint(*tok, r.at("schema")) : gbnf_constraint(*tok, r.at("grammar").as_str()); } catch (const std::exception & e) { err = e.what(); }
        if (r.has("err")) { ++en; if (c) { ++bad; std::cout << "accepted a bad grammar: " << r.at("grammar").dump() << "\n"; } else ++eok; continue; }
        if (r.at(key).dump().find("<think>") != std::string::npos) continue; // token rules: the masks below
        if (!c) { ++bad; std::cout << "refused " << r.at(key).dump() << ": " << err << "\n"; continue; }
        const auto & ts = r.at("texts").arr();
        for (size_t i = 0; i < ts.size(); ++i) {
            const std::string & t = ts[i].as_str();
            const int want = (int) r.at("a")[i].as_int(), got = judge(*c, tok->encode(t, false), n % 7 == 0), got2 = judge(*c, bytewise(t));
            ++n;
            if (got != got2) { ++bad; std::cout << "tokens and bytes differ: " << r.at(key).dump() << " " << Json(t).dump() << " " << got << " " << got2 << "\n"; }
            if (got == want) { ++ok; continue; }
            const std::string s = r.at(key).dump();
            if (r.has("schema")) { // where this conversion is wider or stricter on purpose
                if (t.rfind("-0", 0) == 0 && s.find("imum") != s.npos && got == 0) { ++zero; continue; }            // -0 is not in a range of integers
                if (double v; got > want && Json::parse(t).is_num() && (v = Json::parse(t).as_num(), std::fabs(v) >= 1e16 || t.find_first_of("eE") != t.npos)) { ++wider; continue; } // more digits, zeros before an exponent
                if (got > want && t.find("\"an\":") != t.npos) { ++wider; continue; }                                 // a key that begins like a named one
            }
            ++bad; std::cout << key << " " << s << "\n  text " << Json(t).dump() << ": got " << got << ", ref " << want << "\n";
        }
    }
    std::cout << file << ": " << ok << "/" << n << " verdicts equal (" << zero << " differ for -0, " << wider << " wider), bad grammars refused " << eok << "/" << en << "\n";
}

static bool whole_text(const std::string & s) { uint32_t cp; for (size_t i = 0; i < s.size();) { const int n = Json::utf8(s, i, cp); if (!n) return false; i += (size_t) n; } return true; }

// the old engine lets bytes through that no UTF-8 text has, and refuses a cut character if one of its endings is refused
static void masks(const std::string & file) {
    std::ifstream f(file); std::string line; size_t n = 0, ok = 0, text = 0;
    std::vector<bool> whole; for (int32_t t = 0; t < tok->size(); ++t) whole.push_back(whole_text(tok->piece(t, true)));
    while (std::getline(f, line)) {
        const Json r = Json::parse(line);
        auto c = gbnf_constraint(*tok, r.at("grammar").as_str());
        const auto & toks = r.at("toks").arr(); const auto & ms = r.at("m").arr();
        for (size_t i = 0; i < ms.size(); ++i) {
            if (i > 0) c->accept((int32_t) toks[i - 1].as_int());
            const auto m = mask_of(*c);
            const auto same = [&](bool only_whole, size_t at) {
                uint64_t h = 0xcbf29ce484222325ull; int64_t k = 0;
                for (size_t t = 0; t < m.size(); ++t) if (m[t] && (!only_whole || whole[t]) && !(tok->is_control((int32_t) t) && !tok->is_eog((int32_t) t))) { ++k; h = (h ^ t) * 0x100000001b3ull; }
                char hex[20]; snprintf(hex, sizeof hex, "%016llx", (unsigned long long) h);
                return k == ms[i][at].as_int() && ms[i][at + 1].as_str() == hex;
            };
            ++n;
            if (same(false, 0)) ++ok; else if (same(true, 2)) ++text;
            else { ++bad; std::cout << "mask of " << r.at("name").as_str() << " after " << i << " tokens differs\n"; }
        }
    }
    std::cout << file << ": " << ok << "/" << n << " masks equal, " << text << " more equal for all tokens of whole characters (control tokens aside)\n";
}

static void check(bool ok, const std::string & what) { static int n = 0, good = 0; ++n; good += ok; if (!ok) { ++bad; std::cout << "chat grammar: " << what << "\n"; } if (what.empty()) std::cout << "chat grammar cases: " << good - 1 << "/" << n - 1 << "\n"; }

static std::string P(const std::string & n, const std::string & v, const char * s = "true") { return "<｜DSML｜ parameter name=\"" + n + "\" string=\"" + s + "\">" + v + "</｜DSML｜ parameter>\n"; }
static std::string I(const std::string & n, const std::string & ps) { return "<｜DSML｜ invoke name=\"" + n + "\">\n" + ps + "</｜DSML｜ invoke>\n"; }
static std::string B(const std::string & is) { return "<｜DSML｜ calls>\n" + is + "</｜DSML｜ calls>"; }

static const char * TOOLS = R"([{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1,"maximum":14},
 "opt":{"type":"object","properties":{"a":{"type":"number"}},"required":["a"]},"tags":{"type":"array","items":{"$ref":"#/$defs/s"}},"maybe":{"type":["string","null"]}},"required":["city","days"],"$defs":{"s":{"type":"string"}}}}},
 {"type":"function","function":{"name":"fs::read","parameters":{"type":"object","properties":{"p":{"type":"string"}}}}},{"type":"function","function":{"name":"now"}},
 {"type":"function","function":{"name":"free","parameters":{"type":"object","additionalProperties":true}}}])";

static void chat_cases() {
    ChatRequest r; r.tools = Json::parse(TOOLS);
    const auto j = [&](const ChatRequest & q, bool open, const std::string & t) { return judge(*chat_constraint(*tok, q, open), tok->encode(t, true), true); };
    const std::string ok = I("w", P("city", "Paris") + P("days", "3", "false"));
    { // lazy
        auto c = chat_constraint(*tok, r, true);
        check(c && !c->active(), "auto is lazy");
        for (int32_t t : tok->encode("Hm " + B(ok) + " </think>Let me see.\n\n", true)) { c->accept(t); check(!c->active(), "inactive in reasoning and text"); }
        std::string seen;
        for (int32_t t : tok->encode(B(ok), true)) { seen += tok->piece(t, true); check(c->allows(t), "own call allowed after " + seen); c->accept(t); check(c->active() == (seen.size() >= strlen("<｜DSML｜ calls>\n")), "active from the marker on: " + seen); }
        const auto m = mask_of(*c);
        check(std::count(m.begin(), m.end(), true) == 1 && m[(size_t) tok->eos()], "only the end after the block");
    }
    check(j(r, false, "a `<｜DSML｜ calls>` in text") == 1 && j(r, false, "a <｜DSML｜ calls>\nno call") == 0, "marker in text");
    check(j(r, false, "<think>" + B(I("nope", "")) + "</think>x") == 1, "reasoning opened by the model");
    check(j(r, false, B(ok)) == 2, "call"); check(j(r, false, B(ok + ok + I("now", "\n"))) == 2, "three calls"); check(j(r, false, B("")) == 0, "no call");
    check(j(r, false, B(I("nope", "\n"))) == 0, "unknown tool"); check(j(r, false, B(I("fs::read", P("p", "/x")))) == 2, "name with namespace");
    check(j(r, false, B(I("w", P("city", "Paris")))) == 0, "a required argument is missing"); check(j(r, false, B(I("w", P("days", "3", "false") + P("city", "x")))) == 0, "required arguments keep their order");
    check(j(r, false, B(I("w", P("city", "P") + P("days", "15", "false")))) == 0, "integer out of range"); check(j(r, false, B(I("w", P("city", "P") + P("days", "3", "true")))) == 0, "integer as text");
    check(j(r, false, B(I("w", P("city", "P", "false") + P("days", "3", "false")))) == 0, "text as JSON"); check(j(r, false, B(I("w", P("city", "a\"\\\n<b>\t日本 </｜DSML｜ x </｜DSML｜ parameter>\" <<") + P("days", "3", "false")))) == 2, "free text");
    check(j(r, false, B(I("w", P("city", "P") + P("days", "3", "false") + P("tags", "[\"a\", \"b\"]", "false") + P("opt", "{\"a\": 1.5}", "false") + P("maybe", "null", "false") + P("maybe", "x")))) == 2, "optional arguments in any order");
    check(j(r, false, B(I("w", P("city", "P") + P("days", "3", "false") + P("opt", "{}", "false")))) == 0, "object against its schema"); check(j(r, false, B(I("w", P("city", "P") + P("days", "3", "false") + P("zip", "1")))) == 0, "unknown parameter");
    check(j(r, false, B(I("now", P("x", "1")))) == 0, "argument of a tool without any"); check(j(r, false, B(I("free", P("x", "1") + P("y z", "[1,{}]", "false")))) == 2, "free arguments");
    check(j(r, false, B(ok) + "\n\ntext") == 0, "text after the block");
    r.parallel_tool_calls = false;
    check(j(r, false, B(ok)) == 2 && j(r, false, B(ok + ok)) == 0, "one call only");
    r.parallel_tool_calls = true; r.tool_choice = "required";
    check(j(r, false, "\n\n" + B(ok)) == 2 && j(r, false, B(ok)) == 2 && j(r, false, "Hi") == 0 && j(r, false, "") == 1, "required"); check(j(r, true, "thinking...</think>\n\n" + B(ok)) == 2 && j(r, true, "thinking...</think>Hi") == 0, "required after reasoning");
    r.tool_choice = Json::parse(R"({"type":"function","function":{"name":"now"}})");
    check(j(r, false, B(I("now", "\n"))) == 2 && j(r, false, B(ok)) == 0, "named function");
    r.tool_choice = Json::parse(R"({"type":"function","function":{"name":"zzz"}})");
    try { chat_constraint(*tok, r, false); check(false, "unknown named function"); } catch (const std::exception &) { check(true, "unknown named function"); }
    r.tool_choice = "none"; check(!chat_constraint(*tok, r, false), "none");
    r.response_format = Json::parse(R"({"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"a":{"type":"integer"}},"required":["a"]}}})");
    check(j(r, false, "{\"a\": 1}") == 2 && j(r, false, "{\"b\": 1}") == 0 && j(r, false, "x") == 0 && j(r, true, "x</think>\n\n{\"a\":1}") == 2 && j(r, true, "x</think>no") == 0, "json_schema");
    r.tool_choice = "auto"; check(j(r, false, "{\"a\": 1}") == 2 && j(r, false, "\n\n" + B(ok)) == 2 && j(r, false, "x") == 0, "json_schema or a call");
    r.tools = Json(); r.response_format = Json::parse(R"({"type":"json_object"})");
    check(j(r, false, "{\"b\": [1, null]}") == 2 && j(r, false, "[1]") == 0, "json_object"); r.response_format = Json::parse(R"({"type":"text"})"); check(!chat_constraint(*tok, r, false), "text");
    { // control tokens
        auto c = gbnf_constraint(*tok, "root ::= [^x]* \"<｜User｜>\" \"y\"");
        check(c->allows(tok->find("<｜User｜>")) && !c->allows(tok->find("<｜Assistant｜>")) && !c->allows(tok->eos()), "control tokens only where they are spelled");
        const auto m = mask_of(*c); check(m[(size_t) tok->find("<｜User｜>")] && !m[(size_t) tok->find("<｜Assistant｜>")], "and in the mask");
    }
    { // more states than one machine keeps: it moves on to a fresh one
        auto c = gbnf_constraint(*tok, "root ::= \"[\" root \"]\" | \"{\" root \"}\" | [0-9]");
        const int32_t a = tok->find("["), b = tok->find("]"), x = tok->find("{"), y = tok->find("}");
        bool good = true;
        for (int i = 0; i < 70000; ++i) c->accept(i % 3 ? a : x);
        c->accept(tok->find("7"));
        for (int i = 70000; i-- > 0;) { const bool sq = i % 3; good = good && c->allows(sq ? b : y) && !c->allows(sq ? y : b) && !c->allows(tok->eos()); c->accept(sq ? b : y); }
        check(good && c->active() && c->allows(tok->eos()), "deep nesting");
    }
    check(true, "");
}

// what the grammar lets through, the parser reads as calls with valid arguments
static void random_walks() {
    ChatRequest r; r.tools = Json::parse(TOOLS); r.tool_choice = "required";
    const auto start = chat_constraint(*tok, r, false);
    size_t n = 0, done = 0, calls = 0;
    std::vector<int32_t> ids;
    for (int k = 0; k < 60; ++k) {
        auto c = start->clone(); std::vector<int32_t> out;
        for (int i = 0; i < 1500; ++i) {
            const auto m = mask_of(*c);
            ids.clear(); for (size_t t = 0; t < m.size(); ++t) if (m[t]) ids.push_back((int32_t) t);
            if (ids.empty()) { ++bad; std::cout << "dead end: " << tok->decode(out, true) << "\n"; break; }
            int32_t t = ids[rng() % ids.size()];
            if (ids.size() > 1000 && rng() % 3 == 0) { const int32_t e = tok->find(rng() % 2 ? "\"" : "</"); if (m[(size_t) e]) t = e; } // out of the strings
            if (ids.size() > 1000 && !out.empty() && tok->piece(out.back(), true) == "</") { const int32_t e = tok->find("｜DSML｜"); if (m[(size_t) e]) t = e; }
            if (ids.size() > 1000 && !out.empty() && tok->piece(out.back(), true) == "｜DSML｜") { const int32_t e = tok->find(" parameter"); if (e >= 0 && m[(size_t) e]) t = e; }
            if (ids.size() > 1000 && !out.empty() && tok->piece(out.back(), true) == " parameter") { const int32_t e = tok->find(">\n"); if (e >= 0 && m[(size_t) e]) t = e; }
            if (i % 50 == 0) for (int q = 0; q < 300; ++q) { const int32_t x = (int32_t) (rng() % (uint32_t) tok->size()); if (c->allows(x) != m[(size_t) x]) { ++bad; std::cout << "allows(" << x << ") is not the mask\n"; } }
            if (tok->is_eog(t)) { ++done; break; }
            c->accept(t); out.push_back(t);
        }
        ++n;
        auto p = ChatParser::make(false, r.tools, true);
        p->push(tok->decode(out, true)); p->finish();
        const bool ended = c->allows(tok->eos());
        for (auto & x : p->calls()) {
            ++calls;
            try { Json::parse(x.arguments); } catch (const std::exception & e) { if (ended || &x != &p->calls().back()) { ++bad; std::cout << "arguments of a random call: " << e.what() << " " << x.arguments << "\n"; } }
        }
        if (ended && !p->content().empty()) { ++bad; std::cout << "content beside a random call: " << Json(p->content()).dump() << "\n"; }
    }
    std::cout << "random generations: " << n << ", ended " << done << ", " << calls << " calls\n";
}

static void speed() {
    const auto time_mask = [&](const char * what, const std::function<std::unique_ptr<Constraint>()> & make, const std::string & text) {
        const auto t = tok->encode(text, true);
        std::vector<float> l((size_t) tok->size());
        double first = 0, worst = 0, again = 0, allow = 0, acc = 0; size_t n = 0, nb = 0;
        std::string at;
        auto t0 = Clock::now(); auto c = make(); const double built = us(t0);
        for (size_t i = 0; i <= t.size(); ++i) {
            if (c->active()) {
                t0 = Clock::now(); c->mask(l.data(), tok->size()); const double a = us(t0);
                t0 = Clock::now(); c->mask(l.data(), tok->size()); again += us(t0);
                first += a; ++n; if (a > worst) { worst = a; at = i ? tok->piece(t[i - 1], true) : "start"; }
            }
            if (i == t.size()) break;
            t0 = Clock::now(); const bool ok = c->allows(t[i]); allow += us(t0);
            if (!ok) { ++bad; std::cout << what << ": token " << i << " not allowed\n"; break; }
            t0 = Clock::now(); c->accept(t[i]); acc += us(t0); ++nb;
        }
        printf("%-22s build %6.0f us; mask, new state: mean %4.0f us, worst %4.0f us (after %s); kept %3.0f us; allows %.2f us, accept %.2f us\n", what, built, first / (double) n, worst, Json(at).dump().c_str(), again / (double) n, allow / (double) nb, acc / (double) nb);
    };
    ChatRequest r; r.tools = Json::parse(TOOLS);
    auto t0 = Clock::now(); chat_constraint(*tok, r, false); std::cout << "first constraint (builds the vocabulary tree): " << us(t0) / 1000 << " ms\n";
    std::string code; for (int i = 0; i < 40; ++i) code += "int f" + std::to_string(i) + "(int x) {\n    if (x < 3 && y > \"q\") return x << 2; // 日本 é\n}\n";
    time_mask("tool call, code", [&] { return chat_constraint(*tok, r, false); }, B(I("w", P("city", code) + P("days", "3", "false") + P("tags", "[\"a b\", \"é日\", \"c\\n\"]", "false") + P("opt", "{\"a\": 1.25}", "false"))));
    time_mask("json", [&] { return schema_constraint(*tok, Json::object()); }, R"({"name": "Some text here", "list": [1, 2.5, -3e10, true, null, {"deep": {"er": ["x", "y"]}}], "é": "日本 😀", "code": "if (a) {\n  b();\n}"})");
    time_mask("schema", [&] { return schema_constraint(*tok, Json::parse(R"({"type":"object","properties":{"a":{"type":"string"},"b":{"type":"array","items":{"type":"object","properties":{"k":{"type":"string","maxLength":50},"n":{"type":"integer","minimum":0,"maximum":500}},"required":["k"]}},"c":{"enum":["x","y"]}},"required":["a"]})")); }, R"({"a": "hello world", "b": [{"k": "some key", "n": 42}, {"k": "x"}], "c": "x"})");
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "ref";
    tok = Tokenizer::load(dir + "/vocab.gguf");
    speed();
    verdicts(dir + "/gbnf.jsonl", "grammar");
    verdicts(dir + "/schema.jsonl", "schema");
    masks(dir + "/mask.jsonl");
    chat_cases();
    random_walks();
    std::cout << (bad ? "FAILED\n" : "ok\n");
    return bad != 0;
}
