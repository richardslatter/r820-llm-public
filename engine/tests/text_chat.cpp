// Prompt rendering against the captured corpus, and the parser. usage: text_chat <ref dir> [-v]
#include "../src/chat.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

using namespace rx;
static int bad = 0;
static bool verbose = false;

static ChatRequest request(const Json & b) {
    ChatRequest r;
    const auto take = [&](const char * k) { auto * p = b.find(k); return p ? *p : Json(); };
    r.messages = take("messages"); r.tools = take("tools"); r.tool_choice = take("tool_choice"); r.response_format = take("response_format"); r.kwargs = take("chat_template_kwargs");
    r.parallel_tool_calls = b.get("parallel_tool_calls", true);
    r.add_generation_prompt = b.get("add_generation_prompt", true);
    return r;
}

static std::string plain_error(std::string m) { // the old server's message without its engine's framing
    if (const size_t k = m.find("Jinja Exception: "); k != m.npos) return m.substr(k + 17);
    for (size_t k; (k = m.find("[json.exception.")) != m.npos;) m.erase(k, m.find("] ", k) + 2 - k);
    if (const size_t k = m.find("; tools = "); k != m.npos) m.erase(k);
    return m;
}

static bool same_but_numbers(const std::string & got, const std::string & want) { // the old engine prints a number with 6 digits, and 1.0 as 1; Python, and so the model's format, does not
    size_t i = 0, j = 0;
    const auto part = [](char c) { return (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e'; };
    while (i < got.size() && j < want.size()) {
        if (got[i] == want[j]) { ++i; ++j; continue; }
        while (i > 0 && j > 0 && part(got[i - 1])) { --i; --j; }
        char * z; const double v = strtod(got.c_str() + i, &z); std::ostringstream o; o << v;
        if (z == got.c_str() + i || want.compare(j, o.str().size(), o.str()) != 0) return false;
        i = (size_t) (z - got.c_str()); j += o.str().size();
    }
    return i == got.size() && j == want.size();
}

// what the model's own encoder does and the old engine did not: it shows the response format, and sets parts of a text apart with an empty line
static std::string loose(std::string s) {
    if (const size_t k = s.find("\n\n## Response Format:"); k != s.npos) {
        size_t e = s.find("reply:\n", k) + 7; int open = 0; bool in = false;
        do { const char c = s[e++]; if (in) { if (c == '\\') ++e; else if (c == '"') in = false; } else if (c == '"') in = true; else open += (c == '{') - (c == '}'); } while (open > 0);
        s.erase(k, e - k);
    }
    for (size_t k; (k = s.find("<｜System｜>")) != s.npos;) s.erase(k, strlen("<｜System｜>")); // there may be a turn just for it
    std::erase(s, '\n');
    return s;
}

static void prompts(const std::string & file) {
    std::ifstream f(file);
    if (!f) { std::cout << file << ": missing\n"; return; }
    std::string line;
    size_t n = 0, ok = 0, en = 0, eok = 0, etext = 0, skipped = 0, big = 0;
    while (std::getline(f, line)) {
        const Json c = Json::parse(line);
        const Json & b = c.at("body");
        const std::string name = c.at("name").as_str();
        if (b.has("grammar") || b.has("json_schema") || b.has("reasoning_format") || b.has("n")) { ++skipped; continue; } // not the template's
        if (const std::string w = name.substr(0, name.find("args")); w == "tc_str" || w == "tc_arr" || w == "tc_num" || w == "tc_null") { ++skipped; continue; } // arguments that are no object stay as sent, quotes and all, as in the model's own encoder
        const bool fine = c.at("code").as_int() == 200;
        if (!fine && !c.at("res").is_obj()) { ++skipped; continue; }
        std::string got, err; bool open = false;
        try { const auto p = render_chat(request(b)); got = p.text; open = p.thinking_open; } catch (const std::exception & e) { err = e.what(); }
        if (fine) {
            std::string want = c.at("res").at("prompt").as_str();
            ++n;
            const size_t turn = want.rfind("<｜Assistant｜>");
            const bool want_open = turn != want.npos && want.compare(turn + strlen("<｜Assistant｜>"), 7, "<think>") == 0 && want.find("</think>", turn) == want.npos && want.find("<｜", turn + 5) == want.npos;
            if (err.empty() && got == want && open == want_open) { ++ok; continue; }
            // integers above 2^63 wrap in the old engine
            for (size_t k; (k = want.find("-6101065172474983726")) != want.npos;) want.replace(k, 20, "1.23457e+19");
            if (err.empty() && open == want_open && (same_but_numbers(got, want) || same_but_numbers(loose(got), loose(want)))) { ++big; continue; }
            ++bad;
            size_t i = 0; while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
            const size_t a = i > 40 ? i - 40 : 0;
            std::cout << name << " differs at " << i << (err.empty() ? "" : " error: " + err) << "\n  got " << Json(got.substr(a, 160)).dump() << "\n  ref " << Json(want.substr(a, 160)).dump() << "\n";
        }
        else {
            ++en;
            const std::string want = plain_error(c.at("res").at("error").at("message").as_str());
            if (err.empty() && want.find("must be string, but is null") != want.npos) { --en; continue; } // SDKs send null for what they leave out
            if (err.empty() && want.find("image input is not supported") != want.npos) { --en; continue; } // that server had no encoder
            if (err.empty() && (want.find("must be a dict, not a JSON string") != want.npos || want.find("Failed to parse tool call arguments") != want.npos || want.find("deepseek_image") != want.npos)) { --en; continue; } // broken arguments are shown as they are, a marker in a text is text
            if (err.empty()) { ++bad; std::cout << name << ": no error, ref: " << want << "\n"; continue; }
            ++eok;
            if (err == want) ++etext; else if (verbose) std::cout << name << " error text: " << err << "\n   ref: " << want << "\n";
        }
    }
    std::cout << file << ": prompts " << ok << "/" << n << " equal (" << big << " differ in how a number is printed or where the model's own encoder does), errors " << eok << "/" << en << " raised, " << etext << " with the same text, " << skipped << " skipped\n";
}

struct Out { std::string reasoning, content; std::vector<ToolCall> calls; };
// feeds `t` cut at `cuts` and checks that the deltas add up to the result
static Out feed(const Json & tools, bool open, bool parse, const std::string & t, const std::vector<size_t> & cuts, bool & sound) {
    auto p = ChatParser::make(open, tools, parse);
    Out o;
    const auto add = [&](const ChatDelta & d) {
        o.reasoning += d.reasoning; o.content += d.content;
        for (auto & c : d.calls) {
            if (c.index == (int) o.calls.size()) { o.calls.push_back({c.id, c.name, {}}); sound = sound && c.id.size() == 32; }
            else sound = sound && c.id.empty() && c.name.empty();
            if (c.index != (int) o.calls.size() - 1) { sound = false; return; }
            o.calls.back().arguments += c.arguments;
        }
    };
    size_t a = 0;
    for (size_t c : cuts) { add(p->push(std::string_view(t).substr(a, c - a))); a = c; }
    add(p->push(std::string_view(t).substr(a)));
    add(p->finish());
    sound = sound && o.reasoning == p->reasoning() && o.content == p->content() && o.calls.size() == p->calls().size();
    for (size_t i = 0; sound && i < o.calls.size(); ++i) sound = o.calls[i].arguments == p->calls()[i].arguments && o.calls[i].name == p->calls()[i].name && o.calls[i].id == p->calls()[i].id;
    return o;
}
static bool same(const Out & a, const Out & b) {
    if (a.reasoning != b.reasoning || a.content != b.content || a.calls.size() != b.calls.size()) return false;
    for (size_t i = 0; i < a.calls.size(); ++i) if (a.calls[i].name != b.calls[i].name || a.calls[i].arguments != b.calls[i].arguments) return false;
    return true;
}
static std::string show(const Out & o) {
    Json j = Json::object(); j["reasoning"] = o.reasoning; j["content"] = o.content; Json c = Json::array();
    for (auto & x : o.calls) { Json k = Json::object(); k["name"] = x.name; k["arguments"] = x.arguments; c.push(k); }
    j["calls"] = c; return j.dump();
}

static std::mt19937 rng(5);
static size_t n_cut = 0;
static Out check_cuts(const Json & tools, bool open, bool parse, const std::string & t) {
    bool sound = true;
    const Out whole = feed(tools, open, parse, t, {}, sound);
    const auto test = [&](const std::vector<size_t> & cuts) {
        ++n_cut;
        const Out o = feed(tools, open, parse, t, cuts, sound);
        if (sound && same(o, whole)) return true;
        ++bad; std::cout << "chunks change the result of " << Json(t).dump() << "\n  whole " << show(whole) << "\n  cut   " << show(o) << (sound ? "" : " UNSOUND") << "\n";
        return false;
    };
    std::vector<size_t> every; for (size_t i = 1; i < t.size(); ++i) every.push_back(i);
    if (!test(every)) return whole;
    for (size_t i = 1; i < t.size(); ++i) if (!test({i})) return whole;
    for (int k = 0; k < 20 && t.size() > 2; ++k) {
        std::vector<size_t> c; size_t at = 0;
        while ((at += 1 + rng() % 12) < t.size()) c.push_back(at);
        if (!test(c)) return whole;
    }
    return whole;
}

static const char * TOOLS = R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},
 "opt":{"type":"object","properties":{}},"tags":{"type":"array"},"any":{},"maybe":{"type":["string","null"]},"flag":{"type":"boolean"}},"required":["city"]}}},
 {"type":"function","function":{"name":"fs::read","parameters":{"type":"object","properties":{"p":{"$ref":"#/$defs/s"}},"$defs":{"s":{"type":"string"}}}}}])";

static std::string P(const std::string & n, const std::string & v, const char * s = "true") { return "<｜DSML｜ parameter name=\"" + n + "\" string=\"" + s + "\">" + v + "</｜DSML｜ parameter>\n"; }
static std::string I(const std::string & n, const std::string & ps) { return "<｜DSML｜ invoke name=\"" + n + "\">\n" + ps + "</｜DSML｜ invoke>\n"; }
static std::string B(const std::string & is) { return "<｜DSML｜ calls>\n" + is + "</｜DSML｜ calls>"; }

static void parser_cases() {
    const Json tools = Json::parse(TOOLS);
    struct Case { const char * what; bool open; std::string text; std::string reasoning, content; std::vector<std::pair<std::string, std::string>> calls; bool parse = true; };
    const std::string w = "get_weather", nl = "\n\n";
    const std::vector<Case> cs = {
        {"plain", false, "Hello", "", "Hello", {}},
        {"leading space", false, "  \n Hello ", "", "Hello ", {}},
        {"think tag of its own", false, "\n<think>x</think>\n\ny", "x", "\n\ny", {}},
        {"think", true, "a b</think>\n\nc\n", "a b", "\n\nc\n", {}},
        {"empty think", true, "</think>c", "", "c", {}},
        {"blank think", true, " \n </think>c", "", "c", {}},
        {"space around think", true, "  a \n</think> c", "  a \n", " c", {}},
        {"unfinished think", true, "abc </thi", "abc </thi", "", {}},
        {"second end tag", true, "a</think>b</think>c", "a", "b</think>c", {}},
        {"call in think is thought", true, "a" + B(I(w, P("city", "X"))) + "</think>b", "a" + B(I(w, P("city", "X"))), "b", {}},
        {"call", true, "t</think>" + nl + B(I(w, P("city", "Paris"))), "t", "", {{w, R"({"city":"Paris"})"}}},
        {"content and call", false, "Let me see." + nl + B(I(w, P("city", "Paris") + P("days", "3", "false"))), "", "Let me see.", {{w, R"({"city":"Paris","days":3})"}}},
        {"more line breaks", false, "Hm\n\n\n" + B(I(w, P("city", "P"))), "", "Hm\n", {{w, R"({"city":"P"})"}}},
        {"two calls", false, B(I(w, P("city", "Paris")) + I(w, P("city", "Rome"))), "", "", {{w, R"({"city":"Paris"})"}, {w, R"({"city":"Rome"})"}}},
        {"no arguments", false, B(I(w, "\n")), "", "", {{w, "{}"}}},
        {"verbatim string", false, B(I(w, P("city", " a\n\t\"q\" \\ <b> </x>\x01 é日😀\n"))), "", "", {{w, "{\"city\":\" a\\n\\t\\\"q\\\" \\\\ <b> </x>\\u0001 é日😀\\n\"}"}}},
        {"empty string", false, B(I(w, P("city", ""))), "", "", {{w, R"({"city":""})"}}},
        {"objects", false, B(I(w, P("opt", "{\"a\": [1, 2.50, {\"b\": \"}\"}]} ", "false") + P("tags", "[]", "false") + P("any", "null", "false"))), "", "", {{w, R"({"opt":{"a": [1, 2.50, {"b": "}"}]},"tags":[],"any":null})"}}},
        {"number marked as text", false, B(I(w, P("days", "3") + P("flag", "true"))), "", "", {{w, R"({"days":3,"flag":true})"}}},
        {"text marked as number", false, B(I(w, P("city", "12", "false") + P("city", "\"q\"", "false") + P("days", "abc", "false") + P("flag", "True", "false"))), "", "", {{w, R"({"city":"12","city":"q","days":"abc","flag":true})"}}},
        {"text or null", false, B(I(w, P("maybe", "x") + P("maybe", "null", "false") + P("maybe", "null"))), "", "", {{w, R"({"maybe":"x","maybe":null,"maybe":"null"})"}}},
        {"broken object", false, B(I(w, P("opt", "{\"a\": tru, x", "false") + P("tags", "[1, \"b", "false"))), "", "", {{w, R"({"opt":{"a": true},"tags":[1, "b"]})"}}},
        {"raw line break in JSON", false, B(I(w, P("opt", "{\"a\": \"x\ny\"}", "false") + P("tags", "[01, trx]", "false") + P("any", "{\"a\":1,{}", "false"))), "", "", {{w, R"({"opt":{"a": "x\ny"},"tags":[0],"any":{"a":1,"":null}})"}}},
        {"text between calls", false, B(I(w, P("city", "a")) + "oh, wait\n" + I(w, "huh " + P("city", "b"))), "", "oh, wait\n", {{w, R"({"city":"a"})"}, {w, R"({"city":"b"})"}}},
        {"namespace and $ref", false, B(I("fs::read", P("p", "5"))), "", "", {{"fs::read", R"({"p":"5"})"}}},
        {"unknown tool and parameter", false, B(I("nope", P("z", "5") + P("y", "[1]", "false"))), "", "", {{"nope", R"({"z":"5","y":[1]})"}}},
        {"end tag inside a value", false, B(I(w, P("city", "a</｜DSML｜ parameter>\" b"))), "", "", {{w, R"({"city":"a</｜DSML｜ parameter>\" b"})"}}},
        {"after the block", false, B(I(w, P("city", "a"))) + "\n\n", "", "", {{w, R"({"city":"a"})"}}},
        {"text after the block", false, B(I(w, P("city", "a"))) + "\n\nDone", "", "Done", {{w, R"({"city":"a"})"}}},
        {"marker as text", false, "a <｜DSML｜ calls> b <｜DSML｜ cal <｜DSML｜ x", "", "a <｜DSML｜ calls> b <｜DSML｜ cal <｜DSML｜ x", {}},
        {"marker, then a call", false, "`<｜DSML｜ calls>\n` is it\n\n" + B(I(w, P("city", "a"))), "", "`<｜DSML｜ calls>\n` is it", {{w, R"({"city":"a"})"}}},
        {"empty block", false, "x<｜DSML｜ calls>\n</｜DSML｜ calls>", "", "x<｜DSML｜ calls>\n</｜DSML｜ calls>", {}},
        {"cut in a value", false, "a\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">Par</｜DS", "", "a", {{w, R"({"city":"Par</｜DS)"}}},
        {"cut in a number", false, "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"days\" string=\"false\">1", "", "", {{w, R"({"days":1)"}}},
        {"cut before the name", false, "a\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke na", "", "a\n\n", {}},
        {"tools off", false, "x" + B(I(w, P("city", "a"))), "", "x" + B(I(w, P("city", "a"))), {}, false},
        {"bytes that are no text", false, "a\xff\xe4\xb8", "", "a\xff\xe4\xb8", {}},
    };
    size_t ok = 0;
    for (const auto & c : cs) {
        const Out o = check_cuts(tools, c.open, c.parse, c.text);
        Out want{c.reasoning, c.content, {}};
        for (auto & [n, a] : c.calls) want.calls.push_back({"", n, a});
        if (same(o, want)) { ++ok; continue; }
        ++bad; std::cout << "parser: " << c.what << "\n  got  " << show(o) << "\n  want " << show(want) << "\n";
    }
    std::cout << "parser cases: " << ok << "/" << cs.size() << " as expected\n";
}

// the calls of a history rendered by the template, parsed back, are the calls that were sent
static void round_trips(const std::string & file) {
    std::ifstream f(file);
    std::string line; size_t n = 0, ok = 0;
    while (std::getline(f, line)) {
        const Json c = Json::parse(line);
        const Json * ms = c.at("body").find("messages");
        if (!ms || !ms->is_arr() || c.at("code").as_int() != 200) continue;
        for (const Json & m : ms->arr()) {
            const Json * tcs = m.find("tool_calls");
            if (!tcs || !tcs->is_arr() || tcs->size() == 0) continue;
            ChatRequest r;
            Json u = Json::object(); u["role"] = "user"; u["content"] = "x";
            r.messages = Json::array({u, m, u});
            std::string text; bool args_ok = true;
            for (auto & tc : tcs->arr()) { const Json & a = tc.at("function").at("arguments"); if (!(a.is_obj() || (a.is_str() && Json::parse(a.as_str()).is_obj()))) args_ok = false; }
            if (!args_ok || line.find("12345678901234567890") != line.npos) continue;
            try { text = render_chat(r).text; } catch (const std::exception &) { continue; }
            const size_t a = text.find("<｜Assistant｜></think>") + strlen("<｜Assistant｜></think>"), e = text.find("<｜end▁of▁sentence｜>", a);
            const Out o = check_cuts(Json(), false, true, text.substr(a, e - a));
            ++n;
            bool same = o.calls.size() == tcs->size();
            for (size_t i = 0; same && i < o.calls.size(); ++i) {
                const Json & fn = tcs->arr()[i].at("function"), & x = fn.at("arguments");
                same = o.calls[i].name == fn.at("name").as_str() && Json::parse(o.calls[i].arguments) == (x.is_str() ? Json::parse(x.as_str()) : x);
            }
            ok += same;
            if (!same) { ++bad; std::cout << "round trip: " << text.substr(a, e - a) << "\n  " << show(o) << "\n"; }
        }
    }
    std::cout << "tool calls rendered and parsed back: " << ok << "/" << n << "\n";
}

// texts parsed by the old engine. Known differences: it cannot stop on malformed calls, keeps the line breaks before a block,
// drops one white space at each end of a string, and drops a marker that was cut
static void against_ref(const std::string & file) {
    std::ifstream f(file);
    if (!f) { std::cout << file << ": missing\n"; return; }
    std::string line; size_t n = 0, ok = 0, threw = 0;
    while (std::getline(f, line)) {
        const Json c = Json::parse(line);
        const Json & m = c.at("m");
        const Out o = check_cuts(c.at("tools"), c.at("open").as_bool(), c.at("parse").as_bool(), c.at("text").as_str());
        if (m.has("err")) { ++threw; continue; }
        ++n;
        Out want{m.at("reasoning").as_str(), m.at("content").as_str(), {}};
        for (auto & x : m.at("calls").arr()) want.calls.push_back({"", x.at("name").as_str(), x.at("arguments").as_str()});
        if (want.calls.size()) for (int i = 0; i < 2 && want.content.ends_with("\n"); ++i) want.content.pop_back();
        Out got = o;
        const bool cut = !got.calls.empty() && !(c.at("text").as_str().ends_with("｜>\n") || c.at("text").as_str().ends_with("｜DSML｜ calls>")); // it holds back white space there
        if (cut) for (Out * x : {&got, &want}) if (!x->calls.empty()) { auto & a = x->calls.back().arguments; while (a.ends_with(" ")) a.pop_back(); if (a == "{") a.clear(); }
        if (same(got, want)) ++ok;
        else { ++bad; std::cout << "parser vs ref: " << c.at("text").dump() << "\n  got " << show(o) << "\n  ref " << show(want) << "\n"; }
    }
    std::cout << file << ": " << ok << "/" << n << " equal, " << threw << " where the old engine threw\n";
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "ref";
    verbose = argc > 2;
    prompts(dir + "/chat.jsonl");
    prompts(dir + "/tmpl.jsonl");
    parser_cases();
    round_trips(dir + "/chat.jsonl");
    against_ref(dir + "/parse.jsonl");
    std::cout << n_cut << " ways of cutting tried\n";
    {
        ChatRequest r; r.messages = Json::array(); r.kwargs = Json::object(); r.kwargs["drop_thinking"] = false;
        std::string line; std::ifstream f(dir + "/chat.jsonl");
        size_t bytes = 0;
        while (std::getline(f, line) && bytes < 1000000) {
            const Json c = Json::parse(line);
            if (c.at("code").as_int() != 200 || c.at("name").as_str().rfind("rand", 0) != 0) continue;
            for (auto & m : c.at("body").at("messages").arr()) r.messages.push(m);
            bytes += line.size();
        }
        Json u = Json::object(); u["role"] = "user"; u["content"] = std::string(400000, 'x'); r.messages.push(u);
        const auto t0 = std::chrono::steady_clock::now();
        const auto p = render_chat(r);
        std::cout << "render " << r.messages.size() << " messages, " << p.text.size() << " bytes: " << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() << " ms\n";
    }
    std::cout << (bad ? "FAILED\n" : "ok\n");
    return bad != 0;
}
