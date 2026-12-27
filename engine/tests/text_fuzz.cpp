// Random input under the sanitizers: nothing may crash, and what comes out must be sound. usage: text_fuzz <ref dir> [seconds [part 0-5 [seed]]]
#include "../src/chat.h"
#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>

using namespace rx;
static std::mt19937_64 rng(77);
static size_t pick(size_t n) { return n ? rng() % n : 0; }
static int bad = 0;
static void wrong(const std::string & what, const std::string & in) { if (++bad < 20) std::cout << what << ": " << in.substr(0, 1500) << "\n"; }

static std::vector<std::string> lines(const std::string & file, size_t most) {
    std::ifstream f(file); std::vector<std::string> v; std::string l;
    while (std::getline(f, l) && v.size() < most) if (l.size() < 20000) v.push_back(l);
    return v;
}
static std::string mangle(std::string s) {
    for (size_t k = 1 + pick(4); k > 0 && !s.empty(); --k) {
        const size_t a = pick(s.size()), n = pick(12);
        switch (pick(5)) {
            case 0: s.erase(a, n); break;
            case 1: s[a] = (char) rng(); break;
            case 2: s.insert(a, s.substr(pick(s.size()), n)); break;
            case 3: { static const std::string odd = "{}[]\",:\\/0-eE.\x01\xff\xe2<>|*+?()"; s.insert(a, 1, odd[pick(odd.size())]); break; }
            default: s.resize(a);
        }
    }
    return s;
}
static Json leaf() {
    static const std::vector<Json> v = {Json(), true, false, 0, -1, 1.5, 1e300, "", "x", "assistant", "user", "tool", "system", "function", "<｜deepseek_image｜>", "text", "a::b", "{", "<think>", "\xff\x01",
                                        "#/$defs/a", "string", "object", "integer", "array", "^a+$", "[", "date", Json::array(), Json::object(), Json::parse("[{}]"), Json::parse("{\"type\":\"text\",\"text\":\"t\"}")};
    return v[pick(v.size())];
}
static void mutate(Json & j, int depth = 0) { // changes one place
    if ((j.is_arr() || j.is_obj()) && j.size() && depth < 12 && pick(6)) {
        const size_t i = pick(j.size());
        if (j.is_arr()) {
            if (pick(12) == 0) { j.arr().erase(j.arr().begin() + (long) i); return; }
            if (pick(12) == 0) { j.arr().push_back(j.arr()[i]); return; }
            mutate(j.arr()[i], depth + 1);
        }
        else {
            if (pick(12) == 0) { j.obj().erase(j.obj().begin() + (long) i); return; }
            if (pick(20) == 0) { j.obj()[i].first = mangle(j.obj()[i].first); return; }
            mutate(j.obj()[i].second, depth + 1);
        }
        return;
    }
    j = leaf();
}

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "ref";
    const double limit = argc > 2 ? atof(argv[2]) : 5;
    const int part = argc > 3 ? atoi(argv[3]) : -1;
    if (argc > 4) rng.seed((uint64_t) atoll(argv[4]));
    const auto tok = Tokenizer::load(dir + "/vocab.gguf");
    auto chats = lines(dir + "/chat.jsonl", 3000); for (auto & l : lines(dir + "/tmpl.jsonl", 1500)) chats.push_back(l);
    const auto grams = lines(dir + "/gbnf.jsonl", 100), schemas = lines(dir + "/schema.jsonl", 100), parses = lines(dir + "/parse.jsonl", 1000);
    size_t n[6]{}, good[6]{};
    const auto run = [&](const char * what, int id, const std::function<bool()> & f) {
        if (part >= 0 && part != id) return;
        const auto t = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() < limit) { ++n[id]; good[id] += f(); }
        std::cout << what << ": " << n[id] << " tried, " << good[id] << " accepted\n";
    };
    run("JSON", 0, [&] {
        const std::string s = mangle(chats[pick(chats.size())]);
        try {
            const Json j = Json::parse(s); const std::string d = j.dump();
            if (!(Json::parse(d) == j) && Json::parse(d).dump() != d) wrong("JSON round trip", s);
            if (Json::parse(j.dump_py()).dump() != Json::parse(j.dump(",", ":", true)).dump()) wrong("JSON writers differ", s);
            return true;
        }
        catch (const JsonError &) { return false; }
    });
    run("render_chat", 1, [&] {
        const Json c = Json::parse(chats[pick(chats.size())]);
        Json b = c.at("body");
        for (size_t k = pick(5); k > 0; --k) mutate(b);
        ChatRequest r;
        const auto take = [&](const char * k) { auto * p = b.find(k); return p ? *p : Json(); };
        r.messages = take("messages"); r.tools = take("tools"); r.tool_choice = take("tool_choice"); r.response_format = take("response_format"); r.kwargs = take("chat_template_kwargs");
        r.add_generation_prompt = pick(2); r.parallel_tool_calls = pick(2);
        bool ok = false;
        try { const auto p = render_chat(r); tok->encode(p.text, true); ok = true; if (pick(8) == 0) if (auto g = chat_constraint(*tok, r, p.thinking_open)) g->accept((int32_t) pick(1000)); } catch (const std::runtime_error &) {}
        auto p = ChatParser::make(pick(2), r.tools, true); p->push("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"city\" string=\"false\">1"); p->finish();
        return ok;
    });
    run("parser", 2, [&] {
        static const std::vector<std::string> bits = {"<think>", "</think>", "<｜DSML｜ calls>\n", "<｜DSML｜ calls>", "</｜DSML｜ calls>", "<｜DSML｜ invoke name=\"get_weather\">\n", "<｜DSML｜ invoke name=\"", "\">", "</｜DSML｜ invoke>\n",
            "<｜DSML｜ parameter name=\"city\" string=\"true\">", "<｜DSML｜ parameter name=\"opt\" string=\"false\">", "<｜DSML｜ parameter name=\"days\" string=\"true\">", "</｜DSML｜ parameter>\n", "</｜DSML｜ parameter>", "\n\n", "\n", " ", "x", "日😀", "\xff", "\xe4\xb8",
            "{\"a\": [1, tr", "ue, \"q\\", "u00", "e9\"]}", "\"", "\\", "[", "]", "{", "}", "null", "12", "<", "<｜DSML｜", "</｜DS", "｜DSML｜"};
        const Json c = Json::parse(parses[pick(parses.size())]);
        std::string s;
        if (pick(2)) s = mangle(c.at("text").as_str());
        else { if (pick(2)) s = bits[2] + bits[5] + bits[9 + pick(3)]; for (size_t k = 1 + pick(14); k > 0; --k) s += bits[pick(bits.size())]; }
        const bool open = pick(2), parse = pick(8) != 0;
        auto a = ChatParser::make(open, c.at("tools"), parse), b = ChatParser::make(open, c.at("tools"), parse);
        a->push(s); a->finish();
        std::string rs, ct; std::vector<std::string> as;
        const auto add = [&](const ChatDelta & d) { rs += d.reasoning; ct += d.content; for (auto & x : d.calls) { if ((size_t) x.index >= as.size()) as.resize((size_t) x.index + 1); as[(size_t) x.index] += x.arguments; } };
        for (size_t i = 0; i < s.size();) { const size_t k = 1 + pick(pick(2) ? 1 : 9); add(b->push(std::string_view(s).substr(i, k))); i += k; }
        add(b->finish());
        bool same = a->reasoning() == b->reasoning() && a->content() == b->content() && a->calls().size() == b->calls().size() && rs == b->reasoning() && ct == b->content() && as.size() == b->calls().size();
        for (size_t i = 0; same && i < as.size(); ++i) same = as[i] == a->calls()[i].arguments && a->calls()[i].name == b->calls()[i].name;
        if (!same) wrong("chunks change the result", Json(s).dump("", "", true));
        for (size_t i = 0; i + 1 < a->calls().size(); ++i) try { Json::parse(a->calls()[i].arguments); } catch (const JsonError & e) { wrong(std::string("arguments: ") + e.what() + " " + a->calls()[i].arguments, Json(s).dump()); }
        return !a->calls().empty();
    });
    const auto stroll = [&](Constraint & c) { // the mask, allows() and accept() agree
        std::vector<float> l((size_t) tok->size());
        for (int i = 0; i < 6 && c.active(); ++i) {
            std::fill(l.begin(), l.end(), 0.f); c.mask(l.data(), tok->size());
            std::vector<int32_t> ok;
            for (int k = 0; k < 3000; ++k) { const int32_t t = (int32_t) (k < 260 ? k : pick(l.size())); if ((l[(size_t) t] == 0.f) != c.allows(t)) wrong("mask and allows differ", std::to_string(t)); if (l[(size_t) t] == 0.f) ok.push_back(t); }
            if (ok.empty()) return;
            const int32_t t = ok[pick(ok.size())];
            if (tok->is_eog(t)) return;
            c.accept(t);
            if (!c.active()) wrong("an allowed token was refused", tok->piece(t, true));
        }
    };
    run("GBNF", 3, [&] {
        const Json g = Json::parse(grams[pick(grams.size())]);
        try { auto c = gbnf_constraint(*tok, pick(4) ? mangle(g.at("grammar").as_str()) : g.at("grammar").as_str()); stroll(*c); return true; } catch (const std::runtime_error &) { return false; }
    });
    run("schema", 4, [&] {
        Json s = Json::parse(schemas[pick(schemas.size())]).at("schema");
        for (size_t k = pick(4); k > 0; --k) mutate(s);
        try { auto c = schema_constraint(*tok, s); stroll(*c); return true; } catch (const std::runtime_error &) { return false; }
    });
    run("tokenizer", 5, [&] {
        std::string s; for (size_t k = pick(200); k > 0; --k) { const char * const x[] = {"<｜User｜>", "｜DSML｜", "日本", " ", "\n", "word", "123", "\xe2\x80"}; if (pick(3)) s += (char) rng(); else s += x[pick(8)]; }
        const auto a = tok->encode(s, true); const std::string d = tok->decode(a, true);
        if (tok->decode(tok->encode(d, true), true) != d) wrong("tokenizer round trip", Json(s).dump("", "", true));
        return true;
    });
    std::cout << (bad ? "FAILED\n" : "ok\n");
    return bad != 0;
}
