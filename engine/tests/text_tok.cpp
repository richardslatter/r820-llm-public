// Tokenizer against the captured corpus. usage: text_tok <ref dir>
#include "../src/json.h"
#include "../src/tokenizer.h"
#include <chrono>
#include <fstream>
#include <iostream>

using namespace rx;
using Clock = std::chrono::steady_clock;
static std::string unhex(const std::string & h) { std::string s; for (size_t i = 0; i + 1 < h.size(); i += 2) s += (char) std::stoi(h.substr(i, 2), nullptr, 16); return s; }
// the old engine took these for special tokens in plain text too
static bool marker(const std::string & s) { for (const char * m : {"<think>", "</think>", "｜DSML｜", "<dsml:", "</dsml:"}) if (s.find(m) != s.npos) return true; return false; }
static double ms(Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); }

int main(int argc, char ** argv) {
    const std::string dir = argc > 1 ? argv[1] : "ref";
    auto t0 = Clock::now();
    auto tok = Tokenizer::load(dir + "/vocab.gguf");
    std::cout << "load " << ms(t0) << " ms\n";
    int bad = 0;
    std::string line, all;
    for (const auto & [file, special] : {std::pair{"/tok.jsonl", true}, {"/tok_plain.jsonl", false}}) {
        std::ifstream f(dir + file);
        size_t n = 0, ok = 0, ntok = 0, bytes = 0; double spent = 0;
        while (std::getline(f, line)) {
            const Json r = Json::parse(line);
            const std::string & s = r.at("s").as_str();
            if (!special && marker(s)) continue;
            if (all.size() < 20000000) all += s;
            t0 = Clock::now();
            const auto v = tok->encode(s, special);
            spent += ms(t0); bytes += s.size(); ntok += v.size();
            const auto & w = r.at("t").arr();
            bool same = v.size() == w.size();
            for (size_t i = 0; same && i < v.size(); ++i) same = v[i] == w[i].as_int();
            ++n; ok += same;
            if (!same && ++bad < 6) {
                std::cout << file << " differs: " << Json(s.substr(0, 200)).dump("", "", true) << "\n  got ";
                size_t i = 0; while (i < v.size() && i < w.size() && v[i] == w[i].as_int()) ++i;
                for (size_t k = i; k < v.size() && k < i + 8; ++k) std::cout << v[k] << " ";
                std::cout << "\n  ref ";
                for (size_t k = i; k < w.size() && k < i + 8; ++k) std::cout << w[k].as_int() << " ";
                std::cout << "at token " << i << "\n";
            }
            std::string clean; Json::quote(clean, s);
            if (tok->decode(v, true) != Json::parse(clean).as_str() && ++bad < 6) std::cout << "round trip differs: " << clean.substr(0, 200) << "\n";
        }
        std::cout << file << ": " << ok << "/" << n << " equal, " << ntok << " tokens, " << (double) bytes / 1e3 / spent << " MB/s\n";
    }
    {
        std::ifstream f(dir + "/tok_bytes.jsonl"); // invalid UTF-8 too
        size_t n = 0, ok = 0;
        while (std::getline(f, line)) {
            const Json r = Json::parse(line);
            const std::string s = unhex(r.at("b").as_str());
            if (!r.at("sp").as_bool() && marker(s)) continue;
            Json v = Json::array(); for (int32_t t : tok->encode(s, r.at("sp").as_bool())) v.push(t);
            const bool same = v == r.at("t");
            ++n; ok += same;
            if (!same && ++bad < 6) std::cout << "bytes " << r.at("b").dump() << "\n  got " << v.dump() << "\n  ref " << r.at("t").dump() << "\n";
        }
        std::cout << "/tok_bytes.jsonl: " << ok << "/" << n << " equal\n";
    }
    {
        std::ifstream f(dir + "/detok.jsonl");
        size_t n = 0, ok = 0;
        while (std::getline(f, line)) {
            const Json r = Json::parse(line);
            std::string q; Json::quote(q, tok->piece((int32_t) r[0].as_int(), true)); // invalid bytes become U+FFFD: here one each, in the capture one a run
            const auto one = [](std::string x) { for (size_t k; (k = x.find("\xef\xbf\xbd\xef\xbf\xbd")) != x.npos;) x.erase(k, 3); return x; };
            const bool same = one(Json::parse(q).as_str()) == one(r[1].as_str());
            ++n; ok += same;
            if (!same && ++bad < 12) std::cout << "piece " << r[0].as_int() << ": " << q << " ref " << r[1].dump() << "\n";
        }
        std::cout << "/detok.jsonl: " << ok << "/" << n << " equal\n";
    }
    std::ifstream pf(dir + "/pieces.json"); // exact bytes and flags
    if (pf && std::getline(pf, line)) {
        const Json r = Json::parse(line); size_t ok = 0; const auto & a = r.at("p").arr();
        for (size_t i = 0; i < a.size(); ++i) {
            const std::string s = unhex(a[i][0].as_str()), p = unhex(a[i][1].as_str());
            const int32_t t = (int32_t) i;
            ok += tok->piece(t, true) == s && tok->piece(t, false) == p && tok->is_eog(t) == (a[i][2].as_int() != 0) && tok->is_control(t) == (a[i][3].as_int() != 0) && tok->find(s) == t;
        }
        std::cout << "/pieces.json: " << ok << "/" << a.size() << " equal\n";
        bad += ok != a.size() || (int) a.size() != tok->size() || r.at("bos").as_int() != tok->bos() || r.at("eos").as_int() != tok->eos();
    }
    for (int k = 0; k < 2; ++k) {
        t0 = Clock::now();
        const auto v = tok->encode(all, true);
        const double t = ms(t0);
        std::cout << "one string of " << all.size() / 1000000 << " MB: " << (double) all.size() / 1e3 / t << " MB/s, " << (double) v.size() / t / 1e3 << " Mtok/s\n";
    }
    std::cout << (bad ? "FAILED\n" : "ok\n");
    return bad != 0;
}
