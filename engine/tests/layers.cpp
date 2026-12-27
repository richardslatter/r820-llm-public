// Runs the token list of the reference dump and compares every stage: layers MODEL TOKENS.txt REFDIR [step ...]
#include "../src/engine.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
using namespace rx;

int main(int argc, char ** argv) {
    std::vector<std::vector<int32_t>> steps;
    { std::ifstream in(argv[2]); std::string l; while (std::getline(in, l)) { std::istringstream s(l); std::vector<int32_t> v; int t; while (s >> t) v.push_back(t); if (!v.empty()) steps.push_back(v); } }
    const std::string ref = argv[3];
    if (steps.empty()) { printf("no tokens in %s\n", argv[2]); return 1; }
    std::map<std::string, std::vector<long>> shape;
    { std::ifstream in(ref + "/index.txt"); std::string l; while (std::getline(in, l)) { std::istringstream s(l); std::string a, b, c; s >> a >> b >> c; long n[4]; if (s >> n[0] >> n[1] >> n[2] >> n[3]) shape[a + " " + b] = {n[0], n[1], n[2], n[3], c == "i32"}; } }
    double t0 = now_ms();
    ModelOpts o; o.target = argv[1];
    
    CardPlan cp; if (getenv("GROUPS")) { const int n = atoi(getenv("GROUPS")); cp.groups[0] = n / 10; cp.groups[1] = n % 10; } if (getenv("SHEXP")) cp.shexp_from = atoi(getenv("SHEXP"));
    Engine e(o, 8192, getenv("GPU") ? &cp : nullptr);
    printf("loaded in %.1f s, %.2f GB repacked\n", (now_ms() - t0) / 1e3, (double) e.model().bytes / 1e9);
    int cur = 0; double worst = 0; std::map<std::string, std::pair<double, int>> by; std::string worst_at;
    const bool verbose = getenv("V") != nullptr;
    const auto load = [&](const std::string & name) {
        std::vector<float> v; FILE * f = fopen((ref + "/s" + std::to_string(cur) + "/" + name + ".bin").c_str(), "rb"); if (!f) return v;
        fseek(f, 0, SEEK_END); v.resize((size_t) ftell(f) / 4); fseek(f, 0, SEEK_SET); if (fread(v.data(), 4, v.size(), f) != v.size()) v.clear(); fclose(f); return v; };
    const auto cmp = [&](const char * nm, int l, const float * x, int n, int B) {
        std::string name = std::string(nm) + (l >= 0 ? "-" + std::to_string(l) : "");
        std::vector<float> r = load(name);
        if (r.size() != (size_t) n * (size_t) B) return;
        std::vector<float> y(x, x + r.size());
        if (std::string(nm) == "ffn_moe_topk" || std::string(nm) == "lid_top_k") { // ids: compare as sets
            int miss = 0; for (int b = 0; b < B; ++b) { std::multiset<int> a; for (int i = 0; i < n; ++i) { int v; memcpy(&v, &r[(size_t) (b * n + i)], 4); a.insert(v); } for (int i = 0; i < n; ++i) if (!a.count((int) x[b * n + i])) ++miss; }
            auto & s = by[nm]; s.first += miss; s.second += n * B; if (verbose && miss) printf("  %s: %d of %d differ\n", name.c_str(), miss, n * B); return; }
        if (std::string(nm) == "attn_wo_a") { for (int b = 0; b < B; ++b) for (int g = 0; g < 8; ++g) memcpy(&y[(size_t) ((g * B + b) * 1024)], x + (b * 8 + g) * 1024, 4096); }
        if (std::string(nm) == "ffn_moe_weights_scaled") { for (int b = 0; b < B; ++b) { std::sort(y.begin() + b * n, y.begin() + (b + 1) * n); std::sort(r.begin() + b * n, r.begin() + (b + 1) * n); } }
        double d = 0, s = 0; for (size_t i = 0; i < r.size(); ++i) { d += ((double) y[i] - r[i]) * ((double) y[i] - r[i]); s += (double) r[i] * r[i]; }
        const double rel = std::sqrt(d / (s + 1e-30));
        auto & q = by[nm]; q.first = std::max(q.first, rel); q.second++;
        if (rel > worst) { worst = rel; worst_at = name; }
        if (verbose) printf("  %-26s %.4f\n", name.c_str(), rel);
    };
    std::set<int> want; for (int i = 4; i < argc; ++i) want.insert(atoi(argv[i]));
    for (; cur < (int) steps.size(); ++cur) {
        const auto & s = steps[(size_t) cur];
        const bool tr = (cur > 0 || getenv("ALL")) && (want.empty() || want.count(cur));
        by.clear(); worst = 0;
        t0 = now_ms();
        for (size_t i = 0; i < s.size(); i += 8) {
            const int B = (int) std::min<size_t>(8, s.size() - i);
            if (tr) e.trace = cmp; else e.trace = nullptr;
            e.decode(s.data() + i, B);
        }
        const double ms = now_ms() - t0;
        const int B = (int) s.size(); // compare the logits
        std::vector<float> r = load("result_output");
        const int nl = (int) (r.size() / N_VOCAB), last = (int) ((s.size() - 1) % 8);
        double kl = 0; int same = 0; double rel = 0;
        for (int i = 0; i < nl; ++i) {
            const float * a = r.data() + (size_t) i * N_VOCAB, * b = e.logits(nl == 1 ? last : i);
            double ma = -1e30, mb = -1e30; int ia = 0, ib = 0; for (int j = 0; j < N_VOCAB; ++j) { if (a[j] > ma) ma = a[j], ia = j; if (b[j] > mb) mb = b[j], ib = j; }
            double za = 0, zb = 0, d = 0, q = 0; for (int j = 0; j < N_VOCAB; ++j) { za += std::exp(a[j] - ma); zb += std::exp(b[j] - mb); d += (a[j] - b[j]) * (a[j] - b[j]); q += a[j] * a[j]; }
            for (int j = 0; j < N_VOCAB; ++j) { const double pa = std::exp(a[j] - ma) / za; if (pa > 1e-12) kl += pa * ((a[j] - ma - std::log(za)) - (b[j] - mb - std::log(zb))); }
            same += ia == ib; rel += std::sqrt(d / q) / nl;
        }
        if (nl == 0) { printf("step %d: no reference logits in %s\n", cur, ref.c_str()); return 1; }
        if (tr && by.size() < 10) { printf("step %d: only %zu stages matched\n", cur, by.size()); return 1; }
        printf("step %d: %d tokens %.1f ms%s | logits rel %.4f KLD %.5f top token %d/%d\n", cur, B, ms, tr ? " (traced)" : "", rel, kl / std::max(1, nl), same, nl);
        if (tr) for (auto & [k, v] : by) printf("    %-24s max rel err %.4f (%d)\n", k.c_str(), v.first, v.second);
        if (tr) printf("    worst: %s %.4f\n", worst_at.c_str(), worst);
        fflush(stdout);
    }
}
