// Decode speed on real text: bench MODEL TOKENS(one long line) DEPTH B[,B...] [steps]   env: GPU=1 GROUPS=n HEAD=f
#include "../src/engine.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
using namespace rx;
int main(int argc, char ** argv) {
    std::vector<int32_t> tk; { std::ifstream in(argv[2]); int t; while (in >> t) tk.push_back(t); }
    const int depth = atoi(argv[3]), steps = argc > 5 ? atoi(argv[5]) : 24;
    ModelOpts o; o.target = argv[1];
    CardPlan cp; if (getenv("GROUPS")) { const int n = atoi(getenv("GROUPS")); cp.groups[0] = n / 10; cp.groups[1] = n % 10; } if (getenv("SHEXP")) cp.shexp_from = atoi(getenv("SHEXP")); if (getenv("HEAD")) cp.head = (float) atof(getenv("HEAD")); if (getenv("ENGRAM")) cp.engram = atoi(getenv("ENGRAM"));
    Engine e(o, 1 << 16, getenv("GPU") ? &cp : nullptr);
    if (e.card()) { size_t f, t; gpu_free_mem(&f, &t); printf("%zu MiB of weights, %zu MiB free on the card\n", e.card()->bytes >> 20, f >> 20); }
    double t0 = now_ms(); int p = 0;
    for (; p + 8 <= depth; p += 8) e.decode(&tk[(size_t) p], 8);
    printf("read %d tokens in %.1f s (%.1f tok/s)\n", p, (now_ms() - t0) / 1e3, p / (now_ms() - t0) * 1e3);
    std::stringstream ss(argv[4]); std::string s;
    while (std::getline(ss, s, ',')) {
        for (double & x : e.prof) x = 0;
        if (e.card()) gpu_stages(e.card()->gpu(), false); // kernel idle between steps
        const int B = atoi(s.c_str()); std::vector<double> ms; double nll = 0; int nn = 0;
        for (int i = 0; i < steps; ++i) {
            if (p + B + 1 > (int) tk.size()) break;
            const double a = now_ms(); e.decode(&tk[(size_t) p], B); ms.push_back(now_ms() - a);
            for (int b = 0; b < B; ++b) { const float * l = e.logits(b); double m = -1e30, z = 0; for (int j = 0; j < N_VOCAB; ++j) m = std::max(m, (double) l[j]); for (int j = 0; j < N_VOCAB; ++j) z += std::exp(l[j] - m); nll -= l[tk[(size_t) (p + b + 1)]] - m - std::log(z); ++nn; }
            p += B;
        }
        { double m = 0; for (double x : ms) m += x; m /= (double) ms.size(); for (size_t i = 0; i < ms.size(); ++i) if (ms[i] > 1.5 * m) printf("    step %zu took %.0f ms\n", i, ms[i]); }
        std::vector<double> q = ms; std::sort(q.begin(), q.end()); double sum = 0; for (double x : ms) sum += x;
        printf("B=%d: median %.1f ms, mean %.1f, best %.1f | %.2f tok/s | nll %.4f over %d\n", B, q[q.size() / 2], sum / (double) ms.size(), q[0], B * 1e3 / (sum / (double) ms.size()), nll / nn, nn);
        if (getenv("PROF")) for (int i = 0; i < 28; ++i) printf("    %-16s %7.3f ms\n", Engine::prof_name[i], e.prof[i] / (double) ms.size());
        if (getenv("PROF") && e.card()) { // the last step's jobs by kind of layer
            Gpu * g = e.card()->gpu(); const int last = gpu_last(g); double sum[3] = {}; int n[3] = {};
            for (int j = last - 130; j <= last; ++j) { double a, z; gpu_times(g, j, &a, &z); const int k = gpu_kind(g, j); if (k == 2) sum[0] += z - a, ++n[0]; if (k == 3) sum[1] += z - a, ++n[1]; if (k == 4) sum[2] += z - a, ++n[2]; }
            printf("    card: att1 %.0f us x %d, att2 %.0f us x %d, shexp %.0f us x %d\n", sum[0] / std::max(1, n[0]), n[0], sum[1] / std::max(1, n[1]), n[1], sum[2] / std::max(1, n[2]), n[2]);
        }
        if (e.card()) gpu_stages(e.card()->gpu(), true);
        fflush(stdout);
    }
}
