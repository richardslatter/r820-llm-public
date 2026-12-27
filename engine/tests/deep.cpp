// What a prompt leaves behind: reads LEN tokens by the prompt path (or, with STEPS=1, in decode steps of 8), then scores the
// next N in steps of 8. deep MODEL TOKENS LEN N FROM...: a chunk starts at each FROM
#include "../src/engine.h"
#include "../src/prompt.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
using namespace rx;
int main(int argc, char ** argv) {
    std::vector<int32_t> tk; { std::ifstream in(argv[2]); int t; while (in >> t) tk.push_back(t); }
    const int L = atoi(argv[3]), N = atoi(argv[4]); const bool steps = getenv("STEPS");
    ModelOpts o; o.target = argv[1]; CardPlan cp; cp.draft = false; if (const char * g = getenv("GROUPS")) cp.groups[0] = g[0] - '0', cp.groups[1] = g[1] - '0'; if (const char * x = getenv("SHEXP")) cp.shexp_from = atoi(x); Engine e(o, L + N + 64, &cp);
    PromptOpts po; if (getenv("PRIOR")) po.prior = getenv("PRIOR");
    if (getenv("REPLAY")) po.replay = atoi(getenv("REPLAY"));
    std::unique_ptr<Prompt> p; if (!steps) p = std::make_unique<Prompt>(e, po);
    FILE * out = getenv("OUT") ? fopen(getenv("OUT"), "w") : nullptr; // every token's
    double nll = 0, sq = 0; int n = 0;
    const auto score = [&](const float * l, int32_t next, double & part) {
        float m = -1e30f; for (int j = 0; j < N_VOCAB; ++j) m = std::max(m, l[j]);
        double z = 0; for (int j = 0; j < N_VOCAB; ++j) z += std::exp((double) l[j] - m);
        const double x = std::log(z) + m - l[next]; nll += x; sq += x * x; ++n; part += x; if (out) fprintf(out, "%.5f\n", x);
    };
    for (int a = 5; a < argc; ++a) {
        const int32_t * t = &tk[(size_t) atoi(argv[a])]; double part = 0; const double t0 = now_ms();
        e.restore(Snap{}, std::make_unique<Conv>(e.conv().n_ctx));
        if (p) { p->read(t, L, [](int) { return true; }); score(p->logits(), t[L], part); }
        else for (int i = 0; i < L; i += 8) { const int b = std::min(8, L - i); e.decode(t + i, b); if (i + b == L) score(e.logits(b - 1), t[L], part); }
        const double t1 = now_ms(); std::vector<double> ms;
        for (int i = L; i < L + N; i += 8) { const int b = std::min(8, L + N - i); if (i == L + 8) for (double & x : e.prof) x = 0; const double c = now_ms(); e.decode(t + i, b); ms.push_back(now_ms() - c); for (int k = 0; k < b; ++k) score(e.logits(k), t[i + k + 1], part); }
        std::sort(ms.begin(), ms.end()); printf("steps of 8: median %.0f ms\n", ms[ms.size() / 2]); if (getenv("PROF")) for (int i = 0; i < 28; ++i) printf("    %-16s %7.3f ms\n", Engine::prof_name[i], e.prof[i] / (double) (ms.size() - 1)); printf("from %s: read in %.1f s, nll %.4f over %d | all: %.4f +- %.4f\n", argv[a], (t1 - t0) / 1e3, part / (N + 1), N + 1, nll / n, std::sqrt((sq / n - nll / n * nll / n) / (n - 1))); fflush(stdout);
    }
}
