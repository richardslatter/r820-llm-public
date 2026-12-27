// Perplexity as llama-perplexity computes it: chunks of C tokens, the second half scored. ppl MODEL TOKENS C B CHUNKS [first chunk]
#include "../src/engine.h"
#include <cstdio>
#include <fstream>
using namespace rx;
int main(int, char ** argv) {
    std::vector<int32_t> tk; { std::ifstream in(argv[2]); int t; while (in >> t) tk.push_back(t); }
    const int C = atoi(argv[3]), B = atoi(argv[4]), N = atoi(argv[5]), first = argv[6] ? atoi(argv[6]) : 0;
    ModelOpts o; o.target = argv[1]; CardPlan cp; cp.draft = false; if (getenv("GROUPS")) { const int n = atoi(getenv("GROUPS")); cp.groups[0] = n / 10; cp.groups[1] = n % 10; } if (getenv("SHEXP")) cp.shexp_from = atoi(getenv("SHEXP"));
    Engine e(o, C + 8, getenv("GPU") ? &cp : nullptr);
    double nll = 0, sq = 0; int n = 0; const double t0 = now_ms(); int read = 0;
    for (int c = first; c < first + N; ++c) {
        e.truncate(0);
        const int32_t * t = &tk[(size_t) c * (size_t) C]; double part = 0; int pn = 0;
        for (int p = 0; p < C; p += B) {
            const int b = std::min(B, C - p); e.decode(t + p, b); read += b;
            for (int i = 0; i < b; ++i) if (p + i >= C / 2 - 0 && p + i < C - 1) { // scores token p+i+1
                const float * l = e.logits(i); float m = -1e30f; for (int j = 0; j < N_VOCAB; ++j) m = std::max(m, l[j]);
                double z = 0; for (int j = 0; j < N_VOCAB; ++j) z += std::exp((double) l[j] - m);
                const double x = std::log(z) + m - l[t[p + i + 1]]; nll += x; sq += x * x; ++n; part += x; ++pn;
            }
        }
        printf("chunk %d: perplexity %.4f, all so far %.4f +- %.4f, %.2f tok/s\n", c, std::exp(part / pn), std::exp(nll / n), std::exp(nll / n) * std::sqrt((sq / n - nll / n * nll / n) / (n - 1)), read / (now_ms() - t0) * 1e3);
        fflush(stdout);
    }
}
