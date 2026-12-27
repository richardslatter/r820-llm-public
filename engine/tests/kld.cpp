// kld MODEL TOKENS START COUNT B OUT [REF]: log-probabilities of COUNT tokens after START, read B at a time, written to OUT; with REF, their
// divergence from an earlier run's. A change is as exact as the engine itself when this is no larger than between two values of B. env: NOGPU
#include "../src/engine.h"
#include <cstdio>
#include <fstream>
using namespace rx;
int main(int, char ** argv) {
    std::vector<int32_t> tk; { std::ifstream in(argv[2]); int t; while (in >> t) tk.push_back(t); }
    const int start = atoi(argv[3]), count = atoi(argv[4]), B = atoi(argv[5]);
    ModelOpts o; o.target = argv[1]; CardPlan cp; Engine e(o, 1 << 16, getenv("NOGPU") ? nullptr : &cp);
    FILE * out = fopen(argv[6], "wb"), * ref = argv[7] ? fopen(argv[7], "rb") : nullptr;
    while (e.n() < start) e.decode(&tk[(size_t) e.n()], std::min(8, start - e.n()));
    std::vector<float> a(N_VOCAB), b(N_VOCAB); double kl = 0, kmax = 0, nll = 0, rnll = 0; int top = 0, n = 0;
    while (n < count) {
        const int p = e.n(), k = std::min(B, count - n); e.decode(&tk[(size_t) p], k);
        for (int i = 0; i < k; ++i, ++n) {
            const float * l = e.logits(i); double m = -1e30, z = 0; for (int j = 0; j < N_VOCAB; ++j) m = std::max(m, (double) l[j]); for (int j = 0; j < N_VOCAB; ++j) z += std::exp(l[j] - m);
            for (int j = 0; j < N_VOCAB; ++j) a[(size_t) j] = (float) (l[j] - m - std::log(z));
            fwrite(a.data(), 4, a.size(), out); const size_t next = (size_t) tk[(size_t) (p + i + 1)]; nll -= a[next];
            if (!ref) continue;
            if (fread(b.data(), 4, b.size(), ref) != b.size()) return 1;
            double d = 0; int x = 0, y = 0; for (int j = 0; j < N_VOCAB; ++j) { d += std::exp((double) b[(size_t) j]) * (b[(size_t) j] - a[(size_t) j]); if (a[(size_t) j] > a[(size_t) x]) x = j; if (b[(size_t) j] > b[(size_t) y]) y = j; }
            kl += d; kmax = std::max(kmax, d); top += x == y; rnll -= b[next];
        }
    }
    printf("nll %.4f", nll / n); if (ref) printf(" (ref %.4f) | KLD mean %.6f max %.4f | same top token %d of %d", rnll / n, kl / n, kmax, top, n); printf("\n"); fclose(out); return 0;
}
