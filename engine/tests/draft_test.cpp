// The draft on real text: how often the target's most likely tokens agree with it, by depth and by its own confidence.
// draft_test MODEL TOKENS DEPTH ROUNDS [1: 4 tokens of text between rounds]   env GPU=1
#include "../src/engine.h"
#include "../src/noise.h"
#include <algorithm>
#include <cstdio>
#include <fstream>
using namespace rx;
int main(int, char ** argv) {
    std::vector<int32_t> tk; { std::ifstream in(argv[2]); int t; while (in >> t) tk.push_back(t); }
    const int depth = atoi(argv[3]), rounds = atoi(argv[4]);
    ModelOpts o; o.target = argv[1]; o.draft = "/mnt/models/dspark/dspark-1214-ik-q6k.gguf";
    CardPlan cp; if (getenv("GROUPS")) { const int n = atoi(getenv("GROUPS")); cp.groups[0] = n / 10; cp.groups[1] = n % 10; } if (getenv("SHEXP")) cp.shexp_from = atoi(getenv("SHEXP")); if (getenv("HEAD")) cp.head = (float) atof(getenv("HEAD")); if (getenv("ENGRAM")) cp.engram = atoi(getenv("ENGRAM")); if (getenv("NODRAFT")) cp.draft = false;
    Engine e(o, 1 << 16, getenv("GPU") ? &cp : nullptr);
    int p = 0; for (; p + 8 <= depth; p += 8) e.decode(&tk[(size_t) p], 8);
    e.draft_reset(std::max(0, p - 128));
    const float stop[5] = {0, 0, 0, 0, 0};
    int reach[5] = {}, hit[5] = {}, cn[5] = {}, ch[5] = {}; double cc[5] = {}, ms = 0, msd = 0;
    for (int r = 0; r < rounds; ++r) {
        double t0 = now_ms();
        const Engine::Draft d = e.draft(tk[(size_t) p], 5, 0.0f, noise_key, 1, 0, stop);
        ms += now_ms() - t0; if (getenv("TALK")) fprintf(stderr, "round %d at %d: drafted %d in %.1f ms\n", r, p, d.n, now_ms() - t0); t0 = now_ms();
        int32_t b[6] = {tk[(size_t) p]}; for (int i = 0; i < 5; ++i) b[i + 1] = d.tok[i];
        e.decode(b, 6); msd += now_ms() - t0; if (getenv("TALK")) fprintf(stderr, "  target %.1f ms\n", now_ms() - t0);
        bool ok = true;
        for (int i = 0; i < 5 && ok; ++i) {
            const float * l = e.logits(i); const int a = (int) (std::max_element(l, l + N_VOCAB) - l);
            ok = a == d.tok[i]; ++reach[i]; hit[i] += ok;
            const float c = d.conf[i]; const int k = c < .3f ? 0 : c < .5f ? 1 : c < .7f ? 2 : c < .9f ? 3 : 4; ++cn[k]; ch[k] += ok; cc[k] += c;
        }
        if (!e.truncate(p + 1)) { printf("truncate failed\n"); return 1; }
        ++p; for (int i = 0; i < 3; ++i, ++p) { if (getenv("TALK")) fprintf(stderr, "  single at %d, holds %d\n", p, e.n()); e.decode(&tk[(size_t) p], 1); }
    }
    printf("draft %.1f ms, target batch of 6 %.1f ms\naccepted given reached, by depth:", ms / rounds, msd / rounds);
    double tot = 0; for (int i = 0; i < 5; ++i) { printf(" %d/%d", hit[i], reach[i]); tot += hit[i]; }
    printf("  (%.2f of 5 a round)\nby confidence (<.3 .3-.5 .5-.7 .7-.9 >.9):", tot / rounds);
    for (int i = 0; i < 5; ++i) printf("  %.2f -> %.2f (%d)", cn[i] ? cc[i] / cn[i] : 0, cn[i] ? (double) ch[i] / cn[i] : 0, cn[i]);
    printf("\n");
    if (getenv("PROF")) { double sum[32] = {}; for (int r = 0; r < 10; ++r, ++p) { e.decode(&tk[(size_t) p], 1); for (double & x : e.prof) x = 0; e.draft(tk[(size_t) p + 1], 5, 0.0f, noise_key, 1, 0, stop); for (int i = 0; i < 32; ++i) sum[i] += e.prof[i] / 10; } for (int i = 0; i < 31; ++i) if (sum[i] > 0.03) printf("    %-16s %7.3f ms\n", Engine::prof_name[i], sum[i]); }
}
