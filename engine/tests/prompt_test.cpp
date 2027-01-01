// The prompt path against decode steps. prompt_test MODEL MODE TOKENS ...
//   layers TOKENS N [P]        every tensor of every layer, N (1..8) tokens after P read ones, against the CPU's decode
//   ref TOKENS N FILE          decode steps on the CPU up to N tokens, saved; goes on from FILE's state if it is there (60 s a call)
//   cmp TOKENS N FILE [A,B..]  reads N tokens (first A, then B .., then the rest), compares with the saved state
//   leave TOKENS N             the caller goes away inside a read, at several places; then a snapshot is restored and read on from
//   edge TOKENS N[,N..]        the state 1 and 32 tokens before a prompt's end: goes back there and decodes the rest again
//   deep TOKENS N FILE AT      a read of N tokens after AT ones: FILE's state, its rows repeated up to there (memory and speed)
//   cancel TOKENS N            stops a read at its first chance, reads the rest, compares with one read of all; the same
//                              from a snapshot taken inside a read
//   speed TOKENS N[,N..] [at]  tok/s, and decode going on afterwards
//   needle TOKENS N FILE       codes hidden in N tokens of the .txt files in TOKENS (comma list), asked for at the end; goes on
//                              from FILE's state (45 s a call, SECONDS)
//   uneven TOKENS N[,N..]      lengths that fill the batches badly, after an odd and an even start, against another split
//   again TOKENS N BEFORE      one of `uneven`, every split twice: is a difference the split's or the run's?
//   cuts TOKENS N              how reads of every length up to N are split into waves
//   diff TOKENS N FILE REF      two saved states: how far apart decode steps on the card and on the CPU are
//   rewind TOKENS P,G,M        a chat turn: P tokens read, G decoded, those dropped, M others read, 8 decoded; against the same without G
//   far TOKENS N [D]           after N tokens (over 16384): decode steps with the card's index search against the CPU's, and the mean
//                              nll of the next D (256) tokens
//   kernels TOKENS N           the card's kernels on real weights and rows, after N tokens, against double precision
#include "../src/prompt.h"
#include "../src/tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
using namespace rx;

#include <random>
static std::vector<int32_t> tokens(const char * f) { std::vector<int32_t> t; std::ifstream in(f); int x; while (in >> x) t.push_back(x); return t; }
struct Diff { double e = 0, r = 0, mx = 0; void add(double a, double b) { e += (a - b) * (a - b); r += b * b; mx = std::max(mx, std::fabs(a - b)); } double rel() const { return std::sqrt(e / std::max(r, 1e-300)); } };
static double kld(const float * p, const float * q) { // KL(p || q) of two logit rows
    double mp = -1e30, mq = -1e30, zp = 0, zq = 0, k = 0;
    for (int i = 0; i < N_VOCAB; ++i) { mp = std::max(mp, (double) p[i]); mq = std::max(mq, (double) q[i]); }
    for (int i = 0; i < N_VOCAB; ++i) { zp += std::exp(p[i] - mp); zq += std::exp(q[i] - mq); }
    for (int i = 0; i < N_VOCAB; ++i) { const double a = p[i] - mp - std::log(zp), b = q[i] - mq - std::log(zq); k += std::exp(a) * (a - b); }
    return k;
}
static int top(const float * l) { return (int) (std::max_element(l, l + N_VOCAB) - l); }
static double nll(const float * l, int t) { double m = -1e30, z = 0; for (int j = 0; j < N_VOCAB; ++j) m = std::max(m, (double) l[j]); for (int j = 0; j < N_VOCAB; ++j) z += std::exp(l[j] - m); return -(l[t] - m - std::log(z)); }

struct State { int n = 0; std::vector<int32_t> tok; std::vector<int16_t> row[4], key[4]; std::vector<float> rd[4], kd[4], lg, ft; Snap s; };
template <class F> static void each(State & s, F && f) {
    f(&s.n, sizeof s.n);
    const auto v = [&](auto & x) { size_t n = x.size(); f(&n, sizeof n); x.resize(n); f(x.data(), n * sizeof(x[0])); };
    v(s.tok); for (int i = 0; i < 4; ++i) { v(s.row[i]); v(s.key[i]); v(s.rd[i]); v(s.kd[i]); } v(s.lg); v(s.ft); f(&s.s.n, 16); v(s.s.rows); v(s.s.d); v(s.s.pend);
}
static bool load(const char * f, State & s) { std::ifstream in(f, std::ios::binary); if (!in) return false; each(s, [&](void * p, size_t n) { in.read((char *) p, (std::streamsize) n); }); return (bool) in; }
static void save(const char * f, State & s) { std::ofstream o(f, std::ios::binary); each(s, [&](void * p, size_t n) { o.write((const char *) p, (std::streamsize) n); }); }
static State take(Engine & e, const float * lg, const float * ft, int nf) {
    State s; Conv & c = e.conv(); s.n = e.n(); s.tok = c.tok; s.s = e.snapshot();
    for (int i = 0; i < 4; ++i) { const size_t r = (size_t) Conv::rows(i, s.n); s.row[i].assign(c.row[0][i], c.row[0][i] + r * D); s.rd[i].assign(c.row_d[0][i], c.row_d[0][i] + r); s.key[i].assign(c.key[i], c.key[i] + r * IDX_D); s.kd[i].assign(c.key_d[i], c.key_d[i] + r); }
    s.lg.assign(lg, lg + N_VOCAB); s.ft.assign(ft, ft + (size_t) nf * DR_FEAT); return s;
}
static void put(Engine & e, const State & s) {
    auto c = std::make_unique<Conv>(e.conv().n_ctx); c->tok = s.tok;
    for (int i = 0; i < 4; ++i) { for (int k = 0; k < N_NODE; ++k) { memcpy(c->row[k][i], s.row[i].data(), s.row[i].size() * 2); memcpy(c->row_d[k][i], s.rd[i].data(), s.rd[i].size() * 4); } memcpy(c->key[i], s.key[i].data(), s.key[i].size() * 2); memcpy(c->key_d[i], s.kd[i].data(), s.kd[i].size() * 4); }
    e.restore(s.s, std::move(c));
}
static bool nodes_agree(Engine & e, int n) { Conv & c = e.conv(); for (int i = 0; i < 4; ++i) for (int k = 1; k < N_NODE; ++k) { const size_t r = (size_t) Conv::rows(i, n); if (memcmp(c.row[k][i], c.row[0][i], r * D * 2) || memcmp(c.row_d[k][i], c.row_d[0][i], r * 4)) return false; } return true; }
static void compare(const State & a, const State & b) { // b: the reference
    const char * nm[4] = {"rows 2-7", "rows 8-13", "rows 14-19", "rows 20-39"};
    for (int i = 0; i < 4; ++i) {
        const size_t r = b.rd[i].size(); if (a.rd[i].size() != r) { printf("  %s: %zu rows, not %zu\n", nm[i], a.rd[i].size(), r); continue; }
        Diff d, k, worst; double w = 0; size_t wr = 0;
        for (size_t j = 0; j < r; ++j) { Diff o; for (int z = 0; z < D; ++z) { const double x = a.row[i][j * D + z] * (double) a.rd[i][j], y = b.row[i][j * D + z] * (double) b.rd[i][j]; d.add(x, y); o.add(x, y); } if (o.rel() > w) w = o.rel(), wr = j; for (int z = 0; z < IDX_D; ++z) k.add(a.key[i][j * IDX_D + z] * (double) a.kd[i][j], b.key[i][j * IDX_D + z] * (double) b.kd[i][j]); }
        printf("  %-10s %5zu: rows %.4f (worst %.3f at %zu), keys %.4f\n", nm[i], r, d.rel(), w, wr, k.rel());
    }
    const auto win = [&](const Snap & s, int l, int p) -> std::pair<const int16_t *, float> { size_t at = 0; for (int i = 0; i <= l; ++i) { const int lo = i < DEC_FIRST ? s.enc_lo : i < N_LAYER ? s.dec_lo : s.dr_lo, f = std::max({0, lo, s.n - (i < N_LAYER ? WIN - 1 : DR_CTX)}); if (i == l) return p < f ? std::pair<const int16_t *, float>{nullptr, 0.f} : std::pair<const int16_t *, float>{&s.rows[(at + (size_t) (p - f)) * D], s.d[at + (size_t) (p - f)]}; at += (size_t) std::max(0, s.n - f); } return {nullptr, 0.f}; };
    printf("  window rows by layer:"); int miss = 0;
    for (int l = 0; l < N_LAYER; ++l) { Diff d; for (int p = std::max(0, a.n - (WIN - 1)); p < a.n; ++p) { const auto x = win(a.s, l, p), y = win(b.s, l, p); if (!x.first || !y.first) { ++miss; continue; } for (int z = 0; z < D; ++z) d.add(x.first[z] * (double) x.second, y.first[z] * (double) y.second); } printf(" %.3f", d.rel()); }
    printf("%s\n", miss ? " (some missing)" : "");
    if (a.s.pend.size() == b.s.pend.size() && (a.n & 1)) { Diff d; for (size_t i = 0; i < b.s.pend.size(); ++i) d.add(a.s.pend[i], b.s.pend[i]); printf("  half a pooled pair: %.4f\n", d.rel()); }
    const size_t nf = std::min(a.ft.size(), b.ft.size()) / DR_FEAT;
    if (nf) { // a few tokens have values that drown the others': the median token says more than the sum
        printf("  features of %zu tokens (median, worst):", nf);
        for (int k = 0; k < 3; ++k) { std::vector<double> m; for (size_t i = 0; i < nf; ++i) { Diff d; for (int z = 0; z < E; ++z) d.add(a.ft[a.ft.size() - (nf - i) * DR_FEAT + (size_t) (k * E + z)], b.ft[b.ft.size() - (nf - i) * DR_FEAT + (size_t) (k * E + z)]); m.push_back(d.rel()); } std::sort(m.begin(), m.end()); printf(" %.4f %.3f", m[nf / 2], m[nf - 1]); }
        printf("\n");
    }
    printf("  last token: top %d against %d, KLD %.5f\n", top(a.lg.data()), top(b.lg.data()), kld(b.lg.data(), a.lg.data()));
}
static State ref_run(Engine & e, const std::vector<int32_t> & t, int n, double ms) { // decode steps until n or out of time
    const double a = now_ms(); std::vector<float> ft, lg((size_t) N_VOCAB);
    while (e.n() < n && now_ms() - a < ms) { const int p = e.n(), b = std::min(MAX_STEP, n - p); e.decode(&t[(size_t) p], b); memcpy(lg.data(), e.logits(b - 1), (size_t) N_VOCAB * 4); }
    const int nf = std::min(e.n(), 64); for (int i = 0; i < nf; ++i) ft.insert(ft.end(), e.features(e.n() - nf + i), e.features(e.n() - nf + i) + DR_FEAT);
    return take(e, lg.data(), ft.data(), nf);
}

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "prompt_test MODEL MODE TOKENS N ...\n"); return 2; }
    const std::string mode = argv[2]; std::vector<int32_t> tk; { std::stringstream ss(argv[3]); std::string f; while (std::getline(ss, f, ',')) { const auto t = tokens(f.c_str()); tk.insert(tk.end(), t.begin(), t.end()); } } const int n = atoi(argv[4]); // the first of a list
    if (mode == "cuts") { // no model needed: every length up to N
        int64_t seen = 0; int least = 1 << 30, at = 0;
        for (int batch : {2048, 2047, 1500, 600, 500, 130}) for (int two : {1, 2}) for (int odd : {0, 1}) for (int m = 48; m <= n; ++m) {
            PromptOpts o; o.batch = batch; o.waves = two; const std::vector<int> c = Prompt::cuts(m, odd, o); const int k = (int) c.size() - 1, pr = two > 1 && k > 1 && m >= o.pair_from ? 2 : 1; const char * bad = nullptr;
            if (c[0] || c.back() != m) bad = "ends"; if (k % pr) bad = "a wave without its partner";
            for (int i = 0; i < k; ++i) { const int w = c[(size_t) i + 1] - c[(size_t) i]; if (w < 1) bad = "an empty wave"; if (w > batch || w > P_WAVE) bad = "a wave too long"; if (i && ((c[(size_t) i] + odd) & 1)) bad = "an odd start"; }
            if (bad) { printf("%d tokens, batch %d, waves %d, odd %d: %s\n", m, batch, two, odd, bad); return 1; }
            if (batch == 2048 && two == 2 && k > 2 && m - c[(size_t) k - 2] < least) least = m - c[(size_t) k - 2], at = m; ++seen;
        }
        printf("%lld splits right; the last pair of batches of a longer read holds at least %d tokens (at %d)\n", (long long) seen, least, at); return 0;
    }
    if (mode == "diff") { State x, y; if (argc < 7 || !load(argv[5], x) || !load(argv[6], y)) return 1; compare(x, y); return 0; }
    ModelOpts o; o.target = argv[1]; const auto env = [](const char * k, double d) { const char * v = getenv(k); return v ? atof(v) : d; };
    const int ctx = (int) env("CTX", 1 << 17);
    PromptOpts po; po.prior = getenv("PRIOR") ? getenv("PRIOR") : ""; po.replay = (int) env("REPLAY", po.replay); po.waves = (int) env("WAVES", 2); po.batch = (int) env("BATCH", MAX_BATCH); po.pair_from = (int) env("PAIR", po.pair_from); po.least = (int) env("LEAST", po.least); po.slots = (int) env("SLOTS", po.slots); po.worth = (float) env("WORTH", po.worth); po.prof = (int) env("PROF", 1);
    CardPlan cp; if (const char * g = getenv("GROUPS")) sscanf(g, "%d,%d", cp.groups, cp.groups + 1); if (const char * d = getenv("DRAFT")) o.draft = d;
    if (mode == "ref") {
        Engine e(o, ctx, env("GPU", 0) != 0 ? &cp : nullptr); State s; if (load(argv[5], s) && s.n < n) put(e, s);
        const double a = now_ms(); const int p = e.n(); State r = ref_run(e, tk, n, 1e3 * env("SECONDS", 55)); save(argv[5], r); printf("%d tokens held, %.1f tok/s, last top %d\n", r.n, (r.n - p) / (now_ms() - a) * 1e3, top(r.lg.data())); return 0;
    }
    if (mode == "layers") {
        const int p = argc > 5 ? atoi(argv[5]) : 0; po.least = 1; po.replay = 0;
        std::map<std::pair<std::string, int>, std::vector<float>> want;
        { Engine r(o, 4096, nullptr); for (int i = 0; i < p; ) { const int b = std::min(MAX_STEP, p - i); r.decode(&tk[(size_t) i], b); i += b; } r.trace = [&](const char * nm, int l, const float * v, int w, int b) { want[{nm, l}].assign(v, v + (size_t) w * (size_t) b); }; r.decode(&tk[(size_t) p], n); want[{"logits", 0}].assign(r.logits(n - 1), r.logits(n - 1) + N_VOCAB); }
        Engine e(o, 4096, &cp); Prompt pr(e, po);
        for (int i = 0; i < p; ) { const int b = std::min(MAX_STEP, p - i); e.decode(&tk[(size_t) i], b); i += b; }
        if (env("DECODE", 0)) { // the baseline: how far the card's decode is from the CPU's
            e.trace = [&](const char * nm, int l, const float * v, int w, int b) { const auto & x = want[{nm, l}]; if (x.size() != (size_t) w * (size_t) b || !strchr("lfe", nm[0])) return; Diff d; for (size_t i = 0; i < x.size(); ++i) d.add(v[i], x[i]); printf("%2d %-16s %.5f\n", l, nm, d.rel()); };
            e.decode(&tk[(size_t) p], n); printf("KLD %.6f\n", kld(want[{"logits", 0}].data(), e.logits(n - 1))); return 0;
        }
        const auto show = [&](const char * nm, int l, const std::vector<float> & v) { const auto & w = want[{nm, l}]; if (w.size() != v.size()) { printf("%s-%d: %zu values, not %zu\n", nm, l, v.size(), w.size()); return; } Diff d; for (size_t i = 0; i < v.size(); ++i) d.add(v[i], w[i]); printf("%2d %-16s %.5f (largest %.3g)\n", l, nm, d.rel(), d.mx); };
        std::vector<float> yv((size_t) n * E), Rv((size_t) n * S * E);
        pr.trace = [&](const char * what, int l, const PWaveIn & w) {
            const std::string s = what; const auto R = [&] { pg_peek(pr.gpu(), w.w, "R", Rv.data(), Rv.size() * 4); return Rv; };
            if (s == "att_in" && l > 0 && engram_slot(l) < 0) show("l_out", l - 1, R());
            if (s == "att_in" && engram_slot(l) >= 0) show("engram_out", l, R());
            if (s == "kv") { std::vector<int> q((size_t) (WIN + n) * 4 * D4); pg_peek(pr.gpu(), 0, "kk", q.data(), q.size() * 4); std::vector<float> v; for (int t = 0; t < n; ++t) for (int c = 0; c < 4; ++c) { const int * b = &q[(size_t) ((WIN + w.p0 - w.pos0 + t) * 4 + c) * D4]; for (int i = 0; i < 128; ++i) v.push_back(((const float *) b)[i / 32] * (float) ((const int8_t *) (b + 4))[i]); } show("kv_rope", l, v); }
            if (s == "attend") { pg_peek(pr.gpu(), w.w, "y", yv.data(), yv.size() * 4); show("attn_out", l, yv); }
            if (s == "ffn_in") show("hc_attn_post", l, R());
            if (s == "ffn") { std::vector<float> c(yv.size()); pg_peek(pr.gpu(), w.w, "y", yv.data(), yv.size() * 4); pg_peek(pr.gpu(), w.w, "yc", c.data(), c.size() * 4); for (int t = 0; t < n; ++t) for (int i = 0; i < E; ++i) yv[(size_t) (t * E + i)] += c[(size_t) ((i / 32 * n + t) * 32 + i % 32)]; show("ffn_out", l, yv); }
        };
        pr.read(&tk[(size_t) p], n, nullptr); show("logits", 0, std::vector<float>(pr.logits(), pr.logits() + N_VOCAB)); printf("KLD %.6f, top %d and %d\n", kld(want[{"logits", 0}].data(), pr.logits()), top(want[{"logits", 0}].data()), top(pr.logits())); return 0;
    }
    Engine e(o, ctx, &cp); size_t fr0, fr, tot; gpu_free_mem(&fr0, &tot); const double tp = now_ms(); Prompt p(e, po);
    gpu_free_mem(&fr, &tot); printf("the prompt path took %.1f s to set up and %.1f MiB of the card\n", (now_ms() - tp) / 1e3, (double) (fr0 - fr) / 1048576.0); printf("card: %zu MiB free of %zu, weight block %.0f MiB\n", fr >> 20, tot >> 20, (double) e.card()->bytes / 1048576.0);
    if (mode == "kernels") {
        PGpu * g = p.gpu(); std::mt19937 rng(1); std::normal_distribution<float> nd;
        const auto d4 = [](const int * b, int i) { b += i / 128 * D4; return (double) ((const float *) b)[i % 128 / 32] * ((const int8_t *) (b + 4))[i % 128]; };

        const PAtt a = p_att(8); const char * w = p.att_weights(8);
        // 1: attention on the last wave of a read: scores -> softmax -> values, for some queries, from exact rows and queries
        double worst = 0, sum = 0; int cnt = 0; std::vector<double> pickd;
        p.trace = [&](const char * what, int l, const PWaveIn & in) {
            if (l != 8 || in.p0 + in.n != n) return; const int P = in.p0, nk = (P + in.n) / 2; const std::string s = what;
            if (s == "pick" && nk > TOPK) { // the search against a full sort in double
                std::vector<int> qr((size_t) in.n * 10 * D4), pk((size_t) in.n * TOPK), x((size_t) in.n * 40 * D4); pg_peek(g, in.w, "qr", qr.data(), qr.size() * 4); pg_peek(g, in.w, "pk", pk.data(), pk.size() * 4); pg_peek(g, in.w, "xq", x.data(), x.size() * 4);
                std::vector<float> keys((size_t) nk * D4); pg_peek(g, 0, "keys", keys.data(), keys.size() * 4);
                for (int t : {in.n / 2, in.n - 1}) {
                    const int nv = (P + t + 1) / 2; std::vector<double> q((size_t) IDX_H * IDX_D), wt(IDX_H), sc((size_t) nv);
                    for (int i = 0; i < IDX_H * IDX_D; ++i) { double v = 0; const int * r = (const int *) (w + a.ixq + d4_row(QR) * (size_t) i); for (int j = 0; j < QR; ++j) v += d4(r, j) * d4(&qr[(size_t) t * 10 * D4], j); q[(size_t) i] = v; }
                    for (int h = 0; h < IDX_H; ++h) { const Rope rp = rope_at(P + t, true); double v = 0; for (int i = 0; i < 32; ++i) { double & u = q[(size_t) (h * IDX_D + 64 + 2 * i)], & z = q[(size_t) (h * IDX_D + 65 + 2 * i)]; const double c = rp.c[i], b = rp.s[i], uu = u * c - z * b, zz = u * b + z * c; u = uu; z = zz; } const int * r = (const int *) (w + a.kv + d4_row(E) * (size_t) (a.nk - IDX_H + h)); for (int j = 0; j < E; ++j) v += d4(r, j) * d4(&x[(size_t) t * 40 * D4], j); wt[(size_t) h] = v / 64; }
                    for (int b = 0; b < nv; ++b) { double v = 0; for (int h = 0; h < IDX_H; ++h) { double z = 0; for (int i = 0; i < IDX_D; ++i) z += d4((const int *) &keys[(size_t) b * D4], i) * q[(size_t) (h * IDX_D + i)]; v += wt[(size_t) h] * std::max(0.0, z); } sc[(size_t) b] = v; }
                    std::vector<double> o = sc; std::nth_element(o.begin(), o.begin() + TOPK - 1, o.end(), std::greater<double>()); const double th = o[TOPK - 1]; double miss = 0, spread = *std::max_element(sc.begin(), sc.end()) - *std::min_element(sc.begin(), sc.end()); std::vector<char> seen((size_t) nv); int dup = 0, out = 0;
                    for (int i = 0; i < TOPK; ++i) { const int b = pk[(size_t) (t * TOPK + i)]; if (b < 0 || b >= nv) { ++out; continue; } dup += seen[(size_t) b]; seen[(size_t) b] = 1; miss = std::max(miss, th - sc[(size_t) b]); }
                    printf("search, query %d over %d keys: %d out of range, %d twice, the worst pick is %.2g of the scores' spread under the exact 512th\n", P + t, nv, out, dup, miss / spread);
                }
            }
            if (s != "attend") return;
            const int q0 = (in.n - 1) / P_CH * P_CH, m = in.n - q0; std::vector<int> qr((size_t) in.n * 10 * D4); std::vector<uint32_t> dl((size_t) m * P_CAP); std::vector<float> O((size_t) m * N_HEAD * D); pg_peek(g, in.w, "qr", qr.data(), qr.size() * 4); pg_peek(g, 0, "dl", dl.data(), dl.size() * 4); pg_peek(g, 0, "qf", O.data(), O.size() * 4);
            std::vector<int16_t> kr((size_t) (P_KWIN + nk) * 0 + 1); (void) kr; std::vector<int> K((size_t) (P_KWIN + nk) * 4 * D4); pg_peek(g, 0, "kk", K.data(), K.size() * 4); const float * sink = (const float *) (w + a.sink);
            for (int t : {0, m / 2, m - 1}) for (int h : {0, 17, 63}) {
                std::vector<double> q(D), y(D), e(P_CAP, -1e300); const Rope rp = rope_at(P + q0 + t, true);
                for (int i = 0; i < D; ++i) { const int * r = (const int *) (w + a.qb + d4_row(QR) * (size_t) (h * D + i)); double v = 0; for (int j = 0; j < QR; ++j) v += d4(r, j) * d4(&qr[(size_t) (q0 + t) * 10 * D4], j); q[(size_t) i] = v / std::sqrt((double) D); }
                for (int i = 0; i < 32; ++i) { double & u = q[(size_t) (448 + 2 * i)], & z = q[(size_t) (449 + 2 * i)]; const double c = rp.c[i], b = rp.s[i], uu = u * c - z * b, zz = u * b + z * c; u = uu; z = zz; }
                double mx = sink[h]; for (int i = 0; i < P_CAP; ++i) if (const uint32_t r = dl[(size_t) (t * P_CAP + i)]; r != ~0u) { double v = 0; for (int j = 0; j < D; ++j) v += d4(&K[(size_t) r * 4 * D4], j) * q[(size_t) j]; e[(size_t) i] = v; mx = std::max(mx, v); }
                double z = std::exp(sink[h] - mx); for (double & v : e) { v = v < -1e299 ? 0 : std::exp(v - mx); z += v; }
                for (int i = 0; i < P_CAP; ++i) if (e[(size_t) i] > 0) for (int j = 0; j < D; ++j) y[(size_t) j] += e[(size_t) i] / z * d4(&K[(size_t) dl[(size_t) (t * P_CAP + i)] * 4 * D4], j);
                Diff d; for (int j = 0; j < D; ++j) d.add(O[((size_t) t * N_HEAD + (size_t) h) * D + (size_t) j], y[(size_t) j]); worst = std::max(worst, d.rel()); sum += d.rel(); ++cnt;
            }
            printf("attention of layer 8, wave at %d: mean error %.4f, worst %.4f over %d (query, head)\n", P, sum / cnt, worst, cnt);
        };
        p.read(tk.data(), n, nullptr); p.trace = nullptr;
        // 2: products on real weights; the workspace of that read is laid out again by a short one, whose end leaves the block to us
        PgConf c{}; c.waves = 1; c.n = 512; c.rows = c.keys = 1024; c.slots = 8; std::vector<float> dims((size_t) N_LAYER * D, 1.f); c.dims = dims.data(); pg_begin(g, c);
        std::vector<float> xf((size_t) 512 * E); for (float & v : xf) v = nd(rng) * std::exp(nd(rng));
        const auto acts = [&](int k, int m) { std::vector<int> x((size_t) m * (size_t) k / 128 * D4); for (int t = 0; t < m; ++t) for (int b = 0; b < k / 32; ++b) { const float * v = &xf[(size_t) t * E + (size_t) b * 32]; float mxx = 0; for (int i = 0; i < 32; ++i) mxx = std::max(mxx, std::fabs(v[i])); int * o = &x[((size_t) t * (size_t) k / 128 + (size_t) b / 4) * D4]; ((float *) o)[b % 4] = mxx / 127; for (int i = 0; i < 32; ++i) ((int8_t *) (o + 4))[b % 4 * 32 + i] = (int8_t) std::lrint(v[i] / (mxx / 127)); } return x; };
        const Gguf & f = e.model().file();
        for (int m : {1, 31, 64, 90, 128, 300}) for (int kind = 0; kind < 3; ++kind) { // q_b as sent; an expert's up and down as packed
            const int k = kind == 0 ? QR : kind == 1 ? E : FF, rows = kind == 0 ? 512 : kind == 1 ? FF : E; const std::vector<int> x = acts(k, m); std::vector<char> wt; int ex = 3;
            if (kind == 0) { wt.assign(w + a.qb, w + a.qb + d4_row(QR) * 512); }
            else { const char * t = kind == 1 ? e.model().l[8].up : e.model().l[8].down; while (!fp4_rows(t, k, rows, ex, 0).packed || !fp4_rows(t, k, rows, ex, 1).packed || !fp4_rows(t, k, rows, ex, 2).packed || !fp4_rows(t, k, rows, ex, 3).packed) ++ex; for (int q = 0; q < 4; ++q) { const Fp4Rows r = fp4_rows(t, k, rows, ex, q); wt.insert(wt.end(), r.p, r.p + r.stride * (size_t) (rows / 4)); } }
            pg_poke(g, 0, "ring", wt.data(), wt.size()); pg_poke(g, 0, "xq", x.data(), x.size() * 4); pg_test_mul(g, kind != 0, rows, k, m); std::vector<float> o((size_t) m * (size_t) rows); pg_peek(g, 0, "fo", o.data(), o.size() * 4);
            Diff d, q6; static const float val[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}; const Tensor & qt = f.get("blk.8.attn_q_b.weight");
            for (int t = 0; t < m; t += std::max(1, m / 7)) for (int r = 0; r < rows; r += 37) {
                double v = 0, u = 0; alignas(32) float row[QR + 256];
                if (kind == 0) { const uint8_t * b = (const uint8_t *) qt.data + (size_t) r * (QR / 256 * 210); for (int z = 0; z < QR / 256; ++z, b += 210) { uint16_t hh; memcpy(&hh, b + 208, 2); for (int i = 0; i < 256; ++i) { const int hf = i >> 7, kk = i & 127, cc = kk >> 5, zz = kk & 31, lo = cc < 2 ? b[64 * hf + 32 * cc + zz] & 15 : b[64 * hf + 32 * (cc - 2) + zz] >> 4; row[z * 256 + i] = f16_to_f32(hh) * (float) ((int8_t) b[192 + i / 16]) * (float) ((lo | ((b[128 + 32 * hf + zz] >> (2 * cc)) & 3) << 4) - 32); } } }
                for (int i = 0; i < k; ++i) {
                    const double y = d4(&x[(size_t) t * (size_t) k / 128 * D4], i); double ww;
                    if (kind == 0) { ww = d4((const int *) (wt.data() + d4_row(k) * (size_t) r), i); u += row[i] * y; }
                    else { const uint8_t * b = (const uint8_t *) wt.data() + fp4p_row(k) * (size_t) r; const int code = b[4 + i / 128] >> (2 * (i / 32 % 4)) & 3; const uint8_t nb = b[fp4p_head(k) + (size_t) (i / 32 * 16 + i % 16)]; ww = 0.5 * val[i % 32 < 16 ? nb & 15 : nb >> 4] * std::ldexp(1.0, b[code] - 127); }
                    v += ww * y;
                }
                d.add(o[(size_t) t * (size_t) rows + (size_t) r], v); if (kind == 0) q6.add(o[(size_t) t * (size_t) rows + (size_t) r], u);
            }
            printf("%-12s %3d tokens: error %.2g", kind == 0 ? "q_b" : kind == 1 ? "expert up" : "expert down", m, d.rel()); if (kind == 0) printf(", against the file's Q6_K weights %.4f", q6.rel()); printf("\n");
        }
        pg_end(g); pg_ready(g); return 0;
    }
    if (mode == "needle") {
        const auto t = Tokenizer::load(argv[1]); const auto add = [&](std::vector<int32_t> & v, const std::string & x) { const auto y = t->encode(x, true); v.insert(v.end(), y.begin(), y.end()); };
        const char * who[3] = {"red", "green", "blue"}; const int code[3] = {48213, 90677, 15842}; const double at[3] = {0.03, 0.41, 0.77};
        std::vector<int32_t> v{t->bos()}; add(v, "<｜User｜>Read this text.\n\n"); size_t from = 0;
        for (int i = 0; i < 3; ++i) { const size_t to = (size_t) (at[i] * n); v.insert(v.end(), tk.begin() + (long) from, tk.begin() + (long) to); from = to; add(v, std::string("\n\nNote: the code of the ") + who[i] + " door is " + std::to_string(code[i]) + ".\n\n"); }
        v.insert(v.end(), tk.begin() + (long) from, tk.begin() + n); add(v, "\n\nWhat are the codes of the red, the green and the blue door? Answer with the three codes only.<｜Assistant｜></think>");
        State s; if (argc > 5 && load(argv[5], s) && s.n <= (int) v.size() && std::equal(s.tok.begin(), s.tok.end(), v.begin())) put(e, s);
        const double a = now_ms(), most = 1e3 * env("SECONDS", 45); const int step = (int) env("STEP", 8192);
        while (e.n() < (int) v.size() && now_ms() - a < most) { const int q = e.n(), m = (int) v.size() - q < step * 3 / 2 ? (int) v.size() - q : step; const double b = now_ms(); p.read(&v[(size_t) q], m, nullptr); printf("%6d tokens at %6d: %.1f tok/s\n", m, q, m / (now_ms() - b) * 1e3); }
        if (e.n() < (int) v.size()) { std::vector<float> ft((size_t) 256 * DR_FEAT); const int nf = p.features(ft.data(), 256); State o2 = take(e, p.logits(), ft.data(), nf); save(argv[5], o2); printf("%d of %zu held\n", e.n(), v.size()); return 0; }
        std::vector<int32_t> out; int x = top(p.logits()); const double b = now_ms(); for (int i = 0; i < 40 && !t->is_eog(x); ++i) { out.push_back(x); e.decode(&x, 1); x = top(e.logits(0)); }
        printf("%d tokens; answer (%.1f tok/s): %s\nwanted: 48213, 90677, 15842\n", e.n(), (double) out.size() / (now_ms() - b) * 1e3, t->decode(out, true).c_str()); return 0;
    }
    if (mode == "cmp") {
        std::vector<int> part; if (argc > 6) { std::stringstream ss(argv[6]); std::string x; while (std::getline(ss, x, ',')) part.push_back(atoi(x.c_str())); } int first = 0; State r; if (!load(argv[5], r) || r.n != n) { printf("no reference for %d tokens\n", n); return 1; }
        for (int x : part) { p.read(&tk[(size_t) first], x, nullptr); first += x; }
        p.read(&tk[(size_t) first], n - first, nullptr);
        std::vector<float> ft((size_t) 256 * DR_FEAT); const int nf = p.features(ft.data(), 256); const State s = take(e, p.logits(), ft.data(), nf);
        printf("%d tokens (%d first), the nodes' copies %s\n", n, first, nodes_agree(e, n) ? "agree" : "DIFFER"); if (getenv("SAVE")) { State c = s; save(getenv("SAVE"), c); } compare(s, r);
        double a = 0; int c = 0; for (int i = n; i + 9 <= (int) tk.size() && c < 64; i += 8) { e.decode(&tk[(size_t) i], 8); for (int b = 0; b < 8; ++b, ++c) a += nll(e.logits(b), tk[(size_t) (i + b + 1)]); } printf("  decode going on: nll %.4f over %d tokens\n", a / c, c); return 0;
    }
    if (mode == "leave") {
        std::vector<float> ft((size_t) 256 * DR_FEAT); int polls = 0; p.read(tk.data(), n, nullptr, [&] { ++polls; return true; }); const State whole = take(e, p.logits(), ft.data(), p.features(ft.data(), 256)); printf("%d tokens, asked %d times\n", n, polls);
        std::vector<double> parts; { std::stringstream ss(getenv("PARTS") ? getenv("PARTS") : "0.02,0.3,0.55"); std::string x; while (std::getline(ss, x, ',')) parts.push_back(atof(x.c_str())); } const double t0 = now_ms();
        for (double part : parts) { // where to leave: with 0.02,0.3,0.55,0.7,0.97 every pair and the decoder layers get their turn
            printf("[%.1f s]\n", (now_ms() - t0) / 1e3);
            Snap z; e.restore(z); p.read(tk.data(), 300, nullptr); Snap s = e.snapshot(); const int from = s.n; int left = std::max(1, (int) (part * polls)); double t = 0;
            const bool ok = p.read(&tk[(size_t) from], n - from, [&](int done) { if (from + done < n) s = e.snapshot(); return true; }, [&] { if (--left > 0) return true; t = now_ms(); return false; }); const double gone = now_ms() - t;
            printf("left after %.0f%% of the polls: read says %s, broken %d, back in %.0f ms, %d tokens; on from the snapshot at %d\n", part * 100, ok ? "done" : "no", (int) p.broken(), gone, e.n(), s.n);
            e.restore(s); std::vector<float> lg((size_t) N_VOCAB); int at = s.n; if (part < 0.5) { e.decode(&tk[(size_t) at], 8); at += 8; } // a decode step first, or straight into the next read
            printf("[%.1f s] restored\n", (now_ms() - t0) / 1e3); p.read(&tk[(size_t) at], n - at, nullptr); compare(take(e, p.logits(), ft.data(), p.features(ft.data(), 256)), whole);
        }
        return 0;
    }
    if (mode == "again") { // both splits of `uneven`, twice each: what differs between them, and what between two runs of the same
        const int before = atoi(argv[5]), N = before + n; std::vector<std::vector<float>> lg; std::vector<std::vector<double>> u;
        const int only = getenv("ONLY") ? atoi(getenv("ONLY")) : -1; // 0 or 1: that split, once; four long reads take longer than a turn of the lock
        for (int i = std::max(0, only); i < (only < 0 ? 4 : only + 1); ++i) {
            Snap z; e.restore(z); p.opts().batch = i & 1 ? 1800 : MAX_BATCH; if (i & 1) p.read(tk.data(), N, nullptr); else { p.read(tk.data(), before, nullptr); p.read(&tk[(size_t) before], n, nullptr); }
            lg.emplace_back(p.logits(), p.logits() + N_VOCAB); u.push_back({nll(lg.back().data(), tk[(size_t) N])});
            for (int j = 0; j < 16; j += 8) { e.decode(&tk[(size_t) (N + j)], 8); for (int b = 0; b < 8; ++b) u.back().push_back(nll(e.logits(b), tk[(size_t) (N + j + b + 1)])); }
            printf("%s:", i & 1 ? "one read " : "two reads"); for (double v : u.back()) printf(" %.2f", v); const int t = top(lg.back().data()); printf(" | top %d, p %.3f\n", t, std::exp(-nll(lg.back().data(), t))); if (!nodes_agree(e, N)) printf("the nodes' copies DIFFER\n");
        }
        if (only >= 0) return 0;
        for (auto [a, b] : {std::pair(0, 2), {1, 3}, {0, 1}, {2, 3}, {0, 3}, {2, 1}}) { double d = 0; for (size_t i = 0; i < 17; ++i) d += std::abs(u[(size_t) a][i] - u[(size_t) b][i]); printf("%s: KLD %.5f, mean |d nll| %.4f\n", (a ^ b) & 1 ? "splits differ" : "same split   ", kld(lg[(size_t) b].data(), lg[(size_t) a].data()), d / 17); }
        return 0;
    }
    if (mode == "uneven") {
        std::stringstream ss(argv[4]); std::string x; std::vector<float> ft((size_t) 256 * DR_FEAT);
        while (std::getline(ss, x, ',')) for (int before : {333, 778}) { // an odd start, an even one; against one read of the same tokens, which is cut elsewhere
            const int m = atoi(x.c_str()), N = before + m; if (getenv("START") && atoi(getenv("START")) != before) continue;
            Snap z; const auto run = [&](std::vector<int> parts, int batch) { e.restore(z); p.opts().batch = batch; int at = 0; for (int q : parts) { p.read(&tk[(size_t) at], q, nullptr); at += q; } p.opts().batch = MAX_BATCH; return std::vector<float>(p.logits(), p.logits() + N_VOCAB); };
            const std::vector<float> a = run({before, m}, MAX_BATCH); const bool same = nodes_agree(e, N); double u = nll(a.data(), tk[(size_t) N]); for (int i = 0; i < 16; i += 8) { e.decode(&tk[(size_t) (N + i)], 8); for (int b = 0; b < 8; ++b) u += nll(e.logits(b), tk[(size_t) (N + i + b + 1)]); }
            const std::vector<float> b = run({N}, 1800); double v = nll(b.data(), tk[(size_t) N]); for (int i = 0; i < 16; i += 8) { e.decode(&tk[(size_t) (N + i)], 8); for (int q = 0; q < 8; ++q) v += nll(e.logits(q), tk[(size_t) (N + i + q + 1)]); }
            std::string c; for (int q : Prompt::cuts(m, before & 1, p.opts())) c += " " + std::to_string(q); printf("%5d tokens after %d, cut at%s: against one read KLD %.5f, top %d and %d, nll of the next 17: %.3f and %.3f, copies %s\n", m, before, c.c_str(), kld(b.data(), a.data()), top(a.data()), top(b.data()), u / 17, v / 17, same ? "agree" : "DIFFER");
        }
        return 0;
    }
    if (mode == "edge") {
        std::stringstream ss(argv[4]); std::string x;
        while (std::getline(ss, x, ',')) for (int before : {0, 777}) for (int back : {1, 32}) { // on its own, and after 777 tokens
            const int m = atoi(x.c_str()), N = before + m; Snap z; e.restore(z); if (before) p.read(tk.data(), before, nullptr); p.read(&tk[(size_t) before], m, nullptr);
            const std::vector<float> lg(p.logits(), p.logits() + N_VOCAB); if (!e.can_truncate(N - back)) { printf("%d after %d: cannot go back %d\n", m, before, back); continue; }
            std::vector<float> f(e.features(N - 1), e.features(N - 1) + DR_FEAT); e.draft_reset(e.n()); Snap s; e.snapshot_at(N - back, s); e.restore(s); int b = 0; for (int i = N - back; i < N; i += b) { b = std::min(MAX_STEP, N - i); e.decode(&tk[(size_t) i], b); }
            Diff d; for (int i = 0; i < DR_FEAT; ++i) d.add(e.features(N - 1)[i], f[(size_t) i]);
            printf("%5d tokens after %3d, back %2d and decoded again: KLD %.6f, top %d and %d, the last token's features %.4f apart\n", m, before, back, kld(lg.data(), e.logits(b - 1)), top(lg.data()), top(e.logits(b - 1)), d.rel());
        }
        return 0;
    }
    if (mode == "deep") {
        const int at = atoi(argv[6]); State s; if (!load(argv[5], s)) return 1; const int have = s.n;
        while (s.n < at) { const int k = std::min(have, at - s.n) & ~1; if (!k) break; for (int i = 0; i < 4; ++i) { const size_t q = (size_t) Conv::rows(i, k); const auto rep = [](auto & v, size_t c) { v.reserve(v.size() + c); for (size_t j = 0; j < c; ++j) v.push_back(v[j]); }; rep(s.row[i], q * D); rep(s.key[i], q * IDX_D); rep(s.rd[i], q); rep(s.kd[i], q); } for (int j = 0; j < k; ++j) s.tok.push_back(s.tok[(size_t) j]); s.n += k; }
        s.s.n = s.n; s.s.enc_lo += s.n - have; s.s.dec_lo += s.n - have; s.s.dr_lo = s.n; put(e, s); printf("%d tokens held (%d of them real)\n", e.n(), have);
        const double a = now_ms(); p.read(tk.data() + 5000, n, nullptr); const double b = now_ms(); e.decode(&tk[(size_t) (5000 + n)], 8); gpu_free_mem(&fr, &tot);
        printf("%d tokens at %d: %.1f tok/s, then a step of 8 in %.0f ms; %zu MiB of the card free\n", n, s.n, n / (b - a) * 1e3, now_ms() - b, fr >> 20); return 0;
    }
    if (mode == "cancel") {
        std::vector<float> ft((size_t) 256 * DR_FEAT); int calls = 0; p.read(tk.data(), n, nullptr); const State whole = take(e, p.logits(), ft.data(), p.features(ft.data(), 256));
        Snap z; e.restore(z); const bool all = p.read(tk.data(), n, [&](int) { return ++calls > 1; }); const int held = e.n(); printf("stopped: read says %s, %d of %d tokens held, its last top token %d\n", all ? "all read" : "cancelled", held, n, top(p.logits()));
        double a = 0; int c = 0; { const Snap at = e.snapshot(); for (int i = held; c < 32; i += 8) { e.decode(&tk[(size_t) i], 8); for (int b = 0; b < 8; ++b, ++c) a += nll(e.logits(b), tk[(size_t) (i + b + 1)]); } printf("decode from there: nll %.4f over %d tokens\n", a / c, c); e.truncate(held); (void) at; }
        p.read(&tk[(size_t) held], n - held, nullptr); compare(take(e, p.logits(), ft.data(), p.features(ft.data(), 256)), whole);
        Snap mid; e.restore(z); int bad = 0; p.read(tk.data(), n, [&](int done) { bad += e.n() != done; if (done < n && !mid.n) mid = e.snapshot(); return true; });
        printf("snapshot inside a read at %d (the engine's length was %s): going on from it\n", mid.n, bad ? "WRONG" : "right"); e.restore(mid);
        p.read(&tk[(size_t) mid.n], n - mid.n, nullptr); compare(take(e, p.logits(), ft.data(), p.features(ft.data(), 256)), whole); return 0;
    }
    if (mode == "rewind") {
        int P, G, M; if (sscanf(argv[4], "%d,%d,%d", &P, &G, &M) != 3 || P + G + M + 8 > (int) tk.size()) return 2;
        const int32_t * more = &tk[(size_t) (P + G)]; std::vector<float> a((size_t) 8 * N_VOCAB);
        for (int with = 1; with >= 0; --with) {
            Snap z; e.restore(z); p.read(tk.data(), with ? P : P - 1, nullptr);
            if (with) { for (int i = 0; i < G; i += 8) e.decode(&tk[(size_t) (P + i)], std::min(8, G - i)); if (!e.truncate(P - 1)) { printf("cannot go back\n"); return 1; } }
            p.read(more, M, nullptr); e.decode(more + M, 8);
            if (with) { memcpy(a.data(), e.logits(0), a.size() * 4); continue; }
            double k = 0, w = 0; int same = 0; for (int i = 0; i < 8; ++i) { const float * x = &a[(size_t) i * N_VOCAB]; const double d = kld(e.logits(i), x); k += d / 8; w = std::max(w, d); same += top(e.logits(i)) == top(x); }
            printf("rewind %d,%d,%d: KLD mean %.5f, worst %.5f, same first token %d of 8\n", P, G, M, k, w, same);
        }
        return 0;
    }
    if (mode == "far") {
        const int D = argc > 5 ? atoi(argv[5]) : 256; if (n + D + 9 > (int) tk.size()) return 2;
        Snap z; e.restore(z); p.read(tk.data(), n, nullptr); const Snap at = e.snapshot(); const int keys = e.card()->plan.key_tokens;
        std::vector<float> a((size_t) 8 * N_VOCAB); double x = nll(p.logits(), tk[(size_t) n]);
        for (int cpu = 1; cpu >= 0; --cpu) {
            e.restore(at); e.card()->plan.key_tokens = cpu ? 0 : keys; e.decode(&tk[(size_t) n], 8);
            if (cpu) { memcpy(a.data(), e.logits(0), a.size() * 4); continue; }
            double k = 0; int same = 0; for (int i = 0; i < 8; ++i) { k += kld(&a[(size_t) i * N_VOCAB], e.logits(i)) / 8; same += top(e.logits(i)) == top(&a[(size_t) i * N_VOCAB]); }
            printf("far %d: the card's search against the CPU's: KLD %.5f, same first token %d of 8\n", n, k, same);
        }
        for (int i = 0; i < D; i += 8) { if (i) e.decode(&tk[(size_t) (n + i)], 8); for (int q = 0; q < 8; ++q) x += nll(e.logits(q), tk[(size_t) (n + i + q + 1)]); }
        printf("far %d: nll of the next %d: %.4f\n", n, D + 1, x / (D + 1));
        return 0;
    }
    if (mode == "speed") {
        std::stringstream ss(argv[4]); std::string s; const int at = argc > 5 ? atoi(argv[5]) : 0;
        while (std::getline(ss, s, ',')) {
            const int m = atoi(s.c_str()); if (at + m + 34 > (int) tk.size()) break;
            Snap z; e.restore(z); if (at) p.read(tk.data(), at, nullptr);
            const double a = now_ms(); p.read(&tk[(size_t) at], m, nullptr); const double b = now_ms(); double x = nll(p.logits(), tk[(size_t) (at + m)]); e.decode(&tk[(size_t) (at + m)], 1); const double d = now_ms();
            for (int i = 0; i < 32; i += 8) { e.decode(&tk[(size_t) (at + m + 1 + i)], 8); if (at + m + 1 + i + 8 < (int) tk.size()) for (int q = 0; q < 8; ++q) x += nll(e.logits(q), tk[(size_t) (at + m + 2 + i + q)]); }
            printf("%6d tokens at %d: %7.2f s, %6.1f tok/s, first decode step %.0f ms, nll of the next 33: %.3f\n", m, at, (b - a) / 1e3, m / (b - a) * 1e3, d - b, x / 33);
        }
        return 0;
    }
    return 2;
}
