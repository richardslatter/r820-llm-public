// Sampler checks: every sampler against a plain sort-everything version in double, the noise argmax against the definition,
// the draw against the distribution, and the time per token on the full vocabulary.
//   server_sampler [part]    part: noise chain repeat state speed (default: all)
#include "../src/noise.h"
#include "../src/sampler.h"
#include "server_stub.h"
#include <chrono>
#include <cstdio>
#include <functional>
#include <map>
#include <random>

using namespace rx;

static int fails = 0, checks = 0;
#define CHECK(c, ...) do { ++checks; if (!(c)) { if (++fails < 20) { printf("FAIL %s:%d ", __FILE__, __LINE__); printf(__VA_ARGS__); puts(""); } } } while (0)

struct T { int id; double l; };
using Set = std::vector<T>;
static void sort(Set & s) { std::sort(s.begin(), s.end(), [](const T & a, const T & b) { return a.l > b.l || (a.l == b.l && a.id < b.id); }); }
static std::vector<double> probs(const Set & s) {
    double m = -INFINITY, sum = 0; std::vector<double> p;
    for (auto & t : s) m = std::max(m, t.l);
    for (auto & t : s) p.push_back(std::exp(t.l - m)), sum += p.back();
    for (auto & x : p) x /= sum;
    return p;
}

// one sampler, the slow way; eps moves the limit a little to decide whether a difference is only rounding at the edge
static void ref_step(Set & s, const std::string & w, const Sampling & o, double xtc_u, double eps) {
    const size_t keep = (size_t) std::max(1, o.min_keep);
    sort(s);
    if (w == "top_k" && o.top_k > 0) { if (s.size() > std::max((size_t) o.top_k, keep)) s.resize(std::max((size_t) o.top_k, keep)); }
    else if (w == "top_p" && o.top_p < 1) { const auto p = probs(s); double c = 0; for (size_t i = 0; i < s.size(); ++i) { c += p[i]; if (c >= (double) o.top_p + eps && i + 1 >= keep) { s.resize(i + 1); break; } } }
    else if (w == "min_p" && o.min_p > 0) { const double lim = s[0].l + std::log((double) o.min_p) + eps; size_t i = 1; while (i < s.size() && (s[i].l >= lim || i < keep)) ++i; s.resize(i); }
    else if (w == "tfs_z" && o.tfs_z < 1 && s.size() > 2) {
        const auto p = probs(s); std::vector<double> d; double sum = 0, c = 0;
        for (size_t i = 0; i + 2 < p.size(); ++i) d.push_back(std::fabs((p[i] - p[i + 1]) - (p[i + 1] - p[i + 2]))), sum += d.back();
        for (size_t i = 0; i < d.size(); ++i) { c += sum > 1e-6 ? d[i] / sum : 1.0 / (double) d.size(); if (c > (double) o.tfs_z + eps && i >= keep) { s.resize(i); break; } }
    } else if (w == "typical_p" && o.typical_p < 1) {
        const auto p = probs(s); double h = 0, c = 0; std::vector<std::pair<double, size_t>> k;
        for (const double x : p) if (x > 0) h -= x * std::log(x);
        for (size_t i = 0; i < p.size(); ++i) k.emplace_back(std::fabs(-std::log(p[i]) - h), i);
        std::sort(k.begin(), k.end()); Set out;
        for (size_t i = 0; i < k.size(); ++i) { out.push_back(s[k[i].second]); c += p[k[i].second]; if (c > (double) o.typical_p + eps && i + 1 >= keep) break; }
        s = out;
    } else if (w == "xtc" && o.xtc_prob > 0 && o.xtc_threshold <= 0.5f && s.size() >= 2 && xtc_u <= o.xtc_prob) {
        const auto p = probs(s); size_t last = 0;
        for (size_t i = 0; i < p.size() && p[i] >= (double) o.xtc_threshold + eps * 0.1; ++i) last = i;
        if (last > 0 && s.size() - last >= keep) s.erase(s.begin(), s.begin() + (long) last);
    } else if (w == "top_n_sigma" && o.top_n_sigma > 0 && s.size() >= 4) {
        double a = 0, b = 0, k = 0; for (auto & t : s) if (t.l > -INFINITY) a += t.l, ++k; a /= k; for (auto & t : s) if (t.l > -INFINITY) b += (t.l - a) * (t.l - a);
        const double lim = s[0].l - o.top_n_sigma * std::sqrt(b / k) + eps;
        while (s.size() > 1 && s.back().l < lim) s.pop_back();
    } else if (w == "temperature") {
        double t = o.temp;
        if (o.dynatemp_range > 0) {
            if (s.size() <= 1) return;
            const auto p = probs(s); double h = 0; for (const double x : p) if (x > 0) h -= x * std::log(x);
            const double lo = std::max(0.0, (double) o.temp - o.dynatemp_range), hi = std::max(0.0, (double) o.temp + o.dynatemp_range);
            t = lo + (hi - lo) * std::pow(h / std::log((double) s.size()), (double) o.dynatemp_exp);
        }
        for (auto & x : s) x.l /= t;
    }
}

static const std::vector<std::string> kOrder = {"dry", "top_k", "tfs_z", "typical_p", "top_p", "min_p", "xtc", "top_n_sigma", "temperature"};

static Set ref_chain(Set s, const Sampling & o, double u, double eps) {
    for (auto & w : o.order.empty() ? kOrder : o.order) ref_step(s, w, o, u, eps);
    sort(s);
    while (s.back().l == -INFINITY) s.pop_back();
    return s;
}
static int ref_draw(const Set & s, uint64_t key) {
    int best = -1; double v = -INFINITY;
    for (auto & t : s) if (const double x = t.l + noise_gumbel(noise_bits(key, t.id)); best < 0 || x > v) { v = x; best = t.id; }
    return best;
}
static bool same(const Set & s, const TokenOut & o) { // sets, order and probabilities
    if (s.size() != o.top.size()) return false;
    const auto p = probs(s); std::map<int, double> m;
    for (size_t i = 0; i < s.size(); ++i) m[s[i].id] = p[i];
    for (auto & [id, q] : o.top) if (!m.count(id) || std::fabs(m[id] - q) > 1e-5 * std::max(1.0, 100 * m[id])) return false;
    return true;
}

static std::mt19937_64 rng(1);
static double uni(double a, double b) { return std::uniform_real_distribution<double>(a, b)(rng); }
static std::vector<float> logits(int n, int kind) {
    std::vector<float> l((size_t) n); std::normal_distribution<float> g(0, kind == 1 ? 0.5f : 2.5f);
    for (auto & x : l) x = g(rng) + (kind == 3 ? -20.0f : 5.0f);
    if (kind == 0) for (int i = 0; i < 12; ++i) l[rng() % (size_t) n] = (float) uni(12, 22);
    if (kind == 2) for (auto & x : l) x = std::round(x); // many ties
    if (kind == 3) for (int i = 0; i < n / 4; ++i) l[rng() % (size_t) n] = -INFINITY;
    return l;
}

static void test_noise() {
    for (int it = 0; it < 4000; ++it) {
        const int n = it < 3900 ? 1 + (int) (rng() % 300) : 129280, id0 = it % 3 ? (int) (rng() % 100000) : 0;
        auto l = logits(n, it % 4);
        if (it % 50 == 7) std::fill(l.begin(), l.end(), -INFINITY);
        const float inv = (float) (it % 5 ? 1 / uni(0.05, 3) : 1); const uint64_t key = noise_key(rng(), (uint64_t) it);
        int bj = 0; for (int j = 1; j < n; ++j) if (l[(size_t) j] > l[(size_t) bj]) bj = j;
        const int top = bj; double bv = (double) l[(size_t) bj] * inv + noise_gumbel(noise_bits(key, id0 + bj));
        for (int j = 0; j < n; ++j) if (const double v = (double) l[(size_t) j] * inv + noise_gumbel(noise_bits(key, id0 + j)); j != top && v > bv) { bv = v; bj = j; }
        double v; const int j = noise_argmax(key, l.data(), n, id0, inv, &v);
        CHECK(j == bj && (v == bv || (std::isinf(v) && std::isinf(bv))), "argmax %d vs %d, %.17g vs %.17g", j, bj, v, bv);
    }
}

static void test_chain() {
    int edge = 0;
    for (int it = 0; it < 6000; ++it) {
        const int n = it % 100 == 0 ? 129280 : it % 3 ? 300 + (int) (rng() % 700) : 300;
        static std::map<int, std::unique_ptr<StubTok>> toks;
        auto & tok = toks[n > 1000 ? n : 1000]; if (!tok) tok = std::make_unique<StubTok>(n > 1000 ? n : 1000);
        Sampling o; o.temp = (float) uni(0.2, 2); o.n_probs = n; o.post_sampling_probs = true;
        const auto on = [&](int bit) { return it % 11 == bit || (it % 11 == 10 && rng() % 3 == 0); };
        if (on(0)) o.top_k = 1 + (int) (rng() % 60);
        if (on(1)) o.top_p = (float) uni(0.05, 0.999);
        if (on(2)) o.min_p = (float) uni(0.001, 0.5);
        if (on(3)) o.tfs_z = (float) uni(0.3, 0.99);
        if (on(4)) o.typical_p = (float) uni(0.1, 0.99);
        if (on(5)) { o.xtc_prob = rng() % 2 ? 1.0f : 0.5f; o.xtc_threshold = (float) uni(0.01, 0.3); }
        if (on(6)) o.top_n_sigma = (float) uni(0.5, 4);
        if (on(7)) { o.dynatemp_range = (float) uni(0.05, 1.5); o.dynatemp_exp = (float) uni(0.5, 2); }
        if (on(8)) { o.top_k = 40; o.top_p = 0.95f; o.min_p = 0.05f; }
        if (rng() % 4 == 0) o.min_keep = (int) (rng() % 12);
        if (rng() % 4 == 0) { o.order = kOrder; std::shuffle(o.order.begin(), o.order.end(), rng); }
        const auto l0 = logits(n, it % 4); auto l = l0;
        const uint64_t seed = rng(); const uint64_t key = noise_key(seed, 0);
        const double u = noise_uniform(noise_bits(key, 1ll << 32));
        auto s = Sampler::make(*tok, o, seed, 4096);
        AllowSet con; const bool constrained = it % 7 == 3;
        for (int i = 0; i < n; ++i) if (rng() % 3 == 0) con.ok.insert(i);
        const TokenOut got = s->sample(l.data(), n, constrained ? &con : nullptr);
        Set all; for (int i = 0; i < n; ++i) all.push_back({i, l0[(size_t) i]}); // masked tokens too: they count in the largest possible entropy
        bool ok = false;
        for (const double eps : {0.0, 2e-5, -2e-5}) {
            Set r = ref_chain(all, o, u, eps); int id = ref_draw(r, key), masks = 0;
            if (constrained && !con.ok.count(id)) { Set m = all; for (auto & t : m) if (!con.ok.count(t.id)) t.l = -INFINITY; r = ref_chain(m, o, u, eps); id = ref_draw(r, key); masks = 1; }
            if (same(r, got) && id == got.tok && (!constrained || con.masks == masks)) { ok = true; edge += eps != 0; break; }
        }
        CHECK(ok, "case %d n=%d kept %zu tok %d", it, n, got.top.size(), got.tok);
    }
    CHECK(edge < 60, "%d of 6000 differ at the edge", edge);
    printf("  chain: %d of 6000 needed the rounding allowance\n", edge);
}

static void test_repeat() { // penalties, DRY, bias, greedy, logprobs
    StubTok tok(1000);
    std::map<std::string, std::vector<std::vector<std::vector<int>>>> tails;
    for (int it = 0; it < 3000; ++it) {
        const int n = 1000; Sampling o; o.n_probs = n; o.post_sampling_probs = true; o.temp = 0.7f;
        const int kind = it % 4;
        if (kind != 1) { o.repeat_last_n = it % 3 ? (int) (rng() % 80) : -1; o.repeat_penalty = (float) uni(0.9, 1.5); o.frequency_penalty = (float) uni(-1, 1); o.presence_penalty = (float) uni(-1, 1); }
        if (kind != 0) { o.dry_multiplier = (float) uni(0.1, 1.5); o.dry_base = (float) uni(1, 2); o.dry_allowed_length = (int) (rng() % 5); o.dry_last_n = it % 3 ? (int) (rng() % 100) : -1; if (it % 5 == 0) o.dry_breakers = {"x\"", "ing", "a:"}; if (it % 5 == 1) o.dry_breakers.clear(); }
        if (it % 6 == 0) o.logit_bias = {{5, -INFINITY}, {300, 4.5f}, {301, -2.0f}};
        if (it % 6 == 1) o.order = {"top_k", "temperature", "dry"}, o.top_k = 100;
        std::vector<int> h; const int alpha = 2 + (int) (rng() % 6), len = (int) (rng() % 300);
        for (int i = 0; i < len; ++i) h.push_back(rng() % 40 == 0 ? 16 + '\n' : rng() % 25 == 0 ? 300 + (int) (rng() % 40) : 280 + (int) (rng() % (size_t) alpha));
        const auto l0 = logits(n, it % 3); auto l = l0; const uint64_t seed = rng();
        auto s = Sampler::make(tok, o, seed, 200);
        for (const int t : h) s->accept(t, false);
        const TokenOut got = s->sample(l.data(), n, nullptr);
        std::vector<double> r(l0.begin(), l0.end());
        for (auto & [id, b] : o.logit_bias) r[(size_t) id] += b;
        const int pw = o.repeat_last_n < 0 ? 200 : o.repeat_last_n; std::map<int, int> cnt;
        for (int i = std::max(0, len - pw); i < len; ++i) ++cnt[h[(size_t) i]];
        if (kind != 1) for (auto & [id, c] : cnt) if (id != 16 + '\n') { double & x = r[(size_t) id]; x = (float) ((x <= 0 ? x * o.repeat_penalty : x / o.repeat_penalty) - c * (double) o.frequency_penalty - o.presence_penalty); }
        const auto dry = [&](Set & c) {
            const int w = std::min(len, o.dry_last_n < 0 ? 200 : o.dry_last_n); if (o.dry_multiplier == 0 || w <= o.dry_allowed_length) return;
            const std::vector<int> x(h.end() - w, h.end()); // breakers: does the text from token i on start with a breaker (its rest cut in bytes as encode() cuts it)?
            const auto starts = [&](int id, const std::string & b, std::vector<int> & tail) { // every overlap of one token
                std::vector<std::vector<int>> v; const std::string t = tok.piece(id, true);
                if (t.find(b) != std::string::npos) v.push_back({});
                else for (size_t a = 0; a < t.size(); ++a) { const size_t m = std::min(b.size(), t.size() - a); if (t.substr(a, m) == b.substr(0, m)) { std::vector<int> q; for (const char ch : b.substr(m)) q.push_back(16 + (unsigned char) ch); v.push_back(q); } }
                tail.clear(); return v; };
            int limit = w; std::vector<int> tmp;
            for (int i = w - 1; i >= 0 && limit == w; --i) { int best = -1; for (auto & b : o.dry_breakers) for (auto & t : starts(x[(size_t) i], b, tmp)) { bool m = i + (int) t.size() < w; for (size_t k = 0; m && k < t.size(); ++k) m = x[(size_t) i + 1 + k] == t[k]; if (m) best = std::max(best, (int) t.size()); } if (best >= 0) limit = w - 1 - i - best; }
            if (limit < o.dry_allowed_length) return;
            std::map<int, int> rep;
            for (int i = 0; i + 1 < w; ++i) { int m = 0; while (m < limit && m <= i && x[(size_t) (i - m)] == x[(size_t) (w - 1 - m)]) ++m; if (m >= o.dry_allowed_length) { int & e = rep[x[(size_t) i + 1]]; e = std::max(e, m); } }
            for (auto & t : c) if (rep.count(t.id)) { bool brk = false; for (auto & b : o.dry_breakers) for (auto & q : starts(t.id, b, tmp)) brk |= q.empty(); if (brk) continue;
                int e = rep[t.id] - o.dry_allowed_length; if (o.dry_base > 1.000001f) e = std::min(e, (int) (88.7228391f / std::log(o.dry_base))); t.l -= o.dry_multiplier * std::pow((double) o.dry_base, e); }
        };
        Set c; for (int i = 0; i < n; ++i) if (r[(size_t) i] > -INFINITY) c.push_back({i, r[(size_t) i]});
        if (o.order.empty()) { dry(c); c = ref_chain(c, o, 0, 0); } else { ref_step(c, "top_k", o, 0, 0); ref_step(c, "temperature", o, 0, 0); dry(c); }
        const int id = ref_draw(c, noise_key(seed, (uint64_t) len));
        CHECK(same(c, got) && id == got.tok, "repeat case %d kind %d len %d: tok %d vs %d, kept %zu vs %zu", it, kind, len, got.tok, id, got.top.size(), c.size());

        // log-probabilities are those of the biased logits, whatever the samplers do
        Sampling q = o; q.post_sampling_probs = false; q.n_probs = 5; l = l0;
        auto s2 = Sampler::make(tok, q, seed, 200); for (const int t : h) s2->accept(t, false);
        const TokenOut g2 = s2->sample(l.data(), n, nullptr);
        Set b; for (int i = 0; i < n; ++i) b.push_back({i, l0[(size_t) i]}); for (auto & [i, x] : o.logit_bias) b[(size_t) i].l += x;
        const auto pb = probs(b); const double want = std::log(pb[(size_t) g2.tok]); sort(b); const auto ps = probs(b);
        bool ok = g2.tok == id && g2.top.size() == 5 && std::fabs(g2.logprob - want) < 1e-3;
        for (size_t i = 0; ok && i < 5; ++i) ok = g2.top[i].first == b[i].id && std::fabs(g2.top[i].second - std::log(ps[i])) < 1e-4;
        CHECK(ok, "logprobs case %d: %g vs %g", it, g2.logprob, want);

        Sampling gr = o; gr.temp = 0; l = l0; auto s3 = Sampler::make(tok, gr, seed, 200); for (const int t : h) s3->accept(t, false);
        int arg = 0; for (int i = 1; i < n; ++i) if (r[(size_t) i] > r[(size_t) arg]) arg = i;
        CHECK(s3->sample(l.data(), n, nullptr).tok == arg, "greedy case %d", it);
    }
}

static void test_state() { // mirostat and adaptive-p carry a state from token to token; the draw follows the distribution
    StubTok tok(1000); const int n = 600;
    for (int it = 0; it < 60; ++it) {
        Sampling o; const int mode = it % 3; o.temp = (float) uni(0.6, 1.3); o.seed = it; o.mirostat = mode; o.mirostat_tau = (float) uni(1, 6); o.mirostat_eta = 0.2f;
        if (mode == 0) { o.adaptive_target = (float) uni(0.05, 0.9); o.adaptive_decay = 0.8f; if (it % 2) o.min_p = 0.02f; }
        auto s = Sampler::make(tok, o, (uint64_t) it, 4096); AllowSet con; for (int i = 0; i < n; i += 2) con.ok.insert(i);
        double mu = 2 * o.mirostat_tau, sw = o.adaptive_target / (1 - 0.8), tw = 1 / (1 - 0.8);
        for (int k = 0; k < 40; ++k) {
            const auto l0 = logits(n, k % 2); auto l = l0; const uint64_t key = noise_key((uint64_t) it, (uint64_t) k);
            const bool cons = k % 5 == 2;
            const int got = s->sample(l.data(), n, cons ? &con : nullptr).tok; s->accept(got, true);
            int id = -1; double nmu = mu, nsw = sw, ntw = tw;
            for (int pass = 0; pass < 2; ++pass) {
                Set c; for (int i = 0; i < n; ++i) if (!pass || con.ok.count(i)) c.push_back({i, l0[(size_t) i]});
                sort(c); const auto p0 = probs(c);
                if (mode) {
                    for (auto & t : c) t.l /= o.temp;
                    auto p = probs(c); size_t kk = c.size();
                    if (mode == 2) { kk = 0; while (kk < c.size() && -std::log2(p[kk]) <= mu) ++kk; kk = std::max<size_t>(kk, 1); }
                    else { double a = 0, b = 0; for (size_t i = 0; i < 99 && i + 1 < c.size(); ++i) { const double x = std::log((double) (i + 2) / (double) (i + 1)); a += x * std::log(p[i] / p[i + 1]); b += x * x; }
                        const double sh = a / b, e = sh - 1, q = std::pow(e * std::pow(2, mu) / (1 - std::pow(n, -e)), 1 / sh); kk = std::clamp<size_t>(q >= 1 ? (size_t) std::min(q, 1e9) : 1, 1, c.size()); }
                    c.resize(kk); if (mode == 2) p = probs(c);
                    id = ref_draw(c, key); for (size_t i = 0; i < c.size(); ++i) if (c[i].id == id) nmu = mu - 0.2 * (-std::log2(p[i]) - o.mirostat_tau);
                } else {
                    std::map<int, double> orig; for (size_t i = 0; i < c.size(); ++i) orig[c[i].id] = p0[i];
                    ref_step(c, "min_p", o, 0, 0); ref_step(c, "temperature", o, 0, 0);
                    const auto p = probs(c); const double want = std::clamp(2.0 * o.adaptive_target - sw / tw, 0.0, 1.0);
                    for (size_t i = 0; i < c.size(); ++i) { const double d = std::fabs(p[i] - want) / 0.3; c[i].l = 5 - 10 * d * d / (1 + d); }
                    id = ref_draw(c, key); nsw = 0.8 * sw + orig[id]; ntw = 0.8 * tw + 1;
                }
                if (!cons || con.ok.count(id)) break;
            }
            CHECK(id == got, "state mode %d run %d step %d: %d vs %d", mode, it, k, got, id);
            if (id != got) break;
            mu = nmu; sw = nsw; tw = ntw;
        }
    }
    // chi-square of 200000 draws over 12 kept tokens (11 degrees of freedom: 31.3 at p = 0.001)
    Sampling o; o.top_k = 12; auto s = Sampler::make(tok, o, 99, 4096); const auto l0 = logits(n, 1); std::map<int, int> hits; Set c; const int N = 200000;
    for (int i = 0; i < n; ++i) c.push_back({i, l0[(size_t) i]});
    sort(c); c.resize(12); const auto p = probs(c);
    for (int i = 0; i < N; ++i) { auto l = l0; const int t = s->sample(l.data(), n, nullptr).tok; s->accept(t, true); ++hits[t]; }
    double x2 = 0; int sum = 0; for (size_t i = 0; i < 12; ++i) { const double e = N * p[i], d = hits[c[i].id] - e; x2 += d * d / e; sum += hits[c[i].id]; }
    printf("  draw: chi-square %.1f (limit 31.3)\n", x2);
    CHECK(sum == N && x2 < 31.3, "distribution: %d hits, chi-square %g", sum, x2);
    { Sampling e; e.ignore_eos = true; auto se = Sampler::make(tok, e, 1, 4096); bool seen = false; for (int i = 0; i < 200; ++i) { std::vector<float> l((size_t) n, 0.0f); l[1] = 50; const int t = se->sample(l.data(), n, nullptr).tok; se->accept(t, true); seen |= t == tok.eos(); } CHECK(!seen, "ignore_eos"); }
    // everything forbidden: the end token
    AllowSet none; auto l = l0; CHECK(s->sample(l.data(), n, &none).tok == tok.eos(), "nothing allowed");
}

static void test_speed() {
    const int n = 129280; StubTok tok(n); std::vector<std::vector<float>> in; for (int i = 0; i < 8; ++i) in.push_back(logits(n, i % 4 == 3 ? 1 : 0));
    const auto run = [&](const char * name, const std::function<void(Sampling &)> & f, double limit) {
        Sampling o; f(o); auto s = Sampler::make(tok, o, 1, 1 << 20); std::mt19937 r(3);
        for (int i = 0; i < 100000; ++i) s->accept(16 + (int) (r() % 5000), false);
        std::vector<double> ms; std::vector<float> l;
        for (int i = 0; i < 60; ++i) { l = in[(size_t) i % 6 == 3 ? 0 : (size_t) i % 3]; const auto t = std::chrono::steady_clock::now(); const int id = s->sample(l.data(), n, nullptr).tok; ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count()); s->accept(id, true); }
        std::sort(ms.begin(), ms.end()); printf("  %-34s %6.3f ms a token\n", name, ms[30]);
        CHECK(ms[30] < limit, "%s takes %.3f ms", name, ms[30]);
    };
    run("temperature only", [](Sampling &) {}, 1);
    run("top_k 40, top_p 0.95, min_p 0.05", [](Sampling & o) { o.top_k = 40; o.top_p = 0.95f; o.min_p = 0.05f; }, 1);
    run("top_p 0.95", [](Sampling & o) { o.top_p = 0.95f; }, 1);
    run("min_p 0.05", [](Sampling & o) { o.min_p = 0.05f; }, 1);
    run("typical_p 0.9", [](Sampling & o) { o.typical_p = 0.9f; }, 12);
    run("tfs_z 0.95", [](Sampling & o) { o.tfs_z = 0.95f; }, 40);
    run("penalties, whole context, top_k 40", [](Sampling & o) { o.repeat_penalty = 1.1f; o.repeat_last_n = -1; o.top_k = 40; }, 1);
    run("DRY over 100k tokens, top_k 40", [](Sampling & o) { o.dry_multiplier = 0.8f; o.top_k = 40; }, 5);
    run("DRY over 100k tokens, no breakers", [](Sampling & o) { o.dry_multiplier = 0.8f; o.dry_breakers.clear(); }, 5);
    run("n_probs 10, greedy", [](Sampling & o) { o.n_probs = 10; o.temp = 0; }, 1);
    run("mirostat 2", [](Sampling & o) { o.mirostat = 2; }, 5);
    auto & l = in[0]; const auto t = std::chrono::steady_clock::now(); int sum = 0; for (int i = 0; i < 200; ++i) sum += noise_argmax(noise_key(1, (uint64_t) i), l.data(), n, 0, 1.0f, nullptr);
    printf("  %-34s %6.3f ms (%d)\n", "noise_argmax", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count() / 200, sum & 1);
}

int main(int argc, char ** argv) {
    const std::pair<const char *, void (*)()> parts[] = {{"noise", test_noise}, {"chain", test_chain}, {"repeat", test_repeat}, {"state", test_state}, {"speed", test_speed}};
    for (auto & [name, f] : parts) if (argc < 2 || std::string(argv[1]) == name) f();
    printf("sampler %s: %d checks, %d failed\n", argc > 1 ? argv[1] : "all", checks, fails);
    return fails != 0;
}
