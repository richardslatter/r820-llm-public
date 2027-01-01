#include "sampler.h"
#include "noise.h"
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>

namespace rx {
namespace {

struct Cand { int32_t id; float l, p, k; }; // token, logit, probability, sort key

bool before(const Cand & a, const Cand & b) { return a.k > b.k || (a.k == b.k && a.id < b.id); }

__m256 exp8(__m256 x) { // x <= 0; below -87 as -87
    const auto s = [](float f) { return _mm256_set1_ps(f); };
    const auto mad = [](__m256 a, __m256 b, __m256 c) { return _mm256_add_ps(_mm256_mul_ps(a, b), c); };
    x = _mm256_max_ps(x, s(-87.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, s(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256 r = mad(n, s(2.12194440e-4f), _mm256_sub_ps(x, _mm256_mul_ps(n, s(0.693359375f))));
    __m256 y = s(1.0f / 720);
    for (const float c : {1.0f / 120, 1.0f / 24, 1.0f / 6, 0.5f, 1.0f, 1.0f}) y = mad(y, r, s(c));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_cvtps_epi32(_mm256_mul_ps(_mm256_add_ps(n, s(127.0f)), s(8388608.0f)))));
}

float max_of(const float * L, int n) {
    int j = 0; float m = -INFINITY;
    __m256 v = _mm256_set1_ps(m);
    for (; j + 8 <= n; j += 8) v = _mm256_max_ps(v, _mm256_loadu_ps(L + j));
    alignas(32) float a[8]; _mm256_store_ps(a, v);
    for (const float x : a) m = std::max(m, x);
    for (; j < n; ++j) m = std::max(m, L[j]);
    return m;
}

struct Sums { double e = 0, el = 0; }; // sum of e^x and of x e^x, x = (L - m) * inv

Sums sums_of(const float * L, int n, float m, float inv) {
    Sums s; int j = 0;
    const __m256 vm = _mm256_set1_ps(m), vi = _mm256_set1_ps(inv), lo = _mm256_set1_ps(-87.0f);
    while (j + 8 <= n) {
        __m256 e = _mm256_setzero_ps(), el = e;
        for (const int end = std::min(n - 7, j + 1024); j < end; j += 8) {
            const __m256 x = _mm256_max_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(L + j), vm), vi), lo), y = exp8(x);
            e = _mm256_add_ps(e, y); el = _mm256_add_ps(el, _mm256_mul_ps(x, y));
        }
        alignas(32) float a[8], b[8]; _mm256_store_ps(a, e); _mm256_store_ps(b, el);
        for (int i = 0; i < 8; ++i) { s.e += a[i]; s.el += b[i]; }
    }
    for (; j < n; ++j) { const float x = std::max((L[j] - m) * inv, -87.0f), y = std::exp(x); s.e += y; s.el += x * y; }
    return s;
}

// calls f(j) for every L[j] >= t (never for -inf)
template <class F> void each_from(const float * L, int n, float & t, F f) {
    int j = 0;
    for (; j + 8 <= n; j += 8)
        for (unsigned m = (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(L + j), _mm256_set1_ps(t), _CMP_GE_OQ)); m; m &= m - 1) f(j + __builtin_ctz(m));
    for (; j < n; ++j) if (L[j] >= t) f(j);
}

// the k largest, in order
void top_of(const float * L, int n, size_t k, std::vector<Cand> & c) {
    c.clear();
    const auto cut = [&] { std::nth_element(c.begin(), c.begin() + (long) k - 1, c.end(), before); c.resize(k); };
    float t = -FLT_MAX;
    each_from(L, n, t, [&](int j) {
        c.push_back({j, L[j], 0, L[j]});
        if (c.size() >= 2 * k + 64) { cut(); t = c[k - 1].l; }
    });
    if (c.size() > k) cut();
    std::sort(c.begin(), c.end(), before);
}

// The candidates: the whole vocabulary in the caller's logits (scaled by inv) until a sampler narrows it to a list.
struct View {
    float * L; int n; float inv = 1.0f;
    bool dense = true;
    std::vector<Cand> & c;
    std::vector<std::pair<int32_t, float>> & undo; // what set() replaced

    void set(int32_t id, float v) { undo.emplace_back(id, L[id]); L[id] = v; }
    size_t size() const { return dense ? (size_t) n : c.size(); }
    float max() const {
        if (dense) return max_of(L, n) * inv;
        float m = -INFINITY;
        for (auto & x : c) m = std::max(m, x.l);
        return m;
    }
    Sums sums(float m) const {
        if (dense) return sums_of(L, n, m / inv, inv);
        Sums s;
        for (auto & x : c) { const double d = x.l - m, e = std::exp(d); s.e += e; s.el += e > 0 ? d * e : 0; }
        return s;
    }
    void collect(float t = -INFINITY) { // list of the tokens with a logit >= t
        c.clear();
        float raw = std::max(t / inv, -FLT_MAX);
        each_from(L, n, raw, [&](int j) { c.push_back({j, L[j] * inv, 0, 0}); });
        dense = false;
    }
    void softmax(float m, double sum) { for (auto & x : c) x.p = (float) (std::exp((double) (x.l - m)) / sum); }
    void softmax() { if (dense) collect(); const float m = max(); softmax(m, sums(m).e); }
    void key_logit() { for (auto & x : c) x.k = x.l; }
    void sort() { key_logit(); std::sort(c.begin(), c.end(), before); }

    void top(size_t k) {
        if (k >= size()) return;
        if (dense) { top_of(L, n, k, c); for (auto & x : c) x.l *= inv; dense = false; return; }
        key_logit();
        std::nth_element(c.begin(), c.begin() + (long) k - 1, c.end(), before);
        c.resize(k);
    }
    void keep_from(float t, size_t keep) { // logit >= t, but at least `keep` tokens
        size_t m = 0;
        if (dense) { float raw = std::max(t / inv, -FLT_MAX); each_from(L, n, raw, [&](int) { ++m; }); }
        else for (auto & x : c) m += x.l >= t;
        if (m < keep) return top(keep);
        if (dense) return collect(t);
        std::erase_if(c, [&](const Cand & x) { return x.l < t; });
    }
    // Keep the shortest run of tokens, in the order of k, whose probabilities reach P (strict: exceed it), at least `keep`.
    // Narrows [lo, hi) to the part where that happens, as quickselect does: the list is never sorted as a whole.
    void prefix(double P, size_t keep, bool strict) {
        const auto done = [&](double cum, size_t cnt) { return (strict ? cum > P : cum >= P) && cnt >= keep; };
        const auto mass = [&](size_t a, size_t b) { double s = 0; for (; a < b; ++a) s += c[a].p; return s; };
        size_t lo = 0, hi = c.size(); double cum = 0;
        while (hi - lo > 32) {
            const Cand a = c[lo], b = c[(lo + hi) / 2], d = c[hi - 1];
            const Cand pivot = before(a, b) ? (before(b, d) ? b : before(a, d) ? d : a) : (before(a, d) ? a : before(b, d) ? d : b);
            const auto mid = std::partition(c.begin() + (long) lo, c.begin() + (long) hi, [&](const Cand & x) { return !before(pivot, x); }); // the pivot is in the left part
            const size_t m = (size_t) (mid - c.begin());
            const double s = mass(lo, m);
            if (m == hi) break; // the pivot is the last one: at most a few ties and NaN keys
            if (done(cum + s, m)) hi = m; else { cum += s; lo = m; }
        }
        std::sort(c.begin() + (long) lo, c.begin() + (long) hi, before);
        for (size_t i = lo; i < hi; ++i) if (done(cum += c[i].p, i + 1)) { c.resize(i + 1); return; }
    }
};

// DRY sequence breakers: every token whose text overlaps the start of the breaker, with the tokens of the rest of it
using Tails = std::unordered_map<int32_t, std::vector<std::vector<int32_t>>>;

std::shared_ptr<const Tails> breaker_tails_ptr(const Tokenizer & tok, std::string b) {
    static std::mutex mu;
    static std::map<std::pair<const Tokenizer *, std::string>, std::shared_ptr<Tails>> cache;
    static std::vector<std::pair<const Tokenizer *, std::string>> order;
    if (b.size() > 40) b.resize(40);
    std::lock_guard g(mu);
    const auto key = std::make_pair(&tok, b);
    if (const auto it = cache.find(key); it != cache.end()) return it->second;
    if (order.size() >= 64) { cache.erase(order.front()); order.erase(order.begin()); }
    auto tptr = std::make_shared<Tails>();
    Tails & out = *tptr;
    for (int32_t t = 0; t < tok.size(); ++t) {
        const std::string w = tok.piece(t, true);
        if (w.find(b) != std::string::npos) { out[t].push_back({}); continue; }
        for (size_t at = w.find(b[0]); at != std::string::npos; at = w.find(b[0], at + 1)) {
            const size_t len = std::min(b.size(), w.size() - at);
            if (w.compare(at, len, b, 0, len) != 0) continue;
            auto tail = tok.encode(std::string_view(b).substr(len), false);
            if (tail.size() > 20) tail.resize(20);
            auto & v = out[t];
            if (std::find(v.begin(), v.end(), tail) == v.end()) v.push_back(std::move(tail));
        }
    }
    order.push_back(key);
    cache.emplace(key, tptr);
    return tptr;
}

enum class Step { Dry, TopK, TfsZ, TypicalP, TopP, MinP, Xtc, TopNSigma, Temperature };

class Chain final : public Sampler {
public:
    Chain(const Tokenizer & tok, const Sampling & s, uint64_t seed, int n_ctx)
        : tok_(tok), s_(s), seed_(seed), keep_((size_t) std::max(1, s.min_keep)), mu_(2 * s.mirostat_tau) {
        static const std::pair<const char *, Step> names[] = {
            {"dry", Step::Dry}, {"top_k", Step::TopK}, {"tfs_z", Step::TfsZ}, {"typical_p", Step::TypicalP}, {"top_p", Step::TopP}, {"min_p", Step::MinP},
            {"xtc", Step::Xtc}, {"top_n_sigma", Step::TopNSigma}, {"temperature", Step::Temperature}};
        if (s.order.empty()) for (auto & n : names) steps_.push_back(n.second);
        for (auto & o : s.order) for (auto & n : names) if (o == n.first) steps_.push_back(n.second);

        pen_n_ = s.repeat_penalty == 1.0f && s.presence_penalty == 0.0f && s.frequency_penalty == 0.0f ? 0 : s.repeat_last_n < 0 ? n_ctx : s.repeat_last_n;
        if (pen_n_ > 0) { count_.resize((size_t) tok.size()); listed_.resize((size_t) tok.size()); }
        const auto nl = tok.encode("\n", false);
        nl_ = nl.size() == 1 ? nl[0] : -1;
        dry_n_ = s.dry_multiplier == 0.0f || s.dry_base < 1.0f ? 0 : s.dry_last_n < 0 ? n_ctx : s.dry_last_n;
        if (dry_n_ > 0) for (auto & b : s.dry_breakers) if (!b.empty()) breakers_.push_back(breaker_tails_ptr(tok, b));

        const float d = std::clamp(s.adaptive_decay, 0.0f, 0.99f);
        ada_sum_ = std::min(s.adaptive_target, 1.0f) / (1 - d); ada_n_ = 1 / (1 - d);
    }

    void accept(int32_t t, bool) override {
        ++pos_;
        if ((pen_n_ <= 0 && dry_n_ <= 0) || t < 0) return;
        hist_.push_back(t);
        if (pen_n_ <= 0) return;
        ++count_[(size_t) t];
        if (!listed_[(size_t) t]) { listed_[(size_t) t] = 1; seen_.push_back(t); }
        if (hist_.size() > (size_t) pen_n_) --count_[(size_t) hist_[hist_.size() - 1 - (size_t) pen_n_]];
    }

    TokenOut sample(float * L, int n, Constraint * con) override {
        TokenOut out{};
        undo_.clear();
        for (auto & [id, b] : s_.logit_bias) if (id >= 0 && id < n) L[id] += b;
        if (s_.ignore_eos) L[tok_.eos()] = -INFINITY;
        const bool logprobs = s_.n_probs > 0 && !s_.post_sampling_probs;
        float m = 0; double lse = 0;
        if (logprobs) { // of the biased logits at temperature 1, before everything else
            m = max_of(L, n); lse = std::log(sums_of(L, n, m, 1.0f).e);
            top_of(L, n, (size_t) std::min(s_.n_probs, n), c_);
            for (auto & x : c_) out.top.emplace_back(x.id, (float) (x.l - m - lse));
        }
        View v{L, n, 1.0f, true, c_, undo_};
        penalties(v);
        const size_t base = undo_.size();
        out.tok = max_of(L, n) == -INFINITY ? tok_.eos() : chain(v, out);
        if (con && con->active() && !con->allows(out.tok)) {
            for (size_t i = undo_.size(); i-- > base;) L[undo_[i].first] = undo_[i].second;
            undo_.resize(base);
            con->mask(L, n);
            View w{L, n, 1.0f, true, c_, undo_};
            if (max_of(L, n) == -INFINITY) out.tok = tok_.eos(); // nothing fits: end here
            else out.tok = chain(w, out);
        }
        mu_ = next_mu_; ada_sum_ = next_sum_; ada_n_ = next_n_;
        if (logprobs) { const float p = (float) (original(L, out.tok, 0) - m - lse); out.logprob = std::isfinite(p) ? p : -1e30f; }
        return out;
    }

private:
    const Tokenizer & tok_;
    const Sampling s_;
    const uint64_t seed_;
    const size_t keep_;
    std::vector<Step> steps_;
    uint64_t pos_ = 0;                    // accepted tokens: the noise position
    std::vector<int32_t> hist_;
    int pen_n_ = 0, dry_n_ = 0;
    std::vector<int32_t> count_, seen_;   // tokens in the penalty window
    std::vector<uint8_t> listed_;
    int32_t nl_ = -1;
    std::vector<std::shared_ptr<const Tails>> breakers_;
    std::vector<int> z_;
    std::vector<Cand> c_;
    std::vector<std::pair<int32_t, float>> undo_;
    float mu_, next_mu_ = 0, ada_sum_ = 0, ada_n_ = 0, next_sum_ = 0, next_n_ = 0;

    float original(const float * L, int32_t id, size_t from) const { // before set() calls from `from` on
        for (size_t i = from; i < undo_.size(); ++i) if (undo_[i].first == id) return undo_[i].second;
        return L[id];
    }

    void penalties(View & v) {
        for (size_t i = 0; i < seen_.size();) {
            const int32_t t = seen_[i]; const int cnt = count_[(size_t) t];
            if (cnt == 0) { listed_[(size_t) t] = 0; seen_[i] = seen_.back(); seen_.pop_back(); continue; }
            ++i;
            if (t == nl_ || t >= v.n) continue; // line breaks are never penalised
            const float l = v.L[t], rp = s_.repeat_penalty > 0.0f ? s_.repeat_penalty : 1.0f;
            v.set(t, (l <= 0 ? l * rp : l / rp) - (float) cnt * s_.frequency_penalty - s_.presence_penalty);
        }
    }

    int32_t chain(View & v, TokenOut & out) {
        const size_t base = undo_.size();
        const uint64_t key = noise_key(seed_, pos_);
        next_mu_ = mu_; next_sum_ = ada_sum_; next_n_ = ada_n_;
        if (s_.temp <= 0.0f) {
            top_of(v.L, v.n, 1, c_);
            const int32_t id = c_.empty() ? tok_.eos() : c_[0].id;
            if (s_.post_sampling_probs && s_.n_probs > 0) { out.logprob = 1.0f; out.top = {{id, 1.0f}}; }
            return id;
        }
        int32_t id;
        if (s_.mirostat == 1 || s_.mirostat == 2) id = mirostat(v, key);
        else {
            const bool ada = s_.adaptive_target >= 0.0f;
            float m0 = 0; double e0 = 0;
            if (ada) { m0 = max_of(v.L, v.n); e0 = sums_of(v.L, v.n, m0, 1.0f).e; }
            for (const Step st : steps_) step(v, st, key);
            if (ada) adapt(v);
            id = draw(v, key);
            if (ada) if (const float d = original(v.L, id, base) - m0; d >= -30.0f) {
                const float dec = std::clamp(s_.adaptive_decay, 0.0f, 0.99f);
                next_sum_ = dec * ada_sum_ + (float) (std::exp((double) d) / e0); next_n_ = dec * ada_n_ + 1.0f;
            }
        }
        if (s_.post_sampling_probs && s_.n_probs > 0) {
            v.softmax(); v.sort(); out.top.clear();
            for (auto & x : c_) {
                if (x.id == id) out.logprob = x.p;
                if (out.top.size() < (size_t) s_.n_probs) out.top.emplace_back(x.id, x.p);
            }
        }
        return id;
    }

    void step(View & v, Step st, uint64_t key) {
        switch (st) {
            case Step::Dry: if (dry_n_ > 0) dry(v); break;
            case Step::TopK: if (s_.top_k > 0) v.top(std::max((size_t) s_.top_k, keep_)); break;
            case Step::TfsZ: if (s_.tfs_z < 1.0f && v.size() > 2) tail_free(v); break;
            case Step::TypicalP: if (s_.typical_p < 1.0f) typical(v); break;
            case Step::TopP: if (s_.top_p < 1.0f) top_p(v); break;
            case Step::MinP: if (s_.min_p > 0.0f) v.keep_from(v.max() + std::log(s_.min_p), keep_); break;
            case Step::Xtc: if (s_.xtc_prob > 0.0f && s_.xtc_threshold > 0.0f && s_.xtc_threshold <= 0.5f && v.size() >= 2) xtc(v, key); break;
            case Step::TopNSigma: if (s_.top_n_sigma > 0.0f && v.size() >= 4) sigma(v); break;
            case Step::Temperature: {
                float t = s_.temp;
                if (s_.dynatemp_range > 0.0f) {
                    if (v.size() <= 1) return;
                    const float lo = std::max(0.0f, t - s_.dynatemp_range), hi = std::max(0.0f, t + s_.dynatemp_range), m = v.max();
                    const Sums q = v.sums(m);
                    const double h = (std::log(q.e) - q.el / q.e) / std::log((double) v.size()); // entropy, 1 = flat
                    const double ex = std::max(0.0, (double) s_.dynatemp_exp);
                    t = std::max(lo + (hi - lo) * (float) std::pow(std::max(0.0, h), ex), 1e-6f);
                }
                if (v.dense) v.inv *= 1.0f / t; else for (auto & x : v.c) x.l /= t;
            }
        }
    }

    void top_p(View & v) {
        const float m = v.max(), inv = v.inv; const double sum = v.sums(m).e;
        if (v.dense) {
            v.collect(m - 12.0f); v.softmax(m, sum); // nearly always enough
            double have = 0;
            for (auto & x : v.c) have += x.p;
            if (have < s_.top_p || v.c.size() < keep_) { v.inv = inv; v.collect(); v.softmax(m, sum); }
        } else v.softmax(m, sum);
        v.key_logit();
        v.prefix(s_.top_p, keep_, false);
    }

    void typical(View & v) { // closest to the average surprise first
        if (v.dense) v.collect();
        const float m = v.max(); const Sums q = v.sums(m);
        const double ls = std::log(q.e), h = ls - q.el / q.e;
        v.softmax(m, q.e);
        for (auto & x : v.c) x.k = (float) -std::fabs(ls - (x.l - m) - h);
        v.prefix(s_.typical_p, keep_, true);
    }

    void tail_free(View & v) { // cut where the curvature of the sorted probabilities has used up z of its total
        const size_t all = v.size();
        v.softmax(); v.sort();
        auto & c = v.c;
        const auto p = [&](size_t i) { return i < c.size() ? (double) c[i].p : 0.0; }; // masked tokens: the sorted list goes on with zeros
        std::vector<double> d(std::min(all, c.size() + 2) - 2);
        double sum = 0;
        for (size_t i = 0; i < d.size(); ++i) sum += d[i] = std::fabs(p(i) - 2 * p(i + 1) + p(i + 2));
        double cum = 0;
        for (size_t i = 0; i < d.size(); ++i) {
            cum += sum > 1e-6 ? d[i] / sum : 1.0 / (double) d.size();
            if (cum > s_.tfs_z && i >= keep_) { if (i < c.size()) c.resize(i); return; }
        }
    }

    void xtc(View & v, uint64_t key) { // now and then drop every token above the threshold but the least likely of them
        if (s_.xtc_prob < 1.0f && noise_uniform(noise_bits(key, 1ll << 32)) > s_.xtc_prob) return;
        const float m = v.max(), t = m + (float) std::log(s_.xtc_threshold * v.sums(m).e);
        std::vector<Cand> hit;
        if (v.dense) { float raw = std::max(t / v.inv, -FLT_MAX); each_from(v.L, v.n, raw, [&](int j) { hit.push_back({j, 0, 0, v.L[j]}); }); }
        else for (auto & x : v.c) if (x.l >= t) hit.push_back({x.id, 0, 0, x.l});
        if (hit.size() < 2 || v.size() - (hit.size() - 1) < keep_) return;
        std::sort(hit.begin(), hit.end(), before);
        hit.pop_back();
        if (v.dense) for (auto & x : hit) v.set(x.id, -INFINITY);
        else std::erase_if(v.c, [&](const Cand & x) { return std::any_of(hit.begin(), hit.end(), [&](const Cand & h) { return h.id == x.id; }); });
    }

    void sigma(View & v) { // within n standard deviations of the best logit
        double a = 0, b = 0; size_t cnt = 0;
        const auto add = [&](double l) { if (l != -INFINITY) { a += l; b += l * l; ++cnt; } };
        if (v.dense) for (int j = 0; j < v.n; ++j) add(v.L[j]); else for (auto & x : v.c) add(x.l);
        if (cnt < 4) return;
        a /= (double) cnt; b = b / (double) cnt - a * a;
        if (b > 0) v.keep_from(v.max() - s_.top_n_sigma * (float) std::sqrt(b) * (v.dense ? v.inv : 1.0f), 1);
    }

    int32_t draw(View & v, uint64_t key) const {
        if (v.dense) return noise_argmax(key, v.L, v.n, 0, v.inv, nullptr);
        if (v.c.empty()) return tok_.eos();
        size_t top = 0;
        for (size_t i = 1; i < v.c.size(); ++i) if (v.c[i].l > v.c[top].l) top = i;
        NoiseBest b{(double) v.c[top].l + noise_gumbel(noise_bits(key, v.c[top].id)), (int) top};
        for (size_t i = 0; i < v.c.size(); ++i) if (i != top) b.offer((int) i, v.c[i].l, noise_bits(key, v.c[i].id));
        return v.c[(size_t) b.index].id;
    }

    int32_t mirostat(View & v, uint64_t key) {
        v.inv = 1.0f / s_.temp;
        const double ln2 = std::log(2.0);
        const float m = v.max(); double ls = std::log(v.sums(m).e);
        if (s_.mirostat == 1) {
            // Zipf exponent from the 100 most likely tokens, then the top-k whose average surprise is mu
            std::vector<Cand> t;
            top_of(v.L, v.n, 100, t);
            double tb = 0, tt = 0;
            for (size_t i = 0; i + 1 < t.size() && i < 99; ++i) {
                const double x = std::log((double) (i + 2) / (double) (i + 1));
                tb += x * (t[i].l - t[i + 1].l) * v.inv; tt += x * x;
            }
            const double sh = tb / tt, eps = sh - 1;
            const double k = std::pow(eps * std::exp2(mu_) / (1 - std::pow((double) v.n, -eps)), 1 / sh);
            v.top(k >= 1 ? (size_t) std::min(k, (double) v.n) : 1);
        } else {
            v.keep_from(m + (float) (ls - mu_ * ln2), 1);
            ls = std::log(v.sums(m).e); // surprise among the kept
        }
        if (v.dense) v.collect();
        const int32_t id = draw(v, key);
        for (auto & x : v.c) if (x.id == id) next_mu_ = mu_ - s_.mirostat_eta * ((float) ((ls - (x.l - m)) / ln2) - s_.mirostat_tau);
        return id;
    }

    void adapt(View & v) const { // new logits that peak at the probability which brings the running average to the target
        v.softmax();
        const float tg = std::min(s_.adaptive_target, 1.0f), want = std::clamp(2 * tg - ada_sum_ / ada_n_, 0.0f, 1.0f);
        for (auto & x : v.c) {
            if (x.l <= -999.0f) continue;
            const float d = std::fabs(x.p - want) / 0.3f;
            x.l = 5.0f - 10.0f * d * d / (1.0f + d);
        }
    }

    void dry(View & v) {
        const int w = (int) std::min(hist_.size(), (size_t) dry_n_), allowed = std::max(0, s_.dry_allowed_length);
        if (w <= allowed) return;
        const int32_t * end = hist_.data() + hist_.size() - 1;
        const auto back = [end](int i) { return end[-i]; };
        // a repeat may reach back to the nearest breaker only
        int limit = w;
        for (int i = 0; i < w && limit == w; ++i) {
            int longest = -1;
            for (const auto & b : breakers_) {
                const auto it = b->find(back(i));
                if (it == b->end()) continue;
                for (auto & tail : it->second) {
                    const int len = (int) tail.size();
                    if (len <= longest || len > i) continue;
                    int o = 0;
                    while (o < len && tail[(size_t) o] == back(i - o - 1)) ++o;
                    if (o == len) longest = len;
                }
            }
            if (longest >= 0) limit = i - longest;
        }
        if (limit < allowed) return;
        // z[k]: how many of the last tokens are found again k tokens earlier (Z-function of the reversed window)
        z_.assign((size_t) w, 0);
        std::unordered_map<int32_t, int> longest; // token -> length of the repeat it would extend
        for (int k = 1, lo = 0, hi = 0; k < w; ++k) {
            int len = k < hi ? std::min(z_[(size_t) (k - lo)], hi - k) : 0;
            while (len < limit && k + len < w && back(len) == back(k + len)) ++len;
            z_[(size_t) k] = len;
            if (k + len > hi) { lo = k; hi = k + len; }
            if (len >= allowed) { int & x = longest[back(k - 1)]; x = std::max(x, len); }
        }
        const int max_exp = s_.dry_base > 1.000001f ? (int) (88.7228391f / std::log(s_.dry_base)) : 0;
        const auto penalty = [&](int32_t id, int len) {
            for (const auto & b : breakers_) if (const auto it = b->find(id); it != b->end())
                for (auto & tail : it->second) if (tail.empty()) return 0.0f;
            const int e = len - allowed;
            return s_.dry_multiplier * (float) std::pow((double) s_.dry_base, max_exp > 0 ? std::min(e, max_exp) : e);
        };
        if (v.dense) { for (auto & [id, len] : longest) if (id < v.n) if (const float p = penalty(id, len); p != 0.0f) v.set(id, v.L[id] - p / v.inv); }
        else for (auto & x : v.c) if (const auto it = longest.find(x.id); it != longest.end()) x.l -= penalty(x.id, it->second);
    }
};

} // namespace

std::unique_ptr<Sampler> Sampler::make(const Tokenizer & tok, const Sampling & s, uint64_t seed, int n_ctx) {
    return std::make_unique<Chain>(tok, s, seed, n_ctx);
}

} // namespace rx
