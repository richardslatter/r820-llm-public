#include "spec.h"
#include "vmath.h"
#include <algorithm>
#include <numeric>

namespace rx {

namespace {
constexpr int NS = N_THREAD, SL = N_VOCAB / N_THREAD; // a slice a thread; not a multiple of 8
struct alignas(64) Best { double v[SOLO_STEP]; int32_t id[SOLO_STEP]; };

// sum over [a, z) of max(rho*exp((p - mp)*it - dp) - exp((q - mq)*it - dq), 0), or of exp((p - mp)*it - dp) without q.
// Subtracting mp/mq before multiplying by it keeps dp/dq in [0, log(N_VOCAB)] even at tiny temperatures.
// With at: the first index whose running sum reaches *at (falls back to the last positive token in [a, z) on float shortfall).
double residual(const float * p, const float * q, float it, float mp, float dp, float mq, float dq, float rho, int a, int z, const double * at, int * found) {
    double sum = 0;
    int last_pos = -1;
    const __m256 vit = _mm256_set1_ps(it), vmp = _mm256_set1_ps(mp), vdp = _mm256_set1_ps(dp);
    const __m256 vmq = _mm256_set1_ps(mq), vdq = _mm256_set1_ps(dq), vrho = _mm256_set1_ps(rho), vzero = _mm256_setzero_ps();
    int j = a;
    for (; j + 8 <= z; j += 8) {
        __m256 r = _mm256_mul_ps(vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(p + j), vmp), vit), vdp)), vrho);
        if (q) r = _mm256_max_ps(_mm256_sub_ps(r, vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(q + j), vmq), vit), vdq))), vzero);
        const __m256d d = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(r)), _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1)));
        alignas(32) double e[4]; _mm256_store_pd(e, d); const double add = (e[0] + e[1]) + (e[2] + e[3]);
        if (at) {
            if (add > 0.0) {
                alignas(32) float v[8]; _mm256_store_ps(v, r);
                if (sum + add >= *at) {
                    for (int k = 0; k < 8; ++k) { sum += v[k]; if (v[k] > 0) last_pos = j + k; if (sum >= *at && last_pos >= 0) { *found = last_pos; return sum; } }
                    if (last_pos >= 0) { *found = last_pos; return sum; }
                    continue;
                }
                for (int k = 7; k >= 0; --k) if (v[k] > 0) { last_pos = j + k; break; }
            }
        }
        sum += add;
    }
    if (j < z) {
        const int m = z - j;
        alignas(32) float x[8], y[8], v[8];
        for (int k = 0; k < 8; ++k) { x[k] = k < m ? p[j + k] : -INFINITY; y[k] = q && k < m ? q[j + k] : -INFINITY; }
        __m256 r = _mm256_mul_ps(vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(x), vmp), vit), vdp)), vrho);
        if (q) r = _mm256_max_ps(_mm256_sub_ps(r, vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_load_ps(y), vmq), vit), vdq))), vzero);
        const __m256d d = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(r)), _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1)));
        alignas(32) double e[4]; _mm256_store_pd(e, d); const double add = (e[0] + e[1]) + (e[2] + e[3]);
        if (at && add > 0.0) {
            _mm256_store_ps(v, r);
            if (sum + add >= *at) {
                for (int k = 0; k < m; ++k) { sum += v[k]; if (v[k] > 0) last_pos = j + k; if (sum >= *at && last_pos >= 0) { *found = last_pos; return sum; } }
                if (last_pos >= 0) { *found = last_pos; return sum; }
            } else {
                for (int k = m - 1; k >= 0; --k) if (v[k] > 0) { last_pos = j + k; break; }
                sum += add;
            }
        } else sum += add;
    }
    if (at && *found < 0 && last_pos >= 0) *found = last_pos;
    return sum;
}
} // namespace

void choose(Pool & pool, const float * const * rows, int n, float temp, uint64_t seed, uint64_t pos0, int32_t * out) {
    alignas(64) Best best[NS];
    const float it = temp > 0 ? 1.0f / temp : 0.0f;
    pool.run([&](int t) {
        Best & b = best[(size_t) t]; const int a = t * SL;
        for (int i = 0; i < n; ++i) {
            const float * x = rows[i] + a;
            if (temp > 0) b.id[i] = a + noise_argmax(noise_key(seed, pos0 + (uint64_t) i), x, SL, a, it, &b.v[i]) - a;
            else { int m = 0; for (int j = 1; j < SL; ++j) if (x[j] > x[m]) m = j; b.v[i] = x[m]; b.id[i] = m; }
            b.id[i] += a;
        }
    });
    for (int i = 0; i < n; ++i) { int m = 0; for (int t = 1; t < NS; ++t) if (best[(size_t) t].v[i] > best[(size_t) m].v[i]) m = t; out[i] = best[(size_t) m].id[i]; }
}

int verify_block(Pool & pool, const float * const * p, const float * const * q, const int32_t * draft, int L, float temp, uint64_t key, int32_t * out) {
    const float it = 1.0f / temp;
    const float * row[2][LANE_STEP] = {};
    for (int i = 0; i <= L; ++i) row[0][i] = p[i];
    for (int i = 0; i < L; ++i) row[1][i] = q[i];
    struct alignas(64) Part { double z[2][LANE_STEP], res[LANE_STEP]; float mx[2][LANE_STEP]; };
    alignas(64) Part part[NS];
    pool.run([&](int t) { // log of each row's partition function
        Part & w = part[(size_t) t]; const int a = t * SL;
        for (int k = 0; k < 2; ++k) for (int i = 0; i < L + 1 - k; ++i) {
            const float * x = row[k][i];
            __m256 vm = _mm256_set1_ps(-INFINITY);
            int j = a;
            for (; j + 8 <= a + SL; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + j));
            float m = hmax(vm);
            for (; j < a + SL; ++j) m = std::max(m, x[j]);
            w.mx[k][i] = m; w.z[k][i] = m == -INFINITY ? 0.0 : residual(x, nullptr, it, m, 0.0f, 0.0f, 0.0f, 1.0f, a, a + SL, nullptr, nullptr);
        }
    });
    float gm[2][LANE_STEP]; double lz[2][LANE_STEP], dlz[2][LANE_STEP];
    for (int k = 0; k < 2; ++k) for (int i = 0; i < L + 1 - k; ++i) {
        float m = -INFINITY; for (auto & w : part) m = std::max(m, w.mx[k][i]);
        if (m == -INFINITY) return 0; // empty-mask row: caller handles EOS cleanly
        double z = 0; for (auto & w : part) if (w.z[k][i] > 0) z += w.z[k][i] *= std::exp(((double) w.mx[k][i] - m) * it);
        if (!(z > 0.0)) return 0;
        gm[k][i] = m; dlz[k][i] = std::log(z); lz[k][i] = (double) m * it + dlz[k][i];
        for (auto & w : part) w.z[k][i] /= z;
    }
    double rho[LANE_STEP + 1] = {1.0}, sum[LANE_STEP] = {};
    for (int i = 0; i < L; ++i) {
        if (rho[i] <= 0.0 || row[0][i][draft[i]] == -INFINITY) { rho[i + 1] = 0.0; continue; }
        rho[i + 1] = std::min(rho[i] * std::exp(std::min(((double) row[0][i][draft[i]] - row[1][i][draft[i]]) * it - lz[0][i] + lz[1][i], 50.0)), 1.0);
    }

    const auto uniform = [&] { key = noise_mix(key + kNoiseStep); return noise_uniform(key); };
    int n = L; // the longest accepted prefix, tried from the end; test n == L first to skip Pass 2 when whole block stands
    if (!(uniform() <= rho[L])) {
        pool.run([&](int t) {
            for (int i = 0; i < L; ++i)
                part[(size_t) t].res[i] = rho[i] > 0.0 ? residual(row[0][i], row[1][i], it, gm[0][i], (float) dlz[0][i], gm[1][i], (float) dlz[1][i], (float) rho[i], t * SL, (t + 1) * SL, nullptr, nullptr) : 0.0;
        });
        for (int i = 0; i < L; ++i) for (auto & w : part) sum[i] += w.res[i];
        for (n = L - 1; n > 0; --n) {
            const double h = sum[n] + 1 - rho[n] > 0 ? sum[n] / (sum[n] + 1 - rho[n]) : 1.0;
            if (uniform() <= h) break;
        }
    }
    const bool rest = n < L && sum[n] > 0; // the token after it: from the residual, or from the target when all stood
    const auto w = [&](int s) { return rest ? part[(size_t) s].res[n] : part[(size_t) s].z[0][n]; };
    double tot = 0; for (int s = 0; s < NS; ++s) tot += w(s);
    if (!(tot > 0.0)) return 0;
    double at = uniform() * tot; int s = 0, id = -1;
    for (; s + 1 < NS && at > w(s); ++s) at -= w(s);
    while (s > 0 && !(w(s) > 0)) --s;
    at = std::min(at, w(s) * (1 - 1e-9));
    residual(row[0][n], rest ? row[1][n] : nullptr, it, gm[0][n], (float) dlz[0][n], rest ? gm[1][n] : 0.0f, rest ? (float) dlz[1][n] : 0.0f, rest ? (float) rho[n] : 1.0f, s * SL, (s + 1) * SL, &at, &id);
    if (id < 0) return 0;
    std::copy(draft, draft + n, out); out[n] = id;
    return n + 1;
}

void Suffix::add(int i) { if (i < 3) return; const uint32_t h = hash(&t_[(size_t) i - 3]); prev_[(size_t) i] = head_[h]; head_[h] = i; }
void Suffix::push(int32_t x) { t_.push_back(x); prev_.push_back(-1); add((int) t_.size() - 1); }

int Suffix::sync(const std::vector<int32_t> & t) {
    size_t k = 0; const size_t m = std::min(t.size(), t_.size());
    if (t_.size() <= t.size() && std::equal(t_.end() - (long) std::min<size_t>(64, m), t_.end(), t.begin() + (long) (m - std::min<size_t>(64, m)))) k = m; // grew: the ends agree (checked in full below when they don't)
    else while (k < m && t[k] == t_[k]) ++k;
    if (head_.empty()) head_.assign(1u << BITS, -1);
    if (k < t_.size()) { // cut: undo the newest entries, which sit at the chains' heads
        for (int i = (int) t_.size() - 1; i >= (int) k; --i) if (i >= 3) head_[hash(&t_[(size_t) i - 3])] = prev_[(size_t) i];
        t_.resize(k); prev_.resize(k);
    }
    if (t.size() > t_.capacity()) { t_.reserve(t.size()); prev_.reserve(t.size()); }
    const int known = (int) k;
    for (; k < t.size(); ++k) push(t[k]);
    return known;
}

int Suffix::find(int32_t next, int most, int32_t * out) {
    const int sz = (int) t_.size();
    if (sz < 20) return 0;
    const int32_t q[4] = {t_[(size_t) sz - 3], t_[(size_t) sz - 2], t_[(size_t) sz - 1], next};
    struct { int at, n; } c[CHAIN]; int nc = 0, best = 0, left = CHAIN; // places, newest first, and how many tokens before them agree
    for (int j = head_[hash(q)]; j >= 0 && left-- > 0; j = prev_[(size_t) j]) {
        if (t_[(size_t) j] != next) continue;
        int k = 1;
        while (k < 256 && k <= j && t_[(size_t) (j - k)] == t_[(size_t) (sz - k)]) ++k;
        c[nc] = {j, k}; if (k > c[best].n) best = nc;
        ++nc;
    }
    if (!nc || c[best].n < 20) return 0;
    if (c[best].n < 40) most = std::min(most, 7);
    const auto after = [&](int at, int m) { const int i = at + 1 + m; return i < sz ? t_[(size_t) i] : i == sz ? next : -1; };
    int m = 0;
    for (; m < most; ++m) {
        const int32_t x = after(c[best].at, m); if (x < 0) break;
        bool same = true;
        for (int i = 0; i < nc && same; ++i) if (c[i].n >= 12) { const int32_t y = after(c[i].at, m); same = y < 0 || y == x; }
        if (!same) break;
        out[m] = x;
    }
    return m < 5 ? 0 : m;
}

// Where the frame that begins at b ends; -1: not before n, or it is none.
template <class T> int Frames::end(const T & t, int b, int n) const {
    for (int i = b + 2, tag = i; i < n; ++i) {
        if (i - tag > 24) return -1;
        if (!closes_(t(i))) continue;
        if (i + 2 < n && !(opens_(t(i + 1)) && t(i + 2) == mark_)) return i + 1;
        if (i + 2 >= n) return -1; // another tag may follow
        i += 2; tag = i;
    }
    return -1;
}
void Frames::sync(const std::vector<int32_t> & t, int known) {
    if (mark_ < 0) return;
    if (known < n_) { while (!v_.empty() && v_.back().e + 2 > known) v_.pop_back(); n_ = v_.empty() ? 0 : v_.back().e; }
    const int n = (int) t.size(); const auto at = [&](int i) { return t[(size_t) i]; };
    for (int i = std::max(1, n_); i < n; ++i) {
        if (t[(size_t) i] != mark_ || !opens_(t[(size_t) i - 1])) { n_ = i; continue; } // the last token may be the < of the next mark
        const int e = end(at, i - 1, n);
        if (e < 0) { if (n - i < 200) { n_ = i - 1; return; } n_ = i; continue; } // still open, or no frame at all
        uint64_t h = 1469598103934665603ull; for (int k = i - 1; k < e; ++k) h = (h ^ (uint32_t) t[(size_t) k]) * 1099511628211ull;
        v_.push_back({i - 1, e, v_.empty() ? 0 : v_.back().hash, h}); n_ = i = e; --i;
    }
}
int Frames::next(const std::vector<int32_t> & t, const int32_t * more, int m, int most, int32_t * out) const {
    if (mark_ < 0 || v_.empty() || most < 1) return 0;
    const int nt = (int) t.size(), n = nt + m; const auto at = [&](int i) { return i < nt ? t[(size_t) i] : more[i - nt]; };
    int b = -1; for (int i = std::max(1, n_); i < n; ++i) if (at(i) == mark_ && opens_(at(i - 1))) { const int e = end(at, i - 1, n); if (e < 0) { b = i - 1; break; } return 0; } // a whole frame since: the next round knows it
    if (b < 0 || n - b > 64) return 0;
    int k = 0, seen = 0; // as long as the others allow
    for (size_t u = v_.size(); u-- > 0 && seen < 4 && v_.size() - u <= 64; ) {
        const Frame & f = v_[u]; if (f.before != v_.back().hash || f.e - f.b <= n - b) continue;
        bool same = true; for (int i = 0; i < n - b && same; ++i) same = t[(size_t) (f.b + i)] == at(b + i);
        if (!same) continue;
        const int32_t * x = &t[(size_t) (f.b + n - b)]; const int l = std::min(most, f.e - f.b - (n - b));
        if (!seen++) { k = l; std::copy(x, x + l, out); } else { int i = 0; while (i < k && i < l && x[i] == out[i]) ++i; k = i; }
    }
    return k;
}

} // namespace rx
