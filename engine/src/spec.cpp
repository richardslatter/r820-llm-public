#include "spec.h"
#include "vmath.h"
#include <algorithm>
#include <numeric>

namespace rx {

namespace {
constexpr int NS = N_THREAD, SL = N_VOCAB / N_THREAD; // a slice a thread; not a multiple of 8
struct alignas(64) Best { double v[MAX_STEP]; int32_t id[MAX_STEP]; };

// sum over [a, z) of max(rho*exp(p/T - lp) - exp(q/T - lq), 0), or of exp(p/T - lp) without q. With at: the first index whose
// running sum reaches *at
double residual(const float * p, const float * q, float it, float lp, float lq, float rho, int a, int z, const double * at, int * found) {
    double sum = 0;
    const __m256 vit = _mm256_set1_ps(it), vlp = _mm256_set1_ps(lp), vlq = _mm256_set1_ps(lq), vrho = _mm256_set1_ps(rho), vzero = _mm256_setzero_ps();
    int j = a;
    for (; j + 8 <= z; j += 8) {
        __m256 r = _mm256_mul_ps(vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(p + j), vit), vlp)), vrho);
        if (q) r = _mm256_max_ps(_mm256_sub_ps(r, vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(q + j), vit), vlq))), vzero);
        const __m256d d = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(r)), _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1)));
        alignas(32) double e[4]; _mm256_store_pd(e, d); const double add = (e[0] + e[1]) + (e[2] + e[3]);
        if (at && sum + add >= *at) {
            alignas(32) float v[8]; _mm256_store_ps(v, r);
            for (int k = 0; k < 8; ++k) { sum += v[k]; if (v[k] > 0) *found = j + k; if (sum >= *at && v[k] > 0) return sum; }
            if (*found >= 0) return sum; // rounding kept the sum short: the last positive one
            continue;
        }
        sum += add;
    }
    if (j < z) {
        const int m = z - j;
        alignas(32) float x[8], y[8], v[8];
        for (int k = 0; k < 8; ++k) { x[k] = k < m ? p[j + k] : -INFINITY; y[k] = q && k < m ? q[j + k] : -INFINITY; }
        __m256 r = _mm256_mul_ps(vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_load_ps(x), vit), vlp)), vrho);
        if (q) r = _mm256_max_ps(_mm256_sub_ps(r, vexp(_mm256_sub_ps(_mm256_mul_ps(_mm256_load_ps(y), vit), vlq))), vzero);
        const __m256d d = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(r)), _mm256_cvtps_pd(_mm256_extractf128_ps(r, 1)));
        alignas(32) double e[4]; _mm256_store_pd(e, d); const double add = (e[0] + e[1]) + (e[2] + e[3]);
        if (at && sum + add >= *at) {
            _mm256_store_ps(v, r);
            for (int k = 0; k < m; ++k) { sum += v[k]; if (v[k] > 0) *found = j + k; if (sum >= *at && v[k] > 0) return sum; }
            if (*found >= 0) return sum;
        } else sum += add;
    }
    return sum;
}
} // namespace

void choose(Pool & pool, const float * const * rows, int n, float temp, uint64_t seed, uint64_t pos0, int32_t * out) {
    std::vector<Best> best(NS);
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
    const float * row[2][MAX_STEP] = {};
    for (int i = 0; i <= L; ++i) row[0][i] = p[i];
    for (int i = 0; i < L; ++i) row[1][i] = q[i];
    struct alignas(64) Part { double z[2][MAX_STEP], res[MAX_STEP]; float mx[2][MAX_STEP]; };
    std::vector<Part> part(NS);
    pool.run([&](int t) { // log of each row's partition function
        Part & w = part[(size_t) t]; const int a = t * SL;
        for (int k = 0; k < 2; ++k) for (int i = 0; i < L + 1 - k; ++i) {
            const float * x = row[k][i];
            __m256 vm = _mm256_set1_ps(-INFINITY);
            int j = a;
            for (; j + 8 <= a + SL; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(x + j));
            float m = hmax(vm);
            for (; j < a + SL; ++j) m = std::max(m, x[j]);
            w.mx[k][i] = m * it; w.z[k][i] = m == -INFINITY ? 0.0 : residual(x, nullptr, it, m * it, 0, 1, a, a + SL, nullptr, nullptr);
        }
    });
    double lz[2][MAX_STEP];
    for (int k = 0; k < 2; ++k) for (int i = 0; i < L + 1 - k; ++i) {
        float m = -INFINITY; for (auto & w : part) m = std::max(m, w.mx[k][i]);
        double z = 0; for (auto & w : part) if (w.z[k][i] > 0) z += w.z[k][i] *= std::exp((double) w.mx[k][i] - m);
        lz[k][i] = m + std::log(z);
        for (auto & w : part) w.z[k][i] /= z;
    }
    double rho[MAX_STEP + 1] = {1.0}, sum[MAX_STEP] = {};
    for (int i = 0; i < L; ++i) rho[i + 1] = std::min(rho[i] * std::exp(std::min(((double) row[0][i][draft[i]] - row[1][i][draft[i]]) * it - lz[0][i] + lz[1][i], 50.0)), 1.0);

    const auto uniform = [&] { key = noise_mix(key + kNoiseStep); return noise_uniform(key); };
    int n = L; // the longest accepted prefix, tried from the end; test n == L first to skip Pass 2 when whole block stands
    if (!(uniform() <= rho[L])) {
        pool.run([&](int t) { for (int i = 0; i < L; ++i) part[(size_t) t].res[i] = residual(row[0][i], row[1][i], it, (float) lz[0][i], (float) lz[1][i], (float) rho[i], t * SL, (t + 1) * SL, nullptr, nullptr); });
        for (int i = 0; i < L; ++i) for (auto & w : part) sum[i] += w.res[i];
        for (n = L - 1; n > 0; --n) {
            const double h = sum[n] + 1 - rho[n] > 0 ? sum[n] / (sum[n] + 1 - rho[n]) : 1.0;
            if (uniform() <= h) break;
        }
    }
    const bool rest = n < L && sum[n] > 0; // the token after it: from the residual, or from the target when all stood
    const auto w = [&](int s) { return rest ? part[(size_t) s].res[n] : part[(size_t) s].z[0][n]; };
    double tot = 0; for (int s = 0; s < NS; ++s) tot += w(s);
    double at = uniform() * tot; int s = 0, id = -1;
    for (; s + 1 < NS && at > w(s); ++s) at -= w(s);
    while (s > 0 && !(w(s) > 0)) --s;
    at = std::min(at, w(s) * (1 - 1e-9));
    residual(row[0][n], rest ? row[1][n] : nullptr, it, (float) lz[0][n], rest ? (float) lz[1][n] : 0, rest ? (float) rho[n] : 1, s * SL, (s + 1) * SL, &at, &id);
    if (id < 0) return 0;
    std::copy(draft, draft + n, out); out[n] = id;
    return n + 1;
}

void Suffix::add(int i) { if (i < 3) return; const uint32_t h = hash(&t_[(size_t) i - 3]); prev_[(size_t) i] = head_[h]; head_[h] = i; }
void Suffix::push(int32_t x) { t_.push_back(x); prev_.push_back(-1); add((int) t_.size() - 1); }

void Suffix::sync(const std::vector<int32_t> & t) {
    size_t k = 0; const size_t m = std::min(t.size(), t_.size());
    if (t_.size() <= t.size() && std::equal(t_.end() - (long) std::min<size_t>(64, m), t_.end(), t.begin() + (long) (m - std::min<size_t>(64, m)))) k = m; // grew: the ends agree (checked in full below when they don't)
    else while (k < m && t[k] == t_[k]) ++k;
    if (head_.empty()) head_.assign(1u << BITS, -1);
    if (k < t_.size()) { // cut: undo the newest entries, which sit at the chains' heads
        for (int i = (int) t_.size() - 1; i >= (int) k; --i) if (i >= 3) head_[hash(&t_[(size_t) i - 3])] = prev_[(size_t) i];
        t_.resize(k); prev_.resize(k);
    }
    for (; k < t.size(); ++k) push(t[k]);
}

int Suffix::find(int32_t next, int least, int most, int32_t * out) {
    const int n = (int) t_.size() + 1;
    if (n < least + 1 || n < 5) return 0;
    push(next);
    int best = 0, at = -1, left = CHAIN;
    for (int j = prev_[(size_t) n - 1]; j >= 0 && left-- > 0; j = prev_[(size_t) j]) {
        int k = 0; while (k < 256 && k <= j && t_[(size_t) (j - k)] == t_[(size_t) (n - 1 - k)]) ++k;
        if (k > best) { best = k; at = j; if (k == 256) break; }
    }
    int m = 0;
    if (best >= least) while (m < most && at + 1 + m < n && t_[(size_t) (at + 1 + m)] >= 0) { out[m] = t_[(size_t) (at + 1 + m)]; ++m; }
    head_[hash(&t_[(size_t) n - 4])] = prev_[(size_t) n - 1]; t_.pop_back(); prev_.pop_back(); // `next` is not held yet
    return m;
}

} // namespace rx
