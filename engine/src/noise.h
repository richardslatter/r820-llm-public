#pragma once
// Sampling noise as a pure function of (seed, position, token): argmax(logit / T + gumbel) is an exact draw from
// softmax(logit / T), and a draft that adds the same noise to its own logits proposes the same token more often.
#include <cmath>
#include <cstdint>
#include <immintrin.h>

namespace rx {

constexpr uint64_t kNoiseStep = 0x9e3779b97f4a7c15ull;
// gumbel(bits) > 4 only for bits above exp(-exp(-4)) * 2^64 (rounded down): 1.8 % of the tokens
constexpr uint64_t kNoiseRare = 0xfb50000000000000ull;
constexpr double   kNoiseNear = 4.0, kNoiseMax = 37.0; // no gumbel value reaches 37

inline uint64_t noise_mix(uint64_t z) { // SplitMix64's finaliser
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
inline uint64_t noise_key(uint64_t seed, uint64_t pos) { return noise_mix(seed + kNoiseStep * noise_mix(pos + 1)); }
inline uint64_t noise_bits(uint64_t key, int64_t id) { return noise_mix(key + kNoiseStep * ((uint64_t) id + 1)); }
inline double   noise_uniform(uint64_t bits) { return ((double) (bits >> 12) + 0.5) * 0x1p-52; }
inline double   noise_gumbel(uint64_t bits) { return -std::log(-std::log(noise_uniform(bits))); }

// Best of logit(j) * scale + noise(key, id(j)) so far. Hashing is cheap, the two logs are not: they are taken only when
// the token could still win.
struct NoiseBest {
    double value; int index;
    bool offer(int j, double l, uint64_t bits) {
        if (value - l > kNoiseMax || (value - l > kNoiseNear && bits < kNoiseRare)) return false;
        const double v = l + noise_gumbel(bits);
        if (!(v > value)) return false;
        value = v; index = j;
        return true;
    }
};

// index of the largest logits[j] * inv_temp + noise(key, id0 + j); its value in *best
inline int noise_argmax(uint64_t key, const float * logits, int n, int id0, float inv_temp, double * best) {
    int top = 0, j = 0;
    __m256 m = _mm256_set1_ps(logits[0]);
    for (; j + 8 <= n; j += 8) {
        const __m256 v = _mm256_loadu_ps(logits + j);
        if (!_mm256_movemask_ps(_mm256_cmp_ps(v, m, _CMP_GT_OQ))) continue;
        for (int k = j; k < j + 8; ++k) if (logits[k] > logits[top]) top = k;
        m = _mm256_set1_ps(logits[top]);
    }
    for (; j < n; ++j) if (logits[j] > logits[top]) top = j;

    NoiseBest b{(double) logits[top] * inv_temp + noise_gumbel(noise_bits(key, id0 + (int64_t) top)), top};
    // the skip tests of offer() on 8 logits at once, a little below the exact limits
    __m256 far, near;
    const auto limits = [&] {
        const auto below = [&](double d) { const double t = (b.value - d) / inv_temp; return _mm256_set1_ps((float) (t - 1e-3 - 1e-6 * std::fabs(t))); };
        far = below(kNoiseMax); near = below(kNoiseNear);
    };
    j = 0;
    if (inv_temp > 0.0f && std::isfinite(b.value)) {
        limits();
        uint64_t k0 = key + kNoiseStep * ((uint64_t) (int64_t) id0 + 1);
        for (; j + 8 <= n; j += 8, k0 += 8 * kNoiseStep) {
            const __m256 v = _mm256_loadu_ps(logits + j);
            if (!_mm256_movemask_ps(_mm256_cmp_ps(v, far, _CMP_GE_OQ))) continue;
            unsigned hit = (unsigned) _mm256_movemask_ps(_mm256_cmp_ps(v, near, _CMP_GE_OQ));
            uint64_t bits[8];
            for (unsigned k = 0; k < 8; ++k) { bits[k] = noise_mix(k0 + k * kNoiseStep); hit |= (unsigned) (bits[k] >= kNoiseRare) << k; }
            for (; hit; hit &= hit - 1) {
                const int k = __builtin_ctz(hit);
                if (j + k != top && b.offer(j + k, (double) logits[j + k] * inv_temp, bits[k])) limits();
            }
        }
    }
    for (; j < n; ++j) if (j != top) b.offer(j, (double) logits[j] * inv_temp, noise_bits(key, id0 + (int64_t) j));
    if (best) *best = b.value;
    return b.index;
}

} // namespace rx
