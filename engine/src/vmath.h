#pragma once
// Vector maths for Sandy Bridge: 256-bit floats, 128-bit integers, no FMA, no F16C.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

namespace rx {

inline __m256i join(__m128i lo, __m128i hi) { return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1); }

inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}
inline float hsum(__m128 a) {
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}
inline float hmax(__m256 v) {
    __m128 a = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_max_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_max_ss(a, _mm_movehdup_ps(a)));
}

// exp, relative error < 2e-7; 0 below -87.3, clamped above 88
inline __m256 vexp(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.33654f);
    const __m256 under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    x = _mm256_min_ps(_mm256_max_ps(x, lo), _mm256_set1_ps(88.0f));
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_sub_ps(x, _mm256_mul_ps(n, _mm256_set1_ps(0.693359375f)));
    r = _mm256_add_ps(r, _mm256_mul_ps(n, _mm256_set1_ps(2.12194440e-4f)));
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    const auto step = [&](float c) { p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c)); };
    step(1.3981999507e-3f); step(8.3333457213e-3f); step(4.1665795894e-2f); step(1.6666665459e-1f); step(5.0000001201e-1f);
    p = _mm256_add_ps(_mm256_mul_ps(_mm256_mul_ps(p, r), r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    const __m256i in = _mm256_cvtps_epi32(n);
    const __m128i bias = _mm_set1_epi32(127);
    const __m128i a = _mm_slli_epi32(_mm_add_epi32(_mm256_castsi256_si128(in), bias), 23);
    const __m128i b = _mm_slli_epi32(_mm_add_epi32(_mm256_extractf128_si256(in, 1), bias), 23);
    return _mm256_andnot_ps(under, _mm256_mul_ps(p, _mm256_castsi256_ps(join(a, b))));
}

inline __m256 vsilu(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(x, _mm256_add_ps(one, vexp(_mm256_xor_ps(x, _mm256_set1_ps(-0.0f)))));
}

// ln, relative error < 2e-7 for normal x > 0
inline __m256 vlog(__m256 x) {
    const __m256i ix = _mm256_castps_si256(x);
    const __m128i off = _mm_set1_epi32(0x3f3504f3), m23 = _mm_set1_epi32((int) 0xff800000);
    const auto part = [&](__m128i v, __m128i & e) { v = _mm_sub_epi32(v, off); e = _mm_srai_epi32(v, 23); return _mm_add_epi32(_mm_andnot_si128(m23, v), off); };
    __m128i e0, e1; const __m128i m0 = part(_mm256_castsi256_si128(ix), e0), m1 = part(_mm256_extractf128_si256(ix, 1), e1);
    const __m256 r = _mm256_sub_ps(_mm256_castsi256_ps(join(m0, m1)), _mm256_set1_ps(1.0f)), e = _mm256_cvtepi32_ps(join(e0, e1)), z = _mm256_mul_ps(r, r);
    __m256 p = _mm256_set1_ps(7.0376836292e-2f);
    const auto step = [&](float c) { p = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(c)); };
    step(-1.1514610310e-1f); step(1.1676998740e-1f); step(-1.2420140846e-1f); step(1.4249322787e-1f); step(-1.6668057665e-1f); step(2.0000714765e-1f); step(-2.4999993993e-1f); step(3.3333331174e-1f);
    p = _mm256_mul_ps(_mm256_mul_ps(p, r), z);
    p = _mm256_add_ps(p, _mm256_mul_ps(e, _mm256_set1_ps(-2.12194440e-4f)));
    p = _mm256_sub_ps(p, _mm256_mul_ps(z, _mm256_set1_ps(0.5f)));
    return _mm256_add_ps(_mm256_add_ps(r, p), _mm256_mul_ps(e, _mm256_set1_ps(0.693359375f)));
}
// sqrt(ln(1 + e^x)); below -16 ln(1 + y) = y to float precision
inline __m256 vsqrt_softplus(__m256 x) {
    const __m256 y = vexp(_mm256_min_ps(x, _mm256_set1_ps(30.0f))), one = _mm256_set1_ps(1.0f), s = _mm256_add_ps(one, y);
    // the rounding of 1 + y is put back: ln(1+y) = ln(s) + (y - (s-1))/s
    const __m256 l = _mm256_add_ps(vlog(s), _mm256_div_ps(_mm256_sub_ps(y, _mm256_sub_ps(s, one)), s));
    return _mm256_sqrt_ps(_mm256_blendv_ps(l, x, _mm256_cmp_ps(x, _mm256_set1_ps(30.0f), _CMP_GT_OQ)));
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float sqrt_softplus(float x) { return std::sqrt(x > 20.0f ? x : std::log1p(std::exp(x))); }

// eight int16 -> float
inline __m256 cvt_i16(const int16_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p);
    return _mm256_cvtepi32_ps(join(_mm_cvtepi16_epi32(v), _mm_cvtepi16_epi32(_mm_srli_si128(v, 8))));
}
inline uint16_t to_bf16(float x) { uint32_t u; memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + (u >> 16 & 1)) >> 16); } // to the nearest, ties to even
inline __m256 cvt_bf16(const uint16_t * p) {
    const __m128i v = _mm_loadu_si128((const __m128i *) p), z = _mm_setzero_si128();
    return _mm256_castsi256_ps(join(_mm_unpacklo_epi16(z, v), _mm_unpackhi_epi16(z, v)));
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000) << 16, m = h & 0x7fff;
    float f;
    if (m < 0x0400) { f = (float) m * 5.9604644775390625e-08f; uint32_t u; memcpy(&u, &f, 4); u |= s; memcpy(&f, &u, 4); return f; }
    const uint32_t u = s | (m >= 0x7c00 ? 0x7f800000u | (m & 0x3ff) << 13 : (m << 13) + (112u << 23));
    memcpy(&f, &u, 4);
    return f;
}

inline float sum_sq(const float * x, int n) { // n % 8 == 0
    __m256 s = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) { const __m256 v = _mm256_loadu_ps(x + i); s = _mm256_add_ps(s, _mm256_mul_ps(v, v)); }
    return hsum(s);
}

// a row of floats as int16 with one scale (n % 8 == 0): absolute error max|x| / 65534
inline float to_i16(const float * x, int16_t * q, int n) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 m = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x + i)));
    const float mx = hmax(m);
    if (!(mx > 1e-35f)) { memset(q, 0, (size_t) n * 2); return 0.0f; }
    const float d = mx / 32767.0f;
    const __m256 id = _mm256_set1_ps(1.0f / d);
    for (int i = 0; i < n; i += 8) {
        const __m256i v = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), id));
        _mm_storeu_si128((__m128i *) (q + i), _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extractf128_si256(v, 1)));
    }
    return d;
}

} // namespace rx
