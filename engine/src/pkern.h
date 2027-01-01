#pragma once
// The CPU's experts of a prompt: rows of MXFP4 weights times the activations of many tokens. Four blocks of 32 values lie
// interleaved in 4-byte lanes, so a lane of every product belongs to one block and nothing is transposed per token.
#include "kern.h"

namespace rx {

struct PGroup {                 // 128 activations of a token
    int8_t  q[128];             // dword 4*i + b: values 4*i .. 4*i+3 of block b
    float   d[4];               // a scale per block
    int16_t s[8];               // 12 * the sums of pairs, over i: the weights are stored + 12
};
static_assert(sizeof(PGroup) == 160);

// block b (32 floats) of a token's row
inline void pgroup_put(PGroup * row, int block, const float * x) {
    PGroup & g = row[block >> 2]; const int b = block & 3;
    alignas(16) int8_t q[32]; float d; int32_t s12; int16_t s16[2];
    quantise(x, Act{q, &d, &s12, s16}, 0, 1);
    g.d[b] = d;
    const uint32_t * q32 = (const uint32_t *) q;
    uint32_t * dst = (uint32_t *) g.q + b;
    for (int i = 0; i < 8; ++i) dst[4 * i] = q32[i];
    const __m128i m0 = _mm_set1_epi32(0x00000101), m1 = _mm_set1_epi32(0x01010000), one = _mm_set1_epi16(1);
    const __m128i q0 = _mm_load_si128((const __m128i *) q), q1 = _mm_load_si128((const __m128i *) (q + 16));
    const __m128i a0 = _mm_add_epi16(_mm_maddubs_epi16(m0, q0), _mm_maddubs_epi16(m0, q1));
    const __m128i a1 = _mm_add_epi16(_mm_maddubs_epi16(m1, q0), _mm_maddubs_epi16(m1, q1));
    __m128i p = _mm_hadd_epi32(_mm_madd_epi16(a0, one), _mm_madd_epi16(a1, one));
    p = _mm_hadd_epi32(p, p);
    g.s[2 * b] = (int16_t) (12 * _mm_cvtsi128_si32(p));
    g.s[2 * b + 1] = (int16_t) (12 * _mm_extract_epi32(p, 1));
}

// The sums of 2 rows x T tokens over a group. In assembly: the compiler spills the sums and gets half of port 0's rate.
#define RX_T(i, t, a) "vpmaddubsw " #i "*16(%[" #a "]),%%xmm8,%%xmm10\n vpmaddubsw " #i "*16(%[" #a "]),%%xmm9,%%xmm11\n vpaddw %%xmm10,%[s0" #t "],%[s0" #t "]\n vpaddw %%xmm11,%[s1" #t "],%[s1" #t "]\n"
#define RX_W(i) "vmovdqa " #i "*32(%[w]),%%xmm8\n vmovdqa " #i "*32+16(%[w]),%%xmm9\n"
#define RX_0(t, a) "vpmaddubsw (%[" #a "]),%%xmm8,%[s0" #t "]\n vpmaddubsw (%[" #a "]),%%xmm9,%[s1" #t "]\n"
#define RX_8(X) RX_W(0) X##0 RX_W(1) X(1) RX_W(2) X(2) RX_W(3) X(3) RX_W(4) X(4) RX_W(5) X(5) RX_W(6) X(6) RX_W(7) X(7)
#define RX_T1(i) RX_T(i, 0, a0)
#define RX_T10 RX_0(0, a0)
#define RX_T2(i) RX_T1(i) RX_T(i, 1, a1)
#define RX_T20 RX_T10 RX_0(1, a1)
#define RX_T3(i) RX_T2(i) RX_T(i, 2, a2)
#define RX_T30 RX_T20 RX_0(2, a2)
#define RX_T4(i) RX_T3(i) RX_T(i, 3, a3)
#define RX_T40 RX_T30 RX_0(3, a3)
#define RX_OUT(t) [s0##t] "=&x"(s[0][t]), [s1##t] "=&x"(s[1][t])
template <int T>
inline __attribute__((always_inline)) void fp4_tile(const __m128i * w, __m256 e, const PGroup * const * a, int g, __m256 * acc) { // w: [8][2 rows]
    __m128i s[2][T];
    const PGroup * a0 = a[0] + g; [[maybe_unused]] const PGroup * a1 = T > 1 ? a[1] + g : a0, * a2 = T > 2 ? a[2] + g : a0, * a3 = T > 3 ? a[3] + g : a0;
    if constexpr (T == 1) asm(RX_8(RX_T1) : RX_OUT(0) : [w] "r"(w), [a0] "r"(a0), "m"(*a0), "m"(*(const __m128i (*)[16]) w) : "xmm8", "xmm9", "xmm10", "xmm11");
    if constexpr (T == 2) asm(RX_8(RX_T2) : RX_OUT(0), RX_OUT(1) : [w] "r"(w), [a0] "r"(a0), [a1] "r"(a1), "m"(*a0), "m"(*a1), "m"(*(const __m128i (*)[16]) w) : "xmm8", "xmm9", "xmm10", "xmm11");
    if constexpr (T == 3) asm(RX_8(RX_T3) : RX_OUT(0), RX_OUT(1), RX_OUT(2) : [w] "r"(w), [a0] "r"(a0), [a1] "r"(a1), [a2] "r"(a2), "m"(*a0), "m"(*a1), "m"(*a2), "m"(*(const __m128i (*)[16]) w) : "xmm8", "xmm9", "xmm10", "xmm11");
    if constexpr (T == 4) asm(RX_8(RX_T4) : RX_OUT(0), RX_OUT(1), RX_OUT(2), RX_OUT(3) : [w] "r"(w), [a0] "r"(a0), [a1] "r"(a1), [a2] "r"(a2), [a3] "r"(a3), "m"(*a0), "m"(*a1), "m"(*a2), "m"(*a3), "m"(*(const __m128i (*)[16]) w) : "xmm8", "xmm9", "xmm10", "xmm11");
    const __m128i one = _mm_set1_epi16(1);
    for (int t = 0; t < T; ++t) { // the sums wrap in 16 bits; without the offset they fit
        const __m128i c = _mm_load_si128((const __m128i *) a[t][g].s);
        const __m256i v = join(_mm_madd_epi16(_mm_sub_epi16(s[0][t], c), one), _mm_madd_epi16(_mm_sub_epi16(s[1][t], c), one));
        acc[t] = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_mul_ps(e, _mm256_broadcast_ps((const __m128 *) a[t][g].d))));
    }
}

// two rows' weights of a group, + 12, interleaved; returns the exponents as scales
template <bool PACKED>
inline __m256 fp4_open(const char * row, size_t stride, int head, int g, int ahead, __m128i * w) {
    const __m128i values = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0), m4 = _mm_set1_epi8(0x0f);
    __m128i e4[2];
    for (int k = 0; k < 2; ++k) {
        const char * p = row + (size_t) k * stride, * x;
        if constexpr (PACKED) {
            int e; memcpy(&e, p, 4);
            e4[k] = _mm_shuffle_epi8(_mm_cvtsi32_si128(e), _mm_cvtsi32_si128((int) kFp4Sel.v[((const uint8_t *) p)[4 + g]]));
            x = p + head + 64 * g;
        } else {
            x = p + 68 * g;
            e4[k] = _mm_cvtsi32_si128((int) ((uint32_t) (uint8_t) x[0] | (uint32_t) (uint8_t) x[17] << 8 | (uint32_t) (uint8_t) x[34] << 16 | (uint32_t) (uint8_t) x[51] << 24));
        }
        _mm_prefetch(x + ahead, _MM_HINT_T0);
        const auto ld = [&](int b) { return _mm_loadu_si128((const __m128i *) (PACKED ? x + 16 * b : x + 17 * b + 1)); };
        const __m128i a0 = ld(0), a1 = ld(1), a2 = ld(2), a3 = ld(3);
        const __m128i l0 = _mm_unpacklo_epi32(a0, a1), h0 = _mm_unpackhi_epi32(a0, a1), l1 = _mm_unpacklo_epi32(a2, a3), h1 = _mm_unpackhi_epi32(a2, a3);
        const __m128i y[4] = {_mm_unpacklo_epi64(l0, l1), _mm_unpackhi_epi64(l0, l1), _mm_unpacklo_epi64(h0, h1), _mm_unpackhi_epi64(h0, h1)};
        for (int i = 0; i < 4; ++i) { w[2 * i + k] = _mm_shuffle_epi8(values, _mm_and_si128(y[i], m4)); w[2 * (i + 4) + k] = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(y[i], 4), m4)); }
    }
    return _mm256_castsi256_ps(join(_mm_slli_epi32(_mm_cvtepu8_epi32(e4[0]), 23), _mm_slli_epi32(_mm_cvtepu8_epi32(e4[1]), 23)));
}

// out[t * ld + r] = row r . a[t], for nrow rows (even, at most 64) of n weights and nt tokens. Blocks of a few groups keep the
// activations in L1 over all rows.
template <bool PACKED>
inline void fp4_many_t(const char * row, size_t stride, int nrow, int n, const PGroup * const * a, int nt, float * out, int ld) {
    constexpr int TB = 16; // tokens at a time
    const int ng = n / 128, head = (int) fp4p_head(n);
    for (int t0 = 0; t0 < nt; t0 += TB, a += TB, out += (size_t) TB * (size_t) ld) {
        const int m = std::min(TB, nt - t0), kb = m > 8 ? 4 : m > 2 ? 8 : ng;
        __m256 acc[32][TB];
        for (int r = 0; r < nrow / 2; ++r) for (int t = 0; t < m; ++t) acc[r][t] = _mm256_setzero_ps();
        for (int g0 = 0; g0 < ng; g0 += kb) for (int r = 0; r < nrow / 2; ++r) for (int g = g0; g < std::min(ng, g0 + kb); ++g) {
            __m128i w[16];
            const __m256 e = fp4_open<PACKED>(row + stride * (size_t) (2 * r), stride, head, g, kb == ng ? (int) (2 * stride) : 64 * kb, w);
            int t = 0;
            for (; t + 4 <= m; t += 4) fp4_tile<4>(w, e, a + t, g, acc[r] + t);
            if (m - t == 3) fp4_tile<3>(w, e, a + t, g, acc[r] + t); else if (m - t == 2) fp4_tile<2>(w, e, a + t, g, acc[r] + t); else if (m - t == 1) fp4_tile<1>(w, e, a + t, g, acc[r] + t);
        }
        for (int r = 0; r < nrow / 2; ++r) for (int t = 0; t < m; ++t) { // both rows' sums
            const __m128 h = _mm_hadd_ps(_mm256_castps256_ps128(acc[r][t]), _mm256_extractf128_ps(acc[r][t], 1));
            _mm_storel_pi((__m64 *) (out + (size_t) t * (size_t) ld + 2 * r), _mm_mul_ps(_mm_hadd_ps(h, h), _mm_set1_ps(0.5f)));
        }
    }
}
inline void fp4_many(const Fp4Rows & m, int r0, int nrow, int n, const PGroup * const * a, int nt, float * out, int ld) {
    const char * p = m.p + m.stride * (size_t) r0;
    if (m.packed) fp4_many_t<true>(p, m.stride, nrow, n, a, nt, out, ld); else fp4_many_t<false>(p, m.stride, nrow, n, a, nt, out, ld);
}

inline float up22(float m) { uint32_t u; const float d = m * (1.0f / 127.0f); memcpy(&u, &d, 4); u = (u + 3) & ~3u; float o; memcpy(&o, &u, 4); return o; } // 22 bits, see prompt.cu
inline void d4_put(const float * v, char * dst) { // 128 values as the card wants them: 4 scales, 128 int8
    float * d = (float *) dst; int8_t * q = (int8_t *) dst + 16;
    for (int b = 0; b < 4; ++b, v += 32, q += 32) {
        const __m256 s = _mm256_set1_ps(-0.0f); __m256 m = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) m = _mm256_max_ps(m, _mm256_andnot_ps(s, _mm256_loadu_ps(v + i)));
        d[b] = up22(hmax(m)); const __m256 k = _mm256_set1_ps(d[b] > 1e-37f ? 1.0f / d[b] : 0.0f);
        if (!(d[b] > 1e-37f)) d[b] = 0.0f;
        const auto cv = [&](int i) { const __m256i x = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + i), k)); return _mm_packs_epi32(_mm256_castsi256_si128(x), _mm256_extractf128_si256(x, 1)); };
        _mm_storeu_si128((__m128i *) q, _mm_packs_epi16(cv(0), cv(8))); _mm_storeu_si128((__m128i *) (q + 16), _mm_packs_epi16(cv(16), cv(24)));
    }
}

} // namespace rx
