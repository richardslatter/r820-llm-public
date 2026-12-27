#pragma once
// CPU kernels: quantised activations and the matrix rows they meet. Every kernel takes B tokens (1..8) at once.
#include "config.h"
#include "vmath.h"
#include <cstdlib>

namespace rx {

// ---- activations: int8 with a scale per 32 -------------------------------------------------------------------------
struct Act {
    int8_t  * q;    // n
    float   * d;    // n/32
    int32_t * s12;  // n/32: 12 * sum of the block (the expert kernels store weights + 12)
    int16_t * s16;  // n/16: sums of 16 (the Q6 kernel stores weights + 32)
};
constexpr size_t act_bytes(int n) { return ((size_t) n + (size_t) n / 32 * 8 + (size_t) n / 16 * 2 + 63) & ~(size_t) 63; }
inline Act act_at(void * p, int n) { char * c = (char *) p; return { (int8_t *) c, (float *) (c + n), (int32_t *) (c + n + n / 32 * 4), (int16_t *) (c + n + n / 32 * 8) }; }

// blocks [b0, b1) of 32 from x (x[0] is column 0)
inline void quantise(const float * x, const Act & a, int b0, int b1) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m128i one8 = _mm_set1_epi8(1), one16 = _mm_set1_epi16(1);
    for (int b = b0; b < b1; ++b) {
        const float * p = x + 32 * b;
        const __m256 v0 = _mm256_loadu_ps(p), v1 = _mm256_loadu_ps(p + 8), v2 = _mm256_loadu_ps(p + 16), v3 = _mm256_loadu_ps(p + 24);
        const float mx = hmax(_mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
                                            _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3))));
        const float d = mx * (1.0f / 127.0f), id = d > 1e-37f ? 1.0f / d : 0.0f;
        const __m256 k = _mm256_set1_ps(id);
        const auto cv = [&](__m256 v) { const __m256i i = _mm256_cvtps_epi32(_mm256_mul_ps(v, k)); return _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extractf128_si256(i, 1)); };
        const __m128i q0 = _mm_packs_epi16(cv(v0), cv(v1)), q1 = _mm_packs_epi16(cv(v2), cv(v3));
        _mm_storeu_si128((__m128i *) (a.q + 32 * b), q0);
        _mm_storeu_si128((__m128i *) (a.q + 32 * b + 16), q1);
        a.d[b] = id > 0.0f ? d : 0.0f;
        __m128i s = _mm_hadd_epi32(_mm_madd_epi16(_mm_maddubs_epi16(one8, q0), one16), _mm_madd_epi16(_mm_maddubs_epi16(one8, q1), one16));
        s = _mm_hadd_epi32(s, s);
        const int h0 = _mm_cvtsi128_si32(s), h1 = _mm_extract_epi32(s, 1);
        a.s16[2 * b] = (int16_t) h0; a.s16[2 * b + 1] = (int16_t) h1;
        a.s12[b] = 12 * (h0 + h1);
    }
}

// [sum(a), sum(b), sum(c), sum(d)]
inline __m128i sum4(__m128i a, __m128i b, __m128i c, __m128i d) {
    const __m128i x = _mm_add_epi32(_mm_unpacklo_epi32(a, b), _mm_unpackhi_epi32(a, b));
    const __m128i y = _mm_add_epi32(_mm_unpacklo_epi32(c, d), _mm_unpackhi_epi32(c, d));
    return _mm_add_epi32(_mm_unpacklo_epi64(x, y), _mm_unpackhi_epi64(x, y));
}

// ---- Q6_K weights, repacked: a row is float d[nb] (padded to 16 bytes), then per 256 weights ql[128] qh[64] scale[16] ----
constexpr size_t q6_head(int n) { return ((size_t) n / 256 * 4 + 15) & ~(size_t) 15; }
constexpr size_t q6_row(int n) { return q6_head(n) + (size_t) n / 256 * 208; }

inline void q6_pack_row(const char * src, char * dst, int n) { // src: n/256 blocks of ql[128] qh[64] scales[16] fp16
    float * d = (float *) dst; dst += q6_head(n);
    for (int b = 0; b < n / 256; ++b, src += 210, dst += 208) {
        memcpy(dst, src, 208);
        uint16_t h; memcpy(&h, src + 208, 2);
        d[b] = f16_to_f32(h);
    }
}

// out[b][r] for rows r of `row`, stride bytes apart
template <int B>
inline void q6_rows(const char * row, size_t stride, int nrow, int n, const Act * a, float * const * out) {
    const int nb = n / 256;
    const size_t head = q6_head(n);
    const __m128i m4 = _mm_set1_epi8(0x0f), m30 = _mm_set1_epi8(0x30);
    for (int r = 0; r < nrow; ++r, row += stride) {
        const float * dw = (const float *) row;
        const char * p = row + head;
        __m128 acc[B];
        for (int b = 0; b < B; ++b) acc[b] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i, p += 208) {
            const __m128i sc = _mm_load_si128((const __m128i *) (p + 192));
            const __m128 dwi = _mm_set1_ps(dw[i]);
            for (int h = 0; h < 2; ++h) {
                const __m128i * ql = (const __m128i *) (p + 64 * h), * qh = (const __m128i *) (p + 128 + 32 * h);
                const __m128i sch = _mm_cvtepi8_epi16(h ? _mm_srli_si128(sc, 8) : sc);
                const __m128i h0 = _mm_load_si128(qh), h1 = _mm_load_si128(qh + 1);
                const __m128i q0 = _mm_load_si128(ql), q1 = _mm_load_si128(ql + 1), q2 = _mm_load_si128(ql + 2), q3 = _mm_load_si128(ql + 3);
                const __m128i lo = _mm_unpacklo_epi16(sch, sch), hi = _mm_unpackhi_epi16(sch, sch);
                const __m128i sv0 = _mm_unpacklo_epi32(lo, lo), sv1 = _mm_unpackhi_epi32(lo, lo);
                const __m128i sv2 = _mm_unpacklo_epi32(hi, hi), sv3 = _mm_unpackhi_epi32(hi, hi);
                const __m128i sc32 = _mm_slli_epi16(sch, 5);
                const int g = 8 * (2 * i + h);
                if constexpr (B == 1) {
                    const int8_t * y = a[0].q + 16 * g;
                    const __m128i u0 = _mm_or_si128(_mm_and_si128(q0, m4), _mm_and_si128(_mm_slli_epi16(h0, 4), m30));
                    const __m128i u1 = _mm_or_si128(_mm_and_si128(q1, m4), _mm_and_si128(_mm_slli_epi16(h1, 4), m30));
                    const __m128i t0 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(u0, _mm_load_si128((const __m128i *) y)),
                                                                     _mm_maddubs_epi16(u1, _mm_load_si128((const __m128i *) (y + 16)))), sv0);
                    const __m128i u2 = _mm_or_si128(_mm_and_si128(q2, m4), _mm_and_si128(_mm_slli_epi16(h0, 2), m30));
                    const __m128i u3 = _mm_or_si128(_mm_and_si128(q3, m4), _mm_and_si128(_mm_slli_epi16(h1, 2), m30));
                    const __m128i t1 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(u2, _mm_load_si128((const __m128i *) (y + 32))),
                                                                     _mm_maddubs_epi16(u3, _mm_load_si128((const __m128i *) (y + 48)))), sv1);
                    const __m128i u4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, 4), m4), _mm_and_si128(h0, m30));
                    const __m128i u5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, 4), m4), _mm_and_si128(h1, m30));
                    const __m128i t2 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(u4, _mm_load_si128((const __m128i *) (y + 64))),
                                                                     _mm_maddubs_epi16(u5, _mm_load_si128((const __m128i *) (y + 80)))), sv2);
                    const __m128i u6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q2, 4), m4), _mm_and_si128(_mm_srli_epi16(h0, 2), m30));
                    const __m128i u7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q3, 4), m4), _mm_and_si128(_mm_srli_epi16(h1, 2), m30));
                    const __m128i t3 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(u6, _mm_load_si128((const __m128i *) (y + 96))),
                                                                     _mm_maddubs_epi16(u7, _mm_load_si128((const __m128i *) (y + 112)))), sv3);
                    const __m128i s = _mm_sub_epi32(sum4(t0, t1, t2, t3),
                                                    _mm_madd_epi16(sc32, _mm_loadu_si128((const __m128i *) (a[0].s16 + g))));
                    acc[0] = _mm_add_ps(acc[0], _mm_mul_ps(_mm_mul_ps(dwi, _mm_loadu_ps(a[0].d + g / 2)), _mm_cvtepi32_ps(s)));
                } else {
                    alignas(16) __m128i uw[8], sv[4];
                    uw[0] = _mm_or_si128(_mm_and_si128(q0, m4), _mm_and_si128(_mm_slli_epi16(h0, 4), m30));
                    uw[1] = _mm_or_si128(_mm_and_si128(q1, m4), _mm_and_si128(_mm_slli_epi16(h1, 4), m30));
                    uw[2] = _mm_or_si128(_mm_and_si128(q2, m4), _mm_and_si128(_mm_slli_epi16(h0, 2), m30));
                    uw[3] = _mm_or_si128(_mm_and_si128(q3, m4), _mm_and_si128(_mm_slli_epi16(h1, 2), m30));
                    uw[4] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q0, 4), m4), _mm_and_si128(h0, m30));
                    uw[5] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q1, 4), m4), _mm_and_si128(h1, m30));
                    uw[6] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q2, 4), m4), _mm_and_si128(_mm_srli_epi16(h0, 2), m30));
                    uw[7] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q3, 4), m4), _mm_and_si128(_mm_srli_epi16(h1, 2), m30));
                    sv[0] = sv0; sv[1] = sv1; sv[2] = sv2; sv[3] = sv3;
                    for (int b = 0; b < B; ++b) {
                        const int8_t * y = a[b].q + 16 * g;
                        const __m128i t0 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(uw[0], _mm_load_si128((const __m128i *) y)),
                                                                         _mm_maddubs_epi16(uw[1], _mm_load_si128((const __m128i *) (y + 16)))), sv[0]);
                        const __m128i t1 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(uw[2], _mm_load_si128((const __m128i *) (y + 32))),
                                                                         _mm_maddubs_epi16(uw[3], _mm_load_si128((const __m128i *) (y + 48)))), sv[1]);
                        const __m128i t2 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(uw[4], _mm_load_si128((const __m128i *) (y + 64))),
                                                                         _mm_maddubs_epi16(uw[5], _mm_load_si128((const __m128i *) (y + 80)))), sv[2]);
                        const __m128i t3 = _mm_madd_epi16(_mm_hadd_epi16(_mm_maddubs_epi16(uw[6], _mm_load_si128((const __m128i *) (y + 96))),
                                                                         _mm_maddubs_epi16(uw[7], _mm_load_si128((const __m128i *) (y + 112)))), sv[3]);
                        const __m128i s = _mm_sub_epi32(sum4(t0, t1, t2, t3),
                                                        _mm_madd_epi16(sc32, _mm_loadu_si128((const __m128i *) (a[b].s16 + g))));
                        acc[b] = _mm_add_ps(acc[b], _mm_mul_ps(_mm_mul_ps(dwi, _mm_loadu_ps(a[b].d + g / 2)), _mm_cvtepi32_ps(s)));
                    }
                }
            }
        }
        for (int b = 0; b < B; ++b) out[b][r] = hsum(acc[b]);
    }
}

// ---- Q8 weights (router, small projections): a row is float d[n/32] (n % 128 == 0), then int8[n] ----
constexpr size_t q8_row(int n) { return (size_t) n / 32 * 4 + (size_t) n; }

inline void q8_pack_row(const float * x, char * dst, int n) {
    float * d = (float *) dst; int8_t * q = (int8_t *) (dst + n / 32 * 4);
    for (int b = 0; b < n / 32; ++b) {
        float m = 0; for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[32 * b + i]));
        d[b] = m / 127.0f;
        for (int i = 0; i < 32; ++i) q[32 * b + i] = (int8_t) (m > 0 ? std::lrint(x[32 * b + i] / d[b]) : 0);
    }
}

template <int B>
inline void q8_rows(const char * row, size_t stride, int nrow, int n, const Act * a, float * const * out) {
    const int ng = n / 128;
    const __m128i ones = _mm_set1_epi16(1);
    for (int r = 0; r < nrow; ++r, row += stride) {
        const float * dw = (const float *) row;
        const __m128i * w = (const __m128i *) (row + n / 32 * 4);
        __m128 acc[B];
        for (int b = 0; b < B; ++b) acc[b] = _mm_setzero_ps();
        for (int g = 0; g < ng; ++g) {
            const __m128 d = _mm_loadu_ps(dw + 4 * g);
            if constexpr (B == 1) {
                __m128i t[4];
                const __m128i * y = (const __m128i *) (a[0].q + 128 * g);
                for (int k = 0; k < 4; ++k) {
                    const __m128i w0 = _mm_loadu_si128(w + 8 * g + 2 * k), w1 = _mm_loadu_si128(w + 8 * g + 2 * k + 1);
                    t[k] = _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w0), _mm_sign_epi8(_mm_load_si128(y + 2 * k), w0)), ones),
                                         _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w1), _mm_sign_epi8(_mm_load_si128(y + 2 * k + 1), w1)), ones));
                }
                acc[0] = _mm_add_ps(acc[0], _mm_mul_ps(_mm_mul_ps(d, _mm_loadu_ps(a[0].d + 4 * g)), _mm_cvtepi32_ps(sum4(t[0], t[1], t[2], t[3]))));
            } else {
                alignas(16) __m128i uw[8];
                for (int k = 0; k < 8; ++k) uw[k] = _mm_abs_epi8(_mm_loadu_si128(w + 8 * g + k));
                for (int b = 0; b < B; ++b) {
                    const __m128i * y = (const __m128i *) (a[b].q + 128 * g);
                    __m128i t0, t1, t2, t3;
                    const auto blk = [&](int k) {
                        const __m128i w0 = _mm_loadu_si128(w + 8 * g + 2 * k), w1 = _mm_loadu_si128(w + 8 * g + 2 * k + 1);
                        return _mm_add_epi32(_mm_madd_epi16(_mm_maddubs_epi16(uw[2 * k], _mm_sign_epi8(_mm_load_si128(y + 2 * k), w0)), ones),
                                             _mm_madd_epi16(_mm_maddubs_epi16(uw[2 * k + 1], _mm_sign_epi8(_mm_load_si128(y + 2 * k + 1), w1)), ones));
                    };
                    t0 = blk(0); t1 = blk(1); t2 = blk(2); t3 = blk(3);
                    acc[b] = _mm_add_ps(acc[b], _mm_mul_ps(_mm_mul_ps(d, _mm_loadu_ps(a[b].d + 4 * g)), _mm_cvtepi32_ps(sum4(t0, t1, t2, t3))));
                }
            }
        }
        for (int b = 0; b < B; ++b) out[b][r] = hsum(acc[b]);
    }
}

// ---- experts ----------------------------------------------------------------------------------------------------------
// Packed row of n weights: 4 exponents, n/128 code bytes, padded to 16; then n/2 bytes of nibbles. A quarter of a matrix
// without the mark at its end holds plain MXFP4 rows: per 32 weights an exponent and 16 bytes of nibbles.
constexpr size_t fp4p_head(int n) { return ((size_t) (4 + n / 128) + 15) & ~(size_t) 15; }
constexpr size_t fp4p_row(int n) { return fp4p_head(n) + (size_t) n / 2; }
constexpr size_t fp4_row(int n) { return (size_t) n / 32 * 17; }
inline bool fp4_packed(const char * quarter, size_t bytes) {
    static const uint8_t mark[16] = {0x9d, 'M', 'X', 'F', 'P', '4', 'P', 0x01, 0xe7, 0x3a, 0x51, 0xc6, 0x0b, 0x84, 0xf2, 0x6d};
    return memcmp(quarter + bytes - 16, mark, 16) == 0;
}

struct Fp4Rows { const char * p; size_t stride; bool packed; };
inline Fp4Rows fp4_rows_fast(const char * tensor, int n, int m, int e, int node, bool pk) {
    const size_t quarter = fp4_row(n) * (size_t) (m / N_NODE);
    return { tensor + quarter * (size_t) (N_NODE * e + node), pk ? fp4p_row(n) : fp4_row(n), pk };
}
// the rows of quarter `node` of expert e in a tensor of n-weight rows, m rows an expert
inline Fp4Rows fp4_rows(const char * tensor, int n, int m, int e, int node) {
    const size_t quarter = fp4_row(n) * (size_t) (m / N_NODE);
    const char * q = tensor + quarter * (size_t) (N_NODE * e + node);
    const bool pk = fp4_packed(q, quarter);
    return { q, pk ? fp4p_row(n) : fp4_row(n), pk };
}

struct Fp4SelLut {
    uint32_t v[256];
    constexpr Fp4SelLut() : v{} {
        for (uint32_t c = 0; c < 256; ++c)
            v[c] = (c & 3u) | ((c & 12u) << 6) | ((c & 48u) << 12) | ((c & 192u) << 18);
    }
};
inline constexpr Fp4SelLut kFp4Sel{};

template <int B, bool PACKED>
inline void fp4_rows_t(const char * row, size_t stride, int nrow, int n, const Act * a, float * const * out) {
    const int ng = n / 128;
    const __m128i values = _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0); // 2 * value + 12
    const __m128i m4 = _mm_set1_epi8(0x0f), ones = _mm_set1_epi16(1);
    for (int r = 0; r < nrow; ++r, row += stride) {
        __m128i exps = _mm_setzero_si128();
        const uint8_t * codes = nullptr;
        const char * nib = row;
        if constexpr (PACKED) {
            int e; memcpy(&e, row, 4); exps = _mm_cvtsi32_si128(e);
            codes = (const uint8_t *) row + 4;
            nib = row + fp4p_head(n);
        }
        __m128 acc[B];
        for (int b = 0; b < B; ++b) acc[b] = _mm_setzero_ps();
        for (int g = 0; g < ng; ++g) {
            __m128i e4;
            const char * x;
            if constexpr (PACKED) {
                e4 = _mm_shuffle_epi8(exps, _mm_cvtsi32_si128((int) kFp4Sel.v[codes[g]]));
                x = nib + 64 * g;
            } else {
                x = nib + 68 * g;
                e4 = _mm_cvtsi32_si128((int) ((uint32_t) (uint8_t) x[0] | (uint32_t) (uint8_t) x[17] << 8 | (uint32_t) (uint8_t) x[34] << 16 | (uint32_t) (uint8_t) x[51] << 24));
            }
            const __m128 dw = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu8_epi32(e4), 23));
            if constexpr (B == 1) {
                const __m128i * y = (const __m128i *) (a[0].q + 128 * g);
                const auto pair16 = [&](int k) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) (PACKED ? x + 16 * k : x + 17 * k + 1));
                    const __m128i u0 = _mm_shuffle_epi8(values, _mm_and_si128(q, m4));
                    const __m128i u1 = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                    return _mm_add_epi16(_mm_maddubs_epi16(u0, _mm_load_si128(y + 2 * k)), _mm_maddubs_epi16(u1, _mm_load_si128(y + 2 * k + 1)));
                };
                const __m128i d01 = _mm_madd_epi16(_mm_hadd_epi16(pair16(0), pair16(1)), ones);
                const __m128i d23 = _mm_madd_epi16(_mm_hadd_epi16(pair16(2), pair16(3)), ones);
                const __m128i s = _mm_sub_epi32(_mm_hadd_epi32(d01, d23), _mm_loadu_si128((const __m128i *) (a[0].s12 + 4 * g)));
                acc[0] = _mm_add_ps(acc[0], _mm_mul_ps(_mm_mul_ps(dw, _mm_loadu_ps(a[0].d + 4 * g)), _mm_cvtepi32_ps(s)));
            } else {
                alignas(16) __m128i uw[8];
                for (int k = 0; k < 4; ++k) {
                    const __m128i q = _mm_loadu_si128((const __m128i *) (PACKED ? x + 16 * k : x + 17 * k + 1));
                    uw[2 * k]     = _mm_shuffle_epi8(values, _mm_and_si128(q, m4));
                    uw[2 * k + 1] = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                }
                for (int b = 0; b < B; ++b) {
                    const __m128i * y = (const __m128i *) (a[b].q + 128 * g);
                    const __m128i s0 = _mm_add_epi16(_mm_maddubs_epi16(uw[0], _mm_load_si128(y)),     _mm_maddubs_epi16(uw[1], _mm_load_si128(y + 1)));
                    const __m128i s1 = _mm_add_epi16(_mm_maddubs_epi16(uw[2], _mm_load_si128(y + 2)), _mm_maddubs_epi16(uw[3], _mm_load_si128(y + 3)));
                    const __m128i d01 = _mm_madd_epi16(_mm_hadd_epi16(s0, s1), ones);
                    const __m128i s2 = _mm_add_epi16(_mm_maddubs_epi16(uw[4], _mm_load_si128(y + 4)), _mm_maddubs_epi16(uw[5], _mm_load_si128(y + 5)));
                    const __m128i s3 = _mm_add_epi16(_mm_maddubs_epi16(uw[6], _mm_load_si128(y + 6)), _mm_maddubs_epi16(uw[7], _mm_load_si128(y + 7)));
                    const __m128i d23 = _mm_madd_epi16(_mm_hadd_epi16(s2, s3), ones);
                    const __m128i s = _mm_sub_epi32(_mm_hadd_epi32(d01, d23), _mm_loadu_si128((const __m128i *) (a[b].s12 + 4 * g)));
                    acc[b] = _mm_add_ps(acc[b], _mm_mul_ps(_mm_mul_ps(dw, _mm_loadu_ps(a[b].d + 4 * g)), _mm_cvtepi32_ps(s)));
                }
            }
        }
        for (int b = 0; b < B; ++b) out[b][r] = 0.5f * hsum(acc[b]);
    }
}

// calls f<B>() for a run-time token count
#define RX_BY_COUNT(b, call) \
    switch (b) { \
        case 1: { constexpr int NB = 1; call; break; } case 2: { constexpr int NB = 2; call; break; } \
        case 3: { constexpr int NB = 3; call; break; } case 4: { constexpr int NB = 4; call; break; } \
        case 5: { constexpr int NB = 5; call; break; } case 6: { constexpr int NB = 6; call; break; } \
        case 7: { constexpr int NB = 7; call; break; } case 8: { constexpr int NB = 8; call; break; } \
        default: abort(); }

inline void q6_mul(int B, const char * row, size_t stride, int nrow, int n, const Act * a, float * const * out) { RX_BY_COUNT(B, q6_rows<NB>(row, stride, nrow, n, a, out)) }
inline void q8_mul(int B, const char * row, size_t stride, int nrow, int n, const Act * a, float * const * out) { RX_BY_COUNT(B, q8_rows<NB>(row, stride, nrow, n, a, out)) }
inline void fp4_mul(int B, const Fp4Rows & m, int r0, int nrow, int n, const Act * a, float * const * out) {
    const char * p = m.p + m.stride * (size_t) r0;
    if (m.packed) { RX_BY_COUNT(B, (fp4_rows_t<NB, true>(p, m.stride, nrow, n, a, out))) } else { RX_BY_COUNT(B, (fp4_rows_t<NB, false>(p, m.stride, nrow, n, a, out))) }
}

// ---- attention over int16 K rows ----------------------------------------------------------------------------------------
inline void k_to_f32(const int16_t * k, float d, float * out, int n) {
    const __m256 s = _mm256_set1_ps(d);
    for (int i = 0; i < n; i += 8) _mm256_store_ps(out + i, _mm256_mul_ps(cvt_i16(k + i), s));
}
// the same while `next`, a row needed soon, comes in from memory
inline void k_to_f32(const int16_t * k, float d, float * out, int n, const int16_t * next) {
    const __m256 s = _mm256_set1_ps(d);
    for (int i = 0; i < n; i += 32) {
        _mm_prefetch((const char *) (next + i), _MM_HINT_T0);
        for (int j = i; j < i + 32; j += 8) _mm256_store_ps(out + j, _mm256_mul_ps(cvt_i16(k + j), s));
    }
}

// s[0..3] = k_i . q over n dims, k_i = k + i*n
inline void dot4(const float * k, const float * q, int n, float * s) {
    __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
    for (int i = 0; i < n; i += 8) {
        const __m256 v = _mm256_load_ps(q + i);
        a = _mm256_add_ps(a, _mm256_mul_ps(v, _mm256_load_ps(k + i)));
        b = _mm256_add_ps(b, _mm256_mul_ps(v, _mm256_load_ps(k + n + i)));
        c = _mm256_add_ps(c, _mm256_mul_ps(v, _mm256_load_ps(k + 2 * n + i)));
        d = _mm256_add_ps(d, _mm256_mul_ps(v, _mm256_load_ps(k + 3 * n + i)));
    }
    const __m256 x = _mm256_hadd_ps(_mm256_hadd_ps(a, b), _mm256_hadd_ps(c, d));
    _mm_storeu_ps(s, _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)));
}
inline float dot1(const float * k, const float * q, int n) {
    __m256 a = _mm256_setzero_ps();
    for (int i = 0; i < n; i += 8) a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_load_ps(q + i), _mm256_load_ps(k + i)));
    return hsum(a);
}
// y += sum_i w[i] * v_i, v_i = v + i*n
inline void mad4(const float * v, const float * w, int n, float * y) {
    const __m256 a = _mm256_set1_ps(w[0]), b = _mm256_set1_ps(w[1]), c = _mm256_set1_ps(w[2]), d = _mm256_set1_ps(w[3]);
    for (int i = 0; i < n; i += 8) {
        const __m256 l = _mm256_add_ps(_mm256_mul_ps(a, _mm256_load_ps(v + i)), _mm256_mul_ps(b, _mm256_load_ps(v + n + i)));
        const __m256 r = _mm256_add_ps(_mm256_mul_ps(c, _mm256_load_ps(v + 2 * n + i)), _mm256_mul_ps(d, _mm256_load_ps(v + 3 * n + i)));
        _mm256_store_ps(y + i, _mm256_add_ps(_mm256_load_ps(y + i), _mm256_add_ps(l, r)));
    }
}
inline void mad8(const float * v, const float * w, int n, float * y) { // eight rows for one load and store of y
    const __m256 a = _mm256_set1_ps(w[0]), b = _mm256_set1_ps(w[1]), c = _mm256_set1_ps(w[2]), d = _mm256_set1_ps(w[3]);
    const __m256 e = _mm256_set1_ps(w[4]), f = _mm256_set1_ps(w[5]), g = _mm256_set1_ps(w[6]), h = _mm256_set1_ps(w[7]);
    for (int i = 0; i < n; i += 8) {
        const float * p = v + i, * q = v + 4 * n + i;
        const __m256 l = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a, _mm256_load_ps(p)), _mm256_mul_ps(b, _mm256_load_ps(p + n))), _mm256_add_ps(_mm256_mul_ps(c, _mm256_load_ps(p + 2 * n)), _mm256_mul_ps(d, _mm256_load_ps(p + 3 * n))));
        const __m256 r = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(e, _mm256_load_ps(q)), _mm256_mul_ps(f, _mm256_load_ps(q + n))), _mm256_add_ps(_mm256_mul_ps(g, _mm256_load_ps(q + 2 * n)), _mm256_mul_ps(h, _mm256_load_ps(q + 3 * n))));
        _mm256_store_ps(y + i, _mm256_add_ps(_mm256_load_ps(y + i), _mm256_add_ps(l, r)));
    }
}
inline void mad1(const float * v, float w, int n, float * y) {
    const __m256 a = _mm256_set1_ps(w);
    for (int i = 0; i < n; i += 8) _mm256_store_ps(y + i, _mm256_add_ps(_mm256_load_ps(y + i), _mm256_mul_ps(a, _mm256_load_ps(v + i))));
}
inline void mad4p(const float * v0, const float * v1, const float * v2, const float * v3, const float * w, int n, float * y) {
    const __m256 a = _mm256_set1_ps(w[0]), b = _mm256_set1_ps(w[1]), c = _mm256_set1_ps(w[2]), d = _mm256_set1_ps(w[3]);
    for (int i = 0; i < n; i += 8) {
        const __m256 l = _mm256_add_ps(_mm256_mul_ps(a, _mm256_load_ps(v0 + i)), _mm256_mul_ps(b, _mm256_load_ps(v1 + i)));
        const __m256 r = _mm256_add_ps(_mm256_mul_ps(c, _mm256_load_ps(v2 + i)), _mm256_mul_ps(d, _mm256_load_ps(v3 + i)));
        _mm256_store_ps(y + i, _mm256_add_ps(_mm256_load_ps(y + i), _mm256_add_ps(l, r)));
    }
}

// ---- rope on pairs ------------------------------------------------------------------------------------------------------
struct Rope { float c[ROT / 2], s[ROT / 2]; };
Rope rope_at(int64_t pos, bool yarn);
inline void rope_apply(const Rope & r, float * x /* the 64 rotated dims */, bool back = false) {
    for (int i = 0; i < ROT / 2; ++i) {
        const float a = x[2 * i], b = x[2 * i + 1], c = r.c[i], s = back ? -r.s[i] : r.s[i];
        x[2 * i] = a * c - b * s; x[2 * i + 1] = a * s + b * c;
    }
}

} // namespace rx
