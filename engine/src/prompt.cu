// The card's kernels for prompts: tiles of int8 dot products over up to 2048 tokens, attention over each query's own list
// of rows, the index search, and the streams' steps between them.
#include "prompt_gpu.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <atomic>
#include <mutex>
#include <utility>
#include <vector>

using namespace rx;
#define DEV static __device__ __forceinline__

namespace {

// Sums of int8 products become floats without a conversion: seeded with MI they are the float MF + sum. Exact as long as
// the sum is under 2^22 and the scale it is multiplied by has 22 significant bits (fscale).
constexpr int MI = 0x4B400000; constexpr float MF = 12582912.f;
struct Mix { float pre[S], post[S], c[S * S]; };

DEV float fscale(float m) { return __uint_as_float((__float_as_uint(m * (1.f / 127.f)) + 3) & ~3u); }
DEV int pack4(float4 v, float id) { // rounded to nearest: the low byte of v * id + MF
    const uint32_t a = __float_as_uint(fmaf(v.x, id, MF)), b = __float_as_uint(fmaf(v.y, id, MF)), c = __float_as_uint(fmaf(v.z, id, MF)), d = __float_as_uint(fmaf(v.w, id, MF));
    return (int) __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410);
}
DEV float amax4(float4 v) { return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))); }
DEV float warp_max(float m) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    return m;
}
DEV float warp_sum(float m) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m += __shfl_xor_sync(~0u, m, o);
    return m;
}
DEV void quant128(float4 v, int * dst) { // a warp, 4 values a lane
    const int lane = threadIdx.x & 31;
    float m = amax4(v);
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    const float d = fscale(m);
    dst[4 + lane] = pack4(v, d > 0.f ? 1.f / d : 0.f);
    if ((lane & 7) == 0) ((float *) dst)[lane >> 3] = d;
}
DEV void fine128(float4 v, int * hi, int * lo) { // the same with 15 bits: v = 128 * hi + lo in two D4s, multiplied one after the other
    const int lane = threadIdx.x & 31; float m = amax4(v);
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    const float d = __uint_as_float((__float_as_uint(m * (1.f / 16256.f)) + 3) & ~3u), id = d > 0.f ? 1.f / d : 0.f;
    const int a = __float2int_rn(v.x * id), b = __float2int_rn(v.y * id), c = __float2int_rn(v.z * id), e = __float2int_rn(v.w * id), A = (a + 64) >> 7, B = (b + 64) >> 7, C = (c + 64) >> 7, F = (e + 64) >> 7;
    const auto pack = [](int a, int b, int c, int d) { return (int) __byte_perm(__byte_perm(a, b, 0x0040), __byte_perm(c, d, 0x0040), 0x5410); };
    hi[4 + lane] = pack(A, B, C, F); lo[4 + lane] = pack(a - A * 128, b - B * 128, c - C * 128, e - F * 128);
    if ((lane & 7) == 0) { ((float *) hi)[lane >> 3] = 128.f * d; ((float *) lo)[lane >> 3] = d; }
}
DEV float2 turn(const float * rope, int i, float2 v, bool back) { // pair i of the 32
    const float c = rope[i], s = back ? -rope[32 + i] : rope[32 + i];
    return make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}
DEV float4 turn4(const float * rope, int i, float4 v, bool back) { const float2 a = turn(rope, i, make_float2(v.x, v.y), back), b = turn(rope, i + 1, make_float2(v.z, v.w), back); return make_float4(a.x, a.y, b.x, b.y); }
DEV int2 pair16(float4 v, float id) { // four int16
    const uint32_t a = __float2int_rn(v.x * id), b = __float2int_rn(v.y * id), c = __float2int_rn(v.z * id), d = __float2int_rn(v.w * id);
    return make_int2((int) (a & 0xffff | b << 16), (int) (c & 0xffff | d << 16));
}

// ---- matrix times many tokens ----
struct Mul {
    const char * w;                                         // left rows, `stride` bytes apart
    const int * y; const int * yi;                          // right rows, `step` ints apart; or listed
    float * d; const int * oi; const float * ow;            // out[column * ld + row]; or added, weighted, to column oi[..]
    int stride, step, ld, m, k, n; bool add;                // add: to what is there
    int wz, yz; long long dz;                               // per z: bytes, ints, floats
};
DEV int2 lut4(uint32_t q) { // 16 nibbles -> their values, doubled, as int8
    const uint32_t v0 = 0x03020100, v1 = 0x0C080604, v2 = 0xFDFEFF00, v3 = 0xF4F8FAFC, mask = 0x32103210 | ((q & 0x88888888) >> 1);
    const uint32_t a = __byte_perm(__byte_perm(v0, v1, q), __byte_perm(v2, v3, q), mask), b = __byte_perm(__byte_perm(v0, v1, q >> 16), __byte_perm(v2, v3, q >> 16), mask >> 16);
    return make_int2(__byte_perm(a, b, 0x6420), __byte_perm(a, b, 0x7531));
}

// The products of a tile, from shared memory: R rows x T columns a thread. A warp's lanes are 8 row groups x 4 column groups.
// Split R into RB-row chunks so registers stay inside launch_bounds without spilling to local memory.
template <int R, int T, int RB = (R < 4 ? R : 4)>
DEV void tile32(const int * xs, int xst, int rl, const int * ys, int tl, int b, bool xscale, float (& acc)[R][T]) {
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += RB) {
        int4 x0[RB], x1[RB]; float sx[RB], cx[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const int * p = xs + (rl + 8 * (r0 + r)) * xst; const int o = xscale ? 4 : 0;
            x0[r] = *(const int4 *) (p + o + 8 * b); x1[r] = *(const int4 *) (p + o + 4 + 8 * b);
            if (xscale) { sx[r] = __int_as_float(p[b]); cx[r] = -sx[r] * MF; }
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const int * p = ys + (tl + 4 * t) * D4; const int4 y0 = *(const int4 *) (p + 4 + 8 * b), y1 = *(const int4 *) (p + 8 + 8 * b); const float dy = __int_as_float(p[b]);
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                int s = MI;
                s = __dp4a(x0[r].x, y0.x, s); s = __dp4a(x0[r].y, y0.y, s); s = __dp4a(x0[r].z, y0.z, s); s = __dp4a(x0[r].w, y0.w, s);
                s = __dp4a(x1[r].x, y1.x, s); s = __dp4a(x1[r].y, y1.y, s); s = __dp4a(x1[r].z, y1.z, s); s = __dp4a(x1[r].w, y1.w, s);
                acc[r0 + r][t] = fmaf(dy, xscale ? fmaf(sx[r], __int_as_float(s), cx[r]) : __int_as_float(s) - MF, acc[r0 + r][t]);
            }
        }
    }
}

// F 0: D4 rows, 1: packed MXFP4. WR x WT warps. Blocks: rows, columns, z
template <int F, int R, int T, int WR, int WT, int MINB>
__global__ void __launch_bounds__(32 * WR * WT, MINB) k_mul(const Mul a) {
    constexpr int NT = 32 * WR * WT, BM = WR * 8 * R, BN = WT * 4 * T, XN = F ? BM * 4 : BM * 9, XP = (XN + NT - 1) / NT, YP = (BN * 9 + NT - 1) / NT;
    __shared__ __align__(16) int xs[BM * D4], ys[BN * D4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nc = a.k / 128, z = blockIdx.z;
    const int row0 = blockIdx.x * BM, tok0 = blockIdx.y * BN, m = a.m;
    if (row0 >= m) return;
    const int rl = (warp % WR) * 8 * R + (lane & 7), tl = (warp / WR) * 4 * T + (lane >> 3), hd = (4 + nc + 15) & ~15;
    const char * const W = a.w + (long long) z * a.wz; const int * const Y = a.y + (long long) z * a.yz;
    float acc[R][T];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
    const char * xsrc[XP]; const int * ysrc[YP]; int4 xr[XP], yr[YP]; uint32_t xe[XP], xc[XP];
#pragma unroll
    for (int p = 0; p < XP; ++p) {
        const int i = tid + NT * p, r = row0 + (F ? i >> 2 : i / 9);
        xsrc[p] = i < XN && r < m ? W + (long long) r * a.stride : nullptr;
        xr[p] = make_int4(0, 0, 0, 0); xe[p] = F && xsrc[p] ? *(const uint32_t *) xsrc[p] : 0; xc[p] = 0;
    }
#pragma unroll
    for (int p = 0; p < YP; ++p) { const int i = tid + NT * p, t = tok0 + i / 9; ysrc[p] = i < BN * 9 && t < a.n ? Y + (long long) (a.yi ? a.yi[t] : t) * a.step + i % 9 * 4 : nullptr; yr[p] = make_int4(0, 0, 0, 0); }
    const auto load = [&](int c) { // the next 128 inputs, into registers while the last ones are multiplied
#pragma unroll
        for (int p = 0; p < XP; ++p) if (xsrc[p]) {
            const int i = tid + NT * p;
            if (F) { xr[p] = *(const int4 *) (xsrc[p] + hd + 64 * c + 16 * (i & 3)); xc[p] = *(const uint8_t *) (xsrc[p] + 4 + c); }
            else xr[p] = *(const int4 *) (xsrc[p] + 144 * c + 16 * (i % 9));
        }
#pragma unroll
        for (int p = 0; p < YP; ++p) if (ysrc[p]) yr[p] = *(const int4 *) (ysrc[p] + D4 * c);
    };
    load(0);
    for (int c = 0; c < nc; ++c) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < XP; ++p) {
            const int i = tid + NT * p;
            if (i >= XN) break;
            if (F) {
                const int r = i >> 2, u = i & 3; int * o = xs + r * D4 + 4 + 8 * u;
                const int2 q = lut4(xr[p].x), s = lut4(xr[p].y), t = lut4(xr[p].z), v = lut4(xr[p].w);
                *(int4 *) o = make_int4(q.x, s.x, t.x, v.x); *(int4 *) (o + 4) = make_int4(q.y, s.y, t.y, v.y);
                ((float *) xs)[r * D4 + u] = 0.5f * __int_as_float((int) (((xe[p] >> 8 * ((xc[p] >> 2 * u) & 3)) & 0xff) << 23));
            } else ((int4 *) xs)[i] = xr[p];
        }
#pragma unroll
        for (int p = 0; p < YP; ++p) { const int i = tid + NT * p; if (i < BN * 9) ((int4 *) ys)[i] = yr[p]; }
        __syncthreads();
        if (c + 1 < nc) load(c + 1);
#pragma unroll 1
        for (int b = 0; b < 4; ++b) tile32<R, T>(xs, D4, rl, ys, tl, b, true, acc);
    }
    float * const O = a.d + (long long) z * a.dz;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const int tk = tok0 + tl + 4 * t;
        if (tk >= a.n) continue;
        float * const o = O + (long long) (a.oi ? a.oi[tk] : tk) * a.ld; const float w = a.ow ? a.ow[tk] : 0.f;
#pragma unroll
        for (int r = 0; r < R; ++r) { const int row = row0 + rl + 8 * r; if (row < m) o[row] = a.ow ? fmaf(w, acc[r][t], o[row]) : a.add ? o[row] + acc[r][t] : acc[r][t]; }
    }
}

// ---- the streams ----
struct Col { float * R; const float * y, * yc; const Mix * mp; Mix * mn; const float4 * fn; const float * nw, * hc; int * xq; int n; };
// 16 tokens a block, two a warp, a column a lane; 32 columns at a time. Mix sits in shared memory so registers fit 2 blocks/SM.
template <bool POST, bool CPU, bool PRE>
__global__ void __launch_bounds__(256, 2) k_col(const Col a) {
    __shared__ __align__(16) float4 sf[MIX * 32]; // [output][column]: four streams
    __shared__ __align__(16) Mix smix[16];
    const int tid = threadIdx.x, lane = tid & 31, wt = (tid >> 5) * 2, t0 = blockIdx.x * 16 + wt;
    for (int i = tid; i < 16 * (int) (sizeof(Mix) / 4); i += 256) {
        const int m_idx = i / (int) (sizeof(Mix) / 4), f_idx = i % (int) (sizeof(Mix) / 4);
        ((float *) &smix[m_idx])[f_idx] = ((const float *) (a.mp + min(blockIdx.x * 16 + m_idx, a.n - 1)))[f_idx];
    }
    __syncthreads();
    float sm[2][MIX], sr[2] = {0.f, 0.f}, sx[2] = {0.f, 0.f};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
        for (int i = 0; i < MIX; ++i) sm[t][i] = 0.f;
    }
    float4 f[3]; float w = 0.f, in[2][S], y[2] = {0.f, 0.f};
    const auto load = [&](int k) { // the next columns, on their way while the last ones are worked on
        if (PRE) {
#pragma unroll
            for (int i = 0; i < 3; ++i) f[i] = a.fn[k * MIX * 32 + tid + 256 * i];
            w = a.nw[k * 32 + lane];
        }
#pragma unroll
        for (int t = 0; t < 2; ++t) if (t0 + t < a.n) {
            const float * R = a.R + ((long long) (t0 + t) * S * E + k * 32 + lane);
#pragma unroll
            for (int j = 0; j < S; ++j) in[t][j] = R[j * E];
            if (POST) { y[t] = a.y[(long long) (t0 + t) * E + k * 32 + lane]; if (CPU) y[t] += a.yc[((long long) k * a.n + t0 + t) * 32 + lane]; }
        }
    };
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int j = 0; j < S; ++j) in[t][j] = 0.f;
    load(0);
    for (int k = 0; k < E / 32; ++k) {
        float r[2][S]; const float nw = w;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const Mix & mt = smix[wt + t];
#pragma unroll
            for (int i = 0; i < S; ++i) r[t][i] = POST ? mt.post[i] * y[t] + (mt.c[i] * in[t][0] + mt.c[S + i] * in[t][1] + mt.c[2 * S + i] * in[t][2] + mt.c[3 * S + i] * in[t][3]) : in[t][i];
            if (POST && t0 + t < a.n)
#pragma unroll
                for (int i = 0; i < S; ++i) a.R[((long long) (t0 + t) * S + i) * E + k * 32 + lane] = r[t][i];
        }
        if (PRE) {
            __syncthreads();
#pragma unroll
            for (int i = 0; i < 3; ++i) sf[tid + 256 * i] = f[i];
            __syncthreads();
        }
        if (k + 1 < E / 32) load(k + 1);
        if (PRE) {
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const Mix & mt = smix[wt + t];
                const float v = mt.pre[0] * r[t][0] + mt.pre[1] * r[t][1] + mt.pre[2] * r[t][2] + mt.pre[3] * r[t][3];
                sx[t] += v * v; sr[t] += r[t][0] * r[t][0] + r[t][1] * r[t][1] + r[t][2] * r[t][2] + r[t][3] * r[t][3];
                const float x = v * nw, d = fscale(warp_max(fabsf(x)));
                if (t0 + t < a.n) {
                    int * o = a.xq + ((long long) (t0 + t) * (E / 128) + (k >> 2)) * D4;
                    ((char *) (o + 4))[(k & 3) * 32 + lane] = (char) __float_as_int(fmaf(x, d > 0.f ? 1.f / d : 0.f, MF));
                    if (lane == 0) ((float *) o)[k & 3] = d;
                }
            }
#pragma unroll
            for (int i = 0; i < MIX; ++i) {
                const float4 g = sf[i * 32 + lane];
#pragma unroll
                for (int t = 0; t < 2; ++t) sm[t][i] = fmaf(g.w, r[t][3], fmaf(g.z, r[t][2], fmaf(g.y, r[t][1], fmaf(g.x, r[t][0], sm[t][i]))));
            }
        }
    }
    if (!PRE) return;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const float rn = 1.f / sqrtf(warp_sum(sr[t]) / (S * E) + NORM_EPS), cx = 1.f / sqrtf(warp_sum(sx[t]) / E + NORM_EPS);
        float s[MIX];
#pragma unroll
        for (int i = 0; i < MIX; ++i) s[i] = warp_sum(sm[t][i]) * rn;
        if (t0 + t >= a.n) continue;
        for (int i = lane; i < E / 32; i += 32) ((float *) a.xq)[((long long) (t0 + t) * (E / 128) + (i >> 2)) * D4 + (i & 3)] *= cx;
        if (lane) continue;
        Mix m; const float * base = a.hc + 3;
#pragma unroll
        for (int i = 0; i < S; ++i) { m.pre[i] = 1.f / (1.f + expf(-(s[i] * a.hc[0] + base[i]))) + HC_EPS; m.post[i] = 2.f / (1.f + expf(-(s[S + i] * a.hc[1] + base[S + i]))); }
        float q[S][S];
#pragma unroll
        for (int r = 0; r < S; ++r) {
            float mx = -INFINITY, sum = 0.f;
#pragma unroll
            for (int j = 0; j < S; ++j) { q[r][j] = s[2 * S + r * S + j] * a.hc[2] + base[2 * S + r * S + j]; mx = fmaxf(mx, q[r][j]); }
#pragma unroll
            for (int j = 0; j < S; ++j) { q[r][j] = expf(q[r][j] - mx); sum += q[r][j]; }
#pragma unroll
            for (int j = 0; j < S; ++j) q[r][j] = q[r][j] / sum + HC_EPS;
        }
        const auto cols = [&] {
#pragma unroll
            for (int j = 0; j < S; ++j) { const float k = 1.f / (HC_EPS + q[0][j] + q[1][j] + q[2][j] + q[3][j]);
#pragma unroll
                for (int r = 0; r < S; ++r) q[r][j] *= k; }
        };
        cols();
        for (int i = 0; i < 19; ++i) {
#pragma unroll
            for (int r = 0; r < S; ++r) { const float k = 1.f / (HC_EPS + q[r][0] + q[r][1] + q[r][2] + q[r][3]);
#pragma unroll
                for (int j = 0; j < S; ++j) q[r][j] *= k; }
            cols();
        }
#pragma unroll
        for (int i = 0; i < S * S; ++i) m.c[i] = q[i >> 2][i & 3];
        a.mn[t0 + t] = m;
    }
}

__global__ void k_embed(const uint16_t * src, float * R, Mix * m, int n) { // a block a token
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = __uint_as_float((uint32_t) src[(long long) t * E + i] << 16);
#pragma unroll
        for (int j = 0; j < S; ++j) R[((long long) t * S + j) * E + i] = v;
    }
    if (threadIdx.x == 0) { Mix z = {}; z.pre[0] = 1.f; m[t] = z; }
}

__global__ void k_ropes(float * out, long long pos0) { // cos and sin of 32 pairs, plain and YaRN
    const double base = 160000.0, orig = 65536.0, fs = 1.0 / 16, pi = 3.14159265358979323846;
    const long long pos = pos0 + blockIdx.x; const int i = threadIdx.x & 31, y = threadIdx.x >> 5;
    const double lo = floor(ROT * log(orig / (32 * 2 * pi)) / (2 * log(base))), hi = ceil(ROT * log(orig / (2 * pi)) / (2 * log(base)));
    const double r = 1 - fmin(1.0, fmax(0.0, (i - lo) / fmax(0.001, hi - lo)));
    const double f = y ? pow(base, -2.0 * i / ROT) * (fs * (1 - r) + r) : pow(10000.0, -2.0 * i / ROT), a = (double) pos * f;
    float * o = out + ((long long) blockIdx.x * 2 + y) * ROT;
    o[i] = (float) cos(a); o[32 + i] = (float) sin(a);
}

// ---- keys, queries, compressed rows ----
struct Kv { // rows of K as the card holds them: for the scores int8 with a scale per 32, for the values with one a row
    int * k; char * v; float * s;
};
// a warp puts 128 dims of a row; sm: shared, one a warp of the row. g: what the values are divided by first, a factor a dim
// (a window's rows vary much between dims, one scale would not do)
DEV void put_row(const Kv & kv, long long row, int c, float4 v, const float * g, float * sm) {
    quant128(v, kv.k + (row * 4 + c) * D4);
    const int lane = threadIdx.x & 31;
    if (g) { const float4 f = ((const float4 *) g)[c * 32 + lane]; v.x /= f.x; v.y /= f.y; v.z /= f.z; v.w /= f.w; }
    float m = warp_max(amax4(v));
    if (lane == 0) sm[c] = m;
    __syncthreads();
    m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    ((int *) (kv.v + row * D))[c * 32 + lane] = pack4(v, m > 0.f ? 127.f / m : 0.f);
    if (lane == 0 && c == 0) kv.s[row] = m * (1.f / 127.f);
}

struct Fin { const float * f; int nk, n, ld; const float * qn, * kn, * g, * rope; int * qr; Kv kv; int row0; short * hk; float * hd; float * iw; int iwo; };
__global__ void k_fin(const Fin a) { // a block a token: ten warps finish qr, four the new row
    __shared__ float ss[14], sm[4], sg[4];
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, i = w * 128 + 4 * lane;
    const float * f = a.f + (long long) t * a.ld;
    float4 v = *(const float4 *) (f + i);
    const float p = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0) ss[w] = p;
    __syncthreads();
    float s = 0.f; const bool q = w < QR / 128;
    for (int j = q ? 0 : QR / 128; j < (q ? QR / 128 : 14); ++j) s += ss[j];
    const float k = 1.f / sqrtf(s / (q ? QR : D) + NORM_EPS); const float4 nw = *(const float4 *) ((q ? a.qn + i : a.kn + (i - QR)));
    v.x *= nw.x * k; v.y *= nw.y * k; v.z *= nw.z * k; v.w *= nw.w * k;
    if (q) quant128(v, a.qr + ((long long) t * (QR / 128) + w) * D4);
    else {
        const int c = w - QR / 128;
        if (c == 3 && lane >= 16) v = turn4(a.rope + (long long) t * 2 * ROT, (lane - 16) * 2, v, false);
        const float m = warp_max(amax4(v));
        if (lane == 0) sm[c] = m;
        put_row(a.kv, a.row0 + t, c, v, a.g, sg);
    }
    if (q) __syncthreads(); // the one in put_row
    if (a.iw && w == 0) a.iw[t * IDX_H + lane] = f[a.iwo + lane] * (1.f / 64.f); // 1 / sqrt(128 * 32)
    __syncthreads();
    if (!q && a.hk) {
        const float m = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])), d = m / 32767.f;
        ((int2 *) (a.hk + (long long) t * D))[(w - QR / 128) * 32 + lane] = pair16(v, m > 0.f ? 1.f / d : 0.f);
        if (threadIdx.x == QR / 128 * 32) a.hd[t] = m > 0.f ? d : 0.f;
    }
}

struct Comp { const float * f; int ld, r, b0, p0; const float * pend, * cn, * rope; int rope0; int * act; Kv kv; short * hk; float * hd; };
__global__ void k_comp(const Comp a) { // a block a row: pooled, normed; the key's input before the rope, the row after it
    __shared__ float ss[4], sm[4], sg[4];
    const int b = a.b0 + blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31, i = w * 128 + 4 * lane, t = a.r * b - a.p0;
    const float4 * f0 = (const float4 *) ((t < 0 ? a.pend : a.f + (long long) t * a.ld) + i);
    float4 v = f0[0];
    if (a.r == 2) {
        const float4 * f1 = (const float4 *) (a.f + (long long) (t + 1) * a.ld + i); const float4 g0 = f0[D / 4], g1 = f1[D / 4], s1 = f1[0];
        const auto mix = [](float x, float y, float g, float h) { const float z = 1.f / (1.f + expf(h - g)); return z * x + (1.f - z) * y; };
        v = make_float4(mix(v.x, s1.x, g0.x, g1.x), mix(v.y, s1.y, g0.y, g1.y), mix(v.z, s1.z, g0.z, g1.z), mix(v.w, s1.w, g0.w, g1.w));
    }
    const float p = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if (lane == 0) ss[w] = p;
    __syncthreads();
    const float k = 1.f / sqrtf((ss[0] + ss[1] + ss[2] + ss[3]) / D + NORM_EPS); const float4 nw = *(const float4 *) (a.cn + i);
    v.x *= nw.x * k; v.y *= nw.y * k; v.z *= nw.z * k; v.w *= nw.w * k;
    quant128(v, a.act + ((long long) blockIdx.x * 4 + w) * D4);
    if (w == 3 && lane >= 16) v = turn4(a.rope + ((long long) (a.r * b - a.rope0) * 2 + 1) * ROT, (lane - 16) * 2, v, false);
    const float m = warp_max(amax4(v));
    if (lane == 0) sm[w] = m;
    put_row(a.kv, P_KWIN + b, w, v, nullptr, sg);
    __syncthreads();
    if (a.hk) {
        const float h = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3])), d = h / 32767.f;
        ((int2 *) (a.hk + (long long) blockIdx.x * D))[w * 32 + lane] = pair16(v, h > 0.f ? 1.f / d : 0.f);
        if (threadIdx.x == 0) a.hd[blockIdx.x] = h > 0.f ? d : 0.f;
    }
}

struct Key { const float * f, * kn, * rope; int r, b0, rope0, n; int * keys; short * hk; float * hd; };
__global__ void k_key(const Key a) { // a warp a row
    const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, b = a.b0 + j;
    if (j >= a.n) return;
    float4 v = ((const float4 *) (a.f + (long long) j * IDX_D))[lane];
    const float k = 1.f / sqrtf(warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) / IDX_D + NORM_EPS); const float4 nw = ((const float4 *) a.kn)[lane];
    v.x *= nw.x * k; v.y *= nw.y * k; v.z *= nw.z * k; v.w *= nw.w * k;
    if (lane >= 16) v = turn4(a.rope + ((long long) (a.r * b - a.rope0) * 2 + 1) * ROT, (lane - 16) * 2, v, false);
    quant128(v, a.keys + (long long) b * D4);
    if (a.hk) { const float m = warp_max(amax4(v)), d = m / 32767.f; ((int2 *) (a.hk + (long long) j * IDX_D))[lane] = pair16(v, m > 0.f ? 1.f / d : 0.f); if (lane == 0) a.hd[j] = m > 0.f ? d : 0.f; }
}

DEV float4 short4f(int2 h, float d) { return make_float4((float) (short) h.x * d, (float) (h.x >> 16) * d, (float) (short) h.y * d, (float) (h.y >> 16) * d); }
__global__ void k_in_rows(const short * src, const float * d, int ring, long long pos, Kv kv, int row0, const float * g) { // host rows, a block one
    __shared__ float sm[4];
    const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31; const long long s = ring ? (pos + r) % ring : r;
    put_row(kv, row0 + r, c, short4f(((const int2 *) (src + s * D))[c * 32 + lane], d[r]), g, sm);
}
__global__ void k_in_keys(const short * src, const float * d, int * keys, int n) {
    const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r < n) quant128(short4f(((const int2 *) (src + (long long) r * IDX_D))[lane], d[r]), keys + (long long) r * D4);
}

// [rows][n * 128] floats -> D4; dim: values between the turns of a rope (0: none), mul: a factor
__global__ void k_quant(const float * src, int nc, long long rows, int * dst, int dim, const float * rope, int per, int kind, float mul, bool back) {
    const long long u = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    if (u >= rows * nc) return;
    float4 v = ((const float4 *) (src + u * 128))[lane];
    if (dim) { const int o = (int) (u % (dim / 128)) * 128 + 4 * lane; if (o >= dim - ROT) v = turn4(rope + (u / per * 2 + kind) * ROT, (o - (dim - ROT)) / 2, v, back); }
    if (mul != 1.f) { v.x *= mul; v.y *= mul; v.z *= mul; v.w *= mul; }
    quant128(v, dst + u * D4);
}

// ---- attention ----
struct List { uint32_t * dl; int2 * na; const uint32_t * pk; int p0, n, pos0, lo, r, win, rows; }; // win, rows: where the window and the compressed rows begin
constexpr uint32_t NONE = ~0u;
__global__ void k_lists(const List a) { // a query's rows: its window in the first 128 places, then the picked compressed ones. na: window rows, places
    const int q = blockIdx.x, p = a.p0 + q, lo = max(p - (WIN - 1), a.lo), nw = p - lo + 1, nv = a.r ? (p + 1) / a.r : 0, nk = min(nv, TOPK), n = nk ? WIN + nk : nw;
    for (int i = threadIdx.x; i < P_CAP; i += blockDim.x) a.dl[q * P_CAP + i] = i < nw ? a.win + lo + i - a.pos0 + WIN : i < WIN || i >= n ? NONE : a.rows + (nv <= TOPK ? i - WIN : a.pk[q * TOPK + i - WIN]);
    if (threadIdx.x == 0) a.na[q] = make_int2(nw, n);
}

// Scores of a query's heads, 64 rows after another; the next rows are loaded while the last ones are multiplied.
__global__ void __launch_bounds__(128, 3) k_scores(const int * K, const uint32_t * dl, const int2 * na, const int * Q, float * S) {
    constexpr int R = 4, T = 8, NT = 128, BM = 64, NP = 5; // int4 a thread loads of each side
    __shared__ __align__(16) int xs[BM * D4], ys[N_HEAD * D4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = blockIdx.x, n = na[q].y, tiles = (n + BM - 1) / BM;
    const int rl = (warp & 1) * 32 + (lane & 7), tl = (warp >> 1) * 32 + (lane >> 3);
    const int * Y = Q + (long long) q * N_HEAD * 4 * D4; float * O = S + (long long) q * N_HEAD * P_CAP;
    int4 xr[NP], yr[NP]; uint32_t row[NP];
    const auto list = [&](int k) {
#pragma unroll
        for (int p = 0; p < NP; ++p) { const int i = tid + NT * p; row[p] = i < BM * 9 ? dl[q * P_CAP + k * BM + i / 9] : NONE; } };
    const auto load = [&](int c) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int i = tid + NT * p;
            xr[p] = row[p] != NONE ? *(const int4 *) (K + ((long long) row[p] * 4 + c) * D4 + i % 9 * 4) : make_int4(0, 0, 0, 0);
            if (i < N_HEAD * 9) yr[p] = *(const int4 *) (Y + (i / 9 * 4 + c) * D4 + i % 9 * 4);
        } };
    list(0); load(0);
    for (int k = 0; k < tiles; ++k) {
        float acc[R][T];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = 0.f;
        for (int c = 0; c < D / 128; ++c) {
            __syncthreads();
#pragma unroll
            for (int p = 0; p < NP; ++p) { const int i = tid + NT * p; if (i < BM * 9) { ((int4 *) xs)[i] = xr[p]; ((int4 *) ys)[i] = yr[p]; } }
            __syncthreads();
            if (c + 1 < D / 128) load(c + 1); else if (k + 1 < tiles) { list(k + 1); load(0); }
#pragma unroll 1
            for (int b = 0; b < 4; ++b) tile32<R, T>(xs, D4, rl, ys, tl, b, true, acc);
        }
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int r = 0; r < R; ++r) O[(tl + 4 * t) * P_CAP + k * BM + rl + 8 * r] = acc[r][t];
    }
}

// Probabilities times the values' scales, int8 with a scale per 32 rows. A block 8 heads of a query, a warp each.
__global__ void k_softmax(const float * s, const uint32_t * dl, const int2 * na, const float * rs, const float * sink, int * P) {
    __shared__ float sv[P_CAP];
    const int q = blockIdx.y, h = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; const int2 m = na[q];
    for (int i = threadIdx.x; i < P_CAP; i += blockDim.x) { const uint32_t r = dl[q * P_CAP + i]; sv[i] = r != NONE ? rs[r] : -1.f; }
    __syncthreads();
    const float4 * x = (const float4 *) (s + ((long long) q * N_HEAD + h) * P_CAP) + lane; const float sk = sink[h];
    float4 v[P_CAP / 128]; float mx = sk;
#pragma unroll
    for (int i = 0; i < P_CAP / 128; ++i) {
        const float4 z = *(const float4 *) (sv + 128 * i + 4 * lane);
        if (128 * i >= m.y) { v[i] = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY); continue; }
        v[i] = x[32 * i];
        if (z.x < 0.f) v[i].x = -INFINITY; if (z.y < 0.f) v[i].y = -INFINITY; if (z.z < 0.f) v[i].z = -INFINITY; if (z.w < 0.f) v[i].w = -INFINITY;
        mx = fmaxf(mx, fmaxf(fmaxf(v[i].x, v[i].y), fmaxf(v[i].z, v[i].w)));
    }
    mx = warp_max(mx);
    float sum = lane == 0 ? __expf(sk - mx) : 0.f;
#pragma unroll
    for (int i = 0; i < P_CAP / 128; ++i) { v[i] = make_float4(__expf(v[i].x - mx), __expf(v[i].y - mx), __expf(v[i].z - mx), __expf(v[i].w - mx)); sum += v[i].x + v[i].y + v[i].z + v[i].w; }
    const float k = 1.f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < P_CAP / 128; ++i) {
        const float4 z = *(const float4 *) (sv + 128 * i + 4 * lane); const float4 p = make_float4(v[i].x * k * z.x, v[i].y * k * z.y, v[i].z * k * z.z, v[i].w * k * z.w);
        if (128 * i < m.y) quant128(p, P + (((long long) q * N_HEAD + h) * (P_CAP / 128) + i) * D4);
    }
}

// Values: 128 dims of all heads of a query a block. The rows are turned so that dp4a runs along them. g: the window's factors
__global__ void __launch_bounds__(128, 3) k_values(const Kv kv, const uint32_t * dl, const int2 * na, const int * P, const float * g, float * O) {
    constexpr int NP = 5, XS = 36; // 32 ints a row would put the eight rows a warp reads at once into the same banks
    __shared__ __align__(16) int xs[128 * XS], ys[N_HEAD * D4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = blockIdx.y, dd = blockIdx.x, n = na[q].y;
    const int rl = (warp & 1) * 64 + (lane & 7), tl = (warp >> 1) * 32 + (lane >> 3);
    const int * const Q = P + (long long) q * N_HEAD * (P_CAP / 128) * D4;
    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[r][t] = 0.f;
    const int rg = tid >> 2, dq = tid & 3; // four rows, 32 of the dims
    int4 v[4][2], p[NP];
    const auto load = [&](int c) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t l = dl[q * P_CAP + c * 128 + 4 * rg + i];
            if (l != NONE) { const int4 * a = (const int4 *) (kv.v + (long long) l * D + dd * 128 + dq * 32); v[i][0] = a[0]; v[i][1] = a[1]; } else v[i][0] = v[i][1] = make_int4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < NP; ++i) { const int j = tid + 128 * i; if (j < N_HEAD * 9) p[i] = *(const int4 *) (Q + ((long long) (j / 9) * (P_CAP / 128) + c) * D4 + j % 9 * 4); }
    };
    load(0);
    for (int c = 0; c * 128 < n; ++c) {
        __syncthreads();
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) { // 4 x 4 bytes turned; branchless swizzle by dq eliminates 4-way smem bank conflicts
            const int gg = g4 ^ (dq >> 1), flip = (dq & 1) << 1;
            const auto w = [&](int i) {
                const int4 & x = v[i][g4 >> 2];
                const uint32_t lo = (g4 & 2) ? (uint32_t) x.z : (uint32_t) x.x, hi = (g4 & 2) ? (uint32_t) x.w : (uint32_t) x.y;
                return (gg & 1) ? hi : lo;
            };
            const uint32_t a = __byte_perm(w(0), w(1), 0x5140), b = __byte_perm(w(2), w(3), 0x5140), e = __byte_perm(w(0), w(1), 0x7362), f = __byte_perm(w(2), w(3), 0x7362);
            const int r0 = (int) __byte_perm(a, b, 0x5410), r1 = (int) __byte_perm(a, b, 0x7632), r2 = (int) __byte_perm(e, f, 0x5410), r3 = (int) __byte_perm(e, f, 0x7632);
            int * o = xs + (dq * 32 + gg * 4) * XS + rg;
            o[(0 ^ flip) * XS] = flip ? r2 : r0; o[(1 ^ flip) * XS] = flip ? r3 : r1; o[(2 ^ flip) * XS] = flip ? r0 : r2; o[(3 ^ flip) * XS] = flip ? r1 : r3;
        }
#pragma unroll
        for (int i = 0; i < NP; ++i) { const int j = tid + 128 * i; if (j < N_HEAD * 9) ((int4 *) ys)[j] = p[i]; }
        __syncthreads();
        if ((c + 1) * 128 < n) load(c + 1);
#pragma unroll 1
        for (int b = 0; b < 4; ++b) tile32<8, 8, 2>(xs, XS, rl, ys, tl, b, false, acc);
        if (c == 0) // that was the window
#pragma unroll
            for (int r = 0; r < 8; ++r) { const float f = g[dd * 128 + rl + 8 * r];
#pragma unroll
                for (int t = 0; t < 8; ++t) acc[r][t] *= f; }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) { float * o = O + ((long long) q * N_HEAD + tl + 4 * t) * D + dd * 128 + rl;
#pragma unroll
        for (int r = 0; r < 8; ++r) o[8 * r] = acc[r][t]; }
}

// ---- the index search ----
// keep (or nullptr): a bit for every 8 rows, kw words a query; the others' scores do not count
__global__ void __launch_bounds__(256, 1) k_score(const int * keys, const int * iq, const float * iw, float * out, int nk, int nq, const uint32_t * keep, int kw) { // 128 keys x 64 queries
    __shared__ __align__(16) int xs[128 * D4], ys[64 * D4]; __shared__ float ws[64];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, k0 = blockIdx.x * 128, q0 = blockIdx.y * 64;
    if (keep) {
        const uint32_t m = tid < 64 && q0 + tid < nq ? ((keep[(q0 + tid) * kw + (k0 >> 8)] >> ((k0 >> 3) & 31)) & 0xFFFFu) : 0u;
        if (!__syncthreads_or(m != 0u)) {
            const int nk_t = min(128, nk - k0), nq_t = min(64, nq - q0);
            for (int i = tid; i < nq_t * nk_t; i += 256) out[(long long) (q0 + i / nk_t) * nk + k0 + i % nk_t] = -INFINITY;
            return;
        }
    }
    const int rl = (warp & 3) * 32 + (lane & 7), tl = (warp >> 2) * 32 + (lane >> 3);
#pragma unroll
    for (int p = 0; p < 5; ++p) { const int i = tid + 256 * p; if (i < 128 * 9) ((int4 *) xs)[i] = k0 + i / 9 < nk ? ((const int4 *) (keys + (long long) (k0 + i / 9) * D4))[i % 9] : make_int4(0, 0, 0, 0); }
    float tot[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) tot[r][t] = 0.f;
    int4 y[3]; float w = 0.f;
    const auto load = [&](int h) {
#pragma unroll
        for (int p = 0; p < 3; ++p) { const int i = tid + 256 * p; if (i < 64 * 9) y[p] = q0 + i / 9 < nq ? ((const int4 *) (iq + ((long long) (q0 + i / 9) * IDX_H + h) * D4))[i % 9] : make_int4(0, 0, 0, 0); }
        if (tid < 64) w = q0 + tid < nq ? iw[(q0 + tid) * IDX_H + h] : 0.f;
    };
    load(0);
    for (int h = 0; h < IDX_H; ++h) {
        __syncthreads();
#pragma unroll
        for (int p = 0; p < 3; ++p) { const int i = tid + 256 * p; if (i < 64 * 9) ((int4 *) ys)[i] = y[p]; }
        if (tid < 64) ws[tid] = w;
        __syncthreads();
        if (h + 1 < IDX_H) load(h + 1);
        float dot[4][8];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int t = 0; t < 8; ++t) dot[r][t] = 0.f;
#pragma unroll 1
        for (int b = 0; b < 4; ++b) tile32<4, 8>(xs, D4, rl, ys, tl, b, true, dot);
#pragma unroll
        for (int t = 0; t < 8; ++t) { const float g = ws[tl + 4 * t];
#pragma unroll
            for (int r = 0; r < 4; ++r) tot[r][t] = fmaf(g, fmaxf(0.f, dot[r][t]), tot[r][t]); }
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) if (const long long q = q0 + tl + 4 * t; q < nq) {
        const uint32_t in = keep ? keep[q * kw + (k0 >> 8)] >> (k0 >> 3 & 31) : ~0u; // the tile's 16 blocks of rows
#pragma unroll
        for (int r = 0; r < 4; ++r) if (k0 + rl + 8 * r < nk) out[q * nk + k0 + rl + 8 * r] = in >> ((rl + 8 * r) >> 3) & 1 ? tot[r][t] : -INFINITY;
    }
}

// IEEE-754 order-preserving float -> uint32 key: NaN sorts below -inf, -0.0f matches +0.0f
DEV uint32_t f_order(float f) {
    if (!(f == f)) return 0u;
    const uint32_t u = f == 0.f ? 0u : __float_as_uint(f);
    return u ^ (u >> 31 ? ~0u : 0x80000000u);
}

// The 512 best of the rows a query sees, exactly, lower row first among equals: 3-pass radix (11, 11, 10 bits). A block a query.
__global__ void k_select(const float * score, int nk, int p0, int r, uint32_t * out) {
    const int NT = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, q = blockIdx.x, n = min(nk, (p0 + q + 1) / r);
    if (n <= TOPK) return;
    __shared__ uint32_t hist[2048], sv[3]; __shared__ int wc[8], wd[8]; // sv: prefix/threshold, places left, early-done flag
    const float * const s = score + (long long) q * nk; out += q * TOPK;
    if (tid == 0) { sv[0] = 0; sv[1] = TOPK; sv[2] = 0; }
    __syncthreads();
    for (int pass = 0; pass < 3; ++pass) {
        if (sv[2]) break;
        const int sh = pass == 0 ? 21 : pass == 1 ? 10 : 0, bins = pass == 2 ? 1024 : 2048;
        const uint32_t pref = sv[0], known = pass == 0 ? 0u : ~0u << (pass == 1 ? 21 : 10);
        for (int i = tid; i < bins; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += NT) { const uint32_t u = f_order(s[i]); if ((u & known) == pref) atomicAdd(&hist[(u >> sh) & (bins - 1)], 1u); }
        __syncthreads();
        if (tid == 0) {
            int b = bins - 1;
            for (; b > 0 && hist[b] < sv[1]; --b) sv[1] -= hist[b];
            sv[0] = pref | ((uint32_t) b << sh);
            if (hist[b] == sv[1]) { sv[1] = 0; sv[2] = 1; }
        }
        __syncthreads();
    }
    const uint32_t last = sv[0]; const int ties = (int) sv[1]; const bool done = sv[2] != 0;
    const uint32_t below = (1u << lane) - 1;
    int no = 0, ne = 0;
    for (int i0 = 0; i0 < n; i0 += NT) {
        const int i = i0 + tid;
        const uint32_t u = i < n ? f_order(s[i]) : 0u;
        const bool gt = i < n && (done ? u >= last : u > last);
        const bool eq = i < n && !done && u == last;
        const uint32_t be = __ballot_sync(~0u, eq);
        if (lane == 0) wd[warp] = __popc(be);
        __syncthreads();
        int pe = ne + __popc(be & below), te = 0;
        for (int z = 0; z < NT / 32; ++z) { if (z < warp) pe += wd[z]; te += wd[z]; }
        const bool take = gt || (eq && pe < ties);
        const uint32_t bt = __ballot_sync(~0u, take);
        if (lane == 0) wc[warp] = __popc(bt);
        __syncthreads();
        int po = no + __popc(bt & below), to = 0;
        for (int z = 0; z < NT / 32; ++z) { if (z < warp) po += wc[z]; to += wc[z]; }
        if (take && po < TOPK) out[po] = (uint32_t) i;
        no += to; ne += te;
        __syncthreads();
    }
}

// The CAND_BLOCKS blocks of 8 rows with the best row by CAND_LAYER's scores, and the newest one: what the index layers after it
// search. By radix, 11, 11 and 10 bits of the last place's score. A block of 256 threads a query; the scores are lost
__global__ void k_keep(float * score, int nk, int p0, uint32_t * keep, int kw) {
    static_assert(CAND_SIZE == 8);
    __shared__ uint32_t hist[2048], sv[3]; const int NT = blockDim.x, tid = threadIdx.x, q = blockIdx.x, nb = (p0 + q + CAND_SIZE) / CAND_SIZE; // sv: the bits found so far, places left, places taken by equals
    float * const s = score + (long long) q * nk; keep += (long long) q * kw;
    const bool all = nb <= CAND_BLOCKS;
    for (int i0 = 0; i0 < nb && !all; i0 += NT) { // a block's best row, written over rows that were read before
        const int i = i0 + tid; float m = -INFINITY; if (i < nb - 1) for (int r = 0; r < 8; ++r) m = fmaxf(m, s[8 * i + r]);
        __syncthreads();
        if (i < nb) s[i] = i == nb - 1 ? INFINITY : m;
    }
    if (tid == 0) { sv[0] = 0; sv[1] = CAND_BLOCKS; sv[2] = 0; }
    __syncthreads();
    for (int pass = 0; pass < 3 && !all; ++pass) {
        const int sh = pass == 0 ? 21 : pass == 1 ? 10 : 0, bins = pass == 2 ? 1024 : 2048; const uint32_t pref = sv[0], known = pass == 0 ? 0 : ~0u << (pass == 1 ? 21 : 10);
        __syncthreads();
        for (int i = tid; i < bins; i += NT) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < nb; i += NT) { const uint32_t u = f_order(s[i]); if ((u & known) == pref) atomicAdd(&hist[(u >> sh) & (bins - 1)], 1u); }
        __syncthreads();
        if (tid == 0) { int b = bins - 1; for (; b > 0 && hist[b] < sv[1]; --b) sv[1] -= hist[b]; sv[0] = pref | (uint32_t) b << sh; }
        __syncthreads();
    }
    const uint32_t last = sv[0], left = sv[1];
    for (int i = tid; i < 32 * kw; i += NT) { // a warp makes a word
        bool in = i < nb; if (in && !all) { const uint32_t u = f_order(s[i]); in = u > last || (u == last && atomicAdd(&sv[2], 1u) < left); }
        const uint32_t bits = __ballot_sync(~0u, in); if ((tid & 31) == 0) keep[i >> 5] = bits;
    }
}

// ---- feed forward ----
__global__ void k_glu(const float * f, int * out, int n) { // [up | gate] -> D4; a warp 128 values
    const int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = u / (FF / 128), c = u % (FF / 128);
    if (t >= n) return;
    const float4 x = ((const float4 *) (f + (long long) t * 2 * FF + c * 128))[lane], g = ((const float4 *) (f + (long long) t * 2 * FF + FF + c * 128))[lane];
    const auto act = [](float a, float b) { a = fminf(a, CLAMP); return a / (1.f + expf(-a)) * fmaxf(-CLAMP, fminf(CLAMP, b)); };
    quant128(make_float4(act(g.x, x.x), act(g.y, x.y), act(g.z, x.z), act(g.w, x.w)), out + (long long) u * D4);
}

__global__ void k_route(const float * f, const float * bias, const uint8_t * image, int * ids, float * wts, int n) { // a warp a token
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= n) return;
    constexpr int M = N_EXP / 32; float p[M], s[M]; if (image && image[t]) bias += N_EXP;
#pragma unroll
    for (int i = 0; i < M; ++i) { const float x = f[(long long) t * N_EXP + i * 32 + lane]; p[i] = sqrtf(x > 20.f ? x : log1pf(expf(x))); s[i] = p[i] + bias[i * 32 + lane]; }
    float pp[N_USED], sum = 0.f; int id[N_USED];
#pragma unroll 1
    for (int j = 0; j < N_USED; ++j) {
        int b = 0;
#pragma unroll
        for (int i = 1; i < M; ++i) if (s[i] > s[b]) b = i;
        const float v = s[b], m = warp_max(v); int e = v == m ? b * 32 + lane : N_EXP;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) e = min(e, __shfl_xor_sync(~0u, e, o));
        id[j] = e; pp[j] = __shfl_sync(~0u, p[e >> 5], e & 31); sum += pp[j];
        if ((e & 31) == lane) s[e >> 5] = -INFINITY;
    }
    if (lane < N_USED) { ids[t * N_USED + lane] = id[lane]; wts[t * N_USED + lane] = pp[lane] / sum * MOE_SCALE; }
}

__global__ void k_xcpu(const int * xq, char * out, int n) { // D4 -> the CPU kernel's groups: values, scales, 12 * sums of pairs
    const long long u = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    if (u >= (long long) n * (E / 128)) return;
    const int * x = xq + u * D4; int * o = (int *) (out + u * 160);
    const int b = lane & 3, i = lane >> 2, v = x[4 + b * 8 + i];
    o[lane] = v;
    int s0 = (signed char) v + (signed char) (v >> 8), s1 = (signed char) (v >> 16) + (v >> 24);
#pragma unroll
    for (int k = 4; k < 32; k <<= 1) { s0 += __shfl_xor_sync(~0u, s0, k); s1 += __shfl_xor_sync(~0u, s1, k); }
    if (lane < 4) { o[32 + lane] = x[lane]; o[36 + lane] = (12 * s0 & 0xffff) | (12 * s1) << 16; }
}

// ---- Engram ----
__global__ void k_engram(float * R, const float * kv, const float * gate, const uint8_t * image) { // a block a token
    __shared__ float ss[8][12];
    const int t = blockIdx.x, tid = threadIdx.x, NT = blockDim.x;
    R += (long long) t * S * E; kv += (long long) t * (S + 1) * E;
    float a[12]; for (int i = 0; i < 12; ++i) a[i] = 0.f;
    for (int c = tid; c < E; c += NT)
#pragma unroll
        for (int j = 0; j < S; ++j) { const float k = kv[j * E + c], r = R[j * E + c]; a[3 * j] += k * k; a[3 * j + 1] += r * r; a[3 * j + 2] += k * gate[j * E + c] * r; }
#pragma unroll
    for (int i = 0; i < 12; ++i) { const float v = warp_sum(a[i]); if ((tid & 31) == 0) ss[tid >> 5][i] = v; }
    __syncthreads();
    float g[S];
#pragma unroll
    for (int j = 0; j < S; ++j) {
        float k = 0.f, r = 0.f, x = 0.f;
        for (int w = 0; w < NT / 32; ++w) { k += ss[w][3 * j]; r += ss[w][3 * j + 1]; x += ss[w][3 * j + 2]; }
        const float v = x / (sqrtf(k / E + NORM_EPS) * sqrtf(r / E + NORM_EPS)) * 0.013975424859373685f; // 1 / sqrt(5120)
        const float z = sqrtf(fmaxf(fabsf(v), 1e-6f)); g[j] = image[t] ? 0.f : 1.f / (1.f + expf(v > 0.f ? -z : v < 0.f ? z : 0.f));
    }
    for (int c = tid; c < E; c += NT) { const float v = kv[S * E + c];
#pragma unroll
        for (int j = 0; j < S; ++j) R[j * E + c] += g[j] * v; }
}

// ---- pictures ----
struct VStep { float * R; const float * y, * yb, * w; int * act, * lo; };
__global__ void __launch_bounds__(256) k_vstep(const VStep a) { // a block a patch: its row takes the last output, then goes on normed, as D4 (lo: in 15 bits)
    __shared__ float ss[8];
    const int i = threadIdx.x, warp = i >> 5; const long long t = blockIdx.x; float4 * const R = (float4 *) (a.R + t * V_W);
    float4 v = R[i];
    if (a.y) {
        const float4 y = ((const float4 *) (a.y + t * V_W))[i]; v.x += y.x; v.y += y.y; v.z += y.z; v.w += y.w;
        if (a.yb) { const float4 b = ((const float4 *) a.yb)[i]; v.x += b.x; v.y += b.y; v.z += b.z; v.w += b.w; }
        R[i] = v;
    }
    const float s = warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w); if ((i & 31) == 0) ss[warp] = s;
    __syncthreads();
    float z = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k) z += ss[k];
    const float k = rsqrtf(z / V_W + 1e-6f); const float4 w = ((const float4 *) a.w)[i];
    const float4 x = make_float4(v.x * k * w.x, v.y * k * w.y, v.z * k * w.z, v.w * k * w.w); const long long u = (t * (V_W / 128) + warp) * D4;
    if (a.lo) fine128(x, a.act + u, a.lo + u); else quant128(x, a.act + u);
}

__global__ void k_vfine(const float * f, int * hi, int * lo, long long n) { // a warp 128 values
    const long long u = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); if (u < n) fine128(((const float4 *) (f + u * 128))[threadIdx.x & 31], hi + u * D4, lo + u * D4);
}

// q or k, turned by the patch's line and column: int8 [head][patch][64], a scale per 32. A warp two heads of a patch
__global__ void k_vturn(const float * f, const float * bias, const float * turns, int vw, float mul, int * val, float * sc, int n, int np) {
    const long long u = (long long) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    if (u >= (long long) n * (V_HEAD / 2)) return;
    const int t = (int) (u / (V_HEAD / 2)), h = (int) (u % (V_HEAD / 2)) * 2 + (lane >> 4), i = lane & 7; const bool hi = lane & 8;
    const float4 * F = (const float4 *) (f + (long long) t * 3 * V_W + h * 64), * B = (const float4 *) (bias + h * 64);
    const float4 a = F[i], b = F[i + 8], p = B[i], q = B[i + 8], c = *(const float4 *) (turns + (i < 4 ? t / vw : t % vw) * 32 + (i & 3) * 4), s = *(const float4 *) (turns + (i < 4 ? t / vw : t % vw) * 32 + 16 + (i & 3) * 4);
    const auto g = [&](float a, float b, float c, float s) { return mul * (hi ? b * c + a * s : a * c - b * s); };
    const float4 v = make_float4(g(a.x + p.x, b.x + q.x, c.x, s.x), g(a.y + p.y, b.y + q.y, c.y, s.y), g(a.z + p.z, b.z + q.z, c.z, s.z), g(a.w + p.w, b.w + q.w, c.w, s.w));
    float m = amax4(v);
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    const float d = fscale(m); const long long r = (long long) h * np + t;
    val[r * 16 + (hi ? 8 : 0) + i] = pack4(v, d > 0.f ? 1.f / d : 0.f);
    if (i == 0) sc[r * 2 + hi] = d;
}

// v by columns: D4 [head][128 patches][64], in a 32 the patches lie 0 8 16 24 1 9 ..: as k_vatt writes the weights
__global__ void k_vcols(const float * f, const float * bias, int * out, int n, int tiles) {
    const int h = blockIdx.y, lane = threadIdx.x & 31, d0 = (threadIdx.x >> 5) * 8, j = blockIdx.x * 128 + (lane >> 3) * 32 + (lane & 7);
    float x[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int t = j + 8 * r; float4 a = make_float4(0.f, 0.f, 0.f, 0.f), b = a;
        if (t < n) { const float4 * F = (const float4 *) (f + (long long) t * 3 * V_W + h * 64 + d0), * B = (const float4 *) (bias + h * 64 + d0); a = F[0]; b = F[1]; const float4 p = B[0], q = B[1]; a.x += p.x; a.y += p.y; a.z += p.z; a.w += p.w; b.x += q.x; b.y += q.y; b.z += q.z; b.w += q.w; }
        x[r][0] = a.x; x[r][1] = a.y; x[r][2] = a.z; x[r][3] = a.w; x[r][4] = b.x; x[r][5] = b.y; x[r][6] = b.z; x[r][7] = b.w;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) quant128(make_float4(x[0][k], x[1][k], x[2][k], x[3][k]), out + ((long long) (h * tiles + blockIdx.x) * 64 + d0 + k) * D4);
}

// 128 queries of a head over all patches, 128 at a time: scores, their exp in 8 bits (0 .. 255, less 128) in shared memory, times v. The scores never leave the chip.
struct VAtt { const int * qv, * kv; const float * qs, * ks; const int * vt; float * out; int n, np; };
__global__ void __launch_bounds__(256, 2) k_vatt(const VAtt a) {
    constexpr int NT = 256, R = 4, T = 8;
    __shared__ __align__(16) int kk[128 * 16], qq[128 * 16], vv[64 * D4], pp[128 * D4]; __shared__ float kd[256], qd[256];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rl = lane & 7, tl = (warp >> 1) * 32 + (lane >> 3), h = blockIdx.y, q0 = blockIdx.x * 128, tiles = a.np / 128;
    const int4 * const Q = (const int4 *) (a.qv + ((long long) h * a.np + q0) * 16), * const K = (const int4 *) (a.kv + (long long) h * a.np * 16), * const V = (const int4 *) (a.vt + (long long) h * tiles * 64 * D4);
    const float * const Ks = a.ks + (long long) h * a.np * 2;
    ((int4 *) qq)[tid] = Q[tid]; ((int4 *) qq)[tid + NT] = Q[tid + NT]; qd[tid] = a.qs[((long long) h * a.np + q0) * 2 + tid];
    float o[R][T], sum[T], mx[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { sum[t] = 0.f; mx[t] = -INFINITY;
#pragma unroll
        for (int r = 0; r < R; ++r) o[r][t] = 0.f; }
    for (int j = 0; j < tiles; ++j) {
        const int4 kr[2] = {K[j * 512 + tid], K[j * 512 + tid + NT]}; const float ds = Ks[j * 256 + tid]; int4 vr[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) if (tid + NT * i < 64 * 9) vr[i] = V[j * 64 * 9 + tid + NT * i];
        __syncthreads();
        ((int4 *) kk)[tid] = kr[0]; ((int4 *) kk)[tid + NT] = kr[1]; kd[tid] = ds;
#pragma unroll
        for (int i = 0; i < 3; ++i) if (tid + NT * i < 64 * 9) ((int4 *) vv)[tid + NT * i] = vr[i];
        __syncthreads();
#pragma unroll 1
        for (int g = 0; g < 2; ++g) {                    // 32 patches: 4 a lane
            const int c = (warp & 1) * 2 + g, k0 = c * 32 + rl, left = a.n - j * 128 - k0; float s[R][T];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < T; ++t) s[r][t] = 0.f;
#pragma unroll 1
            for (int b = 0; b < 2; ++b) {
                int4 x0[R], x1[R]; float sx[R];
#pragma unroll
                for (int r = 0; r < R; ++r) { const int k = k0 + 8 * r; x0[r] = ((const int4 *) kk)[k * 4 + 2 * b]; x1[r] = ((const int4 *) kk)[k * 4 + 2 * b + 1]; sx[r] = kd[k * 2 + b]; }
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const int q = tl + 4 * t; const int4 y0 = ((const int4 *) qq)[q * 4 + 2 * b], y1 = ((const int4 *) qq)[q * 4 + 2 * b + 1]; const float dy = qd[q * 2 + b];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        int v = MI;
                        v = __dp4a(x0[r].x, y0.x, v); v = __dp4a(x0[r].y, y0.y, v); v = __dp4a(x0[r].z, y0.z, v); v = __dp4a(x0[r].w, y0.w, v);
                        v = __dp4a(x1[r].x, y1.x, v); v = __dp4a(x1[r].y, y1.y, v); v = __dp4a(x1[r].z, y1.z, v); v = __dp4a(x1[r].w, y1.w, v);
                        s[r][t] = fmaf(dy * sx[r], __int_as_float(v) - MF, s[r][t]);
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float s0 = 0 < left ? s[0][t] : -INFINITY, s1 = 8 < left ? s[1][t] : -INFINITY, s2 = 16 < left ? s[2][t] : -INFINITY, s3 = 24 < left ? s[3][t] : -INFINITY;
                float smax = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
#pragma unroll
                for (int e = 1; e < 8; e <<= 1) smax = fmaxf(smax, __shfl_xor_sync(~0u, smax, e));
                const bool ok = smax > -INFINITY;
                const float4 v = ok ? make_float4(0 < left ? __expf(s0 - smax) : 0.f, 8 < left ? __expf(s1 - smax) : 0.f, 16 < left ? __expf(s2 - smax) : 0.f, 24 < left ? __expf(s3 - smax) : 0.f) : make_float4(0.f, 0.f, 0.f, 0.f);
                const int x = pack4(v, ok ? 255.f : 0.f) ^ 0x80808080; int * const P = pp + (tl + 4 * t) * D4;
                P[4 + 8 * c + rl] = x; if (rl == 0) ((float *) P)[c] = smax;
            }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float * pm = (const float *) (pp + (tl + 4 * t) * D4);
            const float m_new = fmaxf(mx[t], fmaxf(fmaxf(pm[0], pm[1]), fmaxf(pm[2], pm[3])));
            if (m_new > mx[t] && mx[t] > -INFINITY) {
                const float sc = __expf(mx[t] - m_new);
                sum[t] *= sc;
#pragma unroll
                for (int r = 0; r < R; ++r) o[r][t] *= sc;
            }
            mx[t] = m_new;
        }
#pragma unroll 1
        for (int b = 0; b < 4; ++b) {
            int4 x0[R], x1[R]; float sx[R]; int seed[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int * p = vv + ((warp & 1) * 32 + rl + 8 * r) * D4; const int4 u = *(const int4 *) (p + 4 + 8 * b), w = *(const int4 *) (p + 8 + 8 * b); x0[r] = u; x1[r] = w; sx[r] = __int_as_float(p[b]);
                int z = 0; constexpr int I = 0x01010101; z = __dp4a(u.x, I, z); z = __dp4a(u.y, I, z); z = __dp4a(u.z, I, z); z = __dp4a(u.w, I, z); z = __dp4a(w.x, I, z); z = __dp4a(w.y, I, z); z = __dp4a(w.z, I, z); z = __dp4a(w.w, I, z);
                seed[r] = MI + 128 * z;
            }
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const int * p = pp + (tl + 4 * t) * D4; const int4 y0 = *(const int4 *) (p + 4 + 8 * b), y1 = *(const int4 *) (p + 8 + 8 * b);
                const float mb = __int_as_float(p[b]), dy = mb > -INFINITY ? __expf(mb - mx[t]) * (1.f / 255.f) : 0.f;
                sum[t] = fmaf(dy, (float) __dp4a(p[4 + 8 * b + rl], 0x01010101, 512), sum[t]);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    int v = seed[r];
                    v = __dp4a(x0[r].x, y0.x, v); v = __dp4a(x0[r].y, y0.y, v); v = __dp4a(x0[r].z, y0.z, v); v = __dp4a(x0[r].w, y0.w, v);
                    v = __dp4a(x1[r].x, y1.x, v); v = __dp4a(x1[r].y, y1.y, v); v = __dp4a(x1[r].z, y1.z, v); v = __dp4a(x1[r].w, y1.w, v);
                    o[r][t] = fmaf(dy * sx[r], __int_as_float(v) - MF, o[r][t]);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float st = sum[t];
#pragma unroll
        for (int e = 1; e < 8; e <<= 1) st += __shfl_xor_sync(~0u, st, e);
        const int q = tl + 4 * t; if (q0 + q >= a.n) continue;
        const float k = 1.f / st;
#pragma unroll
        for (int r = 0; r < R; ++r) a.out[(long long) (q0 + q) * V_W + h * 64 + (warp & 1) * 32 + rl + 8 * r] = o[r][t] * k;
    }
}

__global__ void k_vglu(const float * f, int * hi, int * lo, int n) { // [gate | up] -> D4; a warp 128 values
    const int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31, t = u / (V_FF / 128), c = u % (V_FF / 128);
    if (t >= n) return;
    const float4 g = ((const float4 *) (f + (long long) t * 2 * V_FF + c * 128))[lane], x = ((const float4 *) (f + (long long) t * 2 * V_FF + V_FF + c * 128))[lane];
    const auto act = [](float a, float b) { return a / (1.f + expf(-a)) * b; };
    fine128(make_float4(act(g.x, x.x), act(g.y, x.y), act(g.z, x.z), act(g.w, x.w)), hi + (long long) u * D4, lo + (long long) u * D4);
}
__global__ void k_vjoin(const int4 * act, int4 * out, int vh, int vw, int tw) { // a block a token: its 3 x 3 patches after another, zeros past the edge
    constexpr int M = V_W / 128 * 9; const int t = blockIdx.x;
    for (int i = threadIdx.x; i < 9 * M; i += blockDim.x) { const int b = i / M, y = t / tw * 3 + b / 3, x = t % tw * 3 + b % 3; out[(long long) t * 9 * M + i] = y < vh && x < vw ? act[(long long) (y * vw + x) * M + i % M] : make_int4(0, 0, 0, 0); }
}
__global__ void k_vgelu(const float * f, const float * bias, int * out, int n) {
    const int u = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (u >= n * (E / 128)) return;
    const float4 v = ((const float4 *) (f + (long long) u * 128))[lane], b = ((const float4 *) (bias + u % (E / 128) * 128))[lane];
    const auto g = [](float x) { return 0.5f * x * (1.f + erff(x * 0.70710678118654752f)); };
    quant128(make_float4(g(v.x + b.x), g(v.y + b.y), g(v.z + b.z), g(v.w + b.w)), out + (long long) u * D4);
}
__global__ void k_vout(float * f, const float * bias, long long n) { // floats -> BF16, behind them
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const uint32_t u = __float_as_uint(f[i] + bias[i % E]); ((uint16_t *) (f + n))[i] = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

__global__ void k_features(const float * R, float * out, int stride) { // the streams' mean; out: host
    const float * r = R + (long long) blockIdx.x * S * E;
    for (int i = threadIdx.x; i < E / 4; i += blockDim.x) {
        const float4 a = ((const float4 *) r)[i], b = ((const float4 *) (r + E))[i], c = ((const float4 *) (r + 2 * E))[i], d = ((const float4 *) (r + 3 * E))[i];
        ((float4 *) (out + (long long) blockIdx.x * stride))[i] = make_float4(.25f * (a.x + b.x + c.x + d.x), .25f * (a.y + b.y + c.y + d.y), .25f * (a.z + b.z + c.z + d.z), .25f * (a.w + b.w + c.w + d.w));
    }
}
__global__ void k_out(const float4 * src, float4 * dst, int n) { for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = src[i]; }

} // namespace

namespace rx {

struct WaveBuf { float * R, * y, * yc; int * xq; Mix * mix[2]; int cur; uint32_t * pk, * keep; int * ptok; float * pwt; };
struct PGpu {
    Gpu * g; char * block; size_t bytes, off = 0, used = 0; // the weight block; the workspace is [off, bytes)
    PgConf c{};
    cudaStream_t st{}, fill{}, wst{};                       // work; experts and the host's results; dense weights
    WaveBuf w[2], home[2]; int skip = 0;                    // as they are now, as laid out; tokens dropped since the queries were made
    char * att = nullptr, * ffn = nullptr, * eng = nullptr, * ring = nullptr;
    float * fo = nullptr, * qf = nullptr, * s = nullptr, * oa = nullptr, * ropes = nullptr, * pend = nullptr, * iw = nullptr, * sc = nullptr;
    int * qr = nullptr, * a8 = nullptr, * q8 = nullptr, * oa8 = nullptr, * keys = nullptr, * p8 = nullptr; int2 * na = nullptr; uint32_t * dl = nullptr; float * dims = nullptr;
    Kv kv{}, keep{}; int sq = 64, slots = 0, kw = 0;        // kw: words a query of w.keep, 0: the conversation is too short for it
    int64_t rope0 = 0; bool picked[2] = {};
    PAtt al{}; const PFfn fl = p_ffn();
    cudaEvent_t ev_y{}, ev_back{}, ev_early[2]{}; struct Way { cudaEvent_t used, begin, ready, old[3]; // old: the trip before, for its times
        bool live = false, fresh = false; } way[3];         // attention, feed forward, Engram
    std::mutex way_mu;
    static constexpr int NM = 4096; cudaEvent_t mark[NM] = {}; unsigned marks = 0;
    cudaEvent_t slot_ev[512] = {}, ring_ev[256] = {}; bool back = false, rest_half[2] = {};
    size_t low = ~(size_t) 0; struct Pic { char * wt; float * R, * y, * fo, * qs, * ks, * turns; int * act, * qv, * kv, * vt; int vh, vw, n, np; } pic{}; // low: where the pictures since the last pg_end began
    bool prof = false; struct Lap { cudaEvent_t e; int kind; }; std::vector<Lap> laps; size_t nlap = 0;
};

#define OK(x) do { const cudaError_t er_ = (x); if (er_ != cudaSuccess) { fprintf(stderr, "prompt: %s: %s\n", #x, cudaGetErrorString(er_)); abort(); } } while (0)
template <class T> static T * on(const T * host) { return host ? (T *) gpu_dev(host) : nullptr; }

enum { L_START, L_COL, L_KV, L_PICK, L_QB, L_KQ, L_SOFT, L_PV, L_WOA, L_WOB, L_ROUTE, L_SHEXP, L_EXP, L_ENG, L_VMUL, L_VATT, L_VREST, L_OTHER, L_N };
static void lap(PGpu * p, int kind) {
    if (!p->prof) return;
    if (p->nlap == p->laps.size()) { p->laps.push_back({}); OK(cudaEventCreate(&p->laps.back().e)); }
    PGpu::Lap & l = p->laps[p->nlap++]; l.kind = kind; OK(cudaEventRecord(l.e, p->st));
}
void pg_prof(PGpu * p, bool on) { p->prof = on; p->nlap = 0; }
void pg_prof_print(PGpu * p) {
    static const char * const nm[L_N] = {"waiting", "streams", "kv rows", "index search", "q_b", "K.q", "softmax", "P.v", "wo_a", "wo_b", "router", "shared expert", "experts", "Engram", "picture products", "picture attention", "picture rest", "other"};
    double t[L_N] = {}, all = 0; int n[L_N] = {};
    for (size_t i = 1; i < p->nlap; ++i) { float ms = 0; if (cudaEventElapsedTime(&ms, p->laps[i - 1].e, p->laps[i].e) == cudaSuccess) { t[p->laps[i].kind] += ms; ++n[p->laps[i].kind]; all += ms; } }
    if (getenv("LAPS")) { for (size_t i = 1; i < p->nlap; ++i) { float ms = 0; cudaEventElapsedTime(&ms, p->laps[i - 1].e, p->laps[i].e); printf("%s %.2f%s", nm[p->laps[i].kind], ms, p->laps[i].kind == L_WOB ? "\n" : ", "); } printf("\n"); }
    printf("card:"); for (int i = 0; i < L_N; ++i) if (n[i]) printf(" %s %.0f,", nm[i], t[i]); printf(" all %.0f ms\n", all);
    p->nlap = 0;
}

PGpu * pg_open(Gpu * g, size_t bytes, const char ** err) {
    PGpu * p = new PGpu; p->g = g; p->block = gpu_block(g); p->bytes = bytes; p->off = bytes;
    for (cudaStream_t * s : {&p->st, &p->fill, &p->wst}) if (cudaStreamCreateWithFlags(s, cudaStreamNonBlocking) != cudaSuccess) { *err = "no stream"; delete p; return nullptr; }
    for (cudaEvent_t * e : {&p->ev_y, &p->ev_back, &p->ev_early[0], &p->ev_early[1]}) OK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    for (auto & w : p->way) for (cudaEvent_t * e : {&w.used, &w.begin, &w.ready, w.old, w.old + 1, w.old + 2}) OK(cudaEventCreate(e));
    for (auto & e : p->mark) OK(cudaEventCreate(&e));
    for (auto & e : p->slot_ev) OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    for (auto & e : p->ring_ev) OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    return p;
}
void pg_close(PGpu * p) { delete p; } // the context goes with the engine's card
void pg_bind(PGpu *) { OK(cudaSetDevice(0)); }

int pg_begin(PGpu * p, const PgConf & c) {
    gpu_stop(p->g); pg_ready(p);
    p->c = c; p->sq = 64; while (p->sq < 1024 && (size_t) p->sq * 2 * (size_t) c.keys * 4 <= (size_t) 32 << 20) p->sq *= 2;
    p->kw = c.keys > CAND_ALL ? (c.keys / CAND_SIZE + 32) / 32 : 0;
    char * base = nullptr; size_t at = 0;
    const size_t n = (size_t) c.n, kr = (size_t) P_KWIN + (size_t) c.rows;
    const auto lay = [&] {
        at = 0; const auto get = [&](auto *& q, size_t b) { q = (std::remove_reference_t<decltype(q)>) (base + at); at += p_pad(b); };
        for (int i = 0; i < c.waves; ++i) {
            WaveBuf & w = p->w[i];
            get(w.R, n * S * E * 4); get(w.y, n * E * 4); get(w.yc, n * E * 4); get(w.xq, n * d4_row(E)); get(w.mix[0], n * sizeof(Mix)); get(w.mix[1], n * sizeof(Mix)); get(w.pk, n * TOPK * 4); get(w.keep, n * (size_t) p->kw * 4); get(w.ptok, n * N_USED * 4); get(w.pwt, n * N_USED * 4);
        }
        size_t am = 0; for (int l = 0; l < N_LAYER; ++l) am = am > p_att(l).size ? am : p_att(l).size;
        get(p->att, am); get(p->ffn, p->fl.size); if (c.engram) get(p->eng, P_ENG);
        get(p->fo, n * 2 * FF * 4); get(p->qr, n * d4_row(QR)); get(p->a8, n * IDX_H * D4 * 4); get(p->iw, n * IDX_H * 4);
        const size_t q = (size_t) (c.n < P_CH ? c.n : P_CH);
        get(p->qf, q * N_HEAD * D * 4); get(p->q8, q * N_HEAD * d4_row(D)); get(p->s, q * N_HEAD * P_CAP * 4); get(p->oa, q * N_GRP * GRP_OUT * 4); get(p->oa8, q * d4_row(N_GRP * GRP_OUT)); get(p->dl, q * P_CAP * 4); get(p->na, q * 8); get(p->p8, q * N_HEAD * (P_CAP / 128) * D4 * 4); get(p->dims, (size_t) N_LAYER * D * 4);
        get(p->ropes, (2 * n + N_LANE) * 2 * ROT * 4); get(p->pend, N_LANE * 2 * D * 4);
        get(p->kv.k, kr * d4_row(D)); get(p->kv.v, kr * D); get(p->kv.s, kr * 4);
        get(p->keep.k, (size_t) N_LAYER * WIN * d4_row(D)); get(p->keep.v, (size_t) N_LAYER * WIN * D); get(p->keep.s, (size_t) N_LAYER * WIN * 4);
        get(p->keys, (size_t) c.keys * D4 * 4); get(p->sc, (size_t) p->sq * (size_t) c.keys * 4);
        p->ring = base + at;
    };
    lay();
    if (at > p->bytes) return -1;
    p->slots = (int) ((p->bytes - at) / P_SLOT); if (p->slots > c.slots) p->slots = c.slots; if (p->slots > 512) p->slots = 512;
    p->slots &= ~1;
    p->off = (p->bytes - at - (size_t) p->slots * P_SLOT) & ~(size_t) 4095; p->used = p->bytes - p->off; base = p->block + p->off;
    p->rest_half[0] = p->rest_half[1] = false;
    lay();
    for (int i = 0; i < 2; ++i) { p->w[i].cur = 0; p->home[i] = p->w[i]; }
    OK(cudaMemcpyAsync(p->dims, c.dims, (size_t) N_LAYER * D * 4, cudaMemcpyHostToDevice, p->st));
    { std::lock_guard<std::mutex> lk(p->way_mu); for (auto & w : p->way) { w.live = false; w.fresh = false; } }
    return p->slots;
}
size_t pg_used(PGpu * p) { return p->used; }
void pg_restore_half(PGpu * p, int half) {
    const int H = p->slots / 2;
    if (half < 0 || half > 1 || H < 1 || !p->ring || p->rest_half[half]) return;
    const size_t ring_off = (size_t) (p->ring - p->block);
    const size_t r_lo = ring_off + (size_t) half * (size_t) H * P_SLOT, r_hi = r_lo + (size_t) H * P_SLOT;
    if (r_hi > p->bytes) return;
    for (const cudaStream_t s : {p->st, p->fill}) { OK(cudaEventRecord(p->ev_early[half], s)); OK(cudaStreamWaitEvent(p->wst, p->ev_early[half], 0)); } // its last readers, and copies still on their way into it
    const size_t step = (size_t) 16 << 20;
    for (size_t o = r_lo; o < r_hi; o += step) OK(cudaMemcpyAsync(p->block + o, gpu_image(p->g) + o, r_hi - o < step ? r_hi - o : step, cudaMemcpyHostToDevice, p->wst));
    p->rest_half[half] = true;
}
void pg_end(PGpu * p) {
    OK(cudaStreamSynchronize(p->st)); OK(cudaStreamSynchronize(p->fill));
    const size_t step = (size_t) 32 << 20, lo = p->off < p->low ? p->off : p->low;
    p->used = lo < p->bytes ? p->bytes - lo : 0;
    const auto copy_range = [&](size_t a, size_t b) {
        for (size_t o = a; o < b; o += step) OK(cudaMemcpyAsync(p->block + o, gpu_image(p->g) + o, b - o < step ? b - o : step, cudaMemcpyHostToDevice, p->wst));
    };
    const int H = p->slots / 2;
    if ((p->rest_half[0] || p->rest_half[1]) && p->ring && H > 0) {
        const size_t ring_off = (size_t) (p->ring - p->block), r_end = ring_off + (size_t) (2 * H) * P_SLOT;
        if (lo < ring_off) copy_range(lo, ring_off);
        for (int h = 0; h < 2; ++h) if (!p->rest_half[h]) copy_range(ring_off + (size_t) h * (size_t) H * P_SLOT, ring_off + (size_t) (h + 1) * (size_t) H * P_SLOT);
        if (r_end < p->bytes) copy_range(r_end, p->bytes);
    } else {
        copy_range(lo, p->bytes);
    }
    OK(cudaEventRecord(p->ev_back, p->wst)); p->back = true; p->off = p->bytes; p->low = ~(size_t) 0; p->rest_half[0] = p->rest_half[1] = false;
}
void pg_ready(PGpu * p) { if (p->back) { OK(cudaEventSynchronize(p->ev_back)); p->back = false; } }

// ---- weights ----
static void send(PGpu * p, int i, char * dst, const char * src, size_t n) {
    std::lock_guard<std::mutex> lk(p->way_mu);
    PGpu::Way & w = p->way[i];
    w.live = false; std::swap(w.used, w.old[0]); std::swap(w.begin, w.old[1]); std::swap(w.ready, w.old[2]); OK(cudaEventRecord(w.used, p->st)); OK(cudaStreamWaitEvent(p->wst, w.used, 0)); OK(cudaEventRecord(w.begin, p->wst));
    for (size_t o = 0, step = (size_t) 8 << 20; o < n; o += step) OK(cudaMemcpyAsync(dst + o, src + o, n - o < step ? n - o : step, cudaMemcpyHostToDevice, p->wst));
    OK(cudaEventRecord(w.ready, p->wst)); w.fresh = true; w.live = true;
}
void pg_att_weights(PGpu * p, const char * src, size_t n) { send(p, 0, p->att, src, n); }
void pg_ffn_weights(PGpu * p, const char * src, size_t n) { send(p, 1, p->ffn, src, n); }
void pg_eng_weights(PGpu * p, const char * src, size_t n) { send(p, 2, p->eng, src, n); }
bool pg_weights_move(PGpu * p) {
    std::lock_guard<std::mutex> lk(p->way_mu);
    for (auto & w : p->way) if (w.live) { if (cudaEventQuery(w.ready) == cudaSuccess) w.live = false; else if (cudaEventQuery(w.used) == cudaSuccess) return true; }
    return false;
}
void pg_way(PGpu * p, int i, float * t) { std::lock_guard<std::mutex> lk(p->way_mu); cudaEventElapsedTime(t, p->way[i].old[0], p->way[i].old[1]); cudaEventElapsedTime(t + 1, p->way[i].old[1], p->way[i].old[2]); }
static void await(PGpu * p, int i) { std::lock_guard<std::mutex> lk(p->way_mu); if (p->way[i].fresh) { OK(cudaStreamWaitEvent(p->st, p->way[i].ready, 0)); p->way[i].fresh = false; } }

// ---- products ----
template <int F, int R, int T, int WR, int WT, int MINB> static void tiles(PGpu * p, Mul m, int nz, int t0, int n) {
    m.n = n; m.d += m.oi ? 0 : (long long) t0 * m.ld; if (m.oi) { m.oi += t0; m.ow += t0; } if (m.yi) m.yi += t0; else m.y += (long long) t0 * m.step;
    k_mul<F, R, T, WR, WT, MINB><<<dim3((unsigned) (m.m + WR * 8 * R - 1) / (WR * 8 * R), (unsigned) (n + WT * 4 * T - 1) / (WT * 4 * T), (unsigned) nz), 32 * WR * WT, 0, p->st>>>(m);
    OK(cudaGetLastError());
}
template <int F> static void mul(PGpu * p, const Mul & m, int nz = 1) { // tiles of 128 columns, then smaller ones for the rest
    int full = m.n / 128 * 128; const int rest = m.n - full;
    if (rest > 96) full += rest;
    if (full) tiles<F, 8, 8, 2, 4, 1>(p, m, nz, 0, full);
    int at = full;
    if (m.n - at > 32) { const int k = m.n - at < 64 ? m.n - at : 64; tiles<F, 8, 8, 2, 2, 2>(p, m, nz, at, k); at += k; }
    if (m.n > at) tiles<F, 4, 4, 2, 2, 4>(p, m, nz, at, m.n - at);
}
static Mul dense(const char * w, int m, int k, const int * y, int step, int n, float * d, int ld) { Mul a{}; a.w = w; a.stride = (int) d4_row(k); a.m = m; a.k = k; a.y = y; a.step = step; a.n = n; a.d = d; a.ld = ld; return a; }
static void mul_fine(PGpu * p, Mul m, size_t lo) { mul<0>(p, m); m.y += lo; m.add = true; mul<0>(p, m); } // activations of 15 bits: lo ints further on
static unsigned warps8(long long n) { return (unsigned) ((n + 7) / 8); } // blocks of 8 warps
#define RUN(k, grid, block, ...) do { k<<<grid, block, 0, p->st>>>(__VA_ARGS__); OK(cudaGetLastError()); } while (0)

// ---- state ----
void pg_ropes(PGpu * p, int64_t pos0, int n) { p->rope0 = pos0; RUN(k_ropes, n, 64, p->ropes, (long long) pos0); }
static const float * rope(PGpu * p, int64_t pos) { return p->ropes + (pos - p->rope0) * 2 * ROT; }
void pg_embed(PGpu * p, const PWaveIn & w, const uint16_t * e) { WaveBuf & b = p->w[w.w]; b.cur = 0; RUN(k_embed, w.n, 256, on(e), b.R, b.mix[0], w.n); }
static void ahead(WaveBuf & b, int n, int kw) { b.R += (size_t) n * S * E; b.y += (size_t) n * E; b.xq += (size_t) n * (E / 128) * D4; b.mix[0] += n; b.mix[1] += n; b.pk += (size_t) n * TOPK; b.keep += (size_t) n * (size_t) kw; }
void pg_drop(PGpu * p, int w, int n) { ahead(p->w[w], n, p->kw); p->skip = n; }
bool pg_relay(PGpu * p, int to, int a, int from, int m) {
    WaveBuf & t = p->w[to], & f = p->w[from], h = p->home[to];
    if (a && t.R - h.R < (ptrdiff_t) a * S * E) return false;
    const auto copy = [&](const WaveBuf & s, int n, int at) {
        if (n < 1) return;
        OK(cudaMemcpyAsync(h.R + (size_t) at * S * E, s.R, (size_t) n * S * E * 4, cudaMemcpyDeviceToDevice, p->st));
        OK(cudaMemcpyAsync(h.xq + (size_t) at * (E / 128) * D4, s.xq, (size_t) n * d4_row(E), cudaMemcpyDeviceToDevice, p->st));
        OK(cudaMemcpyAsync(h.mix[0] + at, s.mix[s.cur], (size_t) n * sizeof(Mix), cudaMemcpyDeviceToDevice, p->st));
        OK(cudaMemcpyAsync(h.pk + (size_t) at * TOPK, s.pk, (size_t) n * TOPK * 4, cudaMemcpyDeviceToDevice, p->st)); // the index search of an earlier layer still holds
        if (p->kw) OK(cudaMemcpyAsync(h.keep + (size_t) at * (size_t) p->kw, s.keep, (size_t) n * (size_t) p->kw * 4, cudaMemcpyDeviceToDevice, p->st));
    };
    copy(t, a, 0); copy(f, m, a);
    h.cur = 0; t = h; ahead(f, m, p->kw);
    return true;
}
void pg_window(PGpu * p, int l, int n, const int16_t * rows, int ring, int64_t pos, const float * d) {
    if (n > 0) RUN(k_in_rows, n, 128, on(rows), on(d), ring, (long long) pos, (Kv{p->keep.k + (size_t) l * WIN * 4 * D4, p->keep.v + (size_t) l * WIN * D, p->keep.s + (size_t) l * WIN}), WIN - n, p->dims + l * D);
}
static void rows_copy(PGpu * p, const Kv & a, size_t ra, const Kv & b, size_t rb, size_t n) {
    OK(cudaMemcpyAsync(b.k + rb * 4 * D4, a.k + ra * 4 * D4, n * d4_row(D), cudaMemcpyDeviceToDevice, p->st)); OK(cudaMemcpyAsync(b.v + rb * D, a.v + ra * D, n * D, cudaMemcpyDeviceToDevice, p->st)); OK(cudaMemcpyAsync(b.s + rb, a.s + ra, n * 4, cudaMemcpyDeviceToDevice, p->st));
}
void pg_window_keep(PGpu * p, int l, int end) { rows_copy(p, p->kv, (size_t) (end - WIN), p->keep, (size_t) l * WIN, WIN); }
void pg_window_kept(PGpu * p, int l) { rows_copy(p, p->keep, (size_t) l * WIN, p->kv, 0, WIN); }
void pg_rows(PGpu * p, int n, const int16_t * rows, const float * d) { if (n > 0) for (int i = 0; i < n; i += 65535) RUN(k_in_rows, n - i < 65535 ? n - i : 65535, 128, on(rows) + (size_t) i * D, on(d) + i, 0, 0ll, p->kv, P_KWIN + i, (const float *) nullptr); }
void pg_keys(PGpu * p, int n, const int16_t * keys, const float * d) { if (n > 0) RUN(k_in_keys, warps8(n), 256, on(keys), on(d), p->keys, n); }
void pg_pend(PGpu * p, const float * sg) { RUN(k_out, 1, 256, (const float4 *) on(sg), (float4 *) p->pend, 2 * D / 4); }

static void col(PGpu * p, const PWaveIn & w, const char * wt, size_t fn, size_t nw, size_t hc, bool post, bool cpu, bool pre) {
    lap(p, L_START);
    WaveBuf & b = p->w[w.w];
    const Col a{b.R, b.y, b.yc, b.mix[b.cur], b.mix[b.cur ^ 1], (const float4 *) (wt + fn), (const float *) (wt + nw), (const float *) (wt + hc), b.xq, w.n};
    const unsigned g = (unsigned) (w.n + 15) / 16;
    if (post && pre) { if (cpu) RUN((k_col<true, true, true>), g, 256, a); else RUN((k_col<true, false, true>), g, 256, a); }
    else if (post) { if (cpu) RUN((k_col<true, true, false>), g, 256, a); else RUN((k_col<true, false, false>), g, 256, a); }
    else if (pre) RUN((k_col<false, false, true>), g, 256, a);
    if (pre) b.cur ^= 1;
    lap(p, L_COL);
}
void pg_att_in(PGpu * p, const PWaveIn & w, int l, bool post, bool cpu, bool pre) {
    if (pre) { await(p, 0); p->al = p_att(l); }
    col(p, w, p->att, p->al.fn, p->al.nw, p->al.hc, post, cpu, pre);
}
void pg_engram(PGpu * p, const PWaveIn & w, const int * acts, const uint8_t * image) {
    await(p, 2);
    const int step = NG_IN / 128 * D4;
    RUN(k_out, 64, 256, (const float4 *) on(acts), (float4 *) p->fo, w.n * step / 4);
    const int q = p->c.n < P_CH ? p->c.n : P_CH;
    const int cap = (int) ((size_t) q * N_HEAD * P_CAP / ((S + 1) * E));
    const int ch = cap >= w.n ? w.n : (cap >= 128 ? (cap & ~127) : (cap > 0 ? cap : 1)); // what the score buffer holds
    for (int t = 0; t < w.n; t += ch) {
        const int n = w.n - t < ch ? w.n - t : ch;
        mul<0>(p, dense(p->eng + p_pad((size_t) S * E * 4), (S + 1) * E, NG_IN, (const int *) p->fo + (size_t) t * step, step, n, p->s, (S + 1) * E));
        RUN(k_engram, n, 256, p->w[w.w].R + (size_t) t * S * E, p->s, (const float *) p->eng, on(image) + t);
    }
    lap(p, L_ENG);
}

void pg_kv(PGpu * p, const PWaveIn & w, int l, const PKvOut & o, bool rows_only) {
    const PAtt & a = p->al; WaveBuf & b = p->w[w.w]; const int r = ratio(l); const bool src = is_kv_source(l) && o.row;
    const int skip = rows_only ? QR + D : 0, nk = rows_only ? r * D : a.nk; p->skip = 0;
    mul<0>(p, dense(p->att + a.kv + d4_row(E) * (size_t) skip, nk, E, b.xq, E / 128 * D4, w.n, p->fo, nk));
    if (!rows_only) {
        const bool ix = is_index_layer(l);
        const Fin f{p->fo, a.nk, w.n, nk, (const float *) (p->att + a.qn), (const float *) (p->att + a.kn), p->dims + l * D, rope(p, w.p0) + (yarn_layer(l) ? ROT : 0), p->qr, p->kv, w.p0 - w.pos0 + WIN, on(o.kv), on(o.kvd), ix ? p->iw : nullptr, nk - IDX_H};
        RUN(k_fin, w.n, 448, f);
    }
    if (!src) { lap(p, L_KV); return; }
    const int b0 = w.p0 / r, n = (w.p0 + w.n) / r - b0; const float * s = p->fo + (QR + D - skip);
    if (o.sg) for (int t = o.sg_from; t < w.n; t += w.n) { // [s | g] of the last tokens
        OK(cudaMemcpy2DAsync(o.sg, 2 * D * 4, s + (size_t) t * (size_t) nk, (size_t) nk * 4, 2 * D * 4, (size_t) (w.n - t), cudaMemcpyDeviceToHost, p->st));
    }
    if (n > 0) {
        const Comp c{s, nk, r, b0, w.p0, p->pend, (const float *) (p->att + a.cn), p->ropes, (int) p->rope0, p->a8, p->kv, on(o.row), on(o.rowd)};
        RUN(k_comp, n, 128, c);
    }
    if (r == 2 && ((w.p0 + w.n) & 1)) OK(cudaMemcpyAsync(p->pend, s + (size_t) (w.n - 1) * (size_t) nk, 2 * D * 4, cudaMemcpyDeviceToDevice, p->st)); // the next wave's first half
    if (n > 0) {
        mul<0>(p, dense(p->att + a.ixk, IDX_D, D, p->a8, D / 128 * D4, n, p->fo, IDX_D));
        const Key k{p->fo, (const float *) (p->att + a.ikn), p->ropes, r, b0, (int) p->rope0, n, p->keys, on(o.key), on(o.keyd)};
        RUN(k_key, warps8(n), 256, k);
    }
    lap(p, L_KV);
}

void pg_pick(PGpu * p, const PWaveIn & w, int l) {
    const int r = ratio(l), nk = (w.p0 + w.n) / r; WaveBuf & b = p->w[w.w];
    p->picked[w.w] = nk > TOPK;
    if (nk <= TOPK) return;
    mul<0>(p, dense(p->att + p->al.ixq, IDX_H * IDX_D, QR, p->qr + (size_t) p->skip * (QR / 128 * D4), QR / 128 * D4, w.n, p->fo, IDX_H * IDX_D));
    RUN(k_quant, warps8((long long) w.n * IDX_H), 256, p->fo, 1, (long long) w.n * IDX_H, p->a8, IDX_D, rope(p, w.p0), IDX_H, 1, 1.f, false);
    for (int t = 0; t < w.n; t += p->sq) {
        const int n = w.n - t < p->sq ? w.n - t : p->sq;
        if ((w.p0 + t + n) / r <= TOPK) continue;
        uint32_t * const keep = b.keep + (size_t) t * (size_t) p->kw;
        RUN(k_score, dim3((unsigned) (nk + 127) / 128, (unsigned) (n + 63) / 64), 256, p->keys, p->a8 + (size_t) t * IDX_H * D4, p->iw + (p->skip + t) * IDX_H, p->sc, nk, n, p->kw && l > CAND_LAYER ? keep : nullptr, p->kw);
        RUN(k_select, n, 256, p->sc, nk, w.p0 + t, r, b.pk + (size_t) t * TOPK);
        if (p->kw && l == CAND_LAYER) RUN(k_keep, n, 256, p->sc, nk, w.p0 + t, keep, p->kw);
    }
    lap(p, L_PICK);
}

// tokens t0 .. t0+wn-1 of the wave, at positions wp0 ..; ropes: of the first one
static void attend(PGpu * p, WaveBuf & b, int l, int lo, int t0, int wn, int wp0, int pos0, int win, int rows, const float * ropes) {
    const PAtt & a = p->al; const int r = ratio(l), kind = yarn_layer(l);
    for (int t = t0; t < t0 + wn; t += P_CH) {
        const int n = t0 + wn - t < P_CH ? t0 + wn - t : P_CH, p0 = wp0 + t - t0; const float * rp = ropes + (size_t) (t - t0) * 2 * ROT;
        mul<0>(p, dense(p->att + a.qb, N_HEAD * D, QR, p->qr + (size_t) (p->skip + t) * (QR / 128 * D4), QR / 128 * D4, n, p->qf, N_HEAD * D));
        RUN(k_quant, warps8((long long) n * N_HEAD * 4), 256, p->qf, 4, (long long) n * N_HEAD, p->q8, D, rp, N_HEAD * 4, kind, 0.04419417382415922f, false); // 1 / sqrt(512)
        lap(p, L_QB);
        const List li{p->dl, p->na, b.pk + (size_t) t * TOPK, p0, n, pos0, lo, r, win, rows};
        RUN(k_lists, n, 128, li);
        RUN(k_scores, n, 128, p->kv.k, p->dl, p->na, p->q8, p->s); lap(p, L_KQ);
        RUN(k_softmax, dim3(N_HEAD / 8, (unsigned) n), 256, p->s, p->dl, p->na, p->kv.s, (const float *) (p->att + a.sink), p->p8); lap(p, L_SOFT);
        RUN(k_values, dim3(4, (unsigned) n), 128, p->kv, p->dl, p->na, p->p8, p->dims + l * D, p->qf); lap(p, L_PV);
        RUN(k_quant, warps8((long long) n * N_HEAD * 4), 256, p->qf, 4, (long long) n * N_HEAD, p->q8, D, rp, N_HEAD * 4, kind, 1.f, true);
        Mul o = dense(p->att + a.woa, GRP_OUT, GRP_IN, p->q8, N_HEAD * 4 * D4, n, p->oa, N_GRP * GRP_OUT); o.wz = (int) (d4_row(GRP_IN) * GRP_OUT); o.yz = GRP_IN / 128 * D4; o.dz = GRP_OUT;
        mul<0>(p, o, N_GRP); lap(p, L_WOA);
        RUN(k_quant, warps8((long long) n * (N_GRP * GRP_OUT / 128)), 256, p->oa, N_GRP * GRP_OUT / 128, (long long) n, p->oa8, 0, (const float *) nullptr, 1, 0, 1.f, false);
        mul<0>(p, dense(p->att + a.wob, E, N_GRP * GRP_OUT, p->oa8, N_GRP * GRP_OUT / 128 * D4, n, b.y + (size_t) t * E, E)); lap(p, L_WOB);
    }
}
void pg_attend(PGpu * p, const PWaveIn & w, int l, int lo) { attend(p, p->w[w.w], l, lo, 0, w.n, w.p0, w.pos0, 0, P_KWIN, rope(p, w.p0)); }

// ---- waves of several chats ----
static const float * srope(PGpu * p, const PSeg & s) { return p->ropes + (size_t) (s.rope + 1) * 2 * ROT; } // of its first token; the one before it is there too
static Kv krows(PGpu * p, int at) { return Kv{p->kv.k + (size_t) at * 4 * D4, p->kv.v + (size_t) at * D, p->kv.s + at}; }
void pgs_ropes(PGpu * p, const PSeg & s) { RUN(k_ropes, s.n + 1, 64, p->ropes + (size_t) s.rope * 2 * ROT, (long long) s.p0 - 1); }
void pgs_window(PGpu * p, const PSeg & s, int l, int n, const int16_t * rows, int ring, int64_t pos, const float * d) { if (n > 0) RUN(k_in_rows, n, 128, on(rows), on(d), ring, (long long) pos, p->kv, s.win + WIN - n, p->dims + l * D); }
void pgs_rows(PGpu * p, const PSeg & s, int n, const int16_t * rows, const float * d) { for (int i = 0; i < n; i += 65535) RUN(k_in_rows, n - i < 65535 ? n - i : 65535, 128, on(rows) + (size_t) i * D, on(d) + i, 0, 0ll, p->kv, s.rows + i, (const float *) nullptr); }
void pgs_keys(PGpu * p, const PSeg & s, int n, const int16_t * keys, const float * d) { if (n > 0) RUN(k_in_keys, warps8(n), 256, on(keys), on(d), p->keys + (size_t) s.keys * D4, n); }
void pgs_pend(PGpu * p, const PSeg & s, const float * sg) { RUN(k_out, 1, 256, (const float4 *) on(sg), (float4 *) (p->pend + (size_t) s.id * 2 * D), 2 * D / 4); }
void pgs_kv(PGpu * p, const PWaveIn & w, int l, const PSeg * seg, const PKvOut * outs, int ns) {
    const PAtt & a = p->al; WaveBuf & b = p->w[w.w]; const int r = ratio(l), nk = a.nk; const bool src = is_kv_source(l), ix = is_index_layer(l); p->skip = 0;
    mul<0>(p, dense(p->att + a.kv, nk, E, b.xq, E / 128 * D4, w.n, p->fo, nk));
    for (int i = 0; i < ns; ++i) {
        const PSeg & s = seg[i]; const PKvOut & o = outs[i]; const float * f0 = p->fo + (size_t) s.t0 * (size_t) nk;
        const Fin f{f0, nk, s.n, nk, (const float *) (p->att + a.qn), (const float *) (p->att + a.kn), p->dims + l * D, srope(p, s) + (yarn_layer(l) ? ROT : 0), p->qr + (size_t) s.t0 * (QR / 128 * D4), p->kv, s.win + WIN, on(o.kv), on(o.kvd), ix ? p->iw + (size_t) s.t0 * IDX_H : nullptr, nk - IDX_H};
        RUN(k_fin, s.n, 448, f);
        if (src && o.sg) OK(cudaMemcpy2DAsync(o.sg, 2 * D * 4, f0 + (size_t) o.sg_from * (size_t) nk + QR + D, (size_t) nk * 4, 2 * D * 4, (size_t) (s.n - o.sg_from), cudaMemcpyDeviceToHost, p->st));
    }
    // the matmuls below reuse the output buffer from its start: what they still need lies behind the ones done, so the rows go first
    if (src) {
        int at = 0; int nr[N_LANE], b0[N_LANE], a0[N_LANE];
        for (int i = 0; i < ns; ++i) {
            const PSeg & s = seg[i]; const PKvOut & o = outs[i]; b0[i] = s.p0 / r; nr[i] = (s.p0 + s.n) / r - b0[i]; a0[i] = at; at += nr[i]; if (nr[i] < 1) continue;
            const Comp c{p->fo + (size_t) s.t0 * (size_t) nk + QR + D, nk, r, b0[i], s.p0, p->pend + (size_t) s.id * 2 * D, (const float *) (p->att + a.cn), p->ropes + (size_t) s.rope * 2 * ROT, s.p0 - 1, p->a8 + (size_t) a0[i] * (D / 128 * D4), krows(p, s.rows - P_KWIN), on(o.row), on(o.rowd)};
            RUN(k_comp, nr[i], 128, c);
        }
        if (at) mul<0>(p, dense(p->att + a.ixk, IDX_D, D, p->a8, D / 128 * D4, at, p->fo, IDX_D));
        for (int i = 0; i < ns; ++i) if (nr[i] > 0) {
            const PSeg & s = seg[i]; const PKvOut & o = outs[i];
            const Key k{p->fo + (size_t) a0[i] * IDX_D, (const float *) (p->att + a.ikn), p->ropes + (size_t) s.rope * 2 * ROT, r, b0[i], s.p0 - 1, nr[i], p->keys + (size_t) s.keys * D4, on(o.key), on(o.keyd)};
            RUN(k_key, warps8(nr[i]), 256, k);
        }
    }
    lap(p, L_KV);
}
void pgs_pick(PGpu * p, const PWaveIn & w, int l, const PSeg * seg, int ns) {
    const int r = ratio(l); WaveBuf & b = p->w[w.w]; bool any = false;
    for (int i = 0; i < ns; ++i) any = any || (seg[i].p0 + seg[i].n) / r > TOPK;
    if (!any) return;
    mul<0>(p, dense(p->att + p->al.ixq, IDX_H * IDX_D, QR, p->qr, QR / 128 * D4, w.n, p->fo, IDX_H * IDX_D));
    for (int i = 0; i < ns; ++i) {
        const PSeg & s = seg[i]; const int nk = (s.p0 + s.n) / r; if (nk <= TOPK) continue;
        RUN(k_quant, warps8((long long) s.n * IDX_H), 256, p->fo + (size_t) s.t0 * IDX_H * IDX_D, 1, (long long) s.n * IDX_H, p->a8 + (size_t) s.t0 * IDX_H * D4, IDX_D, srope(p, s), IDX_H, 1, 1.f, false);
        for (int t = 0; t < s.n; t += p->sq) {
            const int n = s.n - t < p->sq ? s.n - t : p->sq, at = s.t0 + t;
            if ((s.p0 + t + n) / r <= TOPK) continue;
            const bool two = nk > CAND_ALL; uint32_t * const keep = b.keep + (size_t) at * (size_t) p->kw;
            RUN(k_score, dim3((unsigned) (nk + 127) / 128, (unsigned) (n + 63) / 64), 256, p->keys + (size_t) s.keys * D4, p->a8 + (size_t) at * IDX_H * D4, p->iw + (size_t) at * IDX_H, p->sc, nk, n, two && l > CAND_LAYER ? keep : nullptr, p->kw);
            RUN(k_select, n, 256, p->sc, nk, s.p0 + t, r, b.pk + (size_t) at * TOPK);
            if (two && l == CAND_LAYER) RUN(k_keep, n, 256, p->sc, nk, s.p0 + t, keep, p->kw);
        }
    }
    lap(p, L_PICK);
}
void pgs_attend(PGpu * p, const PWaveIn & w, int l, const PSeg * seg, const int * lo, int ns) {
    for (int i = 0; i < ns; ++i) { const PSeg & s = seg[i]; attend(p, p->w[w.w], l, lo[i], s.t0, s.n, s.p0, s.p0, s.win, s.rows, srope(p, s)); }
}
void pgs_last(PGpu * p, const PWaveIn & w, const PSeg & s, float * R, float * pre) {
    WaveBuf & b = p->w[w.w]; const int t = s.t0 + s.n - 1;
    RUN(k_out, 8, 256, (const float4 *) (b.R + (size_t) t * S * E), (float4 *) on(R), S * E / 4); RUN(k_out, 1, 32, (const float4 *) (b.mix[b.cur] + t), (float4 *) on(pre), 1);
}
void pgs_features(PGpu * p, const PWaveIn & w, const PSeg & s, int last, float * out, int stride) { RUN(k_features, last, 128, p->w[w.w].R + (size_t) (s.t0 + s.n - last) * S * E, on(out), stride); }

void pg_ffn_in(PGpu * p, const PWaveIn & w, const uint8_t * image, char * xcpu, int * ids, float * wts) {
    await(p, 1);
    const PFfn & f = p->fl; WaveBuf & b = p->w[w.w];
    col(p, w, p->ffn, f.fn, f.nw, f.hc, true, false, true);
    mul<0>(p, dense(p->ffn + f.rt, N_EXP, E, b.xq, E / 128 * D4, w.n, p->fo, N_EXP));
    RUN(k_route, warps8(w.n), 256, p->fo, (const float *) (p->ffn + f.bias), on(image), on(ids), on(wts), w.n);
    RUN(k_xcpu, warps8((long long) w.n * (E / 128)), 256, b.xq, (char *) p->fo, w.n);
    OK(cudaMemcpyAsync(xcpu, p->fo, (size_t) w.n * (E / 128) * 160, cudaMemcpyDeviceToHost, p->st)); // faster than a kernel's writes to the host
    lap(p, L_ROUTE);
}
void pg_shexp(PGpu * p, const PWaveIn & w) {
    const PFfn & f = p->fl; WaveBuf & b = p->w[w.w];
    mul<0>(p, dense(p->ffn + f.ug, 2 * FF, E, b.xq, E / 128 * D4, w.n, p->fo, 2 * FF));
    RUN(k_glu, warps8((long long) w.n * (FF / 128)), 256, p->fo, p->a8, w.n);
    mul<0>(p, dense(p->ffn + f.down, E, FF, p->a8, FF / 128 * D4, w.n, b.y, E));
    lap(p, L_SHEXP);
}
void pg_pairs(PGpu * p, int w, const int * tok, const float * wt, int n) {
    if (n < 1) return;
    RUN(k_out, 8, 256, (const float4 *) on(tok), (float4 *) p->w[w].ptok, (n + 3) / 4); RUN(k_out, 8, 256, (const float4 *) on(wt), (float4 *) p->w[w].pwt, (n + 3) / 4);
}
void pg_expert(PGpu * p, const PWaveIn & w, int slot, int at, int n) {
    WaveBuf & b = p->w[w.w]; const char * x = p->ring + (size_t) slot * P_SLOT;
    Mul u{}; u.w = x; u.stride = 2608; u.m = 2 * FF; u.k = E; u.y = b.xq; u.yi = b.ptok + at; u.step = E / 128 * D4; u.n = n; u.d = p->fo; u.ld = 2 * FF;
    mul<1>(p, u);
    RUN(k_glu, warps8((long long) n * (FF / 128)), 256, p->fo, p->a8, n);
    Mul d{}; d.w = x + (size_t) 2 * FF * 2608; d.stride = 1184; d.m = E; d.k = FF; d.y = p->a8; d.step = FF / 128 * D4; d.n = n; d.d = b.y; d.ld = E; d.oi = b.ptok + at; d.ow = b.pwt + at;
    mul<1>(p, d); lap(p, L_EXP);
}
void pg_host_y(PGpu * p, const PWaveIn & w, const float * y) {
    // on the experts' stream: the copy engine stays with a stream that always has work, another one would wait tens of ms
    OK(cudaMemcpyAsync(p->w[w.w].yc, y, (size_t) w.n * E * 4, cudaMemcpyHostToDevice, p->fill)); OK(cudaEventRecord(p->ev_y, p->fill)); OK(cudaStreamWaitEvent(p->st, p->ev_y, 0));
}
void pg_features(PGpu * p, const PWaveIn & w, int from, float * out, int stride) { RUN(k_features, w.n - from, 128, p->w[w.w].R + (size_t) from * S * E, on(out), stride); }
void pg_last(PGpu * p, const PWaveIn & w, float * R, float * pre) {
    WaveBuf & b = p->w[w.w];
    RUN(k_out, 8, 256, (const float4 *) (b.R + (size_t) (w.n - 1) * S * E), (float4 *) on(R), S * E / 4); RUN(k_out, 1, 32, (const float4 *) (b.mix[b.cur] + (w.n - 1)), (float4 *) on(pre), 1);
}

// ---- pictures ----
void pg_pic_begin(PGpu * p, const char * weights, const float * x, const float * turns, int vh, int vw) {
    gpu_stop(p->g); pg_ready(p);
    PGpu::Pic & v = p->pic; const int n = vh * vw, np = (n + 127) & ~127, tk = (vh + 2) / 3 * ((vw + 2) / 3); const size_t N = (size_t) np;
    char * base = nullptr; size_t at = 0; const auto get = [&](auto *& q, size_t b) { q = (std::remove_reference_t<decltype(q)>) (base + at); at += p_pad(b); };
    const size_t join = (size_t) tk * E * 6, mid = N * 2 * V_FF * 4;
    const auto lay = [&] {
        at = 0; get(v.wt, P_VIS); get(v.R, N * V_W * 4); get(v.y, N * V_W * 4); get(v.act, N * d4_row(V_FF) * 2); get(v.fo, join > mid ? join : mid); get(v.qv, N * V_W); get(v.kv, N * V_W); get(v.qs, N * V_HEAD * 8); get(v.ks, N * V_HEAD * 8);
        get(v.vt, (size_t) tk * d4_row(9 * V_W) > N * d4_row(V_W) ? (size_t) tk * d4_row(9 * V_W) : N * d4_row(V_W)); get(v.turns, (size_t) (vh > vw ? vh : vw) * 128);
    };
    lay(); if (at > p->bytes) { fprintf(stderr, "prompt: no room for a picture\n"); abort(); }
    const size_t off = (p->bytes - at) & ~(size_t) 4095; base = p->block + off; lay(); if (off < p->low) p->low = off; p->used = p->bytes - (p->off < p->low ? p->off : p->low);
    v.vh = vh; v.vw = vw; v.n = n; v.np = np;
    OK(cudaMemcpyAsync(v.wt, weights, P_VIS, cudaMemcpyHostToDevice, p->st)); OK(cudaMemcpyAsync(v.R, x, (size_t) n * V_W * 4, cudaMemcpyHostToDevice, p->st)); OK(cudaMemcpyAsync(v.turns, turns, (size_t) (vh > vw ? vh : vw) * 128, cudaMemcpyHostToDevice, p->st));
}
void pg_pic_layer(PGpu * p, int l) {
    constexpr PVis f = p_vis(); const PGpu::Pic & v = p->pic; const char * const w = v.wt + f.size * (size_t) l; const int n = v.n, tiles = v.np / 128; const unsigned ng = (unsigned) n; const size_t lo = (size_t) v.np * (V_FF / 128) * D4;
    RUN(k_vstep, ng, 256, (VStep{v.R, l ? v.y : nullptr, nullptr, (const float *) (w + f.n1), v.act, v.act + lo})); lap(p, L_VREST);
    mul_fine(p, dense(w + f.qkv, 3 * V_W, V_W, v.act, V_W / 128 * D4, n, v.fo, 3 * V_W), lo); lap(p, L_VMUL);
    const float * const b = (const float *) (w + f.qkvb);
    RUN(k_vturn, warps8((long long) n * (V_HEAD / 2)), 256, v.fo, b, v.turns, v.vw, 0.125f, v.qv, v.qs, n, v.np); lap(p, L_VREST); // 1 / sqrt(64)
    RUN(k_vturn, warps8((long long) n * (V_HEAD / 2)), 256, v.fo + V_W, b + V_W, v.turns, v.vw, 1.f, v.kv, v.ks, n, v.np); lap(p, L_VREST);
    RUN(k_vcols, dim3((unsigned) tiles, V_HEAD), 256, v.fo + 2 * V_W, b + 2 * V_W, v.vt, n, tiles); lap(p, L_VREST);
    RUN(k_vatt, dim3((unsigned) tiles, V_HEAD), 256, (VAtt{v.qv, v.kv, v.qs, v.ks, v.vt, v.y, n, v.np})); lap(p, L_VATT);
    RUN(k_vfine, warps8((long long) n * (V_W / 128)), 256, v.y, v.act, v.act + lo, (long long) n * (V_W / 128)); lap(p, L_VREST);
    mul_fine(p, dense(w + f.wo, V_W, V_W, v.act, V_W / 128 * D4, n, v.y, V_W), lo); lap(p, L_VMUL);
    RUN(k_vstep, ng, 256, (VStep{v.R, v.y, (const float *) (w + f.wob), (const float *) (w + f.n2), v.act, v.act + lo})); lap(p, L_VREST);
    mul_fine(p, dense(w + f.gu, 2 * V_FF, V_W, v.act, V_W / 128 * D4, n, v.fo, 2 * V_FF), lo); lap(p, L_VMUL);
    RUN(k_vglu, warps8((long long) n * (V_FF / 128)), 256, v.fo, v.act, v.act + lo, n); lap(p, L_VREST);
    mul_fine(p, dense(w + f.down, V_W, V_FF, v.act, V_FF / 128 * D4, n, v.y, V_W), lo); lap(p, L_VMUL);
}
void pg_pic_end(PGpu * p, uint16_t * out) {
    constexpr PJoin f = p_join(); const PGpu::Pic & v = p->pic; const char * const w = v.wt + p_vis().size * V_LAYER; const int tw = (v.vw + 2) / 3, tk = (v.vh + 2) / 3 * tw;
    RUN(k_vstep, (unsigned) v.n, 256, (VStep{v.R, v.y, nullptr, (const float *) (w + f.norm), v.act, nullptr}));
    RUN(k_vjoin, (unsigned) tk, 256, (const int4 *) v.act, (int4 *) v.vt, v.vh, v.vw, tw);
    mul<0>(p, dense(w + f.a, E, 9 * V_W, v.vt, 9 * V_W / 128 * D4, tk, v.fo, E));
    RUN(k_vgelu, warps8((long long) tk * (E / 128)), 256, v.fo, (const float *) (w + f.ab), v.act, tk);
    mul<0>(p, dense(w + f.b, E, E, v.act, E / 128 * D4, tk, v.fo, E));
    const long long all = (long long) tk * E; RUN(k_vout, (unsigned) ((all + 255) / 256), 256, v.fo, (const float *) (w + f.bb), all);
    OK(cudaMemcpyAsync(out, v.fo + all, (size_t) all * 2, cudaMemcpyDeviceToHost, p->st));
}

// ---- expert slots ----
void pg_fill(PGpu * p, size_t at, const void * src, size_t n, int r) { OK(cudaMemcpyAsync(p->ring + at, src, n, cudaMemcpyHostToDevice, p->fill)); OK(cudaEventRecord(p->ring_ev[r], p->fill)); }
bool pg_fill_free(PGpu * p, int r) { const cudaError_t e = cudaEventQuery(p->ring_ev[r]); if (e == cudaErrorNotReady) return false; OK(e); return true; }
void pg_filled(PGpu * p, int slot) { OK(cudaEventRecord(p->slot_ev[slot], p->fill)); }
void pg_use(PGpu * p, int slot) { OK(cudaStreamWaitEvent(p->st, p->slot_ev[slot], 0)); }

int pg_mark(PGpu * p) { const unsigned m = p->marks++; OK(cudaEventRecord(p->mark[m & (PGpu::NM - 1)], p->st)); return (int) m; }
bool pg_done(PGpu * p, int m) { const cudaError_t e = cudaEventQuery(p->mark[(unsigned) m & (PGpu::NM - 1)]); if (e == cudaErrorNotReady) return false; OK(e); return true; }
double pg_ms(PGpu * p, int a, int b) { float ms = 0; if (cudaEventElapsedTime(&ms, p->mark[(unsigned) a & (PGpu::NM - 1)], p->mark[(unsigned) b & (PGpu::NM - 1)]) != cudaSuccess) return -1; return ms; }
void pg_sync(PGpu * p) { OK(cudaStreamSynchronize(p->st)); }

static void * find(PGpu * p, int w, const char * what) {
    const WaveBuf & b = p->w[w]; const struct { const char * n; void * a; } t[] = {{"R", b.R}, {"y", b.y}, {"yc", b.yc}, {"xq", b.xq}, {"mix", b.mix[b.cur]}, {"pk", b.pk}, {"fo", p->fo}, {"qr", p->qr}, {"qf", p->qf}, {"q8", p->q8}, {"s", p->s}, {"oa", p->oa}, {"kk", p->kv.k}, {"kv", p->kv.v}, {"ks", p->kv.s}, {"keys", p->keys}, {"ropes", p->ropes}, {"dl", p->dl}, {"na", p->na}, {"iw", p->iw}, {"a8", p->a8}, {"sc", p->sc}, {"ring", p->ring}, {"att", p->att}, {"ffn", p->ffn}};
    for (const auto & e : t) if (!strcmp(e.n, what)) return e.a;
    fprintf(stderr, "no buffer %s\n", what); abort();
}
int pg_peek(PGpu * p, int w, const char * what, void * out, size_t n) { pg_sync(p); OK(cudaMemcpy(out, find(p, w, what), n, cudaMemcpyDeviceToHost)); return 0; }
void pg_poke(PGpu * p, int w, const char * what, const void * in, size_t n) { OK(cudaMemcpyAsync(find(p, w, what), in, n, cudaMemcpyHostToDevice, p->st)); pg_sync(p); } // a plain cudaMemcpy may return before the data is there

void pg_test_mul(PGpu * p, bool fp4, int m, int k, int n) { // "ring" x "xq" -> "fo"
    Mul a = dense(p->ring, m, k, p->w[0].xq, k / 128 * D4, n, p->fo, m);
    if (fp4) { a.stride = (4 + k / 128 + 15 & ~15) + k / 2; mul<1>(p, a); } else mul<0>(p, a);
}

} // namespace rx
