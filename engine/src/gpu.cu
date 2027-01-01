// The persistent kernel: 30 blocks stay on the card and take jobs from a mailbox in host memory, ~1 us to post one. An
// attention job runs from the sublayer's input to the GPU heads' share of its output, so nothing crosses PCIe in between.
#include "config.h"
#include "gpu.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

using namespace rx;
#define DEV static __device__ __forceinline__
#define DEVN static __device__ __noinline__

namespace {

constexpr int NT = 256, SMEM = 32 * 1024 - 256, CAP = WIN + TOPK, RINGG = 256, MAXH = 48;
constexpr int MAX_CAND = 16384;

enum { J_EXIT, J_STEP, J_ATT1, J_ATT2, J_SHEXP, J_ENGRAM, J_HEAD, J_ROWS, J_ATT };

struct Job {
    int type, l, B, a;                  // a: win_lo (att2), first group (engram, head), pick or not (att1)
    const char * x;                     // host activations
    const void * in;                    // host arguments
    float * y[4];
    int b, c, pad, same;                 // b: groups (engram, head), c: leading dimension (head)
};
static_assert(sizeof(Job) % 16 == 0, "copied as int4");

struct Mbox {
    alignas(64) volatile int seq; volatile int soon; // soon: the next job's number once it is near: then it is watched closely
    alignas(64) volatile int done;
    alignas(64) volatile int state;
    alignas(64) Job job[16];
    volatile unsigned long long t[2][256]; // card clock: job seen, job done (gpu_times)
    volatile unsigned long long st[9][40]; volatile int ns[9]; // by job kind, with RX_STAGES
};
struct Dev {
    unsigned bar, fin; volatile int cmd; int seq;
    Job job;
    int B, pad[3];
    alignas(16) GpuPick pick[N_LANE];
    alignas(16) int nk[MAX_STEP];
    alignas(16) GpuStep step;
    alignas(16) int na[MAX_STEP];
    alignas(16) float cx[MAX_STEP];
    uint32_t meta[LANE_STEP][4], hist[LANE_STEP][2048];
    int ns; unsigned long long st[40];
};
struct Bufs {
    const char * w;
    int8_t * xq; float * xd;            // sublayer input [B][E]
    float * f;                          // matmul output [B][2*FF]
    int8_t * qq; float * qd;            // qr [B][QR]
    float * q, * o;                     // [B][MAXH][D]
    float * sc;                         // [B][MAXH][CAP]
    int8_t * gq; float * gd;            // wo_a's input [B][8][GRP_IN], wo_b's [B][8192] behind the switch
    float * oa;
    uint32_t * dl;                      // [B][CAP] rows of the cache
    uint32_t * lst;                     // [B][TOPK] pool slots
    int pool0;                          // first row of the pool: the windows, GPU_WIN rows a chat, come before it
    half * k;                           // [pool0 + pool][D]: rows as values
    int * k8;                           // the same rows as keys, [16 + D/4]: a scale per 32, then int8
    int * q8;                           // queries the same way, [B][MAXH][16 + D/4]
    int * key[4];                       // [rows][36]: 4 scales, 128 int8
    int * iq; float * iw, * is;         // [B*32][36], [B][32], [B][score_row(n)]
    uint8_t * keep; int n_keep;         // [B][n_keep]: the blocks of rows that the layers after CAND_LAYER may search
    int * cidx; uint32_t * cu; int * dout; // of the queries of one chat
    const GpuLayer * layer;
};

#define GQ6(nb) ((((size_t) (nb)) * 840 + 127) & ~(size_t) 127) // gq6_group on the card
DEV int lop3_f8(int a, int b, int c) { int r; asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; } // a | (b & c)
DEV unsigned long long gpu_ns() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

// every thread's writes, then all blocks
#ifdef RX_STAGES // times of a job's stages, for tuning: block 0 stamps each barrier
#define STAGES(...) __VA_ARGS__
#else
#define STAGES(...)
#endif
DEV void sync(Dev * dev, unsigned & gen) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        gen += gridDim.x;
        atomicAdd(&dev->bar, 1u);
        while ((int) (*(volatile unsigned *) &dev->bar - gen) < 0) { }
        __threadfence();
        STAGES(if (blockIdx.x == 0 && dev->ns < 40) dev->st[dev->ns++] = gpu_ns();)
    }
    __syncthreads();
}

// Rows [4*ga, 4*gb) of a Q6 matrix, its blocks b0 .. b1-1 of 256 inputs, times NC activations (int8 q [c][sq], a scale per 32
// in d [c][sd], both from block b0 on; they pass through shared memory). One warp a group: 8 lanes a row, each lane 32 weights
// of a block. out(c, group, float4) runs on one lane.
template <int NC, class Out>
DEVN void q6_core(const char * w, int nb, int ga, int gb, const int8_t * q, int sq, const float * d, int sd, char * smem, Out out, int b0, int b1) {
    const int K = (b1 - b0) * 256, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, k = lane & 7;
    const bool sw = k >= 4;
    const int o1 = 32 * k + (sw ? 16 : 0), o2 = 32 * k + (sw ? 0 : 16);
    int8_t * sxq = (int8_t *) smem; float * sxd = (float *) (smem + NC * K);
    __syncthreads();
    for (int i = tid; i < NC * K / 16; i += NT) { const int c = i / (K / 16), j = i % (K / 16); ((int4 *) sxq)[i] = __ldcg((const int4 *) (q + (long long) c * sq) + j); }
    for (int i = tid; i < NC * K / 128; i += NT) { const int c = i / (K / 128), j = i % (K / 128); ((float4 *) sxd)[i] = __ldcg((const float4 *) (d + (long long) c * sd) + j); }
    __syncthreads();
    const size_t gr = ((size_t) nb * 840 + 127) & ~(size_t) 127;
    for (int G = ga + warp; G < gb; G += NT / 32) {
        float acc[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.f;
        const char * base = w + G * gr;
        int4 ql = __ldg((const int4 *) (base + b0 * 768 + lane * 16)); uint2 qh = __ldg((const uint2 *) (base + b0 * 768 + 512 + lane * 8));
        char2 sc = __ldg((const char2 *) (base + nb * 768 + b0 * 64 + lane * 2)); unsigned short df = __ldg((const unsigned short *) (base + nb * 832 + b0 * 8 + (lane >> 3) * 2));
        for (int ib = b0; ib < b1; ++ib) { // the next block's loads are in flight while this one is computed
            const int nx = min(ib + 1, b1 - 1);
            const int4 nql = __ldg((const int4 *) (base + nx * 768 + lane * 16)); const uint2 nqh = __ldg((const uint2 *) (base + nx * 768 + 512 + lane * 8));
            const char2 nsc = __ldg((const char2 *) (base + nb * 768 + nx * 64 + lane * 2)); const unsigned short ndf = __ldg((const unsigned short *) (base + nb * 832 + nx * 8 + (lane >> 3) * 2));
            const float dw = __half2float(__ushort_as_half(df)), f1 = dw * (float) sc.x, f2 = dw * (float) sc.y;
            constexpr int LO = 0x0F0F0F0F, HI = 0x30303030, A = 0x60606060, X = 0x80808080; // weight + 32 -> int8
            const int a0 = (lop3_f8(ql.x & LO, qh.x, HI) + A) ^ X, a1 = (lop3_f8(ql.y & LO, qh.x >> 2, HI) + A) ^ X;
            const int a2 = (lop3_f8(ql.z & LO, qh.x << 2, HI) + A) ^ X, a3 = (lop3_f8(ql.w & LO, qh.x << 4, HI) + A) ^ X;
            const int b0_ = (lop3_f8((ql.x >> 4) & LO, qh.y, HI) + A) ^ X, b1_ = (lop3_f8((ql.y >> 4) & LO, qh.y >> 2, HI) + A) ^ X;
            const int b2_ = (lop3_f8((ql.z >> 4) & LO, qh.y << 2, HI) + A) ^ X, b3_ = (lop3_f8((ql.w >> 4) & LO, qh.y << 4, HI) + A) ^ X;
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const int8_t * xc = sxq + c * K + (ib - b0) * 256; const float * dc = sxd + c * (K / 32) + (ib - b0) * 8;
                const int4 x = *(const int4 *) (xc + o1), y = *(const int4 *) (xc + o2);
                int s1 = __dp4a(a0, x.x, 0); s1 = __dp4a(a1, x.y, s1); s1 = __dp4a(a2, x.z, s1); s1 = __dp4a(a3, x.w, s1);
                int s2 = __dp4a(b0_, y.x, 0); s2 = __dp4a(b1_, y.y, s2); s2 = __dp4a(b2_, y.z, s2); s2 = __dp4a(b3_, y.w, s2);
                acc[c] = fmaf(dc[k], fmaf(f1, (float) s1, f2 * (float) s2), acc[c]);
            }
            if (ib + 1 < b1) { ql = nql; qh = nqh; sc = nsc; df = ndf; }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float v = acc[c];
            v += __shfl_xor_sync(~0u, v, 1); v += __shfl_xor_sync(~0u, v, 2); v += __shfl_xor_sync(~0u, v, 4);
            // the four rows' sums on lane c
            float4 r; r.x = __shfl_sync(~0u, v, 0); r.y = __shfl_sync(~0u, v, 8); r.z = __shfl_sync(~0u, v, 16); r.w = __shfl_sync(~0u, v, 24);
            if (lane == c) out(c, G, r);
        }
    }
}

// skip: blocks at the rows' start that are left out (q and d begin behind them). Activations that do not fit in shared memory
// go in two halves
__device__ float4 q6_half[8][32768];                // the first half's sums, a place for every group of 4 rows
template <int NC, class Out>
DEV void q6_fit(const char * w, int nb, int ga, int gb, const int8_t * q, int sq, const float * d, int sd, char * smem, Out out, int skip = 0) {
    if ((nb - skip) * 288 * NC <= SMEM) { q6_core<NC>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip, nb); return; }
    const int h = (nb - skip + 1) / 2;
    q6_core<NC>(w, nb, ga, gb, q, sq, d, sd, smem, [] (int c, int G, float4 v) { q6_half[c][G] = v; }, skip, skip + h);
    q6_core<NC>(w, nb, ga, gb, q + h * 256, sq, d + h * 8, sd, smem, [=] (int c, int G, float4 v) { const float4 u = q6_half[c][G]; out(c, G, make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w)); }, skip + h, nb);
}

// groups [ga, gb) for B activations, 8 at most
template <class Out>
DEV void q6_eight(int B, const char * w, int nb, int ga, int gb, const int8_t * q, int sq, const float * d, int sd, char * smem, Out out, int skip) {
    switch (B) {
        case 1: q6_fit<1>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        case 2: q6_fit<2>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        case 3: q6_fit<3>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        case 4: q6_fit<4>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        case 5: q6_fit<5>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        case 6: q6_fit<6>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        case 7: q6_fit<7>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
        default: q6_fit<8>(w, nb, ga, gb, q, sq, d, sd, smem, out, skip); break;
    }
}
template <class Out> // more of them: apart, so that the steps of one chat keep their registers
DEVN void q6_wide(int B, const char * w, int nb, int ga, int gb, const int8_t * q, int sq, const float * d, int sd, char * smem, Out out, int skip) {
    for (int c0 = 0; c0 < B; c0 += 8) q6_eight(min(8, B - c0), w, nb, ga, gb, q + c0 * (long long) sq, sq, d + c0 * (long long) sd, sd, smem, [=] (int c, int G, float4 v) { out(c0 + c, G, v); }, skip);
}
template <class Out>
DEV void q6_range(int B, const char * w, int nb, int ga, int gb, const int8_t * q, int sq, const float * d, int sd, char * smem, Out out, int skip = 0) {
    if (B > 8) q6_wide(B, w, nb, ga, gb, q, sq, d, sd, smem, out, skip); else q6_eight(B, w, nb, ga, gb, q, sq, d, sd, smem, out, skip);
}
// the block's share of groups [0, n)
template <class Out>
DEV void q6_mul(int B, const char * w, int nb, int n, const int8_t * q, int sq, const float * d, int sd, char * smem, Out out, int g0 = 0, int skip = 0) {
    const int ga = g0 + (int) ((long long) n * blockIdx.x / gridDim.x), gb = g0 + (int) ((long long) n * (blockIdx.x + 1) / gridDim.x);
    if (ga < gb) q6_range(B, w, nb, ga, gb, q, sq, d, sd, smem, out, skip);
}

// a warp: 32 floats -> int8 and their scale
DEV void quant32(float v, int8_t * q, float * d) {
    float m = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    const int lane = threadIdx.x & 31;
    q[lane] = (int8_t) __float2int_rn(m > 1e-35f ? v * (127.f / m) : 0.f);
    if (lane == 0) *d = m / 127.f;
}

// a quarter-warp (8 threads): 32 aligned floats -> 8 packed int32s (32 int8) and 1 scale
DEV void quant32_vec4(const float * src, int8_t * dst_q, float * dst_d) {
    const int sub = threadIdx.x & 7;
    const float4 v = __ldcg((const float4 *) src + sub);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    const float id = m > 1e-35f ? 127.f / m : 0.f;
    const uint32_t q0 = (uint32_t) __float2int_rn(v.x * id) & 0xffu;
    const uint32_t q1 = (uint32_t) __float2int_rn(v.y * id) & 0xffu;
    const uint32_t q2 = (uint32_t) __float2int_rn(v.z * id) & 0xffu;
    const uint32_t q3 = (uint32_t) __float2int_rn(v.w * id) & 0xffu;
    ((int *) dst_q)[sub] = (int) (q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
    if (sub == 0) *dst_d = m / 127.f;
}

DEV float block_sum(float v, float * s8) { // sum over the block's threads
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if ((threadIdx.x & 31) == 0) s8[threadIdx.x >> 5] = v;
    __syncthreads();
    v = 0;
#pragma unroll
    for (int i = 0; i < NT / 32; ++i) v += s8[i];
    __syncthreads();
    return v;
}

// host activations [B][act_bytes(n)] -> device, 16 bytes a load
DEV void load_act(const char * x, int B, int n, int8_t * q, float * d) {
    const int st = (n + n / 32 * 8 + n / 16 * 2 + 63) & ~63, m = (n + n / 8) / 16; // int8, then the float scales
    for (int i = blockIdx.x * NT + threadIdx.x; i < B * m; i += gridDim.x * NT) {
        const int b = i / m, j = i % m;
        const int4 v = __ldcv((const int4 *) (x + (long long) b * st) + j);
        if (j < n / 16) ((int4 *) (q + (long long) b * n))[j] = v; else ((int4 *) (d + (long long) b * (n / 32)))[j - n / 16] = v;
    }
}

DEV float2 turn(const float * rope, int i, float2 v, bool back) { // pair i of the 32
    const float c = __ldcg(rope + i), s = back ? -__ldcg(rope + 32 + i) : __ldcg(rope + 32 + i);
    return make_float2(v.x * c - v.y * s, v.x * s + v.y * c);
}

// ---- attention ----
// Scores of 16 rows at a time against all NH heads of a query, int8: a warp takes two rows, a lane 32 dims of one. The
// queries fit in shared memory whole; blocks take contiguous ranges of units so each block loads q8 once per query.
template <int NH>
DEVN void att_scores(const Bufs & b, const Dev * dev, int B, char * smem) {
    constexpr int W = 16 + D / 4, MI = 0x4B400000; constexpr float MF = 12582912.f; // an int sum seeded with MI is the float MF + sum
    const int tid = threadIdx.x, warp = tid >> 5, k = tid & 15, hi = (tid >> 4) & 1;
    int * const sq = (int *) smem;
    int na[MAX_STEP], cum[MAX_STEP + 1]; cum[0] = 0;
    for (int a = 0; a < B; ++a) { na[a] = __ldcg(dev->na + a); cum[a + 1] = cum[a] + (na[a] + 15) / 16; }
    const int tot = cum[B];
    const int u0 = (int) ((long long) tot * blockIdx.x / gridDim.x), u1 = (int) ((long long) tot * (blockIdx.x + 1) / gridDim.x);
    int held = -1;
    for (int a = 0; a < B; ++a) {
        const int ua = max(u0, cum[a]), ub = min(u1, cum[a + 1]);
        if (ua >= ub) continue;
        const int n = na[a];
        if (held != a) {
            __syncthreads();
            for (int i = tid; i < NH * (W / 4); i += NT) {
                const int h = i / (W / 4), j = i % (W / 4);
                const int dst = j < 4 ? i : h * (W / 4) + 4 + ((j - 4) & 1) * 16 + ((j - 4) >> 1);
                ((int4 *) sq)[dst] = __ldcg((const int4 *) (b.q8 + a * MAXH * W) + i);
            }
            __syncthreads();
            held = a;
        }
        for (int u = ua; u < ub; ++u) {
            const int r0 = (u - cum[a]) * 16;
            const int r = r0 + 2 * warp + hi; const bool on = r < n;
            const int * kr = b.k8 + (long long) (on ? __ldcg(b.dl + a * CAP + r) : 0) * W;
            const int4 x = __ldcg((const int4 *) (kr + 16) + 2 * k), y = __ldcg((const int4 *) (kr + 16) + 2 * k + 1); const float kd = __ldcg((const float *) kr + k);
            for (int h0 = 0; h0 < NH; h0 += 8) {
                float v[8];
#pragma unroll
                for (int h = 0; h < 8; ++h) {
                    const int * qh = sq + (h0 + h) * W; const int4 p = *(const int4 *) (qh + 16 + 4 * k), q = *(const int4 *) (qh + 80 + 4 * k);
                    int z = __dp4a(x.x, p.x, MI); z = __dp4a(x.y, p.y, z); z = __dp4a(x.z, p.z, z); z = __dp4a(x.w, p.w, z);
                    z = __dp4a(y.x, q.x, z); z = __dp4a(y.y, q.y, z); z = __dp4a(y.z, q.z, z); z = __dp4a(y.w, q.w, z);
                    v[h] = (__int_as_float(z) - MF) * (kd * ((const float *) qh)[k]);
                }
                // eight sums over 16 lanes: halves are exchanged, so that each step halves the values a lane keeps
#pragma unroll
                for (int j = 0; j < 4; ++j) { const bool u = k & 8; const float keep = u ? v[j + 4] : v[j], give = u ? v[j] : v[j + 4]; v[j] = keep + __shfl_xor_sync(~0u, give, 8); }
#pragma unroll
                for (int j = 0; j < 2; ++j) { const bool u = k & 4; const float keep = u ? v[j + 2] : v[j], give = u ? v[j] : v[j + 2]; v[j] = keep + __shfl_xor_sync(~0u, give, 4); }
                { const bool u = k & 2; const float keep = u ? v[1] : v[0], give = u ? v[0] : v[1]; v[0] = keep + __shfl_xor_sync(~0u, give, 2); }
                v[0] += __shfl_xor_sync(~0u, v[0], 1);
                const int h = h0 + ((k & 8) ? 4 : 0) + ((k & 4) ? 2 : 0) + ((k & 2) ? 1 : 0);
                if (on && !(k & 1)) b.sc[((long long) a * MAXH + h) * CAP + r] = v[0];
            }
        }
    }
}

DEVN void att_softmax(const Bufs & b, const Dev * dev, const float * sink, int B, int nh) { // a warp per (query, head), single pass over b.sc
    constexpr int MAX_IT = (CAP + 31) / 32; // 24
    const int lane = threadIdx.x & 31;
    for (int p = blockIdx.x * (NT / 32) + (threadIdx.x >> 5); p < B * nh; p += gridDim.x * (NT / 32)) {
        const int a = p / nh, h = p % nh, n = __ldcg(dev->na + a);
        float * s = b.sc + ((long long) a * MAXH + h) * CAP;
        const float sk = __ldg(sink + h);
        float vals[MAX_IT];
        float mx = sk;
        int cnt = 0;
        for (int i = lane; i < n; i += 32, ++cnt) { const float v = __ldcg(s + i); vals[cnt] = v; mx = fmaxf(mx, v); }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
        float sum = lane == 0 ? __expf(sk - mx) : 0.f;
        for (int j = 0; j < cnt; ++j) { const float e = __expf(vals[j] - mx); vals[j] = e; sum += e; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float inv = 1.f / sum;
        for (int j = 0; j < cnt; ++j) s[lane + j * 32] = vals[j] * inv;
    }
}

constexpr int pick_th(int NH, int DT) {
    const int dg = DT / 4;
    if (NH * dg <= NT) return 1;
    if (NH % 2 == 0 && (NH / 2) * dg <= NT) return 2;
    if (NH % 3 == 0 && (NH / 3) * dg <= NT) return 3;
    return 4;
}

// Values of tiles of DT dims, R rows at a time, all heads of one query; rotated back on the way out.
template <int NH, int DT, int R, int TH = pick_th(NH, DT)>
DEVN void att_values(const Bufs & b, const Dev * dev, int B, bool yarn, char * smem) {
    constexpr int DG = DT / 4, HQ = NH / TH, PC = R / 4, PS = R + 4, NL = (R * DT / 8 + NH * PC + NT - 1) / NT, NV = R * (DT / 8), TILES = (D + DT - 1) / DT;
    static_assert(NH % TH == 0 && HQ * DG <= NT, "bad att_values tile");
    static_assert(R * DT * 4 + NH * PS * 4 + CAP * 4 <= SMEM, "att_values exceeds SMEM");
    const int tid = threadIdx.x, hq = tid / DG, dg = tid % DG;
    const bool act = hq < HQ;
    float * const sv = (float *) smem, * const sp = sv + R * DT; // [row][DT], [head][R + 4]
    uint32_t * const sl = (uint32_t *) (sp + NH * PS);
    for (int u = blockIdx.x; u < B * TILES; u += gridDim.x) {
        const int a = u / TILES, d0 = u % TILES * DT, n = __ldcg(dev->na + a);
        const float * const P = b.sc + (long long) a * MAXH * CAP;
        for (int i = tid; i < n; i += NT) sl[i] = __ldcg(b.dl + a * CAP + i);
        __syncthreads();
        float4 o[TH];
#pragma unroll
        for (int i = 0; i < TH; ++i) o[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int r0 = 0; r0 < n; r0 += R) {
            const int nr = min(R, n - r0);
            uint4 v[NL];
#pragma unroll
            for (int m = 0; m < NL; ++m) {
                const int i = tid + NT * m, r = i / (DT / 8), g = i - r * (DT / 8), ip = i - NV;
                v[m] = make_uint4(0, 0, 0, 0);
                if (i < NV) { if (r < nr && d0 + g * 8 < D) v[m] = __ldcg((const uint4 *) (b.k + (long long) sl[r0 + r] * D + d0 + g * 8)); }
                else if (ip < NH * PC) { if (ip % PC * 4 < nr) v[m] = __ldcg((const uint4 *) (P + (long long) (ip / PC) * CAP + r0) + ip % PC); }
            }
#pragma unroll
            for (int m = 0; m < NL; ++m) {
                const int i = tid + NT * m, r = i / (DT / 8), g = i - r * (DT / 8), ip = i - NV;
                if (i < NV) {
                    const float2 x = __half22float2(*(const half2 *) &v[m].x), y = __half22float2(*(const half2 *) &v[m].y);
                    const float2 z = __half22float2(*(const half2 *) &v[m].z), w = __half22float2(*(const half2 *) &v[m].w);
                    *(float4 *) (sv + r * DT + g * 8) = make_float4(x.x, x.y, y.x, y.y); *(float4 *) (sv + r * DT + g * 8 + 4) = make_float4(z.x, z.y, w.x, w.y);
                } else if (ip < NH * PC) {
                    const int c = ip % PC * 4;
                    if (c + 1 >= nr) v[m].y = 0; if (c + 2 >= nr) v[m].z = 0; if (c + 3 >= nr) v[m].w = 0;
                    *(uint4 *) (sp + ip / PC * PS + c) = v[m];
                }
            }
            __syncthreads();
            if (act) {
#pragma unroll 4
                for (int g = 0; g < PC; ++g) {
                    float4 w[4], p[TH];
#pragma unroll
                    for (int i = 0; i < 4; ++i) w[i] = *(const float4 *) (sv + (g * 4 + i) * DT + dg * 4);
#pragma unroll
                    for (int i = 0; i < TH; ++i) p[i] = *(const float4 *) (sp + (hq + HQ * i) * PS + g * 4);
#define RX_MAD(c, r) for (int i = 0; i < TH; ++i) { o[i].x = fmaf(p[i].c, w[r].x, o[i].x); o[i].y = fmaf(p[i].c, w[r].y, o[i].y); o[i].z = fmaf(p[i].c, w[r].z, o[i].z); o[i].w = fmaf(p[i].c, w[r].w, o[i].w); }
#pragma unroll
                    RX_MAD(x, 0)
#pragma unroll
                    RX_MAD(y, 1)
#pragma unroll
                    RX_MAD(z, 2)
#pragma unroll
                    RX_MAD(w, 3)
#undef RX_MAD
                }
            }
            __syncthreads();
        }
        const int d = d0 + dg * 4;
        if (act && d < D) {
#pragma unroll
            for (int i = 0; i < TH; ++i) {
                float4 v = o[i];
                if (d >= D - ROT) {
                    const int pr = (d - (D - ROT)) / 2; const float * rp = dev->step.rope[a][yarn];
                    const float2 x = turn(rp, pr, make_float2(v.x, v.y), true), y = turn(rp, pr + 1, make_float2(v.z, v.w), true);
                    v = make_float4(x.x, x.y, y.x, y.y);
                }
                *(float4 *) (b.o + ((long long) a * MAXH + hq + HQ * i) * D + d) = v;
            }
        }
        __syncthreads();
    }
}

template <int NH>
DEV void att_heads(const Bufs & b, Dev * dev, unsigned & gen, const float * sink, int B, bool yarn, char * smem) {
    att_scores<NH>(b, dev, B, smem);
    sync(dev, gen);
    att_softmax(b, dev, sink, B, NH);
    sync(dev, gen);
    switch (B) { // tiles that fill rounds of 30 blocks at high thread occupancy
        case 1: att_values<NH, 24, 64>(b, dev, B, yarn, smem); break;
        case 2: att_values<NH, 40, 64>(b, dev, B, yarn, smem); break;
        case 3: case 5: case 6: att_values<NH, 64, 64>(b, dev, B, yarn, smem); break;
        case 4: case 8: att_values<NH, 80, 32>(b, dev, B, yarn, smem); break;
        default: att_values<NH, 64, 32>(b, dev, B, yarn, smem); break;
    }
}

// ---- the index search: int8 keys, exact top 512 ----
DEV uint32_t order(float f) { const uint32_t u = __float_as_uint(f); return u ^ ((u & 0x80000000u) ? 0xffffffffu : 0x80000000u); }

DEV void quant128(const float4 v, int * dst) { // a warp, 4 values a lane: 4 scales (low bits clear, so that the float trick below stays exact), 32 ints
    const int lane = threadIdx.x & 31;
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 1; o < 8; o <<= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
    const float d = __uint_as_float((__float_as_uint(m / 127.f) + 3) & ~3u), id = d > 0.f ? 1.f / d : 0.f;
    const auto q = [&](float x, int s) { return (max(-127, min(127, __float2int_rn(x * id))) & 0xff) << s; };
    dst[4 + lane] = q(v.x, 0) | q(v.y, 8) | q(v.z, 16) | q(v.w, 24);
    if ((lane & 7) == 0) ((float *) dst)[lane >> 3] = d;
}

DEV int find_bucket(const uint32_t * h, int nb, uint32_t rem, uint32_t * sum, uint32_t * above) { // highest b with count(b..) >= rem
    const int tid = threadIdx.x, m = nb / NT;
    uint32_t s = 0; for (int i = 0; i < m; ++i) s += h[tid * m + i];
    sum[tid] = s;
    __syncthreads();
    int b = 0; uint32_t acc = 0;
    if (tid == 0) { int t = NT - 1; for (; t > 0 && acc + sum[t] < rem; --t) acc += sum[t]; for (b = t * m + m - 1; b > 0 && acc + h[b] < rem; --b) acc += h[b]; }
    *above = acc;
    return b;
}

template <int NQ>
DEVN void idx_score(const Bufs & bf, const GpuPick & P, int q0, bool within, char * smem) { // within: only the rows of kept blocks count
    constexpr int MI = 0x4B400000; constexpr float MF = 12582912.f; // an int sum seeded with MI is the float MF + sum
    constexpr int QS = 32 * 36;
    int * sQ = (int *) smem; float * sW = (float *) (sQ + NQ * QS); int * sK = (int *) (sW + NQ * 32); float * sO = (float *) (sK + 64 * 37);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, n = P.n, Q0 = P.q0 + q0; const long long st = P.stride;
    const int * keys = bf.key[P.stream] + (long long) P.k0 * 36;
    for (int i = tid; i < NQ * QS / 4; i += NT) ((int4 *) sQ)[i] = __ldcg((const int4 *) (bf.iq + Q0 * QS) + i);
    for (int i = tid; i < NQ * 32; i += NT) sW[i] = __ldcg(bf.iw + Q0 * 32 + i);
    __syncthreads();
    const int ks = (int) ((long long) n * blockIdx.x / gridDim.x), ke = (int) ((long long) n * (blockIdx.x + 1) / gridDim.x);
    for (int k0 = ks; k0 < ke; k0 += 64) {
        const int nk = min(64, ke - k0);
        if (within) {
            int any = 0;
            const int b0 = k0 / CAND_SIZE, nb_t = (k0 + nk - 1) / CAND_SIZE - b0 + 1;
            for (int i = tid; i < NQ * nb_t; i += NT) {
                const int q = i / nb_t, blk = b0 + i - q * nb_t;
                if (blk * CAND_SIZE < P.nv[q0 + q] && __ldcg(bf.keep + (long long) (Q0 + q) * bf.n_keep + blk)) any = 1;
            }
            if (!__syncthreads_or(any)) {
                for (int i = tid; i < NQ * nk; i += NT) {
                    const int q = i / nk, r = i - q * nk;
                    bf.is[(Q0 + q) * st + k0 + r] = -INFINITY;
                }
                continue;
            }
        }
        for (int i = tid; i < nk * 9; i += NT) {
            const int r = i / 9, c = i - r * 9;
            const int4 v = __ldcg((const int4 *) (keys + (long long) (k0 + r) * 36) + c);
            int * dst = sK + r * 37 + c * 4;
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        for (int i = tid; i < NQ * 64; i += NT) sO[i] = 0.f;
        __syncthreads();
        const int r1 = lane + 32; const bool v0 = lane < nk, v1 = r1 < nk;
        const int * p0 = sK + (v0 ? lane : 0) * 37, * p1 = sK + (v1 ? r1 : 0) * 37;
        float a0[NQ], a1[NQ];
#pragma unroll
        for (int q = 0; q < NQ; ++q) { a0[q] = 0.f; a1[q] = 0.f; }
#pragma unroll 1
        for (int hh = 0; hh < 4; ++hh) {
            const int h = warp * 4 + hh;
            float d0[NQ], d1[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) { d0[q] = 0.f; d1[q] = 0.f; }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float kd0 = __int_as_float(p0[b]), kd1 = __int_as_float(p1[b]);
                const int k00 = p0[4 + 8 * b + 0], k01 = p0[4 + 8 * b + 1], k02 = p0[4 + 8 * b + 2], k03 = p0[4 + 8 * b + 3];
                const int k04 = p0[4 + 8 * b + 4], k05 = p0[4 + 8 * b + 5], k06 = p0[4 + 8 * b + 6], k07 = p0[4 + 8 * b + 7];
                const int k10 = p1[4 + 8 * b + 0], k11 = p1[4 + 8 * b + 1], k12 = p1[4 + 8 * b + 2], k13 = p1[4 + 8 * b + 3];
                const int k14 = p1[4 + 8 * b + 4], k15 = p1[4 + 8 * b + 5], k16 = p1[4 + 8 * b + 6], k17 = p1[4 + 8 * b + 7];
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    const int * qp = sQ + q * QS + h * 36;
                    const float sc = __int_as_float(qp[b]);
                    const int4 qa = *(const int4 *) (qp + 4 + 8 * b), qb = *(const int4 *) (qp + 8 + 8 * b);
                    int s0 = MI, s1 = MI;
                    s0 = __dp4a(k00, qa.x, s0); s1 = __dp4a(k10, qa.x, s1);
                    s0 = __dp4a(k01, qa.y, s0); s1 = __dp4a(k11, qa.y, s1);
                    s0 = __dp4a(k02, qa.z, s0); s1 = __dp4a(k12, qa.z, s1);
                    s0 = __dp4a(k03, qa.w, s0); s1 = __dp4a(k13, qa.w, s1);
                    s0 = __dp4a(k04, qb.x, s0); s1 = __dp4a(k14, qb.x, s1);
                    s0 = __dp4a(k05, qb.y, s0); s1 = __dp4a(k15, qb.y, s1);
                    s0 = __dp4a(k06, qb.z, s0); s1 = __dp4a(k16, qb.z, s1);
                    s0 = __dp4a(k07, qb.w, s0); s1 = __dp4a(k17, qb.w, s1);
                    d0[q] = fmaf(kd0 * sc, __int_as_float(s0) - MF, d0[q]);
                    d1[q] = fmaf(kd1 * sc, __int_as_float(s1) - MF, d1[q]);
                }
            }
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float w = sW[q * 32 + h];
                a0[q] = fmaf(w, fmaxf(0.f, d0[q]), a0[q]);
                a1[q] = fmaf(w, fmaxf(0.f, d1[q]), a1[q]);
            }
        }
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (v0) atomicAdd(&sO[q * 64 + lane], a0[q]);
            if (v1) atomicAdd(&sO[q * 64 + r1], a1[q]);
        }
        __syncthreads();
        for (int i = tid; i < NQ * nk; i += NT) {
            const int q = i / nk, r = i - q * nk, pos = k0 + r;
            const bool in = pos < P.nv[q0 + q] && (!within || __ldcg(bf.keep + (long long) (Q0 + q) * bf.n_keep + pos / CAND_SIZE));
            bf.is[(Q0 + q) * st + pos] = in ? sO[q * 64 + r] : -INFINITY;
        }
        __syncthreads();
    }
}

// The CAND_BLOCKS blocks of 8 rows with the best row by query q's scores; the newest block always stays. By radix: 11, 11 and 10
// bits of the last place's score. A block of threads a query
DEVN void idx_keep(const Bufs & bf, const GpuPick & P, int q, char * smem) {
    static_assert(CAND_SIZE == 8);
    const int tid = threadIdx.x, nb = (P.nv[q] + CAND_SIZE - 1) / CAND_SIZE;
    const float4 * sc = (const float4 *) (bf.is + (long long) (P.q0 + q) * P.stride); uint8_t * keep = bf.keep + (long long) (P.q0 + q) * bf.n_keep;
    uint32_t * h = (uint32_t *) smem, * sum = h + 2048, * sv = sum + NT; // sv: the bits found so far, places left, places taken by equals
    const auto best = [&](int i) {
        if (i == nb - 1) return ~0u;
        const float4 a = __ldcg(sc + 2 * i), b = __ldcg(sc + 2 * i + 1);
        return order(fmaxf(fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)), fmaxf(fmaxf(b.x, b.y), fmaxf(b.z, b.w))));
    };
    const bool all = nb <= CAND_BLOCKS;
    __syncthreads();
    if (tid == 0) { sv[0] = 0; sv[1] = CAND_BLOCKS; sv[2] = 0; }
    __syncthreads();
    for (int pass = 0; pass < 3 && !all; ++pass) {
        const int s = pass == 0 ? 21 : pass == 1 ? 10 : 0, bins = pass == 2 ? 1024 : 2048;
        const uint32_t pref = sv[0], known = pass == 0 ? 0 : ~0u << (pass == 1 ? 21 : 10), left = sv[1];
        __syncthreads();
        for (int i = tid; i < bins; i += NT) h[i] = 0;
        __syncthreads();
        for (int i = tid; i < nb; i += NT) { const uint32_t u = best(i); if ((u & known) == pref) atomicAdd(&h[(u >> s) & (bins - 1)], 1u); }
        __syncthreads();
        uint32_t above; const int b = find_bucket(h, bins, left, sum, &above);
        if (tid == 0) { sv[0] = pref | (uint32_t) b << s; sv[1] = left - above; }
        __syncthreads();
    }
    const uint32_t last = sv[0], left = sv[1];
    for (int i = tid; i < nb; i += NT) { const uint32_t u = all ? 1u : best(i); keep[i] = all || u > last || (u == last && atomicAdd(&sv[2], 1u) < left); }
    __syncthreads();
}

DEVN void idx_run(const Bufs & bf, Dev * dev, unsigned & gen, const GpuPick & P, int l, char * smem) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nblk = gridDim.x, blk = blockIdx.x, K = TOPK, B = P.nq; const long long st = P.stride;
    const bool within = l > CAND_LAYER && P.n > CAND_ALL;
    for (int i = blk * 8 + warp; i < P.n_new; i += nblk * 8) { // keys the card has not seen
        const short4 h = __ldcv((const short4 *) (P.key + (long long) (P.r0 + i) * IDX_D) + lane); const float d = __ldcv(P.key_d + P.r0 + i);
        quant128(make_float4(h.x * d, h.y * d, h.z * d, h.w * d), bf.key[P.stream] + (long long) (P.k0 + P.r0 + i) * 36);
    }
    for (int i = blk * 8 + warp; i < B * IDX_H; i += nblk * 8) { // queries, roped by the matmul's writer
        const float4 v = __ldcg((const float4 *) (bf.f + (long long) (P.q0 + i / IDX_H) * IDX_H * IDX_D + i % IDX_H * IDX_D) + lane);
        quant128(v, bf.iq + (P.q0 * IDX_H + i) * 36);
    }
    sync(dev, gen);
    for (int q0 = 0; q0 < B; q0 += 4) switch (min(4, B - q0)) {
        case 1: idx_score<1>(bf, P, q0, within, smem); break;
        case 2: idx_score<2>(bf, P, q0, within, smem); break;
        case 3: idx_score<3>(bf, P, q0, within, smem); break;
        default: idx_score<4>(bf, P, q0, within, smem); break;
    }
    sync(dev, gen);
    // histogram of the scores' top 11 bits, G blocks a query, three copies in shared memory
    const int G = nblk / B, q = blk % B, gb = blk / B, n = P.n;
    const float * sc = bf.is + (P.q0 + q) * st;
    const int i0 = (int) ((long long) n * gb / G), i1 = (int) ((long long) n * (gb + 1) / G);
    uint32_t * sh = (uint32_t *) smem;
    if (gb < G) {
        for (int i = tid; i < 3 * 2048; i += NT) sh[i] = 0;
        __syncthreads();
        for (int i = i0 + tid; i < i1; i += NT) atomicAdd(&sh[warp % 3 * 2048 + (order(__ldcg(sc + i)) >> 21)], 1u);
        __syncthreads();
        for (int i = tid; i < 2048; i += NT) { const uint32_t s = sh[i] + sh[2048 + i] + sh[4096 + i]; if (s) atomicAdd(&dev->hist[q][i], s); }
    }
    sync(dev, gen);
    uint32_t * sum = sh + 2048, * sv = sum + NT; // sv: prefix, count above it
    uint32_t * meta = dev->meta[q];
    if (gb == 0) {
        for (int i = tid; i < 2048; i += NT) { sh[i] = __ldcg(dev->hist[q] + i); dev->hist[q][i] = 0; }
        __syncthreads();
        uint32_t above; const int b = find_bucket(sh, 2048, (uint32_t) K, sum, &above);
        if (tid == 0) { meta[0] = b; meta[1] = 0; meta[2] = 0; }
    }
    sync(dev, gen);
    int * dst = bf.dout + q * K, * cidx = bf.cidx + q * MAX_CAND; uint32_t * cu = bf.cu + q * MAX_CAND;
    if (gb < G) { // over that bucket: in; inside it: candidates
        const uint32_t tb = __ldcg(meta);
        for (int i = i0 + tid; i < i1; i += NT) {
            const uint32_t u = order(__ldcg(sc + i)), b = u >> 21;
            if (b > tb) { const uint32_t p = atomicAdd(meta + 1, 1u); if (p < (uint32_t) K) dst[p] = i; }
            else if (b == tb) { const uint32_t p = atomicAdd(meta + 2, 1u); if (p < (uint32_t) MAX_CAND) { cidx[p] = i; cu[p] = u; } }
        }
    }
    sync(dev, gen);
    if (gb == 0) {
        const uint32_t nc = __ldcg(meta + 2); const bool uc = nc <= (uint32_t) MAX_CAND; const int m = uc ? (int) nc : n; // else every key again
        if (tid == 0) { sv[0] = __ldcg(meta) << 21; sv[1] = __ldcg(meta + 1); }
        __syncthreads();
        for (int pass = 0; pass < 2 && sv[1] < (uint32_t) K; ++pass) {
            const int s = pass ? 0 : 10, nb = pass ? 1024 : 2048;
            const uint32_t pm = pass ? 0xFFFFFC00u : 0xFFE00000u, pref = sv[0], bm = nb - 1, rem = K - sv[1];
            __syncthreads();
            for (int i = tid; i < nb; i += NT) sh[i] = 0;
            __syncthreads();
            for (int i = tid; i < m; i += NT) { const uint32_t u = uc ? __ldcg(cu + i) : order(__ldcg(sc + i)); if ((u & pm) == pref) atomicAdd(&sh[(u >> s) & bm], 1u); }
            __syncthreads();
            uint32_t above; const int b = find_bucket(sh, nb, rem, sum, &above);
            if (tid == 0) sv[0] = pref | (uint32_t) b << s;
            __syncthreads();
            const uint32_t tb = (sv[0] >> s) & bm;
            for (int i = tid; i < m; i += NT) {
                const uint32_t u = uc ? __ldcg(cu + i) : order(__ldcg(sc + i));
                if ((u & pm) == pref && ((u >> s) & bm) > tb) { const uint32_t p = atomicAdd(&sv[1], 1u); if (p < (uint32_t) K) dst[p] = uc ? __ldcg(cidx + i) : i; }
            }
            __syncthreads();
        }
        if (sv[1] < (uint32_t) K) {
            __syncthreads();
            const uint32_t fu = sv[0];
            for (int i = tid; i < m; i += NT) if ((uc ? __ldcg(cu + i) : order(__ldcg(sc + i))) == fu) { const uint32_t p = atomicAdd(&sv[1], 1u); if (p < (uint32_t) K) dst[p] = uc ? __ldcg(cidx + i) : i; }
        }
        __threadfence();
        __syncthreads();
        int * si = (int *) smem; // ascending, bitonic
        for (int i = tid; i < K; i += NT) si[i] = __ldcg(dst + i);
        __syncthreads();
        for (int k = 2; k <= K; k <<= 1) for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < K; i += NT) { const int x = i ^ j; if (x > i) { const int a = si[i], b = si[x]; if (((i & k) == 0) == (a > b)) { si[i] = b; si[x] = a; } } }
            __syncthreads();
        }
        for (int i = tid; i < K / 4; i += NT) *(int4 *) (P.out + q * K + 4 * i) = *(const int4 *) (si + 4 * i);
        __threadfence_system();
    }
}

// ---- jobs ----
DEV void host4(float * const y[4], int b, int r, float4 v) { *(float4 *) (y[r / (E / 4)] + b * (E / 4) + r % (E / 4)) = v; }

DEVN void run_att1(const Bufs & bf, Dev * dev, unsigned & gen, const Job & J, char * smem, int pick) { // pick: searches
    const GpuLayer L = bf.layer[J.l];
    const int B = J.B, tid = threadIdx.x, blk = blockIdx.x; const bool yarn = J.l >= 2 && J.l < N_LAYER;
    load_act(J.x, B, E, bf.xq, bf.xd);
    static_assert(sizeof(GpuPick) * N_LANE / 4 <= NT);
    if (blk == 0 && tid < pick * (int) sizeof(GpuPick) / 4) ((int *) dev->pick)[tid] = __ldcv((const int *) J.in + tid);
    sync(dev, gen);
    float * f = bf.f;
    q6_mul(B, bf.w + L.qkv, E / 256, (J.l < N_LAYER ? QR + D : QR) / 4, bf.xq, E, bf.xd, E / 32, smem, [=] (int c, int G, float4 v) { ((float4 *) (f + c * (QR + D)))[G] = v; });
    if (pick) { float * w = bf.iw; q6_mul(B, bf.w + L.ixp, E / 256, IDX_H / 4, bf.xq, E, bf.xd, E / 32, smem, [=] (int c, int G, float4 v) { ((float4 *) (w + c * IDX_H))[G] = v; }); }
    sync(dev, gen);
    float * s8 = (float *) smem;
    for (int u = blk; u < (J.l < N_LAYER ? 2 : 1) * B; u += gridDim.x) { // blocks 0..B-1 finish qr, B..2B-1 the new row (the draft's come from the host)
        const int b = u % B; const float * in = f + b * (QR + D) + (u < B ? 0 : QR); const int n = u < B ? QR : D;
        float s = 0; for (int i = tid; i < n; i += NT) { const float v = __ldcg(in + i); s += v * v; }
        const float k = 1.f / sqrtf(block_sum(s, s8) / n + NORM_EPS);
        if (u < B) {
            const float * nw = (const float *) (bf.w + L.qn);
            for (int j = tid >> 5; j < QR / 32; j += NT / 32) { const int i = j * 32 + (tid & 31); quant32(__ldcg(in + i) * __ldg(nw + i) * k, bf.qq + b * QR + j * 32, bf.qd + b * (QR / 32) + j); }
        } else {
            const float * nw = (const float *) (bf.w + L.kn) + 2 * tid;
            const float2 x = __ldcg((const float2 *) (in + 2 * tid)), w = __ldg((const float2 *) nw);
            float2 v = make_float2(x.x * w.x * k, x.y * w.y * k);
            if (2 * tid >= D - ROT) v = turn(dev->step.rope[b][yarn], tid - (D - ROT) / 2, v, false);
            const long long row = __ldcg(dev->step.win + b) + (long long) J.l * RINGG + (__ldcg(dev->step.pos + b) & (RINGG - 1));
            ((half2 *) (bf.k + row * D))[tid] = __float22half2_rn(v);
            float m = fmaxf(fabsf(v.x), fabsf(v.y)); // 16 threads a scale
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(~0u, m, o));
            const float id = m > 0.f ? 127.f / m : 0.f; int * k8 = bf.k8 + row * (16 + D / 4);
            ((char2 *) (k8 + 16))[tid] = make_char2((char) __float2int_rn(v.x * id), (char) __float2int_rn(v.y * id));
            if ((tid & 15) == 0) ((float *) k8)[tid >> 4] = m / 127.f;
        }
    }
    sync(dev, gen);
    if (pick) {
        q6_mul(B, bf.w + L.ixq, QR / 256, IDX_H * IDX_D / 4, bf.qq, QR, bf.qd, QR / 32, smem, [=] (int c, int G, float4 v) {
            const int d = G * 4 % IDX_D;
            if (d >= IDX_D - ROT) { const int p = (d - (IDX_D - ROT)) / 2; const float * rp = dev->step.rope[c][1]; const float2 x = turn(rp, p, make_float2(v.x, v.y), false), y = turn(rp, p + 1, make_float2(v.z, v.w), false); v = make_float4(x.x, x.y, y.x, y.y); }
            ((float4 *) (f + c * IDX_H * IDX_D))[G] = v;
        });
        sync(dev, gen);
        for (int i = 0; i < pick; ++i) idx_run(bf, dev, gen, dev->pick[i], J.l, smem);
    }
}

DEVN void run_qb(const Bufs & bf, Dev * dev, unsigned & gen, const Job & J, char * smem) {
    const GpuLayer L = bf.layer[J.l]; const bool yarn = J.l >= 2 && J.l < N_LAYER; float * q = bf.q;
    const int lead = (L.ng - J.c) * HEADS_PER_GRP * D / 4; // rows of the groups left to the CPU
    q6_mul(J.B, bf.w + L.qb + GQ6(QR / 256) * lead, QR / 256, J.c * HEADS_PER_GRP * D / 4, bf.qq, QR, bf.qd, QR / 32, smem, [=] (int c, int G, float4 v) {
        const int d = G * 4 % D;
        if (d >= D - ROT) { const int p = (d - (D - ROT)) / 2; const float * rp = dev->step.rope[c][yarn]; const float2 x = turn(rp, p, make_float2(v.x, v.y), false), y = turn(rp, p + 1, make_float2(v.z, v.w), false); v = make_float4(x.x, x.y, y.x, y.y); }
        const float s = 0.04419417382415922f; // 1/sqrt(512)
        ((float4 *) (q + (long long) c * MAXH * D))[G] = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
    });
    sync(dev, gen);
    const int nh = J.c * HEADS_PER_GRP;
    for (int u = blockIdx.x * (NT / 8) + (threadIdx.x >> 3); u < J.B * nh * (D / 32); u += gridDim.x * (NT / 8)) { // int8 for the scores
        const int b = u / (nh * (D / 32)), h = u / (D / 32) % nh, o = u % (D / 32); int * q8 = bf.q8 + ((long long) b * MAXH + h) * (16 + D / 4);
        quant32_vec4(q + ((long long) b * MAXH + h) * D + o * 32, (int8_t *) (q8 + 16) + o * 32, (float *) q8 + o);
    }
}

// The lists of picked rows (kept for the layers that share them) and the rows the card does not hold.
constexpr int NK4 = (MAX_STEP + 3) / 4;
DEVN void load_rows(const Bufs & bf, Dev * dev, const GpuAttIn * in, int B, char * smem) {
    const int tid = threadIdx.x, gt = blockIdx.x * NT + tid, ng = gridDim.x * NT;
    int n_up = 0, same = 0;
    if (tid == 0) { const int2 h = __ldcv((const int2 *) in); n_up = h.x; same = h.y; ((int *) smem)[0] = n_up; ((int *) smem)[1] = same; }
    __syncthreads();
    n_up = ((int *) smem)[0]; same = ((int *) smem)[1];
    __syncthreads();
    if (!same) for (int i = gt; i < NK4 + B * TOPK / 4; i += ng) {
        if (i < NK4) ((int4 *) dev->nk)[i] = __ldcv((const int4 *) in->nk + i);
        else ((uint4 *) bf.lst)[i - NK4] = __ldcv((const uint4 *) in->lst[0] + (i - NK4));
    }
    for (int i = gt; i < n_up * (D / 8); i += ng) {
        const int r = i / (D / 8), o = i % (D / 8);
        const int4 u = __ldcv((const int4 *) &in->up[r]); // src, d, slot
        const int16_t * src = (const int16_t *) ((unsigned long long) (unsigned) u.x | (unsigned long long) (unsigned) u.y << 32); const float d = __int_as_float(u.z);
        const int4 v = __ldcv((const int4 *) src + o); const short2 * h = (const short2 *) &v;
        half2 * dst = (half2 *) (bf.k + (long long) u.w * D) + 4 * o; half2 t[4]; float m = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) { t[j] = __float22half2_rn(make_float2(h[j].x * d, h[j].y * d)); m = fmaxf(m, fmaxf(fabsf((float) h[j].x), fabsf((float) h[j].y))); }
        *(int4 *) dst = *(const int4 *) t;
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1)); m = fmaxf(m, __shfl_xor_sync(~0u, m, 2)); // four neighbours hold a scale's 32 dims
        const float id = m > 0.f ? 127.f / m : 0.f; int * k8 = bf.k8 + (long long) u.w * (16 + D / 4); char2 c[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) c[j] = make_char2((char) __float2int_rn(h[j].x * id), (char) __float2int_rn(h[j].y * id));
        ((int2 *) (k8 + 16))[o] = *(const int2 *) c;
        if ((o & 3) == 0) ((float *) k8)[o >> 2] = m * d / 127.f;
    }
}

DEVN void run_att2(const Bufs & bf, Dev * dev, unsigned & gen, const Job & J, char * smem) {
    const GpuLayer L = bf.layer[J.l]; const int ngr = J.c, off = L.ng - ngr; // groups of this job: the last ngr
    const int B = J.B, tid = threadIdx.x, blk = blockIdx.x, gt = blk * NT + tid, ng = gridDim.x * NT; const bool yarn = J.l >= 2 && J.l < N_LAYER;
    const GpuAttIn * in = (const GpuAttIn *) J.in;
    if (in && !J.same) { load_rows(bf, dev, in, B, smem); sync(dev, gen); } // else the last job's lists hold
    for (int i = gt; i < B * CAP; i += ng) { // every query's rows, window first
        const int b = i / CAP, j = i % CAP, p = __ldcg((J.b ? dev->step.hi : dev->step.pos) + b), low = __ldcg(dev->step.lo[J.l < DEC_FIRST ? 0 : J.l < N_LAYER ? 1 : 2] + b), lo = J.b ? low : max(p - (WIN - 1), low), nw = p - lo + 1, // b: every query sees its block's rows
             nk = in ? __ldcg(dev->nk + b) : 0;
        if (j == 0) dev->na[b] = nw + nk;
        if (j < nw) bf.dl[i] = __ldcg(dev->step.win + b) + J.l * RINGG + ((lo + j) & (RINGG - 1)); else if (j < nw + nk) bf.dl[i] = bf.pool0 + __ldcg(bf.lst + b * TOPK + j - nw);
    }
    sync(dev, gen);
    const float * sink = (const float *) (bf.w + L.sink) + off * HEADS_PER_GRP;
    switch (ngr) {
        case 3: att_heads<24>(bf, dev, gen, sink, B, yarn, smem); break;
        case 4: att_heads<32>(bf, dev, gen, sink, B, yarn, smem); break;
        case 5: att_heads<40>(bf, dev, gen, sink, B, yarn, smem); break;
        default: att_heads<48>(bf, dev, gen, sink, B, yarn, smem); break;
    }
    sync(dev, gen);
    const int nq4 = NT / 8, qid = tid >> 3;
    for (int u = blk * nq4 + qid; u < B * ngr * (GRP_IN / 32); u += gridDim.x * nq4) { // heads of a group are contiguous
        const int b = u / (ngr * (GRP_IN / 32)), r = u % (ngr * (GRP_IN / 32));
        quant32_vec4(bf.o + (long long) b * MAXH * D + r * 32, bf.gq + ((long long) b * N_GRP * GRP_IN) + r * 32, bf.gd + b * (N_GRP * GRP_IN / 32) + r);
    }
    sync(dev, gen);
    { // wo_a, a group at a time; when gridDim.x is a multiple of ngr, align blocks inside groups to avoid double smem loads
        float * oa = bf.oa; const int per = GRP_OUT / 4, tot = ngr * per;
        int ga, gb;
        if (gridDim.x % ngr == 0) {
            const int bpg = gridDim.x / ngr, g = blk / bpg, lb = blk % bpg;
            ga = g * per + per * lb / bpg; gb = g * per + per * (lb + 1) / bpg;
        } else {
            ga = (int) ((long long) tot * blk / gridDim.x); gb = (int) ((long long) tot * (blk + 1) / gridDim.x);
        }
        for (int g = ga / per; g * per < gb; ++g) {
            const int a = max(ga, g * per), e = min(gb, (g + 1) * per);
            const int8_t * q = bf.gq + g * GRP_IN; const float * d = bf.gd + g * (GRP_IN / 32);
            const auto out = [=] (int c, int G, float4 v) { ((float4 *) (oa + c * (N_GRP * GRP_OUT)))[G] = v; };
            const char * w = bf.w + L.woa + GQ6(GRP_IN / 256) * (size_t) (off * per); constexpr int sq = N_GRP * GRP_IN, sd = sq / 32, nb = GRP_IN / 256;
            q6_range(B, w, nb, a, e, q, sq, d, sd, smem, out);
        }
    }
    sync(dev, gen);
    const int nc = ngr * GRP_OUT;
    for (int u = blk * nq4 + qid; u < B * (nc / 32); u += gridDim.x * nq4) {
        const int b = u / (nc / 32), r = u % (nc / 32);
        quant32_vec4(bf.oa + b * (N_GRP * GRP_OUT) + r * 32, bf.gq + (long long) b * nc + r * 32, bf.gd + b * (nc / 32) + r);
    }
    sync(dev, gen);
    float * y0 = J.y[0], * y1 = J.y[1], * y2 = J.y[2], * y3 = J.y[3];
    q6_mul(B, bf.w + L.wob, L.ng * GRP_OUT / 256, E / 4, bf.gq, nc, bf.gd, nc / 32, smem, [=] (int c, int G, float4 v) { float * const y[4] = {y0, y1, y2, y3}; host4(y, c, 4 * G, v); }, 0, off * GRP_OUT / 256);
}

DEVN void run_shexp(const Bufs & bf, Dev * dev, unsigned & gen, const Job & J, char * smem) {
    const GpuLayer L = bf.layer[J.l]; const int B = J.B, tid = threadIdx.x, blk = blockIdx.x;
    load_act(J.x, B, E, bf.xq, bf.xd);
    if (blk == 0 && tid < NK4) ((float4 *) dev->cx)[tid] = __ldcv((const float4 *) J.in + tid);
    sync(dev, gen);
    float * f = bf.f;
    q6_mul(B, bf.w + L.ug, E / 256, 2 * FF / 4, bf.xq, E, bf.xd, E / 32, smem, [=] (int c, int G, float4 v) { ((float4 *) (f + c * 2 * FF))[G] = v; });
    sync(dev, gen);
    for (int u = blk * (NT / 32) + (tid >> 5); u < B * (FF / 32); u += gridDim.x * (NT / 32)) {
        const int b = u / (FF / 32), r = u % (FF / 32) * 32 + (tid & 31); const float k = __ldcg(dev->cx + b), * h = f + b * 2 * FF + r;
        const float g = fminf(__ldcg(h + FF) * k, CLAMP), v = fmaxf(-CLAMP, fminf(CLAMP, __ldcg(h) * k));
        quant32(g / (1.f + __expf(-g)) * v, bf.gq + b * FF + (r & ~31), bf.gd + b * (FF / 32) + r / 32);
    }
    sync(dev, gen);
    float * y0 = J.y[0], * y1 = J.y[1], * y2 = J.y[2], * y3 = J.y[3];
    q6_mul(B, bf.w + L.down, FF / 256, E / 4, bf.gq, FF, bf.gd, FF / 32, smem, [=] (int c, int G, float4 v) { float * const y[4] = {y0, y1, y2, y3}; host4(y, c, 4 * G, v); });
}

__global__ void __launch_bounds__(NT, 3) k_persist(Mbox * mbox, Dev * dev, Bufs bf, GpuMisc misc, int last, unsigned long long idle_ns) {
    extern __shared__ __align__(16) char smem[];
    __shared__ int s_exit;
    const int tid = threadIdx.x, nblk = gridDim.x;
    unsigned gen = 0;
    int last_type = J_EXIT, last_l = 0;
    for (int n = 1; ; ++n) {
        if (tid == 0) { // block 0 waits for a job and publishes it
            if (blockIdx.x == 0) {
                int s = mbox->seq; bool quit = false, near = false; unsigned long long t0 = gpu_ns();
                // After J_SHEXP / J_ENGRAM / layers 2..11 J_ATT, CPUs run MoE for ~1-4.5 ms: avoid PCIe snoops into Node 1 DRAM.
                const bool moe_next = (last_type == J_SHEXP && last_l < N_LAYER) || last_type == J_ENGRAM ||
                                      ((last_type == J_ATT || last_type == J_ATT2) && last_l >= 2 && last_l < 12);
                const unsigned long long poll_ns = moe_next ? 15000ull : 2000ull;
                for (int polls = 1; s == last; ++polls) {
                    const unsigned long long now = gpu_ns();
                    if (now - t0 > idle_ns) { // exit unless a job came in after state = 0 was visible
                        mbox->state = 0; __threadfence_system();
                        s = mbox->seq;
                        if (s == last) { quit = true; break; }
                        mbox->state = 1; __threadfence_system();
                        break;
                    }
                    if (now - t0 > 15000ull && !near) while (gpu_ns() - now < poll_ns) { }
                    const long long v = *(volatile long long *) &mbox->seq; s = (int) v; near = (int) (v >> 32) == last + 1;
                }
                if (quit) dev->job.type = J_EXIT;
                else {
                    int4 v[sizeof(Job) / 16];
#pragma unroll
                    for (int i = 0; i < (int) (sizeof(Job) / 16); ++i) v[i] = __ldcv((const int4 *) &mbox->job[(last + 1) & 15] + i);
#pragma unroll
                    for (int i = 0; i < (int) (sizeof(Job) / 16); ++i) ((int4 *) &dev->job)[i] = v[i];
                    if (v[0].x == J_EXIT) { mbox->state = 0; __threadfence_system(); }
                }
                dev->seq = last + 1;
                __threadfence();
                dev->cmd = n;
            } else { while (dev->cmd != n) { } __threadfence(); }
            s_exit = __ldcg(&dev->job.type) == J_EXIT;
        }
        __syncthreads();
        if (s_exit) return;
        Job J;
#pragma unroll
        for (int i = 0; i < (int) (sizeof(Job) / 16); ++i) ((int4 *) &J)[i] = __ldcg((const int4 *) &dev->job + i);
        const int seq = *(volatile int *) &dev->seq;
        STAGES(if (tid == 0 && blockIdx.x == 0) { dev->ns = 0; dev->st[dev->ns++] = gpu_ns(); })
        if (tid == 0 && blockIdx.x == 0) mbox->t[0][seq & 255] = gpu_ns();
        switch (J.type) {
            case J_STEP:
                for (int i = blockIdx.x * NT + tid; i < (int) (offsetof(GpuStep, rope) / 16) + J.B * 2 * ROT / 4; i += nblk * NT) ((float4 *) &dev->step)[i] = __ldcv((const float4 *) J.in + i);
                sync(dev, gen);
                break;
            case J_ATT1: run_att1(bf, dev, gen, J, smem, J.a); break;
            case J_ATT2: run_att2(bf, dev, gen, J, smem); break;
            case J_ATT:
                run_att1(bf, dev, gen, J, smem, 0);
                run_qb(bf, dev, gen, J, smem);
                run_att2(bf, dev, gen, J, smem);
                break;
            case J_SHEXP: run_shexp(bf, dev, gen, J, smem); break;
            case J_ROWS: load_rows(bf, dev, (const GpuAttIn *) J.in, 0, smem); sync(dev, gen); break;
            case J_ENGRAM: {
                load_act(J.x, J.B, NG_IN, bf.gq, bf.gd);
                sync(dev, gen);
                float * y0 = J.y[0], * y1 = J.y[1], * y2 = J.y[2], * y3 = J.y[3];
                q6_mul(J.B, bf.w + misc.engram[J.l], NG_IN / 256, J.b, bf.gq, NG_IN, bf.gd, NG_IN / 32, smem, [=] (int c, int G, float4 v) {
                    float * const y[4] = {y0, y1, y2, y3}; const int r = 4 * G, j = r / E, col = r % E;
                    *(float4 *) (y[col / (E / 4)] + (c * (S + 1) + j) * (E / 4) + col % (E / 4)) = v; }, J.a);
                break;
            }
            case J_HEAD: {
                load_act(J.x, J.B, E, bf.xq, bf.xd);
                sync(dev, gen);
                float * y = J.y[0]; const int ld = J.c;
                q6_mul(J.B, bf.w + misc.head, E / 256, misc.head_ng, bf.xq, E, bf.xd, E / 32, smem, [=] (int c, int G, float4 v) { ((float4 *) (y + (long long) c * ld))[G] = v; });
                break;
            }
        }
        if (J.type != J_STEP && J.type != J_ROWS && J.type != J_ATT1) __threadfence_system(); // the others wrote to the host; the picks have their own
        __syncthreads();
        if (J.type == J_ATT1) { // the picks are out: the host may go on while the queries are made
            sync(dev, gen);
            if (tid == 0 && blockIdx.x == 0) { mbox->done = seq; __threadfence_system(); }
            run_qb(bf, dev, gen, J, smem);
            if (J.l == CAND_LAYER) for (int i = 0; i < J.a; ++i) if (const int q = (int) blockIdx.x - dev->pick[i].q0; dev->pick[i].n > CAND_ALL && q >= 0 && q < dev->pick[i].nq) idx_keep(bf, dev->pick[i], q, smem); // its scores are still there
            sync(dev, gen);
            if (tid == 0 && blockIdx.x == 0) mbox->t[1][seq & 255] = gpu_ns();
        } else {
            sync(dev, gen);
            if (tid == 0 && blockIdx.x == 0) { mbox->t[1][seq & 255] = gpu_ns(); mbox->done = seq; __threadfence_system(); }
        }
        STAGES(if (tid == 0 && blockIdx.x == 0) { const int k = J.type, n = dev->ns; for (int i = 0; i < n; ++i) mbox->st[k][i] += dev->st[i] - dev->st[0]; mbox->st[k][n] += gpu_ns() - dev->st[0]; mbox->ns[k] += 1; mbox->st[k][39] = n; })
        last_type = J.type; last_l = J.l;
        last = seq;
    }
}

} // namespace

namespace rx {

struct Gpu {
    GpuConf c; int nblk = 0;
    Mbox * mb = nullptr, * mb_dev = nullptr;
    Dev * dev = nullptr; Bufs b{}, bs{}; GpuMisc misc{}; bool shared = false; int head_ng = 0; // bs: the layout for several chats
    char * w = nullptr, * image = nullptr; GpuLayer * layers = nullptr;
    cudaStream_t st{}; cudaEvent_t ev{};
    int seq = 0, B = 0; void (* first)(void *) = nullptr; void * first_arg = nullptr; bool up = false; unsigned char kind[256] = {};
};

static const char * g_err = nullptr;
#define OK(x) do { const cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "gpu: %s: %s\n", #x, cudaGetErrorString(e)); g_err = cudaGetErrorString(e); throw 1; } } while (0)

static void bind(void * p, size_t n, int node) {
    if (sysconf(_SC_NPROCESSORS_CONF) < N_THREAD) return;
    const unsigned long mask = node >= 0 ? 1ul << node : (1ul << N_NODE) - 1;
    syscall(SYS_mbind, p, n, node >= 0 ? 2 : 3, &mask, 64ul, 0u);
}
static const bool map_log = getenv("RX_MAP") != nullptr; // prints what is registered with the driver: a fault's address (dmesg) can be looked up
void * gpu_pin_alloc(size_t bytes, int node) {
    bytes = (bytes + 4095) & ~(size_t) 4095;
    void * p = mmap(nullptr, bytes + 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); // a page in front keeps the size
    if (p == MAP_FAILED) return nullptr;
    *(size_t *) p = bytes; char * q = (char *) p + 4096;
    bind(q, bytes, node);
    memset(q, 0, bytes);
    if (cudaHostRegister(q, bytes, cudaHostRegisterMapped) != cudaSuccess) { munmap(p, bytes + 4096); return nullptr; }
    if (map_log) fprintf(stderr, "map + %p %zu alloc\n", (void *) q, bytes);
    return q;
}
void gpu_pin_free(void * q) { if (!q) return; char * p = (char *) q - 4096; const size_t n = *(size_t *) p; cudaHostUnregister(q); munmap(p, n + 4096); }
bool gpu_pin(const void * p, size_t n) { if (map_log) fprintf(stderr, "map + %p %zu\n", p, n); return cudaHostRegister((void *) p, n, cudaHostRegisterMapped) == cudaSuccess && gpu_dev(p) == p; } // ranges are pinned in pieces and read as one
void gpu_unpin(const void * p) { const cudaError_t e = cudaHostUnregister((void *) p); if (map_log) fprintf(stderr, "map - %p %d\n", p, (int) e); }
const void * gpu_dev(const void * h) { void * d = nullptr; return cudaHostGetDevicePointer(&d, (void *) h, 0) == cudaSuccess ? d : nullptr; }
void gpu_free_mem(size_t * f, size_t * t) { cudaMemGetInfo(f, t); }

// the buffers of a layout: steps of B tokens, windows of `lanes` chats
template <class Mem> static void buffers(Bufs & b, const GpuConf & c, size_t B, int lanes, const Mem & mem) { // one chat: scores for LANE_STEP tokens of the longest context, more in shorter ones
    b.xq = (int8_t *) mem(B * E); b.xd = (float *) mem(B * E / 32 * 4);
    b.f = (float *) mem(B * 2 * FF * 4);
    b.qq = (int8_t *) mem(B * QR); b.qd = (float *) mem(B * QR / 32 * 4);
    b.q = (float *) mem(B * MAXH * D * 4); b.o = (float *) mem(B * MAXH * D * 4); b.sc = (float *) mem(B * MAXH * CAP * 4);
    b.gq = (int8_t *) mem(B * N_GRP * GRP_IN); b.gd = (float *) mem(B * N_GRP * GRP_IN / 32 * 4); b.oa = (float *) mem(B * N_GRP * GRP_OUT * 4);
    b.dl = (uint32_t *) mem(B * CAP * 4); b.lst = (uint32_t *) mem(B * TOPK * 4);
    b.pool0 = lanes * GPU_WIN;
    b.k = (half *) mem((size_t) (b.pool0 + c.pool_rows) * D * 2); b.k8 = (int *) mem((size_t) (b.pool0 + c.pool_rows) * (16 + D / 4) * 4);
    b.q8 = (int *) mem(B * MAXH * (16 + D / 4) * 4);
    b.iq = (int *) mem(B * IDX_H * 36 * 4); b.iw = (float *) mem(B * IDX_H * 4);
    if (c.keys) {
        const size_t r1 = c.keys * 2 / 5;
        b.is = (float *) mem((lanes > 1 ? B : (size_t) LANE_STEP) * (r1 + 8) * 4); b.n_keep = (int) (r1 / CAND_SIZE) + 1; b.keep = (uint8_t *) mem(B * (size_t) b.n_keep);
        b.cidx = (int *) mem((size_t) LANE_STEP * MAX_CAND * 4); b.cu = (uint32_t *) mem((size_t) LANE_STEP * MAX_CAND * 4); b.dout = (int *) mem((size_t) LANE_STEP * TOPK * 4);
    }
}

Gpu * gpu_open(const GpuConf & c, const char ** err) {
    Gpu * g = new Gpu; g->c = c;
    try {
        OK(cudaSetDevice(0));
        OK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 0)); // nothing allocates on the card
        int per = 0, sm = 0; OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k_persist, NT, SMEM)); OK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, 0));
        g->nblk = c.n_blocks ? c.n_blocks : per * sm;
        if (g->nblk < 8) { g_err = "the persistent kernel does not fit"; throw 1; }
        OK(cudaStreamCreateWithFlags(&g->st, cudaStreamNonBlocking)); OK(cudaEventCreateWithFlags(&g->ev, cudaEventDisableTiming));
        g->mb = (Mbox *) gpu_pin_alloc(sizeof(Mbox), 1); g->mb_dev = (Mbox *) gpu_dev(g->mb);
        OK(cudaMalloc((void **) &g->w, c.weights));
        g->image = (char *) gpu_pin_alloc(c.weights, 1);
        if (!g->image || !g->mb) { g_err = "no pinned memory"; throw 1; }
        const auto mem = [&](size_t n) { void * p; OK(cudaMalloc(&p, n)); OK(cudaMemset(p, 0, n)); return p; };
        g->dev = (Dev *) mem(sizeof(Dev));
        g->b.w = g->w;
        if (c.keys) { // streams 0..2 hold half a row a token, stream 3 a whole one
            const size_t r1 = c.keys * 2 / 5, r2 = r1 / 2; int * k = (int *) mem((r1 + 3 * r2) * 144);
            for (int s = 0; s < 3; ++s) g->b.key[s] = k + r2 * 36 * s;
            g->b.key[3] = k + r2 * 36 * 3;
        }
        g->bs = g->b;
        buffers(g->b, c, SOLO_STEP, 1, mem);
        g->layers = (GpuLayer *) mem(sizeof(GpuLayer) * N_ALL); g->b.layer = g->bs.layer = g->layers;
    } catch (int) { if (err) *err = g_err; return nullptr; } // the process gives up or goes on without the card
    return g;
}
void gpu_close(Gpu * g) { if (g) { gpu_stop(g); cudaDeviceReset(); } }

size_t gpu_share_bytes(const Gpu * g) {
    size_t at = 0; Bufs b = g->bs;
    buffers(b, g->c, MAX_STEP, N_LANE, [&](size_t n) { at = (at + n + 255) & ~(size_t) 255; return (void *) nullptr; });
    return at;
}
void gpu_share(Gpu * g, bool on, int head_ng) {
    gpu_stop(g);
    const size_t n = gpu_share_bytes(g), off = (g->c.weights - n) & ~(size_t) 255;
    if (on) {
        if ((size_t) g->misc.head + gq6_group(E / 256) * (size_t) head_ng > off) { fprintf(stderr, "gpu: no room for several chats\n"); abort(); }
        size_t at = off; buffers(g->bs, g->c, MAX_STEP, N_LANE, [&](size_t k) { void * p = g->w + at; at = (at + k + 255) & ~(size_t) 255; return p; });
    } else if (cudaMemcpy(g->w + off, g->image + off, g->c.weights - off, cudaMemcpyHostToDevice) != cudaSuccess) { fprintf(stderr, "gpu: upload failed\n"); abort(); }
    g->shared = on; g->misc.head_ng = head_ng;
}

char * gpu_block(Gpu * g) { return g->w; }
char * gpu_image(Gpu * g) { return g->image; }
void gpu_upload(Gpu * g) { gpu_stop(g); if (cudaMemcpy(g->w, g->image, g->c.weights, cudaMemcpyHostToDevice) != cudaSuccess) { fprintf(stderr, "gpu: upload failed\n"); abort(); } }
void gpu_layers(Gpu * g, const GpuLayer * l, int n, const GpuMisc & m) { gpu_stop(g); cudaMemcpy(g->layers, l, sizeof(GpuLayer) * (size_t) n, cudaMemcpyHostToDevice); g->misc = m; }

static void launch(Gpu * g) {
    if (g->first) { g->first(g->first_arg); g->first = nullptr; }
    if (g->up) while (cudaEventQuery(g->ev) == cudaErrorNotReady) { } // the last one is on its way out
    static const Dev zero = {};
    (void) zero;
    cudaMemsetAsync(g->dev, 0, offsetof(Dev, B), g->st); // counters; the lists and ropes stay
    g->mb->state = 1;
    __sync_synchronize();
    const cudaError_t e = (cudaFuncSetAttribute(k_persist, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM), k_persist<<<g->nblk, NT, SMEM, g->st>>>(g->mb_dev, g->dev, g->shared ? g->bs : g->b, g->misc, g->mb->done, 100000000ull), cudaGetLastError());
    if (e != cudaSuccess) { fprintf(stderr, "gpu: launch: %s\n", cudaGetErrorString(e)); abort(); }
    cudaEventRecord(g->ev, g->st);
    cudaStreamQuery(g->st); // submit
    g->up = true;
}

static int post(Gpu * g, const Job & j) {
    const int s = g->seq + 1;
    while (s - g->mb->done > 15) __builtin_ia32_pause();
    g->mb->job[s & 15] = j; g->kind[s & 255] = (unsigned char) j.type;
    __sync_synchronize();
    g->mb->seq = s; g->seq = s;
    __sync_synchronize();
    if (!g->up || g->mb->state == 0) {
        if (j.type == J_EXIT) return s;
        // jobs before this one may still be unread by a kernel that went idle: the new one starts at the first of them
        while (g->up && cudaEventQuery(g->ev) == cudaErrorNotReady) { }
        launch(g);
    }
    return s;
}

void gpu_soon(Gpu * g) { g->mb->soon = g->seq + 1; }
int gpu_step(Gpu * g, int B, const GpuStep * s) { g->B = B; Job j{}; j.type = J_STEP; j.B = B; j.in = gpu_dev(s); return post(g, j); }
int gpu_att1(Gpu * g, int l, const char * x, const GpuPick * p, int picks, int groups) { Job j{}; j.type = J_ATT1; j.c = groups; j.l = l; j.B = g->B; j.x = (const char *) gpu_dev(x); j.a = p ? picks : 0; j.in = p ? gpu_dev(p) : nullptr; return post(g, j); }
static void ys(Job & j, float * const y[4]) { for (int k = 0; k < 4; ++k) j.y[k] = (float *) gpu_dev(y[k]); }
int gpu_att2(Gpu * g, int l, const GpuAttIn * in, float * const y[4], int groups, bool block) { Job j{}; j.type = J_ATT2; j.b = block; j.c = groups; j.l = l; j.B = g->B; j.in = in ? gpu_dev(in) : nullptr; j.same = in && in->same; ys(j, y); return post(g, j); }
int gpu_att(Gpu * g, int l, const char * x, const GpuAttIn * in, float * const y[4], int groups) { Job j{}; j.type = J_ATT; j.b = 0; j.c = groups; j.l = l; j.B = g->B; j.x = (const char *) gpu_dev(x); j.in = in ? gpu_dev(in) : nullptr; j.same = in && in->same; ys(j, y); return post(g, j); }
int gpu_shexp(Gpu * g, int l, const char * x, const float * cx, float * const y[4]) { Job j{}; j.type = J_SHEXP; j.l = l; j.B = g->B; j.x = (const char *) gpu_dev(x); j.in = gpu_dev(cx); ys(j, y); return post(g, j); }
int gpu_engram(Gpu * g, int e, const char * x, float * const y[4], int part, int parts) {
    const int n = (S + 1) * E / 4; Job j{}; j.type = J_ENGRAM; j.l = e; j.B = g->B; j.x = (const char *) gpu_dev(x); j.a = n * part / parts; j.b = n * (part + 1) / parts - j.a; ys(j, y); return post(g, j);
}
int gpu_head(Gpu * g, const char * x, int B, float * y, int ld) { Job j{}; j.type = J_HEAD; j.B = B; j.x = (const char *) gpu_dev(x); j.y[0] = (float *) gpu_dev(y); j.c = ld; return post(g, j); }
int gpu_rows(Gpu * g, const GpuAttIn * in) { Job j{}; j.type = J_ROWS; j.in = gpu_dev(in); return post(g, j); }
bool gpu_done(Gpu * g, int job) { return g->mb->done - job >= 0; }
void gpu_wait(Gpu * g, int job) { while (g->mb->done - job < 0) __builtin_ia32_pause(); }
int gpu_last(Gpu * g) { return g->seq; }
void gpu_stages(Gpu * g, bool print) { for (int k = 1; k < 9; ++k) { if (print && g->mb->ns[k]) { printf("    card job %d:", k); double p = 0; const int n = (int) g->mb->st[k][39]; for (int i = 1; i <= n; ++i) { const double v = (double) g->mb->st[k][i] / g->mb->ns[k] * 1e-3; printf(" %.1f", v - p); p = v; } printf("  = %.1f us\n", p); } g->mb->ns[k] = 0; for (int i = 0; i < 40; ++i) g->mb->st[k][i] = 0; } }
int gpu_kind(Gpu * g, int job) { return g->kind[job & 255]; }
void gpu_times(Gpu * g, int job, double * t0, double * t1) { *t0 = (double) g->mb->t[0][job & 255] * 1e-3; *t1 = (double) g->mb->t[1][job & 255] * 1e-3; }
void gpu_first(Gpu * g, void (* f)(void *), void * arg) { g->first = f; g->first_arg = arg; }
void gpu_stop(Gpu * g) {
    if (!g->up) return;
    if (g->mb->state) { Job j{}; j.type = J_EXIT; post(g, j); }
    cudaStreamSynchronize(g->st);
    g->up = false; g->mb->done = g->seq;
}
int gpu_peek(Gpu * g, const char * what, float * out, int n) {
    gpu_stop(g);
    const std::string w = what; const void * p = w == "f" ? (void *) g->b.f : w == "q" ? (void *) g->b.q : w == "o" ? (void *) g->b.o : w == "oa" ? (void *) g->b.oa : w == "sc" ? (void *) g->b.sc : nullptr;
    if (!p) return 0;
    cudaMemcpy(out, p, (size_t) n * 4, cudaMemcpyDeviceToHost);
    return n;
}

} // namespace rx
