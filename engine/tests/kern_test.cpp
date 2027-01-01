// Each CPU kernel against a double precision reference on random data.
#include "../src/kern.h"
#include <cstdio>
#include <random>
#include <vector>
using namespace rx;
static std::mt19937 rng(1);
static float rnd() { static std::normal_distribution<float> d; return d(rng); }
static int bad = 0;
static void check(const char * what, double err, double lim) { printf("%-34s %.2e %s\n", what, err, err <= lim ? "ok" : "BAD"); bad += !(err <= lim); }
template <class T> T * al(size_t n) { return (T *) aligned_alloc(64, (n * sizeof(T) + 63) & ~(size_t) 63); }

int main() {
    // exp, silu
    double e = 0; for (float x = -87; x < 87; x += 0.0137f) { float o[8]; _mm256_storeu_ps(o, vexp(_mm256_set1_ps(x))); e = std::max(e, std::fabs(o[3] / std::exp((double) x) - 1)); } check("exp", e, 3e-7);
    e = 0; for (float x = -20; x < 10; x += 0.0137f) { float o[8]; _mm256_storeu_ps(o, vsilu(_mm256_set1_ps(x))); const double r = x / (1 + std::exp(-(double) x)); e = std::max(e, std::fabs(o[3] - r) / (std::fabs(r) + 1e-6)); } check("silu", e, 5e-7);
    e = 0; for (float x = -40; x < 60; x += 0.0137f) { float o[8]; _mm256_storeu_ps(o, vsqrt_softplus(_mm256_set1_ps(x))); const double r = std::sqrt(std::log1p(std::exp((double) x))); e = std::max(e, std::fabs(o[3] - r) / r); } check("sqrt_softplus", e, 5e-7);
    for (int n : {1024, 1280, 2304, 5120}) for (int B = 1; B <= 8; ++B) {
        std::vector<Act> a; std::vector<std::vector<double>> ad;
        for (int b = 0; b < B; ++b) {
            float * x = al<float>(n); for (int i = 0; i < n; ++i) x[i] = rnd() * (i % 97 == 0 ? 20 : 1);
            a.push_back(act_at(al<char>(act_bytes(n)), n)); quantise(x, a[b], 0, n / 32);
            std::vector<double> d(n); double qe = 0, xx = 0; for (int i = 0; i < n; ++i) { d[i] = (double) a[b].q[i] * a[b].d[i / 32]; qe += (d[i] - x[i]) * (d[i] - x[i]); xx += x[i] * x[i]; }
            if (std::sqrt(qe / xx) > 0.02) { printf("quantise error %g\n", std::sqrt(qe / xx)); ++bad; }
            ad.push_back(d); free(x);
        }
        const int nr = 8; std::vector<std::vector<float>> o(B, std::vector<float>(nr)); float * op[8]; for (int b = 0; b < B; ++b) op[b] = o[b].data();
        std::vector<std::vector<double>> w(nr, std::vector<double>(n));
        const auto err = [&] { double m = 0; for (int b = 0; b < B; ++b) for (int r = 0; r < nr; ++r) { double s = 0, t = 0; for (int i = 0; i < n; ++i) { s += w[r][i] * ad[b][i]; t += std::fabs(w[r][i] * ad[b][i]); } m = std::max(m, std::fabs(s - o[b][r]) / t); } return m; };
        { // Q6
            std::vector<char> src((size_t) n / 256 * 210); char * m = al<char>(q6_group(n) * nr / 4); std::vector<std::vector<char>> rows;
            for (int r = 0; r < nr; ++r) {
                for (char & c : src) c = (char) rng();
                for (int b = 0; b < n / 256; ++b) { uint16_t h = (uint16_t) (0x1000 + rng() % 0x800); memcpy(&src[210 * b + 208], &h, 2);
                    for (int i = 0; i < 256; ++i) { const uint8_t * ql = (uint8_t *) &src[210 * b], * qh = ql + 128; const int8_t * sc = (int8_t *) ql + 192; const int j = i / 128, k = i % 128, c = k / 32, z = k % 32;
                        const int lo = c < 2 ? ql[64 * j + 32 * c + z] & 15 : ql[64 * j + 32 * (c - 2) + z] >> 4, hi = qh[32 * j + z] >> (2 * c) & 3; w[r][256 * b + i] = (double) f16_to_f32(h) * sc[i / 16] * ((lo | hi << 4) - 32); } }
                rows.push_back(src);
            }
            for (int r = 0; r < nr; r += 4) { const char * four[4] = {rows[r].data(), rows[r + 1].data(), rows[r + 2].data(), rows[r + 3].data()}; q6_pack(four, m + q6_group(n) * r / 4, n); }
            q6_mul(B, m, 0, nr, n, a.data(), op); const double x = err(); if (B == 1 || B == 8 || x > 1e-6) { char t[64]; snprintf(t, 64, "q6 n=%d B=%d", n, B); check(t, x, 1e-6); } free(m);
        }
        { // Q8
            char * m = al<char>(q8_row(n) * nr); std::vector<float> f(n);
            for (int r = 0; r < nr; ++r) { for (float & x : f) x = rnd(); q8_pack_row(f.data(), m + q8_row(n) * r, n); const float * d = (float *) (m + q8_row(n) * r); const int8_t * q = (int8_t *) (d + n / 32); for (int i = 0; i < n; ++i) w[r][i] = (double) d[i / 32] * q[i]; }
            q8_mul(B, m, q8_row(n), nr, n, a.data(), op); const double x = err(); if (B == 1 || x > 1e-6) { char t[64]; snprintf(t, 64, "q8 n=%d B=%d", n, B); check(t, x, 1e-6); } free(m);
        }
        static const double val[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        for (int pk = 0; pk < 2; ++pk) { // MXFP4
            const size_t st = pk ? fp4p_row(n) : fp4_row(n); std::vector<char> m(st * nr + 16);
            for (int r = 0; r < nr; ++r) { char * p = &m[st * r]; for (size_t i = 0; i < st; ++i) p[i] = (char) rng();
                if (pk) for (int i = 0; i < 4; ++i) p[i] = (char) (118 + rng() % 8); else for (int b = 0; b < n / 32; ++b) p[17 * b] = (char) (118 + rng() % 8);
                for (int i = 0; i < n; ++i) { const int b = i / 32, z = i % 32; const uint8_t * nb = (uint8_t *) (pk ? p + fp4p_head(n) + 16 * b : p + 17 * b + 1); const int ex = (uint8_t) (pk ? p[(uint8_t) p[4 + b / 4] >> (2 * (b % 4)) & 3] : p[17 * b]);
                    w[r][i] = val[z < 16 ? nb[z] & 15 : nb[z - 16] >> 4] * 0.5 * std::ldexp(1.0, ex - 127); } }
            fp4_mul(B, {m.data(), st, pk == 1}, 0, nr, n, a.data(), op); const double x = err(); if (B == 1 || B == 6 || x > 1e-6) { char t[64]; snprintf(t, 64, "fp4 %s n=%d B=%d", pk ? "packed" : "plain", n, B); check(t, x, 1e-6); }
        }
    }
    { // int16 rows, dots, mads
        float * k = al<float>(4 * 512), * q = al<float>(512), * y = al<float>(512); int16_t i16[512]; float x[512]; double ee = 0, xx = 0;
        for (int r = 0; r < 4; ++r) { for (float & v : x) v = rnd(); const float d = to_i16(x, i16, 512); k_to_f32(i16, d, k + 512 * r, 512); for (int i = 0; i < 512; ++i) { ee += std::pow(k[512 * r + i] - x[i], 2); xx += x[i] * x[i]; } }
        check("int16 row, relative rms", std::sqrt(ee / xx), 5e-5);
        for (int i = 0; i < 512; ++i) q[i] = rnd(); float s[4]; dot4(k, q, 512, s); double m = 0; for (int r = 0; r < 4; ++r) { double t = 0; for (int i = 0; i < 512; ++i) t += (double) k[512 * r + i] * q[i]; m = std::max(m, std::fabs(t - s[r])); } check("dot4", m, 3e-5);
        float * k8 = al<float>(8 * 512); memcpy(k8, k, 8192); memcpy(k8 + 4 * 512, k, 8192); float s8[8]; dot8(k8, q, 512, s8); m = 0; for (int r = 0; r < 8; ++r) { double t = 0; for (int i = 0; i < 512; ++i) t += (double) k8[512 * r + i] * q[i]; m = std::max(m, std::fabs(t - s8[r])); } check("dot8", m, 3e-5);
        const float w[4] = {.1f, .2f, .3f, .4f}; memset(y, 0, 2048); mad4(k, w, 512, y); mad1(k, .5f, 512, y); m = 0; float y8[512] __attribute__((aligned(32))) = {}; const float w8[8] = {.1f, .2f, .3f, .4f, .5f, .6f, .7f, .8f}; mad8(k8, w8, 512, y8); for (int i = 0; i < 512; ++i) { double t = 0; for (int r = 0; r < 8; ++r) t += (double) w8[r] * k8[512 * r + i]; m = std::max(m, std::fabs(t - y8[i])); } check("mad8", m, 2e-6); m = 0;
        for (int i = 0; i < 512; ++i) { double t = .5 * k[i]; for (int r = 0; r < 4; ++r) t += (double) w[r] * k[512 * r + i]; m = std::max(m, std::fabs(t - y[i])); } check("mad4/mad1", m, 1e-6);
        float * q2 = al<float>(512); for (int i = 0; i < 512; ++i) q2[i] = rnd(); float sa[4], sb[4]; dot4_2h(k, q, q2, 512, sa, sb); m = 0; for (int r = 0; r < 4; ++r) { double ta = 0, tb = 0; for (int i = 0; i < 512; ++i) { ta += (double) k[512 * r + i] * q[i]; tb += (double) k[512 * r + i] * q2[i]; } m = std::max(m, std::max(std::fabs(ta - sa[r]), std::fabs(tb - sb[r]))); } check("dot4_2h", m, 3e-5);
        float * ya = al<float>(512), * yb = al<float>(512); memset(ya, 0, 2048); memset(yb, 0, 2048); const float wb[4] = {.5f, .6f, .7f, .8f}; mad4_2h(k, w, wb, 512, ya, yb); m = 0; for (int i = 0; i < 512; ++i) { double ta = 0, tb = 0; for (int r = 0; r < 4; ++r) { ta += (double) w[r] * k[512 * r + i]; tb += (double) wb[r] * k[512 * r + i]; } m = std::max(m, std::max(std::fabs(ta - ya[i]), std::fabs(tb - yb[i]))); } check("mad4_2h", m, 2e-6);
    }
    printf(bad ? "%d BAD\n" : "all ok\n", bad); return bad != 0;
}
