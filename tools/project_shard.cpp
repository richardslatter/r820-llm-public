// project_shard in.gguf edit.bin out.gguf: W' = W - Q diag(s) Q^T W on the named BF16 matrices of a shard (edit.bin from ablit_edit.py), the
// rest copied. Rows are the output dimension (ne1), so Q^T mixes rows. Requantise the result as usual (scripts/make-model.sh does).
//   g++ -O3 -march=native -std=c++17 -fopenmp project_shard.cpp -o project_shard
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <map>
#include <string>
#include <vector>
struct tensor { uint64_t ne[4]; uint32_t type; size_t off; };
static const char * g; static size_t at;
template <typename T> static T rd() { T v; memcpy(&v, g + at, sizeof v); at += sizeof v; return v; }
static std::string str() { const uint64_t n = rd<uint64_t>(); std::string s(g + at, n); at += n; return s; }
static uint64_t value(uint32_t t) {
    static const int size[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { str(); return 0; }
    if (t == 9) { const uint32_t e = rd<uint32_t>(); const uint64_t n = rd<uint64_t>(); if (e == 8) for (uint64_t i = 0; i < n; ++i) str(); else at += n*size[e]; return 0; }
    uint64_t v = 0; memcpy(&v, g + at, size[t]); at += size[t]; return v;
}
static inline float f32(uint16_t h) { const uint32_t u = (uint32_t) h << 16; float f; memcpy(&f, &u, 4); return f; }
static inline uint16_t bf16(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); } // nearest even
int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s in.gguf edit.bin out.gguf\n", argv[0]); return 2; }
    FILE * e = fopen(argv[2], "rb"); int h[3];
    if (!e || fread(h, 4, 3, e) != 3) { perror(argv[2]); return 2; }
    const int nt = h[0], R = h[1], K = h[2];
    std::vector<float> Q((size_t) R*K); if (fread(Q.data(), 4, Q.size(), e) != Q.size()) return 2;
    std::map<std::string, std::vector<float>> edit;
    for (int i = 0; i < nt; ++i) { char n[65] = {}; std::vector<float> s(K); if (fread(n, 1, 64, e) != 64 || fread(s.data(), 4, K, e) != (size_t) K) return 2; edit[n] = s; }
    const int fi = open(argv[1], O_RDONLY); struct stat st; if (fi < 0 || fstat(fi, &st)) { perror(argv[1]); return 2; }
    g = (const char *) mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fi, 0);
    at = 8; const uint64_t n_t = rd<uint64_t>(), n_kv = rd<uint64_t>(); size_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) { const std::string k = str(); const uint32_t t = rd<uint32_t>(); const uint64_t v = value(t); if (k == "general.alignment") align = v; }
    std::map<std::string, tensor> ts;
    for (uint64_t i = 0; i < n_t; ++i) { const std::string n = str(); tensor t; const uint32_t nd = rd<uint32_t>(); for (int k = 0; k < 4; ++k) t.ne[k] = k < (int) nd ? rd<uint64_t>() : 1; t.type = rd<uint32_t>(); t.off = rd<uint64_t>(); ts[n] = t; }
    const size_t data = (at + align - 1)/align*align;
    const int fo = open(argv[3], O_RDWR | O_CREAT | O_EXCL, 0644); if (fo < 0 || ftruncate(fo, st.st_size)) { perror(argv[3]); return 2; }
    char * o = (char *) mmap(nullptr, st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fo, 0);
    #pragma omp parallel for
    for (long i = 0; i < (long) (st.st_size >> 22) + 1; ++i) { const size_t a = (size_t) i << 22; if (a < (size_t) st.st_size) memcpy(o + a, g + a, std::min<size_t>(1 << 22, st.st_size - a)); }
    int done = 0; double worst = 0;
    for (auto & kv : edit) {
        auto it = ts.find(kv.first);
        if (it == ts.end() || it->second.type != 30 || it->second.ne[1] != (uint64_t) R || it->second.ne[2] != 1) { fprintf(stderr, "%s: not a BF16 matrix with %d rows here\n", kv.first.c_str(), R); return 1; }
        const int64_t C = it->second.ne[0]; const uint16_t * w = (const uint16_t *) (g + data + it->second.off); uint16_t * d = (uint16_t *) (o + data + it->second.off);
        double before = 0, after = 0, change = 0, total = 0;
        #pragma omp parallel for reduction(+:before, after, change, total)
        for (int64_t c0 = 0; c0 < C; c0 += 64) {
            const int n = (int) std::min<int64_t>(64, C - c0); std::vector<double> p((size_t) K*n), q((size_t) K*n);
            for (int r = 0; r < R; ++r) for (int k = 0; k < K; ++k) for (int c = 0; c < n; ++c) p[k*n + c] += (double) Q[(size_t) r*K + k]*f32(w[r*C + c0 + c]);
            for (int r = 0; r < R; ++r) for (int c = 0; c < n; ++c) {
                const double x = f32(w[r*C + c0 + c]); double y = x;
                for (int k = 0; k < K; ++k) y -= Q[(size_t) r*K + k]*kv.second[k]*p[k*n + c];
                const uint16_t b = bf16((float) y); d[r*C + c0 + c] = b; const double z = f32(b); change += (z - x)*(z - x); total += x*x;
                for (int k = 0; k < K; ++k) q[k*n + c] += Q[(size_t) r*K + k]*z;
            }
            // what is left along Q against (1 - s) of what was there
            for (int k = 0; k < K; ++k) for (int c = 0; c < n; ++c) { const double want = (1 - kv.second[k])*p[k*n + c]; before += p[k*n + c]*p[k*n + c]; after += (q[k*n + c] - want)*(q[k*n + c] - want); }
        }
        worst = std::max(worst, sqrt(after/before)); ++done;
        if (done % 16 == 1) printf("%-32s strength %.2f, the matrix changes by %.2f%%, projection off by %.2g\n", kv.first.c_str(), kv.second[0], 100*sqrt(change/total), sqrt(after/before));
    }
    printf("%d matrices edited, projection off by at most %.2g\n", done, worst);
    return 0;
}
