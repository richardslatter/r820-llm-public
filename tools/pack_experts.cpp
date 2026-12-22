// pack_experts [--unpack] in.gguf out.gguf: the MXFP4 expert matrices of one shard in the packed layout (ggml-mxfp4p.h in the patched ggml/src), or
// back. Everything else is copied. The result is decoded again and compared with the input byte for byte; exit 0 only if it matches.
//   g++ -O3 -march=native -std=c++17 -pthread -I<ik_llama.cpp>/ggml/src pack_experts.cpp -o pack_experts
#include "ggml-mxfp4p.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct tensor { std::string name; uint64_t ne[4]; uint32_t type; size_t type_at, off; };
static const char * g; static size_t g_at;
template <typename T> static T rd() { T v; memcpy(&v, g + g_at, sizeof v); g_at += sizeof v; return v; }
static std::string str() { const uint64_t n = rd<uint64_t>(); std::string s(g + g_at, n); g_at += n; return s; }
static uint64_t value(uint32_t t) { // skips a value; returns integers
    static const int size[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { str(); return 0; }
    if (t == 9) { const uint32_t e = rd<uint32_t>(); const uint64_t n = rd<uint64_t>(); if (e == 8) for (uint64_t i = 0; i < n; ++i) str(); else g_at += n*size[e]; return 0; }
    uint64_t v = 0; memcpy(&v, g + g_at, size[t]); g_at += size[t]; return v;
}
static void par(size_t n, const std::function<void(size_t)> & f) {
    std::atomic<size_t> next{0}; std::vector<std::thread> th;
    for (int t = 0; t < 32; ++t) th.emplace_back([&] { for (size_t i; (i = next++) < n; ) f(i); });
    for (auto & t : th) t.join();
}

static bool can_pack(const char * m, int64_t n, int64_t rows) {
    const size_t rb = n/32*17;
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t s[4]; int d = 0;
        for (int64_t b = 0; b < n/32; ++b) {
            const uint8_t e = (uint8_t) m[r*rb + 17*b];
            int k = 0; while (k < d && s[k] != e) ++k;
            if (k == d) { if (d == 4) return false; s[d++] = e; }
        }
    }
    for (int q = 1; q <= 4; ++q) if (ggml_mxfp4p_is_packed(m + (q - 1)*rows/4*rb, rows/4*rb)) return false; // looks marked already
    return true;
}
static void pack(const char * in, char * out, int64_t n, int64_t rows) {
    const size_t rb = n/32*17, pb = ggml_mxfp4p_row_size(n), hb = ggml_mxfp4p_head(n), qb = rows/4*rb;
    for (int q = 0; q < 4; ++q) {
        for (int64_t r = 0; r < rows/4; ++r) {
            const char * x = in + q*qb + r*rb; char * y = out + q*qb + r*pb;
            uint8_t * s = (uint8_t *) y, * c = s + 4; int d = 0;
            memset(s, 0, hb);
            for (int64_t b = 0; b < n/32; ++b) {
                const uint8_t e = (uint8_t) x[17*b];
                int k = 0; while (k < d && s[k] != e) ++k;
                if (k == d) s[d++] = e;
                c[b/4] |= k << 2*(b%4);
                memcpy(y + hb + 16*b, x + 17*b + 1, 16);
            }
        }
        char * end = out + (q + 1)*qb;
        memset(out + q*qb + rows/4*pb, 0, qb - rows/4*pb);
        memcpy(end - 16, ggml_mxfp4p_mark(), 16);
    }
}
static void unpack(const char * in, char * out, int64_t n, int64_t rows) { // either layout to MXFP4
    const size_t rb = n/32*17, pb = ggml_mxfp4p_row_size(n), hb = ggml_mxfp4p_head(n), qb = rows/4*rb;
    for (int q = 0; q < 4; ++q) {
        const char * x = in + q*qb;
        if (!ggml_mxfp4p_is_packed(x, qb)) { memcpy(out + q*qb, x, qb); continue; }
        for (int64_t r = 0; r < rows/4; ++r) for (int64_t b = 0; b < n/32; ++b) {
            const uint8_t * s = (const uint8_t *) x + r*pb;
            char * y = out + q*qb + r*rb + 17*b;
            y[0] = (char) s[s[4 + b/4] >> 2*(b%4) & 3];
            memcpy(y + 1, x + r*pb + hb + 16*b, 16);
        }
    }
}

int main(int argc, char ** argv) {
    const bool back = argc > 1 && !strcmp(argv[1], "--unpack");
    if (argc != 3 + back) { fprintf(stderr, "usage: %s [--unpack] in.gguf out.gguf\n", argv[0]); return 2; }
    const uint32_t from = back ? 354 : 39, to = back ? 39 : 354;
    const int fi = open(argv[1 + back], O_RDONLY); struct stat st;
    if (fi < 0 || fstat(fi, &st)) { perror(argv[1 + back]); return 2; }
    const size_t size = st.st_size;
    g = (const char *) mmap(nullptr, size, PROT_READ, MAP_SHARED, fi, 0);
    if (memcmp(g, "GGUF", 4)) { fprintf(stderr, "not a GGUF file\n"); return 2; }
    g_at = 8; const uint64_t nt = rd<uint64_t>(), nkv = rd<uint64_t>(); size_t align = 32;
    for (uint64_t i = 0; i < nkv; ++i) { const std::string k = str(); const uint32_t t = rd<uint32_t>(); const uint64_t v = value(t); if (k == "general.alignment") align = v; }
    std::vector<tensor> ts(nt);
    for (auto & t : ts) { t.name = str(); const uint32_t nd = rd<uint32_t>(); for (int i = 0; i < 4; ++i) t.ne[i] = i < (int) nd ? rd<uint64_t>() : 1; t.type_at = g_at; t.type = rd<uint32_t>(); t.off = rd<uint64_t>(); }
    const size_t data = (g_at + align - 1)/align*align;

    const int fo = open(argv[2 + back], O_RDWR | O_CREAT | O_EXCL, 0755);
    if (fo < 0 || posix_fallocate(fo, 0, size)) { perror(argv[2 + back]); return 2; }
    char * o = (char *) mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fo, 0);
    // expert matrices, up before gate so that both get the same layout
    struct job { size_t at; int64_t n, rows; size_t pair; };
    std::vector<job> jobs; std::map<std::string, size_t> at; std::vector<char> is(size/4096 + 1, 0);
    for (auto & t : ts) at[t.name] = data + t.off;
    std::vector<size_t> flip;
    for (auto & t : ts) {
        const size_t p = t.name.find(".ffn_");
        if (t.type != from || p == std::string::npos || t.name.find("_exps.weight") == std::string::npos || t.ne[0]%128 || t.ne[1]%4) continue;
        const std::string pre = t.name.substr(0, p), other = t.name == pre + ".ffn_up_exps.weight" ? pre + ".ffn_gate_exps.weight" : t.name == pre + ".ffn_gate_exps.weight" ? pre + ".ffn_up_exps.weight" : "";
        if (!other.empty() && !at.count(other)) { fprintf(stderr, "%s: %s is in another shard\n", t.name.c_str(), other.c_str()); return 2; }
        const size_t mb = t.ne[0]/32*17*t.ne[1];
        for (uint64_t e = 0; e < t.ne[2]; ++e) jobs.push_back({ data + t.off + e*mb, (int64_t) t.ne[0], (int64_t) t.ne[1], other.empty() ? 0 : at[other] + e*mb });
        flip.push_back(t.type_at);
    }
    // everything first as it is, then the matrices over it
    par(size/(4 << 20) + 1, [&](size_t i) { const size_t a = i*(4 << 20); if (a < size) memcpy(o + a, g + a, std::min<size_t>(4 << 20, size - a)); });
    std::atomic<long> packed{0}, bad{0};
    par(jobs.size(), [&](size_t i) {
        const job & j = jobs[i];
        if (back) { unpack(g + j.at, o + j.at, j.n, j.rows); return; }
        if (!can_pack(g + j.at, j.n, j.rows) || (j.pair && !can_pack(g + j.pair, j.n, j.rows))) return;
        pack(g + j.at, o + j.at, j.n, j.rows); packed++;
    });
    for (size_t a : flip) memcpy(o + a, &to, 4);
    // check: all bytes outside the matrices and type ids equal, every matrix decodes to the input's
    std::vector<std::pair<size_t, size_t>> skip;
    for (size_t a : flip) skip.push_back({ a, a + 4 });
    for (auto & j : jobs) skip.push_back({ j.at, j.at + j.n/32*17*j.rows });
    std::sort(skip.begin(), skip.end());
    std::vector<std::pair<size_t, size_t>> rest; size_t pos = 0;
    for (auto & s : skip) { for (; pos < s.first; pos = std::min(s.first, pos + (4 << 20))) rest.push_back({ pos, std::min(s.first, pos + (4 << 20)) }); pos = s.second; }
    for (; pos < size; pos = std::min(size, pos + (4 << 20))) rest.push_back({ pos, std::min(size, pos + (4 << 20)) });
    par(rest.size(), [&](size_t i) { if (memcmp(g + rest[i].first, o + rest[i].first, rest[i].second - rest[i].first)) bad++; });
    par(jobs.size(), [&](size_t i) {
        const job & j = jobs[i]; const size_t mb = j.n/32*17*j.rows; std::vector<char> a(mb), b(mb);
        unpack(o + j.at, a.data(), j.n, j.rows); unpack(g + j.at, b.data(), j.n, j.rows);
        if (memcmp(a.data(), b.data(), mb)) bad++;
    });
    printf("%s: %zu expert matrices, %ld packed, %zu kept; %s\n", argv[2 + back], jobs.size(), packed.load(), back ? (size_t) 0 : jobs.size() - packed.load(), bad ? "MISMATCH" : "decodes to the input exactly");
    return bad ? 1 : 0;
}
