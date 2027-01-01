#include "image.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iterator>
#include <smmintrin.h>
#include <stdexcept>

namespace rx {
namespace {

[[noreturn]] void damaged() { throw std::runtime_error("the image is damaged"); }
[[noreturn]] void unsupported() { throw std::runtime_error("this kind of image is not supported"); }

void check(int64_t w, int64_t h) {
    if (w < 1 || h < 1) damaged();
    if (w > 1000000 || h > 1000000 || w * h > 100000000)
        throw std::runtime_error("the image is too large");
}

uint8_t clip(int v) { return (uint8_t) (v < 0 ? 0 : v > 255 ? 255 : v); }

struct In { // the bytes not read yet
    const uint8_t * p, * e;
    size_t left() const { return (size_t) (e - p); }
    const uint8_t * take(size_t n) { if (n > left()) damaged(); p += n; return p - n; }
    In part(size_t n) { const uint8_t * s = take(n); return {s, s + n}; }
    uint32_t u8() { return *take(1); }
    uint32_t le(int n) { const uint8_t * s = take((size_t) n); uint32_t v = 0; while (n--) v = v << 8 | s[n]; return v; }
    uint32_t be(int n) { const uint8_t * s = take((size_t) n); uint32_t v = 0; for (int i = 0; i < n; ++i) v = v << 8 | s[i]; return v; }
};
constexpr uint32_t tag(const char (&s)[5]) { return (uint32_t) (uint8_t) s[0] << 24 | (uint32_t) (uint8_t) s[1] << 16 | (uint32_t) (uint8_t) s[2] << 8 | (uint8_t) s[3]; }

// Bits from the lowest of each byte up: deflate and WebP lossless. Past the end come zeros, and an exception from the next fill()
struct Bits {
    const uint8_t * p, * e; uint64_t v = 0; int n = 0;
    void fill() { // to 56 bits
        if (n < 0) damaged();
        if (e - p >= 8) { uint64_t x; memcpy(&x, p, 8); v |= x << n; p += (63 - n) >> 3; n |= 56; }
        else while (n <= 56 && p < e) { v |= (uint64_t) *p++ << n; n += 8; }
    }
    uint32_t get(int k) { if (n < k) { fill(); if (n < k) damaged(); } const uint32_t r = (uint32_t) (v & ((1ull << k) - 1)); v >>= k; n -= k; return r; }
    uint32_t extra(int k) { const uint32_t r = (uint32_t) (v & ((1ull << k) - 1)); v >>= k; n -= k; return r; } // of the bits filled
    uint32_t sym(const uint16_t * t, int root) {
        uint32_t c = t[v & ((1u << root) - 1)];
        if ((int) (c & 15) > root) c = t[(c >> 4) + (v >> root & ((1u << ((int) (c & 15) - root)) - 1))];
        v >>= c & 15; n -= (int) (c & 15);
        return c >> 4;
    }
};

// Table for a Huffman code read lowest bit first, appended to `out`; returns its root bits. An entry is symbol << 4 | length.
// A length over the root's is that of the longest code with these first bits, and the "symbol" is then where their second table starts
int huffman(std::vector<uint16_t> & out, const uint8_t * len, int n, int root, bool deflate) {
    int count[16]{}, first[17]{}, left = 1, top = 1;
    for (int i = 0; i < n; ++i) ++count[len[i]];
    const int used = n - count[0];
    for (int l = 1; l < 16; ++l) {
        if ((left = left * 2 - count[l]) < 0) damaged();
        if (count[l]) top = l;
        first[l + 1] = (first[l] + count[l]) << 1;
    }
    if (left > 0) { // incomplete: allowed for a code of one symbol, which takes no bits in WebP
        if (deflate ? top > 1 : used != 1) damaged();
        if (!deflate) { for (int i = 0; i < n; ++i) if (len[i]) out.push_back((uint16_t) (i << 4)); return 0; }
    }
    root = std::min(root, top);
    const size_t at = out.size(), mask = ((size_t) 1 << root) - 1;
    out.resize(at + mask + 1, 0xfff1); // no such code: symbol 4095
    for (int pass = top > root ? 0 : 1; pass < 2; ++pass) {
        int next[17]; memcpy(next, first, sizeof(next));
        for (int i = 0; i < n; ++i) {
            const int l = len[i];
            if (!l) continue;
            uint32_t c = (uint32_t) next[l]++;
            c = (c & 0x5555) << 1 | (c >> 1 & 0x5555); c = (c & 0x3333) << 2 | (c >> 2 & 0x3333); c = (c & 0x0f0f) << 4 | (c >> 4 & 0x0f0f); c = (c << 8 | c >> 8) & 0xffff;
            c >>= 16 - l;
            uint16_t & r = out[at + (c & mask)];
            if (l <= root) { for (size_t k = c; pass && k <= mask; k += (size_t) 1 << l) out[at + k] = (uint16_t) (i << 4 | l); }
            else if (!pass) { if (r == 0xfff1 || (r & 15) < l) r = (uint16_t) l; }
            else for (size_t k = c >> root; k < (size_t) 1 << ((r & 15) - root); k += (size_t) 1 << (l - root)) out[at + (r >> 4) + k] = (uint16_t) (i << 4 | l);
        }
        if (!pass) for (size_t k = 0; k <= mask; ++k) if (out[at + k] != 0xfff1) {
            const size_t second = out.size() - at;
            if (second > 4095) damaged();
            out[at + k] |= (uint16_t) (second << 4);
            out.resize(out.size() + ((size_t) 1 << ((out[at + k] & 15) - root)));
        }
    }
    return root;
}

class Inflate { // a zlib stream, given out piece by piece
public:
    explicit Inflate(In in) : b{in.p, in.e}, buf(window * 4 + 300) {
        uint32_t h = b.get(8) << 8; h |= b.get(8);
        if ((h >> 8 & 15) != 8 || h >> 12 > 7 || h % 31 || (h & 32)) damaged();
    }
    void read(uint8_t * to, size_t n) {
        while (n) {
            if (rd == wr) more();
            const size_t k = std::min(n, wr - rd);
            memcpy(to, &buf[rd], k); to += k; rd += k; n -= k;
        }
    }
private:
    static constexpr size_t window = 32768;
    Bits b; std::vector<uint8_t> buf; size_t rd = 0, wr = 0;
    enum { Head, Stored, Codes, End } state = Head; bool last = false; size_t stored = 0;
    std::vector<uint16_t> table; int lroot = 0, droot = 0; size_t dist = 0; uint32_t s1 = 1, s2 = 0; // Adler-32

    void head() {
        if (last) {
            state = End;
            b.v >>= b.n & 7; b.n &= ~7; b.fill();
            if (b.n >= 32 && __builtin_bswap32(b.extra(32)) != (s2 << 16 | s1)) damaged();
            return;
        }
        last = b.get(1);
        const uint32_t type = b.get(2);
        if (type == 0) {
            b.v >>= b.n & 7; b.n &= ~7;
            stored = b.get(16);
            if ((stored ^ 0xffff) != b.get(16)) damaged();
            b.p -= b.n >> 3; b.v = 0; b.n = 0; state = Stored;
            return;
        }
        if (type == 3) damaged();
        uint8_t len[320]; int nl = 288, nd = 30;
        table.clear();
        if (type == 1) { for (int i = 0; i < 288; ++i) len[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8; memset(len + 288, 5, 32); nd = 32; }
        else {
            static const uint8_t order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            nl = (int) b.get(5) + 257; nd = (int) b.get(5) + 1;
            if (nl > 286 || nd > 30) damaged();
            uint8_t cl[19]{};
            for (int i = 0, n = (int) b.get(4) + 4; i < n; ++i) cl[order[i]] = (uint8_t) b.get(3);
            const int root = huffman(table, cl, 19, 7, true);
            for (int i = 0; i < nl + nd;) {
                b.fill();
                const uint32_t s = b.sym(table.data(), root);
                if (s < 16) { len[i++] = (uint8_t) s; continue; }
                if (s > 18 || (s == 16 && i == 0)) damaged();
                const int n = s == 16 ? 3 + (int) b.extra(2) : s == 17 ? 3 + (int) b.extra(3) : 11 + (int) b.extra(7);
                if (i + n > nl + nd) damaged();
                memset(len + i, s == 16 ? len[i - 1] : 0, (size_t) n); i += n;
            }
            table.clear();
        }
        lroot = huffman(table, len, nl, 10, true);
        dist = table.size();
        droot = huffman(table, len + nl, nd, 9, true);
        state = Codes;
    }
    void codes(size_t full) {
        static const uint16_t lbase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
        static const uint8_t lbits[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
        const uint16_t * lt = table.data(), * dt = lt + dist;
        Bits r = b; uint8_t * const o = buf.data(); size_t w = wr;
        while (w < full) {
            r.fill();
            uint32_t s = r.sym(lt, lroot);
            if (s < 256) {
                o[w++] = (uint8_t) s;
                if ((s = r.sym(lt, lroot)) < 256) { o[w++] = (uint8_t) s; continue; }
                r.fill();
            }
            if (s == 256) { state = Head; break; }
            if (s > 285) damaged();
            const size_t n = lbase[s - 257] + r.extra(lbits[s - 257]);
            s = r.sym(dt, droot);
            if (s > 29) damaged();
            const int x = s < 4 ? 0 : (int) (s >> 1) - 1;
            const size_t d = s < 4 ? s + 1 : ((2 + (s & 1)) << x) + 1 + r.extra(x);
            if (d > w) damaged();
            uint8_t * q = o + w; w += n;
            if (d >= 16) for (; q < o + w; q += 16) _mm_storeu_si128((__m128i *) q, _mm_loadu_si128((const __m128i *) (q - d)));
            else for (; q < o + w; ++q) *q = q[-(ptrdiff_t) d];
        }
        b = r; wr = w;
    }
    void more() {
        if (wr > window) { memmove(&buf[0], &buf[wr - window], window); rd = wr = window; }
        const size_t full = buf.size() - 300;
        while (wr < full && state != End) {
            size_t i = wr;
            if (state == Head) head();
            else if (state == Codes) codes(full);
            else {
                const size_t k = std::min(stored, full - wr);
                if (k > (size_t) (b.e - b.p)) damaged();
                memcpy(&buf[wr], b.p, k); b.p += k; wr += k;
                if ((stored -= k) == 0) state = Head;
            }
            while (i < wr) {
                for (const size_t k = std::min(wr, i + 5552); i < k; ++i) { s1 += buf[i]; s2 += s1; }
                s1 %= 65521; s2 %= 65521;
            }
        }
        if (rd == wr) damaged();
    }
};

// PNG

uint32_t crc32(const uint8_t * p, size_t n) {
    static const auto t = [] { std::array<uint32_t, 256> a; for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = c & 1 ? c >> 1 ^ 0xedb88320u : c >> 1; a[i] = c; } return a; }();
    uint32_t c = ~0u;
    while (n--) c = c >> 8 ^ t[(c ^ *p++) & 255];
    return ~c;
}

// one row; `raw`, `up` and `o` have 8 bytes to spare behind them
void unfilter(int filter, const uint8_t * raw, const uint8_t * up, uint8_t * o, size_t n, size_t bpp) {
    __m128i a = _mm_setzero_si128(), c = a;
    const auto each = [&](auto f) {
        for (size_t i = 0; i < n; i += bpp) {
            const __m128i b = _mm_loadl_epi64((const __m128i *) (up + i));
            a = f(_mm_loadl_epi64((const __m128i *) (raw + i)), b);
            _mm_storel_epi64((__m128i *) (o + i), a); c = b;
        }
    };
    switch (filter) {
        case 0: memcpy(o, raw, n); return;
        case 1: each([&](__m128i x, __m128i) { return _mm_add_epi8(x, a); }); return;
        case 2: for (size_t i = 0; i < n; ++i) o[i] = (uint8_t) (raw[i] + up[i]); return;
        case 3: each([&](__m128i x, __m128i b) { return _mm_add_epi8(x, _mm_sub_epi8(_mm_avg_epu8(a, b), _mm_and_si128(_mm_xor_si128(a, b), _mm_set1_epi8(1)))); }); return;
        case 4: each([&](__m128i x, __m128i b) {
            const __m128i a16 = _mm_cvtepu8_epi16(a), b16 = _mm_cvtepu8_epi16(b), c16 = _mm_cvtepu8_epi16(c), db = _mm_sub_epi16(b16, c16), da = _mm_sub_epi16(a16, c16);
            const __m128i pa = _mm_abs_epi16(db), pb = _mm_abs_epi16(da), pc = _mm_abs_epi16(_mm_add_epi16(da, db)), least = _mm_min_epi16(pc, _mm_min_epi16(pa, pb));
            const __m128i p = _mm_blendv_epi8(_mm_blendv_epi8(c16, b16, _mm_cmpeq_epi16(least, pb)), a16, _mm_cmpeq_epi16(least, pa));
            return _mm_add_epi8(x, _mm_packus_epi16(p, p));
        }); return;
        default: damaged();
    }
}

Pixels png(In in) {
    in.take(8);
    int w = 0, h = 0, depth = 0, type = 0; bool laced = false, data = false;
    uint8_t pal[768]{}, clear[256], key[3]{}; uint32_t grey = 0; bool keyed = false; std::vector<uint8_t> z;
    memset(clear, 255, sizeof(clear));
    while (in.left() >= 8) {
        const size_t n = in.be(4); const uint32_t id = in.be(4);
        if (id == tag("IDAT")) {
            const In d = in.part(std::min(n, in.left()));
            z.insert(z.end(), d.p, d.e); data = true;
            in.take(std::min<size_t>(4, in.left()));
            continue;
        }
        if (data) break;
        In d = in.part(n);
        if (crc32(d.p - 4, n + 4) != in.be(4)) damaged();
        if (id == tag("PLTE")) memcpy(pal, d.p, std::min<size_t>(n / 3 * 3, 768));
        if (id == tag("tRNS") && w && type < 4) { // the alpha of palette entries, or one transparent colour: Pillow looks for the low bytes of that in the finished picture
            keyed = true;
            if (type == 3) { memset(clear, 255, sizeof(clear)); memcpy(clear, d.p, std::min<size_t>(n, 256)); }
            else for (int i = 0; i < 3; ++i) if (i && type == 0) key[i] = key[0]; else { const uint32_t v = grey = d.be(2); key[i] = (uint8_t) (type == 0 && depth == 1 && v ? 255 : v); }
        }
        if (id != tag("IHDR")) continue;
        const uint32_t cols = d.be(4), rows = d.be(4);
        check(cols, rows);
        w = (int) cols; h = (int) rows; depth = (int) d.u8(); type = (int) d.u8(); d.u8();
        if (d.u8()) damaged();
        laced = d.u8();
    }
    static const uint8_t channels[7] = {1, 0, 3, 1, 2, 0, 4};
    if (!w || type > 6 || !channels[type] || (depth != 8 && depth != 16 && depth != 1 && depth != 2 && depth != 4) || (depth < 8 && type != 0 && type != 3) || (depth == 16 && type == 3)) damaged();
    if (type == 0 && depth <= 8) for (int i = 0; i < 1 << depth; ++i) memset(pal + i * 3, i * 255 / ((1 << depth) - 1), 3);
    const size_t bits = (size_t) channels[type] * (size_t) depth, bpp = (bits + 7) / 8;
    std::vector<uint8_t> raw((bits * (size_t) w + 7) / 8 + 9), row(raw.size()), up(raw.size());
    Pixels p{w, h, std::vector<uint8_t>((size_t) w * (size_t) h * 3), {}};
    if (keyed || type >= 4) p.a.resize((size_t) w * (size_t) h);
    Inflate zip({z.data(), z.data() + z.size()});
    const auto pass = [&](int x0, int y0, int dx, int dy) {
        const int n = (w - x0 + dx - 1) / dx;
        if (x0 >= w) return;
        std::fill(up.begin(), up.end(), 0);
        for (int y = y0; y < h; y += dy) {
            const size_t len = (bits * (size_t) n + 7) / 8;
            zip.read(raw.data(), len + 1);
            unfilter(raw[0], &raw[1], up.data(), row.data(), len, bpp);
            const uint8_t * s = row.data(); const size_t at = (size_t) y * (size_t) w + (size_t) x0; uint8_t * o = &p.rgb[at * 3];
            const auto index = [&](int i) { return s[(size_t) i * bits >> 3] >> (8 - bits - ((size_t) i * bits & 7)) & ((1 << bits) - 1); };
            if (type == 2 && depth == 8 && dx == 1) memcpy(o, s, len);
            else if (bits <= 8) for (int i = 0; i < n; ++i, o += dx * 3) memcpy(o, pal + 3 * index(i), 3);
            else if (type == 0) for (int i = 0; i < n; ++i, s += 2, o += dx * 3) o[0] = o[1] = o[2] = s[0]; // Pillow clips 16 bit grey: all but black is white then
            else { const int k = type == 4 ? 0 : depth / 8; for (int i = 0; i < n; ++i, s += bpp, o += dx * 3) { o[0] = s[0]; o[1] = s[k]; o[2] = s[2 * k]; } }
            s = row.data();
            if (!p.a.empty()) for (int i = 0; i < n; ++i) { const size_t q = at + (size_t) (i * dx); p.a[q] = type == 3 ? clear[index(i)] : type >= 4 ? s[(size_t) (i + 1) * bpp - (size_t) depth / 8]
                : (type == 0 && depth == 16 ? (uint32_t) (s[2 * i] << 8 | s[2 * i + 1]) != grey : memcmp(&p.rgb[q * 3], key, 3) != 0) ? 255 : 0; }
            std::swap(row, up);
        }
    };
    if (!laced) pass(0, 0, 1, 1);
    else { pass(0, 0, 8, 8); pass(4, 0, 8, 8); pass(0, 4, 4, 8); pass(2, 0, 4, 4); pass(0, 2, 2, 4); pass(1, 0, 2, 2); pass(0, 1, 1, 2); }
    return p;
}

// GIF

Pixels gif(In in) {
    in.take(6);
    int w = (int) in.le(2), h = (int) in.le(2);
    uint8_t pal[768];
    const auto palette = [&](size_t n) { // one that is a grey ramp counts as none: then an index past its end is a grey too
        const uint8_t * s = in.take(n * 3); bool grey = true;
        for (size_t i = 0; i < n * 3; ++i) grey = grey && s[i] == i / 3;
        for (size_t i = 0; i < 768; ++i) pal[i] = grey ? (uint8_t) (i / 3) : i < n * 3 ? s[i] : 0;
    };
    const uint32_t screen = in.u8(); in.take(2);
    palette(0);
    if (screen & 128) palette((size_t) 2 << (screen & 7));
    int back = 0; bool clear_back = false; // what the frame leaves uncovered: the transparent colour
    for (uint32_t c; (c = in.u8()) != ',';) {
        if (c == ';') damaged();
        if (c != '!') continue;
        bool control = in.u8() == 249;
        while (const uint32_t n = in.u8()) { const uint8_t * d = in.take(n); if (control && n >= 4 && (d[0] & 1)) { back = d[3]; clear_back = true; } control = false; }
    }
    const int x = (int) in.le(2), y = (int) in.le(2), fw = (int) in.le(2), fh = (int) in.le(2);
    const uint32_t flags = in.u8();
    if (flags & 128) palette((size_t) 2 << (flags & 7));
    check(fw, fh);
    w = std::max(w, x + fw); h = std::max(h, y + fh);
    check(w, h);
    const int bits = (int) in.u8();
    if (bits > 11) damaged();
    const int clear = 1 << bits;
    std::vector<uint8_t> idx((size_t) fw * (size_t) fh);
    uint16_t link[4096], size[4096]; uint8_t tail[4096]; // strings: all but the last byte, the length, the last byte
    for (int i = 0; i < clear; ++i) { tail[i] = (uint8_t) i; size[i] = 1; }
    int width = bits + 1, next = clear + 2, prev = -1, n = 0; uint32_t v = 0, block = 0;
    for (size_t o = 0; o < idx.size();) {
        while (n < width) { if (!block && !(block = in.u8())) damaged(); v |= in.u8() << n; n += 8; --block; }
        const int c = (int) (v & ((1u << width) - 1)); v >>= width; n -= width;
        if (c == clear) { width = bits + 1; next = clear + 2; prev = -1; continue; }
        if (c == clear + 1 || c > (prev < 0 ? clear : next)) damaged();
        int s = c == next ? prev : c; const size_t end = o + size[s];
        for (size_t k = end;; s = link[s]) { if (--k < idx.size()) idx[k] = tail[s]; if (s < clear) break; }
        o = end;
        if (c == next) { if (o < idx.size()) idx[o] = tail[s]; ++o; }
        if (prev >= 0 && next < 4096) {
            tail[next] = tail[s]; link[next] = (uint16_t) prev; size[next] = (uint16_t) (size[prev] + 1);
            if (next == (1 << width) - 1 && width < 12) ++width;
            ++next;
        }
        prev = c;
    }
    Pixels p{w, h, std::vector<uint8_t>((size_t) w * (size_t) h * 3), std::vector<uint8_t>(clear_back ? (size_t) w * (size_t) h : 0)};
    for (uint8_t * o = p.rgb.data(), * e = o + p.rgb.size(); o < e; o += 3) memcpy(o, pal + back * 3, 3);
    const uint8_t * s = idx.data();
    const bool laced = flags & 64;
    for (int pass = laced ? 0 : 4; pass < (laced ? 4 : 5); ++pass) { // every 8th row, those halfway between, and so on; or simply all
        static const uint8_t start[5] = {0, 4, 2, 1, 0}, step[5] = {8, 8, 4, 2, 1};
        for (int r = start[pass]; r < fh; r += step[pass]) {
            const size_t at = (size_t) (y + r) * (size_t) w + (size_t) x; uint8_t * o = &p.rgb[at * 3];
            if (clear_back) for (int i = 0; i < fw; ++i) p.a[at + (size_t) i] = s[i] == back ? 0 : 255;
            for (int i = 0; i < fw; ++i, o += 3) memcpy(o, pal + *s++ * 3, 3);
        }
    }
    return p;
}

// BMP

Pixels bmp(In in) {
    const uint8_t * const file = in.p;
    in.take(10);
    size_t at = in.le(4); const uint32_t head = in.le(4);
    if (head != 12 && head != 40 && head != 52 && head != 56 && head != 64 && head != 108 && head != 124) unsupported();
    In f = in.part(head - 4);
    int64_t w, h; uint32_t bits, kind = 0, colours = 0, mask[3] = {0xff0000, 0xff00, 0xff}; bool down = false;
    if (head == 12) { w = f.le(2); h = f.le(2); f.le(2); bits = f.le(2); }
    else {
        w = f.le(4); h = f.le(4); f.le(2); bits = f.le(2); kind = f.le(4); f.take(12); colours = f.le(4); f.le(4);
        if ((down = h >> 24 == 255)) h = (1ll << 32) - h;
    }
    check(w, h);
    if (bits != 1 && bits != 4 && bits != 8 && bits != 16 && bits != 24 && bits != 32) unsupported();
    if (bits == 16) { mask[0] = 0x7c00; mask[1] = 0x3e0; mask[2] = 0x1f; }
    if (kind == 3 && bits > 8) { In & m = head >= 52 ? f : in; uint32_t a = m.le(4), b = m.le(4), c = m.le(4); if (a | b | c) { mask[0] = a; mask[1] = b; mask[2] = c; } }
    else if (kind > 2 || (kind && bits > 8)) unsupported();
    uint8_t pal[256][3]{};
    if (bits <= 8) { // Pillow scrambles 4 and 8 bit files with a palette of black and white, or of the greys 0 to 15; they are read properly here
        const size_t each = head == 12 ? 3 : 4, n = colours ? colours : 1u << bits;
        if (at == 14 + head) at += n * each;
        In c{in.p, in.e};
        for (size_t i = 0; i < n && i < 256 && c.left() >= each; ++i, c.p += each) { pal[i][0] = c.p[2]; pal[i][1] = c.p[1]; pal[i][2] = c.p[0]; }
        if (!at) at = (size_t) (in.p - file) + std::min(in.left(), n * each);
    }
    if (!at) at = (size_t) (in.p - file);
    In d{file, in.e}; d.take(at);
    const size_t cols = (size_t) w, rows = (size_t) h, stride = (cols * bits + 31) / 32 * 4;
    Pixels p{(int) w, (int) h, std::vector<uint8_t>(cols * rows * 3), {}};
    const auto line = [&](size_t y) { return &p.rgb[(down ? y : rows - 1 - y) * cols * 3]; };
    if (kind == 1 || kind == 2) { // run lengths
        std::vector<uint8_t> idx(cols * rows);
        size_t o = 0, x = 0;
        while (o < idx.size()) {
            const uint32_t n = d.u8(), c = d.u8();
            if (n) {
                const size_t k = std::min<size_t>(n, x < cols ? cols - x : 0);
                for (size_t i = 0; i < k && o < idx.size(); ++i) idx[o++] = (uint8_t) (kind == 1 ? c : i & 1 ? c & 15 : c >> 4);
                x += k;
            } else if (c == 0) { o = (o + cols - 1) / cols * cols; x = 0; }
            else if (c == 1) damaged();
            else if (c == 2) { const size_t right = d.u8(), up = d.u8(); o += right + up * cols; x = o % cols; }
            else {
                const size_t k = std::min<size_t>(c, idx.size() - o); const uint8_t * s = d.take(kind == 1 ? k : (k + 1) / 2);
                for (size_t i = 0; i < k; ++i) idx[o++] = kind == 1 ? s[i] : i & 1 ? s[i / 2] & 15 : s[i / 2] >> 4;
                x += c;
                if (o < idx.size() && ((d.p - file) & 1)) d.take(1);
            }
        }
        for (size_t y = 0, i = 0; y < rows; ++y) { uint8_t * q = line(y); for (x = 0; x < cols; ++x, q += 3) memcpy(q, pal[idx[i++]], 3); }
        return p;
    }
    int shift[3];
    for (int i = 0; bits > 8 && i < 3; ++i) {
        shift[i] = mask[i] ? __builtin_ctz(mask[i]) : 0;
        const uint32_t m = mask[i] >> shift[i];
        if (bits == 16 ? m != 31 && (i != 1 || m != 63) : m != 255 || shift[i] % 8 || shift[i] >= (int) bits) unsupported();
    }
    for (size_t y = 0; y < rows; ++y) {
        const uint8_t * s = d.take(y + 1 < rows ? stride : (cols * bits + 7) / 8); uint8_t * q = line(y);
        if (bits <= 8) for (size_t x = 0; x < cols; ++x, q += 3) memcpy(q, pal[s[x * bits >> 3] >> (8 - bits - (x * bits & 7)) & ((1u << bits) - 1)], 3);
        else if (bits == 16) for (size_t x = 0; x < cols; ++x, s += 2, q += 3) { const uint32_t v = s[0] | (uint32_t) s[1] << 8; for (int i = 0; i < 3; ++i) { const uint32_t m = mask[i] >> shift[i]; q[i] = (uint8_t) ((v >> shift[i] & m) * 255 / m); } }
        else for (size_t x = 0; x < cols; ++x, s += bits / 8, q += 3) for (int i = 0; i < 3; ++i) q[i] = s[shift[i] / 8];
    }
    return p;
}

// chroma twice as wide: 3/4 of the nearer sample and 1/4 of the further one. s[-1] and s[n] are written; the four sums are over `1 << shift`
void widen(uint16_t * s, int n, uint8_t * o, int even, int odd, int shift) {
    s[-1] = s[0]; s[n] = s[n - 1];
    for (int i = 0; i < n; ++i) { o[2 * i] = (uint8_t) ((3 * s[i] + s[i - 1] + even) >> shift); o[2 * i + 1] = (uint8_t) ((3 * s[i] + s[i + 1] + odd) >> shift); }
}

// JPEG, as libjpeg-turbo decodes it by default

struct Pair { __m128i lo, hi; };
Pair madd(__m128i a, __m128i b, int x, int y) { const __m128i k = _mm_set1_epi32((int) ((uint32_t) y << 16 | (uint16_t) x)); return {_mm_madd_epi16(_mm_unpacklo_epi16(a, b), k), _mm_madd_epi16(_mm_unpackhi_epi16(a, b), k)}; }
Pair operator+(Pair a, Pair b) { return {_mm_add_epi32(a.lo, b.lo), _mm_add_epi32(a.hi, b.hi)}; }
Pair operator-(Pair a, Pair b) { return {_mm_sub_epi32(a.lo, b.lo), _mm_sub_epi32(a.hi, b.hi)}; }

// jidctint: eight columns, then the transposed result, in the 16 bit lanes of its SIMD version (it saturates where the C one wraps)
void idct_pass(__m128i * r, int shift) {
    const auto wide = [](__m128i v) { const __m128i z = _mm_setzero_si128(); return Pair{_mm_srai_epi32(_mm_unpacklo_epi16(z, v), 3), _mm_srai_epi32(_mm_unpackhi_epi16(z, v), 3)}; };
    const Pair e0 = wide(_mm_add_epi16(r[0], r[4])), e1 = wide(_mm_sub_epi16(r[0], r[4])), e2 = madd(r[2], r[6], 4433, 4433 - 15137), e3 = madd(r[2], r[6], 4433 + 6270, 4433);
    const __m128i z3 = _mm_add_epi16(r[7], r[3]), z4 = _mm_add_epi16(r[5], r[1]);
    const Pair y3 = madd(z3, z4, 9633 - 16069, 9633), y4 = madd(z3, z4, 9633, 9633 - 3196);
    const Pair even[4] = {e0 + e3, e1 + e2, e1 - e2, e0 - e3};
    const Pair odd[4] = {madd(r[7], r[1], -7373, 12299 - 7373) + y4, madd(r[5], r[3], -20995, 25172 - 20995) + y3, madd(r[5], r[3], 16819 - 20995, -20995) + y4, madd(r[7], r[1], 2446 - 7373, -7373) + y3};
    const __m128i half = _mm_set1_epi32(1 << (shift - 1));
    const auto down = [&](Pair p) { return _mm_packs_epi32(_mm_srai_epi32(_mm_add_epi32(p.lo, half), shift), _mm_srai_epi32(_mm_add_epi32(p.hi, half), shift)); };
    for (int i = 0; i < 4; ++i) { r[i] = down(even[i] + odd[i]); r[7 - i] = down(even[i] - odd[i]); }
    for (int k = 0; k < 3; ++k) { __m128i t[8]; for (int i = 0; i < 4; ++i) { t[2 * i] = _mm_unpacklo_epi16(r[i], r[i + 4]); t[2 * i + 1] = _mm_unpackhi_epi16(r[i], r[i + 4]); } memcpy(r, t, sizeof(t)); }
}

void idct(const int16_t * c, const uint16_t * q, uint8_t * o, size_t stride) {
    __m128i r[8], rest = _mm_setzero_si128();
    for (int i = 0; i < 8; ++i) {
        r[i] = _mm_loadu_si128((const __m128i *) (c + i * 8));
        if (i) rest = _mm_or_si128(rest, r[i]);
        r[i] = _mm_mullo_epi16(r[i], _mm_loadu_si128((const __m128i *) (q + i * 8)));
    }
    if (_mm_testz_si128(rest, rest)) { // columns of one value each: this wraps where the full pass would saturate, as in libjpeg-turbo
        alignas(16) int16_t w[8]; _mm_store_si128((__m128i *) w, _mm_slli_epi16(r[0], 2));
        for (int i = 0; i < 8; ++i) r[i] = _mm_set1_epi16(w[i]);
    } else idct_pass(r, 11);
    idct_pass(r, 18);
    for (int i = 0; i < 8; ++i) _mm_storel_epi64((__m128i *) (o + (size_t) i * stride), _mm_add_epi8(_mm_packs_epi16(r[i], r[i]), _mm_set1_epi8(-128)));
}

const uint8_t zigzag[80] = {0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52,
    45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63, 63}; // a damaged run may end past 63

// the tables of a JPEG without any, as frames of Motion JPEG are: those of the standard's annex K, in the form of a DHT segment
const uint8_t standard_tables[416] = {
    0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125, 1, 2, 3, 0, 4, 17, 5, 18, 33, 49, 65,
    6, 19, 81, 97, 7, 34, 113, 20, 50, 129, 145, 161, 8, 35, 66, 177, 193, 21, 82, 209, 240, 36, 51, 98, 114, 130, 9, 10, 22, 23, 24, 25, 26, 37, 38, 39, 40, 41, 42, 52, 53, 54, 55,
    56, 57, 58, 67, 68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 131, 132, 133, 134, 135,
    136, 137, 138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199,
    200, 201, 202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 1, 0, 3, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 17, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119, 0, 1, 2, 3, 17, 4, 5, 33, 49, 6, 18, 65, 81, 7, 97, 113,
    19, 34, 50, 129, 8, 20, 66, 145, 161, 177, 193, 9, 35, 51, 82, 240, 21, 98, 114, 209, 10, 22, 36, 52, 225, 37, 241, 23, 24, 25, 26, 38, 39, 40, 41, 42, 53, 54, 55, 56, 57, 58, 67,
    68, 69, 70, 71, 72, 73, 74, 83, 84, 85, 86, 87, 88, 89, 90, 99, 100, 101, 102, 103, 104, 105, 106, 115, 116, 117, 118, 119, 120, 121, 122, 130, 131, 132, 133, 134, 135, 136, 137,
    138, 146, 147, 148, 149, 150, 151, 152, 153, 154, 162, 163, 164, 165, 166, 167, 168, 169, 170, 178, 179, 180, 181, 182, 183, 184, 185, 186, 194, 195, 196, 197, 198, 199, 200, 201,
    202, 210, 211, 212, 213, 214, 215, 216, 217, 218, 226, 227, 228, 229, 230, 231, 232, 233, 234, 242, 243, 244, 245, 246, 247, 248, 249, 250};

int exif_turn(const uint8_t * b, size_t size) { // the orientation of an Exif segment, 1 to 8; 0: none
    const auto num = [&](size_t at, size_t n) { uint32_t v = 0; if (at + n <= size) for (size_t i = 0; i < n; ++i) v |= (uint32_t) b[at + i] << 8 * (*b == 'I' ? i : n - 1 - i); return v; };
    const size_t dir = num(4, 4);
    for (size_t i = 0, n = num(dir, 2); i < n; ++i) if (num(dir + 2 + 12 * i, 2) == 0x112) { const uint32_t v = num(dir + 10 + 12 * i, 2); return v < 9 ? (int) v : 0; }
    return 0;
}
Pixels turned(Pixels p, int how) { // as ImageOps.exif_transpose does it
    if (how < 2) return p;
    const bool swap = how > 4, right = how == 2 || how == 3 || how > 6, up = how == 3 || how == 4 || how == 6 || how == 7;
    Pixels o{swap ? p.h : p.w, swap ? p.w : p.h, std::vector<uint8_t>(p.rgb.size()), {}}; uint8_t * q = o.rgb.data();
    for (int y = 0; y < o.h; ++y) for (int x = 0; x < o.w; ++x, q += 3) {
        const int a = swap ? y : x, b = swap ? x : y;
        memcpy(q, &p.rgb[((size_t) (up ? p.h - 1 - b : b) * (size_t) p.w + (size_t) (right ? p.w - 1 - a : a)) * 3], 3);
    }
    return o;
}

class Jpeg {
public:
    int turn = 0;
    explicit Jpeg(In in) : in(in) {}
    Pixels run() {
        in.take(2);
        for (In s{standard_tables, std::end(standard_tables)}; s.left();) huffman_table(s);
        for (;;) {
            const int m = next_marker();
            if (m == 0xd9) { if (!nc || !scans) damaged(); return finish(); }
            if (m == 1 || (m >= 0xd0 && m <= 0xd7)) continue;
            const uint32_t n = in.be(2);
            if (n < 2) damaged();
            In s = in.part(n - 2);
            if (m == 0xc4) while (s.left()) huffman_table(s);
            else if (m == 0xdb) while (s.left()) {
                const uint32_t t = s.u8();
                if ((t & 15) > 3) damaged();
                for (int i = 0; i < 64; ++i) quant[t & 15][zigzag[i]] = (uint16_t) s.be(t >> 4 ? 2 : 1);
                have_quant[t & 15] = true;
            }
            else if (m >= 0xc0 && m <= 0xc2) frame(s, m == 0xc2);
            else if (m > 0xc2 && m < 0xd0 && m != 0xcc) unsupported();
            else if (m == 0xdd) restart = (int) s.be(2);
            else if (m == 0xe0 && n >= 16 && !memcmp(s.p, "JFIF", 5)) jfif = true;
            else if (m == 0xe1 && n >= 16 && !memcmp(s.p, "Exif\0", 6)) { if (!turn) turn = exif_turn(s.p + 6, s.left() - 6); }
            else if (m == 0xee && n >= 14 && !memcmp(s.p, "Adobe", 5)) adobe = s.p[11];
            else if (m == 0xda && scan(s)) return finish();
        }
    }
private:
    // fast: length << 8 | symbol by the next 9 bits. For longer codes the last one of each length, and what to add for the place in val
    struct Table { uint16_t fast[512]; int top[17], off[17]; uint8_t val[256]; bool any = false; };
    struct Plane {
        uint32_t id; int h, v, quant; int bw, bh, nw, nh, w, rows; // blocks as stored and as the picture needs them, samples
        std::vector<uint8_t> px; std::vector<int16_t> co;
        uint16_t q[64]; bool seen = false; int td = 0, ta = 0; uint32_t pred = 0;
        int known[64], before[10]; // low bits still missing from each coefficient, -1: it was never sent; and the same before the last scan
    };
    In in; int marker = 0;
    Table dc[4], ac[4]; uint16_t quant[4][64]; bool have_quant[4]{};
    int w = 0, h = 0, nc = 0, hmax = 1, vmax = 1, cols = 0, rows = 0, restart = 0, adobe = -1, scans = 0, good = 0; bool progressive = false, jfif = false;
    Plane c[4];
    int ss = 0, se = 63, ah = 0, al = 0; uint32_t run_left = 0; // of the scan
    uint64_t v = 0; int n = 0;                                  // bits, the next one on top. Zeros follow the last, and n goes below 0

    int next_marker() {
        if (marker) { const int m = marker; marker = 0; return m; }
        for (uint32_t b = in.u8();;) {
            while (b != 255) b = in.u8();
            while (b == 255) b = in.u8();
            if (b) return (int) b;
        }
    }
    void fill() {
        if (marker) return;
        if (in.left() >= 8) {
            uint64_t x; memcpy(&x, in.p, 8);
            const uint64_t y = ~x;
            if (!((y - 0x0101010101010101ull) & x & 0x8080808080808080ull)) { v |= __builtin_bswap64(x) >> n; in.p += (63 - n) >> 3; n |= 56; return; }
        }
        while (n <= 56 && in.left()) {
            uint32_t b = *in.p++;
            if (b == 255) {
                while (b == 255 && in.left()) b = *in.p++;
                if (b == 255) return;
                if (b) { marker = (int) b; return; }
                b = 255;
            }
            v |= (uint64_t) b << (56 - n); n += 8;
        }
    }
    void drop(int k) { v <<= k; n -= k; }
    bool bit() { if (n < 1) fill(); const bool b = v >> 63; drop(1); return b; }
    int number(int k) { if (!k) return 0; const int r = (int) (v >> (64 - k)); drop(k); return r; }
    int value(int k) { const int r = number(k); return k && r < 1 << (k - 1) ? r - (1 << k) + 1 : r; }
    int symbol(const Table & t) { // with at least 16 bits after it
        if (n < 32) fill();
        if (const int e = t.fast[v >> 55]) { drop(e >> 8); return e & 255; }
        for (int l = 10; l <= 16; ++l) { const int x = (int) (v >> (64 - l)); if (x <= t.top[l]) { drop(l); return t.val[x + t.off[l]]; } }
        drop(17); return 0;
    }

    void huffman_table(In & s) {
        const uint32_t id = s.u8(); const uint8_t * bits = s.take(16);
        if (id & 0xec) damaged();
        Table & t = (id & 16 ? ac : dc)[id & 3];
        size_t total = 0; for (int i = 0; i < 16; ++i) total += bits[i];
        if (total > 256) damaged();
        const uint8_t * val = s.take(total);
        t = {}; memcpy(t.val, val, total); t.any = true;
        int code = 0, at = 0;
        for (int l = 1; l <= 16; ++l, code <<= 1) {
            t.off[l] = at - code;
            for (int i = 0; i < bits[l - 1]; ++i, ++code, ++at) {
                if (!(id & 16) && val[at] > 15) damaged();
                if (code >= (1 << l) - 1) damaged(); // no code is all ones
                if (l <= 9) std::fill_n(t.fast + (code << (9 - l)), 1 << (9 - l), (uint16_t) (l << 8 | val[at]));
            }
            t.top[l] = bits[l - 1] ? code - 1 : -1;
        }
    }
    void frame(In s, bool prog) {
        if (nc) damaged();
        if (s.u8() != 8) unsupported();
        h = (int) s.be(2); w = (int) s.be(2);
        check(w, h);
        const int count = (int) s.u8();
        if (count != 1 && count != 3 && count != 4) unsupported();
        for (int i = 0; i < count; ++i) {
            c[i].id = s.u8(); const int hv = (int) s.u8(); c[i].h = hv >> 4; c[i].v = hv & 15; c[i].quant = (int) s.u8();
            if (c[i].h < 1 || c[i].h > 4 || c[i].v < 1 || c[i].v > 4 || c[i].quant > 3) damaged();
            hmax = std::max(hmax, c[i].h); vmax = std::max(vmax, c[i].v);
        }
        cols = (w + 8 * hmax - 1) / (8 * hmax); rows = (h + 8 * vmax - 1) / (8 * vmax);
        for (int i = 0; i < count; ++i) {
            Plane & p = c[i];
            if (hmax % p.h || vmax % p.v) unsupported();
            p.bw = cols * p.h; p.bh = rows * p.v;
            p.w = (w * p.h + hmax - 1) / hmax; p.rows = (h * p.v + vmax - 1) / vmax;
            p.nw = (p.w + 7) / 8; p.nh = (p.rows + 7) / 8;
            const size_t size = (size_t) p.bw * (size_t) p.bh * 64;
            if (prog) p.co.resize(size); else p.px.assign(size, 128);
            std::fill_n(p.known, 64, -1); std::fill_n(p.before, 10, -1);
        }
        nc = count; progressive = prog;
    }
    bool scan(In s) { // true if it was all of the picture
        if (!nc || ++scans > 64) damaged(); // each scan costs time for all of the picture, however short it is
        const int count = (int) s.u8();
        if (count < 1 || count > nc) damaged();
        Plane * p[4];
        for (int i = 0; i < count; ++i) {
            const uint32_t id = s.u8(), t = s.u8();
            p[i] = std::find_if(c, c + nc, [&](Plane & x) { return x.id == id && std::find(p, p + i, &x) == p + i; });
            if (p[i] == c + nc) damaged();
            Plane & x = *p[i];
            x.td = (int) t >> 4; x.ta = t & 15; x.pred = 0;
            if (!x.seen) { if (!have_quant[x.quant]) damaged(); memcpy(x.q, quant[x.quant], sizeof(x.q)); x.seen = true; }
        }
        ss = (int) s.u8(); se = (int) s.u8(); al = (int) s.u8(); ah = al >> 4; al &= 15;
        if (progressive) {
            if ((ss ? ss > se || se > 63 || count > 1 : se) || (ah && al != ah - 1) || al > 13) damaged();
            for (int i = 0; i < count; ++i) {
                for (int k = 0; k < 10; ++k) p[i]->before[k] = scans > 1 ? p[i]->known[k] : 0;
                for (int k = ss; k <= se; ++k) p[i]->known[k] = al;
            }
        }
        for (int i = 0; i < count; ++i) if ((!(progressive && (ss || ah)) && (p[i]->td > 3 || !dc[p[i]->td].any)) || (!(progressive && !ss) && (p[i]->ta > 3 || !ac[p[i]->ta].any))) damaged();
        const bool one = count == 1; bool dry = false; // dry: a marker came too early, and the MCUs up to the next restart stay as they are
        const int mw = one ? p[0]->nw : cols, mh = one ? p[0]->nh : rows;
        int left = restart, expect = 0;
        v = 0; n = 0; run_left = 0;
        for (int y = 0; y < mh; ++y) for (int x = 0; x < mw; ++x) {
            if (restart && left-- == 0) {
                if (!marker) marker = next_marker();
                for (;;) { // jpeg_resync_to_restart
                    const int d = marker < 0xd0 || marker > 0xd7 ? 1 : (marker - 0xd0 - expect) & 7;
                    if (d == 0 || (d > 2 && d < 6)) { marker = 0; dry = false; }
                    else if (d > 5 || marker < 0xc0) { marker = 0; marker = next_marker(); continue; }
                    break;
                }
                v = 0; n = 0; run_left = 0; expect = (expect + 1) & 7; left = restart - 1;
                for (int i = 0; i < count; ++i) p[i]->pred = 0;
            }
            if (dry) { if (!restart) return !progressive && count == nc; continue; }
            good = one ? y / p[0]->v : y;
            for (int i = 0; i < count; ++i)
                for (int j = 0; j < (one ? 1 : p[i]->v); ++j)
                    for (int k = 0; k < (one ? 1 : p[i]->h); ++k)
                        block(*p[i], one ? y : y * p[i]->v + j, one ? x : x * p[i]->h + k);
            if (n < 0) { if (!marker) damaged(); dry = true; v = 0; n = 0; }
        }
        v = 0; n = 0;
        return !progressive && count == nc;
    }
    void block(Plane & p, int y, int x) {
        const size_t at = (size_t) y * (size_t) p.bw + (size_t) x;
        if (!progressive) {
            alignas(16) int16_t b[64]{};
            p.pred += (uint32_t) value(symbol(dc[p.td]));
            b[0] = (int16_t) p.pred;
            const Table & t = ac[p.ta];
            for (int k = 1; k < 64; ++k) {
                const int s = symbol(t), size = s & 15;
                if (size) { k += s >> 4; b[zigzag[k]] = (int16_t) value(size); }
                else if (s == 0xf0) k += 15;
                else break;
            }
            idct(b, p.q, &p.px[(size_t) y * 64 * (size_t) p.bw + (size_t) x * 8], (size_t) p.bw * 8);
            return;
        }
        int16_t * b = &p.co[at * 64];
        if (!ss) {
            if (ah) { if (bit()) b[0] = (int16_t) (b[0] | 1 << al); }
            else { p.pred += (uint32_t) value(symbol(dc[p.td])); b[0] = (int16_t) (p.pred << al); }
            return;
        }
        const Table & t = ac[p.ta];
        const auto run_of = [&](int r) { run_left = (1u << r) + (uint32_t) number(r); };
        if (!ah) {
            if (run_left) { --run_left; return; }
            for (int k = ss; k <= se; ++k) {
                const int s = symbol(t), size = s & 15;
                if (size) { k += s >> 4; b[zigzag[k]] = (int16_t) (value(size) << al); }
                else if (s == 0xf0) k += 15;
                else { run_of(s >> 4); --run_left; break; }
            }
            return;
        }
        const int16_t plus = (int16_t) (1 << al), minus = (int16_t) -plus;
        const auto refine = [&](int16_t & x) { if (bit() && !(x & plus)) x = (int16_t) (x + (x >= 0 ? plus : minus)); };
        int k = ss;
        if (!run_left) for (; k <= se; ++k) {
            const int s = symbol(t); int r = s >> 4; int16_t add = 0;
            if (s & 15) add = bit() ? plus : minus;
            else if (r != 15) { run_of(r); break; }
            for (; k <= se; ++k) { int16_t & x = b[zigzag[k]]; if (x) refine(x); else if (--r < 0) break; }
            if (add) b[zigzag[k]] = add;
        }
        if (run_left) { for (; k <= se; ++k) if (int16_t & x = b[zigzag[k]]) refine(x); --run_left; }
    }

    // guesses at the low coefficients a progressive file never sent, from the means of 5x5 blocks around: decompress_smooth_data
    void smooth(const Plane & p, int by, int bx, const int * known, bool means_only, int16_t * b) const {
        static const int16_t full[10][25] = {
            {-2, -6, -8, -6, -2, -6, 6, 42, 6, -6, -8, 42, 152, 42, -8, -6, 6, 42, 6, -6, -2, -6, -8, -6, -2}, {-1, -1, 0, 1, 1, -3, 13, 0, -13, 3, -3, 38, 0, -38, 3, -3, 13, 0, -13, 3, -1, -1, 0, 1, 1},
            {-1, -3, -3, -3, -1, -1, 13, 38, 13, -1, 0, 0, 0, 0, 0, 1, -13, -38, -13, 1, 1, 3, 3, 3, 1}, {0, 0, 1, 0, 0, 0, 2, 7, 2, 0, 0, -5, -14, -5, 0, 0, 2, 7, 2, 0, 0, 0, 1, 0, 0},
            {-1, 0, 0, 0, 1, 0, 9, 0, -9, 0, 0, 0, 0, 0, 0, 0, -9, 0, 9, 0, 1, 0, 0, 0, -1}, {0, 0, 0, 0, 0, 0, 2, -5, 2, 0, 1, 7, -14, 7, 1, 0, 2, -5, 2, 0},
            {0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, 2, 0, -2, 0, 0, 1, 0, -1}, {0, 0, 0, 0, 0, 0, 1, -3, 1, 0, 0, 0, 0, 0, 0, 0, -1, 3, -1},
            {0, 0, 0, 0, 0, 0, 1, 0, -1, 0, 0, -3, 0, 3, 0, 0, 1, 0, -1}, {0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, -1, -2, -1}};
        static const int16_t some[6][25] = {{}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -7, 50, 0, -50, 7}, {0, 0, -7, 0, 0, 0, 0, 50, 0, 0, 0, 0, 0, 0, 0, 0, 0, -50, 0, 0, 0, 0, 7},
            {0, 0, -1, 0, 0, 0, 0, 13, 0, 0, 0, 0, -24, 0, 0, 0, 0, 13, 0, 0, 0, 0, -1}, {0, -1, 0, 1, 0, -1, 10, 0, -10, 1, 0, 0, 0, 0, 0, 1, -10, 0, 10, -1, 0, 1, 0, -1}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 13, -24, 13, -1}};
        const int row = by / p.v, real = row + 1 < rows ? p.v : (p.nh - 1) % p.v + 1, i = row * real + by % p.v, end = real * rows; // its own count of rows
        int y[5]; y[2] = by; y[1] = i > 0 ? by - 1 : by; y[0] = i > 1 ? by - 2 : y[1]; y[3] = i < end - 1 ? by + 1 : by; y[4] = i < end - 2 ? by + 2 : y[3];
        int mean[25];
        for (int j = 0; j < 25; ++j) mean[j] = p.co[((size_t) y[j / 5] * (size_t) p.bw + (size_t) std::clamp(bx + j % 5 - 2, 0, p.nw - 1)) * 64];
        for (int k = means_only ? 9 : 5; k >= (means_only ? 0 : 1); --k) {
            if (k && (!known[k] || b[zigzag[k]])) continue;
            int64_t sum = 0;
            for (int j = 0; j < 25; ++j) sum += (means_only ? full : some)[k][j] * mean[j];
            sum *= p.q[0];
            const int64_t q = p.q[zigzag[k]]; int g = (int) (((q << 7) + std::abs(sum)) / (q << 8));
            if (k && known[k] > 0 && g >= 1 << known[k]) g = (1 << known[k]) - 1;
            b[zigzag[k]] = (int16_t) (sum < 0 ? -g : g);
        }
    }
    void transform() {
        bool guess = false, can = true;
        for (int i = 0; i < nc; ++i) { can = can && c[i].seen && c[i].known[0] >= 0; for (int k = 0; k < 10; ++k) { guess = guess || (k && c[i].known[k]); can = can && c[i].q[zigzag[k]]; } }
        for (Plane * p = c; p < c + nc; ++p) {
            if (!p->seen) memset(p->q, 0, sizeof(p->q));
            if (scans == 1) std::fill_n(p->before, 10, -1);
            p->px.resize(p->co.size());
            for (int y = 0; y < p->nh; ++y) {
                const int * known = y / p->v > good ? p->before : p->known;
                const bool means_only = std::all_of(known + 1, known + 10, [](int k) { return k == -1; });
                for (int x = 0; x < p->nw; ++x) {
                    alignas(16) int16_t b[64]; memcpy(b, &p->co[((size_t) y * (size_t) p->bw + (size_t) x) * 64], sizeof(b));
                    if (guess && can) smooth(*p, y, x, known, means_only, b);
                    idct(b, p->q, &p->px[(size_t) y * 64 * (size_t) p->bw + (size_t) x * 8], (size_t) p->bw * 8);
                }
            }
            std::vector<int16_t>().swap(p->co);
        }
    }
    const uint8_t * line(const Plane & p, int y, uint8_t * o, uint16_t * s) const {
        const int he = hmax / p.h, ve = vmax / p.v, near = y / ve, far = std::clamp(near + (y & 1 ? 1 : -1), 0, p.rows - 1), n = p.w;
        const uint8_t * a = &p.px[(size_t) near * (size_t) p.bw * 8], * b = &p.px[(size_t) far * (size_t) p.bw * 8];
        if (he == 1 && ve == 1) return a;
        if (he == 2 && ve == 1 && n > 2) { for (int i = 0; i < n; ++i) s[i] = a[i]; widen(s, n, o, 1, 2, 2); }
        else if (he == 2 && ve == 2 && n > 2) { for (int i = 0; i < n; ++i) s[i] = (uint16_t) (3 * a[i] + b[i]); widen(s, n, o, 8, 7, 4); }
        else if (he == 1 && ve == 2) for (int i = 0; i < n; ++i) o[i] = (uint8_t) ((3 * a[i] + b[i] + 1 + (y & 1)) >> 2);
        else for (int i = 0; i < w; ++i) o[i] = a[i / he];
        return o;
    }
    Pixels finish() {
        if (progressive) transform();
        const bool rgb = nc == 1 || (nc == 3 ? !jfif && (adobe >= 0 ? adobe == 0 : c[0].id == 'R' && c[1].id == 'G' && c[2].id == 'B') : adobe <= 0);
        Pixels out{w, h, std::vector<uint8_t>((size_t) w * (size_t) h * 3), {}};
        std::vector<uint8_t> up[4]; std::vector<uint16_t> sums((size_t) w + 8);
        for (int i = 0; i < nc; ++i) up[i].resize((size_t) w + 8);
        for (int y = 0; y < h; ++y) {
            const uint8_t * s[4]; uint8_t * o = &out.rgb[(size_t) y * (size_t) w * 3];
            for (int i = 0; i < nc; ++i) s[i] = line(c[i], y, up[i].data(), &sums[1]);
            if (nc == 1) for (int x = 0; x < w; ++x) o[3 * x] = o[3 * x + 1] = o[3 * x + 2] = s[0][x];
            else if (rgb) for (int x = 0; x < w; ++x) for (int i = 0; i < 3; ++i) o[3 * x + i] = nc == 4 ? (uint8_t) ~s[i][x] : s[i][x];
            else for (int x = 0; x < w; ++x) {
                const int l = s[0][x], b = s[1][x] - 128, r = s[2][x] - 128;
                o[3 * x] = clip(l + ((91881 * r + 32768) >> 16));
                o[3 * x + 1] = clip(l + ((-22554 * b - 46802 * r + 32768) >> 16));
                o[3 * x + 2] = clip(l + ((116130 * b + 32768) >> 16));
            }
            if (nc == 4) for (int x = 0; x < w * 3; ++x) { const int k = s[3][x / 3], t = o[x] * k + 128; o[x] = clip(k - ((t + (t >> 8)) >> 8)); }
        }
        return out;
    }
};

// WebP, lossy: a VP8 key frame, as libwebp decodes it

const uint8_t coef_probs[4][8][3][11] = {
128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 253, 136,
254, 255, 228, 219, 128, 128, 128, 128, 128, 189, 129, 242, 255, 227, 213, 255, 219, 128, 128, 128, 106, 126, 227, 252, 214, 209, 255, 255, 128, 128, 128, 1, 98, 248, 255, 236,
226, 255, 255, 128, 128, 128, 181, 133, 238, 254, 221, 234, 255, 154, 128, 128, 128, 78, 134, 202, 247, 198, 180, 255, 219, 128, 128, 128, 1, 185, 249, 255, 243, 255, 128, 128,
128, 128, 128, 184, 150, 247, 255, 236, 224, 128, 128, 128, 128, 128, 77, 110, 216, 255, 236, 230, 128, 128, 128, 128, 128, 1, 101, 251, 255, 241, 255, 128, 128, 128, 128, 128,
170, 139, 241, 252, 236, 209, 255, 255, 128, 128, 128, 37, 116, 196, 243, 228, 255, 255, 255, 128, 128, 128, 1, 204, 254, 255, 245, 255, 128, 128, 128, 128, 128, 207, 160, 250,
255, 238, 128, 128, 128, 128, 128, 128, 102, 103, 231, 255, 211, 171, 128, 128, 128, 128, 128, 1, 152, 252, 255, 240, 255, 128, 128, 128, 128, 128, 177, 135, 243, 255, 234,
225, 128, 128, 128, 128, 128, 80, 129, 211, 255, 194, 224, 128, 128, 128, 128, 128, 1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 246, 1, 255, 128, 128, 128, 128, 128,
128, 128, 128, 255, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 198, 35, 237, 223, 193, 187, 162, 160, 145, 155, 62, 131, 45, 198, 221, 172, 176, 220, 157, 252, 221, 1,
68, 47, 146, 208, 149, 167, 221, 162, 255, 223, 128, 1, 149, 241, 255, 221, 224, 255, 255, 128, 128, 128, 184, 141, 234, 253, 222, 220, 255, 199, 128, 128, 128, 81, 99, 181,
242, 176, 190, 249, 202, 255, 255, 128, 1, 129, 232, 253, 214, 197, 242, 196, 255, 255, 128, 99, 121, 210, 250, 201, 198, 255, 202, 128, 128, 128, 23, 91, 163, 242, 170, 187,
247, 210, 255, 255, 128, 1, 200, 246, 255, 234, 255, 128, 128, 128, 128, 128, 109, 178, 241, 255, 231, 245, 255, 255, 128, 128, 128, 44, 130, 201, 253, 205, 192, 255, 255, 128,
128, 128, 1, 132, 239, 251, 219, 209, 255, 165, 128, 128, 128, 94, 136, 225, 251, 218, 190, 255, 255, 128, 128, 128, 22, 100, 174, 245, 186, 161, 255, 199, 128, 128, 128, 1,
182, 249, 255, 232, 235, 128, 128, 128, 128, 128, 124, 143, 241, 255, 227, 234, 128, 128, 128, 128, 128, 35, 77, 181, 251, 193, 211, 255, 205, 128, 128, 128, 1, 157, 247, 255,
236, 231, 255, 255, 128, 128, 128, 121, 141, 235, 255, 225, 227, 255, 255, 128, 128, 128, 45, 99, 188, 251, 195, 217, 255, 224, 128, 128, 128, 1, 1, 251, 255, 213, 255, 128,
128, 128, 128, 128, 203, 1, 248, 255, 255, 128, 128, 128, 128, 128, 128, 137, 1, 177, 255, 224, 255, 128, 128, 128, 128, 128, 253, 9, 248, 251, 207, 208, 255, 192, 128, 128,
128, 175, 13, 224, 243, 193, 185, 249, 198, 255, 255, 128, 73, 17, 171, 221, 161, 179, 236, 167, 255, 234, 128, 1, 95, 247, 253, 212, 183, 255, 255, 128, 128, 128, 239, 90,
244, 250, 211, 209, 255, 255, 128, 128, 128, 155, 77, 195, 248, 188, 195, 255, 255, 128, 128, 128, 1, 24, 239, 251, 218, 219, 255, 205, 128, 128, 128, 201, 51, 219, 255, 196,
186, 128, 128, 128, 128, 128, 69, 46, 190, 239, 201, 218, 255, 228, 128, 128, 128, 1, 191, 251, 255, 255, 128, 128, 128, 128, 128, 128, 223, 165, 249, 255, 213, 255, 128, 128,
128, 128, 128, 141, 124, 248, 255, 255, 128, 128, 128, 128, 128, 128, 1, 16, 248, 255, 255, 128, 128, 128, 128, 128, 128, 190, 36, 230, 255, 236, 255, 128, 128, 128, 128, 128,
149, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 1, 226, 255, 128, 128, 128, 128, 128, 128, 128, 128, 247, 192, 255, 128, 128, 128, 128, 128, 128, 128, 128, 240, 128, 255,
128, 128, 128, 128, 128, 128, 128, 128, 1, 134, 252, 255, 255, 128, 128, 128, 128, 128, 128, 213, 62, 250, 255, 255, 128, 128, 128, 128, 128, 128, 55, 93, 255, 128, 128, 128,
128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128,
128, 128, 128, 202, 24, 213, 235, 186, 191, 220, 160, 240, 175, 255, 126, 38, 182, 232, 169, 184, 228, 174, 255, 187, 128, 61, 46, 138, 219, 151, 178, 240, 170, 255, 216, 128,
1, 112, 230, 250, 199, 191, 247, 159, 255, 255, 128, 166, 109, 228, 252, 211, 215, 255, 174, 128, 128, 128, 39, 77, 162, 232, 172, 180, 245, 178, 255, 255, 128, 1, 52, 220,
246, 198, 199, 249, 220, 255, 255, 128, 124, 74, 191, 243, 183, 193, 250, 221, 255, 255, 128, 24, 71, 130, 219, 154, 170, 243, 182, 255, 255, 128, 1, 182, 225, 249, 219, 240,
255, 224, 128, 128, 128, 149, 150, 226, 252, 216, 205, 255, 171, 128, 128, 128, 28, 108, 170, 242, 183, 194, 254, 223, 255, 255, 128, 1, 81, 230, 252, 204, 203, 255, 192, 128,
128, 128, 123, 102, 209, 247, 188, 196, 255, 233, 128, 128, 128, 20, 95, 153, 243, 164, 173, 255, 203, 128, 128, 128, 1, 222, 248, 255, 216, 213, 128, 128, 128, 128, 128, 168,
175, 246, 252, 235, 205, 255, 255, 128, 128, 128, 47, 116, 215, 255, 211, 212, 255, 255, 128, 128, 128, 1, 121, 236, 253, 212, 214, 255, 255, 128, 128, 128, 141, 84, 213, 252,
201, 202, 255, 219, 128, 128, 128, 42, 80, 160, 240, 162, 185, 255, 205, 128, 128, 128, 1, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128, 244, 1, 255, 128, 128, 128, 128, 128,
128, 128, 128, 238, 1, 255, 128, 128, 128, 128, 128, 128, 128, 128
};
const struct { uint16_t place; uint8_t odds; } coef_update[158] = { // where in coef_probs a new value is likely enough to be coded with other odds than 255
{33, 176}, {34, 246}, {44, 223}, {45, 241}, {46, 252}, {55, 249}, {56, 253}, {57, 253}, {67, 244}, {68, 252}, {77, 234}, {78, 254}, {79, 254}, {88, 253}, {100, 246}, {101,
254}, {110, 239}, {111, 253}, {112, 254}, {121, 254}, {123, 254}, {133, 248}, {134, 254}, {143, 251}, {145, 254}, {166, 253}, {167, 254}, {176, 251}, {177, 254}, {178, 254},
{187, 254}, {189, 254}, {199, 254}, {200, 253}, {202, 254}, {209, 250}, {211, 254}, {213, 254}, {220, 254}, {264, 217}, {275, 225}, {276, 252}, {277, 241}, {278, 253}, {281,
254}, {286, 234}, {287, 250}, {288, 241}, {289, 250}, {290, 253}, {292, 253}, {293, 254}, {298, 254}, {308, 223}, {309, 254}, {310, 254}, {319, 238}, {320, 253}, {321, 254},
{322, 254}, {331, 248}, {332, 254}, {341, 249}, {342, 254}, {364, 253}, {374, 247}, {375, 254}, {397, 253}, {398, 254}, {407, 252}, {430, 254}, {431, 254}, {440, 253}, {463,
254}, {464, 253}, {473, 250}, {484, 254}, {528, 186}, {529, 251}, {530, 250}, {539, 234}, {540, 251}, {541, 244}, {542, 254}, {550, 251}, {551, 251}, {552, 243}, {553, 253},
{554, 254}, {556, 254}, {562, 253}, {563, 254}, {572, 236}, {573, 253}, {574, 254}, {583, 251}, {584, 253}, {585, 253}, {586, 254}, {587, 254}, {595, 254}, {596, 254}, {605,
254}, {606, 254}, {607, 254}, {628, 254}, {638, 254}, {639, 254}, {649, 254}, {671, 254}, {792, 248}, {803, 250}, {804, 254}, {805, 252}, {806, 254}, {814, 248}, {815, 254},
{816, 249}, {817, 253}, {826, 253}, {827, 253}, {836, 246}, {837, 253}, {838, 253}, {847, 252}, {848, 254}, {849, 251}, {850, 254}, {851, 254}, {859, 254}, {860, 252}, {869,
248}, {870, 254}, {871, 253}, {880, 253}, {882, 254}, {883, 254}, {892, 251}, {893, 254}, {902, 245}, {903, 251}, {904, 254}, {913, 253}, {914, 253}, {915, 254}, {925, 251},
{926, 253}, {935, 252}, {936, 253}, {937, 254}, {947, 254}, {958, 252}, {968, 249}, {970, 254}, {981, 254}, {992, 253}, {1001, 250}, {1034, 254}
};
const uint8_t sub_probs[10][10][9] = {
231, 120, 48, 89, 115, 113, 120, 152, 112, 152, 179, 64, 126, 170, 118, 46, 70, 95, 175, 69, 143, 80, 85, 82, 72, 155, 103, 56, 58, 10, 171, 218, 189, 17, 13, 152, 114, 26, 17,
163, 44, 195, 21, 10, 173, 121, 24, 80, 195, 26, 62, 44, 64, 85, 144, 71, 10, 38, 171, 213, 144, 34, 26, 170, 46, 55, 19, 136, 160, 33, 206, 71, 63, 20, 8, 114, 114, 208, 12,
9, 226, 81, 40, 11, 96, 182, 84, 29, 16, 36, 134, 183, 89, 137, 98, 101, 106, 165, 148, 72, 187, 100, 130, 157, 111, 32, 75, 80, 66, 102, 167, 99, 74, 62, 40, 234, 128, 41, 53,
9, 178, 241, 141, 26, 8, 107, 74, 43, 26, 146, 73, 166, 49, 23, 157, 65, 38, 105, 160, 51, 52, 31, 115, 128, 104, 79, 12, 27, 217, 255, 87, 17, 7, 87, 68, 71, 44, 114, 51, 15,
186, 23, 47, 41, 14, 110, 182, 183, 21, 17, 194, 66, 45, 25, 102, 197, 189, 23, 18, 22, 88, 88, 147, 150, 42, 46, 45, 196, 205, 43, 97, 183, 117, 85, 38, 35, 179, 61, 39, 53,
200, 87, 26, 21, 43, 232, 171, 56, 34, 51, 104, 114, 102, 29, 93, 77, 39, 28, 85, 171, 58, 165, 90, 98, 64, 34, 22, 116, 206, 23, 34, 43, 166, 73, 107, 54, 32, 26, 51, 1, 81,
43, 31, 68, 25, 106, 22, 64, 171, 36, 225, 114, 34, 19, 21, 102, 132, 188, 16, 76, 124, 62, 18, 78, 95, 85, 57, 50, 48, 51, 193, 101, 35, 159, 215, 111, 89, 46, 111, 60, 148,
31, 172, 219, 228, 21, 18, 111, 112, 113, 77, 85, 179, 255, 38, 120, 114, 40, 42, 1, 196, 245, 209, 10, 25, 109, 88, 43, 29, 140, 166, 213, 37, 43, 154, 61, 63, 30, 155, 67,
45, 68, 1, 209, 100, 80, 8, 43, 154, 1, 51, 26, 71, 142, 78, 78, 16, 255, 128, 34, 197, 171, 41, 40, 5, 102, 211, 183, 4, 1, 221, 51, 50, 17, 168, 209, 192, 23, 25, 82, 138,
31, 36, 171, 27, 166, 38, 44, 229, 67, 87, 58, 169, 82, 115, 26, 59, 179, 63, 59, 90, 180, 59, 166, 93, 73, 154, 40, 40, 21, 116, 143, 209, 34, 39, 175, 47, 15, 16, 183, 34,
223, 49, 45, 183, 46, 17, 33, 183, 6, 98, 15, 32, 183, 57, 46, 22, 24, 128, 1, 54, 17, 37, 65, 32, 73, 115, 28, 128, 23, 128, 205, 40, 3, 9, 115, 51, 192, 18, 6, 223, 87, 37,
9, 115, 59, 77, 64, 21, 47, 104, 55, 44, 218, 9, 54, 53, 130, 226, 64, 90, 70, 205, 40, 41, 23, 26, 57, 54, 57, 112, 184, 5, 41, 38, 166, 213, 30, 34, 26, 133, 152, 116, 10,
32, 134, 39, 19, 53, 221, 26, 114, 32, 73, 255, 31, 9, 65, 234, 2, 15, 1, 118, 73, 75, 32, 12, 51, 192, 255, 160, 43, 51, 88, 31, 35, 67, 102, 85, 55, 186, 85, 56, 21, 23, 111,
59, 205, 45, 37, 192, 55, 38, 70, 124, 73, 102, 1, 34, 98, 125, 98, 42, 88, 104, 85, 117, 175, 82, 95, 84, 53, 89, 128, 100, 113, 101, 45, 75, 79, 123, 47, 51, 128, 81, 171, 1,
57, 17, 5, 71, 102, 57, 53, 41, 49, 38, 33, 13, 121, 57, 73, 26, 1, 85, 41, 10, 67, 138, 77, 110, 90, 47, 114, 115, 21, 2, 10, 102, 255, 166, 23, 6, 101, 29, 16, 10, 85, 128,
101, 196, 26, 57, 18, 10, 102, 102, 213, 34, 20, 43, 117, 20, 15, 36, 163, 128, 68, 1, 26, 102, 61, 71, 37, 34, 53, 31, 243, 192, 69, 60, 71, 38, 73, 119, 28, 222, 37, 68, 45,
128, 34, 1, 47, 11, 245, 171, 62, 17, 19, 70, 146, 85, 55, 62, 70, 37, 43, 37, 154, 100, 163, 85, 160, 1, 63, 9, 92, 136, 28, 64, 32, 201, 85, 75, 15, 9, 9, 64, 255, 184, 119,
16, 86, 6, 28, 5, 64, 255, 25, 248, 1, 56, 8, 17, 132, 137, 255, 55, 116, 128, 58, 15, 20, 82, 135, 57, 26, 121, 40, 164, 50, 31, 137, 154, 133, 25, 35, 218, 51, 103, 44, 131,
131, 123, 31, 6, 158, 86, 40, 64, 135, 148, 224, 45, 183, 128, 22, 26, 17, 131, 240, 154, 14, 1, 209, 45, 16, 21, 91, 64, 222, 7, 1, 197, 56, 21, 39, 155, 60, 138, 23, 102,
213, 83, 12, 13, 54, 192, 255, 68, 47, 28, 85, 26, 85, 85, 128, 128, 32, 146, 171, 18, 11, 7, 63, 144, 171, 4, 4, 246, 35, 27, 10, 146, 174, 171, 12, 26, 128, 190, 80, 35, 99,
180, 80, 126, 54, 45, 85, 126, 47, 87, 176, 51, 41, 20, 32, 101, 75, 128, 139, 118, 146, 116, 128, 85, 56, 41, 15, 176, 236, 85, 37, 9, 62, 71, 30, 17, 119, 118, 255, 17, 18,
138, 101, 38, 60, 138, 55, 70, 43, 26, 142, 146, 36, 19, 30, 171, 255, 97, 27, 20, 138, 45, 61, 62, 219, 1, 81, 188, 64, 32, 41, 20, 117, 151, 142, 20, 21, 163, 112, 19, 12,
61, 195, 128, 48, 4, 24
};

struct Range { // the arithmetic decoder. `over`: bits past the end were used
    const uint8_t * p, * e; uint64_t v = 0; uint32_t range = 254; int n = -8; bool over = false;
    void load() {
        if (e - p >= 8) { uint64_t x; memcpy(&x, p, 8); v = v << 56 | __builtin_bswap64(x) >> 8; p += 7; n += 56; }
        else if (p < e) { v = v << 8 | *p++; n += 8; }
        else if (!over) { v <<= 8; n += 8; over = true; }
        else n = 0;
    }
    bool bit(uint32_t prob) {
        if (n < 0) load();
        const uint32_t split = range * prob >> 8; const bool b = (uint32_t) (v >> n) > split; uint32_t r;
        if (b) { r = range - split; v -= (uint64_t) (split + 1) << n; } else r = split + 1;
        const int s = __builtin_clz(r) - 24;
        n -= s; range = (r << s) - 1;
        return b;
    }
    int sign(int x) { // x or -x at even odds, as libwebp does it: a stream no encoder writes tells it from bit(128)
        if (n < 0) load();
        const uint32_t split = range >> 1; const int m = (int) (split - (uint32_t) (v >> n)) >> 31;
        --n; range = (range + (uint32_t) m) | 1; v -= (uint64_t) ((split + 1) & (uint32_t) m) << (n + 1);
        return (x ^ m) - m;
    }
    bool flag() { return bit(128); }
    int number(int k) { int r = 0; while (k--) r = r << 1 | flag(); return r; }
    int number_signed(int k) { const int r = number(k); return flag() ? -r : r; }
    int maybe(int k) { return flag() ? number_signed(k) : 0; }
};

// the coefficients of a block from place i on; returns the place after the last one that is not 0
int coefficients(Range & r, const uint8_t (*prob)[3][11], int ctx, const int * dq, int i, int16_t * out) {
    static const uint8_t band[17] = {0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 0}, order[16] = {0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15};
    static const uint8_t big[4][12] = {{173, 148, 140}, {176, 155, 140, 135}, {180, 157, 141, 134, 130}, {254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129}};
    const uint8_t * p = prob[band[i]][ctx];
    for (; i < 16; ++i) {
        if (!r.bit(p[0])) return i;
        while (!r.bit(p[1])) { if (++i == 16) return 16; p = prob[band[i]][0]; }
        int v = 1;
        if (r.bit(p[2])) {
            if (!r.bit(p[3])) v = !r.bit(p[4]) ? 2 : 3 + r.bit(p[5]);
            else if (!r.bit(p[6])) { if (!r.bit(p[7])) v = 5 + r.bit(159); else { v = 7 + 2 * r.bit(165); v += r.bit(145); } }
            else {
                const int hi = r.bit(p[8]), cat = 2 * hi + r.bit(p[9 + hi]);
                v = 0;
                for (const uint8_t * b = big[cat]; *b; ++b) v = 2 * v + r.bit(*b);
                v += 3 + (8 << cat);
            }
        }
        p = prob[band[i + 1]][v > 1 ? 2 : 1];
        out[order[i]] = (int16_t) (r.sign(v) * dq[i > 0]);
    }
    return 16;
}

void add_dct(const int16_t * c, uint8_t * o, size_t stride) {
    __m128i r[4];
    for (int i = 0; i < 4; ++i) r[i] = _mm_loadl_epi64((const __m128i *) (c + i * 4));
    for (int pass = 0; pass < 2; ++pass) {
        const auto m1 = [](__m128i x) { return _mm_add_epi16(x, _mm_mulhi_epi16(x, _mm_set1_epi16(20091))); };
        const auto m2 = [](__m128i x) { return _mm_add_epi16(x, _mm_mulhi_epi16(x, _mm_set1_epi16(35468 - 65536))); };
        if (pass) r[0] = _mm_add_epi16(r[0], _mm_set1_epi16(4));
        const __m128i a = _mm_add_epi16(r[0], r[2]), b = _mm_sub_epi16(r[0], r[2]), d = _mm_sub_epi16(m2(r[1]), m1(r[3])), e = _mm_add_epi16(m1(r[1]), m2(r[3]));
        const __m128i x = _mm_unpacklo_epi16(_mm_add_epi16(a, e), _mm_add_epi16(b, d)), y = _mm_unpacklo_epi16(_mm_sub_epi16(b, d), _mm_sub_epi16(a, e));
        r[0] = _mm_unpacklo_epi32(x, y); r[1] = _mm_unpackhi_epi64(r[0], r[0]); r[2] = _mm_unpackhi_epi32(x, y); r[3] = _mm_unpackhi_epi64(r[2], r[2]);
    }
    for (int i = 0; i < 4; ++i, o += stride) {
        int d; memcpy(&d, o, 4);
        const __m128i s = _mm_add_epi16(_mm_srai_epi16(r[i], 3), _mm_cvtepu8_epi16(_mm_cvtsi32_si128(d)));
        d = _mm_cvtsi128_si32(_mm_packus_epi16(s, s)); memcpy(o, &d, 4);
    }
}

// n x n pixels from those beside them: 0 their mean, 1 left + top - top left, 2 the row above, 3 the column to the left
void predict(uint8_t * o, size_t stride, int n, int mode, bool left, bool top) {
    const uint8_t * t = o - stride; const int shift = n == 16 ? 4 : n == 8 ? 3 : 2;
    if (mode == 1) { for (int y = 0; y < n; ++y, o += stride) for (int x = 0, d = o[-1] - t[-1]; x < n; ++x) o[x] = clip(t[x] + d); return; }
    int sum = 0;
    if (mode == 0) {
        for (int i = 0; i < n; ++i) sum += (top ? t[i] : 0) + (left ? o[(size_t) i * stride - 1] : 0);
        sum = !left && !top ? 128 : left && top ? (sum + n) >> (shift + 1) : (sum + n / 2) >> shift;
    }
    for (int y = 0; y < n; ++y, o += stride) { if (mode == 2) memcpy(o, t, (size_t) n); else memset(o, mode == 3 ? o[-1] : sum, (size_t) n); }
}

void predict4(uint8_t * o, size_t stride, int mode, const uint8_t * right) {
    if (mode < 2) { predict(o, stride, 4, mode, true, true); return; }
    const uint8_t * t = o - stride;
    // e: the edge from the bottom of the left side to the end of the top one. m[i] is the mean of the 3 around place i, m[16 + i] that of i and i + 1
    static const uint8_t pick[8][16] = {
        {7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10, 7, 8, 9, 10}, {5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2}, {6, 7, 8, 9, 5, 6, 7, 8, 4, 5, 6, 7, 3, 4, 5, 6}, {22, 23, 24, 25, 6, 7, 8, 9, 5, 22, 23, 24, 4, 6, 7, 8},
        {8, 9, 10, 11, 9, 10, 11, 12, 10, 11, 12, 13, 11, 12, 13, 14}, {23, 24, 25, 26, 8, 9, 10, 11, 24, 25, 26, 12, 9, 10, 11, 13}, {21, 6, 7, 8, 20, 5, 21, 6, 19, 4, 20, 5, 18, 3, 19, 4}, {20, 4, 19, 3, 19, 3, 18, 2, 18, 2, 1, 1, 1, 1, 1, 1}};
    uint8_t e[16], m[32]{};
    for (int i = 0; i < 4; ++i) { e[5 - i] = o[(size_t) i * stride - 1]; e[7 + i] = t[i]; e[11 + i] = right[i]; }
    e[0] = e[1] = e[2]; e[6] = t[-1]; e[15] = e[14];
    for (int i = 1; i < 15; ++i) { m[i] = (uint8_t) ((e[i - 1] + 2 * e[i] + e[i + 1] + 2) >> 2); m[16 + i] = (uint8_t) ((e[i] + e[i + 1] + 1) >> 1); }
    for (int i = 0; i < 16; ++i) o[(size_t) (i / 4) * stride + (size_t) (i % 4)] = m[pick[mode - 2][i]];
}

// the loop filter at n places along an edge; `s` steps across it
void deblock(uint8_t * p, ptrdiff_t s, ptrdiff_t along, int n, int limit, int inner, int hev, bool macroblock, bool simple) {
    for (; n--; p += along) {
        const int p1 = p[-2 * s], p0 = p[-s], q0 = p[0], q1 = p[s];
        if (4 * std::abs(p0 - q0) + std::abs(p1 - q1) > limit) continue;
        const auto c = [](int v) { return std::clamp(v, -128, 127); };
        bool sharp = true;
        if (!simple) {
            const int p3 = p[-4 * s], p2 = p[-3 * s], q2 = p[2 * s], q3 = p[3 * s];
            if (std::abs(p3 - p2) > inner || std::abs(p2 - p1) > inner || std::abs(p1 - p0) > inner || std::abs(q3 - q2) > inner || std::abs(q2 - q1) > inner || std::abs(q1 - q0) > inner) continue;
            sharp = std::abs(p1 - p0) > hev || std::abs(q1 - q0) > hev;
            if (!sharp && macroblock) {
                const int a = c(3 * (q0 - p0) + c(p1 - q1)), a1 = (27 * a + 63) >> 7, a2 = (18 * a + 63) >> 7, a3 = (9 * a + 63) >> 7;
                p[-3 * s] = clip(p2 + a3); p[-2 * s] = clip(p1 + a2); p[-s] = clip(p0 + a1); p[0] = clip(q0 - a1); p[s] = clip(q1 - a2); p[2 * s] = clip(q2 - a3);
                continue;
            }
        }
        const int a = 3 * (q0 - p0) + (sharp ? c(p1 - q1) : 0), a1 = std::clamp((a + 4) >> 3, -16, 15), a2 = std::clamp((a + 3) >> 3, -16, 15);
        p[-s] = clip(p0 + a2); p[0] = clip(q0 - a1);
        if (!sharp) { const int a3 = (a1 + 1) >> 1; p[-2 * s] = clip(p1 + a3); p[s] = clip(q1 - a3); }
    }
}

Pixels vp8(In in) {
    static const uint8_t dc_step[128] = {4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 20, 21, 21, 22, 22, 23, 23, 24, 25, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 46, 47, 48, 49, 50, 51, 52,
        53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 91, 93, 95, 96, 98, 100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 122, 124, 126, 128, 130, 132, 134, 136, 138, 140, 143, 145, 148, 151, 154, 157};
    static const uint16_t ac_step[128] = {4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 60, 62, 64,
        66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98, 100, 102, 104, 106, 108, 110, 112, 114, 116, 119, 122, 125, 128, 131, 134, 137, 140, 143, 146, 149, 152, 155, 158, 161, 164, 167, 170, 173, 177, 181, 185, 189, 193, 197, 201, 205, 209, 213, 217, 221, 225, 229, 234, 239, 245, 249, 254, 259, 264, 269, 274, 279, 284};
    const uint32_t start = in.le(3);
    if (in.be(3) != 0x9d012a || (start & 1) || (start >> 1 & 7) > 3 || !(start & 16)) damaged();
    const int w = (int) in.le(2) & 0x3fff, h = (int) in.le(2) & 0x3fff;
    check(w, h);
    const In first = in.part(start >> 5);
    Range r{first.p, first.e};
    r.number(2);
    struct { int q = 0, level = 0; } seg[4]; uint8_t seg_prob[3] = {255, 255, 255}; bool absolute = true, map = false;
    const bool segments = r.flag();
    if (segments) {
        map = r.flag();
        if (r.flag()) { absolute = r.flag(); for (auto & s : seg) s.q = r.maybe(7); for (auto & s : seg) s.level = r.maybe(6); }
        if (map) for (uint8_t & p : seg_prob) if (r.flag()) p = (uint8_t) r.number(8);
    }
    const bool simple = r.flag(); const int level = r.number(6), sharpness = r.number(3); int intra = 0, small = 0;
    if (r.flag() && r.flag()) { int d[8]{}; for (int & x : d) x = r.maybe(6); intra = d[0]; small = d[4]; }
    const size_t parts = (size_t) 1 << r.number(2);
    In sizes = in.part(3 * (parts - 1));
    if (!in.left()) damaged();
    std::vector<Range> token;
    for (size_t i = 0; i < parts; ++i) { const In t = in.part(i + 1 < parts ? std::min<size_t>(sizes.le(3), in.left()) : in.left()); token.push_back({t.p, t.e}); }
    const int base = r.number(7); int delta[5]; for (int & d : delta) d = r.maybe(4);
    struct Quant { int y[2], y2[2], uv[2]; struct { int level, inner, hev; } filter[2]; } quant[4];
    for (int i = 0; i < 4; ++i) {
        const int q = segments ? seg[i].q + (absolute ? 0 : base) : base;
        const auto at = [&](int d, int top = 127) { return std::clamp(q + d, 0, top); };
        quant[i] = {{dc_step[at(delta[0])], ac_step[at(0)]}, {dc_step[at(delta[1])] * 2, std::max(ac_step[at(delta[2])] * 155 / 100, 8)}, {dc_step[at(delta[3], 117)], ac_step[at(delta[4])]}, {}};
        for (int s = 0; s < 2; ++s) {
            auto & f = quant[i].filter[s];
            f.level = std::clamp((segments ? seg[i].level + (absolute ? 0 : level) : level) + intra + (s ? small : 0), 0, 63);
            f.inner = f.level;
            if (sharpness) f.inner = std::min(f.inner >> (sharpness > 4 ? 2 : 1), 9 - sharpness);
            f.inner = std::max(f.inner, 1); f.hev = f.level >= 40 ? 2 : f.level >= 15 ? 1 : 0;
        }
    }
    r.flag();
    uint8_t prob[4][8][3][11];
    for (int i = 0, k = 0; i < 1056; ++i) {
        const uint8_t odds = k < 158 && coef_update[k].place == i ? coef_update[k++].odds : 255;
        (&prob[0][0][0][0])[i] = r.bit(odds) ? (uint8_t) r.number(8) : (&coef_probs[0][0][0][0])[i];
    }
    const bool skips = r.flag(); const uint32_t skip_prob = skips ? (uint32_t) r.number(8) : 0;

    const int mw = (w + 15) / 16, mh = (h + 15) / 16;
    // planes with the edges the first predictions use: 127 above, 129 to the left
    const size_t stride[3] = {(size_t) mw * 16 + 32, (size_t) mw * 8 + 32, (size_t) mw * 8 + 32};
    std::vector<uint8_t> px[3]; uint8_t * plane[3];
    for (int i = 0; i < 3; ++i) {
        const size_t s = stride[i], n = (size_t) mh * (i ? 8 : 16);
        px[i].assign(s * (n + 1), 127); plane[i] = &px[i][s + 16];
        for (size_t y = 0; y < n; ++y) plane[i][y * s - 1] = 129;
    }
    struct Above { uint8_t mode[4]{}, some[9]{}; }; // of the row before: its lowest modes, and which blocks had coefficients (y, u, v, means)
    std::vector<Above> above((size_t) mw);
    struct Block { uint8_t seg, small, inner; }; std::vector<Block> blocks((size_t) mw * (size_t) mh);
    for (int my = 0; my < mh; ++my) {
        Range & t = token[(size_t) my & (parts - 1)];
        Above beside;
        for (int mx = 0; mx < mw; ++mx) {
            Above & up = above[(size_t) mx]; Block & mb = blocks[(size_t) my * (size_t) mw + (size_t) mx];
            mb.seg = !map ? 0 : r.bit(seg_prob[0]) ? (uint8_t) (2 + r.bit(seg_prob[2])) : r.bit(seg_prob[1]);
            const bool skip = skips && r.bit(skip_prob);
            mb.small = !r.bit(145);
            uint8_t mode[16];
            if (!mb.small) {
                mode[0] = r.bit(156) ? (r.bit(128) ? 1 : 3) : (r.bit(163) ? 2 : 0);
                memset(up.mode, mode[0], 4); memset(beside.mode, mode[0], 4);
            } else for (int i = 0; i < 16; ++i) {
                static const int8_t tree[18] = {0, 1, -1, 2, -2, 3, 4, 6, -3, 5, -4, -5, -6, 7, -7, 8, -8, -9};
                const uint8_t * p = sub_probs[up.mode[i & 3]][beside.mode[i >> 2]];
                int m = tree[r.bit(p[0])];
                while (m > 0) m = tree[2 * m + r.bit(p[m])];
                mode[i] = up.mode[i & 3] = beside.mode[i >> 2] = (uint8_t) -m;
            }
            const int chroma = !r.bit(142) ? 0 : !r.bit(114) ? 2 : r.bit(183) ? 1 : 3;
            const Quant & q = quant[mb.seg];
            alignas(16) int16_t c[25][16]{}; bool some[24]{};
            mb.inner = mb.small;
            if (!skip) {
                if (!mb.small) {
                    int16_t * m = c[24];
                    up.some[8] = beside.some[8] = coefficients(t, prob[1], up.some[8] + beside.some[8], q.y2, 0, m) > 0;
                    int x[16];
                    for (int i = 0; i < 4; ++i) { const int a = m[i] + m[12 + i], b = m[4 + i] + m[8 + i], d = m[4 + i] - m[8 + i], e = m[i] - m[12 + i]; x[i] = a + b; x[8 + i] = a - b; x[4 + i] = e + d; x[12 + i] = e - d; }
                    for (int i = 0; i < 16; i += 4) { const int a = x[i] + 3 + x[i + 3], b = x[i + 1] + x[i + 2], d = x[i + 1] - x[i + 2], e = x[i] + 3 - x[i + 3]; c[i][0] = (int16_t) ((a + b) >> 3); c[i + 1][0] = (int16_t) ((e + d) >> 3); c[i + 2][0] = (int16_t) ((a - b) >> 3); c[i + 3][0] = (int16_t) ((e - d) >> 3); }
                }
                for (int i = 0; i < 24; ++i) {
                    const int side = i < 16 ? 4 : 2, off = i < 16 ? 0 : i < 20 ? 4 : 6, k = i < 16 ? i : (i - 16) & 3, from = i < 16 && !mb.small;
                    uint8_t & a = up.some[off + k % side], & b = beside.some[off + k / side];
                    const int end = coefficients(t, prob[i >= 16 ? 2 : from ? 0 : 3], a + b, i < 16 ? q.y : q.uv, from, c[i]);
                    a = b = end > from;
                    some[i] = end > 1 || c[i][0];
                    mb.inner |= some[i];
                }
            } else { memset(up.some, 0, mb.small ? 8 : 9); memset(beside.some, 0, mb.small ? 8 : 9); }
            if (t.over) damaged();

            uint8_t * o = plane[0] + ((size_t) my * stride[0] + (size_t) mx) * 16; const size_t s = stride[0];
            if (mb.small) {
                uint8_t right[4];
                if (my && mx == mw - 1) memset(right, o[15 - (ptrdiff_t) s], 4); else memcpy(right, o + 16 - s, 4);
                for (int i = 0; i < 16; ++i) { uint8_t * d = o + (size_t) (i >> 2) * 4 * s + (i & 3) * 4; predict4(d, s, mode[i], (i & 3) == 3 ? right : d + 4 - s); if (some[i]) add_dct(c[i], d, s); }
            } else {
                predict(o, s, 16, mode[0], mx, my);
                for (int i = 0; i < 16; ++i) if (some[i]) add_dct(c[i], o + (size_t) (i >> 2) * 4 * s + (i & 3) * 4, s);
            }
            for (int k = 1; k < 3; ++k) {
                o = plane[k] + ((size_t) my * stride[k] + (size_t) mx) * 8;
                predict(o, stride[k], 8, chroma, mx, my);
                for (int i = 0; i < 4; ++i) if (some[12 + 4 * k + i]) add_dct(c[12 + 4 * k + i], o + (size_t) (i >> 1) * 4 * stride[k] + (i & 1) * 4, stride[k]);
            }
        }
        if (r.over) damaged();
    }
    if (level) for (int my = 0; my < mh; ++my) for (int mx = 0; mx < mw; ++mx) {
        const Block & mb = blocks[(size_t) my * (size_t) mw + (size_t) mx]; const auto & f = quant[mb.seg].filter[mb.small];
        if (!f.level) continue;
        const int limit = 2 * (2 * f.level + f.inner) + 1;
        for (int down = 0; down < 2; ++down) for (int k = 0; k < (simple ? 1 : 3); ++k) {
            const ptrdiff_t s = (ptrdiff_t) stride[k], across = down ? s : 1, along = down ? 1 : s; const int n = k ? 8 : 16;
            uint8_t * o = plane[k] + (my * s + mx) * n;
            if (down ? my : mx) deblock(o, across, along, n, limit + 8, f.inner, f.hev, true, simple);
            if (mb.inner) for (int i = 4; i < n; i += 4) deblock(o + i * across, across, along, n, limit, f.inner, f.hev, false, simple);
        }
    }
    Pixels out{w, h, std::vector<uint8_t>((size_t) w * (size_t) h * 3), {}};
    const int cw = (w + 1) / 2, ch = (h + 1) / 2;
    std::vector<uint16_t> sums((size_t) cw + 2); std::vector<uint8_t> up[2]; for (auto & u : up) u.resize((size_t) cw * 2);
    for (int y = 0; y < h; ++y) {
        for (int k = 1; k < 3; ++k) {
            const uint8_t * a = plane[k] + (size_t) (y / 2) * stride[k], * b = plane[k] + (size_t) std::clamp(y / 2 + (y & 1 ? 1 : -1), 0, ch - 1) * stride[k];
            for (int i = 0; i < cw; ++i) sums[(size_t) i + 1] = (uint16_t) (3 * a[i] + b[i]);
            widen(&sums[1], cw, up[k - 1].data(), 8, 8, 4);
        }
        const uint8_t * l = plane[0] + (size_t) y * stride[0], * u = up[0].data(), * v = up[1].data(); uint8_t * o = &out.rgb[(size_t) y * (size_t) w * 3];
        for (int x = 0; x < w; ++x) {
            const int a = l[x] * 19077 >> 8;
            o[3 * x] = clip((a + (v[x] * 26149 >> 8) - 14234) >> 6);
            o[3 * x + 1] = clip((a - (u[x] * 6419 >> 8) - (v[x] * 13320 >> 8) + 8708) >> 6);
            o[3 * x + 2] = clip((a + (u[x] * 33050 >> 8) - 17685) >> 6);
        }
    }
    return out;
}

// WebP, lossless

class Lossless {
public:
    explicit Lossless(In in) : b{in.p, in.e} {}
    Pixels run(bool alpha) { // alpha: even if the picture says it uses none
        if (b.get(8) != 0x2f) damaged();
        const int w = (int) b.get(14) + 1, h = (int) b.get(14) + 1;
        if (b.get(1)) alpha = true;
        if (b.get(3)) damaged();
        check(w, h);
        const std::vector<uint32_t> px = argb(w, h);
        Pixels out{w, h, std::vector<uint8_t>(px.size() * 3), std::vector<uint8_t>(alpha ? px.size() : 0)};
        for (size_t i = 0; i < px.size(); ++i) { out.rgb[3 * i] = (uint8_t) (px[i] >> 16); out.rgb[3 * i + 1] = (uint8_t) (px[i] >> 8); out.rgb[3 * i + 2] = (uint8_t) px[i]; }
        for (size_t i = 0; i < out.a.size(); ++i) out.a[i] = (uint8_t) (px[i] >> 24);
        return out;
    }
    std::vector<uint32_t> argb(int w, int h) {
        struct Transform { uint32_t type; int w, bits; std::vector<uint32_t> data; };
        std::vector<Transform> list; int now = w; uint32_t seen = 0;
        while (b.get(1)) {
            Transform t{b.get(2), now, 0, {}};
            if (seen >> t.type & 1) damaged();
            seen |= 1u << t.type;
            if (t.type < 2) { t.bits = (int) b.get(3) + 2; t.data = image(tiles(now, t.bits), tiles(h, t.bits), false); }
            else if (t.type == 3) {
                const int n = (int) b.get(8) + 1;
                t.bits = n > 16 ? 0 : n > 4 ? 1 : n > 2 ? 2 : 3;
                t.data = image(n, 1, false);
                for (size_t i = 1; i < t.data.size(); ++i) t.data[i] = add(t.data[i], t.data[i - 1]);
                t.data.resize(256); now = tiles(now, t.bits);
            }
            list.push_back(std::move(t));
        }
        std::vector<uint32_t> px = image(now, h, true);
        for (; !list.empty(); list.pop_back()) {
            const Transform & t = list.back();
            const auto tile = [&](int x, int y) { return t.data[(size_t) (y >> t.bits) * (size_t) tiles(t.w, t.bits) + (size_t) (x >> t.bits)]; };
            const int step = 1 << t.bits;
            if (t.type == 0) {
                for (int x = 0; x < t.w; ++x) px[(size_t) x] = add(px[(size_t) x], x ? px[(size_t) x - 1] : 0xff000000u);
                for (int y = 1; y < h; ++y) {
                    uint32_t * o = &px[(size_t) y * (size_t) t.w];
                    o[0] = add(o[0], o[-t.w]);
                    for (int x = 1, end; x < t.w; x = end) { end = std::min((x | (step - 1)) + 1, t.w); predict(tile(x, y) >> 8 & 15, o + x, o + x - t.w, end - x); }
                }
            } else if (t.type == 1) {
                for (int y = 0; y < h; ++y) for (int x = 0, end; x < t.w; x = end) {
                    end = std::min(x + step, t.w);
                    const uint32_t m = tile(x, y); const int gr = (int8_t) m, gb = (int8_t) (m >> 8), rb = (int8_t) (m >> 16); uint32_t * o = &px[(size_t) y * (size_t) t.w];
                    for (int i = x; i < end; ++i) {
                        const int c = (int) o[i], g = (int8_t) (c >> 8), r = (c >> 16) + (gr * g >> 5);
                        o[i] = ((uint32_t) c & 0xff00ff00u) | (uint32_t) (r & 255) << 16 | (uint32_t) ((c + (gb * g >> 5) + (rb * (int8_t) r >> 5)) & 255);
                    }
                }
            } else if (t.type == 2) for (uint32_t & c : px) c = (c & 0xff00ff00u) | (((c & 0xff00ff) + (c >> 8 & 255) * 0x10001) & 0xff00ff);
            else if (!t.bits) for (uint32_t & c : px) c = t.data[c >> 8 & 255];
            else {
                std::vector<uint32_t> o((size_t) t.w * (size_t) h); const int each = 8 >> t.bits;
                for (int y = 0; y < h; ++y) for (int x = 0; x < t.w; ++x) o[(size_t) y * (size_t) t.w + (size_t) x] = t.data[px[(size_t) y * (size_t) tiles(t.w, t.bits) + (size_t) (x >> t.bits)] >> 8 >> (x & (step - 1)) * each & ((1u << each) - 1)];
                px.swap(o);
            }
        }
        return px;
    }
private:
    Bits b;
    static int tiles(int n, int bits) { return (n + (1 << bits) - 1) >> bits; }
    static uint32_t add(uint32_t a, uint32_t b) { return (((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u) | (((a & 0xff00ff) + (b & 0xff00ff)) & 0xff00ff); }

    static void predict(uint32_t mode, uint32_t * o, const uint32_t * t, int n) { // t: the row above
        const auto mean = [](uint32_t a, uint32_t b) { return ((a ^ b) & 0xfefefefeu) / 2 + (a & b); };
        const auto all = [&](auto f) { uint32_t l = o[-1]; for (int i = 0; i < n; ++i) o[i] = l = add(o[i], f(l, i)); };
        const auto wide = [](uint32_t c) { return _mm_cvtepu8_epi16(_mm_cvtsi32_si128((int) c)); };
        const auto narrow = [](__m128i c) { return (uint32_t) _mm_cvtsi128_si32(_mm_packus_epi16(c, c)); };
        switch (mode) {
            case 1: all([&](uint32_t l, int) { return l; }); break;
            case 2: all([&](uint32_t, int i) { return t[i]; }); break;
            case 3: all([&](uint32_t, int i) { return t[i + 1]; }); break;
            case 4: all([&](uint32_t, int i) { return t[i - 1]; }); break;
            case 5: all([&](uint32_t l, int i) { return mean(mean(l, t[i + 1]), t[i]); }); break;
            case 6: all([&](uint32_t l, int i) { return mean(l, t[i - 1]); }); break;
            case 7: all([&](uint32_t l, int i) { return mean(l, t[i]); }); break;
            case 8: all([&](uint32_t, int i) { return mean(t[i - 1], t[i]); }); break;
            case 9: all([&](uint32_t, int i) { return mean(t[i], t[i + 1]); }); break;
            case 10: all([&](uint32_t l, int i) { return mean(mean(l, t[i - 1]), mean(t[i], t[i + 1])); }); break;
            case 11: all([&](uint32_t l, int i) { // whichever of the two is nearer to left + top - top left
                const __m128i c = _mm_cvtsi32_si128((int) t[i - 1]), a = _mm_sad_epu8(_mm_cvtsi32_si128((int) l), c), d = _mm_sad_epu8(_mm_cvtsi32_si128((int) t[i]), c);
                return _mm_cvtsi128_si32(a) <= _mm_cvtsi128_si32(d) ? t[i] : l; }); break;
            case 12: all([&](uint32_t l, int i) { return narrow(_mm_sub_epi16(_mm_add_epi16(wide(l), wide(t[i])), wide(t[i - 1]))); }); break;
            case 13: all([&](uint32_t l, int i) { // half as far again from the top left, towards zero
                const __m128i m = wide(mean(l, t[i])), d = _mm_sub_epi16(m, wide(t[i - 1]));
                return narrow(_mm_add_epi16(m, _mm_srai_epi16(_mm_add_epi16(d, _mm_srli_epi16(d, 15)), 1))); }); break;
            default: all([&](uint32_t, int) { return 0xff000000u; });
        }
    }

    struct Group { uint32_t at[5]; int root[5]; }; // tables for green with lengths and cache, red, blue, alpha, distance
    void group(std::vector<uint16_t> & tables, Group & g, int cache) {
        for (int k = 0; k < 5; ++k) {
            const int n = k == 0 ? 280 + cache : k == 4 ? 40 : 256;
            uint8_t len[280 + 2048]{};
            if (b.get(1)) {
                const bool two = b.get(1); const uint32_t s = b.get(b.get(1) ? 8 : 1);
                if (s >= (uint32_t) n) damaged();
                len[s] = 1;
                if (two) { const uint32_t s2 = b.get(8); if (s2 >= (uint32_t) n) damaged(); len[s2] = 1; }
            } else {
                static const uint8_t order[19] = {17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
                uint8_t cl[19]{};
                for (int i = 0, m = (int) b.get(4) + 4; i < m; ++i) cl[order[i]] = (uint8_t) b.get(3);
                std::vector<uint16_t> t; const int root = huffman(t, cl, 19, 7, false);
                int most = n;
                if (b.get(1)) { const int bits = 2 + 2 * (int) b.get(3); most = 2 + (int) b.get(bits); if (most > n) damaged(); }
                for (int i = 0, last = 8; i < n && most--;) {
                    b.fill();
                    const uint32_t s = b.sym(t.data(), root);
                    if (s < 16) { len[i++] = (uint8_t) s; if (s) last = (int) s; continue; }
                    const int count = s == 16 ? 3 + (int) b.extra(2) : s == 17 ? 3 + (int) b.extra(3) : 11 + (int) b.extra(7);
                    if (i + count > n) damaged();
                    memset(len + i, s == 16 ? last : 0, (size_t) count); i += count;
                }
            }
            g.at[k] = (uint32_t) tables.size();
            g.root[k] = huffman(tables, len, n, 8, false);
        }
    }
    std::vector<uint32_t> image(int w, int h, bool outer) {
        const int cache_bits = b.get(1) ? (int) b.get(4) : 0;
        if (cache_bits > 11) damaged();
        std::vector<uint32_t> cache(cache_bits ? (size_t) 1 << cache_bits : 0), which; int bits = 0; uint32_t most = 1;
        std::vector<int> slot{0};
        if (outer && b.get(1)) { // Huffman codes by tile
            bits = (int) b.get(3) + 2;
            which = image(tiles(w, bits), tiles(h, bits), false);
            for (uint32_t & g : which) { g = g >> 8 & 0xffff; most = std::max(most, g + 1); }
            slot.assign(most, -1);
            for (const uint32_t g : which) slot[g] = 0;
        }
        std::vector<uint16_t> tables; std::vector<Group> groups;
        for (uint32_t i = 0; i < most; ++i) { // those no tile uses are read and forgotten
            Group g; const size_t size = tables.size();
            group(tables, g, (int) cache.size());
            if (slot[i] < 0) tables.resize(size); else { slot[i] = (int) groups.size(); groups.push_back(g); }
        }
        std::vector<uint32_t> px((size_t) w * (size_t) h);
        const auto put = [&](size_t i, uint32_t c) { px[i] = c; if (cache_bits) cache[c * 0x1e35a7bdu >> (32 - cache_bits)] = c; };
        const auto number = [&](uint32_t s) { if (s < 4) return s + 1; const int x = (int) (s >> 1) - 1; return ((2 + (s & 1)) << x) + b.extra(x) + 1; };
        const Group * g = groups.data(); const uint16_t * t = tables.data(); const int mask = which.empty() ? 0 : (1 << bits) - 1;
        int x = 0, y = 0;
        for (size_t i = 0; i < px.size();) {
            if (!which.empty() && (x & mask) == 0) g = &groups[(size_t) slot[which[(size_t) (y >> bits) * (size_t) tiles(w, bits) + (size_t) (x >> bits)]]];
            b.fill();
            const uint32_t s = b.sym(t + g->at[0], g->root[0]);
            if (s < 256) {
                const uint32_t red = b.sym(t + g->at[1], g->root[1]);
                if (b.n < 30) b.fill();
                const uint32_t blue = b.sym(t + g->at[2], g->root[2]), alpha = b.sym(t + g->at[3], g->root[3]);
                put(i++, alpha << 24 | red << 16 | s << 8 | blue);
            } else if (s < 280) {
                const size_t n = number(s - 256);
                b.fill();
                size_t d = number(b.sym(t + g->at[4], g->root[4]));
                if (d > 120) d -= 120;
                else {
                    static const uint8_t near[120] = {0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b,
                        0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d, 0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
                        0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f, 0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b,
                        0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70};
                    const int c = near[d - 1]; d = (size_t) std::max(1, (c >> 4) * w + 8 - (c & 15));
                }
                if (d > i || n > px.size() - i) damaged();
                for (const size_t end = i + n; i < end; ++i) put(i, px[i - d]);
                x += (int) n; y += x / w; x %= w;
                if (!which.empty() && i < px.size()) g = &groups[(size_t) slot[which[(size_t) (y >> bits) * (size_t) tiles(w, bits) + (size_t) (x >> bits)]]];
                continue;
            } else put(i++, cache[s - 280]);
            if (++x == w) { x = 0; ++y; }
        }
        if (b.n < 0) damaged();
        return px;
    }
};

// an ALPH chunk: alpha for a lossy picture, as such or as the green of a lossless one, less what its neighbours foretell
std::vector<uint8_t> alph(In in, int w, int h) {
    const uint32_t how = in.u8(), filter = how >> 2 & 3;
    if ((how & 3) > 1 || how >> 5) damaged();
    std::vector<uint8_t> a((size_t) w * (size_t) h);
    if (how & 1) { const std::vector<uint32_t> px = Lossless(in).argb(w, h); for (size_t i = 0; i < a.size(); ++i) a[i] = (uint8_t) (px[i] >> 8); }
    else memcpy(a.data(), in.take(a.size()), a.size());
    uint8_t * o = a.data();
    for (int y = 0; filter && y < h; ++y) for (int x = 0; x < w; ++x, ++o)
        *o = (uint8_t) (*o + (!y ? (x ? o[-1] : 0) : !x || filter == 2 ? o[-w] : filter == 1 ? o[-1] : clip(o[-1] + o[-w] - o[-w - 1])));
    return a;
}

Pixels webp(In in) {
    in.take(4);
    const size_t size = in.le(4);
    in.e = in.p + std::min(size, in.left());
    in.take(4);
    int w = 0, h = 0, x = 0, y = 0; bool moving = false, alpha = false; In clear{in.p, in.p};
    for (;;) { // chunks; the first frame of an animation has its own inside
        const uint32_t id = in.be(4), n = in.le(4);
        if (id == tag("ANMF") && moving) {
            x = 2 * (int) in.le(3); y = 2 * (int) in.le(3); in.take(10);
            continue;
        }
        In d = in.part(n);
        if (id == tag("VP8X")) { const uint32_t flags = d.u8(); moving = flags & 2; alpha = flags & 16; d.take(3); w = (int) d.le(3) + 1; h = (int) d.le(3) + 1; check(w, h); }
        if (id == tag("ALPH")) clear = d;
        if (id == tag("VP8 ") || id == tag("VP8L")) {
            Pixels p = id == tag("VP8L") ? Lossless(d).run(moving && alpha) : vp8(d);
            if (moving && !alpha) std::vector<uint8_t>().swap(p.a);
            if (id == tag("VP8 ") && alpha && clear.left()) p.a = alph(clear, p.w, p.h);
            if (!w || (p.w == w && p.h == h && !x && !y)) return p;
            if (!moving || x + p.w > w || y + p.h > h) damaged();
            Pixels all{w, h, std::vector<uint8_t>((size_t) w * (size_t) h * 3), std::vector<uint8_t>(alpha ? (size_t) w * (size_t) h : 0)};
            for (int r = 0; r < p.h; ++r) {
                const size_t to = (size_t) (y + r) * (size_t) w + (size_t) x, from = (size_t) r * (size_t) p.w, count = (size_t) p.w;
                memcpy(&all.rgb[to * 3], &p.rgb[from * 3], count * 3);
                if (alpha) { if (p.a.empty()) memset(&all.a[to], 255, count); else memcpy(&all.a[to], &p.a[from], count); }
            }
            return all;
        }
        if (n & 1) in.take(1);
    }
}

// Pillow's Resample.c: each output pixel is a weighted sum of `count` input pixels from `first`, in 22 bit fixed point

struct Taps { int first, count; std::vector<int> k; };

void taps(Taps & t, int in, int out, int at) {
    const double scale = (double) in / out, wide = std::max(scale, 1.0), support = 2 * wide, narrow = 1 / wide, centre = (at + 0.5) * scale;
    t.first = std::max((int) (centre - support + 0.5), 0);
    t.count = std::min((int) (centre + support + 0.5), in) - t.first;
    std::vector<double> f((size_t) t.count); t.k.resize(f.size());
    double sum = 0;
    for (int i = 0; i < t.count; ++i) {
        const double x = std::abs((i + t.first - centre + 0.5) * narrow);
        sum += f[(size_t) i] = x < 1 ? (1.5 * x - 2.5) * x * x + 1 : x < 2 ? (((x - 5) * x + 8) * x - 4) * -0.5 : 0;
    }
    for (int i = 0; i < t.count; ++i) { double v = f[(size_t) i]; if (sum != 0) v /= sum; t.k[(size_t) i] = (int) (v * (1 << 22) + (v < 0 ? -0.5 : 0.5)); }
}

Pixels across(const Pixels & p, int w) {
    Pixels o{w, p.h, std::vector<uint8_t>((size_t) w * (size_t) p.h * 3), {}};
    std::vector<Taps> t((size_t) w);
    for (int x = 0; x < w; ++x) taps(t[(size_t) x], p.w, w, x);
    std::vector<uint8_t> row((size_t) p.w * 3 + 1); // a byte to spare: pixels are read by four
    for (int y = 0; y < p.h; ++y) {
        memcpy(row.data(), &p.rgb[(size_t) y * (size_t) p.w * 3], (size_t) p.w * 3);
        uint8_t * q = &o.rgb[(size_t) y * (size_t) w * 3];
        for (const Taps & a : t) {
            __m128i sum = _mm_set1_epi32(1 << 21); const uint8_t * s = &row[(size_t) a.first * 3];
            for (const int k : a.k) { int v; memcpy(&v, s, 4); s += 3; sum = _mm_add_epi32(sum, _mm_mullo_epi32(_mm_cvtepu8_epi32(_mm_cvtsi32_si128(v)), _mm_set1_epi32(k))); }
            sum = _mm_srai_epi32(sum, 22); sum = _mm_packs_epi32(sum, sum);
            const int v = _mm_cvtsi128_si32(_mm_packus_epi16(sum, sum)); memcpy(q, &v, 3); q += 3;
        }
    }
    return o;
}

Pixels down(const Pixels & p, int h) {
    Pixels o{p.w, h, std::vector<uint8_t>((size_t) p.w * (size_t) h * 3), {}};
    const size_t n = (size_t) p.w * 3; std::vector<int> sum(n); Taps t;
    for (int y = 0; y < h; ++y) {
        taps(t, p.h, h, y);
        std::fill(sum.begin(), sum.end(), 1 << 21);
        for (int i = 0; i < t.count; ++i) { const uint8_t * s = &p.rgb[(size_t) (t.first + i) * n]; const int k = t.k[(size_t) i]; for (size_t x = 0; x < n; ++x) sum[x] += s[x] * k; }
        uint8_t * q = &o.rgb[(size_t) y * n];
        for (size_t x = 0; x < n; ++x) q[x] = clip(sum[x] >> 22);
    }
    return o;
}

}

Pixels image_decode(std::string_view f) {
    const In in{(const uint8_t *) f.data(), (const uint8_t *) f.data() + f.size()};
    Pixels p;
    if (f.starts_with("\x89PNG\r\n\x1a\n")) p = png(in);
    else if (f.starts_with("\xff\xd8\xff")) { Jpeg j(in); p = j.run(); p = turned(std::move(p), j.turn); }
    else if (f.starts_with("GIF87a") || f.starts_with("GIF89a")) p = gif(in);
    else if (f.starts_with("BM")) p = bmp(in);
    else if (f.starts_with("RIFF") && f.size() > 12 && f.substr(8, 4) == "WEBP") p = webp(in);
    else throw std::runtime_error("not a PNG, JPEG, WebP, GIF or BMP image");
    if (std::all_of(p.a.begin(), p.a.end(), [](uint8_t v) { return v == 255; })) std::vector<uint8_t>().swap(p.a);
    return p;
}

Pixels image_pad(const Pixels & p, int w, int h) {
    int rw = w, rh = h;
    const double have = (double) p.w / p.h, want = (double) w / h;
    if (have > want) rh = (int) std::nearbyint((double) p.h / p.w * w);
    else if (have != want) rw = (int) std::nearbyint((double) p.w / p.h * h);
    Pixels all{w, h, std::vector<uint8_t>((size_t) w * (size_t) h * 3, 127), {}};
    if (!rw || !rh) return all;
    Pixels r; const Pixels * s = &p;
    const auto pass = [&](bool x) { if (x ? s->w != rw : s->h != rh) { r = x ? across(*s, rw) : down(*s, rh); s = &r; } };
    const bool first = p.h - rh <= 0 || p.h - rh <= (p.w - rw) * 2; // the vertical pass goes first where that saves much
    pass(first); pass(!first);
    const int x = rw != w ? (int) std::nearbyint((w - rw) * 0.5) : 0, y = rw != w ? 0 : (int) std::nearbyint((h - rh) * 0.5);
    for (int i = 0; i < rh; ++i) memcpy(&all.rgb[((size_t) (y + i) * (size_t) w + (size_t) x) * 3], &s->rgb[(size_t) i * (size_t) rw * 3], (size_t) rw * 3);
    return all;
}

}
