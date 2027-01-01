#include "gguf.h"
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rx {

namespace {
enum { U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 };
const size_t kSize[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

struct Cur {
    const char * p, * e;
    template <class T> T rd() { if ((size_t) (e - p) < sizeof(T)) throw std::runtime_error("GGUF: truncated"); T v; memcpy(&v, p, sizeof v); p += sizeof v; return v; }
    std::string_view str() { const auto n = rd<uint64_t>(); if ((uint64_t) (e - p) < n) throw std::runtime_error("GGUF: truncated"); std::string_view s(p, n); p += n; return s; }
    void skip(uint32_t t, uint64_t n) {
        if (t == STR) { while (n--) str(); return; }
        if (t > F64 || t == ARR) throw std::runtime_error("GGUF: nested array");
        if (kSize[t] && n > (uint64_t) (e - p) / kSize[t]) throw std::runtime_error("GGUF: truncated");
        p += n * kSize[t];
    }
};

double scalar(uint32_t t, const char * p) {
    auto g = [&]<class T>(T v) { memcpy(&v, p, sizeof v); return (double) v; };
    switch (t) {
        case U8: return g(uint8_t{}); case I8: return g(int8_t{}); case U16: return g(uint16_t{}); case I16: return g(int16_t{});
        case U32: return g(uint32_t{}); case I32: return g(int32_t{}); case F32: return g(float{}); case BOOL: return g(uint8_t{});
        case U64: return g(uint64_t{}); case I64: return g(int64_t{}); case F64: return g(double{});
    }
    throw std::runtime_error("GGUF: not a number");
}
} // namespace

Gguf::Gguf(const std::string & first) {
    open(first, true);
    const size_t at = first.rfind("-00001-of-");
    if (at == std::string::npos) return;
    const int n = atoi(first.c_str() + at + 10);
    for (int i = 2; i <= n; ++i) {
        char b[16]; snprintf(b, sizeof b, "%05d", i);
        std::string p = first; p.replace(at + 1, 5, b);
        open(p, false);
    }
}

Gguf::Map::~Map() { if (p) munmap(p, len); }
Gguf::~Gguf() = default;

static uint64_t tensor_bytes(const Tensor & t) {
    uint64_t n = 1;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) throw std::runtime_error(t.name + ": negative dimension");
        if (t.ne[d] > 0 && n > UINT64_MAX / (uint64_t) t.ne[d]) throw std::runtime_error(t.name + ": dimension overflow");
        n *= (uint64_t) t.ne[d];
    }
    switch (t.type) { case GT_F32: return n * 4; case GT_F16: case GT_BF16: return n * 2; case GT_Q8_0: return n / 32 * 34; case GT_Q6_K: return n / 256 * 210; case GT_MXFP4: case GT_MXFP4_P: return n / 32 * 17; case GT_MXFP8: return n / 32 * 33; default: return 0; }
}

void Gguf::open(const std::string & path, bool meta) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error("cannot open " + path + ": " + strerror(errno));
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); throw std::runtime_error("cannot stat " + path); }
    char * base = (char *) mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) throw std::runtime_error("cannot map " + path);
    maps_.emplace_back(base, (size_t) st.st_size);
    const char * const end = base + st.st_size;
    Cur c{base, end};
    if (c.rd<uint32_t>() != 0x46554747 || c.rd<uint32_t>() != 3) throw std::runtime_error(path + ": not a GGUF v3 file");
    const auto nt = c.rd<uint64_t>(), nk = c.rd<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nk; ++i) {
        const std::string k(c.str());
        const auto t = c.rd<uint32_t>();
        Val v{t, t, 1, c.p, end};
        if (t == ARR) { v.etype = c.rd<uint32_t>(); v.n = c.rd<uint64_t>(); v.p = c.p; }
        c.skip(v.etype, v.n);
        if (k == "general.alignment") { align = (uint64_t) scalar(v.type, v.p); if (align == 0) throw std::runtime_error(path + ": zero alignment"); }
        if (meta) kv_[k] = v;
    }
    std::vector<std::pair<Tensor, uint64_t>> ts;
    for (uint64_t i = 0; i < nt; ++i) {
        Tensor t; t.name = c.str();
        const auto nd = c.rd<uint32_t>();
        if (nd > 4) throw std::runtime_error(t.name + ": too many dimensions");
        for (uint32_t d = 0; d < nd; ++d) t.ne[d] = (int64_t) c.rd<uint64_t>();
        t.type = c.rd<uint32_t>();
        ts.emplace_back(t, c.rd<uint64_t>());
    }
    const uint64_t hdr = (uint64_t) (c.p - base);
    const uint64_t data = ((hdr + align - 1) / align) * align;
    for (auto & [t, off] : ts) {
        const uint64_t tb = tensor_bytes(t);
        if (data > (uint64_t) st.st_size || off > (uint64_t) st.st_size - data || tb > (uint64_t) st.st_size - data - off)
            throw std::runtime_error(t.name + ": outside of its file");
        t.data = base + data + off;
        t_[t.name] = t;
    }
}

const Tensor * Gguf::find(const std::string & n) const { auto i = t_.find(n); return i == t_.end() ? nullptr : &i->second; }
const Tensor & Gguf::get(const std::string & n) const { auto * t = find(n); if (!t) throw std::runtime_error("missing tensor " + n); return *t; }
const Tensor & Gguf::get(const std::string & n, uint32_t type, int64_t a, int64_t b, int64_t c) const {
    const Tensor & t = get(n);
    if (t.type != type || t.ne[0] != a || t.ne[1] != b || t.ne[2] != c)
        throw std::runtime_error(n + ": type " + std::to_string(t.type) + " " + std::to_string(t.ne[0]) + "x" + std::to_string(t.ne[1]) + "x" + std::to_string(t.ne[2]) +
                                 ", expected type " + std::to_string(type) + " " + std::to_string(a) + "x" + std::to_string(b) + "x" + std::to_string(c));
    return t;
}
double Gguf::num(const std::string & k) const { auto i = kv_.find(k); if (i == kv_.end()) throw std::runtime_error("missing key " + k); return scalar(i->second.type, i->second.p); }
std::string Gguf::str(const std::string & k) const {
    auto i = kv_.find(k); if (i == kv_.end() || i->second.type != STR) throw std::runtime_error("missing string " + k);
    Cur c{i->second.p, i->second.end}; return std::string(c.str());
}
std::vector<double> Gguf::nums(const std::string & k) const {
    auto i = kv_.find(k); if (i == kv_.end() || i->second.type != ARR) throw std::runtime_error("missing array " + k);
    std::vector<double> v(i->second.n);
    for (size_t j = 0; j < v.size(); ++j) v[j] = scalar(i->second.etype, i->second.p + j * kSize[i->second.etype]);
    return v;
}
std::vector<uint64_t> Gguf::u64s(const std::string & k) const {
    auto i = kv_.find(k); if (i == kv_.end() || i->second.type != ARR) throw std::runtime_error("missing array " + k);
    const auto & a = i->second;
    std::vector<uint64_t> v(a.n);
    for (size_t j = 0; j < v.size(); ++j) {
        if (a.etype == U64 || a.etype == I64) memcpy(&v[j], a.p + 8 * j, 8);
        else v[j] = (uint64_t) (int64_t) scalar(a.etype, a.p + j * kSize[a.etype]);
    }
    return v;
}
std::vector<std::string_view> Gguf::strs(const std::string & k) const {
    auto i = kv_.find(k); if (i == kv_.end() || i->second.etype != STR) throw std::runtime_error("missing array " + k);
    std::vector<std::string_view> v; v.reserve(i->second.n);
    Cur c{i->second.p, i->second.end};
    for (uint64_t j = 0; j < i->second.n; ++j) v.push_back(c.str());
    return v;
}

} // namespace rx
