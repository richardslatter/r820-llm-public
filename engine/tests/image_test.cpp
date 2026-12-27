// Checks image.cpp against Pillow: g++ -std=c++20 -O3 -march=sandybridge -Isrc tests/image_test.cpp src/image.cpp -o image_test
//   uv run --with pillow --with numpy python tests/image_ref.py DIR && image_test DIR/cases.txt
//   image_test DIR/cases.txt --time           decode and resize to 1024x1024, best of 9
//   image_test DIR/cases.txt --fuzz SECONDS SEED   (built with -fsanitize=address,undefined -D_GLIBCXX_ASSERTIONS) damaged copies of the files; an input over 10 s fails
#include "image.h"
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

std::string slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary); std::stringstream s; s << f.rdbuf();
    if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(2); }
    return s.str();
}
double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::string worst; // the input being decoded, for the alarm
int fuzz(const std::map<std::string, std::string> & files, double seconds, unsigned seed) {
    std::mt19937_64 rng(seed);
    const auto below = [&](size_t n) { return (size_t) (rng() % n); };
    std::map<std::string, std::vector<const std::string *>> kinds;
    for (auto & [name, data] : files) if (data.size() < 20000) kinds[name.substr(name.rfind('.'))].push_back(&data);
    size_t runs = 0, good = 0; double slow = 0;
    signal(SIGALRM, [](int) { const int fd = open("slow.bin", O_WRONLY | O_CREAT | O_TRUNC, 0644); if (write(fd, worst.data(), worst.size()) < 0) {} _exit(3); });
    for (const double end = now() + seconds; now() < end; ++runs) {
        auto k = kinds.begin(); std::advance(k, below(kinds.size()));
        const auto any = [&] { return *k->second[below(k->second.size())]; };
        std::string s = any();
        for (size_t n = 1 + below(4); n--;) switch (below(8)) {
            case 0: for (size_t i = 1 + below(8); i-- && !s.empty();) s[below(s.size())] = (char) rng(); break;
            case 1: for (size_t i = 1 + below(8); i-- && !s.empty();) s[below(s.size())] ^= (char) (1 << below(8)); break;
            case 2: for (size_t i = 1 + below(4); i-- && !s.empty();) s[below(std::min<size_t>(s.size(), 64))] = (char) (below(3) ? rng() : below(2) ? 0 : 255); break; // headers
            case 3: s.resize(below(s.size() + 1)); break;
            case 4: { const std::string o = any(); s = s.substr(0, below(s.size() + 1)) + o.substr(below(o.size() + 1)); break; }
            case 5: { const size_t a = below(s.size() + 1), b = below(s.size() + 1); s.insert(below(s.size() + 1), s.substr(a, std::min<size_t>(b, 4096))); break; }
            case 6: s.erase(below(s.size() + 1), below(64)); break;
            case 7: { // a 16 or 32 bit field with an edge value
                static const uint32_t v[] = {0, 1, 0x7f, 0x80, 0xff, 0x100, 0x7fff, 0x8000, 0xffff, 0x10000, 0x7fffffff, 0x80000000u, 0xffffffffu};
                const uint32_t x = v[below(13)]; const size_t w = below(2) ? 2 : 4, at = below(s.size() + 1);
                for (size_t i = 0; i < w && at + i < s.size(); ++i) s[at + i] = (char) (x >> 8 * i);
            }
        }
        if (s.size() > 33 && s.starts_with("\x89PNG") && below(4)) { // a sound checksum, or no altered header gets further
            uint32_t c = ~0u;
            for (int i = 12; i < 29; ++i) { c ^= (uint8_t) s[i]; for (int k = 0; k < 8; ++k) c = c & 1 ? c >> 1 ^ 0xedb88320u : c >> 1; }
            for (int i = 0; i < 4; ++i) s[29 + i] = (char) (~c >> (24 - 8 * i));
        }
        worst = s;
        alarm(10);
        const double t = now();
        try {
            const std::string exact(s.data(), s.size()); // so that a read past the end is one past the allocation
            const rx::Pixels p = rx::image_decode(exact);
            if (p.w < 1 || p.h < 1 || p.rgb.size() != (size_t) p.w * (size_t) p.h * 3 || (!p.a.empty() && p.a.size() * 3 != p.rgb.size())) { printf("bad size\n"); return 1; }
            ++good;
            if (p.rgb.size() < 3000000) rx::image_pad(p, 1 + (int) below(300), 1 + (int) below(300));
        } catch (const std::runtime_error &) {}
        alarm(0);
        slow = std::max(slow, now() - t);
    }
    printf("%zu inputs, %zu decoded, slowest %.2f s\n", runs, good, slow);
    return 0;
}

}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "image_test cases.txt [--time | --fuzz seconds seed]\n"); return 2; }
    const std::string list = argv[1], dir = list.substr(0, list.rfind('/') + 1), mode = argc > 2 ? argv[2] : "";
    std::ifstream in(list); std::map<std::string, std::string> files; size_t cases = 0, wrong = 0;
    for (std::string kind, name, want, alpha; in >> kind >> name;) { // decode FILE W H RAW ALPHA, which is - if all opaque | pad FILE W H RAW | throws FILE
        int w = 0, h = 0;
        alpha = "-";
        if (kind != "throws") in >> w >> h >> want;
        if (kind == "decode") in >> alpha;
        auto f = files.find(name);
        if (f == files.end()) f = files.emplace(name, slurp(dir + name)).first;
        if (mode == "--fuzz") continue;
        if (mode == "--time") {
            if (kind != "decode" || w * h < 2000000) continue;
            double best[2] = {1e9, 1e9};
            for (int i = 0; i < 9; ++i) { const double a = now(); const rx::Pixels p = rx::image_decode(f->second); const double b = now(); rx::image_pad(p, 1024, 1024); best[0] = std::min(best[0], b - a); best[1] = std::min(best[1], now() - b); }
            printf("%-28s %dx%d %7zu KB  decode %5.1f ms  resize %4.1f ms\n", name.c_str(), w, h, f->second.size() / 1024, best[0] * 1e3, best[1] * 1e3);
            continue;
        }
        ++cases;
        try {
            rx::Pixels p = rx::image_decode(f->second);
            if (kind == "pad") p = rx::image_pad(p, w, h);
            if (kind == "throws") { printf("%s: decoded, should not\n", name.c_str()); ++wrong; continue; }
            const std::string ref = slurp(dir + want);
            size_t bad = 0, first = 0; int most = 0;
            if (p.w == w && p.h == h && p.rgb.size() == ref.size()) for (size_t i = ref.size(); i--;) if (const int d = std::abs(p.rgb[i] - (uint8_t) ref[i])) { ++bad; first = i; most = std::max(most, d); }
            if (p.w != w || p.h != h || p.rgb.size() != ref.size()) { printf("%s %s: %dx%d, should be %dx%d\n", kind.c_str(), name.c_str(), p.w, p.h, w, h); ++wrong; }
            else if (const std::string a = alpha == "-" ? "" : slurp(dir + alpha); std::string(p.a.begin(), p.a.end()) != a) {
                size_t n = 0; for (size_t i = 0; i < std::min(a.size(), p.a.size()); ++i) n += p.a[i] != (uint8_t) a[i];
                printf("%s %s %dx%d: alpha has %zu bytes, should have %zu; %zu differ\n", kind.c_str(), name.c_str(), w, h, p.a.size(), a.size(), n); ++wrong;
            }
            else if (bad) { printf("%s %s %dx%d: %zu bytes differ, by up to %d, first at x %zu y %zu\n", kind.c_str(), name.c_str(), w, h, bad, most, first / 3 % (size_t) w, first / 3 / (size_t) w); ++wrong; }
        } catch (const std::exception & e) { if (kind != "throws") { printf("%s %s: %s\n", kind.c_str(), name.c_str(), e.what()); ++wrong; } }
    }
    if (mode == "--fuzz") return fuzz(files, atof(argv[3]), (unsigned) atoi(argv[4]));
    if (mode.empty()) printf("%zu cases, %zu wrong\n", cases, wrong);
    return wrong != 0;
}
