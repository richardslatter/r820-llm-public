#include "noise.h"
#include "prompt_gpu.h"
#include "vision.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rx {

int32_t Picture::token(int k) const { return (int32_t) ((uint32_t) noise_mix(id + (uint64_t) k) | 0x80000000u); }

void picture_grid(int w, int h, int & vh, int & vw) { // the model's own preprocessing, to the last rounding
    constexpr int P = V_PATCH, CELL = P * V_JOIN, MOST = V_TOKENS; constexpr double LEAST = 544 * 544;
    const auto tokens = [](int64_t h, int64_t w) { return (h + 2) / 3 * ((w + 2) / 3 + 1) + 2; };
    if ((double) w * h < LEAST) { const double r = std::pow(LEAST / ((double) w * h), 0.5); w = (int) (w * r); h = (int) (h * r); }
    vw = (w + P - 1) / P; vh = (h + P - 1) / P;
    if (tokens(vh, vw) <= MOST) return;
    const double r = (double) h / w, mw = std::sqrt((MOST - 2) / r + 0.25) - 0.5, mh = mw * r;
    if (mw < 1.0) { vh = (MOST - 2) / 2 * V_JOIN; vw = V_JOIN; return; }
    if (mh < 1.0) { vh = V_JOIN; vw = (MOST - 3) * V_JOIN; return; }
    const double b = std::min(std::floor(mw) * CELL / w, std::floor(mh) * CELL / h);
    vh = (int) std::floor(h * b / P); vw = (int) std::floor(w * b / P);
}

std::shared_ptr<Picture> Pictures::get(std::string_view file) {
    auto p = std::make_shared<Picture>();
    p->id = file.size(); size_t i = 0;
    for (uint64_t v; i + 8 <= file.size(); i += 8) { memcpy(&v, file.data() + i, 8); p->id = noise_mix(p->id ^ v); }
    uint64_t v = 0; if (i < file.size()) memcpy(&v, file.data() + i, file.size() - i); p->id = noise_mix(p->id ^ v);
    const auto known = [&]() -> std::shared_ptr<Picture> { for (size_t k = 0; k < v_.size(); ++k) if (v_[k]->id == p->id) { std::rotate(v_.begin() + (long) k, v_.begin() + (long) k + 1, v_.end()); return v_.back(); } return nullptr; };
    { std::lock_guard g(mu_); if (auto q = known()) return q; }
    Pixels px = image_decode(file);
    if (!px.a.empty()) { // see-through: on white, or on black when what shows is light. The published code drops the alpha, and black text on nothing is then black on black
        uint64_t light = 0, all = 0; for (size_t i = 0; i < px.a.size(); ++i) { const uint8_t * c = &px.rgb[i * 3]; light += px.a[i] * (uint64_t) (299 * c[0] + 587 * c[1] + 114 * c[2]); all += px.a[i]; }
        const int back = light > all * 160000 ? 0 : 255;
        for (size_t i = 0; i < px.a.size(); ++i) for (int k = 0; k < 3; ++k) { uint8_t & c = px.rgb[i * 3 + (size_t) k]; c = (uint8_t) ((c * px.a[i] + back * (255 - px.a[i]) + 127) / 255); }
    }
    picture_grid(px.w, px.h, p->vh, p->vw);
    if (p->vh < 1 || p->vw < 1) throw std::runtime_error("the image is too narrow");
    p->rgb = image_pad(px, p->vw * V_PATCH, p->vh * V_PATCH).rgb;
    std::lock_guard g(mu_); if (auto q = known()) return q;
    v_.push_back(p); if (v_.size() > 512) v_.erase(v_.begin());
    return p;
}

} // namespace rx
