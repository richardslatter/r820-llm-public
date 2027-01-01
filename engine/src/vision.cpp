#include "vision.h"
#include "gguf.h"
#include "gpu.h"
#include "pkern.h"
#include "prompt_gpu.h"
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace rx {

Vision::Vision(const std::string & gguf, Pool & pool) {
    const Gguf g(gguf);
    if (g.str("clip.projector_type") != "deepseek41v") throw std::runtime_error(gguf + ": not this model's image encoder");
    w_ = (char *) gpu_pin_alloc(P_VIS, 1); if (!w_) throw std::runtime_error("no pinned memory");
    struct Mx { const uint16_t * s; int n, rows; char * dst; bool join; }; std::vector<Mx> mx;
    const auto mat = [&](const std::string & n, int in, int out, char * dst, bool join = false) { mx.push_back({g.get(n, GT_BF16, in, out).as<uint16_t>(), in, out, dst, join}); };
    const auto vec = [&](const std::string & n, int k, char * dst) { memcpy(dst, g.get(n, GT_F32, k, 1).data, (size_t) k * 4); };
    constexpr PVis f = p_vis(); constexpr PJoin j = p_join();
    for (int l = 0; l < V_LAYER; ++l) {
        const std::string b = "v.blk." + std::to_string(l) + "."; char * w = w_ + f.size * (size_t) l;
        vec(b + "ln1.weight", V_W, w + f.n1); mat(b + "attn_qkv.weight", V_W, 3 * V_W, w + f.qkv); vec(b + "attn_qkv.bias", 3 * V_W, w + f.qkvb); mat(b + "attn_out.weight", V_W, V_W, w + f.wo); vec(b + "attn_out.bias", V_W, w + f.wob);
        vec(b + "ln2.weight", V_W, w + f.n2); mat(b + "ffn_gate.weight", V_W, V_FF, w + f.gu); mat(b + "ffn_up.weight", V_W, V_FF, w + f.gu + d4_row(V_W) * V_FF); mat(b + "ffn_down.weight", V_FF, V_W, w + f.down);
    }
    char * w = w_ + f.size * V_LAYER;
    vec("v.post_ln.weight", V_W, w + j.norm); mat("mm.1.weight", 9 * V_W, E, w + j.a, true); vec("mm.1.bias", E, w + j.ab); mat("mm.2.weight", E, E, w + j.b); vec("mm.2.bias", E, w + j.bb);
    std::atomic<size_t> next{0}; size_t all = 0; for (const Mx & m : mx) all += (size_t) m.rows;
    pool.run([&](int) {
        std::vector<float> v(9 * V_W);
        for (size_t r; (r = next.fetch_add(1)) < all; ) {
            size_t i = 0; while (r >= (size_t) mx[i].rows) r -= (size_t) mx[i++].rows;
            const Mx & m = mx[i]; const uint16_t * s = m.s + r * (size_t) m.n; char * d = m.dst + d4_row(m.n) * r;
            const auto at = [&](int k) { const uint32_t u = (uint32_t) s[k] << 16; float x; memcpy(&x, &u, 4); return x; };
            for (int k = 0; k < m.n; ++k) v[(size_t) k] = at(m.join ? k % V_W * 9 + k / V_W : k); // the join's inputs come patch by patch
            for (int k = 0; k < m.n; k += 128) d4_put(v.data() + k, d + k / 128 * D4 * 4);
        }
    });
    const Tensor & p = g.get("v.patch_embd.weight"); constexpr int IN = 3 * V_PATCH * V_PATCH;
    if (p.type != GT_F32 || p.ne[0] * p.ne[1] * p.ne[2] != IN || p.ne[3] != V_W) throw std::runtime_error("v.patch_embd.weight: unexpected shape");
    patch_bytes_ = (size_t) IN * V_W * 4;
    patch_ = (float *) node_alloc(patch_bytes_, -1);
    for (int o = 0; o < V_W; ++o) for (int i = 0; i < IN; ++i) patch_[(size_t) i * V_W + (size_t) o] = p.as<float>()[(size_t) o * IN + (size_t) i];
    const auto floats = [&](const char * n, int k) { const float * s = g.get(n, GT_F32, k, 1).as<float>(); return std::vector<float>(s, s + k); };
    const auto halves = [&](const char * n) { std::vector<uint16_t> o; for (float x : floats(n, E)) o.push_back(to_bf16(x)); return o; };
    bias_ = floats("v.patch_embd.bias", V_W); start_ = halves("v.token_embd.img_start"); line_ = halves("v.image_newline"); end_ = halves("v.token_embd.img_end");
}

Vision::~Vision() { gpu_pin_free(w_); node_free(patch_, patch_bytes_); }

void Vision::first_row(const Picture & p, int t, float * out) const {
    static const struct Lut {
        float v[256];
        Lut() {
            for (int i = 0; i < 256; ++i) {
                const uint32_t u = (uint32_t) to_bf16(((float) i / 255.0f - 0.5f) / 0.5f) << 16;
                memcpy(&v[i], &u, 4);
            }
        }
    } lut;
    memcpy(out, bias_.data(), V_W * 4);
    const uint8_t * px = p.rgb.data() + ((size_t) (t / p.vw * V_PATCH) * (size_t) p.vw + (size_t) (t % p.vw)) * V_PATCH * 3;
    for (int c = 0; c < 3; ++c) for (int y = 0; y < V_PATCH; ++y) for (int x = 0; x < V_PATCH; ++x) {
        const float a = lut.v[px[((size_t) y * (size_t) p.vw * V_PATCH + (size_t) x) * 3 + (size_t) c]];
        mad1(patch_ + (size_t) ((c * V_PATCH + y) * V_PATCH + x) * V_W, a, V_W, out);
    }
}

void Vision::turns(int n, float * out) {
    float inv[16];
    for (int i = 0; i < 16; ++i) inv[i] = 1.0f / std::pow(10000.0f, (float) i / 16.0f);
    for (int p = 0; p < n; ++p) for (int i = 0; i < 16; ++i) { const float a = (float) p * inv[i]; out[p * 32 + i] = std::cos(a); out[p * 32 + 16 + i] = std::sin(a); }
}

void Vision::finish(Picture & p, const uint16_t * j) const {
    const int lh = (p.vh + 2) / 3; const size_t lw = (size_t) (p.vw + 2) / 3 * E;
    std::vector<uint16_t> r; r.reserve((size_t) p.tokens() * E);
    r = start_; for (int y = 0; y < lh; ++y) { r.insert(r.end(), j + (size_t) y * lw, j + (size_t) (y + 1) * lw); r.insert(r.end(), line_.begin(), line_.end()); }
    r.insert(r.end(), end_.begin(), end_.end());
    p.rows = std::move(r);
}

} // namespace rx
