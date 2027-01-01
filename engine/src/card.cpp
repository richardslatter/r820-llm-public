#include "card.h"
#include "gpack.h"
#include <stdexcept>

namespace rx {

Card::Card(const Gguf & gt, const Gguf * gd, const CardPlan & p, Pool & pool) : plan(p) {
    plan.draft = plan.draft && gd;
    struct Part { const char * src; size_t stride; int nb; int64_t groups, at; }; // groups of 4 rows
    std::vector<Part> parts; std::vector<std::pair<std::vector<float>, int64_t>> floats;
    int64_t at = 0;
    const auto mat = [&](const Tensor & t, int nb, int64_t row0, int64_t rows, int64_t col0 = 0) {
        if (t.type != GT_Q6_K) throw std::runtime_error(t.name + ": not Q6_K");
        const size_t st = (size_t) t.ne[0] / 256 * 210;
        const int64_t o = at;
        parts.push_back({t.data + st * (size_t) row0 + col0 / 256 * 210, st, nb, rows / 4, at});
        at += (int64_t) gq6_group(nb) * (rows / 4);
        return o;
    };
    const auto vec = [&](const float * v, int n) { const int64_t o = at; floats.push_back({std::vector<float>(v, v + n), at}); at += (n * 4 + 127) & ~127; return o; };
    const int ng = std::max(p.groups[0], p.groups[1]), g0 = N_GRP - ng;
    layers_.resize(N_ALL);
    for (int i = 0; i < (plan.draft ? N_ALL : N_LAYER); ++i) {
        const Gguf & g = i < N_LAYER ? gt : *gd;
        const std::string b = "blk." + std::to_string(i < N_LAYER ? i : i - N_LAYER) + ".";
        GpuLayer & l = layers_[(size_t) i]; l = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, ng, g0};
        l.qkv = mat(g.get(b + "attn_q_a.weight"), E / 256, 0, QR); if (i < N_LAYER) mat(g.get(b + "attn_kv.weight"), E / 256, 0, D);
        l.qb = mat(g.get(b + "attn_q_b.weight"), QR / 256, (int64_t) g0 * HEADS_PER_GRP * D, (int64_t) ng * HEADS_PER_GRP * D);
        l.woa = mat(g.get(b + "attn_output_a.weight"), GRP_IN / 256, (int64_t) g0 * GRP_OUT, (int64_t) ng * GRP_OUT);
        l.wob = mat(g.get(b + "attn_output_b.weight"), ng * GRP_OUT / 256, 0, E, (int64_t) g0 * GRP_OUT);
        l.qn = vec(g.get(b + "attn_q_a_norm.weight").as<float>(), QR); l.kn = vec(g.get(b + "attn_kv_a_norm.weight").as<float>(), D);
        l.sink = vec(g.get(b + "attn_sinks.weight").as<float>() + g0 * HEADS_PER_GRP, ng * HEADS_PER_GRP);
        if (shexp(i)) {
            l.ug = mat(g.get(b + "ffn_up_shexp.weight"), E / 256, 0, FF); mat(g.get(b + "ffn_gate_shexp.weight"), E / 256, 0, FF);
            l.down = mat(g.get(b + "ffn_down_shexp.weight"), FF / 256, 0, E);
        }
        if (is_index_layer(i)) { l.ixq = mat(g.get(b + "indexer.attn_q_b.weight"), QR / 256, 0, IDX_H * IDX_D); l.ixp = mat(g.get(b + "indexer.proj.weight"), E / 256, 0, IDX_H); }
    }
    const Gguf & g = gt;
    GpuMisc m{{-1, -1}, -1, 0, 0};
    if (p.engram) for (int e = 0; e < 2; ++e) m.engram[e] = mat(g.get("blk." + std::to_string(e ? 14 : 1) + ".engram_kv.weight"), NG_IN / 256, 0, (S + 1) * E);
    head_row0 = N_VOCAB - (int) (p.head * N_VOCAB / N_THREAD) * N_THREAD; head_all = head_rows = N_VOCAB - head_row0;
    if (head_rows > 0) { m.head = mat(g.get("output.weight"), E / 256, head_row0, head_rows); m.head_ng = head_rows / 4; }
    bytes = (size_t) at;

    const char * err = nullptr;
    GpuConf c{}; c.weights = bytes; c.pool_rows = p.pool_rows; c.keys = (size_t) p.key_tokens * 5 / 2;
    g_ = gpu_open(c, &err);
    if (!g_) throw std::runtime_error(std::string("GPU: ") + (err ? err : "unknown error"));
    char * im = gpu_image(g_);
    std::vector<int64_t> cum{0}; for (auto & q : parts) cum.push_back(cum.back() + q.groups * q.nb);
    pool.run([&](int t) { // even shares by weight
        const int64_t a = cum.back() * t / N_THREAD, z = cum.back() * (t + 1) / N_THREAD;
        for (size_t i = 0; i < parts.size(); ++i) {
            const Part & q = parts[i];
            const int64_t lo = std::max<int64_t>(0, (a - cum[i] + q.nb - 1) / q.nb), hi = std::min(q.groups, (z - cum[i] + q.nb - 1) / q.nb);
            if (a > cum[i + 1] || z < cum[i]) continue;
            for (int64_t G = a <= cum[i] ? 0 : lo; G < hi; ++G) gq6_pack(q.src + q.stride * 4 * (size_t) G, q.stride, q.nb, im + q.at + gq6_group(q.nb) * (size_t) G);
        }
    });
    for (auto & [v, o] : floats) memcpy(im + o, v.data(), v.size() * 4);
    gpu_upload(g_);
    gpu_layers(g_, layers_.data(), N_ALL, m);

    owner_.assign((size_t) p.pool_rows, -1); used_.assign((size_t) p.pool_rows, 0);
    step = (GpuStep *) gpu_pin_alloc(sizeof(GpuStep), 1);
    for (int i = 0; i < 8; ++i) picks[i] = (GpuPick *) gpu_pin_alloc(sizeof(GpuPick) * N_LANE, 1);
    for (auto & l : lists) l = (GpuAttIn *) gpu_pin_alloc(sizeof(GpuAttIn), 1);
    same = (GpuAttIn *) gpu_pin_alloc(sizeof(GpuAttIn), 1); same->same = 1;
    rows = (GpuAttIn *) gpu_pin_alloc(sizeof(GpuAttIn), 1);
    pick_out = (int *) gpu_pin_alloc(8 * MAX_STEP * TOPK * 4, -1);
}

Card::~Card() { gpu_close(g_); }

int Card::slot(int id, int st, int row, const int16_t * src, float d, GpuAttIn & in) {
    st += id * 4;
    auto & w = where_[st];
    if ((size_t) row >= w.size()) w.resize(std::max<size_t>((size_t) row + 1024, w.size() * 2), -1);
    int s = w[(size_t) row];
    if (s < 0) {
        while (used_[(size_t) hand_] == tick_) hand_ = (hand_ + 1) % (int) owner_.size(); // the pool is several lists large
        s = hand_; hand_ = (hand_ + 1) % (int) owner_.size();
        if (const int64_t o = owner_[(size_t) s]; o >= 0) where_[o >> 32][(size_t) (o & 0xffffffff)] = -1;
        owner_[(size_t) s] = (int64_t) st << 32 | row; w[(size_t) row] = s;
        in.up[in.n_up++] = {src, d, pool0 + s};
    }
    used_[(size_t) s] = tick_;
    return s;
}
void Card::forget(int id, int st, int row) {
    auto & w = where_[id * 4 + st];
    if ((size_t) row >= w.size() || w[(size_t) row] < 0) return;
    owner_[(size_t) w[(size_t) row]] = -1; w[(size_t) row] = -1;
}
void Card::forget(int id) {
    for (int s = 0; s < 4; ++s) { keys_held[id][s] = 0; for (int32_t & x : where_[id * 4 + s]) if (x >= 0) owner_[(size_t) x] = -1, x = -1; }
}
void Card::forget_all() { for (auto & w : where_) std::fill(w.begin(), w.end(), -1); std::fill(owner_.begin(), owner_.end(), -1); for (auto & k : keys_held) for (int & x : k) x = 0; for (int & r : room_) r = 0; }

bool Card::rooms(const int * need, bool shared) {
    if (!shared) { key0[0] = 0; return need[0] <= plan.key_tokens; }
    bool fit = true; int sum = 0, n = 0;
    for (int i = 0; i < N_LANE; ++i) { fit = fit && need[i] <= room_[i]; sum += need[i]; n += need[i] > 0; }
    if (fit) return true;
    const int spare = (plan.key_tokens - sum) / std::max(1, n) - 2; if (spare < 0) return false;
    int at = 0;
    for (int i = 0; i < N_LANE; ++i) {
        const int r = need[i] ? (need[i] + spare + 1) & ~1 : 0; // without room: others write over its keys
        if (key0[i] != at || !r) { key0[i] = at; for (int & k : keys_held[i]) k = 0; }
        room_[i] = r; at += r;
    }
    return true;
}

} // namespace rx
