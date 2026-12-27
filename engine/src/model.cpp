#include "model.h"
#include <stdexcept>

namespace rx {

Rope rope_at(int64_t pos, bool yarn) {
    // factors per pair: angle = pos * f
    struct F { double f[2][ROT / 2]; F() {
        const double base = 160000.0, fs = 1.0 / 16, orig = 65536;
        const auto dim = [&](double b) { return ROT * std::log(orig / (b * 2 * M_PI)) / (2 * std::log(base)); };
        const double lo = std::floor(dim(32)), hi = std::ceil(dim(1));
        for (int i = 0; i < ROT / 2; ++i) {
            f[0][i] = std::pow(10000.0, -2.0 * i / ROT);
            const double r = 1 - std::min(1.0, std::max(0.0, (i - lo) / std::max(0.001, hi - lo)));
            f[1][i] = std::pow(base, -2.0 * i / ROT) * (fs * (1 - r) + r);
        }
    } };
    static const F k;
    Rope r;
    for (int i = 0; i < ROT / 2; ++i) { const double a = (double) pos * k.f[yarn][i]; r.c[i] = (float) std::cos(a); r.s[i] = (float) std::sin(a); }
    return r;
}

void engram_row(const char * table, uint64_t row, float * out) {
    static const struct T { float v[256]; T() {
        for (int x = 0; x < 256; ++x) {
            const int e = x >> 3 & 15, m = x & 7;
            const float a = e == 0 ? (float) m / 512.0f : std::ldexp(1.0f + (float) m / 8.0f, e - 7);
            v[x] = x & 128 ? -a : a;
        }
    } } t;
    const uint8_t * p = (const uint8_t *) table + row * (NG_KEY / 32 * 33);
    for (int b = 0; b < NG_KEY / 32; ++b, p += 33) {
        const float d = std::ldexp(1.0f, (int) p[0] - 127);
        for (int i = 0; i < 32; ++i) out[32 * b + i] = t.v[p[1 + i]] * d;
    }
}

void Model::alloc(Mat & m, int n, int rows, size_t stride) {
    if (rows % N_NODE) throw std::runtime_error("matrix rows do not split over the nodes");
    m.n = n; m.rows = rows; m.per_node = rows / N_NODE; m.stride = stride;
    for (int k = 0; k < N_NODE; ++k) m.p[k] = (char *) node_alloc(stride * (size_t) m.per_node, k, true);
    bytes += stride * (size_t) rows;
}

void Model::pack_q6(Mat & m, const Tensor & t, int n, int rows, int col0, int row0) {
    if (t.type != GT_Q6_K || n % 256 || col0 % 256) throw std::runtime_error(t.name + ": not a Q6_K matrix of this shape");
    alloc(m, n, rows, q6_row(n));
    const size_t src = (size_t) t.ne[0] / 256 * 210;
    pool_.run([&](int th) {
        const Range r = split(m.per_node, TPN, local_of(th));
        const int nd = node_of(th);
        for (int i = r.b; i < r.e; ++i) q6_pack_row(t.data + src * (size_t) (row0 + nd * m.per_node + i) + (size_t) col0 / 256 * 210, m.p[nd] + m.stride * (size_t) i, n);
    });
}

void Model::pack_q8(Mat & m, const float * s, int n, int rows) {
    alloc(m, n, rows, q8_row(n));
    pool_.run([&](int th) {
        const Range r = split(m.per_node, TPN, local_of(th));
        const int nd = node_of(th);
        for (int i = r.b; i < r.e; ++i) q8_pack_row(s + (size_t) n * (size_t) (nd * m.per_node + i), m.p[nd] + m.stride * (size_t) i, n);
    });
}

void Model::sub(const Gguf & g_, SubW & w, const std::string & p, const std::string & norm) {
    const float * fn = g_.get(p + "_fn.weight", GT_F32, S * E, MIX).as<float>();
    memcpy(w.scale, g_.get(p + "_scale.weight", GT_F32, 3, 1).data, sizeof w.scale);
    memcpy(w.base, g_.get(p + "_base.weight", GT_F32, MIX, 1).data, sizeof w.base);
    const float * nw = g_.get(norm, GT_F32, E, 1).as<float>();
    constexpr int C = E / N_THREAD, NC = E / N_NODE;
    for (int k = 0; k < N_NODE; ++k) { w.mix[k] = (MixPart *) node_alloc(sizeof(MixPart) * TPN, k); w.norm[k] = (float *) node_alloc(NC * 4, k); }
    pool_.run([&](int t) {
        const int nd = node_of(t), lo = local_of(t), c0 = slot_of(t) * C;
        MixPart & m = w.mix[nd][lo];
        for (int r = 0; r < MIX; ++r) {
            alignas(32) float v[S * C];
            for (int j = 0; j < S; ++j) memcpy(v + j * C, fn + (size_t) r * S * E + j * E + c0, C * 4);
            m.d[r] = to_i16(v, m.w[r], S * C);
        }
        memcpy(w.norm[nd] + lo * C, nw + c0, C * 4);
    });
}

void Model::layer(const Gguf & g, int i, int file_i) {
    LayerW & w = l[i];
    const std::string b = "blk." + std::to_string(file_i) + ".";
    const auto vec = [&](const std::string & n, float * d, int k) { memcpy(d, g.get(n, GT_F32, k, 1).data, (size_t) k * 4); };
    const ModelOpts & o = opt; const bool dr = i >= N_LAYER, whole = dr && !o.draft_split;
    sub(g, w.attn, b + "hc_attn", b + "attn_norm.weight");
    sub(g, w.ffn, b + "hc_ffn", b + "ffn_norm.weight");
    { // q_a and attn_kv as one matrix
        const Tensor & qa = g.get(b + "attn_q_a.weight", GT_Q6_K, E, QR), & kv = g.get(b + "attn_kv.weight", dr ? GT_Q8_0 : GT_Q6_K, E, D);
        alloc(w.qkv_a, E, dr ? QR : QR + D, q6_row(E));
        pool_.run([&](int t) {
            const Range r = split(w.qkv_a.per_node, TPN, local_of(t));
            for (int k = r.b; k < r.e; ++k) {
                const int row = node_of(t) * w.qkv_a.per_node + k;
                q6_pack_row((row < QR ? qa.data + (size_t) row * (E / 256 * 210) : kv.data + (size_t) (row - QR) * (E / 256 * 210)), w.qkv_a.p[node_of(t)] + w.qkv_a.stride * (size_t) k, E);
            }
        });
    }
    if (dr) { // Q8_0: per 32 weights an fp16 scale and 32 int8
        alloc(w.kv8, E, D, q8_row(E));
        const char * src = g.get(b + "attn_kv.weight").data;
        for (int r = 0; r < D; ++r) for (int z = 0; z < E / 32; ++z) {
            const char * q = src + ((size_t) r * (E / 32) + (size_t) z) * 34; char * row = w.kv8.p[r / (D / N_NODE)] + w.kv8.stride * (size_t) (r % (D / N_NODE));
            uint16_t h; memcpy(&h, q, 2); ((float *) row)[z] = f16_to_f32(h); memcpy(row + E / 32 * 4 + 32 * z, q + 2, 32);
        }
    }
    w.n_exp = dr ? DR_EXP : N_EXP; w.n_used = dr ? DR_USED : N_USED;
    for (int k = 0; k < 2; ++k) {
        const int cg = w.g[k].n = whole ? N_GRP : o.cpu_groups[k];
        if (k == 1 && cg == w.g[0].n) { w.g[1] = w.g[0]; break; }
        pack_q6(w.g[k].q_b, g.get(b + "attn_q_b.weight", GT_Q6_K, QR, N_HEAD * D), QR, cg * HEADS_PER_GRP * D);
        pack_q6(w.g[k].wo_a, g.get(b + "attn_output_a.weight", GT_Q6_K, GRP_IN, N_GRP * GRP_OUT), GRP_IN, cg * GRP_OUT);
        pack_q6(w.g[k].wo_b, g.get(b + "attn_output_b.weight", GT_Q6_K, N_GRP * GRP_OUT, E), cg * GRP_OUT, E);
    }
    vec(b + "attn_q_a_norm.weight", w.qr_norm, QR); vec(b + "attn_kv_a_norm.weight", w.kv_norm, D); vec(b + "attn_sinks.weight", w.sink, N_HEAD);
    if (is_kv_source(i)) {
        pack_q6(w.comp_kv, g.get(b + "attn_compressor_kv.weight"), E, D);
        if (ratio(i) == 2) pack_q6(w.comp_gate, g.get(b + "attn_compressor_gate.weight"), E, D);
        pack_q6(w.ix_k, g.get(b + "indexer.attn_k.weight"), D, IDX_D);
        vec(b + "attn_compressor_norm.weight", w.comp_norm, D); vec(b + "indexer.k_norm.weight", w.ixk_norm, IDX_D);
    }
    if (is_index_layer(i)) {
        pack_q6(w.ix_q, g.get(b + "indexer.attn_q_b.weight"), QR, IDX_H * IDX_D);
        pack_q6(w.ix_proj, g.get(b + "indexer.proj.weight"), E, IDX_H);
    }
    pack_q8(w.router, g.get(b + "ffn_gate_inp.weight", GT_F32, E, w.n_exp).as<float>(), E, w.n_exp);
    vec(b + "exp_probs_b.bias", w.bias, w.n_exp);
    const uint32_t et = dr ? GT_MXFP4 : GT_MXFP4_P;
    w.up = g.get(b + "ffn_up_exps.weight", et, E, FF, w.n_exp).data;
    w.gate = g.get(b + "ffn_gate_exps.weight", et, E, FF, w.n_exp).data;
    w.down = g.get(b + "ffn_down_exps.weight", et, FF, E, w.n_exp).data;
    pool_.run([&](int th) {
        const int nd = node_of(th);
        const Range er = split(w.n_exp, TPN, local_of(th));
        const size_t qu = fp4_row(E) * (size_t) (FF / N_NODE), qd = fp4_row(FF) * (size_t) (E / N_NODE);
        for (int e = er.b; e < er.e; ++e) {
            const char * pu = w.up + qu * (size_t) (N_NODE * e + nd);
            const char * pg = w.gate + qu * (size_t) (N_NODE * e + nd);
            const char * pd = w.down + qd * (size_t) (N_NODE * e + nd);
            w.up_pk[e][nd] = !dr && fp4_packed(pu, qu);
            w.gate_pk[e][nd] = !dr && fp4_packed(pg, qu);
            w.down_pk[e][nd] = !dr && fp4_packed(pd, qd);
            place_pages(pu, qu, nd);
            place_pages(pg, qu, nd);
            place_pages(pd, qd, nd);
        }
    });
    if (dr ? whole : i < o.cpu_shexp) {
        pack_q6(w.sh_up, g.get(b + "ffn_up_shexp.weight"), E, FF);
        pack_q6(w.sh_gate, g.get(b + "ffn_gate_shexp.weight"), E, FF);
        pack_q6(w.sh_down, g.get(b + "ffn_down_shexp.weight"), FF, E);
    }
}

Model::Model(const ModelOpts & o, Pool & pool) : opt(o), g_(o.target), pool_(pool) {
    const auto want = [&](const char * k, double v) { const std::string key = std::string("deepseek41.") + k; if (std::fabs(g_.num(key) - v) > 1e-9 * std::fabs(v) + 1e-12) throw std::runtime_error(key + " is not the value this engine is built for"); };
    want("block_count", N_LAYER); want("embedding_length", E); want("attention.head_count", N_HEAD); want("attention.key_length", D);
    want("expert_count", N_EXP); want("expert_used_count", N_USED); want("expert_feed_forward_length", FF); want("attention.sliding_window", WIN);
    want("attention.indexer.top_k", TOPK); want("hyper_connection.count", S); want("rope.scaling.factor", 16); want("expert_weights_scale", MOE_SCALE);
    { const auto cr = g_.nums("deepseek41.attention.compress_ratios"); for (int i = 0; i < N_LAYER; ++i) if ((int) cr[(size_t) i] != ratio(i)) throw std::runtime_error("unexpected compress_ratios"); }

    for (int i = 0; i < N_LAYER; ++i) layer(g_, i, i);
    engram_table = g_.get("per_layer_token_embd.weight").data;
    const auto mult = g_.u64s("deepseek41.ple.layer_multipliers"), prime = g_.u64s("deepseek41.ple.head_vocab_sizes"), off = g_.u64s("deepseek41.ple.head_offsets");
    for (double v : g_.nums("deepseek41.engram.token_map")) engram_map.push_back((int32_t) v);
    engram_pad = engram_map.at((size_t) g_.num("deepseek41.engram.pad_token_id"));
    for (int e = 0; e < 2; ++e) {
        EngramW & w = eg[e];
        memcpy(w.mult, &mult.at((size_t) 4 * e), sizeof w.mult);
        memcpy(w.prime, &prime.at((size_t) NG_COLS * e), sizeof w.prime);
        memcpy(w.offset, &off.at((size_t) NG_COLS * e), sizeof w.offset);
        const std::string b = "blk." + std::to_string(e ? 14 : 1) + ".";
        const float * gw = g_.get(b + "engram_gate.weight", GT_F32, E, S).as<float>();
        constexpr int NC = E / N_NODE;
        for (int k = 0; k < N_NODE; ++k) {
            w.gate[k] = (float *) node_alloc(S * NC * 4, k);
            for (int j = 0; j < S; ++j) memcpy(w.gate[k] + j * NC, gw + j * E + k * NC, NC * 4);
        }
        if (o.cpu_engram) {
            const Tensor & t = g_.get(b + "engram_kv.weight", GT_Q6_K, NG_IN, (S + 1) * E);
            alloc(w.kv, NG_IN, (S + 1) * E, q6_row(NG_IN));
            pool_.run([&](int th) {
                const Range r = split(NC, TPN, local_of(th));
                const int nd = node_of(th);
                for (int c = r.b; c < r.e; ++c) for (int j = 0; j <= S; ++j)
                    q6_pack_row(t.data + (size_t) (j * E + nd * NC + c) * (NG_IN / 256 * 210), w.kv.p[nd] + w.kv.stride * (size_t) ((S + 1) * c + j), NG_IN);
            });
        }
    }
    embd = g_.get("token_embd.weight", GT_BF16, E, N_VOCAB).as<uint16_t>();
    const float * on = g_.get("output_norm.weight", GT_F32, E, 1).as<float>();
    for (int k = 0; k < N_NODE; ++k) { out_norm[k] = (float *) node_alloc(E, k); memcpy(out_norm[k], on + k * (E / N_NODE), E); }
    if (!o.draft.empty()) {
        d_ = std::make_unique<Gguf>(o.draft);
        for (int i = 0; i < DR_LAYER; ++i) layer(*d_, N_LAYER + i, i);
        const Tensor & fc = d_->get("fc.weight", GT_Q6_K, DR_FEAT, E);
        pack_q6(dr_fc, fc, DR_FEAT, E);
        memcpy(dr_ctx_norm, d_->get("enc.output_norm.weight", GT_F32, E, 1).data, E * 4);
        const float * dn = d_->get("output_norm.weight", GT_F32, E, 1).as<float>();
        for (int k = 0; k < N_NODE; ++k) { dr_out_norm[k] = (float *) node_alloc(E, k); memcpy(dr_out_norm[k], dn + k * (E / N_NODE), E); }
        markov1 = d_->get("markov_w1.weight", GT_BF16, MARKOV, N_VOCAB).as<uint16_t>();
        conf = d_->get("conf_proj.weight", GT_F32, E + MARKOV, 1).as<float>();
        {
            double mx = -1e30;
            for (int tok = 0; tok < N_VOCAB; ++tok) {
                alignas(32) float v[MARKOV];
                for (int i = 0; i < MARKOV; i += 8) _mm256_store_ps(v + i, cvt_bf16(markov1 + (size_t) tok * MARKOV + i));
                double s = 0; for (int z = 0; z < MARKOV; ++z) s += (double) v[z] * conf[E + z];
                if (s > mx) mx = s;
            }
            conf_markov_max = (float) mx;
        }
        const uint16_t * m2 = d_->get("markov_w2.weight", GT_BF16, MARKOV, N_VOCAB).as<uint16_t>();
        std::vector<float> f((size_t) N_VOCAB * MARKOV);
        pool_.run([&](int t) { const Range r = split(N_VOCAB, N_THREAD, t); for (size_t i = (size_t) r.b * MARKOV; i < (size_t) r.e * MARKOV; i += 8) _mm256_storeu_ps(&f[i], cvt_bf16(m2 + i)); });
        pack_q8(markov2, f.data(), MARKOV, N_VOCAB);
    }
    const int rows = std::min(N_VOCAB, (int) (o.cpu_out * N_VOCAB / N_THREAD + 0.999f) * N_THREAD);
    pack_q6(out, g_.get("output.weight", GT_Q6_K, E, N_VOCAB), E, rows);
}

} // namespace rx
