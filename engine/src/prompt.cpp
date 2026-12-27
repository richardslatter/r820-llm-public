#include "prompt.h"
#include "gpack.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>

namespace rx {

constexpr int XG = E / 128, HG = FF / 128;              // groups of an expert's input, of its middle
constexpr int UB = FF / N_NODE / 32, DS = E / N_NODE / 32; // tasks of 32 rows: up and gate, down

struct Prompt::Job {
    std::atomic<int> inside{0}; std::atomic<unsigned> seq{~0u};
    std::function<void(int)> fn; int count = 0; std::atomic<int> next{0}, left{0}; // a plain loop, or:
    int l = 0, n = 0, np = 0; const PGroup * x = nullptr; float * y = nullptr;
    std::vector<int> ex, at, tok; std::vector<float> wt; // experts, their first pairs; the pairs
    struct Piece { int k, a, z; }; std::vector<Piece> pc; std::vector<int> bat; // pairs a..z of expert ex[k]; batches of pieces
    std::atomic<int> next1[N_NODE], left1{0}, next2[N_NODE], done2[N_NODE][DS]; int n1 = 0, n2 = 0;
    std::atomic<double> t0{0}; double t1 = 0, want = 0;
};

// ---- weights ----
static void q6_floats(const char * src, float * out) { // one block of 256
    const uint8_t * ql = (const uint8_t *) src, * qh = ql + 128; const int8_t * sc = (const int8_t *) src + 192; uint16_t h; memcpy(&h, src + 208, 2); const float d = f16_to_f32(h);
    const __m128i m4 = _mm_set1_epi8(15), m3 = _mm_set1_epi8(3), o = _mm_set1_epi8(32);
    for (int half = 0; half < 2; ++half) for (int c = 0; c < 4; ++c) for (int k = 0; k < 2; ++k, out += 16) {
        const __m128i l = _mm_loadu_si128((const __m128i *) (ql + 64 * half + 32 * (c & 1) + 16 * k)), t = _mm_loadu_si128((const __m128i *) (qh + 32 * half + 16 * k));
        const __m128i lo = _mm_and_si128(c < 2 ? l : _mm_srli_epi16(l, 4), m4), hi = _mm_and_si128(_mm_srl_epi16(t, _mm_cvtsi32_si128(2 * c)), m3);
        const __m128i q = _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hi, 4)), o);
        const __m256 s = _mm256_set1_ps(d * (float) *sc++);
        const auto f = [&](__m128i x) { return _mm256_mul_ps(s, _mm256_cvtepi32_ps(join(_mm_cvtepi8_epi32(x), _mm_cvtepi8_epi32(_mm_srli_si128(x, 4))))); };
        _mm256_storeu_ps(out, f(q)); _mm256_storeu_ps(out + 8, f(_mm_srli_si128(q, 8)));
    }
}
static void d4_pack(const Tensor & t, int n, int row, char * dst) {
    alignas(32) float v[256];
    for (int b = 0; b < n / 256; ++b, dst += 2 * D4 * 4) {
        const float * s = v;
        if (t.type == GT_Q6_K) q6_floats(t.data + (size_t) row * (size_t) (n / 256 * 210) + (size_t) b * 210, v); else s = t.as<float>() + (size_t) row * (size_t) n + b * 256;
        d4_put(s, dst); d4_put(s + 128, dst + D4 * 4);
    }
}

void Prompt::image() {
    const Gguf & g = e_.model().file();
    size_t total = 0; const PFfn f = p_ffn();
    for (int l = 0; l < N_LAYER; ++l) total += p_att(l).size + f.size;
    total += 2 * P_ENG;
    char * m = (char *) node_alloc(total, 1, true), * at = m;
    struct Mx { const Tensor * t; int n, rows; char * dst; }; std::vector<Mx> mx; struct Fl { const float * s; size_t n; char * dst; }; std::vector<Fl> fl; struct Fn { const float * s; float * dst; }; std::vector<Fn> fn;
    const auto mat = [&](const std::string & nm, int n, int rows, char * dst) { const Tensor & t = g.get(nm); if ((t.type != GT_Q6_K && t.type != GT_F32) || t.ne[0] != n || t.ne[1] != rows) throw std::runtime_error(nm + ": unexpected shape"); mx.push_back({&t, n, rows, dst}); return dst + d4_row(n) * (size_t) rows; };
    const auto vec = [&](const std::string & nm, size_t n, char * dst) { fl.push_back({g.get(nm).as<float>(), n, dst}); };
    for (int l = 0; l < N_LAYER; ++l) {
        const std::string b = "blk." + std::to_string(l) + "."; const PAtt a = p_att(l);
        char * p = att_[l] = at; at += a.size;
        fn.push_back({g.get(b + "hc_attn_fn.weight").as<float>(), (float *) (p + a.fn)});
        vec(b + "attn_norm.weight", E, p + a.nw); vec(b + "attn_q_a_norm.weight", QR, p + a.qn); vec(b + "attn_kv_a_norm.weight", D, p + a.kn); vec(b + "attn_sinks.weight", N_HEAD, p + a.sink);
        vec(b + "hc_attn_scale.weight", 3, p + a.hc); vec(b + "hc_attn_base.weight", MIX, p + a.hc + 12);
        char * k = mat(b + "attn_q_a.weight", E, QR, p + a.kv); k = mat(b + "attn_kv.weight", E, D, k);
        if (is_kv_source(l)) { k = mat(b + "attn_compressor_kv.weight", E, D, k); if (ratio(l) == 2) k = mat(b + "attn_compressor_gate.weight", E, D, k); vec(b + "attn_compressor_norm.weight", D, p + a.cn); vec(b + "indexer.k_norm.weight", IDX_D, p + a.ikn); mat(b + "indexer.attn_k.weight", D, IDX_D, p + a.ixk); }
        if (is_index_layer(l)) { mat(b + "indexer.proj.weight", E, IDX_H, k); mat(b + "indexer.attn_q_b.weight", QR, IDX_H * IDX_D, p + a.ixq); }
        mat(b + "attn_q_b.weight", QR, N_HEAD * D, p + a.qb); mat(b + "attn_output_a.weight", GRP_IN, N_GRP * GRP_OUT, p + a.woa); mat(b + "attn_output_b.weight", N_GRP * GRP_OUT, E, p + a.wob);
        p = ffn_[l] = at; at += f.size;
        fn.push_back({g.get(b + "hc_ffn_fn.weight").as<float>(), (float *) (p + f.fn)});
        vec(b + "ffn_norm.weight", E, p + f.nw); vec(b + "exp_probs_b.bias", N_EXP, p + f.bias); vec(b + "exp_probs_b_vl.bias", N_EXP, p + f.bias + N_EXP * 4); vec(b + "hc_ffn_scale.weight", 3, p + f.hc); vec(b + "hc_ffn_base.weight", MIX, p + f.hc + 12);
        mat(b + "ffn_gate_inp.weight", E, N_EXP, p + f.rt); k = mat(b + "ffn_up_shexp.weight", E, FF, p + f.ug); mat(b + "ffn_gate_shexp.weight", E, FF, k); mat(b + "ffn_down_shexp.weight", FF, E, p + f.down);
    }
    for (int e = 0; e < 2; ++e) { const std::string b = "blk." + std::to_string(e ? 14 : 1) + "."; eng_[e] = at; vec(b + "engram_gate.weight", (size_t) S * E, at); mat(b + "engram_kv.weight", NG_IN, (S + 1) * E, at + p_pad((size_t) S * E * 4)); at += P_ENG; }
    std::vector<int64_t> cum{0}; for (const Mx & x : mx) cum.push_back(cum.back() + (int64_t) x.rows * x.n);
    std::atomic<int64_t> next{0}; std::atomic<int> nf{0};
    e_.pool().run([&](int) {
        for (int i; (i = nf.fetch_add(1)) < (int) fn.size(); ) for (int k = 0; k < E / 32; ++k) for (int o = 0; o < MIX; ++o) for (int c = 0; c < 32; ++c) for (int j = 0; j < S; ++j) fn[(size_t) i].dst[((k * MIX + o) * 32 + c) * S + j] = fn[(size_t) i].s[(size_t) o * S * E + (size_t) j * E + (size_t) (k * 32 + c)];
        constexpr int64_t STEP = 1 << 20; // weights a turn
        for (int64_t a; (a = next.fetch_add(STEP)) < cum.back(); ) for (size_t i = 0; i < mx.size(); ++i) {
            const Mx & x = mx[i]; const int r0 = (int) std::clamp<int64_t>((a - cum[i] + x.n - 1) / x.n, 0, x.rows), r1 = (int) std::clamp<int64_t>((a + STEP - cum[i] + x.n - 1) / x.n, 0, x.rows);
            for (int r = r0; r < r1; ++r) d4_pack(*x.t, x.n, r, x.dst + d4_row(x.n) * (size_t) r);
        }
    });
    for (const Fl & x : fl) memcpy(x.dst, x.s, x.n * 4);
    if (!gpu_pin(m, (total + 4095) & ~(size_t) 4095)) throw std::runtime_error("cannot pin the prompt's weights");
}

Prompt::Prompt(Engine & e, const PromptOpts & o) : e_(e), o_(o) {
    if (!e.card()) return; // every prompt goes through decode steps
    nctx_ = e.conv().n_ctx;
    const char * err = nullptr;
    gpu_stop(e.card()->gpu());
    g_ = pg_open(e.card()->gpu(), e.card()->bytes, &err);
    if (!g_) throw std::runtime_error(std::string("prompt: ") + (err ? err : "no card"));
    image();
    packed_.assign((size_t) N_LAYER * N_EXP, 1); stat_.assign((size_t) N_LAYER * N_EXP, (float) N_USED / N_EXP);
    const Model & m = e.model();
    e.pool().run([&](int t) {
        for (int i = t; i < N_LAYER * N_EXP; i += N_THREAD) { const LayerW & w = m.l[i / N_EXP]; const int x = i % N_EXP; for (int k = 0; k < N_NODE; ++k) if (!fp4_rows(w.up, E, FF, x, k).packed || !fp4_rows(w.gate, E, FF, x, k).packed || !fp4_rows(w.down, FF, E, x, k).packed) packed_[(size_t) i] = 0; }
        for (int i = t; i < N_LAYER * 3 * N_EXP; i += N_THREAD) { // the page tables of the mapping
            const LayerW & w = m.l[i / (3 * N_EXP)]; const size_t n = fp4_row(E) * FF; const char * p = (i / N_EXP % 3 == 0 ? w.up : i / N_EXP % 3 == 1 ? w.gate : w.down) + (size_t) (i % N_EXP) * n;
            const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095; madvise((void *) a, (uintptr_t) p + n - a, 22 /* MADV_POPULATE_READ */);
        }
    });
    if (!o.prior.empty()) {
        std::ifstream in(o.prior); int l, n;
        while (in >> l >> n) { std::vector<double> c((size_t) n); double s = 0; for (double & x : c) { in >> x; s += x; } if (l >= 0 && l < N_LAYER && n == N_EXP && s > 0) for (int x = 0; x < N_EXP; ++x) stat_[(size_t) (l * N_EXP + x)] = (float) (c[(size_t) x] / s * N_USED); }
    }
    const auto pin = [](size_t n, int node) { void * p = gpu_pin_alloc(n, node); if (!p) throw std::runtime_error("no pinned memory"); return p; };
    for (int i = 0; i < NC; ++i) ring_[i] = (char *) pin(RING * PIECE_D, 1);
    constexpr size_t W = P_WAVE;
    for (Wave & w : w_) {
        w.job = std::make_unique<Job>();
        w.x = (char *) pin(W * XG * sizeof(PGroup), 1); w.y = (float *) pin(W * E * 4, 1); w.ids = (int *) pin(W * N_USED * 4, 1); w.wts = (float *) pin(W * N_USED * 4, 1);
        for (int i = 0; i < 2; ++i) { w.ptok[i] = (int *) pin(W * N_USED * 4, 1); w.pwt[i] = (float *) pin(W * N_USED * 4, 1); w.acts[i] = (int *) pin(W * d4_row(NG_IN), 1); }
        w.emb = (uint16_t *) pin(W * E * 2, 1);
    }
    pic_ = (uint8_t *) pin(2 * W, 1);
    par_ = std::make_unique<Job>();
    okv_ = (int16_t *) pin((size_t) N_LAYER * 2 * W * D * 2, 1); okvd_ = (float *) pin((size_t) N_LAYER * 2 * W * 4, 1);
    orow_ = (int16_t *) pin(4 * 2 * W * D * 2, 1); orowd_ = (float *) pin(4 * 2 * W * 4, 1); okey_ = (int16_t *) pin(4 * 2 * W * IDX_D * 2, 1); okeyd_ = (float *) pin(4 * 2 * W * 4, 1);
    osg_ = (float *) pin((size_t) 6 * P_LAST * 2 * D * 4, 1);
    for (int s = 0; s < 4; ++s) rd_[s] = (float *) pin((size_t) Conv::rows(s, nctx_) * 4 + 4096, 1);
    wd_ = (float *) pin((size_t) N_LAYER * WIN * 4, 1); of_ = (float *) pin((size_t) P_LAST * DR_FEAT * 4, 1); lastR_ = (float *) pin((size_t) (S * E + 8) * 4, 1);
    h_ = (PGroup *) node_alloc(W * N_USED * HG * sizeof(PGroup), -1, true);
    for (int k = 0; k < N_NODE; ++k) yl_[k] = (float *) node_alloc(W * (E / N_NODE) * 4, k, true);
    for (int t = 0; t < N_THREAD; ++t) tmp_[t] = (char *) node_alloc(1 << 18, node_of(t));
    for (Queue & q : fq_) q.q = std::make_unique<Fill[]>(NQ);
    sq_ = std::make_unique<Store[]>(NS);
    dims_ = (float *) pin((size_t) N_LAYER * D * 4, 1);
    for (int l = 0; l < N_LAYER; ++l) { // the norm's weights; a pair the rope turns gets one
        const float * k = m.l[l].kv_norm; float * g = dims_ + l * D; float mx = 0; for (int i = 0; i < D; ++i) mx = std::max(mx, std::fabs(k[i]));
        for (int i = 0; i < D; ++i) g[i] = std::max(1e-3f * mx, i < D - ROT ? std::fabs(k[i]) : std::max(std::fabs(k[i & ~1]), std::fabs(k[i | 1])));
    }
    logits_.resize(N_VOCAB); feats_.resize((size_t) P_LAST * DR_FEAT);
}
Prompt::~Prompt() { if (g_) { pg_ready(g_); gpu_first(e_.card()->gpu(), nullptr, nullptr); pg_close(g_); } } // the pinned memory goes with the process, as the engine's does

// ---- costs, ms; measured on this machine ----
double Prompt::cpu_cost(int c) const { return c ? std::max(0.18, 0.06 + 0.047 * c) : 0; }                   // an expert for c tokens on all threads
double Prompt::gpu_cost(int c) const {
    const int f = c / 128, r = c % 128;
    return 0.04 + 1.33 * f + (r > 96 ? 1.33 : r > 64 ? 1.11 : r > 32 ? 0.71 : r > 0 ? 0.40 : 0);
}
constexpr double MS_DENSE = 18;                         // a layer's dense weights: they go before the experts

// ---- threads ----
#define SPIN(cond) do { while (!(cond)) { if (quit_.load(std::memory_order_relaxed) < 0) throw std::runtime_error("prompt: stopped"); _mm_pause(); } } while (0)

void Prompt::post(Job & j) {
    const unsigned s = posted_.load();
    j.t0 = 0; order_[s & 7] = &j; j.seq = s; posted_.store(s + 1);
}
void Prompt::finish(Job & j) { // the job is done and no thread looks at it any more
    if (j.seq == ~0u) return;
    SPIN(j.left.load(std::memory_order_acquire) == 0);
    j.seq = ~0u; SPIN(j.inside == 0);
}
void Prompt::parallel(int n, const std::function<void(int)> & f) {
    Job & j = *par_; finish(j);
    j.fn = f; j.count = n; j.next = 0; j.left = n;
    if (n > 0) { post(j); finish(j); }
}

void Prompt::worker(int t) {
    const int nd = node_of(t); unsigned seen = 0;
    for (;;) {
        for (int i = 0; posted_.load(std::memory_order_acquire) == seen; ++i) { if (quit_) return; _mm_pause(); }
        Job & j = *order_[seen & 7].load(); const unsigned me = seen++;
        ++j.inside;
        if (j.seq == me) {
            if (j.fn) { for (int i; !quit_ && (i = j.next.fetch_add(1)) < j.count; ) { j.fn(i); --j.left; } }
            else {
                double z = 0; j.t0.compare_exchange_strong(z, now_ms());
                for (int k = 0; k < N_NODE; ++k) { const int s = (nd + k) % N_NODE; for (int i; !quit_ && (i = j.next1[s].fetch_add(1)) < j.n1; ) { upgate(j, s, i, tmp_[t]); --j.left1; } }
                while (j.left1.load(std::memory_order_acquire) > 0 && !quit_) _mm_pause();
                for (int k = 0; k < N_NODE; ++k) { const int s = (nd + k) % N_NODE; for (int i; !quit_ && (i = j.next2[s].fetch_add(1)) < j.n2; ) { down(j, s, i, tmp_[t]); if (--j.left == 0) j.t1 = now_ms(); } }
            }
        }
        --j.inside;
    }
}

void Prompt::upgate(Job & j, int nd, int i, char * tmp) { // 32 rows of up and gate of an expert for all its tokens
    const int k = i / UB, b = i % UB, e = j.ex[(size_t) k]; const LayerW & w = e_.model().l[j.l];
    const Fp4Rows up = fp4_rows(w.up, E, FF, e, nd), gt = fp4_rows(w.gate, E, FF, e, nd);
    float * u = (float *) tmp, * g = u + 64 * 32; const PGroup * a[64];
    for (int p = j.at[(size_t) k], z = j.at[(size_t) k + 1]; p < z; p += 64) {
        const int m = std::min(64, z - p);
        for (int q = 0; q < m; ++q) a[q] = j.x + (size_t) j.tok[(size_t) (p + q)] * XG;
        fp4_many(up, b * 32, 32, E, a, m, u, 32); fp4_many(gt, b * 32, 32, E, a, m, g, 32);
        const __m256 hi = _mm256_set1_ps(CLAMP), lo = _mm256_set1_ps(-CLAMP);
        for (int q = 0; q < m; ++q) {
            alignas(32) float v[32];
            for (int c = 0; c < 32; c += 8) _mm256_store_ps(v + c, _mm256_mul_ps(vsilu(_mm256_min_ps(_mm256_loadu_ps(g + q * 32 + c), hi)), _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_loadu_ps(u + q * 32 + c)))));
            pgroup_put(h_ + (size_t) (p + q) * HG, nd * UB + b, v);
        }
    }
}
void Prompt::down(Job & j, int nd, int i, char * tmp) { // 32 columns of the output for a batch of pairs
    const int b = i / DS, s = i % DS; const LayerW & w = e_.model().l[j.l];
    while (j.done2[nd][s].load(std::memory_order_acquire) != b && !quit_) _mm_pause(); // the batch before this one adds to the same columns
    float * y = yl_[nd] + (size_t) s * (size_t) j.n * 32, * o = (float *) tmp; const PGroup * a[64];
    if (b == 0) memset(y, 0, (size_t) j.n * 128);
    for (int q = j.bat[(size_t) b]; q < j.bat[(size_t) b + 1]; ++q) {
        const Job::Piece & c = j.pc[(size_t) q]; const int m = c.z - c.a;
        for (int z = 0; z < m; ++z) a[z] = h_ + (size_t) (c.a + z) * HG;
        fp4_many(fp4_rows(w.down, FF, E, j.ex[(size_t) c.k], nd), s * 32, 32, FF, a, m, o, 32);
        for (int z = 0; z < m; ++z) mad1(o + z * 32, j.wt[(size_t) (c.a + z)], 32, y + (size_t) j.tok[(size_t) (c.a + z)] * 32);
    }
    if (b + 2 == (int) j.bat.size()) { // done: to the card's node
        float * d = j.y + (size_t) (nd * DS + s) * (size_t) j.n * 32;
        for (size_t z = 0; z < (size_t) j.n * 32; z += 8) _mm256_stream_ps(d + z, _mm256_load_ps(y + z));
        _mm_sfence();
    }
    j.done2[nd][s].store(b + 1, std::memory_order_release);
}

static void piece(char * d, const char * s, size_t n) { // plain stores: they stay in the card node's reach, and beat streaming ones from other nodes
    for (size_t i = 0; i < n; i += 64) {
        _mm_prefetch(s + i + 512, _MM_HINT_T0);
        const __m128i a = _mm_loadu_si128((const __m128i *) (s + i)), b = _mm_loadu_si128((const __m128i *) (s + i + 16)), c = _mm_loadu_si128((const __m128i *) (s + i + 32)), e = _mm_loadu_si128((const __m128i *) (s + i + 48));
        _mm_store_si128((__m128i *) (d + i), a); _mm_store_si128((__m128i *) (d + i + 16), b); _mm_store_si128((__m128i *) (d + i + 32), c); _mm_store_si128((__m128i *) (d + i + 48), e);
    }
}
void Prompt::copier(int t) { // brings experts to the card and the card's rows to this node
    const int nd = node_of(t), c = t - (N_THREAD - NC), part = c / N_NODE, parts = NC / N_NODE; unsigned f[2] = {}, s = 0; int r = 0; bool used[RING] = {};
    pg_bind(g_);
    const auto stores = [&] {
        if (part) return; // one a node
        while (s != shead_.load(std::memory_order_acquire)) {
            Store & q = sq_[s % NS];
            if (!pg_done(g_, q.mark)) return;
            Conv & cv = e_.conv();
            if (q.kind == 0) for (int i = 0; i < q.n; ) { const int64_t p = q.base + i; const int m = std::min(q.n - i, Engine::RING - (int) (p % Engine::RING)); memcpy(e_.win(nd, q.at, p), q.src + (size_t) i * D, (size_t) m * D * 2); memcpy(&e_.win_d(nd, q.at, p), q.d + i, (size_t) m * 4); i += m; }
            else if (q.kind == 1) { memcpy(cv.row[nd][q.at] + (size_t) q.base * D, q.src, (size_t) q.n * D * 2); memcpy(cv.row_d[nd][q.at] + q.base, q.d, (size_t) q.n * 4); }
            else if (nd == q.at) { memcpy(cv.key[q.at] + (size_t) q.base * IDX_D, q.src, (size_t) q.n * IDX_D * 2); memcpy(cv.key_d[q.at] + q.base, q.d, (size_t) q.n * 4); }
            --q.left; ++s;
        }
    };
    const auto idle = [&] { stores(); _mm_pause(); };
    while (!quit_) {
        stores();
        int u = -1; // the queue to serve: the first that has something to do
        for (int i = 0; i < 2 && u < 0; ++i) while (f[i] != fq_[i].head.load(std::memory_order_acquire)) { if (fq_[i].q[f[i] % NQ].state != 2) { u = i; break; } ++f[i]; }
        if (u < 0) { _mm_pause(); continue; }
        Fill & q = fq_[u].q[f[u] % NQ];
        if (int st = 0; q.state == 0) {
            if (!pg_done(g_, q.mark)) { idle(); continue; } // its slot's last user is not through
            if (!q.state.compare_exchange_strong(st, 1) && st == 2) { ++f[u]; continue; }
        }
        const LayerW & w = e_.model().l[q.l]; const size_t at = (size_t) q.slot * P_SLOT; double t0 = now_ms();
        for (int m = 0; m < 3; ++m) {
            const Fp4Rows x = m < 2 ? fp4_rows(m ? w.gate : w.up, E, FF, q.e, nd) : fp4_rows(w.down, FF, E, q.e, nd); const size_t all = m < 2 ? PIECE : PIECE_D, n = all / (size_t) parts;
            const int k = c * RING + r; for (bool mv; (mv = pg_weights_move(g_)) || (used[r] && !pg_fill_free(g_, k)); ) { const double x = mv ? now_ms() : 0; idle(); if (mv) t0 += now_ms() - x; if (quit_) return; }
            char * d = ring_[c] + (size_t) r * PIECE_D; piece(d, x.p + n * (size_t) part, n);
            pg_fill(g_, at + (m == 0 ? 0 : m == 1 ? PIECE * N_NODE : 2 * PIECE * N_NODE) + (size_t) nd * all + n * (size_t) part, d, n, k);
            used[r] = true; r = (r + 1) % RING;
        }
        if (q.left.fetch_sub(1) == 1) { ++times.fills; pg_filled(g_, q.slot); q.state.store(3, std::memory_order_release); }
        ++f[u]; if (c == 0) fill_ms_ = fill_ms_ + 0.1 * (now_ms() - t0 - fill_ms_);
    }
}

void Prompt::store(int kind, int at, int base, int n, const int16_t * src, const float * d) {
    if (n < 1) return;
    const unsigned h = shead_; Store & s = sq_[h % NS]; SPIN(s.left == 0);
    s.mark = last_kv_; s.kind = kind; s.at = at; s.base = base; s.n = n; s.src = src; s.d = d; s.left = N_NODE;
    shead_.store(h + 1, std::memory_order_release);
}
void Prompt::flush_stores() { for (int i = 0; i < NS; ++i) SPIN(sq_[i].left == 0); }

// ---- planning ----
void Prompt::ask(int u, int half, int l, int e, int slot, int mark) {
    Queue & Q = fq_[u]; const unsigned h = Q.head; Fill & q = Q.q[h % NQ];
    q.l = l; q.e = e; q.slot = slot; q.mark = mark; q.left = NC; q.state = 0; have_[half][e] = &q;
    Q.head.store(h + 1, std::memory_order_release);
}
static double guess(int n) { return 45 + 0.11 * n; }       // ms a step of n tokens takes, about
void Prompt::want(int k) { // the experts step k will probably use, most used first
    const int half = k & 1, H = slots_ / 2;
    for (Fill *& q : have_[half]) { if (q) { int z = 0; q->state.compare_exchange_strong(z, 2); } q = nullptr; }
    spare_[half] = 0; mark_[half] = pg_mark(g_);
    if (k >= n_steps_ || H < 1) return;
    const int l = steps_[(size_t) k].l, n = steps_[(size_t) k].n; const float * f = &stat_[(size_t) l * N_EXP];
    std::vector<int> o; for (int e = 0; e < N_EXP; ++e) if (packed_[(size_t) (l * N_EXP + e)] && f[e] * (float) n >= o_.worth) o.push_back(e);
    std::sort(o.begin(), o.end(), [&](int a, int b) { return f[a] > f[b]; });
    const double ms = t_step_ > 0 ? // what the bus has beside the dense weights
        t_step_ * guess(n) / guess(n_step_) : guess(n);
    const int m = std::min({H - std::min(SPARE, H / 2), (int) o.size(), std::max(4, (int) ((ms - MS_DENSE) / fill_ms_))});
    for (int i = 0; i < m; ++i) ask(1, half, l, o[(size_t) i], half * H + i, mark_[half]);
}

void Prompt::plan(Wave & w, int l, int half, bool last) {
    const int n = w.in.n, H = slots_ / 2; int cnt[N_EXP] = {}, at[N_EXP + 1];
    for (int i = 0; i < n * N_USED; ++i) ++cnt[w.ids[i]];
    { float * f = &stat_[(size_t) l * N_EXP]; const float a = (float) n / (float) (n + 400); for (int e = 0; e < N_EXP; ++e) f[e] += a * ((float) cnt[e] / (float) n - f[e]); }
    // The card takes the busiest experts until both would end together: those it has, then those that can still come in time.
    std::vector<int> o; for (int e = 0; e < N_EXP; ++e) if (cnt[e] && packed_[(size_t) (l * N_EXP + e)]) o.push_back(e);
    std::sort(o.begin(), o.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    const double fill = fill_ms_, shexp = 0.0085 * n + 0.3, tg0 = nw_ > 1 ? d_tok_ * n + corr_ : shexp;
    double tc = 0, tg = tg0, bus = last && l + 1 < N_LAYER ? MS_DENSE : 0; for (int e = 0; e < N_EXP; ++e) tc += cpu_cost(cnt[e]);
    std::vector<int> ready, late; std::vector<char> on(N_EXP, 0);
    for (int pass = 0; pass < 2; ++pass) for (int e : o) {
        const Fill * q = have_[half][e]; const int st = q ? q->state.load() : 2; if (on[(size_t) e] || (pass == 0) != (st == 3)) continue;
        const double g = gpu_cost(cnt[e]), c = cpu_cost(cnt[e]); double end = tg + g;
        if (pass) {
            if (st == 2 && spare_[half] >= std::min(SPARE, H / 2)) continue;
            end = std::max(end, tg0 - shexp + bus + fill + g); // counted from now; the card is at the shared expert
        }
        if (std::max(end, tc - c) >= std::max(tg, tc)) continue;
        tg = end; tc -= c; on[(size_t) e] = 1; (pass ? late : ready).push_back(e);
        if (pass) { bus += fill; if (st != 1) { // to the front
            const int slot = st == 0 ? q->slot : half * H + H - 1 - spare_[half]++; int z = 0;
            if (st == 0 && !have_[half][e]->state.compare_exchange_strong(z, 2)) continue; // started just now
            ask(0, half, l, e, slot, mark_[half]); } }
    }
    if (last) for (int e = 0; e < N_EXP; ++e) if (Fill * q = have_[half][e]; q && !on[(size_t) e]) { int z = 0; q->state.compare_exchange_strong(z, 2); }
    // the CPU's job
    Job & j = *w.job; finish(j);
    j.fn = nullptr; j.l = l; j.n = n; j.x = (const PGroup *) w.x; j.y = w.y; j.want = tc;
    j.ex.clear(); j.at.clear(); j.pc.clear(); j.bat.assign(1, 0);
    int np = 0, in = 0;
    for (int e = 0; e < N_EXP; ++e) if (cnt[e] && !on[(size_t) e]) {
        j.ex.push_back(e); j.at.push_back(np); at[e] = np;
        for (int a = np; a < np + cnt[e]; ) { const int z = std::min(np + cnt[e], a + 64 - in); j.pc.push_back({(int) j.ex.size() - 1, a, z}); in += z - a; a = z; if (in >= 48) { j.bat.push_back((int) j.pc.size()); in = 0; } }
        np += cnt[e];
    }
    if (in) j.bat.push_back((int) j.pc.size());
    j.at.push_back(np); j.np = np; j.tok.resize((size_t) np); j.wt.resize((size_t) np);
    n_ready_ = (int) ready.size(); n_late_ = (int) late.size();
    int gp = 0; ready.insert(ready.end(), late.begin(), late.end());
    std::vector<int> gat; for (int e : ready) { at[e] = gp; gat.push_back(gp); gp += cnt[e]; }
    int * gt = w.ptok[l & 1]; float * gw = w.pwt[l & 1];
    for (int t = 0; t < n; ++t) for (int i = 0; i < N_USED; ++i) {
        const int e = w.ids[t * N_USED + i], q = at[e]++; const float v = w.wts[t * N_USED + i];
        if (on[(size_t) e]) { gt[q] = t; gw[q] = v; } else { j.tok[(size_t) q] = t; j.wt[(size_t) q] = v; }
    }
    w.cpu = np > 0;
    if (np) {
        j.n1 = (int) j.ex.size() * UB; j.n2 = ((int) j.bat.size() - 1) * DS;
        for (int k = 0; k < N_NODE; ++k) { j.next1[k] = 0; j.next2[k] = 0; for (auto & d : j.done2[k]) d = 0; }
        j.left1 = j.n1 * N_NODE; j.left = j.n2 * N_NODE;
        post(j);
    }
    pg_pairs(g_, w.in.w, gt, gw, gp); t_plan_ = now_ms();
    for (size_t i = 0; i < ready.size(); ++i) {
        const Fill & q = *have_[half][ready[i]];
        SPIN(q.state.load(std::memory_order_acquire) == 3);
        pg_use(g_, q.slot); pg_expert(g_, w.in, q.slot, gat[i], cnt[ready[i]]);
    }
    times.pairs_cpu += np; times.pairs_gpu += gp; times.used += (int64_t) ready.size();
}

void Prompt::finish_cpu(Wave & w) { // the host's share of the last experts goes to the card
    if (!w.cpu) return;
    Job & j = *w.job; const double a = now_ms(); double idle = 0; bool late = false; const int m = pg_mark(g_);
    while (j.left.load(std::memory_order_acquire) > 0) { if (!late && pg_done(g_, m)) { late = true; idle = now_ms(); } if (quit_) throw std::runtime_error("prompt: stopped"); _mm_pause(); }
    const double b = now_ms(); finish(j);
    if (o_.prof == 3) printf("        cpu ran %7.1f to %7.1f, card idle from %7.1f, seen %7.1f\n", j.t0.load() - t_read_, j.t1 - t_read_, late ? idle - t_read_ : 0.0, b - t_read_);
    const double gi = late ? b - idle : 0, ci = t_cpu_end_ > 0 ? std::clamp(j.t0.load() - t_cpu_end_, 0.0, 200.0) : 0; // who waited for whom
    if (nw_ > 1) corr_ = std::clamp(corr_ + 0.25 * (ci - gi), -0.6 * d_tok_ * w.in.n, 0.6 * d_tok_ * w.in.n);
    times.cpu_busy += j.t1 - j.t0; times.cpu_wait += ci; times.gpu_wait += gi; t_cpu_end_ = j.t1; (void) a;
    pg_host_y(g_, w.in, w.y);
}

// ---- the layers ----
void Prompt::pin_rows(int n) { // as Engine::card_begin does
    Conv & cv = e_.conv(); constexpr int CHUNK = 8192;
    for (int s = 0; s < 4; ++s) {
        while (cv.pinned[s] < std::min(Conv::rows(s, n) + 8, Conv::rows(s, cv.n_ctx))) { if (!gpu_pin(cv.row[1][s] + (size_t) cv.pinned[s] * D, (size_t) CHUNK * D * 2)) throw std::runtime_error("cannot pin K rows"); cv.pinned[s] += CHUNK; }
        while (cv.kpinned[s] < std::min(Conv::rows(s, n) + 8, Conv::rows(s, cv.n_ctx))) { const size_t a = (size_t) cv.kpinned[s]; if (!gpu_pin(cv.key[s] + a * IDX_D, (size_t) CHUNK * IDX_D * 2) || !gpu_pin(cv.key_d[s] + a, (size_t) CHUNK * 4)) throw std::runtime_error("cannot pin index keys"); cv.kpinned[s] += CHUNK; }
    }
}
void Prompt::load_rows(int s, int n) {
    if (n < 1) return;
    const Conv & cv = e_.conv(); memcpy(rd_[s], cv.row_d[1][s], (size_t) n * 4);
    pg_rows(g_, n, cv.row[1][s], rd_[s]); pg_keys(g_, n, cv.key[s], cv.key_d[s]);
}

void Prompt::att_in(Wave & w, int l) { // the streams take layer l-1's output, then the attention's input is made
    const PWaveIn & in = w.in; finish_cpu(w);
    if (nw_ > 1 && w.m1 >= 0) if (const double d = pg_ms(g_, w.m0, w.m1); d > 0) d_tok_ += 0.3 * (d / in.n - d_tok_); // the card's time for everything but experts
    w.m0 = pg_mark(g_); w.m1 = -1;
    if (const int e = engram_slot(l); e >= 0) { if (l) pg_att_in(g_, in, l, true, w.cpu, false); pg_engram(g_, in, w.acts[e], pic_ + (in.p0 - pair_)); pg_att_in(g_, in, l, false, false, true); }
    else pg_att_in(g_, in, l, l > 0, w.cpu, true);
    w.cpu = false;
    if (const int a = std::max(0, end_ - n_feat_ - in.p0); l > DR_FROM && l <= DR_FROM + 3 && a < in.n) pg_features(g_, in, a, of_ + (size_t) (in.p0 + a - (end_ - n_feat_)) * DR_FEAT + (size_t) (l - DR_FROM - 1) * E, DR_FEAT); // what layer l-1 left
    if (trace) trace("att_in", l, in);
}

// Before a decoder layer: tokens it does not need go, and two waves of very different length are made equal. The latter needs
// both at the start of the layer's attention, so the CPU's share of the last layer is waited for; true: they are there now.
bool Prompt::relay(int l, bool started) {
    const int f = from(l), mid = w_[nw_ - 1].in.p0, total = end_ - std::max(f, w_[0].in.p0), a = nw_ > 1 ? std::max(0, mid - std::max(f, w_[0].in.p0)) : 0;
    const bool even = o_.waves > 1 && two_ && total >= 400 && (nw_ == 1 || a * 100 < total * (started ? 45 : 25)), less = f > w_[0].in.p0;
    if (!even && !less) return started;
    if (!started) for (int i = 0; i < nw_; ++i) att_in(w_[i], l);
    const auto drop = [&](Wave & w) { if (const int k = f - w.in.p0; k > 0) { pg_drop(g_, w.in.w, k); w.in.p0 += k; w.in.n -= k; } };
    if (nw_ > 1 && a == 0) { std::swap(w_[0], w_[1]); nw_ = 1; } // the first wave is through
    for (int i = 0; i < nw_; ++i) drop(w_[i]);
    if (even) {
        if (nw_ == 1) { std::swap(w_[0], w_[1]); w_[0].in = {w_[1].in.w ^ 1, 0, w_[1].in.p0, pair_}; w_[0].cpu = false; }
        if (const int m = total / 2 - a; pg_relay(g_, w_[0].in.w, a, w_[1].in.w, m)) { w_[0].in.n = a + m; w_[1].in.p0 += m; w_[1].in.n -= m; nw_ = 2; w_[0].m1 = w_[1].m1 = -1; }
        else if (nw_ == 1) std::swap(w_[0], w_[1]);
    }
    return true;
}

// started: the waves are already at this layer's attention, and the rows of a source layer are made. ends: nothing of these
// waves runs after this layer
void Prompt::layer(const Step & s, int k, bool started, bool ends) {
    const int l = s.l, half = k & 1, st = ratio(l) ? source_slot(kv_source(l)) : 0, r = ratio(l);
    const int lo = l < DEC_FIRST ? e_.enc_lo_ : o_.replay && from(l) > base_ ? from(l) : e_.dec_lo_;
    if (pair_ > 0) pg_window_kept(g_, l);
    if (is_kv_source(l) && !started) load_rows(st, Conv::rows(st, pair_));
    for (int i = 0; i < nw_; ++i) {
        Wave & w = w_[i]; const PWaveIn & in = w.in; const bool last = i == nw_ - 1; const int o = in.p0 - pair_;
        if (alive_ && *alive_ && !(*alive_)()) throw Left{};
        if (started) w.m0 = pg_mark(g_); else att_in(w, l);
        PKvOut out{}; const bool src = is_kv_source(l) && !started;
        { out.kv = okv_ + ((size_t) l * 2 * P_WAVE + (size_t) o) * D; out.kvd = okvd_ + (size_t) l * 2 * P_WAVE + o; }
        const int b0 = r ? in.p0 / r : 0, nb = r ? (in.p0 + in.n) / r - b0 : 0, bo = r ? b0 - pair_ / r : 0;
        if (src) {
            out.row = orow_ + ((size_t) st * 2 * P_WAVE + (size_t) bo) * D; out.rowd = orowd_ + (size_t) st * 2 * P_WAVE + bo; out.key = okey_ + ((size_t) st * 2 * P_WAVE + (size_t) bo) * IDX_D; out.keyd = okeyd_ + (size_t) st * 2 * P_WAVE + bo;
            if (r == 2 && last) { out.sg = osg_ + (size_t) st * P_LAST * 2 * D; out.sg_from = std::max(0, in.n - P_LAST); }
            if (r == 2 && (in.p0 & 1)) { float * pd = osg_ + (size_t) (3 + st) * P_LAST * 2 * D; memcpy(pd, e_.pool_in(st, in.p0 - 1, 0), (size_t) 2 * D * 4); pg_pend(g_, pd); }
        }
        pg_kv(g_, in, l, out, false); last_kv_ = pg_mark(g_);
        store(0, l, in.p0, in.n, out.kv, out.kvd);
        if (src) { store(1, st, b0, nb, out.row, out.rowd); store(2, st, b0, nb, out.key, out.keyd); }
        if (trace) trace("kv", l, in);
        if (l >= DEC_FIRST) if (const int c = std::min(in.n, out_from(l) - in.p0); c > 0) { // these only had to leave their rows
            pg_drop(g_, in.w, c); w.in.p0 += c; w.in.n -= c;
            if (!w.in.n) continue;
        }
        if (is_index_layer(l)) { pg_pick(g_, in, l); if (trace) trace("pick", l, in); }
        pg_attend(g_, in, l, lo);
        if (trace) trace("attend", l, in);
        const bool more = k + 1 < n_steps_; const int nl = more ? steps_[(size_t) k + 1].l : -1;
        if (last) {
            if (more && engram_slot(nl) >= 0) pg_eng_weights(g_, eng_[engram_slot(nl)], P_ENG);
            pg_window_keep(g_, l, WIN + in.p0 - pair_ + in.n);
            if (l == DEC_FIRST - 1 && ends) pg_att_weights(g_, att_[DEC_FIRST], p_att(DEC_FIRST).size); // for the rows every token leaves
            else if (more) pg_att_weights(g_, att_[nl], p_att(nl).size);
        }
        pg_ffn_in(g_, in, pics(in), w.x, w.ids, w.wts);
        const int m = pg_mark(g_);
        if (trace) trace("ffn_in", l, in);
        pg_shexp(g_, in);
        if (last && more) pg_ffn_weights(g_, ffn_[nl], p_ffn().size);
        w.m1 = pg_mark(g_);
        const double q1 = now_ms(); SPIN(pg_done(g_, m)); const double q2 = now_ms();
        float wt[4] = {}; if (o_.prof == 3) { pg_way(g_, 0, wt); pg_way(g_, 1, wt + 2); }
        plan(w, l, half, last);
        if (o_.prof == 3) printf("%2d.%d queued %7.1f routed %7.1f planned %7.1f late in %7.1f | cpu %d pairs, predicted %.1f | card %d experts, %d late | fill %.2f | att %.1f + %.1f, ffn %.1f + %.1f\n", l, i, q1 - t_read_, q2 - t_read_, t_plan_ - t_read_, now_ms() - t_read_, w.job->np, w.job->want, n_ready_ + n_late_, n_late_, fill_ms_.load(), wt[0], wt[1], wt[2], wt[3]);
        if (trace) { finish_cpu(w); trace("ffn", l, in); }
    }
    if (nw_ > 1 && !w_[0].in.n) { std::swap(w_[0], w_[1]); nw_ = 1; }
    want(k + 2);
    const double now = now_ms(); if (t_last_ > 0 && k > 0) { t_step_ = now - t_last_; n_step_ = s.n; } t_last_ = now;
}

void Prompt::keep_pend(int end, int n) { // the pooling inputs of the last n tokens before `end`
    for (int s = 0; s < 3; ++s) for (int i = 0; i < n; ++i) memcpy(e_.pool_in(s, end - n + i, 0), osg_ + ((size_t) s * P_LAST + (size_t) i) * 2 * D, (size_t) 2 * D * 4);
}

// Where the waves start: whole tiles of 128 if they are long, and at even positions, so that no pooled pair is cut.
std::vector<int> Prompt::cuts(int n, bool odd, const PromptOpts & o) {
    std::vector<int> cut{0};
    const int N = n + odd, a = std::min(o.batch, N) >= 512 ? 128 : 2, most = std::min(o.batch, P_WAVE) / a * a, nw = o.waves > 1 && n >= o.pair_from ? 2 : 1, k = nw * ((N + nw * most - 1) / (nw * most)), b = N / k >= 512 ? a : 2;
    for (int i = 1; i < k; ++i) { // rounded down, but never so far that the waves after it would have to hold more than `most`
        const int c = std::max((int) ((int64_t) N * i / k) / b * b, (N - (k - i) * most + b - 1) / b * b) - odd; if (c > cut.back() && c < n) cut.push_back(c);
    }
    cut.push_back(n);
    return cut;
}

void Prompt::look(Picture & p) {
    const int n = p.vh * p.vw, side = std::max(p.vh, p.vw); float * x = (float *) okv_; uint16_t * out = (uint16_t *) orow_; // free between reads
    static_assert((size_t) N_LAYER * 2 * P_WAVE * D * 2 >= (size_t) V_MOST * V_W * 4 && (size_t) 4 * 2 * P_WAVE * D >= (size_t) V_TOKENS * E && 6 * P_LAST * 2 * D >= V_TOKENS / 2 * V_JOIN * 32 * 4);
    parallel(n, [&](int t) { vision->first_row(p, t, x + (size_t) t * V_W); }); Vision::turns(side, osg_);
    pg_pic_begin(g_, vision->weights(), x, osg_, p.vh, p.vw);
    for (int l = 0; l < V_LAYER; ++l) { pg_pic_layer(g_, l); const int m = pg_mark(g_); SPIN(pg_done(g_, m)); if (alive_ && *alive_ && !(*alive_)()) throw Left{}; }
    pg_pic_end(g_, out); pg_sync(g_);
    vision->finish(p, out); p.rgb = {};
}
const uint16_t * Prompt::row(int pos) const {
    const int32_t t = e_.conv().tok[(size_t) pos]; if (t >= 0) return e_.model().embd + (size_t) t * E;
    size_t i = 0; while (pos >= (*pictures)[i].at + (*pictures)[i].p->tokens()) ++i;
    return (*pictures)[i].p->rows.data() + (size_t) (pos - (*pictures)[i].at) * E;
}

void Prompt::drive(const int32_t * tok, int n, const std::function<bool(int)> & progress) {
    if (pictures) for (const PictureAt & a : *pictures) if (a.p->rows.empty() && a.at < e_.n() && a.at + a.p->tokens() > e_.n() - n) look(*a.p);
    const int P = e_.n() - n; const std::vector<int32_t> & hist = e_.conv().tok; const Model & m = e_.model();
    const bool whole = !o_.replay; const int top = whole ? N_LAYER : DEC_FIRST;
    const std::vector<int> cut = cuts(n, P & 1, o_);
    const int waves = (int) cut.size() - 1; int most = 0; for (int i = 0; i < waves; ++i) most = std::max(most, cut[(size_t) i + 1] - cut[(size_t) i]);
    nw_ = waves > 1 && o_.waves > 1 && n >= o_.pair_from ? 2 : 1;
    if (most > P_WAVE || waves % nw_) throw std::runtime_error("prompt: a batch of " + std::to_string(most) + " tokens"); // the buffers hold P_WAVE
    int steps_n = 0; for (int i = 0; i < waves; i += nw_) steps_n = std::max(steps_n, cut[(size_t) std::min(i + nw_, waves)] - cut[(size_t) i]);
    PgConf c{}; c.waves = nw_; c.n = most; c.rows = P + n; c.keys = P + n; c.engram = true; c.dims = dims_; c.slots = std::min(o_.slots, 2 * (SPARE + 8 + (int) (guess(steps_n) / fill_ms_)));
    slots_ = pg_begin(g_, c); if (slots_ < 0) throw std::runtime_error("prompt: the card has no room for this context");
    pin_rows(P + n); two_ = nw_ > 1; base_ = P;
    const auto tail_steps = [&](int end, int have) { // of the last pair
        end_ = end; pair_ = end - have; n_feat_ = std::min({end - P, P_LAST, end - from(N_LAYER - 1)}); if (!whole) for (int l = DEC_FIRST; l < N_LAYER; ++l) steps_.push_back({l, end - out_from(l)}); n_steps_ = (int) steps_.size(); };
    corr_ = 0; t_cpu_end_ = 0;
    steps_.clear(); for (int i = 0; i < waves; i += nw_) for (int l = 0; l < top; ++l) steps_.push_back({l, cut[(size_t) std::min(i + nw_, waves)] - cut[(size_t) i]});
    tail_steps(P + n, n - cut[(size_t) (waves - nw_)]);
    for (auto & h : have_) for (Fill *& q : h) q = nullptr;
    t_step_ = 0; t_last_ = 0; want(0); want(1);
    pg_att_weights(g_, att_[0], p_att(0).size); pg_ffn_weights(g_, ffn_[0], p_ffn().size);
    if (P > 0) for (int l = 0; l < N_LAYER; ++l) { const int lo = std::max({0, P - (WIN - 1), l < DEC_FIRST ? e_.enc_lo_ : e_.dec_lo_}), q = P - lo; for (int i = 0; i < q; ++i) wd_[l * WIN + i] = e_.win_d(1, l, lo + i); pg_window(g_, l, q, e_.win(1, l, 0), Engine::RING, lo, wd_ + l * WIN); }

    if (o_.prof > 1) pg_prof(g_, true);
    int k = 0;
    for (int i = 0; i < waves; i += nw_) {
        const double a = now_ms();
        nw_ = std::min(nw_, waves - i); pair_ = P + cut[(size_t) i]; const int all = cut[(size_t) (i + nw_)] - cut[(size_t) i];
        for (int j = 0; j < nw_; ++j) w_[j].m1 = -1, w_[j].in = {j, cut[(size_t) (i + j + 1)] - cut[(size_t) (i + j)], P + cut[(size_t) (i + j)], pair_}, w_[j].cpu = false;
        const auto each = [&](int t, const auto & f) { Wave & w = w_[t >= w_[0].in.n]; const int x = t - (w.in.p0 - pair_); f(w, x, w.in.p0 + x); };
        parallel(all, [&](int t) { each(t, [&](Wave & w, int x, int pos) {
            const auto fetch = [&](int back) { return pos - back; };
            memcpy(w.emb + (size_t) x * E, row(pos), E * 2); pic_[t] = is_image(hist[(size_t) pos]);
            for (int e = 0; e < 2; ++e) { const EngramW & g = m.eg[e]; uint64_t roll = 0; bool blocked = false;
                for (int s = 0; s < 4; ++s) {
                    const int q = fetch(s); if (s > 0) blocked = blocked || q < 0 || is_image(hist[(size_t) std::max(0, q)]);
                    const bool pad = s == 0 ? is_image(hist[(size_t) q]) : blocked; const uint64_t id = (uint64_t) (pad ? m.engram_pad : m.engram_map[(size_t) hist[(size_t) q]]);
                    roll = s == 0 ? id * g.mult[0] : roll ^ id * g.mult[s];
                    for (int h = 0; s > 0 && h < 8; ++h) { const int b = (s - 1) * 8 + h; alignas(32) float v[NG_KEY]; engram_row(m.engram_table, roll % g.prime[b] + g.offset[b], v); char * d = (char *) w.acts[e] + (size_t) x * d4_row(NG_IN) + (size_t) b * 2 * D4 * 4; d4_put(v, d); d4_put(v + 128, d + D4 * 4); }
                } } }); });
        any_pic_ = std::any_of(hist.begin() + pair_, hist.begin() + pair_ + all, is_image);
        pg_ropes(g_, pair_ - 1, all + 1);
        for (int j = 0; j < nw_; ++j) pg_embed(g_, w_[j].in, w_[j].emb);
        for (int l = 0; l < top; ++l, ++k) layer(steps_[(size_t) k], k, false, l == top - 1);
        const bool final = i + nw_ >= waves;
        const bool apart = !whole && !(final && from(DEC_FIRST) == pair_); // not all of these tokens go on: every one leaves its row and key for the decoder layers first
        if (apart) {
            load_rows(3, pair_);
            for (int j = 0; j < nw_; ++j) {
                Wave & w = w_[j]; const int o = w.in.p0 - pair_; const size_t q = (size_t) 3 * 2 * P_WAVE + (size_t) o;
                finish_cpu(w); pg_att_in(g_, w.in, DEC_FIRST, true, w.cpu, true); w.cpu = false;
                PKvOut out{}; out.row = orow_ + q * D; out.rowd = orowd_ + q; out.key = okey_ + q * IDX_D; out.keyd = okeyd_ + q;
                pg_kv(g_, w.in, DEC_FIRST, out, true); last_kv_ = pg_mark(g_);
                store(1, 3, w.in.p0, w.in.n, out.row, out.rowd); store(2, 3, w.in.p0, w.in.n, out.key, out.keyd);
            }
        }
        bool go = true;
        if (!final) {
            flush_stores(); times.encode += now_ms() - a;
            // the caller finds the engine as if the prompt ended here, and may take a snapshot; the decoder layers have not run
            std::vector<int32_t> & held = e_.conv().tok; const int done = cut[(size_t) (i + nw_)], at = P + done, dec = e_.dec_lo_;
            held.resize((size_t) at); e_.enc_lo_ = std::max(e_.enc_lo_, at - Engine::RING); if (!whole) e_.dec_lo_ = at;
            keep_pend(at, std::min(P_LAST, w_[nw_ - 1].in.n));
            whole_at_ = at; go = !progress || progress(done);
            if (!go) e_.dec_lo_ = dec; // the tail follows
            held.insert(held.end(), tok + done, tok + n);
        }
        else times.encode += now_ms() - a;
        if (!go) { // what was read stays; its tail still goes through the decoder layers
            e_.conv().tok.resize((size_t) (pair_ + all)); steps_.resize((size_t) k); tail_steps(pair_ + all, all);
            if (!whole) { want(k); want(k + 1); pg_ffn_weights(g_, ffn_[DEC_FIRST], p_ffn().size); }
        } else if (!final) pg_att_weights(g_, att_[0], p_att(0).size);
        if (!final && go) continue;
        t_cpu_end_ = 0; sg_n_ = std::min(P_LAST, w_[nw_ - 1].in.n);
        if (!whole) {
            const double b = now_ms(); bool started = apart;
            std::swap(d_tok_, d_tail_); corr_ = 0; // smaller waves cost more a token
            for (int l = DEC_FIRST; l < N_LAYER; ++l, ++k) { if (started || l > DEC_FIRST) started = relay(l, started); layer(steps_[(size_t) k], k, started, l == N_LAYER - 1); started = false; }
            std::swap(d_tok_, d_tail_); times.replay += now_ms() - b;
        }
        Wave * w = &w_[nw_ - 1];
        finish_cpu(*w); pg_att_in(g_, w->in, N_LAYER, true, w->cpu, false);
        pg_last(g_, w->in, lastR_, lastR_ + S * E);
        break;
    }
    flush_stores(); pg_sync(g_);
    if (o_.prof > 1) { pg_prof_print(g_); pg_prof(g_, false); }
}

bool Prompt::read(const int32_t * tok, int n, const std::function<bool(int)> & progress, const std::function<bool()> & alive) {
    broken_ = false;
    if (n < 1) return true;
    if (e_.n() + n > e_.conv().n_ctx) throw std::runtime_error("the context is full");
    const double a = now_ms(); times.clear(); t_read_ = a;
    int lost = 0; for (int i = 0; i < n; ++i) lost += tok[i] < 0;
    const bool pic = lost > 0; if (pic && pictures) for (const PictureAt & a : *pictures) lost -= std::max(0, std::min(a.at + a.p->tokens(), e_.n() + n) - std::max(a.at, e_.n()));
    if (lost || (pic && (!g_ || !vision))) throw std::runtime_error("prompt: a picture without its encoder");
    if (!g_ || (n < o_.least && !pic)) { // decode steps
        for (int i = 0; i < n; ) {
            const int b = std::min(MAX_STEP, n - i); e_.decode(tok + i, b); i += b;
            memcpy(logits_.data(), e_.logits(b - 1), (size_t) N_VOCAB * 4);
            n_feat_ = std::min(e_.n(), std::min(P_LAST, n));
            if (i < n && ((progress && !progress(i)) || (alive && !alive()))) return false; // between steps the engine is consistent
            if (i == n && progress) progress(i);
        }
        for (int i = 0; i < n_feat_; ++i) memcpy(&feats_[(size_t) i * DR_FEAT], e_.features(e_.n() - n_feat_ + i), (size_t) DR_FEAT * 4);
        times.total = now_ms() - a; return true;
    }
    const int P = whole_at_ = e_.n(); alive_ = &alive;
    e_.conv().tok.insert(e_.conv().tok.end(), tok, tok + n);
    gpu_stop(e_.card()->gpu());
    quit_ = 0; posted_ = 0; fq_[0].head = 0; fq_[1].head = 0; shead_ = 0;
    std::string err;
    e_.pool().run([&](int t) {
        _mm_setcsr(_mm_getcsr() | 0x8040);
        if (t == 0) { try { drive(tok, n, progress); } catch (const Left &) { broken_ = true; } catch (const std::exception & x) { broken_ = true; err = x.what(); } quit_ = 1; }
        else if (t >= N_THREAD - NC) copier(t); else worker(t);
    });
    for (Wave & w : w_) { w.job->seq = ~0u; w.job->inside = 0; w.cpu = false; }
    par_->seq = ~0u; for (int i = 0; i < NS; ++i) sq_[i].left = 0;
    pg_end(g_); gpu_first(e_.card()->gpu(), [](void * p) { pg_ready((PGpu *) p); }, g_); // the decode weights are on their way back; the next step waits for them
    if (broken_) { // as many tokens as were last consistent, but no windows; rows after them were never read by anyone
        e_.conv().tok.resize((size_t) whole_at_); e_.enc_lo_ = e_.dec_lo_ = whole_at_; n_feat_ = 0; alive_ = nullptr;
        if (!err.empty()) throw std::runtime_error(err);
        return false;
    }
    alive_ = nullptr;
    // what decode goes on from
    const int N = end_, got = N - P, first = o_.replay ? from(N_LAYER - 1) : P; // the layer with the shortest window
    e_.enc_lo_ = std::max(e_.enc_lo_, N - Engine::RING); e_.dec_lo_ = std::max({e_.dec_lo_, N - Engine::RING, first > P ? first : 0});
    keep_pend(N, sg_n_);
    for (int i = 0; i < n_feat_; ++i) { const float * f = of_ + (size_t) i * DR_FEAT; memcpy(&feats_[(size_t) i * DR_FEAT], f, (size_t) DR_FEAT * 4); memcpy(e_.features(N - n_feat_ + i), f, (size_t) DR_FEAT * 4); }
    head(); if (progress && got == n) progress(n);
    times.total = now_ms() - a;
    if (o_.prof) printf("prompt: %d tokens at %d in %.0f ms, %.1f tok/s | encoder %.0f, decoder %.0f, %.0f MB of weights to put back | cpu busy %.0f, cpu waited %.0f, card waited %.0f | pairs cpu %lld card %lld, %lld experts on the card of %lld sent, %d slots | d %.4f corr %.1f\n", got, P, times.total, got / times.total * 1e3, times.encode, times.replay, (double) pg_used(g_) * 1e-6, times.cpu_busy, times.cpu_wait, times.gpu_wait, (long long) times.pairs_cpu, (long long) times.pairs_gpu, (long long) times.used, (long long) times.fills, slots_, d_tok_, corr_);
    return got == n;
}

void Prompt::head() { // the last token's logits, on the CPU: the card's part of the head is not there yet
    const Model & m = e_.model(); const float * R = lastR_, * pre = R + S * E;
    alignas(64) static char ab[act_bytes(E)]; const Act a = act_at(ab, E);
    alignas(32) float x[E]; double ss = 0;
    for (int i = 0; i < E; ++i) { float v = 0; for (int j = 0; j < S; ++j) v += pre[j] * R[j * E + i]; ss += (double) v * v; x[i] = v; }
    const float k = (float) (1.0 / std::sqrt(ss / E + NORM_EPS));
    for (int i = 0; i < E; ++i) x[i] *= k * m.out_norm[i / (E / N_NODE)][i % (E / N_NODE)];
    quantise(x, a, 0, E / 32);
    const Tensor & t = m.file().get("output.weight"); const int cpu = m.out.rows;
    e_.pool().run([&](int th) {
        const int nd = node_of(th);
        if (cpu) { const Range r = split(m.out.per_node, TPN, local_of(th)); float * o = logits_.data() + nd * m.out.per_node + r.b; q6_mul(1, m.out.row(nd, r.b), m.out.stride, r.e - r.b, E, &a, &o); }
        const Range r = split(N_VOCAB - cpu, N_THREAD, slot_of(th)); alignas(64) char row[q6_row(E)];
        for (int i = r.b; i < r.e; ++i) { q6_pack_row(t.data + (size_t) (cpu + i) * (E / 256 * 210), row, E); float * o = &logits_[(size_t) (cpu + i)]; q6_mul(1, row, 0, 1, E, &a, &o); }
    });
}

int Prompt::features(float * out, int max) const {
    const int n = std::min(n_feat_, max); memcpy(out, &feats_[(size_t) (n_feat_ - n) * DR_FEAT], (size_t) n * DR_FEAT * 4); return n;
}

} // namespace rx
