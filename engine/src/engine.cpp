#include "engine.h"
#include "noise.h"
#include <algorithm>
#include <stdexcept>

namespace rx {

constexpr int NC = E / N_NODE, TC = E / N_THREAD;   // columns of a node, of a thread
constexpr int HN = N_HEAD / N_NODE;                 // most heads a node can have
constexpr int NP = 32;                              // partial sums a thread hands in per token: 24 mixes, |R|^2, |x|^2

struct Mix { float pre[S], post[S], c[S * S]; };

struct KList { int n; uint32_t row[MAX_STEP * TOPK]; uint8_t vis[MAX_STEP * TOPK]; };

struct alignas(64) NodeBuf {
    alignas(64) float R[MAX_STEP][S][NC];
    alignas(64) float y[MAX_STEP][NC], x[MAX_STEP][NC];
    alignas(64) float part[MAX_STEP][TPN][NP], nsum[MAX_STEP][NP];
    alignas(64) Mix   mix[2][MAX_STEP];
    // the card's node has these in pinned memory
    char  (* ax)[act_bytes(E)], (* an[2])[act_bytes(NG_IN)];
    float * cx;                                     // [B] 1 / rms of the sublayer's input
    float (* yg)[NC], (* ekv[2])[S + 1][NC];        // written by the card: its share of a sublayer, the Engram projections
    // attention
    alignas(64) float qkv[MAX_STEP][(QR + D) / N_NODE];
    alignas(64) char  aqr[MAX_STEP][act_bytes(QR)];
    alignas(64) float qss[MAX_STEP][TPN], cq[MAX_STEP];
    alignas(64) float comp[MAX_STEP][2][D / N_NODE], kvd[MAX_STEP][D / N_NODE], dkvd[DR_LAYER][MAX_STEP][D / N_NODE];
    alignas(64) float iq[MAX_STEP][IDX_H * IDX_D / N_NODE], iw[MAX_STEP][IDX_H / N_NODE];
    alignas(64) float q[MAX_STEP][HN][D], o[MAX_STEP][HN][D];
    alignas(64) float mx[TPN][MAX_STEP][HN], sm[TPN][MAX_STEP][HN];
    float * acc[TPN];                               // [B][HN][D] each
    alignas(64) char  ag[MAX_STEP][N_GRP][act_bytes(GRP_IN)];
    alignas(64) float oa[MAX_STEP][N_GRP * GRP_OUT / N_NODE];
    alignas(64) char  ao[MAX_STEP][act_bytes(N_GRP * GRP_OUT)];
    KList kl;
    std::vector<uint8_t> * mark;
    char * dact;                                    // features, quantised: [MAX_STEP][act_bytes(DR_FEAT)]
    // ffn
    alignas(64) float rt[MAX_STEP][N_EXP / N_NODE];
    int   ex[MAX_STEP][N_USED];  float ew[MAX_STEP][N_USED];
    alignas(64) float ea[MAX_STEP * N_USED][FF / N_NODE];
    alignas(64) char  ae[MAX_STEP * N_USED][act_bytes(FF)];
    alignas(64) float sa[MAX_STEP][FF / N_NODE];
    alignas(64) char  as[MAX_STEP][act_bytes(FF)];
    // engram
    alignas(64) float eg[MAX_STEP][S];
};

struct Engine::Ctx {
    int t, nd, k, B;            // thread, node, thread within the node
    NodeBuf * me; NodeBuf ** all;
    char * scratch;             // the thread's own memory
};

Conv::Conv(int c) : n_ctx(c) {
    for (int s = 0; s < 4; ++s) {
        const size_t r = ((size_t) rows(s, c) + 8192) & ~(size_t) 8191; // whole chunks, see card_begin
        for (int k = 0; k < N_NODE; ++k) { row[k][s] = (int16_t *) node_alloc(r * D * 2, k, true); row_d[k][s] = (float *) node_alloc(r * 4, k); }
        key[s] = (int16_t *) node_alloc(r * IDX_D * 2, -1); key_d[s] = (float *) node_alloc(r * 4, -1);
    }
}
void Conv::unpin() {
    for (int s = 0; s < 4; ++s) {
        for (; pinned[s] > 0; pinned[s] -= 8192) gpu_unpin(row[1][s] + (size_t) (pinned[s] - 8192) * D);
        for (; kpinned[s] > 0; kpinned[s] -= 8192) { gpu_unpin(key[s] + (size_t) (kpinned[s] - 8192) * IDX_D); gpu_unpin(key_d[s] + (kpinned[s] - 8192)); }
    }
}
Conv::~Conv() {
    unpin();
    for (int s = 0; s < 4; ++s) {
        const size_t r = ((size_t) rows(s, n_ctx) + 8192) & ~(size_t) 8191;
        for (int k = 0; k < N_NODE; ++k) { node_free(row[k][s], r * D * 2); node_free(row_d[k][s], r * 4); }
        node_free(key[s], r * IDX_D * 2); node_free(key_d[s], r * 4);
    }
}

static constexpr size_t SCRATCH = 2u << 20;
static thread_local char * tl_scratch = nullptr;

Engine::Engine(const ModelOpts & o_, int n_ctx, const CardPlan * plan) {
    ModelOpts o = o_;
    if (plan) { for (int k = 0; k < 2; ++k) o.cpu_groups[k] = N_GRP - plan->groups[k]; o.cpu_shexp = plan->shexp_from; o.draft_split = plan->draft; o.cpu_engram = !plan->engram; o.cpu_out = 1.0f - (float) ((int) (plan->head * N_VOCAB / N_THREAD) * N_THREAD) / N_VOCAB; }
    m_ = std::make_unique<Model>(o, pool_);
    if (plan) card_ = std::make_unique<Card>(m_->file(), m_->draft(), *plan, pool_);
    const auto shared = [&](size_t n, int node) { void * p = card_ ? gpu_pin_alloc(n, node) : node_alloc(n, node); if (!p) throw std::runtime_error("no pinned memory"); return p; };
    cv_ = std::make_unique<Conv>(n_ctx);
    for (int k = 0; k < N_NODE; ++k) {
        nb_[k] = (NodeBuf *) node_alloc(sizeof(NodeBuf), k, true);
        NodeBuf & b = *nb_[k];
        b.mark = new std::vector<uint8_t>((size_t) n_ctx + 1);
        b.dact = (char *) node_alloc(MAX_STEP * act_bytes(DR_FEAT), k);
        b.ax = (decltype(b.ax)) shared(MAX_STEP * act_bytes(E), k);
        b.cx = (float *) shared(MAX_STEP * 4, k);
        b.yg = (decltype(b.yg)) shared(MAX_STEP * NC * 4, k);
        for (int e = 0; e < 2; ++e) { b.an[e] = (std::remove_reference_t<decltype(b.an[e])>) shared(MAX_STEP * act_bytes(NG_IN), k); b.ekv[e] = (std::remove_reference_t<decltype(b.ekv[e])>) shared(MAX_STEP * (S + 1) * NC * 4, k); }
        for (int i = 0; i < TPN; ++i) nb_[k]->acc[i] = (float *) node_alloc(MAX_STEP * HN * D * 4, k);
        win_[k] = (int16_t *) (k == 1 ? shared((size_t) N_ALL * RING * D * 2, k) : node_alloc((size_t) N_ALL * RING * D * 2, k, true));
        wind_[k] = (float *) node_alloc((size_t) N_ALL * RING * 4, k);
    }
    pin_ = (float *) node_alloc((size_t) 3 * RING * 2 * D * 4, -1);
    logits_ = (float *) shared((size_t) MAX_STEP * N_VOCAB * 4, -1);
    feat_ = (float *) node_alloc((size_t) FEATS * DR_FEAT * 4, -1);
    dlog_ = (float *) shared((size_t) MAX_STEP * N_VOCAB * 4, -1);
    ctxf_ = (float *) node_alloc((size_t) MAX_STEP * E * 4, -1);
    score_ = (float *) node_alloc((size_t) MAX_STEP * (size_t) (n_ctx + 1) * 4, -1);
    picks_.resize(MAX_STEP * TOPK);
    for (int k = 0; k < N_NODE; ++k) { card_y_[k] = nb_[k]->yg[0]; for (int e = 0; e < 2; ++e) card_ekv_[e][k] = nb_[k]->ekv[e][0][0]; }
}

Engine::~Engine() { for (int k = 0; k < N_NODE; ++k) delete nb_[k]->mark; } // the rest goes with the process

bool Engine::truncate(int n) {
    const int was = this->n();
    if (n >= was) return n == was;
    if (!can_truncate(n)) return false;
    cv_->tok.resize((size_t) n);
    dr_hi_ = std::min(dr_hi_, n); dr_lo_ = std::min(dr_lo_, n);
    if (card_) for (int s = 0; s < 4; ++s) for (int i = Conv::rows(s, n); i < Conv::rows(s, was); ++i) card_->forget(s, i); // these rows will be other rows
    return true;
}

// What the card lacks before a step: window rows, registered memory for new compressed rows, index keys.
void Engine::card_begin() {
    Card & k = *card_;
    Gpu * g = k.gpu();
    const int need = std::max({0, p0_ - (WIN - 1), std::min(enc_lo_, dec_lo_)}), n = p0_ + B_;
    constexpr int CHUNK = 8192; // rows registered at a time
    for (int s = 0; s < 4; ++s) {
        while (cv_->pinned[s] < std::min(Conv::rows(s, n) + 8, Conv::rows(s, cv_->n_ctx))) {
            gpu_stop(g);
            const size_t a = (size_t) cv_->pinned[s];
            if (!gpu_pin(cv_->row[1][s] + a * D, (size_t) CHUNK * D * 2)) throw std::runtime_error("cannot pin K rows");
            cv_->pinned[s] += CHUNK;
        }
        while (cv_->kpinned[s] < std::min(Conv::rows(s, n) + 8, Conv::rows(s, cv_->n_ctx))) {
            gpu_stop(g);
            const size_t a = (size_t) cv_->kpinned[s];
            if (!gpu_pin(cv_->key[s] + a * IDX_D, (size_t) CHUNK * IDX_D * 2) || !gpu_pin(cv_->key_d[s] + a, (size_t) CHUNK * 4)) throw std::runtime_error("cannot pin index keys");
            cv_->kpinned[s] += CHUNK;
        }
        k.keys_held[s] = std::min(k.keys_held[s], Conv::rows(s, p0_)); // rows after that are made by this step
    }
    card_search_ = n <= k.plan.key_tokens;
    for (int b = 0; b < B_; ++b) for (int y = 0; y < 2; ++y) { const Rope r = rope_at(p0_ + b, y); memcpy(k.ropes + ((size_t) b * 2 + (size_t) y) * ROT, &r, sizeof r); }
    gpu_step(g, B_, p0_, k.ropes);
    if (cwin_hi_ < p0_ || cwin_lo_ > need) {
        for (int l = 0; l < N_LAYER; ) {
            GpuAttIn & in = *k.rows; in.n_up = 0; in.same = 1;
            for (; l < N_LAYER && in.n_up + WIN <= 4096; ++l) for (int p = std::max(need, l < DEC_FIRST ? enc_lo_ : dec_lo_); p < p0_; ++p) in.up[in.n_up++] = {win(1, l, p), win_d(1, l, p), l * 256 + (p & 255)};
            gpu_wait(g, gpu_rows(g, &in));
        }
        cwin_lo_ = need;
    }
    cwin_hi_ = p0_;
}

// Posts the first half of an index layer's job, with the search if there is one.
void Engine::card_lists(int gi, bool search) {
    Card & k = *card_;
    const int l = gi < 3 ? (gi == 0 ? 2 : gi == 1 ? 8 : 14) : DEC_FIRST + 4 * (gi - 3), st = std::min(gi, 3), r = ratio(l);
    GpuPick * p = nullptr;
    if (search) {
        p = k.picks[gi];
        const int n = (p0_ + B_) / r;
        *p = {cv_->key[st], cv_->key_d[st], st, k.keys_held[st], n - k.keys_held[st], n, {}, k.pick_out + gi * MAX_STEP * TOPK};
        for (int b = 0; b < B_; ++b) p->nv[b] = (p0_ + b + 1) / r;
        k.keys_held[st] = n;
    }
    job_pick_ = gpu_att1(k.gpu(), l, nb_[1]->ax[0], p, k.ng(B_));
}

void Engine::dump(Ctx & c, const char * name, int l, int n, const std::function<void(int, float *)> & f) {
    pool_.all.wait(c.t);
    if (c.t == 0) {
        std::vector<float> v((size_t) c.B * (size_t) n);
        for (int b = 0; b < c.B; ++b) f(b, v.data() + (size_t) b * (size_t) n);
        trace(name, l, v.data(), n, c.B);
    }
    pool_.all.wait(c.t);
}
#define TRACE(name, l, n, body) if (trace) dump(c, name, l, n, [&](int b, float * out) { body; })
// a vector whose quarters sit on the nodes
template <class F> static void gather(float * out, int part, const F & f) { for (int k = 0; k < N_NODE; ++k) memcpy(out + k * part, f(k), (size_t) part * 4); }

const char * const Engine::prof_name[32] = {"start", "att barrier", "att pull", "qkv rows", "qr, kv row", "compress, pick", "q_b rows", "rope", "att rows", "att merge", "groups pull", "wo_a rows", "wo_a pull", "wo_b rows",
    "att wait card", "columns", "ffn barrier", "ffn pull", "router rows", "route", "up gate", "act barrier", "act pull", "down", "ffn wait card", "head", "att convert", "att compute", "draft rows", "draft judge", "markov"};
void Engine::decode(const int32_t * tok, int B) {
    if (B < 1 || B > MAX_STEP) throw std::runtime_error("decode: 1 to 8 tokens");
    if (n() + B > cv_->n_ctx) throw std::runtime_error("the context is full");
    for (int b = 0; b < B; ++b) if (tok[b] < 0) throw std::runtime_error("decode: a picture"); // the prompt path reads those
    B_ = B; p0_ = n(); tok_ = tok;
    cv_->tok.insert(cv_->tok.end(), tok, tok + B);
    if (card_) card_begin();
    t_mark_ = now_ms();
    pool_.run([this](int t) { step(t); });
    tick(0, 25);
    enc_lo_ = std::max(enc_lo_, p0_ + B - RING); dec_lo_ = std::max(dec_lo_, p0_ + B - RING);
    if (card_) { cwin_hi_ = p0_ + B; cwin_lo_ = std::max(cwin_lo_, cwin_hi_ - 256); }
}

void Engine::step(int t) {
    if (!tl_scratch) {
        tl_scratch = (char *) node_alloc(SCRATCH, node_of(t), true);
        _mm_setcsr(_mm_getcsr() | 0x8040); // denormals are zero: small softmax weights cost a microcode assist each
    }
    Ctx c{t, node_of(t), local_of(t), B_, nb_[node_of(t)], nb_, tl_scratch};
    NodeBuf & me = *c.me;
    const int c0 = slot_of(t) * TC, lc = c.k * TC;
    for (int b = 0; b < c.B; ++b) {
        const uint16_t * e = m_->embd + (size_t) tok_[b] * E + c0;
        float * r = me.R[b][0] + lc;
        for (int i = 0; i < TC; i += 8) _mm256_store_ps(r + i, cvt_bf16(e + i));
        for (int j = 1; j < S; ++j) memcpy(me.R[b][j] + lc, r, TC * 4);
    }
    { // Engram: gather, quantise and project both layers' rows
        const auto & hist = cv_->tok;
        for (int e = 0; e < 2; ++e) {
            const EngramW & w = m_->eg[e];
            for (int b = c.k; b < c.B * NG_COLS; b += TPN) { // one (token, column) a turn, on every node
                const int tk = b / NG_COLS, col = b % NG_COLS, s_need = col / 8 + 1;
                uint64_t roll = 0; bool blocked = false;
                for (int s = 0; s <= s_need; ++s) {
                    const int pos = p0_ + tk - s;
                    if (s > 0) blocked = blocked || pos < 0 || is_image(hist[(size_t) std::max(0, pos)]);
                    const bool pad = s == 0 ? is_image(hist[(size_t) pos]) : blocked;
                    const uint64_t id = (uint64_t) (pad ? m_->engram_pad : m_->engram_map[(size_t) hist[(size_t) pos]]);
                    roll = s == 0 ? id * w.mult[0] : roll ^ id * w.mult[s];
                }
                alignas(32) float v[NG_KEY];
                engram_row(m_->engram_table, roll % w.prime[col] + w.offset[col], v);
                quantise(v - col * NG_KEY, act_at(me.an[e][tk], NG_IN), col * NG_KEY / 32, (col + 1) * NG_KEY / 32);
            }
        }
        pool_.node.wait(t);
        for (int e = 0; e < 2 && m_->eg[0].kv.rows; ++e) {
            const EngramW & w = m_->eg[e];
            Act a[MAX_STEP]; float * out[MAX_STEP]; float tmp[MAX_STEP][(S + 1) * TC];
            for (int b = 0; b < c.B; ++b) { a[b] = act_at(me.an[e][b], NG_IN); out[b] = tmp[b]; }
            q6_mul(c.B, w.kv.row(c.nd, (S + 1) * lc), w.kv.stride, (S + 1) * TC, NG_IN, a, out);
            for (int b = 0; b < c.B; ++b) for (int i = 0; i < TC; ++i) for (int j = 0; j <= S; ++j) me.ekv[e][b][j][lc + i] = tmp[b][(S + 1) * i + j];
        }
    }
    for (int b = 0; b < c.B; ++b) if (c.k == 0) { Mix & m = me.mix[1][b]; m = {}; m.pre[0] = 1.0f; }
    pool_.node.wait(t);
    columns(c, -1, 0);
    tick(t, 0);
    for (int l = 0; l < N_LAYER; ++l) {
        attention(c, l);
        columns(c, 2 * l, 2 * l + 1);
        tick(t, 15);
        ffn(c, l);
        columns(c, 2 * l + 1, 2 * l + 2);
        tick(t, 15);
    }
    head(c, logits_);
}

// The streams take the sublayer's output, then the next sublayer's input and mixes are made from them, column by column.
void Engine::columns(Ctx & c, int prev, int next) {
    NodeBuf & me = *c.me;
    const int lc = c.k * TC;
    const bool from_card = card_ && prev >= 0 && (prev < 2 * N_LAYER || card_->plan.draft) && ((prev & 1) == 0 || card_->shexp(prev / 2));
    if (from_card) { gpu_wait(card_->gpu(), prev & 1 ? job_ff_ : job_att_); tick(c.t, prev & 1 ? 24 : 14); }
    for (int b = 0; b < c.B && prev >= 0; ++b) {
        const Mix & m = me.mix[prev & 1][b];
        float * r0 = me.R[b][0] + lc, * r1 = me.R[b][1] + lc, * r2 = me.R[b][2] + lc, * r3 = me.R[b][3] + lc;
        float * y = me.y[b] + lc;
        if (from_card) mad1(me.yg[b] + lc, 1.0f, TC, y);
        for (int i = 0; i < TC; i += 8) {
            const __m256 v[4] = {_mm256_load_ps(r0 + i), _mm256_load_ps(r1 + i), _mm256_load_ps(r2 + i), _mm256_load_ps(r3 + i)}, vy = _mm256_load_ps(y + i);
            __m256 o[4];
            for (int k = 0; k < S; ++k) {
                o[k] = _mm256_mul_ps(_mm256_set1_ps(m.post[k]), vy);
                for (int j = 0; j < S; ++j) o[k] = _mm256_add_ps(o[k], _mm256_mul_ps(_mm256_set1_ps(m.c[j * S + k]), v[j]));
            }
            _mm256_store_ps(r0 + i, o[0]); _mm256_store_ps(r1 + i, o[1]); _mm256_store_ps(r2 + i, o[2]); _mm256_store_ps(r3 + i, o[3]);
        }
    }
    if ((prev & 1) && prev / 2 >= DR_FROM && prev / 2 < DR_FROM + 3) { // features of the draft: the streams' mean
        const int i = prev / 2 - DR_FROM, c0 = slot_of(c.t) * TC;
        for (int b = 0; b < c.B; ++b) {
            float * f = features(p0_ + b) + i * E + c0;
            for (int j = 0; j < TC; ++j) f[j] = 0.25f * (me.R[b][0][lc + j] + me.R[b][1][lc + j] + me.R[b][2][lc + j] + me.R[b][3][lc + j]);
        }
    }
    if (prev >= 0) TRACE(prev & 1 ? "l_out" : "hc_attn_post", prev / 2, S * E, for (int j = 0; j < S; ++j) gather(out + j * E, NC, [&](int k) { return nb_[k]->R[b][j]; }));
    if (next == 2 * 1 || next == 2 * 14) engram_apply(c, next == 2 ? 0 : 1);

    const bool dr = next == 2 * N_ALL, last = dr || (next == 2 * N_LAYER && prev >= 0); // the draft starts at 2 * N_LAYER too
    const SubW * w = last ? nullptr : (next & 1) ? &m_->l[next / 2].ffn : &m_->l[next / 2].attn;
    const float * nw = (last ? dr ? m_->dr_out_norm[c.nd] : m_->out_norm[c.nd] : w->norm[c.nd]) + lc;
    const Mix * pm = me.mix[(next + 1) & 1];        // the previous sublayer's
    for (int b = 0; b < c.B; ++b) {
        float * x = me.x[b] + lc, * part = me.part[b][c.k];
        const float * r[S] = {me.R[b][0] + lc, me.R[b][1] + lc, me.R[b][2] + lc, me.R[b][3] + lc};
        const __m256 p0 = _mm256_set1_ps(pm[b].pre[0]), p1 = _mm256_set1_ps(pm[b].pre[1]), p2 = _mm256_set1_ps(pm[b].pre[2]), p3 = _mm256_set1_ps(pm[b].pre[3]);
        __m256 sx = _mm256_setzero_ps(), sr = _mm256_setzero_ps(), sh = _mm256_setzero_ps();
        for (int i = 0; i < TC; i += 8) {
            const __m256 a = _mm256_load_ps(r[0] + i), d = _mm256_load_ps(r[1] + i), e = _mm256_load_ps(r[2] + i), f = _mm256_load_ps(r[3] + i);
            const __m256 v = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(p0, a), _mm256_mul_ps(p1, d)), _mm256_add_ps(_mm256_mul_ps(p2, e), _mm256_mul_ps(p3, f)));
            sx = _mm256_add_ps(sx, _mm256_mul_ps(v, v));
            sr = _mm256_add_ps(sr, _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(a, a), _mm256_mul_ps(d, d)), _mm256_add_ps(_mm256_mul_ps(e, e), _mm256_mul_ps(f, f))));
            if (last && dr) sh = _mm256_add_ps(sh, _mm256_mul_ps(v, _mm256_loadu_ps(m_->conf + slot_of(c.t) * TC + i))); // the confidence head reads the state before its norm
            _mm256_store_ps(x + i, _mm256_mul_ps(v, _mm256_load_ps(nw + i)));
        }
        part[MIX] = hsum(sr); part[MIX + 1] = hsum(sx); part[MIX + 2] = hsum(sh);
    }
    if (last) return;
    const MixPart & mp = w->mix[c.nd][c.k];
    for (int r = 0; r < MIX; ++r) {
        __m256 s[MAX_STEP];
        for (int b = 0; b < c.B; ++b) s[b] = _mm256_setzero_ps();
        for (int j = 0; j < S; ++j) for (int i = 0; i < TC; i += 8) {
            const __m256 v = cvt_i16(mp.w[r] + j * TC + i);
            for (int b = 0; b < c.B; ++b) s[b] = _mm256_add_ps(s[b], _mm256_mul_ps(v, _mm256_load_ps(me.R[b][j] + lc + i)));
        }
        for (int b = 0; b < c.B; ++b) me.part[b][c.k][r] = hsum(s[b]) * mp.d[r];
    }
}

void Engine::engram_apply(Ctx & c, int e) {
    NodeBuf & me = *c.me;
    const int lc = c.k * TC;
    const float * gw = m_->eg[e].gate[c.nd];
    if (card_ && card_->plan.engram) gpu_wait(card_->gpu(), job_eg_[e]);
    for (int b = 0; b < c.B; ++b) for (int j = 0; j < S; ++j) { // |key|^2, |R|^2, key.w.R per stream
        const float * k = me.ekv[e][b][j] + lc, * r = me.R[b][j] + lc, * g = gw + j * NC + lc;
        __m256 kk = _mm256_setzero_ps(), rr = kk, kr = kk;
        for (int i = 0; i < TC; i += 8) {
            const __m256 vk = _mm256_load_ps(k + i), vr = _mm256_load_ps(r + i);
            kk = _mm256_add_ps(kk, _mm256_mul_ps(vk, vk)); rr = _mm256_add_ps(rr, _mm256_mul_ps(vr, vr));
            kr = _mm256_add_ps(kr, _mm256_mul_ps(_mm256_mul_ps(vk, _mm256_load_ps(g + i)), vr));
        }
        float * p = me.part[b][c.k];
        p[3 * j] = hsum(kk); p[3 * j + 1] = hsum(rr); p[3 * j + 2] = hsum(kr);
    }
    pool_.all.wait(c.t);
    for (int b = c.k; b < c.B; b += TPN) for (int j = 0; j < S; ++j) {
        double s[3] = {};
        for (int nd = 0; nd < N_NODE; ++nd) for (int i = 0; i < TPN; ++i) for (int z = 0; z < 3; ++z) s[z] += c.all[nd]->part[b][i][3 * j + z];
        const double v = s[2] / (std::sqrt(s[0] / E + NORM_EPS) * std::sqrt(s[1] / E + NORM_EPS)) / std::sqrt((double) E);
        const bool image = tok_[b] == IMAGE_TOKEN;
        me.eg[b][j] = image ? 0.0f : sigmoid((float) ((v > 0) - (v < 0)) * std::sqrt(std::max(std::fabs((float) v), 1e-6f)));
    }
    pool_.all.wait(c.t); // the partial sums are read across nodes and written again below
    TRACE("engram_gate", e ? 14 : 1, S, memcpy(out, nb_[0]->eg[b], sizeof nb_[0]->eg[b]));
    for (int b = 0; b < c.B; ++b) for (int j = 0; j < S; ++j) {
        const __m256 g = _mm256_set1_ps(me.eg[b][j]);
        const float * v = me.ekv[e][b][S] + lc; float * r = me.R[b][j] + lc;
        for (int i = 0; i < TC; i += 8) _mm256_store_ps(r + i, _mm256_add_ps(_mm256_load_ps(r + i), _mm256_mul_ps(g, _mm256_load_ps(v + i))));
    }
    TRACE("engram_out", e ? 14 : 1, S * E, for (int j = 0; j < S; ++j) gather(out + j * E, NC, [&](int k) { return nb_[k]->R[b][j]; }));
}

// Each node makes its own quantised copy of the input row; the partial sums of its threads are added on the way.
void Engine::pull_x(Ctx & c, bool sums) {
    NodeBuf & me = *c.me;
    const NodeBuf & src = *c.all[c.k / (TPN / N_NODE)];
    const int b0 = c.k * (E / 32 / TPN), b1 = b0 + E / 32 / TPN;
    for (int b = 0; b < c.B; ++b) quantise(src.x[b] - (c.k / (TPN / N_NODE)) * NC, act_at(me.ax[b], E), b0, b1);
    if (!sums) return;
    for (int b = c.k; b < c.B; b += TPN) {
        alignas(32) float s[NP] = {};
        for (int i = 0; i < TPN; ++i) for (int z = 0; z < NP; z += 8) _mm256_store_ps(s + z, _mm256_add_ps(_mm256_load_ps(s + z), _mm256_load_ps(me.part[b][i] + z)));
        memcpy(me.nsum[b], s, sizeof s);
    }
}

// After a global barrier behind pull_x: the mixes of this sublayer and the scale of its input.
void Engine::finish_mix(Ctx & c, const SubW & w, int sub) {
    NodeBuf & me = *c.me;
    for (int b = c.k; b < c.B; b += TPN) {
        alignas(32) float s[NP] = {};
        for (int nd = 0; nd < N_NODE; ++nd) for (int z = 0; z < NP; z += 8) _mm256_store_ps(s + z, _mm256_add_ps(_mm256_load_ps(s + z), _mm256_load_ps(c.all[nd]->nsum[b] + z)));
        me.cx[b] = 1.0f / std::sqrt(s[MIX + 1] / E + NORM_EPS);
        const float rn = 1.0f / std::sqrt(s[MIX] / (S * E) + NORM_EPS);
        Mix & m = me.mix[sub & 1][b];
        for (int i = 0; i < S; ++i) {
            m.pre[i] = sigmoid(s[i] * rn * w.scale[0] + w.base[i]) + HC_EPS;
            m.post[i] = 2.0f * sigmoid(s[S + i] * rn * w.scale[1] + w.base[S + i]);
        }
        alignas(16) float a[S * S];
        for (int i = 0; i < S * S; ++i) a[i] = s[2 * S + i] * rn * w.scale[2] + w.base[2 * S + i];
        for (int r = 0; r < S; ++r) {
            float mx = a[r * S]; for (int j = 1; j < S; ++j) mx = std::max(mx, a[r * S + j]);
            float sum = 0; for (int j = 0; j < S; ++j) { a[r * S + j] = std::exp(a[r * S + j] - mx); sum += a[r * S + j]; }
            for (int j = 0; j < S; ++j) a[r * S + j] = a[r * S + j] / sum + HC_EPS;
        }
        // Sinkhorn on rows of xmm: columns are vertical sums, rows a transposed pass
        __m128 v0 = _mm_load_ps(a), v1 = _mm_load_ps(a + 4), v2 = _mm_load_ps(a + 8), v3 = _mm_load_ps(a + 12);
        const __m128 eps = _mm_set1_ps(HC_EPS), one = _mm_set1_ps(1.0f);
        const auto cols = [&] {
            const __m128 k = _mm_div_ps(one, _mm_add_ps(_mm_add_ps(_mm_add_ps(_mm_add_ps(eps, v0), v1), v2), v3));
            v0 = _mm_mul_ps(v0, k); v1 = _mm_mul_ps(v1, k); v2 = _mm_mul_ps(v2, k); v3 = _mm_mul_ps(v3, k);
        };
        cols();
        for (int i = 0; i < 19; ++i) {
            _MM_TRANSPOSE4_PS(v0, v1, v2, v3); cols();
            _MM_TRANSPOSE4_PS(v0, v1, v2, v3); cols();
        }
        _mm_storeu_ps(m.c, v0); _mm_storeu_ps(m.c + 4, v1); _mm_storeu_ps(m.c + 8, v2); _mm_storeu_ps(m.c + 12, v3);
    }
}

// A matrix times the node's activations: the thread's rows of the node's part, scaled per token.
static void mul_part(const Mat & m, int nd, int k, int B, const Act * a, float * const * out) {
    const Range r = split(m.per_node, TPN, k);
    float * o[MAX_STEP] = {}; for (int b = 0; b < B; ++b) o[b] = out[b] + r.b;
    q6_mul(B, m.row(nd, r.b), m.stride, r.e - r.b, m.n, a, o);
}

void Engine::attention(Ctx & c, int l) {
    const LayerW & w = m_->l[l];
    NodeBuf & me = *c.me;
    const int B = c.B, nd = c.nd, k = c.k, t = c.t, cg = w.g[B > 1].n;
    const LayerW::Groups & wg = w.g[B > 1];
    const bool dr = l >= N_LAYER, yarn = yarn_layer(l), card = card_ && (!dr || card_->plan.draft);
    TRACE("attn_norm*", l, E, gather(out, NC, [&](int n) { return nb_[n]->x[b]; }));
    pool_.all.wait(t); tick(t, 1);
    pull_x(c, true);
    pool_.node.wait(t); tick(t, 2);
    if (card && t == 1) {
        if (!is_index_layer(l)) {
            gpu_att1(card_->gpu(), l, me.ax[0], nullptr, card_->ng(B));
            if (!dr) job_att_ = gpu_att2(card_->gpu(), l, ratio(l) ? card_->same : nullptr, lo_of(l), card_y_, card_->ng(B));
        } else if (!is_kv_source(l)) { // keys already on the card (layers 24, 28, 32, 36): overlap search with CPU qkv_a + q_b
            card_lists(3 + (l - DEC_FIRST) / 4, (p0_ + B) / ratio(l) > TOPK && card_search_);
        }
    }
    Act ax[MAX_STEP] = {}; float * out[MAX_STEP] = {};
    for (int b = 0; b < B; ++b) { ax[b] = act_at(me.ax[b], E); out[b] = me.qkv[b]; }
    mul_part(w.qkv_a, nd, k, B, ax, out);
    if (dr) { const Range r = split(D / N_NODE, TPN, k); for (int b = 0; b < B; ++b) out[b] = me.kvd[b] + r.b; q8_mul(B, w.kv8.row(nd, r.b), w.kv8.stride, r.e - r.b, E, ax, out); }
    if (is_kv_source(l)) {
        for (int b = 0; b < B; ++b) out[b] = me.comp[b][0];
        mul_part(w.comp_kv, nd, k, B, ax, out);
        if (ratio(l) == 2) { for (int b = 0; b < B; ++b) out[b] = me.comp[b][1]; mul_part(w.comp_gate, nd, k, B, ax, out); }
    }
    if (is_index_layer(l) && !(card_ && card_search_)) { for (int b = 0; b < B; ++b) out[b] = me.iw[b]; mul_part(w.ix_proj, nd, k, B, ax, out); }
    pool_.all.wait(t); tick(t, 3);

    finish_mix(c, w.attn, 2 * l);
    const int PN = w.qkv_a.per_node;
    for (int b = 0; b < B; ++b) { // qr, normalised up to its scale
        const Range r = split(QR / 32, TPN, k);
        alignas(32) float v[96]; const Act a = act_at(me.aqr[b], QR);
        float ss = 0;
        for (int i = r.b; i < r.e; ++i) {
            const float * s = c.all[i * 32 / PN]->qkv[b] + i * 32 % PN;
            ss += sum_sq(s, 32);
            for (int j = 0; j < 32; j += 8) _mm256_store_ps(v + j, _mm256_mul_ps(_mm256_loadu_ps(s + j), _mm256_loadu_ps(w.qr_norm + 32 * i + j)));
            quantise(v - 32 * i, a, i, i + 1);
        }
        me.qss[b][k] = ss;
    }
    const int kb = TPN - 1 - k;
    if (kb < B) { // this token's row of the window, the node's own copy
        alignas(32) float v[D];
        if (dr) gather(v, D / N_NODE, [&](int n) { return c.all[n]->kvd[kb]; });
        else for (int i = 0; i < D; i += 32) memcpy(v + i, c.all[(QR + i) / PN]->qkv[kb] + (QR + i) % PN, 128);
        const float s = 1.0f / std::sqrt(sum_sq(v, D) / D + NORM_EPS);
        for (int i = 0; i < D; ++i) v[i] *= s * w.kv_norm[i];
        rope_apply(rope_at(p0_ + kb, yarn), v + D - ROT);
        win_d(nd, l, p0_ + kb) = to_i16(v, win(nd, l, p0_ + kb), D);
        if (trace && nd == 0) memcpy(me.o[kb][0], v, sizeof v);
    }
    pool_.node.wait(t);
    if (card && dr && t == 1) { // the block's own rows are made here (its attn_kv is Q8), then read by both sides
        GpuAttIn & in = *card_->lists[8]; in.n_up = 0; in.same = 0;
        for (int b = 0; b < B; ++b) { in.nk[b] = 0; in.up[in.n_up++] = {win(1, l, p0_ + b), win_d(1, l, p0_ + b), l * 256 + ((p0_ + b) & 255)}; }
        job_att_ = gpu_att2(card_->gpu(), l, &in, std::max(lo_of(l), p0_ - DR_CTX), card_y_, card_->ng(B), true);
    }
    TRACE("kv_rope", l, D, memcpy(out, nb_[0]->o[b][0], D * 4));
    if (is_kv_source(l)) compress(c, l);
    tick(t, 4);
    if (card && is_index_layer(l) && is_kv_source(l) && t == 1) { // post search before CPU q_b so GPU and CPU overlap
        card_lists(source_slot(l), (p0_ + B) / ratio(l) > TOPK && card_search_);
    }

    // queries of the node's heads (independent of pick, overlaps with GPU index search)
    const int nh = cg * HEADS_PER_GRP / N_NODE, h0 = nd * nh;
    if (cg > 0) {
        Act aq[MAX_STEP] = {};
        for (int b = 0; b < B; ++b) { aq[b] = act_at(me.aqr[b], QR); out[b] = me.q[b][0]; }
        mul_part(wg.q_b, nd, k, B, aq, out);
        for (int b = k; b < B; b += TPN) { float s = 0; for (int i = 0; i < TPN; ++i) s += me.qss[b][i]; me.cq[b] = 1.0f / std::sqrt(s / QR + NORM_EPS); }
        pool_.node.wait(t); tick(t, 6);
        for (int i = k; i < B * nh; i += TPN) {
            const int b = i / nh, h = i % nh; float * q = me.q[b][h];
            rope_apply(rope_at(p0_ + b, yarn), q + D - ROT);
            const __m256 s = _mm256_set1_ps(me.cq[b] / std::sqrt((float) D));
            for (int j = 0; j < D; j += 8) _mm256_store_ps(q + j, _mm256_mul_ps(s, _mm256_load_ps(q + j)));
        }
        pool_.node.wait(t);
        TRACE("q_rope", l, cg * HEADS_PER_GRP * D, for (int n = 0; n < N_NODE; ++n) memcpy(out + n * nh * D, nb_[n]->q[b], (size_t) nh * D * 4); for (int i = 0; i < cg * HEADS_PER_GRP * D; ++i) out[i] *= std::sqrt((float) D));
        tick(t, 7);
    }
    if (is_index_layer(l)) pick(c, l);
    tick(t, 5);

    if (cg > 0) {
        // rows: the window, then the picked compressed ones; a thread takes a slice of the list for all heads and queries
        const int wlo = std::max(dr ? p0_ - DR_CTX : p0_ - (WIN - 1), lo_of(l)), nw = p0_ + B - wlo;
        const KList & kl = me.kl;
        const int nk = ratio(l) ? kl.n : 0, st = ratio(l) ? source_slot(kv_source(l)) : 0;
        const Range rr = split(nw + nk, TPN, k);
        const int n = rr.e - rr.b, ns = (n + 7) & ~7, np = B * nh;
        // a few rows at a time for every head: they stay in L1, the int16 rows in L2 for the second pass
        float * f = (float *) c.scratch, * sc = f + 8 * D;             // [8][D], [np][ns]
        const int16_t ** kp = (const int16_t **) (sc + (size_t) np * (size_t) ns); float * kd = (float *) (kp + n + 8); uint8_t * vis = (uint8_t *) (kd + n);
        for (int i = 0; i < n; ++i) {
            const int j = rr.b + i;
            if (j < nw) {
                const int p = wlo + j; uint8_t v = 0;
                for (int b = 0; b < B; ++b) if (dr || (p <= p0_ + b && p > p0_ + b - WIN)) v |= (uint8_t) (1 << b); // the draft's block sees all of itself
                kp[i] = win(nd, l, p); kd[i] = win_d(nd, l, p); vis[i] = v;
            } else { const uint32_t r = kl.row[j - nw]; kp[i] = cv_->row[nd][st] + (size_t) r * D; kd[i] = cv_->row_d[nd][st][r]; vis[i] = kl.vis[j - nw]; }
        }
        for (int i = n; i < n + 8; ++i) kp[i] = n ? kp[n - 1] : nullptr;
        for (int i = 0; i < n; i += 4) {
            const int m = std::min(4, n - i);
            uint8_t vmask = 0;
            for (int r = 0; r < m; ++r) { k_to_f32(kp[i + r], kd[i + r], f + r * D, D, kp[i + r + 4]); vmask |= vis[i + r]; }
            for (int b = 0; b < B; ++b) {
                if (!((vmask >> b) & 1)) continue;
                for (int h = 0; h < nh; ++h) {
                    const float * q = me.q[b][h]; float * s = sc + (size_t) (b * nh + h) * (size_t) ns + i;
                    if (m == 4) dot4(f, q, D, s); else for (int r = 0; r < m; ++r) s[r] = dot1(f + r * D, q, D);
                }
            }
        }
        tick(t, 26);
        const __m256 ninf = _mm256_set1_ps(-INFINITY);
        for (int p = 0; p < np; ++p) {
            const int b = p / nh, h = p % nh; float * s = sc + (size_t) p * (size_t) ns;
            for (int i = n; i < ns; ++i) s[i] = -INFINITY;
            float mx = -INFINITY;
            for (int j = 0; j < n; ++j) { if (vis[j] >> b & 1) mx = std::max(mx, s[j]); else s[j] = -INFINITY; }
            memset(me.acc[k] + (size_t) (b * HN + h) * D, 0, D * 4);
            me.mx[k][b][h] = mx; me.sm[k][b][h] = 0;
            if (mx == -INFINITY) { for (int i = 0; i < ns; ++i) s[i] = 0; continue; }
            const __m256 m = _mm256_set1_ps(mx); __m256 sum = _mm256_setzero_ps();
            for (int j = 0; j < ns; j += 8) {
                const __m256 v = _mm256_loadu_ps(s + j), e = _mm256_andnot_ps(_mm256_cmp_ps(v, ninf, _CMP_EQ_OQ), vexp(_mm256_sub_ps(v, m)));
                _mm256_storeu_ps(s + j, e); sum = _mm256_add_ps(sum, e);
            }
            me.sm[k][b][h] = hsum(sum);
        }
        for (int i = 0; i < n; i += 8) {
            const int m = std::min(8, n - i);
            uint8_t vmask = 0;
            for (int r = 0; r < m; ++r) vmask |= vis[i + r];
            uint8_t masks[MAX_STEP * HN];
            uint8_t row_need = 0;
            for (int b = 0; b < B; ++b) {
                if (!((vmask >> b) & 1)) continue;
                for (int h = 0; h < nh; ++h) {
                    const float * s = sc + (size_t) (b * nh + h) * (size_t) ns + i;
                    const uint8_t nzmask = (uint8_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(s), _mm256_setzero_ps(), _CMP_GT_OQ));
                    masks[b * nh + h] = nzmask;
                    row_need |= nzmask;
                }
            }
            if (!row_need) continue;
            for (int r = 0; r < m; ++r) if ((row_need >> r) & 1) k_to_f32(kp[i + r], kd[i + r], f + r * D, D);
            for (int b = 0; b < B; ++b) {
                if (!((vmask >> b) & 1)) continue;
                for (int h = 0; h < nh; ++h) {
                    const uint8_t nzmask = masks[b * nh + h];
                    if (!nzmask) continue;
                    const float * s = sc + (size_t) (b * nh + h) * (size_t) ns + i;
                    float * y = me.acc[k] + (size_t) (b * HN + h) * D;
                    if (nzmask == 0xff) mad8(f, s, D, y);
                    else {
                        const float * vp[8]; float wt[8]; int nz = 0;
                        for (int mm = nzmask; mm; mm &= mm - 1) { const int r = __builtin_ctz(mm); vp[nz] = f + r * D; wt[nz++] = s[r]; }
                        if (nz >= 4) { mad4p(vp[0], vp[1], vp[2], vp[3], wt, D, y); for (int r = 4; r < nz; ++r) mad1(vp[r], wt[r], D, y); }
                        else { for (int r = 0; r < nz; ++r) mad1(vp[r], wt[r], D, y); }
                    }
                }
            }
        }
        tick(t, 27); pool_.node.wait(t); tick(t, 8);
        constexpr int CH = 4, CW = D / CH; // (head, a quarter of its dims) at a time; the rotated dims sit in the last quarter
        for (int i = k; i < B * nh * CH; i += TPN) {
            const int b = i / (nh * CH), h = i / CH % nh, q = i % CH;
            float mx = w.sink[h0 + h]; for (int j = 0; j < TPN; ++j) mx = std::max(mx, me.mx[j][b][h]);
            float f[TPN], tot = std::exp(w.sink[h0 + h] - mx);
            for (int j = 0; j < TPN; ++j) { f[j] = me.mx[j][b][h] == -INFINITY ? 0.0f : std::exp(me.mx[j][b][h] - mx); tot += f[j] * me.sm[j][b][h]; }
            float * o = me.o[b][h] + q * CW;
            memset(o, 0, CW * 4);
            for (int j = 0; j < TPN; ++j) if (f[j] > 0) mad1(me.acc[j] + (size_t) (b * HN + h) * D + q * CW, f[j] / tot, CW, o);
            if (q == CH - 1) rope_apply(rope_at(p0_ + b, yarn), me.o[b][h] + D - ROT, true);
        }
        TRACE("attn", l, cg * HEADS_PER_GRP * D, for (int n = 0; n < N_NODE; ++n) memcpy(out + n * nh * D, nb_[n]->o[b], (size_t) nh * D * 4));
        pool_.all.wait(t); tick(t, 9);

        const int og = cg * GRP_OUT / N_NODE, g_lo = nd * og / GRP_OUT, g_hi = (nd * og + og - 1) / GRP_OUT; // groups the node's rows belong to
        const int gb = GRP_IN / 32, need = (g_hi - g_lo + 1) * gb;
        for (int b = 0; b < B; ++b) {
            const Range r = split(need, TPN, k);
            for (int i = r.b; i < r.e; ) {
                const int g = g_lo + i / gb, bl = i % gb, h = g * HEADS_PER_GRP + bl / 16, e = std::min({r.e - i, gb - bl, 16 - bl % 16});
                quantise(c.all[h / nh]->o[b][h % nh] - (bl / 16) * D, act_at(me.ag[b][g], GRP_IN), bl, bl + e);
                i += e;
            }
        }
        pool_.node.wait(t); tick(t, 10);
        { // wo_a: the thread's rows may straddle two groups
            const Range r = split(og, TPN, k);
            for (int i = r.b; i < r.e; ) {
                const int row = nd * og + i, g = row / GRP_OUT, e = std::min(r.e - i, GRP_OUT - row % GRP_OUT);
                Act a[MAX_STEP]; for (int b = 0; b < B; ++b) { a[b] = act_at(me.ag[b][g], GRP_IN); out[b] = me.oa[b] + i; }
                q6_mul(B, wg.wo_a.row(nd, i), wg.wo_a.stride, e, GRP_IN, a, out);
                i += e;
            }
        }
        pool_.all.wait(t); tick(t, 11);
        TRACE("attn_wo_a", l, cg * GRP_OUT, for (int n = 0; n < N_NODE; ++n) memcpy(out + n * og, nb_[n]->oa[b], (size_t) og * 4));
        for (int b = 0; b < B; ++b) {
            const Range r = split(cg * GRP_OUT / 32, TPN, k);
            for (int i = r.b; i < r.e; ++i) {
                const int col = i * 32;
                quantise(c.all[col / og]->oa[b] + col % og - col, act_at(me.ao[b], cg * GRP_OUT), i, i + 1);
            }
        }
        pool_.node.wait(t); tick(t, 12);
        { // wo_b: the thread's own columns
            Act a[MAX_STEP]; for (int b = 0; b < B; ++b) { a[b] = act_at(me.ao[b], cg * GRP_OUT); out[b] = me.y[b] + k * TC; }
            q6_mul(B, wg.wo_b.row(nd, k * TC), wg.wo_b.stride, TC, cg * GRP_OUT, a, out);
        }
    }
    tick(t, 13);
    TRACE("attn_out", l, E, gather(out, NC, [&](int n) { return nb_[n]->y[b]; }));
}

// New compressed rows of a source layer and their index keys.
void Engine::compress(Ctx & c, int l) {
    const LayerW & w = m_->l[l];
    NodeBuf & me = *c.me;
    const int st = source_slot(l), r = ratio(l);
    constexpr int PN = D / N_NODE;
    if (r == 2 && c.nd == 0) for (int b = c.k; b < c.B; b += TPN) for (int z = 0; z < 2; ++z) {
        float * o = pool_in(st, p0_ + b, z);
        gather(o, PN, [&](int k) { return c.all[k]->comp[b][z]; });
        for (int i = 0; i < D; ++i) o[i] *= me.cx[b];
    }
    if (r == 2) pool_.all.wait(c.t);
    const int first = p0_ / r, last = (p0_ + c.B) / r; // rows completed by this step
    for (int row = first + c.k; row < last; row += TPN) {
        alignas(32) float v[D];
        if (r == 1) gather(v, PN, [&](int k) { return c.all[k]->comp[row - p0_][0]; });
        else {
            const float * s0 = pool_in(st, 2 * row, 0), * s1 = pool_in(st, 2 * row + 1, 0), * g0 = pool_in(st, 2 * row, 1), * g1 = pool_in(st, 2 * row + 1, 1);
            for (int i = 0; i < D; ++i) { const float a = 1.0f / (1.0f + std::exp(g1[i] - g0[i])); v[i] = a * s0[i] + (1.0f - a) * s1[i]; }
        }
        const float s = 1.0f / std::sqrt(sum_sq(v, D) / D + NORM_EPS);
        for (int i = 0; i < D; ++i) v[i] *= s * w.comp_norm[i];
        if (c.nd == row % N_NODE) { // the key is made once, from the row before its rope
            alignas(64) char ab[act_bytes(D)]; const Act a = act_at(ab, D); quantise(v, a, 0, D / 32);
            alignas(32) float ik[IDX_D];
            for (int k = 0; k < N_NODE; ++k) { float * o = ik + k * (IDX_D / N_NODE); q6_mul(1, w.ix_k.row(k, 0), w.ix_k.stride, IDX_D / N_NODE, D, &a, &o); }
            const float ks = 1.0f / std::sqrt(sum_sq(ik, IDX_D) / IDX_D + NORM_EPS);
            for (int i = 0; i < IDX_D; ++i) ik[i] *= ks * w.ixk_norm[i];
            rope_apply(rope_at((int64_t) row * r, true), ik + IDX_D - ROT);
            cv_->key_d[st][row] = to_i16(ik, cv_->key[st] + (size_t) row * IDX_D, IDX_D);
        }
        rope_apply(rope_at((int64_t) row * r, true), v + D - ROT);
        cv_->row_d[c.nd][st][row] = to_i16(v, cv_->row[c.nd][st] + (size_t) row * D, D);
    }
    pool_.all.wait(c.t);
    TRACE("comp_row", l, D, if (Conv::rows(st, p0_ + b + 1) > Conv::rows(st, p0_ + b)) { const int q = Conv::rows(st, p0_ + b); k_to_f32(cv_->row[0][st] + (size_t) q * D, cv_->row_d[0][st][q], (float *) nb_[0]->o[0][0], D); memcpy(out, nb_[0]->o[0][0], D * 4); } else memset(out, 0, D * 4));
    TRACE("lid_k_new", l, IDX_D, if (Conv::rows(st, p0_ + b + 1) > Conv::rows(st, p0_ + b)) { const int q = Conv::rows(st, p0_ + b); for (int i = 0; i < IDX_D; ++i) out[i] = (float) cv_->key[st][(size_t) q * IDX_D + (size_t) i] * cv_->key_d[st][q]; } else memset(out, 0, IDX_D * 4));
}

// The compressed rows each query reads, as one list per node.
void Engine::pick(Ctx & c, int l) {
    const LayerW & w = m_->l[l];
    NodeBuf & me = *c.me;
    const int st = source_slot(kv_source(l)), r = ratio(l), B = c.B, nmax = (p0_ + B) / r;
    if (card_ && c.t == 1) {
        const int gi = l < DEC_FIRST ? source_slot(l) : 3 + (l - DEC_FIRST) / 4;
        const bool search = nmax > TOPK && card_search_;
        if (search) {
            gpu_wait(card_->gpu(), job_pick_);
            const int * o = card_->pick_out + gi * MAX_STEP * TOPK;
            for (int b = 0; b < B; ++b) { const int nv = (p0_ + b + 1) / r; npick_[b] = std::min(nv, TOPK); for (int i = 0; i < npick_[b]; ++i) picks_[(size_t) (b * TOPK + i)] = nv <= TOPK ? i : o[b * TOPK + i]; }
        }
    }
    if (nmax > TOPK && card_ && card_search_) pool_.all.wait(c.t);
    else if (nmax > TOPK) {
        Act aq[MAX_STEP] = {}; float * out[MAX_STEP] = {};
        for (int b = 0; b < B; ++b) { aq[b] = act_at(me.aqr[b], QR); out[b] = me.iq[b]; }
        mul_part(w.ix_q, c.nd, c.k, B, aq, out);
        pool_.all.wait(c.t);
        alignas(32) static thread_local float q[MAX_STEP][IDX_H][IDX_D], wt[MAX_STEP][IDX_H];
        for (int b = 0; b < B; ++b) {
            gather(q[b][0], IDX_H * IDX_D / N_NODE, [&](int k) { return c.all[k]->iq[b]; });
            gather(wt[b], IDX_H / N_NODE, [&](int k) { return c.all[k]->iw[b]; });
            const Rope rp = rope_at(p0_ + b, true);
            for (int h = 0; h < IDX_H; ++h) rope_apply(rp, q[b][h] + IDX_D - ROT);
        }
        for (int pg = slot_of(c.t); pg * 16 < nmax; pg += N_THREAD) for (int i = pg * 16; i < std::min(nmax, pg * 16 + 16); ++i) {
            alignas(32) float kv[IDX_D];
            k_to_f32(cv_->key[st] + (size_t) i * IDX_D, cv_->key_d[st][i], kv, IDX_D);
            for (int b = 0; b < B; ++b) {
                float s = 0;
                for (int h = 0; h < IDX_H; h += 4) {
                    alignas(16) float d[4];
                    dot4(q[b][h], kv, IDX_D, d);
                    for (int j = 0; j < 4; ++j) s += wt[b][h + j] * std::max(0.0f, d[j]);
                }
                score_[(size_t) b * (size_t) (cv_->n_ctx + 1) + (size_t) i] = s;
            }
        }
        pool_.all.wait(c.t);
        for (int b = 0; b < B; ++b) if (c.t == b) {
            const float * s = score_ + (size_t) b * (size_t) (cv_->n_ctx + 1);
            const int nv = (p0_ + b + 1) / r;
            std::vector<int32_t> id((size_t) nv); for (int i = 0; i < nv; ++i) id[(size_t) i] = i;
            npick_[b] = std::min(nv, TOPK);
            if (nv > TOPK) std::nth_element(id.begin(), id.begin() + TOPK, id.end(), [&](int x, int y) { return s[x] > s[y] || (s[x] == s[y] && x < y); });
            std::sort(id.begin(), id.begin() + npick_[b]);
            std::copy(id.begin(), id.begin() + npick_[b], picks_.begin() + b * TOPK);
        }
        pool_.all.wait(c.t);
        TRACE("lid_top_k", l, TOPK, for (int i = 0; i < TOPK; ++i) out[i] = i < npick_[b] ? (float) picks_[(size_t) (b * TOPK + i)] : -1.0f);
    }
    if (card_ && c.t == 1) { // the card's own copy of the lists, as pool slots
        const int gi = l < DEC_FIRST ? source_slot(l) : 3 + (l - DEC_FIRST) / 4;
        GpuAttIn & in = *card_->lists[gi]; in.n_up = 0; in.same = 0;
        card_->begin();
        const int16_t * src = cv_->row[1][st]; const float * sd = cv_->row_d[1][st];
        for (int b = 0; b < B; ++b) {
            const int nv = (p0_ + b + 1) / r, n = std::min(nv, TOPK);
            in.nk[b] = n;
            for (int i = 0; i < n; ++i) { const int x = nmax > TOPK ? picks_[(size_t) (b * TOPK + i)] : i; in.lst[b][i] = (uint32_t) card_->slot(st, x, src + (size_t) x * D, sd[x], in); }
        }
        job_att_ = gpu_att2(card_->gpu(), l, &in, lo_of(l), card_y_, card_->ng(B));
    }
    if (c.k == 0) {
        KList & kl = me.kl; kl.n = 0;
        if (nmax <= TOPK) {
            for (int i = 0; i < nmax; ++i) { uint8_t v = 0; for (int b = 0; b < B; ++b) if (i < (p0_ + b + 1) / r) v |= (uint8_t) (1 << b); kl.row[i] = (uint32_t) i; kl.vis[i] = v; }
            kl.n = nmax;
        } else {
            uint8_t * mk = me.mark->data();
            for (int b = 0; b < B; ++b) for (int i = 0; i < npick_[b]; ++i) { const int x = picks_[(size_t) (b * TOPK + i)]; if (!mk[x]) kl.row[kl.n++] = (uint32_t) x; mk[x] |= (uint8_t) (1 << b); }
            for (int i = 0; i < kl.n; ++i) { kl.vis[i] = mk[kl.row[i]]; mk[kl.row[i]] = 0; }
        }
    }
    pool_.node.wait(c.t);
}

void Engine::ffn(Ctx & c, int l) {
    const LayerW & w = m_->l[l];
    NodeBuf & me = *c.me;
    const int B = c.B, nd = c.nd, k = c.k, t = c.t;
    pool_.all.wait(t); tick(t, 16);
    pull_x(c, true);
    pool_.node.wait(t); tick(t, 17);
    Act ax[MAX_STEP]; float * out[MAX_STEP];
    for (int b = 0; b < B; ++b) ax[b] = act_at(me.ax[b], E);
    const int NE = w.n_exp, EN = NE / N_NODE, NU = w.n_used;
    const bool card = card_ && (l < N_LAYER || card_->plan.draft);
    { // router
        const Range r = split(EN, TPN, k);
        for (int b = 0; b < B; ++b) out[b] = me.rt[b] + r.b;
        q8_mul(B, w.router.row(nd, r.b), w.router.stride, r.e - r.b, E, ax, out);
    }
    pool_.all.wait(t); tick(t, 18);
    finish_mix(c, w.ffn, 2 * l + 1);
    for (int b = k; b < B; b += TPN) {
        alignas(32) float p[N_EXP], s[N_EXP];
        for (int i = 0; i < NE; i += 8) { // EN is a multiple of 8
            const __m256 v = vsqrt_softplus(_mm256_mul_ps(_mm256_set1_ps(me.cx[b]), _mm256_load_ps(c.all[i / EN]->rt[b] + i % EN)));
            _mm256_store_ps(p + i, v); _mm256_store_ps(s + i, _mm256_add_ps(v, _mm256_loadu_ps(w.bias + i)));
        }
        float sum = 0;
        for (int j = 0; j < NU; ++j) { int m = 0; for (int i = 1; i < NE; ++i) if (s[i] > s[m]) m = i; me.ex[b][j] = m; s[m] = -INFINITY; sum += p[m]; }
        for (int j = 0; j < NU; ++j) me.ew[b][j] = p[me.ex[b][j]] / sum * MOE_SCALE;
    }
    pool_.node.wait(t); tick(t, 19);
    if (card && t == 1) {
        if (card_->shexp(l)) job_ff_ = gpu_shexp(card_->gpu(), l, me.ax[0], me.cx, card_y_);
        if (card_->plan.engram && (l == 0 || l == 1)) job_eg_[l] = gpu_engram(card_->gpu(), l, me.an[l][0], card_ekv_[l], 0, 1); // while the CPU reads experts
    }
    TRACE("ffn_moe_topk", l, N_USED, for (int j = 0; j < N_USED; ++j) out[j] = (float) nb_[0]->ex[b][j]);
    TRACE("ffn_moe_weights_scaled", l, N_USED, memcpy(out, nb_[0]->ew[b], N_USED * 4));

    // distinct experts with the (token, place) pairs that use them
    struct Use { int e, n; int8_t b[MAX_STEP], j[MAX_STEP]; } use[MAX_STEP * N_USED];
    int nu = 0;
    for (int b = 0; b < B; ++b) for (int j = 0; j < NU; ++j) {
        int i = 0; while (i < nu && use[i].e != me.ex[b][j]) ++i;
        if (i == nu) { use[nu].e = me.ex[b][j]; use[nu++].n = 0; }
        use[i].b[use[i].n] = (int8_t) b; use[i].j[use[i].n++] = (int8_t) j;
    }
    constexpr int FN = FF / N_NODE;
    const Range fr = split(FN, TPN, k);
    const int nr = fr.e - fr.b;
    alignas(32) float up[MAX_STEP][64] = {}, gt[MAX_STEP][64] = {};
    const auto glu = [&](const float * g, const float * u, float cx, float * o) {
        const __m256 s = _mm256_set1_ps(cx), hi = _mm256_set1_ps(CLAMP), lo = _mm256_set1_ps(-CLAMP);
        for (int i = 0; i < nr; i += 8) {
            const __m256 a = vsilu(_mm256_min_ps(_mm256_mul_ps(s, _mm256_load_ps(g + i)), hi));
            const __m256 v = _mm256_mul_ps(a, _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(s, _mm256_load_ps(u + i)))));
            if (i + 8 <= nr) _mm256_storeu_ps(o + i, v);
            else { alignas(32) float x[8]; _mm256_store_ps(x, v); memcpy(o + i, x, (size_t) (nr - i) * 4); }
        }
    };
    for (int z = 0; z < nu; ++z) { // each thread starts at another expert, so the streams spread over the memory
        const Use & u = use[(z + k * nu / TPN) % nu];
        Act a[MAX_STEP]; float * ou[MAX_STEP], * og[MAX_STEP];
        for (int i = 0; i < u.n; ++i) { a[i] = ax[u.b[i]]; ou[i] = up[i]; og[i] = gt[i]; }
        fp4_mul(u.n, w.exp_up(u.e, nd), fr.b, nr, E, a, ou);
        fp4_mul(u.n, w.exp_gate(u.e, nd), fr.b, nr, E, a, og);
        for (int i = 0; i < u.n; ++i) glu(gt[i], up[i], me.cx[u.b[i]], me.ea[u.b[i] * N_USED + u.j[i]] + fr.b);
    }
    if (w.sh_up.rows) {
        for (int b = 0; b < B; ++b) out[b] = up[b];
        q6_mul(B, w.sh_up.row(nd, fr.b), w.sh_up.stride, nr, E, ax, out);
        for (int b = 0; b < B; ++b) out[b] = gt[b];
        q6_mul(B, w.sh_gate.row(nd, fr.b), w.sh_gate.stride, nr, E, ax, out);
        for (int b = 0; b < B; ++b) glu(gt[b], up[b], me.cx[b], me.sa[b] + fr.b);
    }
    tick(t, 20);
    pool_.all.wait(t); tick(t, 21);
    {
        const int fb = FF / 32, np = B * N_USED + (w.sh_up.rows ? B : 0); // blocks of every (token, expert) row
        const Range r = split(np * fb, TPN, k);
        for (int i = r.b; i < r.e; ) {
            const int p = i / fb, bl = i % fb, sn = bl / (fb / N_NODE), e = std::min(r.e - i, (sn + 1) * (fb / N_NODE) - bl);
            const float * s = p < B * N_USED ? c.all[sn]->ea[p] : c.all[sn]->sa[p - B * N_USED];
            quantise(s - sn * FN, act_at(p < B * N_USED ? me.ae[p] : me.as[p - B * N_USED], FF), bl, bl + e);
            i += e;
        }
    }
    pool_.node.wait(t); tick(t, 22);
    { // down: the thread's own columns
        alignas(32) float tmp[MAX_STEP][TC];
        for (int b = 0; b < B; ++b) memset(me.y[b] + k * TC, 0, TC * 4);
        for (int z = 0; z < nu; ++z) {
            const Use & u = use[(z + k * nu / TPN) % nu];
            Act a[MAX_STEP];
            for (int i = 0; i < u.n; ++i) { a[i] = act_at(me.ae[u.b[i] * N_USED + u.j[i]], FF); out[i] = tmp[i]; }
            fp4_mul(u.n, w.exp_down(u.e, nd), k * TC, TC, FF, a, out);
            for (int i = 0; i < u.n; ++i) mad1(tmp[i], me.ew[u.b[i]][u.j[i]], TC, me.y[u.b[i]] + k * TC);
        }
        TRACE("ffn_moe_out", l, E, gather(out, NC, [&](int n) { return nb_[n]->y[b]; }));
        if (w.sh_down.rows) {
            Act a[MAX_STEP]; for (int b = 0; b < B; ++b) { a[b] = act_at(me.as[b], FF); out[b] = tmp[b]; }
            q6_mul(B, w.sh_down.row(nd, k * TC), w.sh_down.stride, TC, FF, a, out);
            for (int b = 0; b < B; ++b) mad1(tmp[b], 1.0f, TC, me.y[b] + k * TC);
        }
    }
    tick(t, 23);
    TRACE("ffn_out", l, E, gather(out, NC, [&](int n) { return nb_[n]->y[b]; }));
}

void Engine::head(Ctx & c, float * lg) {
    NodeBuf & me = *c.me;
    pool_.all.wait(c.t);
    pull_x(c, true);
    pool_.node.wait(c.t);
    if (card_ && card_->head_rows && c.t == 1) job_head_ = gpu_head(card_->gpu(), me.ax[0], lg + card_->head_row0, N_VOCAB);
    pool_.all.wait(c.t);
    float cx[MAX_STEP];
    for (int b = 0; b < c.B; ++b) { float s = 0; for (int k = 0; k < N_NODE; ++k) s += c.all[k]->nsum[b][MIX + 1]; cx[b] = 1.0f / std::sqrt(s / E + NORM_EPS); }
    const Mat & m = m_->out;
    const Range r = split(m.per_node, TPN, c.k);
    Act a[MAX_STEP]; float * out[MAX_STEP];
    for (int b = 0; b < c.B; ++b) { a[b] = act_at(me.ax[b], E); out[b] = lg + (size_t) b * N_VOCAB + c.nd * m.per_node + r.b; }
    q6_mul(c.B, m.row(c.nd, r.b), m.stride, r.e - r.b, E, a, out);
    for (int b = 0; b < c.B; ++b) for (int i = 0; i < r.e - r.b; ++i) out[b][i] *= cx[b];
    if (card_ && card_->head_rows) {
        gpu_wait(card_->gpu(), job_head_);
        const Range g = split(card_->head_rows / 16, N_THREAD, slot_of(c.t));
        for (int b = 0; b < c.B; ++b) { float * o = lg + (size_t) b * N_VOCAB + card_->head_row0; for (int i = g.b * 16; i < g.e * 16; ++i) o[i] *= cx[b]; }
    }
}

// ---- conversations ----
// f(layer, first position, position after the last) of what a snapshot at n holds
template <class F> static void snap_rows(int n, int enc, int dec, int dr, const F & f) {
    for (int l = 0; l < N_ALL; ++l) { const int lo = l < DEC_FIRST ? enc : l < N_LAYER ? dec : dr, w = l < N_LAYER ? WIN - 1 : DR_CTX; f(l, std::max({0, lo, n - w}), n); }
}

void Engine::snapshot_at(int n, Snap & s) {
    s.n = n; s.enc_lo = std::min(enc_lo_, n); s.dec_lo = std::min(dec_lo_, n);
    s.dr_lo = dr_hi_ >= n ? std::min(dr_lo_, n) : n;
    std::vector<size_t> at(N_ALL + 1);
    snap_rows(n, s.enc_lo, s.dec_lo, s.dr_lo, [&](int l, int a, int z) { at[(size_t) l + 1] = at[(size_t) l] + (size_t) std::max(0, z - a); });
    s.rows.resize(at[N_ALL] * D); s.d.resize(at[N_ALL]);
    snap_rows(n, s.enc_lo, s.dec_lo, s.dr_lo, [&](int l, int a, int z) { size_t k = at[(size_t) l]; for (int p = a; p < z; ++p, ++k) { memcpy(&s.rows[k * D], win(0, l, p), D * 2); s.d[k] = win_d(0, l, p); } });
    if (n > 0) { s.pend.resize(3 * 2 * D); for (int i = 0; i < 6; ++i) memcpy(&s.pend[(size_t) i * D], pool_in(i / 2, n - 1, i % 2), D * 4); }
}

std::unique_ptr<Conv> Engine::restore(const Snap & s, std::unique_ptr<Conv> c) {
    if (card_) { gpu_stop(card_->gpu()); card_->forget_all(); cwin_lo_ = cwin_hi_ = 0; card_draft_ = true; }
    std::unique_ptr<Conv> old;
    if (c) { if (card_) cv_->unpin(); old = std::move(cv_); cv_ = std::move(c); }
    cv_->tok.resize((size_t) s.n);
    enc_lo_ = std::max(s.enc_lo, std::max(0, s.n - (WIN - 1))); dec_lo_ = std::max(s.dec_lo, std::max(0, s.n - (WIN - 1)));
    dr_lo_ = std::max(s.dr_lo, std::max(0, s.n - DR_CTX)); dr_hi_ = s.n;
    std::vector<size_t> at(N_ALL + 1);
    snap_rows(s.n, s.enc_lo, s.dec_lo, s.dr_lo, [&](int l, int a, int z) { at[(size_t) l + 1] = at[(size_t) l] + (size_t) std::max(0, z - a); });
    pool_.run([&](int t) {
        if (local_of(t) >= 4) return;                    // a few threads a node write its copy
        snap_rows(s.n, s.enc_lo, s.dec_lo, s.dr_lo, [&](int l, int a, int z) { if (l % 4 != local_of(t)) return; size_t k = at[(size_t) l]; for (int p = a; p < z; ++p, ++k) { memcpy(win(node_of(t), l, p), &s.rows[k * D], D * 2); win_d(node_of(t), l, p) = s.d[k]; } });
    });
    if (s.n > 0) for (int i = 0; i < 6; ++i) memcpy(pool_in(i / 2, s.n - 1, i % 2), &s.pend[(size_t) i * D], D * 4);
    return old;
}

std::unique_ptr<Conv> Engine::fork(const Conv & c, int n) {
    auto o = std::make_unique<Conv>(c.n_ctx);
    o->tok.assign(c.tok.begin(), c.tok.begin() + n);
    pool_.run([&](int t) {
        const int nd = node_of(t);
        for (int s = 0; s < 4; ++s) {
            const Range r = split(Conv::rows(s, n), TPN, local_of(t)), k = split(Conv::rows(s, n), N_THREAD, slot_of(t));
            memcpy(o->row[nd][s] + (size_t) r.b * D, c.row[nd][s] + (size_t) r.b * D, (size_t) (r.e - r.b) * D * 2);
            memcpy(o->row_d[nd][s] + r.b, c.row_d[nd][s] + r.b, (size_t) (r.e - r.b) * 4);
            memcpy(o->key[s] + (size_t) k.b * IDX_D, c.key[s] + (size_t) k.b * IDX_D, (size_t) (k.e - k.b) * IDX_D * 2);
            memcpy(o->key_d[s] + k.b, c.key_d[s] + k.b, (size_t) (k.e - k.b) * 4);
        }
    });
    return o;
}

// ---- the draft ----
struct DraftJob { int32_t last; int most; float temp; uint64_t (* key)(uint64_t, uint64_t); uint64_t seed, pos0; const float * stop; };

Engine::Draft Engine::draft(int32_t last, int most, float temp, uint64_t (* key)(uint64_t, uint64_t), uint64_t seed, uint64_t pos0, const float * stop) {
    Draft o;
    const int n = this->n();
    if (!can_draft() || most < 1) return o;
    if (dr_hi_ < n - DR_CTX) dr_lo_ = dr_hi_ = std::max(0, n - DR_CTX); // older rows are out of its window
    const DraftJob j{last, std::min(most, DR_BLOCK), temp, key, seed, pos0, stop};
    p0_ = n; B_ = DR_BLOCK;
    static thread_local int32_t block[DR_BLOCK]; block[0] = last; for (int i = 1; i < DR_BLOCK; ++i) block[i] = DR_NOISE;
    tok_ = block;
    if (card_) for (int b = 0; b < B_; ++b) for (int y = 0; y < 2; ++y) { const Rope r = rope_at(p0_ + b, y); memcpy(card_->ropes + ((size_t) b * 2 + (size_t) y) * ROT, &r, sizeof r); }
    if (card_) gpu_step(card_->gpu(), B_, p0_, card_->ropes);
    pool_.run([&](int t) { draft_step(t, j, o); });
    dr_hi_ = n; card_draft_ = false;
    return o;
}

// Rows of the draft's window for target tokens it has not seen: features -> fc -> norm -> each layer's attn_kv.
void Engine::draft_ctx(Ctx & c) {
    NodeBuf & me = *c.me;
    const int n = p0_;
    for (int p = std::max(dr_hi_, n - DR_CTX); p < n; p += MAX_STEP) {
        const int B = std::min(MAX_STEP, n - p);
        char * shared = me.dact;
        Act a[MAX_STEP]; float * out[MAX_STEP]; float tmp[MAX_STEP][TC];
        const Range r = split(DR_FEAT / 32, TPN, c.k);
        for (int b = 0; b < B; ++b) { a[b] = act_at(shared + act_bytes(DR_FEAT) * (size_t) b, DR_FEAT); quantise(features(p + b), a[b], r.b, r.e); out[b] = tmp[b]; }
        pool_.node.wait(c.t);
        const int c0 = slot_of(c.t) * TC;
        q6_mul(B, m_->dr_fc.row(c.nd, c.k * TC), m_->dr_fc.stride, TC, DR_FEAT, a, out);
        for (int b = 0; b < B; ++b) for (int i = 0; i < TC; ++i) ctxf_[(size_t) b * E + (size_t) (c0 + i)] = tmp[b][i] * m_->dr_ctx_norm[c0 + i]; // its scale falls out in the row's own norm
        pool_.all.wait(c.t);
        for (int b = 0; b < B; ++b) quantise(ctxf_ + (size_t) b * E, act_at(me.ax[b], E), c.k * (E / 32 / TPN), (c.k + 1) * (E / 32 / TPN));
        pool_.node.wait(c.t);
        for (int b = 0; b < B; ++b) a[b] = act_at(me.ax[b], E);
        const Range kr = split(D / N_NODE, TPN, c.k);
        for (int i = 0; i < DR_LAYER; ++i) {
            const LayerW & w = m_->l[N_LAYER + i];
            for (int b = 0; b < B; ++b) out[b] = me.dkvd[i][b] + kr.b;
            q8_mul(B, w.kv8.row(c.nd, kr.b), w.kv8.stride, kr.e - kr.b, E, a, out);
        }
        pool_.all.wait(c.t);
        for (int u = c.k; u < DR_LAYER * B; u += TPN) {
            const int i = u / B, b = u % B;
            const LayerW & w = m_->l[N_LAYER + i];
            alignas(32) float v[D]; gather(v, D / N_NODE, [&](int k) { return c.all[k]->dkvd[i][b]; });
            const float s = 1.0f / std::sqrt(sum_sq(v, D) / D + NORM_EPS);
            for (int z = 0; z < D; ++z) v[z] *= s * w.kv_norm[z];
            rope_apply(rope_at(p + b, false), v + D - ROT);
            win_d(c.nd, N_LAYER + i, p + b) = to_i16(v, win(c.nd, N_LAYER + i, p + b), D);
        }
        if (p + MAX_STEP < n) pool_.all.wait(c.t); else pool_.node.wait(c.t);
    }
}

void Engine::draft_sync() {
    const int n = this->n();
    if (!can_draft() || dr_hi_ >= n) return;
    if (dr_hi_ < n - DR_CTX) dr_lo_ = dr_hi_ = std::max(0, n - DR_CTX);
    p0_ = n;
    pool_.run([&](int t) {
        if (!tl_scratch) { tl_scratch = (char *) node_alloc(SCRATCH, node_of(t), true); _mm_setcsr(_mm_getcsr() | 0x8040); }
        Ctx c{t, node_of(t), local_of(t), 0, nb_[node_of(t)], nb_, tl_scratch};
        draft_ctx(c);
    });
    if (card_ && card_->plan.draft) card_draft_ = true; // the card gets its rows with the next draft
    dr_hi_ = n;
}

void Engine::draft_step(int t, const DraftJob & j, Draft & o) {
    if (!tl_scratch) { tl_scratch = (char *) node_alloc(SCRATCH, node_of(t), true); _mm_setcsr(_mm_getcsr() | 0x8040); }
    Ctx c{t, node_of(t), local_of(t), B_, nb_[node_of(t)], nb_, tl_scratch};
    NodeBuf & me = *c.me;
    if (t == 0) t_mark_ = now_ms();
    draft_ctx(c); tick(t, 28);
    if (card_ && card_->plan.draft && t == 1) { // the new rows, on the card
        GpuAttIn & in = *card_->rows; in.n_up = 0; in.same = 1;
        for (int p = std::max({card_draft_ ? 0 : dr_hi_, dr_lo_, p0_ - DR_CTX}); p < p0_; ++p) for (int i = 0; i < DR_LAYER; ++i) in.up[in.n_up++] = {win(1, N_LAYER + i, p), win_d(1, N_LAYER + i, p), (N_LAYER + i) * 256 + (p & 255)};
        if (in.n_up) job_att_ = gpu_rows(card_->gpu(), &in);
    }
    const int c0 = slot_of(t) * TC, lc = c.k * TC;
    for (int b = 0; b < c.B; ++b) {
        const uint16_t * e = m_->embd + (size_t) tok_[b] * E + c0; float * r = me.R[b][0] + lc;
        for (int i = 0; i < TC; i += 8) _mm256_store_ps(r + i, cvt_bf16(e + i));
        for (int i = 1; i < S; ++i) memcpy(me.R[b][i] + lc, r, TC * 4);
    }
    if (c.k == 0) for (int b = 0; b < c.B; ++b) { Mix & m = me.mix[1][b]; m = {}; m.pre[0] = 1.0f; }
    pool_.node.wait(t);
    columns(c, -1, 2 * N_LAYER);
    for (int l = N_LAYER; l < N_ALL; ++l) { attention(c, l); columns(c, 2 * l, 2 * l + 1); ffn(c, l); columns(c, 2 * l + 1, 2 * l + 2); }
    pool_.all.wait(t);
    const auto w1 = [&](int32_t tok, float * v) { for (int i = 0; i < MARKOV; i += 8) _mm256_store_ps(v + i, cvt_bf16(m_->markov1 + (size_t) tok * MARKOV + i)); };
    // members, not statics of this function: gcc takes an unescaped local static for unchanged across the barrier's atomics
    float & run = dr_run_; int32_t & prev = dr_prev_; bool & stop = dr_stop_; Best * best = dr_best_;
    const auto judge = [&](int i) { // thread 0: does token i get drafted?
        alignas(32) float v[MARKOV]; w1(prev, v);
        double s = hconf_[i]; for (int z = 0; z < MARKOV; ++z) s += (double) v[z] * m_->conf[E + z];
        o.conf[i] = sigmoid((float) s); run *= o.conf[i];
        stop = run < j.stop[i];
    };
    if (t == 0) {
        for (int b = 0; b < c.B; ++b) { double s = 0; for (int nd = 0; nd < N_NODE; ++nd) for (int i = 0; i < TPN; ++i) s += nb_[nd]->part[b][i][MIX + 2]; hconf_[b] = (float) s; }
        run = 1.0f; prev = j.last; o.n = 0; judge(0);
        int need = 1;
        if (!stop) {
            float rmax = run;
            while (need < j.most) {
                rmax *= sigmoid(hconf_[need] + m_->conf_markov_max + 1e-4f);
                if (rmax < j.stop[need]) break;
                ++need;
            }
        }
        dr_need_ = need;
    }
    pool_.all.wait(t);
    tick(t, 29);
    if (stop) return;                                    // no output head for a draft of nothing
    c.B = dr_need_;
    head(c, dlog_);
    pool_.all.wait(t); tick(t, 25);
    const Mat & m = m_->markov2;
    const Range r = split(m.per_node, TPN, c.k);
    const int row0 = c.nd * m.per_node + r.b, nr = r.e - r.b;
    float * bias = (float *) c.scratch;
    for (int i = 0; i < dr_need_; ++i) {
        alignas(64) char ab[act_bytes(MARKOV)]; const Act a = act_at(ab, MARKOV);
        alignas(32) float v[MARKOV]; w1(prev, v); quantise(v, a, 0, MARKOV / 32);
        q8_mul(1, m.row(c.nd, r.b), m.stride, nr, MARKOV, &a, &bias);
        float * lg = dlog_ + (size_t) i * N_VOCAB + row0;
        for (int z = 0; z < nr; ++z) lg[z] += bias[z];
        double bv; int id;
        if (j.temp > 0) id = row0 + noise_argmax(j.key(j.seed, j.pos0 + (uint64_t) i), lg, nr, row0, 1.0f / j.temp, &bv);
        else { id = 0; for (int z = 1; z < nr; ++z) if (lg[z] > lg[id]) id = z; bv = lg[id]; id += row0; }
        best[t] = {bv, id};
        pool_.all.wait(t);
        if (t == 0) {
            Best b = best[0]; for (int z = 1; z < N_THREAD; ++z) if (best[z].v > b.v || (best[z].v == b.v && best[z].id < b.id)) b = best[z];
            o.tok[i] = prev = b.id; o.n = i + 1;
            if (i + 1 < j.most) judge(i + 1); else stop = true;
        }
        pool_.all.wait(t); tick(t, 30);
        if (stop) return;
    }
}

} // namespace rx
