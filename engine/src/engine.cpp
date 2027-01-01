#include "engine.h"
#include "noise.h"
#include <algorithm>
#include <stdexcept>

namespace rx {

constexpr int NC = E / N_NODE, TC = E / N_THREAD;   // columns of a node, of a thread
constexpr int HN = N_HEAD / N_NODE;                 // most heads a node can have
constexpr int CW = 128;                             // dims of a K row taken at a time, so that rows, queries and sums stay in L1
constexpr int NP = 32;                              // partial sums a thread hands in per token: 24 mixes, |R|^2, |x|^2

// Reads of a socket's memory stop for want of request slots, and every socket has slots for its neighbours' memory that nothing else uses
// (docs/hardware-notes.md). So the rows of an expert on node n come in four parts, and node n - q reads part q: 13 threads start on part 0,
// one on each other part, beside a thread of part 0 on its core. That is as much as one thread keeps up with: larger parts are slower.
// A line must always be read by the same node: one that changes sides is slow at its next read, which costs more than the slots bring.
constexpr int UP_AT[5] = {0, 480, 512, 544, 576}, DOWN_AT[5] = {0, 1088, 1152, 1216, 1280}; // where the parts begin, in multiples of 16
static int moe_part(int k) { return k >= 10 && k < 13 ? k - 9 : 0; }

struct Mix { float pre[S], post[S], c[S * S]; };

struct KList { int n; uint32_t row[LANE_STEP * TOPK]; uint8_t vis[LANE_STEP * TOPK]; };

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
    alignas(64) float qc[D / CW][MAX_STEP * HN][CW]; // the queries, a piece of all of them at a time
    alignas(64) float mx[TPN][MAX_STEP][HN], sm[TPN][MAX_STEP][HN];
    float * acc[TPN];                               // each thread's sums over its rows: [D / CW][queries][CW]
    alignas(64) char  ag[MAX_STEP][N_GRP][act_bytes(GRP_IN)];
    alignas(64) float oa[MAX_STEP][N_GRP * GRP_OUT / N_NODE];
    alignas(64) char  ao[MAX_STEP][act_bytes(N_GRP * GRP_OUT)];
    KList kl[N_LANE], kl0;                          // the lists of every chat of the step
    Rope rope[MAX_STEP][2];                         // of the step's positions: plain, YaRN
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
    struct alignas(64) Next { std::atomic<int> up{0}, down{0}; } next[N_NODE]; // of the parts of the experts' rows that this node reads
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

Engine::Engine(const ModelOpts & o_, int n_ctx, const CardPlan * plan) : n_ctx_(n_ctx) {
    ModelOpts o = o_;
    if (plan) { for (int k = 0; k < 2; ++k) o.cpu_groups[k] = N_GRP - plan->groups[k]; o.cpu_shexp = plan->shexp_from; o.draft_split = plan->draft; o.cpu_engram = !plan->engram; o.cpu_out = 1.0f - (float) ((int) (plan->head * N_VOCAB / N_THREAD) * N_THREAD) / N_VOCAB; }
    m_ = std::make_unique<Model>(o, pool_);
    if (plan) {
        card_ = std::make_unique<Card>(m_->file(), m_->draft(), *plan, pool_);
        const int gone = (int) ((gpu_share_bytes(card_->gpu()) + 256) / gq6_group(E / 256) + 1) * 4, rest = (gone + 4 * N_THREAD - 1) / (4 * N_THREAD) * (4 * N_THREAD);
        can_share_ = rest <= card_->head_all;
        if (can_share_) { m_->out2_from = card_->head_all - rest; m_->pack_q6_slice(m_->out2, m_->file().get("output.weight"), E, card_->head_row0 + m_->out2_from, rest); }
    }
    const auto shared = [&](size_t n, int node) { void * p = card_ ? gpu_pin_alloc(n, node) : node_alloc(n, node); if (!p) throw std::runtime_error("no pinned memory"); return p; };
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
    }
    open(lanes_[0]);
    logits_ = (float *) shared((size_t) MAX_STEP * N_VOCAB * 4, -1);
    dlog_ = (float *) shared((size_t) N_LANE * N_LANE * DR_BLOCK * N_VOCAB * 4, -1);
    ctxf_ = (float *) node_alloc((size_t) MAX_STEP * E * 4, -1);
    hits_ = (Hit *) node_alloc((size_t) N_THREAD * MAX_STEP * TOPK * sizeof(Hit), -1); rank_ = (float *) node_alloc((size_t) MAX_STEP * (size_t) (n_ctx / CAND_SIZE + 1) * 4, -1);
    keep_ = (uint8_t *) node_alloc((size_t) MAX_STEP * (size_t) (n_ctx / CAND_SIZE + 1), -1);
    picks_.resize(MAX_STEP * TOPK);
    for (int k = 0; k < N_NODE; ++k) { card_y_[k] = nb_[k]->yg[0]; for (int e = 0; e < 2; ++e) card_ekv_[e][k] = nb_[k]->ekv[e][0][0]; }
    for (int l = 0; l < N_LAYER; ++l) for (int h = 0; h < 4; ++h) hot_exp_[l][h] = h;
}

void Engine::open(Lane & a) {
    for (int k = 0; k < N_NODE; ++k) {
        const size_t n = (size_t) N_ALL * RING * D * 2;
        a.win[k] = (int16_t *) (card_ && k == 1 ? gpu_pin_alloc(n, k) : node_alloc(n, k, true)); if (!a.win[k]) throw std::runtime_error("no pinned memory");
        a.wind[k] = (float *) node_alloc((size_t) N_ALL * RING * 4, k);
    }
    a.pin = (float *) node_alloc((size_t) 3 * RING * 2 * D * 4, -1);
    a.feat = (float *) node_alloc((size_t) FEATS * DR_FEAT * 4, -1);
    a.cv = std::make_unique<Conv>(n_ctx_); // last: it says that the lane is open
}
void Engine::use(int lane) { a_ = &lanes_[lane]; if (!a_->cv) open(*a_); }

void Engine::card_forget(Lane & a) { a.cwin_lo = a.cwin_hi = 0; a.cdr_lo = a.cdr_hi = 0; a.card_draft = true; }
void Engine::card_owner(Lane & a) { // the layout for one chat holds the rows of one
    if (shared_ || on_card_ == &a) return;
    card_->forget_all(); card_forget(a); on_card_ = &a;
}
void Engine::share(bool on) {
    if (!card_ || on == shared_) return;
    if (!can_share_) throw std::runtime_error("the card's share of the output head is too small for several chats");
    Card & k = *card_; const int groups = on ? m_->out2_from / 4 : k.head_all / 4;
    gpu_share(k.gpu(), on, groups);
    shared_ = on; on_card_ = nullptr; k.head_rows = groups * 4; k.pool0 = on ? N_LANE * GPU_WIN : GPU_WIN;
    k.forget_all(); for (Lane & a : lanes_) card_forget(a);
}

Engine::~Engine() {
    for (int k = 0; k < N_NODE; ++k) delete nb_[k]->mark;
} // the rest goes with the process

bool Engine::truncate(int n) {
    const int was = this->n();
    if (n >= was) return n == was;
    if (!can_truncate(n)) return false;
    Lane & a = *a_; a.cv->tok.resize((size_t) n);
    a.dr_hi = std::min(a.dr_hi, n); a.dr_lo = std::min(a.dr_lo, n);
    if (card_ && (shared_ || on_card_ == &a)) { // these rows will be other rows, perhaps made by the prompt path before the next step
        const int id = card_id(a);
        for (int s = 0; s < 4; ++s) { for (int i = Conv::rows(s, n); i < Conv::rows(s, was); ++i) card_->forget(id, s, i); int & h = card_->keys_held[id][s]; h = std::min(h, Conv::rows(s, n)); }
        a.cwin_hi = std::min(a.cwin_hi, n);
        a.cdr_hi = std::min(a.cdr_hi, n);
    }
    return true;
}

// What the card lacks before a step: window rows, registered memory for new compressed rows, index keys.
void Engine::card_begin() {
    Card & k = *card_;
    Gpu * g = k.gpu();
    constexpr int CHUNK = 8192; // rows registered at a time
    int want[N_LANE] = {};
    for (int i = 0; i < np_; ++i) {
        const Part & pt = part_[i]; Conv & cv = *pt.a->cv; const int n = pt.p0 + pt.n;
        card_owner(*pt.a); const int id = card_id(*pt.a); want[id] = n;
        for (int s = 0; s < 4; ++s) {
            while (cv.pinned[s] < std::min(Conv::rows(s, n) + 8, Conv::rows(s, cv.n_ctx))) {
                gpu_stop(g);
                const size_t a = (size_t) cv.pinned[s];
                if (!gpu_pin(cv.row[1][s] + a * D, (size_t) CHUNK * D * 2)) throw std::runtime_error("cannot pin K rows");
                cv.pinned[s] += CHUNK;
            }
            while (cv.kpinned[s] < std::min(Conv::rows(s, n) + 8, Conv::rows(s, cv.n_ctx))) {
                gpu_stop(g);
                const size_t a = (size_t) cv.kpinned[s];
                if (!gpu_pin(cv.key[s] + a * IDX_D, (size_t) CHUNK * IDX_D * 2) || !gpu_pin(cv.key_d[s] + a, (size_t) CHUNK * 4)) throw std::runtime_error("cannot pin index keys");
                cv.kpinned[s] += CHUNK;
            }
            k.keys_held[id][s] = std::min(k.keys_held[id][s], Conv::rows(s, pt.p0)); // rows after that are made by this step
        }
    }
    card_search_ = k.rooms(want, shared_);
    card_step(); gpu_step(g, B_, k.step);
    for (int i = 0; i < np_; ++i) {
        if (i && part_[i].a == part_[i - 1].a) continue; // the rows before it are made by this step
        const Part & pt = part_[i]; Lane & a = *pt.a; const int p0 = pt.p0, need = std::max({0, p0 - (WIN - 1), std::min(a.enc_lo, a.dec_lo)}), base = card_id(a) * GPU_WIN;
        if (a.cwin_hi < p0 || a.cwin_lo > need) {
            for (int l = 0; l < N_LAYER; ) {
                GpuAttIn & in = *k.rows; in.n_up = 0; in.same = 1;
                for (; l < N_LAYER && in.n_up + WIN <= 4096; ++l) for (int p = std::max(need, a.lo_of(l)); p < p0; ++p) in.up[in.n_up++] = {win(a, 1, l, p), win_d(a, 1, l, p), base + l * 256 + (p & 255)};
                gpu_wait(g, gpu_rows(g, &in));
            }
            a.cwin_lo = need;
        }
        a.cwin_hi = p0;
    }
}
void Engine::card_step() {
    GpuStep & s = *card_->step;
    for (int i = 0; i < np_; ++i) { const Part & pt = part_[i]; const Lane & a = *pt.a; for (int b = pt.b0; b < pt.b0 + pt.n; ++b) {
        s.pos[b] = pos_[b]; s.hi[b] = pt.p0 + (b - pt.b0 < DR_FEW ? std::min(pt.n, DR_FEW) : pt.n) - 1; s.win[b] = card_id(a) * GPU_WIN;
        s.lo[0][b] = a.enc_lo; s.lo[1][b] = a.dec_lo; s.lo[2][b] = std::max(a.dr_lo, pt.p0 - DR_CTX);
        for (int y = 0; y < 2; ++y) { const Rope r = rope_at(pos_[b], y); memcpy(s.rope[b][y], &r, sizeof r); }
    } }
}

// Posts the first half of an index layer's job, with the searches if there are any.
void Engine::card_lists(int gi, bool search) {
    Card & k = *card_;
    const int l = gi < 3 ? (gi == 0 ? 2 : gi == 1 ? 8 : 14) : DEC_FIRST + 4 * (gi - 3), st = std::min(gi, 3), r = ratio(l);
    int m = 0, most = 0;
    if (search) {
        for (int i = 0; i < np_; ++i) if (const int n = (part_[i].p0 + part_[i].n) / r; n > TOPK) most = std::max(most, n);
        for (int i = 0; i < np_; ++i) {
            const Part & pt = part_[i]; const Conv & cv = *pt.a->cv; const int id = card_id(*pt.a), n = (pt.p0 + pt.n) / r;
            if (n <= TOPK) continue;
            GpuPick & p = k.picks[gi][m++]; int & held = k.keys_held[id][st];
            p = {cv.key[st], cv.key_d[st], st, held, n - held, n, pt.b0, pt.n, Conv::rows(st, k.key0[id]), (most + 7) & ~7, {}, k.pick_out + (gi * MAX_STEP + pt.b0) * TOPK};
            for (int b = 0; b < pt.n; ++b) p.nv[b] = (pt.p0 + b + 1) / r;
            held = n;
        }
    }
    job_pick_ = gpu_att1(k.gpu(), l, nb_[1]->ax[0], m ? k.picks[gi] : nullptr, m, k.ng(B_));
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
void Engine::decode(Want * w, int nw) {
    int B = 0, np = 0;
    if (nw < 1 || nw > N_LANE) throw std::runtime_error("decode: 1 to 4 chats");
    for (int i = 0; i < nw; ++i) {
        Lane & a = lanes_[w[i].lane]; const int n = w[i].B;
        if (n < 1 || n > (nw == 1 ? SOLO_STEP : LANE_STEP) || B + n > MAX_STEP) throw std::runtime_error("decode: 1 to 8 tokens");
        if ((int) a.cv->tok.size() + n > a.cv->n_ctx) throw std::runtime_error("the context is full");
        for (int b = 0; b < n; ++b) if (w[i].tok[b] < 0) throw std::runtime_error("decode: a picture"); // the prompt path reads those
        const int p0 = (int) a.cv->tok.size(); w[i].logits = logits_ + (size_t) B * N_VOCAB;
        for (int b = 0; b < n; b += LANE_STEP) part_[np++] = {&a, B + b, std::min(LANE_STEP, n - b), p0 + b}; // a long one is in parts too, as if it were several chats
        for (int b = 0; b < n; ++b) { tok_[B + b] = w[i].tok[b]; pos_[B + b] = p0 + b; }
        B += n;
    }
    B_ = B; np_ = np;
    if (nw > 1) share(true);
    if (card_) card_begin(); // may throw: nothing has been added then
    for (int i = 0; i < nw; ++i) { auto & t = lanes_[w[i].lane].cv->tok; t.insert(t.end(), w[i].tok, w[i].tok + w[i].B); }
    t_mark_ = now_ms();
    pool_.run([this](int t) { step(t); });
    tick(0, 25);
    for (int i = 0; i < np_; ++i) {
        Lane & a = *part_[i].a; const int n = part_[i].p0 + part_[i].n;
        a.enc_lo = std::max(a.enc_lo, n - RING); a.dec_lo = std::max(a.dec_lo, n - RING);
        a.pend_lo = std::max(a.pend_lo, n - RING);
        if (card_) { a.cwin_hi = n; a.cwin_lo = std::max(a.cwin_lo, n - 256); }
    }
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
    for (int u = c.k; u < 2 * c.B; u += TPN) me.rope[u / 2][u % 2] = rope_at(pos_[u / 2], u % 2);
    { // Engram: gather, quantise and project both layers' rows (only node 1 when GPU projects Engram)
        const std::vector<int32_t> * of[MAX_STEP]; for (int i = 0; i < np_; ++i) for (int b = 0; b < part_[i].n; ++b) of[part_[i].b0 + b] = &part_[i].a->cv->tok;
        if (m_->eg[0].kv.rows || c.nd == 1) {
            for (int e = 0; e < 2; ++e) {
                const EngramW & w = m_->eg[e];
                for (int b = c.k; b < c.B * NG_COLS; b += TPN) { // one (token, column) a turn
                    const int tk = b / NG_COLS, col = b % NG_COLS, s_need = col / 8 + 1; const std::vector<int32_t> & hist = *of[tk];
                    uint64_t roll = 0; bool blocked = false;
                    for (int s = 0; s <= s_need; ++s) {
                        const int pos = pos_[tk] - s;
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
        }
        if (m_->eg[0].kv.rows) {
            pool_.node.wait(t);
            for (int e = 0; e < 2; ++e) {
                const EngramW & w = m_->eg[e];
                Act a[MAX_STEP]; float * out[MAX_STEP]; float tmp[MAX_STEP][(S + 1) * TC];
                for (int b = 0; b < c.B; ++b) { a[b] = act_at(me.an[e][b], NG_IN); out[b] = tmp[b]; }
                q6_mul(c.B, w.kv, c.nd, (S + 1) * lc, (S + 1) * TC, a, out);
                for (int b = 0; b < c.B; ++b) for (int i = 0; i < TC; ++i) for (int j = 0; j <= S; ++j) me.ekv[e][b][j][lc + i] = tmp[b][(S + 1) * i + j];
            }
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
    const bool from_card = card_ && prev >= 0 && (prev < 2 * N_LAYER || card_->plan.draft) && ((prev & 1) == 0 || card_->shexp(prev / 2));
    if (from_card) {
        if ((prev & 1) == 0 && prev / 2 < N_LAYER && !gpu_done(card_->gpu(), job_att_)) {
            const int l = prev / 2;
            const LayerW & lw = m_->l[l];
            const int q = moe_part(c.k), from = (c.nd + q) & 3; // only rows that this socket reads
            const Range own = q ? Range{0, UP_AT[q + 1] - UP_AT[q]} : split(UP_AT[1], 13, c.k < 10 ? c.k : c.k - 3), fr = {UP_AT[q] + own.b, UP_AT[q] + own.e};
            const int nr = fr.e - fr.b;
            for (int h = 0; h < 4 && !gpu_done(card_->gpu(), job_att_); ++h) {
                const int e = hot_exp_[l][h];
                const Fp4Rows up = lw.exp_up(e, from), gt = lw.exp_gate(e, from);
                for (int r = 0; r < nr && !gpu_done(card_->gpu(), job_att_); ++r) {
                    const char * pu = up.p + (size_t) (fr.b + r) * up.stride;
                    const char * pg = gt.p + (size_t) (fr.b + r) * gt.stride;
                    for (size_t o = 0; o < up.stride; o += 64) { _mm_prefetch(pu + o, _MM_HINT_T2); _mm_prefetch(pg + o, _MM_HINT_T2); }
                }
            }
        }
        gpu_wait(card_->gpu(), prev & 1 ? job_ff_ : job_att_); tick(c.t, prev & 1 ? 24 : 14);
    }
    for (int b = 0; prev >= 0 && b < c.B; b += 8) RX_BY_COUNT(std::min(8, c.B - b), after_t<NB>(c, prev, b));
    if (prev >= 0) TRACE(prev & 1 ? "l_out" : "hc_attn_post", prev / 2, S * E, for (int j = 0; j < S; ++j) gather(out + j * E, NC, [&](int k) { return nb_[k]->R[b][j]; }));
    if (next == 2 * 1 || next == 2 * 14) engram_apply(c, next == 2 ? 0 : 1);
    for (int b = 0; b < c.B; b += 8) RX_BY_COUNT(std::min(8, c.B - b), before_t<NB>(c, prev < 0, next, b));
}
template <int B>
void Engine::after_t(Ctx & c, int prev, int b0) {
    NodeBuf & me = *c.me;
    const int lc = c.k * TC;
    const bool from_card = card_ && (prev < 2 * N_LAYER || card_->plan.draft) && ((prev & 1) == 0 || card_->shexp(prev / 2));
    {
        for (int b = b0; b < b0 + B; ++b) {
            const Mix m = me.mix[prev & 1][b]; // local copy avoids alias reloads inside the column loop
            float * r0 = me.R[b][0] + lc, * r1 = me.R[b][1] + lc, * r2 = me.R[b][2] + lc, * r3 = me.R[b][3] + lc;
            const float * y = me.y[b] + lc, * yg = me.yg[b] + lc;
            const __m256 mp0 = _mm256_set1_ps(m.post[0]), mp1 = _mm256_set1_ps(m.post[1]), mp2 = _mm256_set1_ps(m.post[2]), mp3 = _mm256_set1_ps(m.post[3]);
            const __m256 c00 = _mm256_set1_ps(m.c[0]),  c01 = _mm256_set1_ps(m.c[1]),  c02 = _mm256_set1_ps(m.c[2]),  c03 = _mm256_set1_ps(m.c[3]);
            const __m256 c10 = _mm256_set1_ps(m.c[4]),  c11 = _mm256_set1_ps(m.c[5]),  c12 = _mm256_set1_ps(m.c[6]),  c13 = _mm256_set1_ps(m.c[7]);
            const __m256 c20 = _mm256_set1_ps(m.c[8]),  c21 = _mm256_set1_ps(m.c[9]),  c22 = _mm256_set1_ps(m.c[10]), c23 = _mm256_set1_ps(m.c[11]);
            const __m256 c30 = _mm256_set1_ps(m.c[12]), c31 = _mm256_set1_ps(m.c[13]), c32 = _mm256_set1_ps(m.c[14]), c33 = _mm256_set1_ps(m.c[15]);
            for (int i = 0; i < TC; i += 8) {
                const __m256 v0 = _mm256_load_ps(r0 + i), v1 = _mm256_load_ps(r1 + i), v2 = _mm256_load_ps(r2 + i), v3 = _mm256_load_ps(r3 + i);
                const __m256 vy = from_card ? _mm256_add_ps(_mm256_load_ps(y + i), _mm256_load_ps(yg + i)) : _mm256_load_ps(y + i);
                const __m256 o0 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(mp0, vy), _mm256_mul_ps(c00, v0)), _mm256_add_ps(_mm256_mul_ps(c10, v1), _mm256_add_ps(_mm256_mul_ps(c20, v2), _mm256_mul_ps(c30, v3))));
                const __m256 o1 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(mp1, vy), _mm256_mul_ps(c01, v0)), _mm256_add_ps(_mm256_mul_ps(c11, v1), _mm256_add_ps(_mm256_mul_ps(c21, v2), _mm256_mul_ps(c31, v3))));
                const __m256 o2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(mp2, vy), _mm256_mul_ps(c02, v0)), _mm256_add_ps(_mm256_mul_ps(c12, v1), _mm256_add_ps(_mm256_mul_ps(c22, v2), _mm256_mul_ps(c32, v3))));
                const __m256 o3 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(mp3, vy), _mm256_mul_ps(c03, v0)), _mm256_add_ps(_mm256_mul_ps(c13, v1), _mm256_add_ps(_mm256_mul_ps(c23, v2), _mm256_mul_ps(c33, v3))));
                _mm256_store_ps(r0 + i, o0); _mm256_store_ps(r1 + i, o1); _mm256_store_ps(r2 + i, o2); _mm256_store_ps(r3 + i, o3);
            }
        }
    }
    if ((prev & 1) && prev / 2 >= DR_FROM && prev / 2 < DR_FROM + 3) { // features of the draft: the streams' mean
        const int i = prev / 2 - DR_FROM, c0 = slot_of(c.t) * TC;
        for (int b = b0; b < b0 + B; ++b) {
            float * f = nullptr; for (int z = 0; z < np_; ++z) if (b >= part_[z].b0) f = part_[z].a->feat; // its chat's
            f += (size_t) (pos_[b] % FEATS) * DR_FEAT + i * E + c0;
            for (int j = 0; j < TC; ++j) f[j] = 0.25f * (me.R[b][0][lc + j] + me.R[b][1][lc + j] + me.R[b][2][lc + j] + me.R[b][3][lc + j]);
        }
    }
}
template <int B>
void Engine::before_t(Ctx & c, bool first, int next, int b0) {
    NodeBuf & me = *c.me;
    const int lc = c.k * TC;
    const bool dr = next == 2 * N_ALL, last = dr || (next == 2 * N_LAYER && !first); // the draft starts at 2 * N_LAYER too
    const SubW * w = last ? nullptr : (next & 1) ? &m_->l[next / 2].ffn : &m_->l[next / 2].attn;
    const float * nw = (last ? dr ? m_->dr_out_norm[c.nd] : m_->out_norm[c.nd] : w->norm[c.nd]) + lc;
    const Mix * pm = me.mix[(next + 1) & 1];        // the previous sublayer's
    for (int b = b0; b < b0 + B; ++b) {
        float * x = me.x[b] + lc, * part = me.part[b][c.k];
        const float * r0 = me.R[b][0] + lc, * r1 = me.R[b][1] + lc, * r2 = me.R[b][2] + lc, * r3 = me.R[b][3] + lc;
        const __m256 p0 = _mm256_set1_ps(pm[b].pre[0]), p1 = _mm256_set1_ps(pm[b].pre[1]), p2 = _mm256_set1_ps(pm[b].pre[2]), p3 = _mm256_set1_ps(pm[b].pre[3]);
        __m256 sx = _mm256_setzero_ps(), sr = _mm256_setzero_ps(), sh = _mm256_setzero_ps();
        for (int i = 0; i < TC; i += 8) {
            const __m256 a = _mm256_load_ps(r0 + i), d = _mm256_load_ps(r1 + i), e = _mm256_load_ps(r2 + i), f = _mm256_load_ps(r3 + i);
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
        __m256 s[B];
#pragma GCC unroll 8
        for (int b = 0; b < B; ++b) s[b] = _mm256_setzero_ps();
        for (int j = 0; j < S; ++j) {
            const int16_t * wp = mp.w[r] + j * TC;
            for (int i = 0; i < TC; i += 8) {
                const __m256 v = cvt_i16(wp + i);
#pragma GCC unroll 8
                for (int b = 0; b < B; ++b) s[b] = _mm256_add_ps(s[b], _mm256_mul_ps(v, _mm256_load_ps(me.R[b0 + b][j] + lc + i)));
            }
        }
        const float dr_ = mp.d[r];
#pragma GCC unroll 8
        for (int b = 0; b < B; ++b) me.part[b0 + b][c.k][r] = hsum(s[b]) * dr_;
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
    const Range r = split4(m.per_node, TPN, k);
    float * o[MAX_STEP] = {}; for (int b = 0; b < B; ++b) o[b] = out[b] + r.b;
    q6_mul(B, m, nd, r.b, r.e - r.b, a, o);
}

void Engine::attention(Ctx & c, int l) {
    const LayerW & w = m_->l[l];
    NodeBuf & me = *c.me;
    const int B = c.B, nd = c.nd, k = c.k, t = c.t;
    const bool big = Card::big_batch(B);
    const int cg = w.g[big].n;
    const LayerW::Groups & wg = w.g[big];
    const bool dr = l >= N_LAYER, yarn = yarn_layer(l), card = card_ && (!dr || card_->plan.draft);
    TRACE("attn_norm*", l, E, gather(out, NC, [&](int n) { return nb_[n]->x[b]; }));
    pool_.all.wait(t); tick(t, 1);
    pull_x(c, true);
    pool_.node.wait(t); tick(t, 2);
    if (card && t == 1) {
        if (!is_index_layer(l)) {
            if (!dr) job_att_ = gpu_att(card_->gpu(), l, me.ax[0], ratio(l) ? card_->same : nullptr, card_y_, card_->ng(B));
            else gpu_att1(card_->gpu(), l, me.ax[0], nullptr, 0, card_->ng(B));
        } else if (!is_kv_source(l)) { // keys already on the card (layers 24, 28, 32, 36): overlap search with CPU qkv_a + q_b
            card_lists(3 + (l - DEC_FIRST) / 4, card_search_);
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
    for (int kb = TPN - 1 - k; kb < B; kb += TPN) { // this token's row of the window, the node's own copy
        const Lane * la = nullptr; for (int z = 0; z < np_; ++z) if (kb >= part_[z].b0) la = part_[z].a;
        alignas(32) float v[D];
        if (dr) gather(v, D / N_NODE, [&](int n) { return c.all[n]->kvd[kb]; });
        else for (int i = 0; i < D; i += 32) memcpy(v + i, c.all[(QR + i) / PN]->qkv[kb] + (QR + i) % PN, 128);
        const float s = 1.0f / std::sqrt(sum_sq(v, D) / D + NORM_EPS);
        for (int i = 0; i < D; ++i) v[i] *= s * w.kv_norm[i];
        rope_apply(me.rope[kb][yarn], v + D - ROT);
        win_d(*la, nd, l, pos_[kb]) = to_i16(v, win(*la, nd, l, pos_[kb]), D);
        if (trace && nd == 0) memcpy(me.o[kb][0], v, sizeof v);
    }
    pool_.node.wait(t);
    if (card && dr && t == 1) { // the block's own rows are made here (its attn_kv is Q8), then read by both sides
        GpuAttIn & in = *card_->lists[8]; in.n_up = 0; in.same = 0;
        for (int b = 0; b < B; ++b) { in.nk[b] = 0; const Lane & a = *part_[b / blk_].a; const int p = pos_[b]; in.up[in.n_up++] = {win(a, 1, l, p), win_d(a, 1, l, p), card_id(a) * GPU_WIN + l * 256 + (p & 255)}; }
        job_att_ = gpu_att2(card_->gpu(), l, &in, card_y_, card_->ng(B), true);
    }
    TRACE("kv_rope", l, D, memcpy(out, nb_[0]->o[b][0], D * 4));
    if (is_kv_source(l)) compress(c, l);
    tick(t, 4);
    if (card && is_index_layer(l) && is_kv_source(l) && t == 1) { // post search before CPU q_b so GPU and CPU overlap
        card_lists(source_slot(l), card_search_);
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
            rope_apply(me.rope[b][yarn], q + D - ROT);
            const __m256 s = _mm256_set1_ps(me.cq[b] / std::sqrt((float) D));
            for (int j = 0; j < D; j += 8) { const __m256 v = _mm256_mul_ps(s, _mm256_load_ps(q + j)); if (trace) _mm256_store_ps(q + j, v); _mm256_store_ps(me.qc[j / CW][i] + j % CW, v); }
        }
        pool_.node.wait(t);
        TRACE("q_rope", l, cg * HEADS_PER_GRP * D, for (int n = 0; n < N_NODE; ++n) memcpy(out + n * nh * D, nb_[n]->q[b], (size_t) nh * D * 4); for (int i = 0; i < cg * HEADS_PER_GRP * D; ++i) out[i] *= std::sqrt((float) D));
        tick(t, 7);
    }
    if (is_index_layer(l)) pick(c, l);
    tick(t, 5);

    if (cg > 0) {
        // rows: the window, then the picked compressed ones, neighbours mostly read by the same queries. A thread takes every
        // TPN-th four of them for all heads and queries
        const int all = B * nh;                                        // queries of the step
        memset(me.acc[k], 0, (size_t) all * D * 4);
        for (int pi = 0; pi < np_; ++pi) { // a chat after the other
        const Part & pt = part_[pi]; const Lane & la = *pt.a; const Conv & cv = *la.cv; const int p0_ = pt.p0, B = pt.n, q0 = pt.b0 * nh;
        const int wlo = std::max(dr ? p0_ - DR_CTX : p0_ - (WIN - 1), la.lo_of(l)), nw = p0_ + B - wlo;
        const KList & kl = me.kl[pi];
        const int nk = ratio(l) ? kl.n : 0, st = ratio(l) ? source_slot(kv_source(l)) : 0;
        constexpr int R = 8;                                           // rows at a time
        const int np = B * nh, most = ((nw + nk) / (4 * TPN) + 1) * 4;
        const int ns = (most + R - 1) / R * R;
        float * f = (float *) c.scratch, * sc = f + R * CW;             // [R][CW], [np][ns]
        const int16_t ** kp = (const int16_t **) (sc + (size_t) np * (size_t) ns);
        float * kd = (float *) (kp + ns + R); uint8_t * vis = (uint8_t *) (kd + ns + R);
        int n = 0;
        for (int g = 4 * k; g < nw + nk; g += 4 * TPN) for (int j = g; j < std::min(g + 4, nw + nk); ++j, ++n) {
            if (j < nw) {
                const int p = wlo + j; uint8_t v = 0;
                for (int b = 0; b < B; ++b) if (dr ? b >= DR_FEW || p < p0_ + DR_FEW : p <= p0_ + b && p > p0_ + b - WIN) v |= (uint8_t) (1 << b); // the draft's block sees all of itself, but the places it was trained with do not see a sixth (arXiv 2612.47706)
                kp[n] = win(la, nd, l, p); kd[n] = win_d(la, nd, l, p); vis[n] = v;
            } else { const uint32_t r = kl.row[j - nw]; kp[n] = cv.row[nd][st] + (size_t) r * D; kd[n] = cv.row_d[nd][st][r]; vis[n] = kl.vis[j - nw]; }
        }
        for (int i = n; i < ns + R; ++i) { kp[i] = n ? kp[n - 1] : win(la, nd, l, wlo); kd[i] = 0; vis[i] = 0; }
        const auto seen = [&](int i) { return (uint8_t) (vis[i] | vis[i + 1] | vis[i + 2] | vis[i + 3]); };
        for (int i = 0; i < n; i += R) {
            const uint8_t see[2] = {seen(i), seen(i + 4)};
            for (int c0 = 0; c0 < D / CW; ++c0) {
                for (int r = 0; r < R; ++r) k_to_f32(kp[i + r] + c0 * CW, kd[i + r], f + r * CW, CW, kp[i + r + R] + c0 * CW);
                for (int b = 0; b < B; ++b) {
                    const uint8_t m0 = (see[0] >> b) & 1, m1 = (see[1] >> b) & 1;
                    if (!(m0 | m1)) continue;
                    int h = 0;
                    for (; h + 2 <= nh; h += 2) {
                        const int p0 = b * nh + h, p1 = p0 + 1;
                        float * d0 = sc + (size_t) p0 * (size_t) ns + i, * d1 = sc + (size_t) p1 * (size_t) ns + i;
                        if (m0) dot4_2h(f,          me.qc[c0][q0 + p0], me.qc[c0][q0 + p1], CW, d0,     d1,     c0 > 0);
                        if (m1) dot4_2h(f + 4 * CW, me.qc[c0][q0 + p0], me.qc[c0][q0 + p1], CW, d0 + 4, d1 + 4, c0 > 0);
                    }
                    for (; h < nh; ++h) {
                        const int p = b * nh + h; float * dst = sc + (size_t) p * (size_t) ns + i;
                        if (m0 && m1) dot8(f, me.qc[c0][q0 + p], CW, dst, c0 > 0);
                        else if (m0) dot4(f, me.qc[c0][q0 + p], CW, dst, c0 > 0);
                        else dot4(f + 4 * CW, me.qc[c0][q0 + p], CW, dst + 4, c0 > 0);
                    }
                }
            }
        }
        tick(t, 26);
        const __m256 ninf = _mm256_set1_ps(-INFINITY);
        for (int p = 0; p < np; ++p) {
            const int b = p / nh, h = p % nh; float * s = sc + (size_t) p * (size_t) ns;
            float mx = -INFINITY;
            for (int j = 0; j < ns; ++j) { if (vis[j] >> b & 1) mx = std::max(mx, s[j]); else s[j] = -INFINITY; }
            me.mx[k][pt.b0 + b][h] = mx; me.sm[k][pt.b0 + b][h] = 0;
            if (mx == -INFINITY) { for (int i = 0; i < ns; ++i) s[i] = 0; continue; }
            const __m256 m = _mm256_set1_ps(mx); __m256 sum = _mm256_setzero_ps();
            for (int j = 0; j < ns; j += 8) {
                const __m256 v = _mm256_loadu_ps(s + j), e = _mm256_andnot_ps(_mm256_cmp_ps(v, ninf, _CMP_EQ_OQ), vexp(_mm256_sub_ps(v, m)));
                _mm256_storeu_ps(s + j, e); sum = _mm256_add_ps(sum, e);
            }
            me.sm[k][pt.b0 + b][h] = hsum(sum);
        }
        for (int i = 0; i < n; i += R) {
            const uint8_t see[2] = {seen(i), seen(i + 4)};
            for (int c0 = 0; c0 < D / CW; ++c0) {
                for (int r = 0; r < R; ++r) k_to_f32(kp[i + r] + c0 * CW, kd[i + r], f + r * CW, CW, kp[i + r + R] + c0 * CW);
                for (int b = 0; b < B; ++b) {
                    const uint8_t m0 = (see[0] >> b) & 1, m1 = (see[1] >> b) & 1;
                    if (!(m0 | m1)) continue;
                    int h = 0;
                    for (; h + 2 <= nh; h += 2) {
                        const int p0 = b * nh + h, p1 = p0 + 1;
                        const float * s0 = sc + (size_t) p0 * (size_t) ns + i, * s1 = sc + (size_t) p1 * (size_t) ns + i;
                        float * y0 = me.acc[k] + (size_t) (c0 * all + q0 + p0) * CW, * y1 = me.acc[k] + (size_t) (c0 * all + q0 + p1) * CW;
                        if (m0) {
                            const bool a0 = s0[0] + s0[1] + s0[2] + s0[3] > 0.0f;
                            const bool a1 = s1[0] + s1[1] + s1[2] + s1[3] > 0.0f;
                            if (a0 && a1) mad4_2h(f, s0, s1, CW, y0, y1);
                            else if (a0) mad4(f, s0, CW, y0);
                            else if (a1) mad4(f, s1, CW, y1);
                        }
                        if (m1) {
                            const bool b0 = s0[4] + s0[5] + s0[6] + s0[7] > 0.0f;
                            const bool b1 = s1[4] + s1[5] + s1[6] + s1[7] > 0.0f;
                            if (b0 && b1) mad4_2h(f + 4 * CW, s0 + 4, s1 + 4, CW, y0, y1);
                            else if (b0) mad4(f + 4 * CW, s0 + 4, CW, y0);
                            else if (b1) mad4(f + 4 * CW, s1 + 4, CW, y1);
                        }
                    }
                    for (; h < nh; ++h) {
                        const int p = b * nh + h; const float * s = sc + (size_t) p * (size_t) ns + i; float * y = me.acc[k] + (size_t) (c0 * all + q0 + p) * CW;
                        const bool s0 = m0 && (s[0] + s[1] + s[2] + s[3] > 0.0f);
                        const bool s1 = m1 && (s[4] + s[5] + s[6] + s[7] > 0.0f);
                        if (s0 && s1) mad8(f, s, CW, y);
                        else if (s0) mad4(f, s, CW, y);
                        else if (s1) mad4(f + 4 * CW, s + 4, CW, y);
                    }
                }
            }
        }
        tick(t, 27);
        }
        pool_.node.wait(t); tick(t, 8);
        constexpr int CH = D / CW; // (head, a quarter of its dims) at a time; the rotated dims sit in the last quarter
        for (int i = k; i < B * nh * CH; i += TPN) {
            const int b = i / (nh * CH), h = i / CH % nh, q = i % CH;
            float mx = w.sink[h0 + h]; for (int j = 0; j < TPN; ++j) mx = std::max(mx, me.mx[j][b][h]);
            float f[TPN], tot = std::exp(w.sink[h0 + h] - mx);
            for (int j = 0; j < TPN; ++j) { f[j] = me.mx[j][b][h] == -INFINITY ? 0.0f : std::exp(me.mx[j][b][h] - mx); tot += f[j] * me.sm[j][b][h]; }
            float * o = me.o[b][h] + q * CW;
            memset(o, 0, CW * 4);
            for (int j = 0; j < TPN; ++j) if (f[j] > 0) mad1(me.acc[j] + (size_t) (q * all + b * nh + h) * CW, f[j] / tot, CW, o);
            if (q == CH - 1) rope_apply(me.rope[b][yarn], me.o[b][h] + D - ROT, true);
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
        const bool local_oa = (og % (32 * TPN) == 0);
        { // wo_a: the thread's rows may straddle two groups
            const Range r = split4(og, TPN, k);
            for (int i = r.b; i < r.e; ) {
                const int row = nd * og + i, g = row / GRP_OUT, e = std::min(r.e - i, GRP_OUT - row % GRP_OUT);
                Act a[MAX_STEP]; for (int b = 0; b < B; ++b) { a[b] = act_at(me.ag[b][g], GRP_IN); out[b] = me.oa[b] + i; }
                q6_mul(B, wg.wo_a, nd, i, e, a, out);
                i += e;
            }
            if (local_oa) {
                const int gb = (nd * og + r.b) / 32;
                for (int b = 0; b < B; ++b) quantise(me.oa[b] + r.b - (nd * og + r.b), act_at(me.ao[b], cg * GRP_OUT), gb, gb + (r.e - r.b) / 32);
            }
        }
        pool_.all.wait(t); tick(t, 11);
        TRACE("attn_wo_a", l, cg * GRP_OUT, for (int n = 0; n < N_NODE; ++n) memcpy(out + n * og, nb_[n]->oa[b], (size_t) og * 4));
        if (local_oa) {
            const int QN = og, DN = og / 32, SN = og / 16;
            if (k < 12) {
                const int sn = (nd + 1 + k / 4) & 3, sub = k & 3;
                for (int b = 0; b < B; ++b) {
                    const Act dst = act_at(me.ao[b], cg * GRP_OUT), src = act_at(c.all[sn]->ao[b], cg * GRP_OUT);
                    memcpy(dst.q + sn * QN + sub * (QN / 4), src.q + sn * QN + sub * (QN / 4), (size_t) (QN / 4));
                }
            } else if (k < 15) {
                const int sn = (nd + 1 + (k - 12)) & 3;
                for (int b = 0; b < B; ++b) {
                    const Act dst = act_at(me.ao[b], cg * GRP_OUT), src = act_at(c.all[sn]->ao[b], cg * GRP_OUT);
                    memcpy(dst.d + sn * DN, src.d + sn * DN, (size_t) DN * 4);
                    memcpy(dst.s12 + sn * DN, src.s12 + sn * DN, (size_t) DN * 4);
                    memcpy(dst.s16 + sn * SN, src.s16 + sn * SN, (size_t) SN * 2);
                }
            }
        } else {
            for (int b = 0; b < B; ++b) {
                const Range r = split(cg * GRP_OUT / 32, TPN, k);
                for (int i = r.b; i < r.e; ++i) {
                    const int col = i * 32;
                    quantise(c.all[col / og]->oa[b] + col % og - col, act_at(me.ao[b], cg * GRP_OUT), i, i + 1);
                }
            }
        }
        pool_.node.wait(t); tick(t, 12);
        { // wo_b: the thread's own columns
            Act a[MAX_STEP]; for (int b = 0; b < B; ++b) { a[b] = act_at(me.ao[b], cg * GRP_OUT); out[b] = me.y[b] + k * TC; }
            q6_mul(B, wg.wo_b, nd, k * TC, TC, a, out);
        }
    } else if (card) {
        pool_.all.wait(t);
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
        const Lane * la = nullptr; for (int i = 0; i < np_; ++i) if (b >= part_[i].b0) la = part_[i].a;
        float * o = pool_in(*la, st, pos_[b], z);
        gather(o, PN, [&](int k) { return c.all[k]->comp[b][z]; });
        for (int i = 0; i < D; ++i) o[i] *= me.cx[b];
    }
    if (r == 2) pool_.all.wait(c.t);
    for (int pi = 0; pi < np_; ++pi) {
    const Part & pt = part_[pi]; const Lane & la = *pt.a; Conv & cv = *la.cv;
    const int first = pt.p0 / r, last = (pt.p0 + pt.n) / r; // rows completed by this step
    for (int row = first + c.k; row < last; row += TPN) {
        alignas(32) float v[D];
        if (r == 1) gather(v, PN, [&](int k) { return c.all[k]->comp[pt.b0 + row - pt.p0][0]; });
        else {
            const float * s0 = pool_in(la, st, 2 * row, 0), * s1 = pool_in(la, st, 2 * row + 1, 0), * g0 = pool_in(la, st, 2 * row, 1), * g1 = pool_in(la, st, 2 * row + 1, 1);
            for (int i = 0; i < D; ++i) { const float a = 1.0f / (1.0f + std::exp(g1[i] - g0[i])); v[i] = a * s0[i] + (1.0f - a) * s1[i]; }
        }
        const float s = 1.0f / std::sqrt(sum_sq(v, D) / D + NORM_EPS);
        for (int i = 0; i < D; ++i) v[i] *= s * w.comp_norm[i];
        if (c.nd == row % N_NODE) { // the key is made once, from the row before its rope
            alignas(64) char ab[act_bytes(D)]; const Act a = act_at(ab, D); quantise(v, a, 0, D / 32);
            alignas(32) float ik[IDX_D];
            for (int k = 0; k < N_NODE; ++k) { float * o = ik + k * (IDX_D / N_NODE); q6_mul(1, w.ix_k, k, 0, IDX_D / N_NODE, &a, &o); }
            const float ks = 1.0f / std::sqrt(sum_sq(ik, IDX_D) / IDX_D + NORM_EPS);
            for (int i = 0; i < IDX_D; ++i) ik[i] *= ks * w.ixk_norm[i];
            rope_apply(rope_at((int64_t) row * r, true), ik + IDX_D - ROT);
            cv.key_d[st][row] = to_i16(ik, cv.key[st] + (size_t) row * IDX_D, IDX_D);
        }
        rope_apply(rope_at((int64_t) row * r, true), v + D - ROT);
        cv.row_d[c.nd][st][row] = to_i16(v, cv.row[c.nd][st] + (size_t) row * D, D);
    }
    }
    const Conv * const cv_ = part_[0].a->cv.get(); const int p0_ = part_[0].p0; (void) cv_; (void) p0_; // checks run one chat
    pool_.all.wait(c.t);
    TRACE("comp_row", l, D, if (Conv::rows(st, p0_ + b + 1) > Conv::rows(st, p0_ + b)) { const int q = Conv::rows(st, p0_ + b); k_to_f32(cv_->row[0][st] + (size_t) q * D, cv_->row_d[0][st][q], (float *) nb_[0]->o[0][0], D); memcpy(out, nb_[0]->o[0][0], D * 4); } else memset(out, 0, D * 4));
    TRACE("lid_k_new", l, IDX_D, if (Conv::rows(st, p0_ + b + 1) > Conv::rows(st, p0_ + b)) { const int q = Conv::rows(st, p0_ + b); for (int i = 0; i < IDX_D; ++i) out[i] = (float) cv_->key[st][(size_t) q * IDX_D + (size_t) i] * cv_->key_d[st][q]; } else memset(out, 0, IDX_D * 4));
}

// The index search of a chat on the CPU.
void Engine::search(Ctx & c, int l, const Part & pt) {
    NodeBuf & me = *c.me; const Conv & cv = *pt.a->cv;
    const int st = source_slot(kv_source(l)), r = ratio(l), B = pt.n, b0 = pt.b0, p0 = pt.p0, nmax = (p0 + B) / r;
    alignas(32) static thread_local float q[LANE_STEP][IDX_H][IDX_D], wt[LANE_STEP][IDX_H];
    for (int b = 0; b < B; ++b) {
        gather(q[b][0], IDX_H * IDX_D / N_NODE, [&](int k) { return c.all[k]->iq[b0 + b]; });
        gather(wt[b], IDX_H / N_NODE, [&](int k) { return c.all[k]->iw[b0 + b]; });
        for (int h = 0; h < IDX_H; ++h) rope_apply(me.rope[b0 + b][1], q[b][h] + IDX_D - ROT);
    }
    // Every thread scores its pages of keys and hands in its best. Two levels in long conversations: CAND_LAYER ranks blocks
    // of rows by their best one, the layers after it search only the first of those
    const bool two = l >= CAND_LAYER && nmax > CAND_ALL, within = two && l > CAND_LAYER;
    const size_t row = (size_t) (cv.n_ctx / CAND_SIZE + 1);
    static thread_local std::vector<Hit> mine[LANE_STEP]; for (auto & m : mine) m.clear();
    for (int k0 = slot_of(c.t) * CAND_SIZE * 2; k0 < nmax; k0 += N_THREAD * CAND_SIZE * 2) for (int i0 = k0; i0 < std::min(nmax, k0 + CAND_SIZE * 2); i0 += CAND_SIZE) {
        float best[LANE_STEP]; for (float & x : best) x = -INFINITY;
        for (int i = i0; i < std::min(nmax, i0 + CAND_SIZE); ++i) {
            int who[LANE_STEP], n = 0; for (int b = 0; b < B; ++b) if (i < (p0 + b + 1) / r && (!within || keep_[(size_t) (b0 + b) * row + (size_t) (i / CAND_SIZE)])) who[n++] = b;
            if (!n) continue;
            alignas(32) float kv[IDX_D];
            k_to_f32(cv.key[st] + (size_t) i * IDX_D, cv.key_d[st][i], kv, IDX_D);
            for (int z = 0; z < n; ++z) {
                const int b = who[z];
                float s = 0;
                for (int h = 0; h < IDX_H; h += 4) {
                    alignas(16) float d[4];
                    dot4(q[b][h], kv, IDX_D, d);
                    for (int j = 0; j < 4; ++j) s += wt[b][h + j] * std::max(0.0f, d[j]);
                }
                mine[b].push_back({s, i}); best[b] = std::max(best[b], s);
            }
        }
        if (two && !within) for (int b = 0; b < B; ++b) rank_[(size_t) (b0 + b) * row + (size_t) (i0 / CAND_SIZE)] = best[b];
    }
    const auto first = [](std::vector<Hit> & v, int most) { // the best `most`, the lower row first among equals
        if ((int) v.size() > most) { std::nth_element(v.begin(), v.begin() + most, v.end(), [](const Hit & a, const Hit & b) { return a.s > b.s || (a.s == b.s && a.row < b.row); }); v.resize((size_t) most); }
    };
    const auto hits = [&](int t, int b) { return hits_ + (size_t) (t * MAX_STEP + b) * TOPK; };
    for (int b = 0; b < B; ++b) { first(mine[b], TOPK); std::copy(mine[b].begin(), mine[b].end(), hits(c.t, b)); if (mine[b].size() < TOPK) hits(c.t, b)[mine[b].size()].row = -1; }
    pool_.all.wait(c.t);
    for (int b = 0; b < B; ++b) if (c.t == b) {
        std::vector<Hit> v; for (int t = 0; t < N_THREAD; ++t) for (const Hit * h = hits(t, b), * e = h + TOPK; h < e && h->row >= 0; ++h) v.push_back(*h);
        first(v, TOPK);
        int32_t * p = &picks_[(size_t) ((b0 + b) * TOPK)]; npick_[b0 + b] = (int) v.size();
        for (size_t i = 0; i < v.size(); ++i) p[i] = v[i].row;
        std::sort(p, p + v.size());
        if (two && !within) { // the newest block always stays
            const int nb = ((p0 + b + 1) / r + CAND_SIZE - 1) / CAND_SIZE; const float * s = rank_ + (size_t) (b0 + b) * row;
            v.clear(); for (int i = 0; i < nb; ++i) v.push_back({i == nb - 1 ? INFINITY : s[i], i});
            first(v, CAND_BLOCKS);
            memset(keep_ + (size_t) (b0 + b) * row, 0, row); for (const Hit & h : v) keep_[(size_t) (b0 + b) * row + (size_t) h.row] = 1;
        }
    }
    pool_.all.wait(c.t);
    TRACE("lid_top_k", l, TOPK, for (int i = 0; i < TOPK; ++i) out[i] = i < npick_[b] ? (float) picks_[(size_t) (b * TOPK + i)] : -1.0f);
}

// The compressed rows each query reads, as one list per node and chat.
void Engine::pick(Ctx & c, int l) {
    const LayerW & w = m_->l[l];
    NodeBuf & me = *c.me;
    const int st = source_slot(kv_source(l)), r = ratio(l), B = c.B;
    const auto rows = [&](const Part & pt) { return (pt.p0 + pt.n) / r; };
    bool far = false; for (int i = 0; i < np_; ++i) far = far || rows(part_[i]) > TOPK; // more rows than a query reads: they are searched
    if (far && card_ && card_search_) {
        if (c.t == 1) {
            const int gi = l < DEC_FIRST ? source_slot(l) : 3 + (l - DEC_FIRST) / 4;
            gpu_wait(card_->gpu(), job_pick_);
            for (int i = 0; i < np_; ++i) if (const Part & pt = part_[i]; rows(pt) > TOPK) {
                const int * o = card_->pick_out + (gi * MAX_STEP + pt.b0) * TOPK;
                for (int b = 0; b < pt.n; ++b) { const int nv = (pt.p0 + b + 1) / r, q = pt.b0 + b; npick_[q] = std::min(nv, TOPK); for (int i = 0; i < npick_[q]; ++i) picks_[(size_t) (q * TOPK + i)] = nv <= TOPK ? i : o[b * TOPK + i]; }
            }
        }
        pool_.all.wait(c.t);
    } else if (far) {
        Act aq[MAX_STEP] = {}; float * out[MAX_STEP] = {};
        for (int b = 0; b < B; ++b) { aq[b] = act_at(me.aqr[b], QR); out[b] = me.iq[b]; }
        mul_part(w.ix_q, c.nd, c.k, B, aq, out);
        pool_.all.wait(c.t);
        for (int i = 0; i < np_; ++i) if (rows(part_[i]) > TOPK) search(c, l, part_[i]);
    }
    if (card_ && c.nd == 1) { // the card's own copy of the lists, as pool slots: its node's threads look them up, thread 1 loads what is missing
        const int gi = l < DEC_FIRST ? source_slot(l) : 3 + (l - DEC_FIRST) / 4; constexpr int CH = 64; constexpr uint32_t NONE = ~0u;
        GpuAttIn & in = *card_->lists[gi];
        const auto row = [&](const Part & pt, int q, int i) { return rows(pt) > TOPK ? picks_[(size_t) (q * TOPK + i)] : i; };
        if (c.t == 1) { in.n_up = 0; in.same = 0; card_->begin(); }
        pool_.node.wait(c.t);
        for (int u = c.k; u < B * TOPK / CH; u += TPN) {
            const int q = u / (TOPK / CH); const Part * pt = part_; while (q >= pt->b0 + pt->n) ++pt;
            for (int i = u % (TOPK / CH) * CH, n = std::min((pt->p0 + q - pt->b0 + 1) / r, TOPK), e = std::min(n, i + CH); i < e; ++i) in.lst[q][i] = (uint32_t) card_->held(card_id(*pt->a), st, row(*pt, q, i)); // -1: NONE
        }
        pool_.node.wait(c.t);
        if (c.t == 1) {
            for (int i = 0; i < np_; ++i) {
                const Part & pt = part_[i]; const Conv & cv = *pt.a->cv; const int id = card_id(*pt.a);
                const int16_t * src = cv.row[1][st]; const float * sd = cv.row_d[1][st];
                for (int b = 0; b < pt.n; ++b) {
                    const int q = pt.b0 + b, n = std::min((pt.p0 + b + 1) / r, TOPK);
                    in.nk[q] = n;
                    if (in.n_up + n > 4096) { // more new rows than a job takes: these go ahead
                        GpuAttIn & h = *card_->rows; h.n_up = in.n_up; h.same = 1; memcpy(h.up, in.up, (size_t) in.n_up * sizeof in.up[0]); in.n_up = 0;
                        gpu_wait(card_->gpu(), gpu_rows(card_->gpu(), &h));
                    }
                    for (int i = 0; i < n; ++i) if (in.lst[q][i] == NONE) { const int x = row(pt, q, i); in.lst[q][i] = (uint32_t) card_->slot(id, st, x, src + (size_t) x * D, sd[x], in); }
                }
            }
            job_att_ = gpu_att2(card_->gpu(), l, &in, card_y_, card_->ng(B));
        }
    }
    if (c.k == 0) for (int i = 0; i < np_; ++i) {
        const Part & pt = part_[i]; const int nmax = rows(pt);
        KList & kl = me.kl[i]; kl.n = 0;
        if (nmax <= TOPK) {
            for (int i = 0; i < nmax; ++i) { uint8_t v = 0; for (int b = 0; b < pt.n; ++b) if (i < (pt.p0 + b + 1) / r) v |= (uint8_t) (1 << b); kl.row[i] = (uint32_t) i; kl.vis[i] = v; }
            kl.n = nmax;
        } else {
            uint8_t * mk = me.mark->data(); KList & u = me.kl0; u.n = 0; int at[257] = {};
            for (int b = 0; b < pt.n; ++b) for (int i = 0; i < npick_[pt.b0 + b]; ++i) { const int x = picks_[(size_t) ((pt.b0 + b) * TOPK + i)]; if (!mk[x]) u.row[u.n++] = (uint32_t) x; mk[x] |= (uint8_t) (1 << b); }
            for (int i = 0; i < u.n; ++i) { u.vis[i] = mk[u.row[i]]; mk[u.row[i]] = 0; ++at[u.vis[i] + 1]; }
            for (int i = 0; i < 256; ++i) at[i + 1] += at[i];
            for (int i = 0; i < u.n; ++i) { const int j = at[u.vis[i]]++; kl.row[j] = u.row[i]; kl.vis[j] = u.vis[i]; } // rows read by the same queries side by side
            kl.n = u.n;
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
    if (k == 0) for (auto & n : me.next) { n.up.store(0, std::memory_order_relaxed); n.down.store(0, std::memory_order_relaxed); }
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
        for (int j = 0; j < NU; ++j) { // the largest, the lower id among equals
            __m256 v = _mm256_load_ps(s); for (int i = 8; i < NE; i += 8) v = _mm256_max_ps(v, _mm256_load_ps(s + i));
            const __m256 mx = _mm256_set1_ps(hmax(v)); int m = 0, at;
            while (!(at = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_load_ps(s + m), mx, _CMP_EQ_OQ))) && m + 8 < NE) m += 8;
            m += at ? __builtin_ctz((unsigned) at) : 0;
            me.ex[b][j] = m; s[m] = -INFINITY; sum += p[m];
        }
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
    int uord[MAX_STEP * N_USED];
    for (int i = 0; i < nu; ++i) uord[i] = i;
    if (l < N_LAYER) {
        // Put the hot/warmed experts first for up+gate (bit-identical: writes disjoint ea/ae slots; leaves down order untouched)
        int pos = 0;
        for (int h = 0; h < 4; ++h) {
            const int he = hot_exp_[l][h];
            for (int i = pos; i < nu; ++i) if (use[uord[i]].e == he) { std::swap(uord[pos++], uord[i]); break; }
        }
    }
    constexpr int FN = FF / N_NODE;
    const auto glu_n = [&](const float * g, const float * u, float cx, float * o, int n) {
        const __m256 s = _mm256_set1_ps(cx), hi = _mm256_set1_ps(CLAMP), lo = _mm256_set1_ps(-CLAMP);
        for (int i = 0; i < n; i += 8) {
            const __m256 a = vsilu(_mm256_min_ps(_mm256_mul_ps(s, _mm256_load_ps(g + i)), hi));
            const __m256 v = _mm256_mul_ps(a, _mm256_max_ps(lo, _mm256_min_ps(hi, _mm256_mul_ps(s, _mm256_load_ps(u + i)))));
            if (i + 8 <= n) _mm256_storeu_ps(o + i, v);
            else { alignas(32) float x[8]; _mm256_store_ps(x, v); memcpy(o + i, x, (size_t) (n - i) * 4); }
        }
    };
    {
        constexpr int TU = 16;
        const int ntot = nu + (w.sh_up.rows ? 1 : 0);
        alignas(32) float up16[MAX_STEP][TU], gt16[MAX_STEP][TU];
        for (const int q : {moe_part(k), 0, 1, 2, 3}) for (NodeBuf & to = *c.all[(nd + q) & 3];;) {
            const int from = (nd + q) & 3, tid = me.next[q].up.fetch_add(1, std::memory_order_relaxed), e_idx = tid % ntot, r0 = UP_AT[q] + tid / ntot * TU;
            if (r0 >= UP_AT[q + 1]) break;
            if (e_idx < nu) {
                const Use & u = use[uord[e_idx]];
                Act a[MAX_STEP]; float * ou[MAX_STEP], * og[MAX_STEP];
                for (int i = 0; i < u.n; ++i) { a[i] = ax[u.b[i]]; ou[i] = up16[i]; og[i] = gt16[i]; }
                fp4_mul(u.n, w.exp_up(u.e, from), r0, TU, E, a, ou);
                fp4_mul(u.n, w.exp_gate(u.e, from), r0, TU, E, a, og);
                for (int i = 0; i < u.n; ++i) glu_n(gt16[i], up16[i], me.cx[u.b[i]], to.ea[u.b[i] * N_USED + u.j[i]] + r0, TU);
            } else {
                for (int b = 0; b < B; ++b) out[b] = up16[b];
                q6_mul(B, w.sh_up, from, r0, TU, ax, out);
                for (int b = 0; b < B; ++b) out[b] = gt16[b];
                q6_mul(B, w.sh_gate, from, r0, TU, ax, out);
                for (int b = 0; b < B; ++b) glu_n(gt16[b], up16[b], me.cx[b], to.sa[b] + r0, TU);
            }
        }
    }
    pool_.all.wait(t);
    {
        constexpr int lfb = FN / 32;
        const int nexp = B * NU, np = nexp + (w.sh_up.rows ? B : 0);
        const Range r = split(np * lfb, TPN, k);
        for (int i = r.b; i < r.e; ) {
            const int p = i / lfb, bl = i % lfb, e = std::min(r.e - i, lfb - bl);
            const int idx = p < nexp ? (p / NU) * N_USED + (p % NU) : p - nexp;
            const float * s = p < nexp ? me.ea[idx] : me.sa[idx];
            quantise(s - nd * FN, act_at(p < nexp ? me.ae[idx] : me.as[idx], FF), nd * lfb + bl, nd * lfb + bl + e);
            i += e;
        }
    }
    tick(t, 20);
    pool_.all.wait(t); tick(t, 21);
    if (l < N_LAYER && t == 0) {
        int * h = hot_exp_[l];
        for (int i = 0; i < nu; ++i) {
            const int e = use[i].e;
            const uint32_t c0 = ++exp_cnt_[l][e];
            int p = -1; for (int z = 0; z < 4; ++z) if (h[z] == e) { p = z; break; }
            if (p < 0) {
                if (c0 <= exp_cnt_[l][h[3]]) continue;
                h[3] = e; p = 3;
            }
            while (p > 0 && exp_cnt_[l][h[p]] > exp_cnt_[l][h[p - 1]]) { std::swap(h[p], h[p - 1]); --p; }
        }
    }
    {
        const int nexp = B * NU, np = nexp + (w.sh_up.rows ? B : 0);
        constexpr int QN = FN, DN = FN / 32, SN = FN / 16;
        for (int job = k; job < np * 3; job += TPN) {
            const int p = job / 3, sn = (nd + 1 + job % 3) & 3;
            const int idx = p < nexp ? (p / NU) * N_USED + (p % NU) : p - nexp;
            const Act dst = act_at(p < nexp ? me.ae[idx] : me.as[idx], FF);
            const Act src = act_at(p < nexp ? c.all[sn]->ae[idx] : c.all[sn]->as[idx], FF);
            memcpy(dst.q + sn * QN, src.q + sn * QN, QN);
            memcpy(dst.d + sn * DN, src.d + sn * DN, DN * 4);
            memcpy(dst.s12 + sn * DN, src.s12 + sn * DN, DN * 4);
            memcpy(dst.s16 + sn * SN, src.s16 + sn * SN, SN * 2);
        }
    }
    pool_.node.wait(t); tick(t, 22);
    if (card && t == 1) gpu_soon(card_->gpu()); // attention follows
    for (const int q : {moe_part(k), 0, 1, 2, 3}) for (const int from = (nd + q) & 3;;) { // down: 16 columns at a time, weighted and summed
        constexpr int TD = 16;
        const int c0 = DOWN_AT[q] + me.next[q].down.fetch_add(1, std::memory_order_relaxed) * TD;
        if (c0 >= DOWN_AT[q + 1]) break;
        alignas(32) float tmp[MAX_STEP][TD], y[MAX_STEP][TD] = {};
        for (int z = 0; z < nu; ++z) {
            const Use & u = use[(z + c0 / TC * nu / TPN) % nu];
            Act a[MAX_STEP];
            for (int i = 0; i < u.n; ++i) { a[i] = act_at(me.ae[u.b[i] * N_USED + u.j[i]], FF); out[i] = tmp[i]; }
            fp4_mul(u.n, w.exp_down(u.e, from), c0, TD, FF, a, out);
            for (int i = 0; i < u.n; ++i) mad1(tmp[i], me.ew[u.b[i]][u.j[i]], TD, y[u.b[i]]);
        }
        for (int b = 0; b < B; ++b) memcpy(c.all[from]->y[b] + c0, y[b], (size_t) TD * 4);
    }
    pool_.all.wait(t);
    TRACE("ffn_moe_out", l, E, gather(out, NC, [&](int n) { return nb_[n]->y[b]; }));
    if (w.sh_down.rows) { // the thread's own columns
        alignas(32) float tmp[MAX_STEP][TC];
        Act a[MAX_STEP]; for (int b = 0; b < B; ++b) { a[b] = act_at(me.as[b], FF); out[b] = tmp[b]; }
        q6_mul(B, w.sh_down, nd, k * TC, TC, a, out);
        for (int b = 0; b < B; ++b) mad1(tmp[b], 1.0f, TC, me.y[b] + k * TC);
    }
    tick(t, 23);
    TRACE("ffn_out", l, E, gather(out, NC, [&](int n) { return nb_[n]->y[b]; }));
}

void Engine::head(Ctx & c, float * lg) {
    NodeBuf & me = *c.me;
    pool_.all.wait(c.t);
    pull_x(c, true);
    pool_.node.wait(c.t);
    if (card_ && card_->head_rows && c.t == 1) job_head_ = gpu_head(card_->gpu(), me.ax[0], c.B, lg + card_->head_row0, N_VOCAB);
    const Mat & m = m_->out;
    const Range r = split4(m.per_node, TPN, c.k);
    Act a[MAX_STEP]; float * out[MAX_STEP];
    for (int b = 0; b < c.B; ++b) { a[b] = act_at(me.ax[b], E); out[b] = lg + (size_t) b * N_VOCAB + c.nd * m.per_node + r.b; }
    q6_mul(c.B, m, c.nd, r.b, r.e - r.b, a, out);
    pool_.all.wait(c.t);
    float cx[MAX_STEP];
    for (int b = 0; b < c.B; ++b) { float s = 0; for (int k = 0; k < N_NODE; ++k) s += c.all[k]->nsum[b][MIX + 1]; cx[b] = 1.0f / std::sqrt(s / E + NORM_EPS); }
    if (shared_) {
        const Mat & h = m_->out2; const Range r = split4(h.per_node, TPN, c.k); float * o[MAX_STEP];
        for (int b = 0; b < c.B; ++b) o[b] = lg + (size_t) b * N_VOCAB + card_->head_row0 + card_->head_rows + c.nd * h.per_node + r.b;
        q6_mul(c.B, h, c.nd, r.b, r.e - r.b, a, o);
        for (int b = 0; b < c.B; ++b) for (int i = 0; i < r.e - r.b; ++i) o[b][i] *= cx[b];
    }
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
    s.n = n; s.enc_lo = std::min(a_->enc_lo, n); s.dec_lo = std::min(a_->dec_lo, n);
    s.dr_lo = a_->dr_hi >= n ? std::min(a_->dr_lo, n) : n;
    std::vector<size_t> at(N_ALL + 1);
    snap_rows(n, s.enc_lo, s.dec_lo, s.dr_lo, [&](int l, int a, int z) { at[(size_t) l + 1] = at[(size_t) l] + (size_t) std::max(0, z - a); });
    s.rows.resize(at[N_ALL] * D); s.d.resize(at[N_ALL]);
    snap_rows(n, s.enc_lo, s.dec_lo, s.dr_lo, [&](int l, int a, int z) { size_t k = at[(size_t) l]; for (int p = a; p < z; ++p, ++k) { memcpy(&s.rows[k * D], win(0, l, p), D * 2); s.d[k] = win_d(0, l, p); } });
    if (n > 0) { s.pend.resize(3 * 2 * D); for (int i = 0; i < 6; ++i) memcpy(&s.pend[(size_t) i * D], pool_in(i / 2, n - 1, i % 2), D * 4); }
}

std::unique_ptr<Conv> Engine::restore(const Snap & s, std::unique_ptr<Conv> c) {
    Lane & A = *a_;
    if (card_) { gpu_stop(card_->gpu()); if (shared_) card_->forget(card_id(A)); else if (on_card_ == a_) card_->forget_all(); card_forget(A); }
    std::unique_ptr<Conv> old;
    if (c) { if (card_) A.cv->unpin(); old = std::move(A.cv); A.cv = std::move(c); }
    A.cv->tok.resize((size_t) s.n);
    A.enc_lo = std::max(s.enc_lo, std::max(0, s.n - (WIN - 1))); A.dec_lo = std::max(s.dec_lo, std::max(0, s.n - (WIN - 1)));
    A.dr_lo = std::max(s.dr_lo, std::max(0, s.n - DR_CTX)); A.dr_hi = s.n; A.pend_lo = s.n - 1;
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
void Engine::draft(Ask * q, int n) {
    int m = 0, low = N_LANE; blk_ = n == 1 && q[0].most > DR_FEW ? DR_BLOCK : DR_FEW; // it was trained with 5; a sixth place costs the others nothing in quality, 1 ms in time
    for (int i = 0; i < n; ++i) {
        q[i].out.n = 0; if (!can_draft() || q[i].most < 1) continue;
        Lane & a = lanes_[q[i].lane]; const int p = (int) a.cv->tok.size();
        if (a.dr_hi < p - DR_CTX) a.dr_lo = a.dr_hi = std::max(0, p - DR_CTX); // older rows are out of its window
        for (int b = 0; b < blk_; ++b) { tok_[m * blk_ + b] = b ? DR_NOISE : q[i].last; pos_[m * blk_ + b] = p + b; }
        part_[m] = {&a, m * blk_, blk_, p}; low = std::min(low, q[i].lane); q[i].most = std::min(q[i].most, blk_);
        Drafting & d = dr_[m++]; d.q = &q[i]; d.con = q[i].con ? q[i].con->clone() : nullptr;
    }
    if (!m) return;
    np_ = m; B_ = m * blk_;
    if (m > 1) share(true);
    if (card_) { card_owner(*part_[0].a); card_step(); }
    dr_log_ = dlog_ + (size_t) (low * N_LANE * DR_BLOCK) * N_VOCAB; // groups drafted since the last step have no chat in common
    pool_.run([&](int t) { draft_step(t); });
    for (int i = 0; i < m; ++i) {
        Lane & a = *part_[i].a; const int p = part_[i].p0; a.dr_hi = p; a.dlog = dr_log_ + (size_t) dr_[i].at * N_VOCAB; dr_[i].con = nullptr;
        if (card_) { a.cdr_hi = p; a.cdr_lo = std::max(a.cdr_lo, p + blk_ - 256); a.card_draft = false; }
    }
}

// Rows of the draft's window for target tokens it has not seen: features -> fc -> norm -> each layer's attn_kv.
void Engine::draft_ctx(Ctx & c, Lane & la, int n) {
    NodeBuf & me = *c.me;
    for (int p = std::max(la.dr_hi, n - DR_CTX); p < n; p += LANE_STEP) {
        const int B = std::min(LANE_STEP, n - p);
        char * shared = me.dact;
        Act a[MAX_STEP]; float * out[MAX_STEP]; float tmp[MAX_STEP][TC];
        const Range r = split(DR_FEAT / 32, TPN, c.k);
        for (int b = 0; b < B; ++b) { a[b] = act_at(shared + act_bytes(DR_FEAT) * (size_t) b, DR_FEAT); quantise(la.feat + (size_t) ((p + b) % FEATS) * DR_FEAT, a[b], r.b, r.e); out[b] = tmp[b]; }
        pool_.node.wait(c.t);
        const int c0 = slot_of(c.t) * TC;
        q6_mul(B, m_->dr_fc, c.nd, c.k * TC, TC, a, out);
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
            win_d(la, c.nd, N_LAYER + i, p + b) = to_i16(v, win(la, c.nd, N_LAYER + i, p + b), D);
        }
        if (p + LANE_STEP < n) pool_.all.wait(c.t); else pool_.node.wait(c.t);
    }
}

void Engine::draft_sync() {
    const int n = this->n();
    Lane & A = *a_;
    if (!can_draft() || A.dr_hi >= n) return;
    if (A.dr_hi < n - DR_CTX) A.dr_lo = A.dr_hi = std::max(0, n - DR_CTX);
    parts(&A, 0, n); B_ = 0;
    pool_.run([&](int t) {
        if (!tl_scratch) { tl_scratch = (char *) node_alloc(SCRATCH, node_of(t), true); _mm_setcsr(_mm_getcsr() | 0x8040); }
        Ctx c{t, node_of(t), local_of(t), 0, nb_[node_of(t)], nb_, tl_scratch};
        draft_ctx(c, A, n);
    });
    if (card_ && card_->plan.draft) A.card_draft = true; // the card gets its rows with the next draft
    A.dr_hi = n;
}

void Engine::draft_step(int t) {
    if (!tl_scratch) { tl_scratch = (char *) node_alloc(SCRATCH, node_of(t), true); _mm_setcsr(_mm_getcsr() | 0x8040); }
    Ctx c{t, node_of(t), local_of(t), B_, nb_[node_of(t)], nb_, tl_scratch};
    NodeBuf & me = *c.me;
    if (t == 0) t_mark_ = now_ms();
    for (int i = 0; i < np_; ++i) { if (i) pool_.all.wait(t); draft_ctx(c, *part_[i].a, part_[i].p0); }
    tick(t, 28);
    if (card_ && t == 1) gpu_step(card_->gpu(), B_, card_->step); // posted after draft_ctx so CPU hides post-prompt weight restore
    if (card_ && card_->plan.draft && t == 1) { // the new rows, on the card
        GpuAttIn & in = *card_->rows; in.n_up = 0; in.same = 1;
        for (int z = 0; z < np_; ++z) {
            Lane & a = *part_[z].a; const int p0 = part_[z].p0, dneed = std::max({0, a.dr_lo, p0 - DR_CTX}), base = card_id(a) * GPU_WIN;
            const bool full = a.card_draft || a.cdr_lo > dneed;
            const int from = full ? dneed : std::max(dneed, std::min(a.dr_hi, a.cdr_hi));
            for (int p = from; p < p0; ++p) for (int i = 0; i < DR_LAYER; ++i) in.up[in.n_up++] = {win(a, 1, N_LAYER + i, p), win_d(a, 1, N_LAYER + i, p), base + (N_LAYER + i) * 256 + (p & 255)};
            if (full) a.cdr_lo = dneed;
        }
        if (in.n_up) job_att_ = gpu_rows(card_->gpu(), &in);
    }
    const int c0 = slot_of(t) * TC, lc = c.k * TC;
    for (int b = 0; b < c.B; ++b) {
        const uint16_t * e = m_->embd + (size_t) tok_[b] * E + c0; float * r = me.R[b][0] + lc;
        for (int i = 0; i < TC; i += 8) _mm256_store_ps(r + i, cvt_bf16(e + i));
        for (int i = 1; i < S; ++i) memcpy(me.R[b][i] + lc, r, TC * 4);
    }
    if (c.k == 0) for (int b = 0; b < c.B; ++b) { Mix & m = me.mix[1][b]; m = {}; m.pre[0] = 1.0f; }
    for (int u = c.k; u < 2 * c.B; u += TPN) me.rope[u / 2][u % 2] = rope_at(pos_[u / 2], u % 2);
    pool_.node.wait(t);
    columns(c, -1, 2 * N_LAYER);
    for (int l = N_LAYER; l < N_ALL; ++l) { attention(c, l); columns(c, 2 * l, 2 * l + 1); ffn(c, l); columns(c, 2 * l + 1, 2 * l + 2); }
    pool_.all.wait(t);
    const auto w1 = [&](int32_t tok, float * v) { for (int i = 0; i < MARKOV; i += 8) _mm256_store_ps(v + i, cvt_bf16(m_->markov1 + (size_t) tok * MARKOV + i)); };
    const auto judge = [&](Drafting & d, int b0, int i) { // thread 0: does token i get drafted?
        alignas(32) float v[MARKOV]; w1(d.prev, v);
        double s = hconf_[b0 + i]; for (int z = 0; z < MARKOV; ++z) s += (double) v[z] * m_->conf[E + z];
        d.q->out.conf[i] = sigmoid((float) s); d.run *= d.q->out.conf[i];
        d.stop = d.run < d.q->stop[i];
    };
    if (t == 0) {
        for (int b = 0; b < c.B; ++b) { double s = 0; for (int nd = 0; nd < N_NODE; ++nd) for (int i = 0; i < TPN; ++i) s += nb_[nd]->part[b][i][MIX + 2]; hconf_[b] = (float) s; }
        dr_rows_ = 0;
        for (int z = 0; z < np_; ++z) {
            Drafting & d = dr_[z]; const int b0 = part_[z].b0; d.run = 1.0f; d.prev = d.q->last; d.need = 0; d.at = dr_rows_; judge(d, b0, 0);
            if (d.stop) continue;                        // no output head for a draft of nothing
            float rmax = d.run;
            for (d.need = 1; d.need < d.q->most; ++d.need) {
                rmax *= sigmoid(hconf_[b0 + d.need] + m_->conf_markov_max + 1e-4f);
                if (rmax < d.q->stop[d.need]) break;
            }
            dr_rows_ += d.need;
        }
    }
    pool_.all.wait(t);
    tick(t, 29);
    if (!dr_rows_) return;
    if (np_ > 1) for (int z = 0, to = 0; z < np_; ++z) for (int i = 0; i < dr_[z].need; ++i, ++to) if (const int b = part_[z].b0 + i; b != to) { // the wanted rows side by side
        memcpy(me.x[to] + lc, me.x[b] + lc, TC * 4); memcpy(me.part[to][c.k], me.part[b][c.k], sizeof me.part[b][c.k]);
    }
    c.B = dr_rows_;
    head(c, dr_log_);
    pool_.all.wait(t); tick(t, 25);
    const Mat & m = m_->markov2;
    const Range r = split(m.per_node, TPN, c.k);
    const int row0 = c.nd * m.per_node + r.b, nr = r.e - r.b;
    float * bias = (float *) c.scratch;
    for (int i = 0; i < DR_BLOCK; ++i) {
        const auto on = [&](const Drafting & d) { return !d.stop && i < d.need; };
        bool any = false, held = false; for (int z = 0; z < np_; ++z) if (const Drafting & d = dr_[z]; on(d)) any = true, held = held || (d.con && d.con->active());
        if (!any) return;
        for (int z = 0; z < np_; ++z) if (const Drafting & d = dr_[z]; on(d)) {
            alignas(64) char ab[act_bytes(MARKOV)]; const Act a = act_at(ab, MARKOV);
            alignas(32) float v[MARKOV]; w1(d.prev, v); quantise(v, a, 0, MARKOV / 32);
            q8_mul(1, m.row(c.nd, r.b), m.stride, nr, MARKOV, &a, &bias);
            float * lg = dr_log_ + (size_t) (d.at + i) * N_VOCAB + row0;
            for (int x = 0; x < nr; ++x) lg[x] += bias[x];
        }
        if (held) {
            pool_.all.wait(t);
            if (t == 0) for (int z = 0; z < np_; ++z) if (Drafting & d = dr_[z]; on(d) && d.con && d.con->active()) try { d.con->mask(dr_log_ + (size_t) (d.at + i) * N_VOCAB, N_VOCAB); } catch (...) { d.stop = true; } // too complex: the session meets the same error outside the pool
            pool_.all.wait(t);
        }
        for (int z = 0; z < np_; ++z) if (const Drafting & d = dr_[z]; on(d)) {
            const float * lg = dr_log_ + (size_t) (d.at + i) * N_VOCAB + row0; double bv; int id; const Ask & j = *d.q;
            if (j.temp > 0) id = row0 + noise_argmax(j.key(j.seed, j.pos0 + (uint64_t) i), lg, nr, row0, 1.0f / j.temp, &bv);
            else { id = 0; for (int x = 1; x < nr; ++x) if (lg[x] > lg[id]) id = x; bv = lg[id]; id += row0; }
            dr_best_[t].v[z] = bv; dr_best_[t].id[z] = id;
        }
        pool_.all.wait(t);
        if (t == 0) for (int z = 0; z < np_; ++z) if (Drafting & d = dr_[z]; on(d)) {
            double v = dr_best_[0].v[z]; int32_t id = dr_best_[0].id[z];
            for (int x = 1; x < N_THREAD; ++x) if (const Best & b = dr_best_[x]; b.v[z] > v || (b.v[z] == v && b.id[z] < id)) v = b.v[z], id = b.id[z];
            Draft & o = d.q->out;
            if (d.con && d.con->active() && v == -INFINITY) { d.stop = true; continue; }
            o.tok[i] = d.prev = id; o.n = i + 1;
            if (d.con) try { d.con->accept(id); } catch (...) { d.stop = true; }
            if (d.stop || id == d.q->eos) d.stop = true;
            else if (i + 1 < d.q->most) judge(d, part_[z].b0, i + 1); else d.stop = true;
        }
        pool_.all.wait(t); tick(t, 30);
    }
}

} // namespace rx
