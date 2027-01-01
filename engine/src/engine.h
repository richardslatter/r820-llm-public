#pragma once
// The forward pass for a few tokens at once, and the K rows it reads.
#include "card.h"
#include "constraint.h"
#include "model.h"
#include <atomic>
#include <functional>
#include <memory>
#include <vector>

namespace rx {

struct NodeBuf;

// Compressed rows of one conversation: written once per position, never changed afterwards.
struct Conv {
    explicit Conv(int n_ctx);
    ~Conv();
    Conv(const Conv &) = delete;
    int n_ctx;
    std::vector<int32_t> tok;               // tokens held
    int16_t * row[N_NODE][4]; float * row_d[N_NODE][4];  // a copy on every node: [b][D]
    int16_t * key[4]; float * key_d[4];     // index keys, pages in turn over the nodes: [b][IDX_D]
    static int rows(int stream, int n) { return stream < 3 ? n / 2 : n; } // complete rows after n tokens
    int pinned[4] = {}, kpinned[4] = {};    // rows and keys registered with the driver
    void unpin();
    size_t bytes() const { return tok.size() * (size_t) (5 * (D * 2 + 4) * 2 + 5 * (IDX_D * 2 + 4) / 2) + ((size_t) 40 << 20); } // memory touched, about: huge pages make even a short one 40 MB
};

// What a position needs besides the compressed rows: every layer's window before it. 5 MB.
struct Snap {
    int n = 0, enc_lo = 0, dec_lo = 0, dr_lo = 0;
    std::vector<int16_t> rows; std::vector<float> d;  // layer by layer, positions max(lo, n-127) .. n-1 (the draft's: n-128)
    std::vector<float> pend;                          // pooling inputs of token n-1: [3][2][D]
};

// What belongs to a running chat besides its rows. A step can hold tokens of several.
struct Lane {
    std::unique_ptr<Conv> cv;
    int16_t * win[N_NODE] = {}; float * wind[N_NODE] = {};
    float * pin = nullptr;                  // pooling inputs of the last tokens, streams 0..2: [stream][slot][s, g][D]
    float * feat = nullptr;                 // what the draft reads
    int pend_lo = -1;                       // first position the pooling inputs are held of
    int enc_lo = 0, dec_lo = 0;             // first position whose window rows are held, layers < 20 and >= 20
    int dr_lo = 0, dr_hi = 0;               // the draft's rows made from features
    int cwin_lo = 0, cwin_hi = 0;           // positions whose window rows the card holds
    int cdr_lo = 0, cdr_hi = 0;             // positions whose draft window rows the card holds
    bool card_draft = false;                // the card lacks the draft's window
    const float * dlog = nullptr;           // its last draft's logits
    int lo_of(int l) const { return l < DEC_FIRST ? enc_lo : l < N_LAYER ? dec_lo : dr_lo; }
};

struct Reading { int lane; const int32_t * tok; int n; const float * logits; }; // a chat's prompt that is read with others; logits: of its last token

class Engine {
public:
    // card: nullptr for the CPU alone
    Engine(const ModelOpts & o, int n_ctx, const CardPlan * card = nullptr);
    ~Engine();
    // the chat that everything below is about, unless it says otherwise
    void use(int lane);
    int  lane() const { return (int) (a_ - lanes_); }
    // appends B (1..8, up to most_step() in a chat's own step) tokens; logits of all of them
    int  most_step() const { return !card_ || shared_ || (n() + SOLO_STEP) * (SOLO_STEP / LANE_STEP) <= card_->plan.key_tokens ? SOLO_STEP : LANE_STEP; } // the card's room for the search's scores
    void decode(const int32_t * tok, int B) { Want w{lane(), tok, B, nullptr}; decode(&w, 1); }
    const float * logits(int b) const { return logits_ + (size_t) b * N_VOCAB; }
    // the same for several chats in one step
    struct Want { int lane; const int32_t * tok; int B; const float * logits; };
    void decode(Want * w, int n);
    // The card's layout: for one chat, or for several (their windows and buffers take the place of a part of the output head)
    void share(bool on);
    bool shared() const { return shared_; }
    bool can_share() const { return can_share_; }
    void card_lost() { if (shared_) { card_->forget_all(); for (Lane & a : lanes_) card_forget(a); } } // a prompt's workspace lay over the rows
    // what the draft reads of a token: [3][E], the streams' mean after layers DR_FROM .. Held for the last 256 positions
    float * features(int64_t pos) const { return a_->feat + (size_t) (pos % FEATS) * DR_FEAT; }
    static constexpr int FEATS = 256;
    int  n() const { return (int) a_->cv->tok.size(); }
    // drops tokens from the end; false when the window's rows before n are no longer held
    bool truncate(int n);
    bool can_truncate(int n) const { return n <= this->n() && (n == 0 || std::max(a_->enc_lo, a_->dec_lo) <= std::max(0, n - (WIN - 1))) && (n % 2 == 0 || n > a_->pend_lo); }
    // Drafts up to `most` (1..5) tokens to follow `last`, the token after the n() held ones. temp 0: greedy; else the token
    // of position i is drawn with noise key(i), the target's own. Stops where the running confidence falls under stop[i].
    struct Draft { int n = 0; int32_t tok[DR_BLOCK]; float conf[DR_BLOCK]; };
    struct Ask { int lane; int32_t last; int most; float temp; uint64_t (* key)(uint64_t seed, uint64_t pos); uint64_t seed, pos0; const float * stop; int32_t eos; Constraint * con; Draft out; };
    void draft(Ask * q, int n);             // for several chats at once
    Draft draft(int32_t last, int most, float temp, uint64_t (* key)(uint64_t seed, uint64_t pos), uint64_t seed, uint64_t pos0, const float * stop, int32_t eos = -1, Constraint * con = nullptr) {
        Ask q{lane(), last, most, temp, key, seed, pos0, stop, eos, con, {}}; draft(&q, 1); return q.out;
    }
    const float * draft_logits(int i) const { return a_->dlog + (size_t) i * N_VOCAB; } // what draft() drew token i from; held until the next step
    void draft_sync();                      // makes the draft's rows of the newest tokens now, so that a snapshot has them
    bool can_draft() const { return m_->draft() != nullptr; }
    void draft_reset(int from) { a_->dr_lo = a_->dr_hi = from; } // features before position `from` are not held
    Conv & conv() { return *a_->cv; }
    Conv & conv(int lane) { return *lanes_[lane].cv; }
    Snap snapshot() { Snap s; snapshot_at(n(), s); return s; }
    void snapshot_at(int n, Snap & s);      // can_truncate(n) must hold, or n == n()
    // continues `c` (nullptr: the current conversation) at s.n, which must be one of its positions
    std::unique_ptr<Conv> restore(const Snap & s, std::unique_ptr<Conv> c = nullptr); // returns the conversation it replaces
    // a new conversation holding the first n tokens' compressed rows of `c`
    std::unique_ptr<Conv> fork(const Conv & c, int n);
    Model & model() { return *m_; }
    Pool & pool() { return pool_; }
    Card * card() { return card_.get(); }

    // checks: called on thread 0 with a whole tensor ([B][n] floats)
    std::function<void(const char *, int, const float *, int, int)> trace;

    // thread 0's time per phase of the last steps, ms; names in engine.cpp
    double prof[32] = {};
    static const char * const prof_name[32];
    static constexpr int RING = 4096;       // window rows kept a layer

private:
    friend class Prompt;
    struct Ctx;                             // a thread's view of a step
    void step(int t);
    double t_mark_ = 0;
    void tick(int t, int i) { if (t == 0) { const double n = now_ms(); prof[i] += n - t_mark_; t_mark_ = n; } }
    template <int B> void before_t(Ctx & c, bool first, int next, int b0);
    void columns(Ctx & c, int prev, int next);
    template <int B> void after_t(Ctx & c, int prev, int b0);
    void engram_apply(Ctx & c, int e);
    void attention(Ctx & c, int l);
    void ffn(Ctx & c, int l);
    void head(Ctx & c, float * out);
    void pull_x(Ctx & c, bool sums);
    void finish_mix(Ctx & c, const SubW & w, int sub);
    void compress(Ctx & c, int l);
    struct Part;
    void pick(Ctx & c, int l);
    void search(Ctx & c, int l, const Part & pt);
    void card_begin();                      // rows and keys the card misses, before a step
    void card_lists(int group, bool search);
    void dump(Ctx & c, const char * name, int l, int n, const std::function<void(int b, float * out)> & f);

    static int16_t * win(const Lane & a, int node, int l, int64_t pos) { return a.win[node] + ((size_t) l * RING + (size_t) (pos % RING)) * D; }
    static float & win_d(const Lane & a, int node, int l, int64_t pos) { return a.wind[node][(size_t) l * RING + (size_t) (pos % RING)]; }
    static float * pool_in(const Lane & a, int stream, int64_t pos, int which) { return a.pin + (((size_t) stream * RING + (size_t) (pos % RING)) * 2 + (size_t) which) * D; }
    int16_t * win(int node, int l, int64_t pos) const { return win(*a_, node, l, pos); }
    float & win_d(int node, int l, int64_t pos) const { return win_d(*a_, node, l, pos); }
    float * pool_in(int stream, int64_t pos, int which) const { return pool_in(*a_, stream, pos, which); }

    Pool pool_;
    std::unique_ptr<Model> m_;
    Lane lanes_[N_LANE], * a_ = lanes_;
    void open(Lane & a);
    const int n_ctx_;
    std::unique_ptr<Card> card_;
    float * card_y_[4] = {}, * card_ekv_[2][4] = {};
    bool card_search_ = false;              // this step's index searches run on the card
    int job_att_ = 0, job_pick_ = 0, job_eg_[2] = {}, job_ff_ = 0, job_head_ = 0;
    bool shared_ = false, can_share_ = true; const Lane * on_card_ = nullptr; // whose rows the card holds in the layout for one chat
    int  card_id(const Lane & a) const { return shared_ ? (int) (&a - lanes_) : 0; }
    void card_forget(Lane & a);
    void card_owner(Lane & a);
    void card_step();                       // positions, windows and ropes of the step's tokens
    NodeBuf * nb_[N_NODE];
    float * dlog_ = nullptr, * ctxf_ = nullptr;
    float hconf_[MAX_STEP];
    struct alignas(64) Best { double v[N_LANE]; int32_t id[N_LANE]; } dr_best_[N_THREAD];
    struct Drafting { Ask * q; std::unique_ptr<Constraint> con; float run; int32_t prev; bool stop; int need, at; } dr_[N_LANE]; // at: its first row of logits
    int dr_rows_ = 0, blk_ = DR_BLOCK; float * dr_log_ = nullptr;
    void draft_ctx(Ctx & c, Lane & a, int n);
    void draft_step(int t);
    float * logits_;
    // the index search on the CPU: every thread's best rows [thread][B][TOPK], the blocks' scores and those kept [B][blocks]
    struct Hit { float s; int32_t row; } * hits_;
    float * rank_; uint8_t * keep_;
    std::vector<int32_t> picks_;            // [B][TOPK]
    int npick_[MAX_STEP];
    // the step
    struct Part { Lane * a; int b0, n, p0; } part_[N_LANE]; // a chat's tokens b0 .. b0+n-1 of the step, at positions p0 ..
    int np_ = 0, B_ = 0;
    int pos_[MAX_STEP];
    int32_t tok_[MAX_STEP];
    void parts(Lane * a, int n, int p0) { part_[0] = {a, 0, n, p0}; np_ = 1; B_ = n; for (int b = 0; b < n; ++b) pos_[b] = p0 + b; }
    uint32_t exp_cnt_[N_LAYER][N_EXP] = {};
    int hot_exp_[N_LAYER][4] = {};
};

} // namespace rx
