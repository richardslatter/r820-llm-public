#pragma once
// The forward pass for a few tokens at once, and the K rows it reads.
#include "card.h"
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
    size_t bytes() const { return tok.size() * (size_t) (5 * (D * 2 + 4) * 2 + 5 * (IDX_D * 2 + 4) / 2); } // memory touched, about
};

// What a position needs besides the compressed rows: every layer's window before it. 5 MB.
struct Snap {
    int n = 0, enc_lo = 0, dec_lo = 0, dr_lo = 0;
    std::vector<int16_t> rows; std::vector<float> d;  // layer by layer, positions max(lo, n-127) .. n-1 (the draft's: n-128)
    std::vector<float> pend;                          // pooling inputs of token n-1: [3][2][D]
};

class Engine {
public:
    // card: nullptr for the CPU alone
    Engine(const ModelOpts & o, int n_ctx, const CardPlan * card = nullptr);
    ~Engine();
    // appends B (1..8) tokens; logits of all of them
    void decode(const int32_t * tok, int B);
    const float * logits(int b) const { return logits_ + (size_t) b * N_VOCAB; }
    // what the draft reads of a token: [3][E], the streams' mean after layers DR_FROM .. Held for the last 256 positions
    float * features(int64_t pos) const { return feat_ + (size_t) (pos % FEATS) * DR_FEAT; }
    static constexpr int FEATS = 256;
    int  n() const { return (int) cv_->tok.size(); }
    // drops tokens from the end; false when the window's rows before n are no longer held
    bool truncate(int n);
    bool can_truncate(int n) const { return n <= this->n() && (n == 0 || std::max(enc_lo_, dec_lo_) <= std::max(0, n - (WIN - 1))); }
    // Drafts up to `most` (1..5) tokens to follow `last`, the token after the n() held ones. temp 0: greedy; else the token
    // of position i is drawn with noise key(i), the target's own. Stops where the running confidence falls under stop[i].
    struct Draft { int n = 0; int32_t tok[DR_BLOCK]; float conf[DR_BLOCK]; };
    Draft draft(int32_t last, int most, float temp, uint64_t (* key)(uint64_t seed, uint64_t pos), uint64_t seed, uint64_t pos0, const float * stop);
    const float * draft_logits(int i) const { return dlog_ + (size_t) i * N_VOCAB; } // what draft() drew token i from
    void draft_sync();                      // makes the draft's rows of the newest tokens now, so that a snapshot has them
    bool can_draft() const { return m_->draft() != nullptr; }
    void draft_reset(int from) { dr_lo_ = dr_hi_ = from; } // features before position `from` are not held
    Conv & conv() { return *cv_; }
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
    void columns(Ctx & c, int prev, int next);
    void engram_apply(Ctx & c, int e);
    void attention(Ctx & c, int l);
    void ffn(Ctx & c, int l);
    void head(Ctx & c, float * out);
    void pull_x(Ctx & c, bool sums);
    void finish_mix(Ctx & c, const SubW & w, int sub);
    void compress(Ctx & c, int l);
    void pick(Ctx & c, int l);
    void card_begin();                      // rows and keys the card misses, before a step
    void card_lists(int group, bool search);
    void dump(Ctx & c, const char * name, int l, int n, const std::function<void(int b, float * out)> & f);

    int16_t * win(int node, int l, int64_t pos) const { return win_[node] + ((size_t) l * RING + (size_t) (pos % RING)) * D; }
    float & win_d(int node, int l, int64_t pos) const { return wind_[node][(size_t) l * RING + (size_t) (pos % RING)]; }
    float * pool_in(int stream, int64_t pos, int which) const { return pin_ + (((size_t) stream * RING + (size_t) (pos % RING)) * 2 + (size_t) which) * D; }

    Pool pool_;
    std::unique_ptr<Model> m_;
    std::unique_ptr<Conv> cv_;
    std::unique_ptr<Card> card_;
    float * card_y_[4] = {}, * card_ekv_[2][4] = {};
    bool card_search_ = false;              // this step's index searches run on the card
    int job_att_ = 0, job_pick_ = 0, job_eg_[2] = {}, job_ff_ = 0, job_head_ = 0;
    int cwin_lo_ = 0, cwin_hi_ = 0;         // positions whose window rows the card holds
    bool card_draft_ = false;               // the card lacks the draft's window
    NodeBuf * nb_[N_NODE];
    int16_t * win_[N_NODE]; float * wind_[N_NODE];
    float * pin_;                           // pooling inputs of the last tokens, streams 0..2: [stream][slot][s, g][D]
    int enc_lo_ = 0, dec_lo_ = 0;           // first position whose window rows are held, layers < 20 and >= 20
    int dr_lo_ = 0, dr_hi_ = 0;             // the draft's rows made from features
    int lo_of(int l) const { return l < DEC_FIRST ? enc_lo_ : l < N_LAYER ? dec_lo_ : dr_lo_; }
    float * dlog_ = nullptr, * ctxf_ = nullptr;
    float hconf_[DR_BLOCK];
    struct alignas(64) Best { double v; int32_t id; } dr_best_[N_THREAD];
    float dr_run_ = 0; int32_t dr_prev_ = 0; bool dr_stop_ = false; int dr_need_ = 0;
    void draft_ctx(Ctx & c);
    void draft_step(int t, const struct DraftJob & j, Draft & o);
    float * logits_, * feat_, * score_;
    std::vector<int32_t> picks_;            // [B][TOPK]
    int npick_[MAX_STEP];
    // the step
    int B_ = 0, p0_ = 0;
    const int32_t * tok_ = nullptr;
};

} // namespace rx
