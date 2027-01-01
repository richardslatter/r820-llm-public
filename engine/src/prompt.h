#pragma once
// Reads prompts: batches of up to 2048 tokens, two in flight. The card runs everything but part of the experts; the CPU
// takes those the card has no time for while the card works on the other batch.
#include "engine.h"
#include "pkern.h"
#include "prompt_gpu.h"
#include "vision.h"
#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace rx {

constexpr int P_LAST = 256;     // the last tokens whose pooling inputs and features are kept

struct PromptOpts {
    std::string prior;          // tokens per expert and layer of some text, the first guess of what to load; or empty
    int  replay = REPLAY;       // layers 20-39: the last tokens they run on, most (see Prompt::reach). 0: all
    int  waves = 2;             // batches in flight
    int  batch = MAX_BATCH;     // tokens of one, most
    int  pair_from = 280;       // prompts of at least this many tokens are cut in two
    int  least = 40;            // shorter ones are quicker in decode steps
    int  slots = 512;           // experts on the card, most
    float worth = 12;           // tokens an expert should expect to be sent ahead
    int  prof = 0;              // 1: prints where the time went, 2: by kind of work on the card too
};

class Prompt {
public:
    Prompt(Engine & e, const PromptOpts & o);
    ~Prompt();
    // appends n tokens to the engine's conversation. progress(tokens read), on the caller's thread: false stops there, and
    // the conversation then holds what was read. Whenever it runs the engine holds just those tokens and a snapshot is valid
    // (the decoder layers' windows are made at the end); it must not start work on the engine's threads
    // alive, on the caller's thread once a batch and layer: false leaves at once, wherever the read is. read() then returns
    // false and broken() is true: the windows are in no usable state, a snapshot has to be restored before anything else
    bool read(const int32_t * tok, int n, const std::function<bool(int done)> & progress, const std::function<bool()> & alive = {});
    // Several chats' prompts in one pair of waves, all layers for all tokens: for short ones. At most MANY_EACH tokens of a chat, MANY_ALL
    // together, no pictures. Everyone's draft can go on from it. After an exception the engine holds what it held before
    static constexpr int MANY_EACH = REPLAY, MANY_ALL = 2 * P_WAVE - (N_LANE - 1) * WIN;
    // alive: asked once a batch and layer; false leaves, and nothing was read
    bool read_many(Reading * q, int n, const std::function<bool()> & alive = {});
    bool broken() const { return broken_; }
    std::function<bool()> pause; bool paused() const { return paused_; } // see reader.h
    const Vision * vision = nullptr; const std::vector<PictureAt> * pictures = nullptr; // the encoder; where the prompt has pictures (the ids of a read may be negative there only)
    const float * logits() const { return logits_.data(); }     // of the last token
    int  features(float * out, int max) const;                  // last min(n, max) tokens' [3][E]
    int  least() const { return o_.least; }
    PGpu * gpu() { return g_; }
    const char * att_weights(int l) const { return att_[l]; }   // tests
    std::function<void(const char * what, int l, const PWaveIn & w)> trace; // tests: after a step of a layer is queued
    PromptOpts & opts() { return o_; }
    static std::vector<int> cuts(int n, bool odd, const PromptOpts & o); // first token of every wave of a read, and n
    struct Times { void clear() { total = encode = replay = cpu_busy = cpu_wait = gpu_wait = 0; pairs_cpu = pairs_gpu = used = 0; fills = 0; } double total, encode, replay, cpu_busy, cpu_wait, gpu_wait; int64_t pairs_cpu, pairs_gpu, used; std::atomic<int64_t> fills; } times{};

private:
    static constexpr int NC = 4, RING = 4; // copying threads, the same number on every node; pinned pieces of each
    static constexpr size_t PIECE = (size_t) 2608 * (FF / N_NODE), PIECE_D = (size_t) 1184 * (E / N_NODE);
    struct Fill { int l = 0, e = 0, slot = 0, mark = 0; std::atomic<int> state{0}, left{0}; }; // state 0 waiting, 1 started, 2 dropped, 3 on its way; left: quarters to go
    struct Store { Lane * a = nullptr; int mark = 0, kind = 0, at = 0, n = 0, base = 0; const int16_t * src = nullptr; const float * d = nullptr; std::atomic<int> left{0}; }; // kind 0: window of layer `at`, 1: rows of stream `at`, 2: its keys
    struct Job;
    struct Wave { PWaveIn in{}; std::unique_ptr<Job> job; bool cpu = false; int m0 = -1, m1 = -1; char * x = nullptr; float * y = nullptr, * wts = nullptr; int * ids = nullptr, * ptok[2] = {}; float * pwt[2] = {}; int * acts[2] = {}; uint16_t * emb = nullptr; };
    struct Step { int l, n; };                  // a layer of a pair of waves, its tokens

    void image();                               // the dense weights as the card wants them
    void look(Picture & p);                     // makes a picture's rows
    const uint16_t * row(int pos) const;        // what the token at pos starts from
    const uint8_t * pics(const PWaveIn & in) const { return any_pic_ ? pic_ + (in.p0 - pair_) : nullptr; }
    void drive(const int32_t * tok, int n, const std::function<bool(int)> & progress);
    struct Chat { Lane * a; const int32_t * tok; int P, n, wave; PSeg s; };
    void drive_many(Chat * c, int n);
    std::string crew(const std::function<void()> & f); // f on thread 0, the others at its service; what went wrong
    void gather(Wave & w, int x, const uint16_t * emb, const std::vector<int32_t> & hist, int pos);
    void worker(int t);
    void copier(int t);
    void layer(const Step & s, int k, bool started, bool ends);
    void att_in(Wave & w, int l);
    bool relay(int l, bool started);
    // a decoder layer needs rows for as many tokens as the 128-token windows of the layers after it reach back, and room for
    // a rewind of 32; the result is the same as with o_.replay tokens in every layer
    int  reach(int l) const { return o_.replay ? std::min(o_.replay, WIN * (N_LAYER - l) + 32) : 1 << 30; }
    int  from(int l) const { return std::max(pair_, end_ - std::min(end_, reach(l))); }   // the first token with rows in layer l
    int  out_from(int l) const { return l == N_LAYER - 1 && o_.replay ? end_ - 1 : from(l + 1); } // the first one that has to leave it
    void plan(Wave & w, int l, int half, bool last);
    void load_rows(int stream, int n);
    void want(int k);                           // queues the experts of step k
    void post(Job & j);
    void finish(Job & j);
    void finish_cpu(Wave & w);
    void parallel(int n, const std::function<void(int)> & f);
    void store(Lane & a, int kind, int at, int base, int n, const int16_t * src, const float * d);
    void flush_stores();
    void upgate(Job & j, int nd, int i, char * tmp);
    void down(Job & j, int nd, int i, char * tmp);
    void head(const float * R, float * out);
    void pin_rows(int n);
    void keep_pend(int end, int n);
    double gpu_cost(int c) const; double cpu_cost(int c) const;

    Engine & e_; PromptOpts o_; PGpu * g_ = nullptr;
    Mat head_rest_{};
    char * att_[N_LAYER] = {}, * ffn_[N_LAYER] = {}, * eng_[2] = {};
    std::vector<uint8_t> packed_;               // [layer][expert]
    std::vector<float> stat_;                   // [layer][expert]: share of the tokens that use it
    std::vector<float> logits_, feats_; int n_feat_ = 0;
    // expert slots: two halves, one for each of two steps in a row
    static constexpr int NQ = 4096, SPARE = 24; struct Queue { std::unique_ptr<Fill[]> q; std::atomic<unsigned> head{0}; } fq_[2]; // 0: goes first, for the layer at hand; 1: the next layers'
    std::atomic<unsigned> fcur_[NC][2] = {};
    void ask(int queue, int half, int l, int e, int slot, int mark);
    int slots_ = 0, spare_[2] = {}, mark_[2] = {}; Fill * have_[2][N_EXP] = {}; double t_step_ = 0, t_last_ = 0; int n_step_ = 0; // spare slots of a half in use; when its slots became free
    char * ring_[NC] = {};
    static constexpr int NS = 1024; std::unique_ptr<Store[]> sq_; std::atomic<unsigned> shead_{0};
    std::atomic<int> quit_{0};
    // CPU jobs in the order they were posted
    std::atomic<Job *> order_[8]; std::atomic<unsigned> posted_{0};
    std::unique_ptr<Job> par_;
    PGroup * h_ = nullptr; float * yl_[N_NODE] = {}; char * tmp_[N_THREAD] = {};
    Wave w_[2]; int nw_ = 1; bool two_ = false; // waves in flight; the card has room for two
    std::vector<Step> steps_; int n_steps_ = 0;
    int pair_ = 0;                              // first position of the waves in flight
    int16_t * okv_ = nullptr, * orow_ = nullptr, * okey_ = nullptr; float * okvd_ = nullptr, * orowd_ = nullptr, * okeyd_ = nullptr, * osg_ = nullptr; // pinned, from the card
    float * rd_[4] = {}, * kd_[4] = {}, * wd_ = nullptr, * of_ = nullptr, * lastR_ = nullptr, * dims_ = nullptr;
    int base_ = 0, end_ = 0, last_kv_ = 0, sg_n_ = 0; // base_: tokens before the read
    double d_tok_ = 0.08, d_tail_ = 0.12, corr_ = 0, t_cpu_end_ = 0;
    struct Left {};                             // thrown when the caller has gone
    struct Pause {};                            // .. when the read makes a break
    const std::function<bool()> * alive_ = nullptr; bool broken_ = false, paused_ = false; int whole_at_ = 0; // up to where the engine was consistent last
    uint8_t * pic_ = nullptr; bool any_pic_ = false; // tokens of the waves in flight that belong to a picture
    int nctx_ = 0, n_ready_ = 0, n_late_ = 0; double t_read_ = 0, t_plan_ = 0;
    std::atomic<double> fill_ms_{3.0};          // an expert's way to the card, measured
};

} // namespace rx
