#include "session.h"
#include "engine.h"
#include "fiber.h"
#include "reader.h"
#include "sampler.h"
#include "spec.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <future>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>

namespace rx {

namespace {

// A conversation on the shelf: its rows, and the positions it can be continued from.
struct Shelf {
    std::unique_ptr<Conv> conv;                  // nullptr while it is the engine's
    std::vector<Snap> snaps;                     // ascending
    uint64_t used = 0;
    bool prefix = false;                         // a system prompt: kept longest
    int turn = 0;                                // where its last answer began
};

// A place to run a chat in: a lane of the engine and what goes with it.
struct Seat {
    std::unique_ptr<Shelf> cur;                  // the lane's conversation
    Suffix sfx; Frames frames;
    const float * last = nullptr;                // logits of the prompt's last token
    std::function<bool()> alive;                 // the request's
    const std::vector<PictureAt> * pictures = nullptr;
    int stops[2] = {};                           // the starts of the prompt that are read on their own and kept for other chats: the system prompt, and what a harness adds to it; 0: none
    bool busy = false;
};

// A job of start(), and what it waits for.
struct Job {
    std::unique_ptr<Fiber> fiber;
    enum { Go, Read, Draft, Step, Aside } want = Go;
    std::future<void> * side = nullptr;          // Aside
    Seat * seat = nullptr;
    int32_t tok[SOLO_STEP]; int n = 0;           // Step: its tokens; Read: how many are left
    const int32_t * text = nullptr; bool read = false; // Read: the tokens, if others may be read with them; read: that is done
    const float * rows = nullptr;                // what the step or the read gave
    Engine::Ask ask{};                           // Draft
    std::exception_ptr err;
};

struct FileHead { char magic[8]; uint64_t model; int32_t n, snaps; }; // then the tokens, the rows, the snapshots
struct SnapHead { int32_t n, enc, dec, dr; uint64_t rows, d, pend; };
constexpr char MAGIC[9] = "RXCONV03";

size_t common(const std::vector<int32_t> & a, const std::vector<int32_t> & b) { size_t k = 0; const size_t m = std::min(a.size(), b.size()); while (k < m && a[k] == b[k]) ++k; return k; }

class Live : public Session {
public:
    Live(const SessionOpts & o, Engine & e, const Tokenizer & t, Reader * r) : o_(o), e_(e), tok_(t), rd_(r) {
        s_->cur = std::make_unique<Shelf>(); s_->cur->snaps.push_back(Snap{});
        user_ = tok_.find("<｜User｜>");
        const auto kind = std::make_shared<std::vector<uint8_t>>((size_t) tok_.size()); // tokens that open a tag, that close one
        for (int i = 0; i < tok_.size(); ++i) { const std::string p = tok_.piece(i, false); (*kind)[(size_t) i] = (uint8_t) ((p == "<" || p == "</") | (p.find('>') != p.npos) << 1); }
        for (Seat & q : seats_) q.frames.setup(tok_.find("｜DSML｜"), [kind](int32_t t) { return t >= 0 && ((*kind)[(size_t) t] & 1); }, [kind](int32_t t) { return t >= 0 && ((*kind)[(size_t) t] & 2) != 0; });
        if (!o_.prefix_dir.empty()) scan_disk();
    }

    int n_ctx() const override { return e_.conv().n_ctx; }
    int n_past() const override { return e_.n(); }
    std::vector<int32_t> tokens() const override { auto t = e_.conv().tok; for (int32_t & x : t) if (x < 0) x = IMAGE_TOKEN; return t; }
    void clear() override { fresh(); }

    void start(std::function<void()> f) override { jobs_.push_back(std::make_unique<Job>()); jobs_.back()->fiber = std::make_unique<Fiber>(std::move(f)); }
    int  running() const override { return (int) jobs_.size(); }
    void aside(const std::function<void()> & f) override {
        if (!job_) return f();
        std::future<void> t = std::async(std::launch::async, [&f] { unpin_thread(); f(); });
        job_->side = &t; wait(Job::Aside); t.get();
    }
    void pump() override {
        const auto back = [](Job & j, int ms) { return j.side->wait_for(std::chrono::milliseconds(ms)) == std::future_status::ready; };
        if (std::all_of(jobs_.begin(), jobs_.end(), [](auto & j) { return j->want == Job::Aside; }) && !jobs_.empty()) back(*jobs_[0], 5); // nothing else to do
        for (size_t i = 0; i < jobs_.size(); ++i) if (jobs_[i]->want == Job::Go || (jobs_[i]->want == Job::Aside && back(*jobs_[i], 0))) go(*jobs_[i]);
        std::vector<Job *> step, draft; Job * read = nullptr; // the shortest prompt first
        for (auto & j : jobs_) { if (j->fiber->done() || j->want == Job::Aside) continue; if (j->want == Job::Step) step.push_back(j.get()); else if (j->want == Job::Draft) draft.push_back(j.get()); else if (!read || j->n < read->n) read = j.get(); }
        if (!draft.empty()) {
            Engine::Ask q[N_LANE]; int n = 0; std::exception_ptr err;
            for (Job * j : draft) q[n++] = j->ask;
            try { if (jobs_.size() == 1) e_.share(false); e_.draft(q, n); } catch (...) { err = std::current_exception(); }
            for (int i = 0; i < n; ++i) { draft[(size_t) i]->ask.out = q[i].out; draft[(size_t) i]->err = err; }
            for (Job * j : draft) { go(*j); if (!j->fiber->done() && j->want == Job::Step) step.push_back(j); }
        }
        const double t0 = now_ms();
        if (read && (step.empty() || owed_ <= 0)) {
            if (!read_together(*read)) go(*read);
            if (!step.empty()) owed_ = (now_ms() - t0) * WRITE_SHARE;
        }
        else if (!step.empty()) {
            Engine::Want w[N_LANE]; int n = 0; std::exception_ptr err;
            const int each = step.size() > 1 ? LANE_STEP : SOLO_STEP; int most = each; const auto sum = [&](int m) { int s = 0; for (Job * j : step) s += std::min(j->n, m); return s; };
            while (sum(most) > MAX_STEP) --most;         // too many for one step: the longest are cut
            int spare = MAX_STEP - sum(most);
            for (Job * j : step) { const int k = std::min({j->n, each, most + (spare > 0)}); spare -= k > most; j->n = k; w[n++] = {(int) (j->seat - seats_), j->tok, k, nullptr}; }
            try { if (jobs_.size() == 1) e_.share(false); e_.decode(w, n); } catch (...) { err = std::current_exception(); }
            if (err && n > 1) for (int i = 0; i < n; ++i) { // nothing was added: each on its own, so that only the one at fault fails
                std::exception_ptr e; try { e_.decode(w + i, 1); } catch (...) { e = std::current_exception(); }
                step[(size_t) i]->rows = w[i].logits; step[(size_t) i]->err = e; go(*step[(size_t) i]);
            } else {
                for (int i = 0; i < n; ++i) { step[(size_t) i]->rows = w[i].logits; step[(size_t) i]->err = err; }
                for (Job * j : step) go(*j);
            }
            owed_ -= now_ms() - t0;
        }
        std::erase_if(jobs_, [](auto & j) { return j->fiber->done(); });
        s_ = seats_; e_.use(0);
    }

    Stop generate(GenRequest & r, GenStats & st, const std::function<bool(int, int, int)> & on_prompt, const std::function<bool(const TokenOut *, int)> & on_tokens) override {
        const double t0 = now_ms();
        std::random_device rnd;
        st.seed = r.sampling.seed >= 0 ? r.sampling.seed : (int64_t) (rnd() & 0x7fffffff);
        const std::vector<int32_t> & p = r.prompt;
        const int P = (int) p.size();
        if (P < 1) throw std::runtime_error("the prompt is empty");
        if (P >= n_ctx()) throw std::runtime_error("the prompt is longer than the context");
        sit();
        s_->alive = r.alive; s_->pictures = &r.pictures;
        struct Clear { Live & s; ~Clear() { s.leave(); } } clear{*this};
        const int sys = (int) (std::find(p.begin(), p.end(), user_) - p.begin());
        const auto worth = [&](int n) { return r.cache_prompt && n >= o_.prefix_min && n < P ? n : 0; };
        s_->stops[0] = worth(sys); s_->stops[1] = r.fixed - s_->stops[0] >= 256 ? worth(r.fixed) : 0;
        st.cached_n = place(p, r.cache_prompt);
        st.prompt_n = P - st.cached_n;
        s_->cur->turn = P;
        if (!read(p, st.cached_n, [&](int done) { st.prompt_ms = now_ms() - t0; return on_prompt(done - st.cached_n, P - st.cached_n, st.cached_n); })) { keep_end(); return Stop::Cancelled; }
        const double t1 = now_ms();
        st.prompt_ms = t1 - t0; st.held = e_.n();
        const Stop s = write(r, st, t1, on_tokens);
        keep_end();
        st.predicted_ms = now_ms() - t1;
        return s;
    }

    int save(const std::string & path) override {
        std::vector<const Snap *> s; for (auto & x : s_->cur->snaps) if (x.n > 0 && x.n <= e_.n()) s.push_back(&x);
        if (s.empty() || s.back()->n != e_.n()) throw std::runtime_error("there is no conversation to save");
        if (s.size() > 6) s.erase(s.begin(), s.end() - 6);
        return write_file(path, e_.conv(), s);
    }
    int restore(const std::string & path) override {
        auto s = std::make_unique<Shelf>(); auto c = std::make_unique<Conv>(n_ctx());
        if (!read_file(path, *c, s->snaps)) throw std::runtime_error("not a conversation this model can continue: " + path);
        s->turn = s->snaps.size() > 1 ? s->snaps[s->snaps.size() - 2].n : 0;
        switch_to(std::move(s), std::move(c));
        return e_.n();
    }

private:
    const SessionOpts o_;
    Engine & e_;
    const Tokenizer & tok_;
    Reader * rd_;
    Seat seats_[N_LANE], * s_ = seats_;          // s_: the chat that is at work now; the first seat keeps its conversation when it is done
    std::vector<std::unique_ptr<Job>> jobs_; Job * job_ = nullptr;
    double owed_ = 0;                            // ms of writing before the next prompt is read
    static constexpr double WRITE_SHARE = 0.5;
    static constexpr int MANY_HELD = 200000;     // tokens of all chats that are read together: their rows have to fit on the card
    std::vector<std::unique_ptr<Shelf>> shelf_;
    uint64_t clock_ = 0;
    int32_t user_ = -1;
    struct DiskEntry { std::string path; std::vector<int32_t> tok; };
    std::vector<DiskEntry> disk_;

    // ---- side by side ----

    void go(Job & j) { // until it waits again
        job_ = &j; if (j.seat) take(*j.seat);
        j.want = Job::Go; j.fiber->resume(); job_ = nullptr;
    }
    void take(Seat & s) { s_ = &s; e_.use((int) (&s - seats_)); }
    void wait(decltype(Job::want) w) { Job & j = *job_; j.want = w; j.fiber->yield(); if (j.err) std::rethrow_exception(std::exchange(j.err, nullptr)); }
    const float * step(const int32_t * t, int & n) { // the logits of n tokens of this chat, made in a step with those of others; fewer when there are many
        if (!job_) { e_.decode(t, n); return e_.logits(0); }
        std::copy(t, t + n, job_->tok); job_->n = n; wait(Job::Step); n = job_->n; return job_->rows;
    }
    Engine::Draft draft(Engine::Ask q) {
        q.lane = (int) (s_ - seats_);
        if (!job_ || jobs_.size() == 1) { e_.draft(&q, 1); return q.out; }
        job_->ask = q; wait(Job::Draft); return job_->ask.out;
    }
    bool read_together(Job & first) { // the short prompts that wait, in one read
        std::vector<Job *> v; int all = 0, held = 0;
        const auto add = [&](Job & j) {
            if (!j.text || j.want != Job::Read || j.fiber->done() || j.n < rd_->least() || j.n > rd_->many_each()) return;
            const int h = e_.conv((int) (j.seat - seats_)).tok.size() + j.n; if (all + j.n > rd_->many_all() || held + h > std::min(MANY_HELD, n_ctx())) return;
            v.push_back(&j); all += j.n; held += h;
        };
        add(first); if (v.empty()) return false;
        for (auto & j : jobs_) if (j.get() != &first) add(*j);
        if (v.size() < 2) return false;
        Reading q[N_LANE]; int n = 0;
        for (Job * j : v) q[n++] = {(int) (j->seat - seats_), j->text, j->n, nullptr};
        bool ok = false;
        try { ok = rd_->read_many(q, n, [&] { return std::any_of(v.begin(), v.end(), [](Job * j) { return !j->seat->alive || j->seat->alive(); }); }); } catch (const std::exception & e) { // nothing was read: each on its own
            fprintf(stderr, "a joint read failed: %s\n", e.what()); for (Job * j : v) j->text = nullptr;
            return true;
        }
        for (int i = 0; i < n; ++i) { v[(size_t) i]->rows = ok ? q[i].logits : nullptr; v[(size_t) i]->read = true; }
        for (Job * j : v) go(*j);
        return true;
    }
    bool others(int left) const { // does someone wait who should not wait for `left` more tokens?
        if (waiting && waiting()) return true;
        for (auto & j : jobs_) if (j.get() != job_ && (j->want == Job::Step || j->want == Job::Draft || (j->want == Job::Read && j->n < left))) return true;
        return false;
    }
    void sit() {
        Seat * s = seats_; while (s->busy) if (++s == seats_ + N_LANE) throw std::runtime_error("no place for another chat");
        take(*s); s->busy = true; if (job_) job_->seat = s;
        if (!s->cur) { s->cur = std::make_unique<Shelf>(); s->cur->snaps.push_back(Snap{}); }
    }
    void leave() {
        s_->alive = {}; s_->pictures = nullptr; s_->busy = false; if (job_) job_->seat = nullptr;
        if (s_ != seats_) fresh(); // its conversation goes on the shelf
    }

    // ---- which conversation the prompt continues ----

    // The last snapshot at or before lcp. One taken inside a prompt has no windows for the decoder layers: it serves only when
    // enough of the prompt of P tokens follows for them (P = 0: any).
    const Snap * best_snap(const Shelf & s, int lcp, int P = 0) const {
        const Snap * b = nullptr;
        for (auto & x : s.snaps) if (x.n <= lcp && (!b || x.n > b->n) && (P == 0 || x.dec_lo <= std::max(0, x.n - (WIN - 1)) || ahead(x.n, P) >= REPLAY)) b = &x;
        return b;
    }
    int ahead(int n, int P) const { for (const int s : s_->stops) if (n < s) return s - n; return P - n; } // tokens the first read from n on takes in

    // Puts the engine at the longest usable start of p and returns its length (< p.size(): one token at least is read again).
    int place(const std::vector<int32_t> & p, bool reuse) {
        const int most = (int) p.size() - 1;
        ++clock_;
        if (!reuse) { if (e_.n() > 0) fresh(); return 0; }
        const int here = std::min(most, (int) common(p, e_.conv().tok));
        // the current one: at its end, or cut back while the windows are still held, or from a snapshot
        int from = 0; const Shelf * src = s_->cur.get(); bool cut = false;
        const bool whole = here == e_.n() && (can_cut(here) || here == 0 || ahead(here, most + 1) >= REPLAY);
        if (whole) from = here;
        else if (can_cut(here)) from = here, cut = true;
        else if (const Snap * s = best_snap(*s_->cur, here, most + 1)) from = s->n;
        for (auto & q : shelf_) {
            const int l = std::min(most, (int) common(p, q->conv->tok));
            const Snap * s = best_snap(*q, l, most + 1);
            if (s && s->n > from + 16) from = s->n, src = q.get(), cut = false;
        }
        const Conv * other = nullptr;                // the best start is another running chat's: copied
        for (int i = 0; i < N_LANE; ++i) if (Seat & q = seats_[i]; &q != s_ && q.cur && q.busy) {
            const int l = std::min(most, (int) common(p, e_.conv(i).tok));
            const Snap * s = best_snap(*q.cur, l, most + 1);
            if (s && s->n > from + 16) from = s->n, src = q.cur.get(), other = &e_.conv(i), cut = false;
        }
        if (load_disk(p, from)) { other = nullptr; src = shelf_.back().get(); cut = false; from = src->snaps.back().n; }
        if (src == s_->cur.get() && whole) { s_->cur->used = clock_; return from; }
        if (from == 0) { fresh(); return 0; }
        // a branch before the last answer: that chat may come back, go on in a copy. Inside the answer (its thinking is
        // not sent back, or it is written again): the rest is dropped
        const bool split = src->prefix || other || from + 8 < src->turn;
        if (src == s_->cur.get()) {
            if (split) {
                auto c = e_.fork(e_.conv(), from);
                Snap s = cut ? snap_at(from) : *best_snap(*s_->cur, from);
                auto n = std::make_unique<Shelf>(); n->snaps.push_back(s);
                switch_to(std::move(n), std::move(c));
            } else if (cut) { e_.truncate(from); drop_snaps(from); if (s_->cur->snaps.empty()) s_->cur->snaps.push_back(snap_at(from)); }
            else { const Snap s = *best_snap(*s_->cur, from); e_.restore(s); drop_snaps(from); }
        } else {
            const Snap s = *best_snap(*src, from);
            if (split) {
                auto c = e_.fork(other ? *other : *src->conv, from); const_cast<Shelf *>(src)->used = clock_;
                auto n = std::make_unique<Shelf>(); n->snaps.push_back(s);
                switch_to(std::move(n), std::move(c));
            } else {
                const auto it = std::find_if(shelf_.begin(), shelf_.end(), [&](auto & q) { return q.get() == src; });
                auto n = std::move(*it); shelf_.erase(it);
                auto c = std::move(n->conv); switch_to(std::move(n), std::move(c), from);
            }
        }
        s_->cur->used = clock_;
        return e_.n();
    }

    bool can_cut(int n) const { return n > 0 && e_.can_truncate(n); }
    Snap snap_at(int n) { Snap s; e_.snapshot_at(n, s); return s; }
    void drop_snaps(int n) { std::erase_if(s_->cur->snaps, [&](const Snap & s) { return s.n > n; }); }
    void fresh() { auto n = std::make_unique<Shelf>(); n->snaps.push_back(Snap{}); switch_to(std::move(n), std::make_unique<Conv>(n_ctx())); }

    // the engine takes conversation c at its snapshot of position `at` (-1: the last one); the one it had goes on the shelf
    void switch_to(std::unique_ptr<Shelf> n, std::unique_ptr<Conv> c, int at = -1) {
        if (!c) c = std::make_unique<Conv>(n_ctx());
        if (n->snaps.empty()) n->snaps.push_back(Snap{});
        const Snap * s = at >= 0 ? best_snap(*n, at) : &n->snaps.back();
        const Snap copy = *s;
        auto old = e_.restore(copy, std::move(c));
        if (old && old->tok.size() >= 64) { s_->cur->conv = std::move(old); s_->cur->used = clock_; shelf_.push_back(std::move(s_->cur)); }
        s_->cur = std::move(n); drop_snaps(copy.n);
        s_->sfx.clear(); s_->frames.clear();
        trim();
    }

    void trim() { // the least recently used ones go; a system prompt counts as used 32 requests later
        const auto rank = [](const auto & s) { return s->used + (s->prefix ? 32 : 0); };
        for (;;) {
            size_t sum = 0; for (int i = 0; i < N_LANE; ++i) if (seats_[i].cur) sum += e_.conv(i).bytes(); for (auto & q : shelf_) { sum += q->conv->bytes(); for (auto & s : q->snaps) sum += s.rows.size() * 2; }
            if (sum <= o_.cache_bytes || shelf_.empty()) return;
            size_t v = 0; for (size_t i = 1; i < shelf_.size(); ++i) if (rank(shelf_[i]) < rank(shelf_[v])) v = i;
            shelf_.erase(shelf_.begin() + (long) v);
        }
    }

    void keep_snap() { // of the current end; the oldest inner ones thin out
        auto & v = s_->cur->snaps;
        std::erase_if(v, [&](const Snap & s) { return s.n >= e_.n(); });
        e_.draft_sync();
        v.push_back(e_.snapshot());
        while (v.size() > 96) { size_t w = 1; int gap = 1 << 30; for (size_t i = 1; i + 8 < v.size(); ++i) if (v[i + 1].n - v[i - 1].n < gap) gap = v[i + 1].n - v[i - 1].n, w = i; v.erase(v.begin() + (long) w); }
    }
    void keep_end() { if (e_.n() > 0) keep_snap(); }

    // ---- reading ----

    bool read_part(const int32_t * t, int n, const std::function<bool(int)> & progress) { // t follows what is held
        if (rd_ && (n >= rd_->least() || std::any_of(t, t + n, [](int32_t x) { return x < 0; }))) {
            const int base = e_.n();
            const auto back = [&] { if (rd_->broken()) { const Snap s = s_->cur->snaps.back(); e_.restore(s); } };
            for (int at = 0; at < n; ) {
                if (job_ && (at > 0 || jobs_.size() > 1)) {
                    job_->n = n - at; job_->text = std::any_of(t + at, t + n, [](int32_t x) { return x < 0; }) ? nullptr : t + at; job_->read = false; wait(Job::Read);
                    if (std::exchange(job_->read, false)) { s_->last = job_->rows; return s_->last && progress(e_.n()); }
                }
                bool ok = false; std::exception_ptr err; const int from = at;
                rd_->pictures(s_->pictures); rd_->pause = [&] { return job_ && others(base + n - e_.n()); };
                try { ok = rd_->read(t + at, n - at, [&](int done) {
                    if (from + done < n) { e_.draft_reset(e_.n()); keep_snap(); } // no features inside a prompt: the decoder layers have not run
                    return progress(base + from + done);
                }, s_->alive); } catch (...) { err = std::current_exception(); }
                rd_->pictures(nullptr);
                if (err) { back(); std::rethrow_exception(err); }
                if (rd_->paused()) { at = e_.n() - base; continue; }
                if (!ok) { back(); return false; }
                at = n;
            }
            s_->last = rd_->logits();
            return true;
        }
        for (int i = 0; i < n; ) {
            int B = std::min(LANE_STEP, n - i); const float * const lg = step(t + i, B);
            s_->last = lg + (size_t) (B - 1) * N_VOCAB; i += B;
            if (!progress(e_.n())) return false;
        }
        return true;
    }

    bool read(const std::vector<int32_t> & p, int from, const std::function<bool(int)> & progress) {
        int at = from; const int P = (int) p.size();
        for (const int s : s_->stops) if (at < s) {
            if (!read_part(p.data() + at, s - at, progress)) return false;
            at = s; keep_snap();
            remember_prefix();
        }
        if (!read_part(p.data() + at, P - at, progress)) return false;
        if (can_cut(P - 1)) { e_.draft_sync(); drop_snaps(P - 2); s_->cur->snaps.push_back(snap_at(P - 1)); } // the next turn, or this one again, differs from the last token (<think>) on
        else keep_snap();
        return true;
    }

    // ---- writing ----

    Stop write(GenRequest & r, GenStats & st, double t1, const std::function<bool(const TokenOut *, int)> & on_tokens) {
        const Sampling & s = r.sampling;
        Constraint * c = r.constraint.get();
        const bool plain = s.plain() && s.n_probs == 0;
        std::unique_ptr<Sampler> smp;
        uint64_t seed = (uint64_t) st.seed + 0x9e3779b97f4a7c15ull;
        uint64_t pos = r.prompt.size();          // tokens chosen or given so far
        if (!plain) { smp = Sampler::make(tok_, s, seed, n_ctx()); for (int32_t t : r.prompt) smp->accept(t, false); }
        const float temp = std::max(0.0f, s.temp);
        std::vector<float> scratch;
        // one token from a row, whatever the request asks for
        const auto pick = [&](const float * row, int32_t guess, bool have_guess) {
            TokenOut o{};
            if (smp) { scratch.assign(row, row + N_VOCAB); return smp->sample(scratch.data(), N_VOCAB, c); }
            if (have_guess) o.tok = guess; else choose(e_.pool(), &row, 1, temp, seed, pos, &o.tok);
            if (c && c->active() && !c->allows(o.tok)) {
                scratch.assign(row, row + N_VOCAB); c->mask(scratch.data(), N_VOCAB);
                float mx = -INFINITY; for (int j = 0; j < N_VOCAB; ++j) mx = std::max(mx, scratch[(size_t) j]);
                if (mx == -INFINITY) { o.tok = tok_.eos(); return o; }
                const float * x = scratch.data(); choose(e_.pool(), &x, 1, temp, seed, pos, &o.tok);
            }
            return o;
        };
        const auto took = [&](int32_t t) { if (c) c->accept(t); if (smp) smp->accept(t, true); ++pos; ++st.predicted_n; };

        const int most = r.max_tokens < 0 ? 1 << 30 : r.max_tokens;
        if (most == 0) return Stop::Length;
        TokenOut out[SOLO_STEP];
        out[0] = pick(s_->last, 0, false); took(out[0].tok);
        st.predicted_ms = now_ms() - t1;
        if (!on_tokens(out, 1)) return Stop::Caller;
        if (tok_.is_eog(out[0].tok) && !s.ignore_eos) return Stop::Eos;
        int32_t last = out[0].tok;
        uint64_t round = 0; bool streak = false; // streak: the last draft stood whole, and so the next one is likely to
        std::vector<float> under;                // the rows of a round, under the grammar
        for (;;) {
            if (st.predicted_n >= most) return Stop::Length;
            const int n = e_.n(), room = std::min({e_.most_step() - 1, most - st.predicted_n - 1, n_ctx() - n - 2});
            if (n + 1 >= n_ctx()) return Stop::Context;
            // a draft: the text's own continuation when it repeats itself, else the draft model's
            int32_t batch[SOLO_STEP]; batch[0] = last; int L = 0, D = 0; // tokens drafted, the first D of them by the model
            if (o_.drafts && room > 0) {
                const auto & held = e_.conv().tok;
                s_->frames.sync(held, s_->sfx.sync(held)); // a tool call's fixed text, then what repeats, then the draft model
                if (const int k = s_->frames.next(held, batch, 1, room, batch + 1); k >= 5) L = k; else if (room >= 5) L = s_->sfx.find(last, room, batch + 1);
                if (L == 0 && e_.can_draft()) {
                    const Engine::Draft d = draft({0, last, std::min(room, streak ? DR_BLOCK : DR_FEW), temp, noise_key, seed, pos, o_.stop, s.ignore_eos ? -1 : tok_.eos(), c, {}});
                    L = D = d.n; std::copy(d.tok, d.tok + L, batch + 1);
                    float run = 1; for (int i = 0; i < D; ++i) run *= d.conf[i];
                    if (run > 0.6f) L += s_->frames.next(held, batch, D + 1, room - D, batch + 1 + D); // its tail
                }
            }
            int k1 = L + 1; const float * const lg = step(batch, k1); L = k1 - 1; D = std::min(D, L);
            st.draft_n += L; for (int i = 0; i < L; ++i) ++st.drafted_at[i];
            const float * rows[SOLO_STEP]; for (int i = 0; i <= L; ++i) rows[i] = lg + (size_t) i * N_VOCAB;
            int m = 0; int32_t ids[SOLO_STEP];     // tokens this round yields
            bool sure = false, masked = false;
            if (D > 0 && plain && temp > 0) {
                int D_eff = D;
                if (c) { // the target's rows under the grammar, along the draft; stop at the first disallowed draft token
                    const auto g = c->clone();
                    for (int i = 0; i <= D_eff; ++i) {
                        if (g->active()) {
                            masked = true; under.resize((size_t) LANE_STEP * N_VOCAB);
                            float * x = under.data() + (size_t) i * N_VOCAB; memcpy(x, rows[i], (size_t) N_VOCAB * 4); g->mask(x, N_VOCAB); rows[i] = x;
                            if (i < D_eff && !g->allows(batch[i + 1])) { D_eff = i; break; }
                        }
                        if (i < D_eff) g->accept(batch[i + 1]);
                    }
                }
                if (D_eff > 0) {
                    const float * q[LANE_STEP]; for (int i = 0; i < D_eff; ++i) q[i] = e_.draft_logits(i);
                    m = verify_block(e_.pool(), rows, q, batch + 1, D_eff, temp, noise_key(seed ^ 0x5bd1e995973ac19bull, pos), ids);
                    sure = m > 0; if (m == D + 1) m = L + 1; // the drafted ones stand: the tail behind them is judged token by token
                    seed = noise_mix(seed + ++round) | 1ull << 32; // the draft's noise is spent: positions drawn again get new noise
                }
            }
            if (!sure) {
                m = L + 1;
                if (!smp) {
                    if (masked) {
                        float mx = -INFINITY; for (int j = 0; j < N_VOCAB; ++j) mx = std::max(mx, rows[0][j]);
                        if (mx == -INFINITY) { m = 1; ids[0] = tok_.eos(); }
                        else choose(e_.pool(), rows, L + 1, temp, seed, pos, ids);
                    } else choose(e_.pool(), rows, L + 1, temp, seed, pos, ids);
                }
            }
            int k = 0; bool eos = false;
            for (; k < m; ) {
                // a constraint that came up inside the round holds for the rest of it
                if (sure && k <= D && (masked || !(c && c->active()))) out[k] = TokenOut{ids[k], 0, {}};
                else out[k] = pick(rows[k], ids[k], !smp && !sure);
                const int32_t x = out[k].tok;
                took(x); ++k;
                if (tok_.is_eog(x) && !s.ignore_eos) { eos = true; break; }
                if (k <= L && x != batch[k]) break;
                if (k > L) break;
            }
            if (D) streak = D >= DR_FEW && k > D;
            st.draft_accepted += std::min(k - 1, L); for (int i = 0; i < std::min(k - 1, L); ++i) ++st.accepted_at[i];
            e_.truncate(n + k);                  // `last` and the accepted ones; the newest token is read next round
            last = out[k - 1].tok;
            st.predicted_ms = now_ms() - t1; st.held = e_.n();
            if (!on_tokens(out, k)) return Stop::Caller;
            if (eos) return Stop::Eos;
        }
    }

    // ---- system prompts on disk ----

    uint64_t model_id() const { return (uint64_t) e_.model().file().file_bytes() * 0x9e3779b97f4a7c15ull ^ o_.model_tag; }

    static void put(FILE * f, const void * p, size_t n) { if (n && fwrite(p, 1, n, f) != n) throw std::runtime_error("cannot write"); }
    int write_file(const std::string & path, const Conv & c, const std::vector<const Snap *> & snaps) {
        const int n = snaps.back()->n;
        const std::string tmp = path + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb"); if (!f) throw std::runtime_error("cannot write " + tmp);
        std::vector<char> io_buf(1 << 20); setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());
        try {
            FileHead h{{}, model_id(), n, (int32_t) snaps.size()}; memcpy(h.magic, MAGIC, 8);
            put(f, &h, sizeof h); put(f, c.tok.data(), (size_t) n * 4);
            for (int i = 0; i < 4; ++i) { const size_t r = (size_t) Conv::rows(i, n); put(f, c.row[0][i], r * D * 2); put(f, c.row_d[0][i], r * 4); put(f, c.key[i], r * IDX_D * 2); put(f, c.key_d[i], r * 4); }
            for (const Snap * s : snaps) {
                const SnapHead q{s->n, s->enc_lo, s->dec_lo, s->dr_lo, s->rows.size(), s->d.size(), s->pend.size()};
                put(f, &q, sizeof q); put(f, s->rows.data(), s->rows.size() * 2); put(f, s->d.data(), s->d.size() * 4); put(f, s->pend.data(), s->pend.size() * 4);
            }
        } catch (...) { fclose(f); unlink(tmp.c_str()); throw; }
        if (fclose(f) != 0 || rename(tmp.c_str(), path.c_str()) != 0) { unlink(tmp.c_str()); throw std::runtime_error("cannot write " + path); }
        return n;
    }
    bool read_file(const std::string & path, Conv & c, std::vector<Snap> & snaps) {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC); if (fd < 0) return false;
        struct stat sb; if (fstat(fd, &sb) != 0) { close(fd); return false; }
        const size_t len = (size_t) sb.st_size; if (len < sizeof(FileHead)) { close(fd); return false; }
        const char * m = (const char *) mmap(nullptr, len, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0); close(fd);
        if (m == MAP_FAILED) return false;
        struct Unmap { const char * m; size_t n; ~Unmap() { munmap((void *) m, n); } } u{m, len};
        FileHead h; memcpy(&h, m, sizeof h);
        if (memcmp(h.magic, MAGIC, 8) || h.model != model_id() || h.n < 1 || h.n >= c.n_ctx || h.snaps < 1 || h.snaps > 64) return false;
        size_t want = sizeof h + (size_t) h.n * 4;
        for (int i = 0; i < 4; ++i) want += (size_t) Conv::rows(i, h.n) * (D * 2 + 4 + IDX_D * 2 + 4);
        if (want > len) return false;
        const char * p = m + sizeof h;
        const auto take = [&](void * d, size_t n) { memcpy(d, p, n); p += n; };
        c.tok.resize((size_t) h.n); take(c.tok.data(), (size_t) h.n * 4);
        for (int i = 0; i < 4; ++i) {
            const size_t r = (size_t) Conv::rows(i, h.n);
            const char * p_row = p; p += r * D * 2;
            const char * p_rd = p; p += r * 4;
            const char * p_key = p; p += r * IDX_D * 2;
            const char * p_kd = p; p += r * 4;
            e_.pool().run([&](int t) {
                const Range q = split((int) r, TPN, local_of(t));
                memcpy(c.row[node_of(t)][i] + (size_t) q.b * D, p_row + (size_t) q.b * D * 2, (size_t) (q.e - q.b) * D * 2);
                const Range kr = split((int) r, N_THREAD, slot_of(t));
                memcpy(c.key[i] + (size_t) kr.b * IDX_D, p_key + (size_t) kr.b * IDX_D * 2, (size_t) (kr.e - kr.b) * IDX_D * 2);
                memcpy(c.key_d[i] + kr.b, p_kd + (size_t) kr.b * 4, (size_t) (kr.e - kr.b) * 4);
            });
            for (int k = 0; k < N_NODE; ++k) memcpy(c.row_d[k][i], p_rd, r * 4);
        }
        int prev_n = 0;
        for (int k = 0; k < h.snaps; ++k) {
            SnapHead q; if ((size_t) (m + len - p) < sizeof q) return false;
            take(&q, sizeof q);
            if (q.n <= prev_n || q.n > h.n || q.enc < 0 || q.enc > q.n || q.dec < 0 || q.dec > q.n || q.dr < 0 || q.dr > q.n) return false;
            uint64_t want_d = 0;
            for (int l = 0; l < N_ALL; ++l) {
                const int lo = l < DEC_FIRST ? q.enc : l < N_LAYER ? q.dec : q.dr, w = l < N_LAYER ? WIN - 1 : DR_CTX;
                want_d += (uint64_t) std::max(0, q.n - std::max({0, lo, q.n - w}));
            }
            if (q.d != want_d || q.rows != q.d * D || q.pend != 6 * D || (size_t) (m + len - p) < q.rows * 2 + q.d * 4 + q.pend * 4) return false;
            prev_n = q.n;
            Snap s; s.n = q.n; s.enc_lo = q.enc; s.dec_lo = q.dec; s.dr_lo = q.dr;
            s.rows.resize(q.rows); take(s.rows.data(), q.rows * 2); s.d.resize(q.d); take(s.d.data(), q.d * 4); s.pend.resize(q.pend); take(s.pend.data(), q.pend * 4);
            snaps.push_back(std::move(s));
        }
        return p == m + len && snaps.back().n == h.n;
    }

    void scan_disk() {
        mkdir(o_.prefix_dir.c_str(), 0755);
        DIR * d = opendir(o_.prefix_dir.c_str()); if (!d) return;
        std::vector<std::pair<int64_t, std::string>> files; // by age: the first ones go first
        while (const dirent * x = readdir(d)) {
            const std::string n = x->d_name, path = o_.prefix_dir + "/" + n; struct stat sb;
            if (n.ends_with(".rxp.tmp")) unlink(path.c_str()); // a write that did not end
            else if (n.ends_with(".rxp") && stat(path.c_str(), &sb) == 0) files.emplace_back(sb.st_mtime, path);
        }
        closedir(d); std::sort(files.begin(), files.end());
        for (const auto & [age, path] : files) {
            FILE * f = fopen(path.c_str(), "rb"); if (!f) continue;
            FileHead h; DiskEntry e{path, {}};
            if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, MAGIC, 8) && h.model == model_id() && h.n > 0 && h.n < n_ctx()) { e.tok.resize((size_t) h.n); if (fread(e.tok.data(), 4, e.tok.size(), f) == e.tok.size()) disk_.push_back(std::move(e)); }
            fclose(f);
        }
    }
    // a saved system prompt that covers more of p than `from`: onto the shelf
    bool load_disk(const std::vector<int32_t> & p, int from) {
        auto b = disk_.end();
        for (auto d = disk_.begin(); d != disk_.end(); ++d) if (d->tok.size() < p.size() && (int) d->tok.size() > from + 16 && (b == disk_.end() || d->tok.size() > b->tok.size()) && std::equal(d->tok.begin(), d->tok.end(), p.begin())) b = d;
        if (b == disk_.end()) return false;
        auto s = std::make_unique<Shelf>(); s->conv = std::make_unique<Conv>(n_ctx());
        if (!read_file(b->path, *s->conv, s->snaps)) { unlink(b->path.c_str()); disk_.erase(b); return false; } // damaged: it is made again
        utimes(b->path.c_str(), nullptr); std::rotate(b, b + 1, disk_.end());
        s->prefix = true; s->used = clock_;
        shelf_.push_back(std::move(s));
        return true;
    }
    void remember_prefix() { // the engine stands at the end of a system prompt: a copy for later chats, in memory and on disk
        const auto & t = e_.conv().tok;
        for (auto & q : shelf_) if (q->prefix && q->conv->tok == t) return;
        auto s = std::make_unique<Shelf>(); s->conv = e_.fork(e_.conv(), e_.n()); s->snaps.push_back(s_->cur->snaps.back()); s->prefix = true; s->used = clock_;
        if (!o_.prefix_dir.empty()) {
            uint64_t h = 1; for (int32_t x : t) h = noise_mix(h + (uint64_t) (uint32_t) x);
            char b[96]; snprintf(b, sizeof b, "/%016llx-%016llx-%zu.rxp", (unsigned long long) model_id(), (unsigned long long) h, t.size());
            const std::string path = o_.prefix_dir + b;
            const bool have_disk = std::any_of(disk_.begin(), disk_.end(), [&](const DiskEntry & d) { return d.path == path || d.tok == t; });
            if (!have_disk) {
                try { write_file(path, *s->conv, {&s->snaps.back()}); disk_.push_back({path, t}); } catch (const std::exception & x) { fprintf(stderr, "prefix not saved: %s\n", x.what()); }
                while (disk_.size() > 16) { unlink(disk_.front().path.c_str()); disk_.erase(disk_.begin()); }
            }
        }
        shelf_.push_back(std::move(s));
        trim();
    }
};

} // namespace

std::unique_ptr<Session> make_session(const SessionOpts & o, Engine & e, const Tokenizer & t, Reader * r) { return std::make_unique<Live>(o, e, t, r); }

} // namespace rx
