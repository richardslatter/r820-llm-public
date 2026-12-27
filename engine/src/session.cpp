#include "session.h"
#include "engine.h"
#include "reader.h"
#include "sampler.h"
#include "spec.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <random>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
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

struct FileHead { char magic[8]; uint64_t model; int32_t n, snaps; }; // then the tokens, the rows, the snapshots
struct SnapHead { int32_t n, enc, dec, dr; uint64_t rows, d, pend; };
constexpr char MAGIC[9] = "RXCONV02";

size_t common(const std::vector<int32_t> & a, const std::vector<int32_t> & b) { size_t k = 0; const size_t m = std::min(a.size(), b.size()); while (k < m && a[k] == b[k]) ++k; return k; }

class Live : public Session {
public:
    Live(const SessionOpts & o, Engine & e, const Tokenizer & t, Reader * r) : o_(o), e_(e), tok_(t), rd_(r) {
        cur_ = std::make_unique<Shelf>(); cur_->snaps.push_back(Snap{});
        user_ = tok_.find("<｜User｜>");
        if (!o_.prefix_dir.empty()) scan_disk();
    }

    int n_ctx() const override { return e_.conv().n_ctx; }
    int n_past() const override { return e_.n(); }
    std::vector<int32_t> tokens() const override { auto t = e_.conv().tok; for (int32_t & x : t) if (x < 0) x = IMAGE_TOKEN; return t; }
    void clear() override { fresh(); }

    Stop generate(GenRequest & r, GenStats & st, const std::function<bool(int, int, int)> & on_prompt, const std::function<bool(const TokenOut *, int)> & on_tokens) override {
        const double t0 = now_ms();
        std::random_device rnd;
        st.seed = r.sampling.seed >= 0 ? r.sampling.seed : (int64_t) (rnd() & 0x7fffffff);
        const std::vector<int32_t> & p = r.prompt;
        const int P = (int) p.size();
        if (P < 1) throw std::runtime_error("the prompt is empty");
        if (P >= n_ctx()) throw std::runtime_error("the prompt is longer than the context");
        alive_ = r.alive; if (rd_) rd_->pictures(&r.pictures);
        st.cached_n = place(p, r.cache_prompt);
        st.prompt_n = P - st.cached_n;
        cur_->turn = P;
        if (!read(p, st.cached_n, r.cache_prompt, [&](int done) { st.prompt_ms = now_ms() - t0; return on_prompt(done - st.cached_n, P - st.cached_n, st.cached_n); })) { keep_end(); return Stop::Cancelled; }
        const double t1 = now_ms();
        st.prompt_ms = t1 - t0;
        const Stop s = write(r, st, t1, on_tokens);
        keep_end();
        st.predicted_ms = now_ms() - t1;
        return s;
    }

    int save(const std::string & path) override {
        std::vector<const Snap *> s; for (auto & x : cur_->snaps) if (x.n > 0 && x.n <= e_.n()) s.push_back(&x);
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
    std::unique_ptr<Shelf> cur_;                 // the engine's conversation
    std::vector<std::unique_ptr<Shelf>> shelf_;
    uint64_t clock_ = 0;
    int32_t user_ = -1;
    Suffix sfx_;
    const float * last_ = nullptr;               // logits of the prompt's last token
    std::function<bool()> alive_;                // the request's
    struct DiskEntry { std::string path; std::vector<int32_t> tok; };
    std::vector<DiskEntry> disk_;

    // ---- which conversation the prompt continues ----

    // The last snapshot at or before lcp. One taken inside a prompt has no windows for the decoder layers: it serves only when
    // enough of the prompt of P tokens follows for them (P = 0: any).
    static const Snap * best_snap(const Shelf & s, int lcp, int P = 0) {
        const Snap * b = nullptr;
        for (auto & x : s.snaps) if (x.n <= lcp && (!b || x.n > b->n) && (P == 0 || x.dec_lo <= std::max(0, x.n - (WIN - 1)) || P - x.n >= REPLAY)) b = &x;
        return b;
    }

    // Puts the engine at the longest usable start of p and returns its length (< p.size(): one token at least is read again).
    int place(const std::vector<int32_t> & p, bool reuse) {
        const int most = (int) p.size() - 1;
        ++clock_;
        if (!reuse) { if (e_.n() > 0) fresh(); return 0; }
        const int here = std::min(most, (int) common(p, e_.conv().tok));
        // the current one: at its end, or cut back while the windows are still held, or from a snapshot
        int from = 0; const Shelf * src = cur_.get(); bool cut = false;
        const bool whole = here == e_.n() && (can_cut(here) || here == 0 || most + 1 - here >= REPLAY);
        if (whole) from = here;
        else if (can_cut(here)) from = here, cut = true;
        else if (const Snap * s = best_snap(*cur_, here, most + 1)) from = s->n;
        for (auto & q : shelf_) {
            const int l = std::min(most, (int) common(p, q->conv->tok));
            const Snap * s = best_snap(*q, l, most + 1);
            if (s && s->n > from + 16) from = s->n, src = q.get(), cut = false;
        }
        if (load_disk(p, from)) { src = shelf_.back().get(); cut = false; from = src->snaps.back().n; }
        if (src == cur_.get() && whole) { cur_->used = clock_; return from; }
        if (from == 0) { fresh(); return 0; }
        // a branch before the last answer: that chat may come back, go on in a copy. Inside the answer (its thinking is
        // not sent back, or it is written again): the rest is dropped
        const bool split = src->prefix || from + 8 < src->turn;
        if (src == cur_.get()) {
            if (split) {
                auto c = e_.fork(e_.conv(), from);
                Snap s = cut ? snap_at(from) : *best_snap(*cur_, from);
                auto n = std::make_unique<Shelf>(); n->snaps.push_back(s);
                switch_to(std::move(n), std::move(c));
            } else if (cut) { e_.truncate(from); drop_snaps(from); if (cur_->snaps.empty()) cur_->snaps.push_back(snap_at(from)); }
            else { const Snap s = *best_snap(*cur_, from); e_.restore(s); drop_snaps(from); }
        } else {
            const Snap s = *best_snap(*src, from);
            if (split) {
                auto c = e_.fork(*src->conv, from); const_cast<Shelf *>(src)->used = clock_;
                auto n = std::make_unique<Shelf>(); n->snaps.push_back(s);
                switch_to(std::move(n), std::move(c));
            } else {
                const auto it = std::find_if(shelf_.begin(), shelf_.end(), [&](auto & q) { return q.get() == src; });
                auto n = std::move(*it); shelf_.erase(it);
                auto c = std::move(n->conv); switch_to(std::move(n), std::move(c), from);
            }
        }
        cur_->used = clock_;
        return e_.n();
    }

    bool can_cut(int n) const { return n > 0 && e_.can_truncate(n); }
    Snap snap_at(int n) { Snap s; e_.snapshot_at(n, s); return s; }
    void drop_snaps(int n) { std::erase_if(cur_->snaps, [&](const Snap & s) { return s.n > n; }); }
    void fresh() { auto n = std::make_unique<Shelf>(); n->snaps.push_back(Snap{}); switch_to(std::move(n), std::make_unique<Conv>(n_ctx())); }

    // the engine takes conversation c at its snapshot of position `at` (-1: the last one); the one it had goes on the shelf
    void switch_to(std::unique_ptr<Shelf> n, std::unique_ptr<Conv> c, int at = -1) {
        if (!c) c = std::make_unique<Conv>(n_ctx());
        if (n->snaps.empty()) n->snaps.push_back(Snap{});
        const Snap * s = at >= 0 ? best_snap(*n, at) : &n->snaps.back();
        const Snap copy = *s;
        auto old = e_.restore(copy, std::move(c));
        if (old && old->tok.size() >= 64) { cur_->conv = std::move(old); cur_->used = clock_; shelf_.push_back(std::move(cur_)); }
        cur_ = std::move(n); drop_snaps(copy.n);
        sfx_.clear();
        trim();
    }

    void trim() { // the least recently used ones go, system prompts last
        for (;;) {
            size_t sum = e_.conv().bytes(); for (auto & q : shelf_) { sum += q->conv->bytes(); for (auto & s : q->snaps) sum += s.rows.size() * 2; }
            if (sum <= o_.cache_bytes || shelf_.empty()) return;
            size_t v = 0; for (size_t i = 1; i < shelf_.size(); ++i) if (std::pair(shelf_[i]->prefix, shelf_[i]->used) < std::pair(shelf_[v]->prefix, shelf_[v]->used)) v = i;
            shelf_.erase(shelf_.begin() + (long) v);
        }
    }

    void keep_snap() { // of the current end; the oldest inner ones thin out
        auto & v = cur_->snaps;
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
            const auto back = [&] { if (rd_->broken()) { const Snap s = cur_->snaps.back(); e_.restore(s); } };
            bool ok = false;
            try { ok = rd_->read(t, n, [&](int done) {
                if (done < n) { e_.draft_reset(e_.n()); keep_snap(); } // no features inside a prompt: the decoder layers have not run
                return progress(base + done);
            }, alive_); } catch (...) { back(); throw; }
            if (!ok) { back(); return false; }
            last_ = rd_->logits();
            return ok;
        }
        for (int i = 0; i < n; ) {
            const int B = std::min(MAX_STEP, n - i);
            e_.decode(t + i, B); i += B; last_ = e_.logits(B - 1);
            if (!progress(e_.n())) return false;
        }
        return true;
    }

    bool read(const std::vector<int32_t> & p, int from, bool cache_prompt, const std::function<bool(int)> & progress) {
        // a new system prompt is read on its own, so that other chats can start from its end
        int at = from; const int P = (int) p.size();
        const int s = (int) (std::find(p.begin(), p.end(), user_) - p.begin());
        if (cache_prompt && s >= o_.prefix_min && s < P && from < s) {
            if (!read_part(p.data() + at, s - at, progress)) return false;
            at = s; keep_snap();
            remember_prefix();
        }
        if (!read_part(p.data() + at, P - at, progress)) return false;
        if (can_cut(P - 1)) { e_.draft_sync(); drop_snaps(P - 2); cur_->snaps.push_back(snap_at(P - 1)); } // the next turn, or this one again, differs from the last token (<think>) on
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
            if (c && c->active() && !c->allows(o.tok)) { scratch.assign(row, row + N_VOCAB); c->mask(scratch.data(), N_VOCAB); const float * x = scratch.data(); choose(e_.pool(), &x, 1, temp, seed, pos, &o.tok); }
            return o;
        };
        const auto took = [&](int32_t t) { if (c) c->accept(t); if (smp) smp->accept(t, true); ++pos; ++st.predicted_n; };

        const int most = r.max_tokens < 0 ? 1 << 30 : r.max_tokens;
        if (most == 0) return Stop::Length;
        TokenOut out[MAX_STEP];
        out[0] = pick(last_, 0, false); took(out[0].tok);
        st.predicted_ms = now_ms() - t1;
        if (!on_tokens(out, 1)) return Stop::Caller;
        if (tok_.is_eog(out[0].tok) && !s.ignore_eos) return Stop::Eos;
        int32_t last = out[0].tok;
        uint64_t round = 0;
        std::vector<float> under;                // the rows of a round, under the grammar
        for (;;) {
            if (st.predicted_n >= most) return Stop::Length;
            const int n = e_.n(), room = std::min({MAX_STEP - 1, most - st.predicted_n - 1, n_ctx() - n - 2});
            if (n + 1 >= n_ctx()) return Stop::Context;
            // a draft: the text's own continuation when it repeats itself, else the draft model's
            int32_t batch[MAX_STEP]; batch[0] = last; int L = 0, D = 0; // tokens drafted, the first D of them by the model
            if (o_.drafts && room > 0) {
                if (room >= 5) { sfx_.sync(e_.conv().tok); L = sfx_.find(last, 14, std::min(7, room), batch + 1); if (L < 5) L = 0; }
                if (L == 0 && e_.can_draft()) {
                    const Engine::Draft d = e_.draft(last, std::min(room, DR_BLOCK), temp, noise_key, seed, pos, o_.stop);
                    L = D = d.n; std::copy(d.tok, d.tok + L, batch + 1);
                }
            }
            e_.decode(batch, L + 1);
            st.draft_n += L; for (int i = 0; i < L; ++i) ++st.drafted_at[i];
            const float * rows[MAX_STEP]; for (int i = 0; i <= L; ++i) rows[i] = e_.logits(i);
            int m = 0; int32_t ids[MAX_STEP];     // tokens this round yields
            bool sure = false, masked = false;
            if (D > 0 && plain && temp > 0) {
                if (c) { // the target's rows under the grammar, along the draft
                    const auto g = c->clone();
                    for (int i = 0; i <= L; ++i) {
                        if (g->active()) {
                            masked = true; under.resize((size_t) MAX_STEP * N_VOCAB);
                            float * x = under.data() + (size_t) i * N_VOCAB; memcpy(x, rows[i], (size_t) N_VOCAB * 4); g->mask(x, N_VOCAB); rows[i] = x;
                        }
                        if (i < L) g->accept(batch[i + 1]);
                    }
                }
                const float * q[MAX_STEP]; for (int i = 0; i < D; ++i) q[i] = e_.draft_logits(i);
                m = verify_block(e_.pool(), rows, q, batch + 1, D, temp, noise_key(seed ^ 0x5bd1e995973ac19bull, pos), ids);
                sure = m > 0;
                seed = noise_mix(seed + ++round) | 1ull << 32; // the draft's noise is spent: positions drawn again get new noise
            }
            if (!sure) { m = L + 1; if (!smp) choose(e_.pool(), rows, L + 1, temp, seed, pos, ids); }
            int k = 0; bool eos = false;
            for (; k < m; ) {
                // a constraint that came up inside the round holds for the rest of it
                if (sure && (masked || !(c && c->active()))) out[k] = TokenOut{ids[k], 0, {}};
                else out[k] = pick(rows[k], ids[k], !smp && !sure);
                const int32_t x = out[k].tok;
                took(x); ++k;
                if (tok_.is_eog(x) && !s.ignore_eos) { eos = true; break; }
                if (k <= L && x != batch[k]) break;
                if (k > L) break;
            }
            st.draft_accepted += std::min(k - 1, L); for (int i = 0; i < std::min(k - 1, L); ++i) ++st.accepted_at[i];
            e_.truncate(n + k);                  // `last` and the accepted ones; the newest token is read next round
            last = out[k - 1].tok;
            st.predicted_ms = now_ms() - t1;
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
            e_.pool().run([&](int t) { const Range q = split((int) r, TPN, local_of(t)); memcpy(c.row[node_of(t)][i] + (size_t) q.b * D, p + (size_t) q.b * D * 2, (size_t) (q.e - q.b) * D * 2); });
            p += r * D * 2;
            for (int k = 0; k < N_NODE; ++k) memcpy(c.row_d[k][i], p, r * 4);
            p += r * 4; take(c.key[i], r * IDX_D * 2); take(c.key_d[i], r * 4);
        }
        for (int k = 0; k < h.snaps; ++k) {
            SnapHead q; if ((size_t) (m + len - p) < sizeof q) return false;
            take(&q, sizeof q);
            const size_t most = (size_t) N_ALL * DR_CTX;
            if (q.n < 1 || q.n > h.n || q.enc < 0 || q.enc > q.n || q.dec < 0 || q.dec > q.n || q.dr < 0 || q.dr > q.n || q.d > most || q.rows != q.d * D || q.pend != 6 * D || (size_t) (m + len - p) < q.rows * 2 + q.d * 4 + q.pend * 4) return false;
            Snap s; s.n = q.n; s.enc_lo = q.enc; s.dec_lo = q.dec; s.dr_lo = q.dr;
            s.rows.resize(q.rows); take(s.rows.data(), q.rows * 2); s.d.resize(q.d); take(s.d.data(), q.d * 4); s.pend.resize(q.pend); take(s.pend.data(), q.pend * 4);
            snaps.push_back(std::move(s));
        }
        return p == m + len && snaps.back().n == h.n;
    }

    void scan_disk() {
        mkdir(o_.prefix_dir.c_str(), 0755);
        DIR * d = opendir(o_.prefix_dir.c_str()); if (!d) return;
        while (const dirent * x = readdir(d)) {
            const std::string n = x->d_name; if (n.size() < 4 || n.substr(n.size() - 4) != ".rxp") continue;
            const std::string path = o_.prefix_dir + "/" + n;
            FILE * f = fopen(path.c_str(), "rb"); if (!f) continue;
            FileHead h; DiskEntry e{path, {}};
            if (fread(&h, sizeof h, 1, f) == 1 && !memcmp(h.magic, MAGIC, 8) && h.model == model_id() && h.n > 0 && h.n < n_ctx()) { e.tok.resize((size_t) h.n); if (fread(e.tok.data(), 4, e.tok.size(), f) == e.tok.size()) disk_.push_back(std::move(e)); }
            fclose(f);
        }
        closedir(d);
    }
    // a saved system prompt that covers more of p than `from`: onto the shelf
    bool load_disk(const std::vector<int32_t> & p, int from) {
        const DiskEntry * b = nullptr;
        for (auto & d : disk_) if (d.tok.size() < p.size() && (int) d.tok.size() > from + 16 && (!b || d.tok.size() > b->tok.size()) && std::equal(d.tok.begin(), d.tok.end(), p.begin())) b = &d;
        if (!b) return false;
        auto s = std::make_unique<Shelf>(); s->conv = std::make_unique<Conv>(n_ctx());
        if (!read_file(b->path, *s->conv, s->snaps)) return false;
        s->prefix = true; s->used = clock_;
        shelf_.push_back(std::move(s));
        return true;
    }
    void remember_prefix() { // the engine stands at the end of a system prompt: a copy for later chats, in memory and on disk
        const auto & t = e_.conv().tok;
        for (auto & q : shelf_) if (q->prefix && q->conv->tok == t) return;
        auto s = std::make_unique<Shelf>(); s->conv = e_.fork(e_.conv(), e_.n()); s->snaps.push_back(cur_->snaps.back()); s->prefix = true; s->used = clock_;
        if (!o_.prefix_dir.empty()) {
            uint64_t h = 1; for (int32_t x : t) h = noise_mix(h + (uint64_t) (uint32_t) x);
            char b[96]; snprintf(b, sizeof b, "/%016llx-%016llx-%zu.rxp", (unsigned long long) model_id(), (unsigned long long) h, t.size());
            const std::string path = o_.prefix_dir + b;
            const bool have_disk = std::any_of(disk_.begin(), disk_.end(), [&](const DiskEntry & d) { return d.path == path || d.tok == t; });
            if (!have_disk) {
                try { write_file(path, *s->conv, {&s->snaps.back()}); disk_.push_back({path, t}); } catch (const std::exception & x) { fprintf(stderr, "prefix not saved: %s\n", x.what()); }
                while (disk_.size() > 8) { unlink(disk_.front().path.c_str()); disk_.erase(disk_.begin()); }
            }
        }
        shelf_.push_back(std::move(s));
        trim();
    }
};

} // namespace

std::unique_ptr<Session> make_session(const SessionOpts & o, Engine & e, const Tokenizer & t, Reader * r) { return std::make_unique<Live>(o, e, t, r); }

} // namespace rx
