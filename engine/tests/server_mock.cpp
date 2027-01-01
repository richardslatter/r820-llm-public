// The server on a session without a model. What it "generates" is told by the prompt itself: <<MOCK {...}>> with
//   reply, delay (ms a step), draft (tokens a step), read_ms (per 2048 prompt tokens), eos (false: goes on to the limit), throw, throw_at (step),
//   keep_eos (the end token is not handed over), next (true: the script is for the next request)
//   server_mock vocab.gguf [port] [n_ctx] [api_key] [slot dir] [keepalive s]
#include "../src/fiber.h"
#include "../src/json.h"
#include "../src/server.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <thread>

using namespace rx;

struct MockSession : Session {
    const Tokenizer & tok; const int ctx; std::vector<int32_t> held; Json next; const std::thread::id owner = std::this_thread::get_id(); int calls = 0;
    struct Job { std::unique_ptr<Fiber> fiber; std::vector<int32_t> held; bool inside = false; }; std::vector<std::unique_ptr<Job>> jobs; Job * job = nullptr;
    MockSession(const Tokenizer & t, int c) : tok(t), ctx(c) {}
    static void need(bool ok, const char * what) { if (!ok) { fprintf(stderr, "MOCK: %s\n", what); abort(); } }
    void mine() const { need(std::this_thread::get_id() == owner, "called from another thread"); }
    void nap(double ms) { // the others go on meanwhile
        if (ms > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(ms));
        if (Job * j = job) { j->held.swap(held); j->fiber->yield(); }
    }
    void start(std::function<void()> f) override { mine(); jobs.push_back(std::make_unique<Job>()); jobs.back()->fiber = std::make_unique<Fiber>(std::move(f)); jobs.back()->held = held; }
    int  running() const override { return (int) jobs.size(); }
    void aside(const std::function<void()> & f) override { f(); }
    void pump() override {
        mine(); std::vector<int32_t> first;
        for (size_t i = 0; i < jobs.size(); ++i) { job = jobs[i].get(); std::vector<int32_t> keep; keep.swap(held); held.swap(job->held); const bool last = jobs.size() == 1; job->fiber->resume(); if (job->fiber->done() && last) keep = held; held.swap(keep); job = nullptr; }
        std::erase_if(jobs, [](auto & j) { return j->fiber->done(); });
    }

    Stop generate(GenRequest & r, GenStats & st, const std::function<bool(int, int, int)> & on_prompt, const std::function<bool(const TokenOut *, int)> & on_tokens) override {
        mine(); bool none = false; bool & inside = job ? job->inside : none; need(!inside, "called while it runs"); inside = true;
        struct Out { bool & b; ~Out() { b = false; } } out{inside};
        ++calls;
        need(!r.prompt.empty() && (int) r.prompt.size() < ctx, "a prompt of the wrong length came through");
        const std::string text = tok.decode(r.prompt, true);
        Json m = std::exchange(next, Json());
        if (const size_t a = text.rfind("<<MOCK "); m.is_null() && a != std::string::npos) m = Json::parse(std::string_view(text).substr(a + 7, text.find(">>", a) - a - 7));
        if (m.get("next", false)) { next = m; next["next"] = false; m = Json(); m["reply"] = "ok"; }
        const auto toks = tok.encode(m.get("reply", "Hello there, friend!"), true);
        const bool eos = m.get("eos", true); const int draft = m.get("draft", 1), throw_at = m.get("throw_at", 0);
        const double delay = m.get("delay", 0.0), read_ms = m.get("read_ms", 0.0);
        if (m.has("throw") && !throw_at) throw std::runtime_error(m.at("throw").as_str());
        st.seed = r.sampling.seed;

        size_t same = 0;
        if (r.cache_prompt) while (same < held.size() && same + 1 < r.prompt.size() && held[same] == r.prompt[same]) ++same;
        st.cached_n = (int) same;
        held.assign(r.prompt.begin(), r.prompt.begin() + (long) same);
        const int total = (int) (r.prompt.size() - same);
        for (int done = 0; done < total;) {
            const int n = std::min(2048, total - done); const auto from = r.prompt.begin() + (long) same + done;
            nap(read_ms); done += n;
            st.prompt_n = done; st.prompt_ms += std::max(read_ms, 0.5);
            held.insert(held.end(), from, from + n);
            if (!on_prompt(done, total, (int) same)) return Stop::Cancelled;
        }
        std::vector<float> logits;
        const int limit = r.max_tokens < 0 ? ctx : r.max_tokens;
        for (int step = 1;; ++step) {
            if (throw_at == step) throw std::runtime_error(m.at("throw").as_str());
            nap(delay); st.predicted_ms += std::max(delay, 0.01);
            std::vector<TokenOut> v; bool end = false;
            for (int i = 0; i < draft && !end && st.predicted_n + (int) v.size() < limit; ++i) {
                const size_t k = (size_t) st.predicted_n + v.size();
                int32_t t = k < toks.size() || !eos ? toks[k % toks.size()] : tok.eos();
                if (r.constraint) {
                    if (r.constraint->active() && !r.constraint->allows(t)) {
                        logits.assign((size_t) tok.size(), 0.0f); r.constraint->mask(logits.data(), tok.size());
                        t = 0; while (t < tok.size() && logits[(size_t) t] < 0) ++t;
                    }
                    r.constraint->accept(t);
                }
                end = tok.is_eog(t);
                if (end && m.get("keep_eos", false)) { ++st.predicted_n; break; }
                TokenOut o{}; o.tok = t;
                if (r.sampling.n_probs > 0) {
                    const bool post = r.sampling.post_sampling_probs;
                    o.logprob = post ? 0.75f : -0.25f;
                    for (int j = 0; j < r.sampling.n_probs; ++j) o.top.emplace_back(j ? 1000 + j : t, !j ? o.logprob : post ? 0.1f : -3.0f - (float) j);
                }
                v.push_back(o);
            }
            st.predicted_n += (int) v.size(); st.held = (int) (held.size() + v.size());
            if (draft > 1) { st.draft_n += draft - 1; st.draft_accepted += std::max(0, (int) v.size() - 1); }
            for (auto & o : v) held.push_back(o.tok);
            if (!v.empty() && !on_tokens(v.data(), (int) v.size())) return Stop::Caller;
            if (end) return Stop::Eos;
            if (st.predicted_n >= limit) return Stop::Length;
            if ((int) held.size() >= ctx) return Stop::Context;
        }
    }
    int n_ctx() const override { return ctx; }
    int n_past() const override { mine(); return (int) held.size(); }
    std::vector<int32_t> tokens() const override { mine(); return held; }
    void clear() override { mine(); held.clear(); }
    int save(const std::string & p) override {
        mine();
        std::ofstream f(p, std::ios::binary); f.write((const char *) held.data(), (std::streamsize) (held.size() * 4));
        if (!f) throw std::runtime_error("cannot write " + p);
        return (int) held.size();
    }
    int restore(const std::string & p) override {
        mine();
        std::ifstream f(p, std::ios::binary);
        if (!f) throw std::runtime_error("cannot read " + p);
        held.clear();
        for (int32_t t; f.read((char *) &t, 4);) held.push_back(t);
        return (int) held.size();
    }
};

int main(int argc, char ** argv) {
    const auto arg = [&](int i, const char * d) { return std::string(argc > i ? argv[i] : d); };
    const auto tok = Tokenizer::load(arg(1, "ref/vocab.gguf"));
    MockSession s(*tok, std::stoi(arg(3, "1048576")));
    ServerConfig c;
    c.port = std::stoi(arg(2, "0")); c.api_key = arg(4, ""); c.slot_save_path = arg(5, ""); c.keepalive_s = std::stoi(arg(6, "15"));
    c.vision = getenv("VISION") != nullptr; c.chats = getenv("CHATS") ? atoi(getenv("CHATS")) : 1; c.origins = getenv("ORIGINS") ? getenv("ORIGINS") : "*"; c.model_path = "/models/test.gguf"; c.chat_template = "{# template #}"; c.build = "test"; c.n_params = 748494643824; c.model_size = 499270358480;
    c.on_listen = [](int port) { fprintf(stderr, "PORT %d\n", port); };
    const int code = run_server(c, s, *tok);
    fprintf(stderr, "MOCK: %d generations, exit %d\n", s.calls, code);
    return code;
}
