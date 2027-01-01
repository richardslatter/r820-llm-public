#pragma once
// Conversations: prompt reuse, generation with drafts. The server calls it from one thread.
#include "constraint.h"
#include "vision.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rx {

constexpr int N_CHATS = 4;               // that run side by side; the engine's lanes

struct Sampling {
    float temp = 1.0f, dynatemp_range = 0.0f, dynatemp_exp = 1.0f;
    int   top_k = 0;                     // <= 0: off
    float top_p = 1.0f, min_p = 0.0f, tfs_z = 1.0f, typical_p = 1.0f, top_n_sigma = 0.0f;
    float xtc_prob = 0.0f, xtc_threshold = 0.1f;
    int   repeat_last_n = 64;            // 0: off, -1: whole context
    float repeat_penalty = 1.0f, presence_penalty = 0.0f, frequency_penalty = 0.0f;
    float dry_multiplier = 0.0f, dry_base = 1.75f;
    int   dry_allowed_length = 2, dry_last_n = -1;
    std::vector<std::string> dry_breakers = {"\n", ":", "\"", "*"};
    int   mirostat = 0;
    float mirostat_tau = 5.0f, mirostat_eta = 0.1f;
    float adaptive_target = -1.0f, adaptive_decay = 0.9f;
    int64_t seed = -1;                   // -1: random; the one used is reported in GenStats
    int   n_probs = 0, min_keep = 0;
    bool  post_sampling_probs = false;
    bool  ignore_eos = false;
    std::vector<std::pair<int32_t, float>> logit_bias; // -inf bans a token
    std::vector<std::string> order;      // sampler order; empty: the default one

    // temperature (0: greedy) and seed only: the fast path, and drafts share the noise
    bool plain() const {
        return dynatemp_range == 0.0f && top_k <= 0 && top_p >= 1.0f && min_p <= 0.0f && tfs_z >= 1.0f && typical_p >= 1.0f && top_n_sigma <= 0.0f &&
               xtc_prob <= 0.0f && (repeat_last_n == 0 || (repeat_penalty == 1.0f && presence_penalty == 0.0f && frequency_penalty == 0.0f)) &&
               dry_multiplier == 0.0f && mirostat == 0 && adaptive_target < 0.0f && logit_bias.empty() && !ignore_eos;
    }
};

struct TokenOut {
    int32_t tok;
    float   logprob = 0.0f;              // set when n_probs > 0
    std::vector<std::pair<int32_t, float>> top; // n_probs entries, (token, logprob or probability)
};

struct GenRequest {
    std::vector<int32_t> prompt;
    std::vector<PictureAt> pictures;     // in order; their places in the prompt hold Picture::token
    int      max_tokens = -1;            // -1: to the end of the context
    Sampling sampling;
    std::unique_ptr<Constraint> constraint; // or nullptr
    bool     cache_prompt = true;
    int      fixed = 0;                  // tokens at the start that other chats are likely to start with too (0: unknown)
    std::function<bool()> alive;         // false: the client has left (asked often while the prompt is read)
};

struct GenStats {
    int    prompt_n = 0, cached_n = 0;   // tokens read, tokens reused
    int    held = 0;                     // tokens of the conversation
    int    predicted_n = 0, draft_n = 0, draft_accepted = 0;
    int    drafted_at[16] = {}, accepted_at[16] = {}; // by place in the draft
    double prompt_ms = 0, predicted_ms = 0;
    int64_t seed = 0;
};

enum class Stop { Eos, Length, Context, Caller, Cancelled };

class Session {
public:
    virtual ~Session() = default;
    // on_prompt(tokens read so far, tokens to read, tokens reused): false cancels.
    // on_tokens(new tokens): false stops (a stop string, a dropped client). Stats are current whenever a callback runs.
    // Throws std::runtime_error; the session stays usable. Inside a job of start() others run while it waits for its turn.
    virtual Stop generate(GenRequest & r, GenStats & st,
                          const std::function<bool(int, int, int)> & on_prompt,
                          const std::function<bool(const TokenOut *, int)> & on_tokens) = 0;
    // Jobs that run side by side, each with at most one generate() at a time. A job must not throw.
    virtual void start(std::function<void()> job) = 0;
    virtual int  running() const = 0;
    virtual void pump() = 0;             // one turn: a shared step, or a piece of a prompt
    virtual void aside(const std::function<void()> & f) = 0; // inside a job: f on a thread of its own, while the others go on
    std::function<bool()> waiting;       // is there a job that could start now? A long prompt then makes a break
    virtual int  n_ctx() const = 0;
    virtual int  n_past() const = 0;     // tokens held
    virtual std::vector<int32_t> tokens() const = 0;
    virtual void clear() = 0;            // forget the conversation (caches of others stay)
    // save / restore the conversation to a file (the slots API)
    virtual int  save(const std::string & path) = 0;    // tokens written
    virtual int  restore(const std::string & path) = 0; // tokens read
};

} // namespace rx
