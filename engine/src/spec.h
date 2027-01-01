#pragma once
// Choosing tokens from several rows of logits on all threads, and drafts taken from the text itself.
#include "config.h"
#include "noise.h"
#include "numa.h"
#include <cstdint>
#include <functional>
#include <vector>

namespace rx {

// argmax(logits / T + noise) of n rows (temp 0: argmax), row i with key(seed, pos0 + i)
void choose(Pool & pool, const float * const * rows, int n, float temp, uint64_t seed, uint64_t pos0, int32_t * out);

// Block verification (arXiv 2403.10444) of L drafted tokens: p[0..L] the target's rows, q[0..L-1] what the draft drew from.
// Writes the accepted tokens and one more to out, returns their number. The output is an exact sample of the target.
int verify_block(Pool & pool, const float * const * p, const float * const * q, const int32_t * draft, int L, float temp, uint64_t key, int32_t * out);

// Finds the longest earlier copy of the text's end: 4-gram hash chains.
class Suffix {
public:
    int  sync(const std::vector<int32_t> & t);      // follow the conversation (cheap when it only grew); how many of its tokens were known
    void clear() { t_.clear(); prev_.clear(); head_.clear(); } // before another conversation
    // the tokens that followed the longest earlier copy of the text's end, as far as the other copies go on the same way: up to 7 from
    // 20 equal tokens on, up to `most` from 40 on, 0 if fewer than 5
    int  find(int32_t next, int most, int32_t * out); // next: the token after the synced ones
private:
    static constexpr int BITS = 18, CHAIN = 64;
    std::vector<int32_t> t_, head_, prev_;
    static uint32_t hash(const int32_t * p) { return (uint32_t) (((uint64_t) (uint32_t) p[0] * 0x9e3779b1u ^ (uint64_t) (uint32_t) p[1] * 0x85ebca77u ^ (uint64_t) (uint32_t) p[2] * 0xc2b2ae3du ^ (uint64_t) (uint32_t) p[3] * 0x27d4eb2fu) * 0x9e3779b97f4a7c15ull >> (64 - BITS)); }
    void add(int i);
    void push(int32_t x);
};

// The fixed text around the values of tool calls: what stood between two values in earlier calls of the chat comes again.
// A frame is a chain of tags, each < or </, the mark ｜DSML｜, up to a token with >; what follows is a value or plain text.
class Frames {
public:
    void setup(int32_t mark, std::function<bool(int32_t)> opens, std::function<bool(int32_t)> closes) { mark_ = mark; opens_ = std::move(opens); closes_ = std::move(closes); }
    void clear() { v_.clear(); n_ = 0; }
    void sync(const std::vector<int32_t> & t, int known);      // as Suffix::sync; known: its result
    // the rest of the frame in which t and the m tokens of `more` stand, as far as the last frames in the same place agree; at most `most`
    int  next(const std::vector<int32_t> & t, const int32_t * more, int m, int most, int32_t * out) const;
private:
    struct Frame { int b, e; uint64_t before, hash; };         // its tokens in the conversation; the frame before it
    std::vector<Frame> v_; int n_ = 0;                          // looked through up to there
    int32_t mark_ = -1; std::function<bool(int32_t)> opens_, closes_;
    template <class T> int end(const T & t, int b, int n) const;
};

} // namespace rx
