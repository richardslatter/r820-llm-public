#pragma once
// Choosing tokens from several rows of logits on all threads, and drafts taken from the text itself.
#include "config.h"
#include "noise.h"
#include "numa.h"
#include <cstdint>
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
    void sync(const std::vector<int32_t> & t);      // follow the conversation (cheap when it only grew)
    void clear() { t_.clear(); prev_.clear(); head_.clear(); } // before another conversation
    // tokens that followed the last copy of at least `least` tokens before the end; up to `most`, 0 if none
    int  find(int32_t next, int least, int most, int32_t * out); // next: the token after the synced ones
private:
    static constexpr int BITS = 18, CHAIN = 64;
    std::vector<int32_t> t_, head_, prev_;
    static uint32_t hash(const int32_t * p) { return (uint32_t) (((uint64_t) (uint32_t) p[0] * 0x9e3779b1u ^ (uint64_t) (uint32_t) p[1] * 0x85ebca77u ^ (uint64_t) (uint32_t) p[2] * 0xc2b2ae3du ^ (uint64_t) (uint32_t) p[3] * 0x27d4eb2fu) * 0x9e3779b97f4a7c15ull >> (64 - BITS)); }
    void add(int i);
    void push(int32_t x);
};

} // namespace rx
