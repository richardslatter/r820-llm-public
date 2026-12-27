#pragma once
// General sampler chain for requests that ask for more than temperature. The plain path lives in the session.
#include "session.h"
#include "tokenizer.h"

namespace rx {

class Sampler {
public:
    static std::unique_ptr<Sampler> make(const Tokenizer & tok, const Sampling & s, uint64_t seed, int n_ctx);
    virtual ~Sampler() = default;
    // logits are changed in place (bias, penalties, constraint). c: may be nullptr
    virtual TokenOut sample(float * logits, int n, Constraint * c) = 0;
    virtual void accept(int32_t tok, bool generated) = 0; // prompt tokens too, for the penalties
};

} // namespace rx
