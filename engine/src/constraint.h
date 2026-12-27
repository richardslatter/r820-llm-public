#pragma once
// What the sampler asks of a grammar: the set of tokens allowed next.
#include <cstdint>
#include <memory>

namespace rx {

struct Constraint {
    virtual ~Constraint() = default;
    // false while a lazy constraint waits for its trigger: every token is allowed and no mask is needed
    virtual bool active() const = 0;
    // may `tok` come next? Cheap: used to check single samples
    virtual bool allows(int32_t tok) = 0;
    // logits[t] = -inf for every token that may not come next
    virtual void mask(float * logits, int n) = 0;
    // the token was generated (also called while inactive, so that a trigger is seen)
    virtual void accept(int32_t tok) = 0;
    virtual std::unique_ptr<Constraint> clone() const = 0;
};

} // namespace rx
