#pragma once
// What the session needs of the fast prompt path, and how a session is made.
#include "engine.h"
#include "session.h"
#include "tokenizer.h"
#include <functional>
#include <memory>
#include <string>

namespace rx {

struct Reader {
    virtual ~Reader() = default;
    virtual void pictures(const std::vector<PictureAt> *) {} // of the prompt that is read from now on
    virtual int  least() const = 0;                      // fewer tokens than this are quicker in decode steps
    // appends n tokens to the engine's conversation; progress(tokens done) at each batch's end: false stops there. alive():
    // false stops at once, and if broken() says so the engine has to be restored from a snapshot
    virtual bool read(const int32_t * tok, int n, const std::function<bool(int)> & progress, const std::function<bool()> & alive) = 0;
    virtual bool broken() const { return false; }
    // asked between batches when enough of the prompt is left: true ends the read there, paused() says so, and the rest can be read later
    std::function<bool()> pause;
    virtual bool paused() const { return false; }
    virtual const float * logits() const = 0;            // of the last token
    // short prompts of several chats at once: at most many_each() tokens of one, many_all() together, no pictures. False (nobody is alive) or an exception: nothing was read
    virtual int  many_each() const { return 0; }
    virtual int  many_all() const { return 0; }
    virtual bool read_many(Reading *, int, const std::function<bool()> &) { return false; }
};

struct SessionOpts {
    size_t cache_bytes = (size_t) 64 << 30;              // conversations kept in memory
    std::string prefix_dir;                              // system prompts on disk; empty: none
    int  prefix_min = 512;                               // tokens a system prompt needs to be worth a copy
    bool drafts = true;
    float stop[DR_BLOCK] = {0.56f, 0.52f, 0.48f, 0.48f, 0.48f, 0.62f}; // a draft ends where the product of its confidences falls under this
    uint64_t model_tag = 0;                              // tells the model's variants apart in saved files
};
std::unique_ptr<Session> make_session(const SessionOpts & o, Engine & e, const Tokenizer & t, Reader * r);

} // namespace rx
