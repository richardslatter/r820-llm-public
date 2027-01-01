#pragma once
// A function on a stack of its own. One thread runs several in turns: each goes on until it yields.
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <stdexcept>
#include <sys/mman.h>
#include <ucontext.h>
#ifdef __SANITIZE_ADDRESS__
#include <sanitizer/common_interface_defs.h>
#endif

namespace rx {

class Fiber {
public:
    explicit Fiber(std::function<void()> f) : f_(std::move(f)) { // f must not throw, nor yield inside a catch block
        stack_ = mmap(nullptr, SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_STACK, -1, 0);
        if (stack_ == MAP_FAILED) throw std::runtime_error("no memory for a stack");
        mprotect(stack_, 4096, PROT_NONE);
        getcontext(&in_); in_.uc_stack.ss_sp = stack_; in_.uc_stack.ss_size = SIZE; in_.uc_link = nullptr;
        const uintptr_t p = (uintptr_t) this;
        makecontext(&in_, (void (*)()) entry, 2, (unsigned) (p >> 32), (unsigned) p);
    }
    ~Fiber() { munmap(stack_, SIZE); }
    Fiber(const Fiber &) = delete;
#ifdef __SANITIZE_ADDRESS__ // the checker has to know which stack is in use
    void resume() { void * f; __sanitizer_start_switch_fiber(&f, stack_, SIZE); swapcontext(&out_, &in_); __sanitizer_finish_switch_fiber(f, nullptr, nullptr); }
    void yield() { void * f; __sanitizer_start_switch_fiber(done_ ? nullptr : &f, from_, from_n_); swapcontext(&in_, &out_); __sanitizer_finish_switch_fiber(f, &from_, &from_n_); }
    void arrive() { __sanitizer_finish_switch_fiber(nullptr, &from_, &from_n_); }
    const void * from_ = nullptr; size_t from_n_ = 0;
#else
    void resume() { swapcontext(&out_, &in_); }
    void yield() { swapcontext(&in_, &out_); }
    void arrive() {}
#endif
    bool done() const { return done_; }
private:
    static constexpr size_t SIZE = 16u << 20;
    static void entry(unsigned hi, unsigned lo) {
        Fiber & x = *(Fiber *) ((uintptr_t) hi << 32 | lo);
        x.arrive();
        _mm_setcsr(_mm_getcsr() | 0x8040); // as the engine's threads: this thread is one of them
        x.f_(); x.done_ = true;
        x.yield(); // for good
    }
    std::function<void()> f_; ucontext_t in_{}, out_{}; void * stack_; bool done_ = false;
};

} // namespace rx
