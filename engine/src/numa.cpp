#include "numa.h"
#include <cerrno>
#include <climits>
#include <cstring>
#include <ctime>
#include <linux/futex.h>
#include <sched.h>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace rx {

int cpu_count() { static const int n = (int) sysconf(_SC_NPROCESSORS_CONF); return n; }

void pin_thread(int cpu) {
    if (cpu_count() < N_THREAD) return;
    cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpu, &s);
    sched_setaffinity(0, sizeof s, &s);
}

void unpin_thread() {
    cpu_set_t s; CPU_ZERO(&s);
    for (int i = 0; i < cpu_count(); ++i) CPU_SET(i, &s);
    sched_setaffinity(0, sizeof s, &s);
}

static size_t round_pages(size_t n) { return (n + 4095) & ~(size_t) 4095; }

void * node_alloc(size_t bytes, int node, bool huge) {
    bytes = round_pages(bytes ? bytes : 1);
    void * p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) throw std::runtime_error("out of memory: " + std::to_string(bytes) + " bytes");
    if (huge) madvise(p, bytes, MADV_HUGEPAGE);
    if (cpu_count() >= N_THREAD) {
        const unsigned long mask = node >= 0 ? 1ul << node : (1ul << N_NODE) - 1;
        const int mode = node >= 0 ? 2 /* MPOL_BIND */ : 3 /* MPOL_INTERLEAVE */;
        if (syscall(SYS_mbind, p, bytes, mode, &mask, 64ul, 0u) != 0) throw std::runtime_error(std::string("mbind: ") + strerror(errno));
    }
    return p;
}

void node_free(void * p, size_t bytes) { if (p) munmap(p, round_pages(bytes ? bytes : 1)); }

int page_node(const void * p) {
    void * pg = (void *) ((uintptr_t) p & ~(uintptr_t) 4095);
    int st = -1;
    if (syscall(SYS_move_pages, 0, 1ul, &pg, nullptr, &st, 0) != 0) return -1;
    return st;
}

void place_pages(const void * p, size_t bytes, int node) {
    if (cpu_count() < N_THREAD || node < 0 || node >= N_NODE) return;
    const uintptr_t a = ((uintptr_t) p + 4095) & ~(uintptr_t) 4095;
    const uintptr_t z = ((uintptr_t) p + bytes) & ~(uintptr_t) 4095;
    if (z <= a) return;
    const size_t np = (z - a) >> 12;
    void * samp[5]; int st[5];
    size_t ns = 0;
    for (size_t i = 0; i < 4 && i < np; ++i) samp[ns++] = (void *) (a + i * 4096); // 4 consecutive pages catch mpol=interleave:0-3
    if (np > 4) samp[ns++] = (void *) (a + (np - 1) * 4096);
    for (size_t i = 0; i < ns; ++i) (void) *(const volatile char *) samp[i];
    if (syscall(SYS_move_pages, 0, ns, samp, nullptr, st, 0) == 0) {
        bool ok = true;
        for (size_t i = 0; i < ns; ++i) if (st[i] != node) { ok = false; break; }
        if (ok) return;
    }
    constexpr size_t CH = 512;
    void * pts[CH]; int dst[CH], res[CH];
    for (size_t i = 0; i < CH; ++i) dst[i] = node;
    for (size_t off = 0; off < np; off += CH) {
        const size_t k = np - off < CH ? np - off : CH;
        for (size_t i = 0; i < k; ++i) {
            const uintptr_t pg = a + (off + i) * 4096;
            (void) *(const volatile char *) pg;
            pts[i] = (void *) pg;
        }
        syscall(SYS_move_pages, 0, k, pts, dst, res, 2 /* MPOL_MF_MOVE */);
    }
}

static void futex_wait(std::atomic<uint32_t> & a, uint32_t v) { syscall(SYS_futex, (uint32_t *) &a, FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0); }
static void futex_wake(std::atomic<uint32_t> & a) { syscall(SYS_futex, (uint32_t *) &a, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0); }

Pool::Pool() {
    for (int t = 1; t < N_THREAD; ++t) th_.emplace_back([this, t] { worker(t); });
}

Pool::~Pool() {
    quit_ = true;
    gen_.fetch_add(1); futex_wake(gen_);
    for (auto & t : th_) t.join();
}

void Pool::worker(int t) {
    pin_thread(t);
    uint32_t seen = 0;
    const bool spin = cpu_count() >= N_THREAD;
    for (;;) {
        // a decode loop comes back within a few ms: spin that long, then sleep
        const double until = spin ? now_ms() + 20.0 : 0.0;
        for (int i = 0; gen_.load(std::memory_order_acquire) == seen; ++i) {
            if (spin && ((i & 1023) != 1023 || now_ms() < until)) { _mm_pause(); continue; }
            sleepers_.fetch_add(1);
            futex_wait(gen_, seen);
            sleepers_.fetch_sub(1);
        }
        ++seen;
        if (quit_) return;
        (*job_)(t);
        all.wait(t);
    }
}

void Pool::run(const std::function<void(int)> & f) {
    static thread_local bool pinned = false;
    if (!pinned) { pin_thread(0); pinned = true; }
    _mm_setcsr(_mm_getcsr() | 0x8040); // denormals are zero, as on the other threads; every fiber has its own setting
    job_ = &f;
    gen_.fetch_add(1);
    if (sleepers_.load() > 0) futex_wake(gen_);
    f(0);
    all.wait(0);
}

} // namespace rx
