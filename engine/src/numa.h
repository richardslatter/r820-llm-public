#pragma once
// Threads pinned one per CPU, memory bound to nodes, two-level barriers.
#include "config.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <immintrin.h>
#include <thread>
#include <vector>

namespace rx {

inline int node_of(int t) { return t % N_NODE; }
inline int local_of(int t) { return t / N_NODE; }
// position of a thread when a range is handed out node by node: node 0's threads first
inline int slot_of(int t) { return node_of(t) * TPN + local_of(t); }

int  cpu_count();
void pin_thread(int cpu);           // no-op when the machine has fewer CPUs
void unpin_thread();
// zeroed anonymous memory; node -1: pages in turn over the nodes. huge: ask for 2 MB pages
void * node_alloc(size_t bytes, int node, bool huge = false);
void   node_free(void * p, size_t bytes);
int    page_node(const void * p);   // node of a mapped page, -1 if unknown
void   place_pages(const void * p, size_t bytes, int node); // migrate interior 4K pages to `node` if misplaced

// Every thread calls wait(t). The last of a node reports to the global counter, the last node releases all.
class alignas(64) Barrier {
    struct alignas(128) Node { std::atomic<int> left{TPN}; char pad[60]; alignas(64) std::atomic<uint32_t> go{0}; };
    Node n_[N_NODE];
    alignas(128) std::atomic<int> nodes_left_{N_NODE};
public:
    void wait(int t) {
        Node & n = n_[node_of(t)];
        const uint32_t g = n.go.load(std::memory_order_relaxed);
        if (n.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            n.left.store(TPN, std::memory_order_relaxed);
            if (nodes_left_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                nodes_left_.store(N_NODE, std::memory_order_relaxed);
                for (auto & m : n_) m.go.store(g + 1, std::memory_order_release);
                return;
            }
        }
        while (n.go.load(std::memory_order_acquire) == g) _mm_pause();
    }
};

class alignas(64) NodeBarrier { // the threads of one node
    struct alignas(128) Node { std::atomic<int> left{TPN}; char pad[60]; alignas(64) std::atomic<uint32_t> go{0}; };
    Node n_[N_NODE];
public:
    void wait(int t) {
        Node & n = n_[node_of(t)];
        const uint32_t g = n.go.load(std::memory_order_relaxed);
        if (n.left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            n.left.store(TPN, std::memory_order_relaxed);
            n.go.store(g + 1, std::memory_order_release);
            return;
        }
        while (n.go.load(std::memory_order_acquire) == g) _mm_pause();
    }
};

// 64 threads; the caller of run() is thread 0. Workers spin for a while after a job, then sleep.
class Pool {
public:
    Pool();
    ~Pool();
    void run(const std::function<void(int)> & f); // f(t) on every thread; returns when all are done
    Barrier all;
    NodeBarrier node;
private:
    void worker(int t);
    std::vector<std::thread> th_;
    const std::function<void(int)> * job_ = nullptr;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> sleepers_{0};
    std::atomic<bool> quit_{false};
};

struct Range { int b, e; };
inline Range split(int n, int parts, int i) { return { (int) ((int64_t) n * i / parts), (int) ((int64_t) n * (i + 1) / parts) }; }
inline Range split4(int n, int parts, int i) { const Range r = split(n / 4, parts, i); return { r.b * 4, r.e * 4 }; } // whole groups of four rows

inline double now_ms() {
    timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e3 + (double) ts.tv_nsec * 1e-6;
}

} // namespace rx
