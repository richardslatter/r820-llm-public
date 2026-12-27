#pragma once
// The host's side of the GPU: what lies in its weight block, and which K rows it holds.
#include "gpu.h"
#include "model.h"
#include <memory>
#include <vector>

namespace rx {

struct CardPlan {                       // what the GPU takes
    int   groups[2] = {5, 6};           // head groups of every layer: single tokens, batches
    int   shexp_from = 12;              // the shared experts of the layers from here on (the draft's too)
    bool  engram = true;
    bool  draft = true;                 // the draft's layers too
    float head = 0.70f;                 // share of the output head
    int   pool_rows = 12288;            // compressed rows kept on the card
    int   key_tokens = 250000;          // context the index search covers; beyond it the CPU searches
};

class Card {
public:
    // packs the image from the GGUF's rows; throws when the card cannot be used
    bool shexp(int l) const { return l >= N_LAYER ? plan.draft : l >= plan.shexp_from; }
    int  ng(int B) const { return plan.groups[B > 1]; }
    Card(const Gguf & g, const Gguf * draft, const CardPlan & p, Pool & pool);
    ~Card();
    Gpu * gpu() { return g_; }
    CardPlan plan;
    int head_row0 = 0, head_rows = 0;   // rows of the output head on the card
    size_t bytes = 0;

    // compressed rows: the pool slot of a row, loading it if it is not there. Call on one thread, between begin() calls.
    void begin() { ++tick_; }           // a new list: slots used from here on are not evicted by it
    int  slot(int stream, int row, const int16_t * src, float d, GpuAttIn & in);
    void forget(int stream, int row);   // the row's contents changed
    void forget_all();
    int  keys_held[4] = {};             // index keys on the card, per stream

    // buffers of the jobs, pinned on the card's node
    float * ropes; GpuPick * picks[8]; GpuAttIn * lists[9]; GpuAttIn * same, * rows; int * pick_out;
private:
    Gpu * g_ = nullptr;
    std::vector<GpuLayer> layers_;
    std::vector<int32_t> where_[4];     // row -> slot, -1
    std::vector<int64_t> owner_; std::vector<uint32_t> used_; // slot -> stream << 32 | row; the tick it was last used
    uint32_t tick_ = 1; int hand_ = 0;
};

} // namespace rx
