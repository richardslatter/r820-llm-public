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
    static bool big_batch(int B) { return B > 1; }
    int  ng(int B) const { return plan.groups[big_batch(B)]; }
    Card(const Gguf & g, const Gguf * draft, const CardPlan & p, Pool & pool);
    ~Card();
    Gpu * gpu() { return g_; }
    CardPlan plan;
    int head_row0 = 0, head_rows = 0;   // rows of the output head on the card
    int head_all = 0;                   // the same in the layout for one chat
    size_t bytes = 0;

    // compressed rows: the pool slot of a row, loading it if it is not there. Call on one thread, between begin() calls.
    int  pool0 = GPU_WIN;               // first row of the pool
    void begin() { ++tick_; }           // a new list: slots used from here on are not evicted by it
    int  slot(int id, int stream, int row, const int16_t * src, float d, GpuAttIn & in); // id: the chat's place on the card
    int  held(int id, int stream, int row) { const auto & w = where_[id * 4 + stream]; const int s = (size_t) row < w.size() ? w[(size_t) row] : -1; if (s >= 0) used_[(size_t) s] = tick_; return s; } // its slot if it is there; any thread, between begin() and the first slot()
    void forget(int id, int stream, int row); // the row's contents changed
    void forget(int id);
    void forget_all();
    int  keys_held[N_LANE][4] = {};     // index keys on the card, per stream
    int  key0[N_LANE] = {};             // tokens before a chat's first key
    bool rooms(const int * need, bool shared); // tokens of every chat (0: none) whose keys the card must hold; false: they do not fit

    // buffers of the jobs, pinned on the card's node
    GpuStep * step; GpuPick * picks[8]; GpuAttIn * lists[9]; GpuAttIn * same, * rows; int * pick_out;
private:
    Gpu * g_ = nullptr;
    std::vector<GpuLayer> layers_;
    int room_[N_LANE] = {};
    std::vector<int32_t> where_[N_LANE * 4]; // [chat, stream] row -> slot, -1
    std::vector<int64_t> owner_; std::vector<uint32_t> used_; // slot -> (chat, stream) << 32 | row; the tick it was last used
    uint32_t tick_ = 1; int hand_ = 0;
};

} // namespace rx
