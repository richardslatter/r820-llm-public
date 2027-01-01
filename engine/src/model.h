#pragma once
// The weights as the CPU kernels want them: repacked per node at load. Experts and the Engram table stay in the mapping.
#include "gguf.h"
#include "kern.h"
#include "numa.h"
#include <memory>
#include <string>

namespace rx {

// rows split evenly over the nodes, each part on its node
struct Mat {
    int n = 0, rows = 0, per_node = 0;
    size_t stride = 0;              // bytes from row to row; Q6: from four rows to the next four
    char * p[N_NODE] = {};
    const char * row(int node, int r) const { return p[node] + stride * (size_t) r; } // r: within the node's part; Q8 only
};
// rows r0 .. of a node's part of a Q6 matrix times B activations; r0 and nrow are multiples of 4
inline void q6_mul(int B, const Mat & m, int node, int r0, int nrow, const Act * a, float * const * out) { q6_mul(B, m.p[node], r0, nrow, m.n, a, out); }

// 24 output rows over the four streams' columns of one thread, int16
struct MixPart { float d[MIX]; int16_t w[MIX][S * E / N_THREAD]; };

struct SubW {                       // what a sublayer's hyper-connection step reads
    MixPart * mix[N_NODE] = {};     // [local thread]
    float scale[3], base[MIX];
    float * norm[N_NODE] = {};      // the sublayer's own rms norm weight, the node's columns
};

struct LayerW {
    SubW attn, ffn;
    Mat qkv_a;                      // q_a (1280 rows), then attn_kv (512); the draft's has q_a only
    Mat kv8;                        // the draft's attn_kv, Q8
    int n_exp = N_EXP, n_used = N_USED;
    // the CPU's head groups, 0 .. n-1, for single tokens and for batches: the card takes one more of a batch
    struct Groups { int n = N_GRP; Mat q_b, wo_a, wo_b; } g[2];
    Mat comp_kv, comp_gate, ix_k, ix_q, ix_proj;
    float qr_norm[QR], kv_norm[D], comp_norm[D], ixk_norm[IDX_D], sink[N_HEAD];
    Mat router;
    float bias[N_EXP];
    const char * up = nullptr, * gate = nullptr, * down = nullptr; // experts
    uint8_t up_pk[N_EXP][N_NODE] = {}, gate_pk[N_EXP][N_NODE] = {}, down_pk[N_EXP][N_NODE] = {};
    Fp4Rows exp_up(int e, int nd) const { return fp4_rows_fast(up, E, FF, e, nd, up_pk[e][nd]); }
    Fp4Rows exp_gate(int e, int nd) const { return fp4_rows_fast(gate, E, FF, e, nd, gate_pk[e][nd]); }
    Fp4Rows exp_down(int e, int nd) const { return fp4_rows_fast(down, FF, E, e, nd, down_pk[e][nd]); }
    Mat sh_up, sh_gate, sh_down;    // empty when the GPU has the shared expert
};

struct EngramW {
    Mat kv;                         // rows: column c of the node, then stream 0..3 key and value: 5 rows a column
    float * gate[N_NODE] = {};      // [4][E/4]
    uint64_t mult[4], prime[NG_COLS], offset[NG_COLS];
};

struct ModelOpts {
    std::string target, draft;      // first shards
    int  cpu_groups[2] = {N_GRP, N_GRP}; // head groups on the CPU: single tokens, batches
    int  cpu_shexp = N_LAYER;         // layers 0 .. n-1 have their shared expert on the CPU
    bool cpu_engram = true;
    bool draft_split = false;         // the draft's layers are shared with the card like the target's
    float cpu_out = 1.0f;           // share of the output head's rows
};

class Model {
public:
    Model(const ModelOpts & o, Pool & pool);
    const Gguf & file() const { return g_; }
    const Gguf * draft() const { return d_.get(); }
    ModelOpts opt;
    LayerW l[N_ALL];
    EngramW eg[2];
    const char * engram_table = nullptr;
    std::vector<int32_t> engram_map; int32_t engram_pad = 0;
    const uint16_t * embd = nullptr;  // bf16 [N_VOCAB][E]
    float * out_norm[N_NODE] = {}, * dr_out_norm[N_NODE] = {};
    Mat dr_fc;                        // features (15360) -> E
    float dr_ctx_norm[E];
    Mat markov2;                      // [N_VOCAB][MARKOV], Q8
    const uint16_t * markov1 = nullptr; // bf16 [N_VOCAB][MARKOV]
    const float * conf = nullptr;     // [E + MARKOV]
    float conf_markov_max = 0.0f;     // max_tok (markov1[tok] . conf[E..]): exact upper bound for draft head shrinking
    Mat out, out2;                    // rows of the output head on the CPU; those it takes over from the card when several chats run
    int out2_from = 0;                // rows the card keeps then
    size_t bytes = 0;                 // repacked

    void pack_q6(Mat & m, const Tensor & t, int n, int rows);      // the first `rows` rows and n columns of t
    void pack_q6_slice(Mat & m, const Tensor & t, int n, int row0, int rows);
    template <class F> void pack_q6(Mat & m, int n, int rows, const F & src); // src(row): its Q6_K blocks
private:
    Gguf g_;
    std::unique_ptr<Gguf> d_;
    void layer(const Gguf & g, int i, int file_i);
    Pool & pool_;
    void pack_q8(Mat & m, const float * src, int n, int rows);
    void alloc(Mat & m, int n, int rows, size_t stride);
    void sub(const Gguf & g, SubW & w, const std::string & p, const std::string & norm);
};

// float rows of the Engram table
void engram_row(const char * table, uint64_t row, float * out);

} // namespace rx
