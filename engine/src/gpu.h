#pragma once
// The Quadro P2200. Plain interface: gpu.cu is built by nvcc with another compiler than the rest.
#include "config.h"
#include <cstddef>
#include <cstdint>

namespace rx {

// A Q6_K matrix for the GPU: groups of 4 rows. Per group of n = 256*nb inputs: nb x 768 bytes of weights (32 lanes x 16
// bytes of low nibbles, 32 x 8 of high bits), nb x 64 bytes of int8 scales, nb x 8 bytes of fp16 d; rounded up to 128.
constexpr size_t gq6_group(int nb) { return ((size_t) nb * 840 + 127) & ~(size_t) 127; }

struct GpuLayer {                       // device offsets into the weight block, -1: not on the GPU
    int64_t qkv, qb, woa, wob;          // q_a and attn_kv; the GPU's groups
    int64_t ug, down;                   // shared expert: up rows then gate rows; down
    int64_t ixq, ixp;                   // index layers
    int64_t qn, kn, sink;               // floats: norms [1280], [512], sinks of the GPU's heads
    int     ng, g0;                     // groups g0 .. g0+ng-1
};
struct GpuMisc { int64_t engram[2]; int64_t head; int head_g0, head_ng; }; // 4-row groups of the output head

struct GpuUp { const int16_t * src; float d; int row; };    // a K row to load: layer l's window at 256*l + pos%256 from the chat's first row, the pool behind all windows
struct GpuAttIn {                       // written by the host for an attention job
    int   n_up, same;                   // same: the lists of the last job still hold
    int   pad0[2], nk[MAX_STEP];
    uint32_t lst[MAX_STEP][512];        // pool slots of each query's compressed rows
    GpuUp up[4096];
};
static_assert(offsetof(GpuAttIn, lst) % 16 == 0 && offsetof(GpuAttIn, up) % 16 == 0);
struct GpuStep {                        // where a step's tokens stand
    int   pos[MAX_STEP], hi[MAX_STEP];  // position; the last one a token of the draft's block sees
    int   lo[3][MAX_STEP];              // first position whose window row is held: layers < 20, the others, the draft's
    int   win[MAX_STEP];                // first window row of its chat
    float rope[MAX_STEP][2][ROT];       // cos, sin of the plain and the YaRN rope
};
static_assert(sizeof(GpuStep) % 16 == 0);
struct GpuPick {                        // an index layer's search for one chat
    const int16_t * key; const float * key_d; // host rows (device-visible): r0 .. r0+n_new are new
    int   stream, r0, n_new, n;         // n: rows searched; the device holds [0, r0) already
    int   q0, nq;                       // its queries
    int   k0, stride;                   // where its keys begin; between two queries' scores
    int   nv[LANE_STEP];                // rows each query sees
    int * out;                          // host: [nq][512], ascending (device-visible)
};

struct GpuConf {
    int  n_blocks;                      // of the persistent kernel, 0: as many as fit
    size_t weights;                     // bytes of the weight block
    int  pool_rows;                     // compressed rows held on the card
    size_t keys;                        // rows of index keys held, all streams together
};
constexpr int GPU_WIN = (N_LAYER + DR_LAYER) * 256; // window rows of a chat

struct Gpu;                             // opaque
Gpu *  gpu_open(const GpuConf & c, const char ** err);  // nullptr: *err says why
void   gpu_close(Gpu * g);
void * gpu_pin_alloc(size_t bytes, int node);           // pinned, mapped host memory on a node (-1: pages in turn)
void   gpu_pin_free(void * p);
bool   gpu_pin(const void * p, size_t bytes);           // registers memory that exists
void   gpu_unpin(const void * p);
const void * gpu_dev(const void * host);                // device address of pinned memory
void   gpu_free_mem(size_t * free_bytes, size_t * total);

char * gpu_block(Gpu * g);              // the weight block on the card
char * gpu_image(Gpu * g);              // the pinned host copy of the weight block, conf.weights bytes
void   gpu_upload(Gpu * g);             // image -> card
void   gpu_layers(Gpu * g, const GpuLayer * l, int n, const GpuMisc & m);

// jobs run in order; each returns its number. The caller serialises posts.
// The layout for several chats: windows for N_LANE of them and buffers for MAX_STEP tokens in the last bytes of the weight block.
// head_ng: groups of the output head that still fit before them. Off: these weights come back
size_t gpu_share_bytes(const Gpu * g);
void gpu_share(Gpu * g, bool on, int head_ng);
int  gpu_step(Gpu * g, int B, const GpuStep * s);
int  gpu_att1(Gpu * g, int l, const char * x /* pinned: [B][act_bytes(E)] */, const GpuPick * pick, int picks, int groups); // groups: the last ones the card has
int  gpu_att2(Gpu * g, int l, const GpuAttIn * in, float * const y[4] /* pinned: [B][E/4] a node */, int groups, bool block = false); // block: a query sees rows up to hi
int  gpu_att(Gpu * g, int l, const char * x, const GpuAttIn * in, float * const y[4], int groups); // fused att1 + att2 for non-index layers
int  gpu_rows(Gpu * g, const GpuAttIn * in);            // only loads in->up
int  gpu_shexp(Gpu * g, int l, const char * act, const float * cx, float * const y[4]);
int  gpu_engram(Gpu * g, int e, const char * act, float * const y[4] /* [B][5][E/4] */, int part, int parts);
int  gpu_head(Gpu * g, const char * act, int B, float * y /* [B][rows] */, int ld);
void gpu_soon(Gpu * g);                 // a job follows within a few hundred us
bool gpu_done(Gpu * g, int job);        // cheap, any thread
void gpu_wait(Gpu * g, int job);
void gpu_stages(Gpu * g, bool print);                  // RX_STAGES builds: mean time of each stage since the last call
int  gpu_last(Gpu * g);                                 // number of the last job
int  gpu_kind(Gpu * g, int job);                        // its kind, of the last 256
void gpu_times(Gpu * g, int job, double * t0, double * t1); // us on the card's clock, of the last 256 jobs
void gpu_first(Gpu * g, void (* f)(void *), void * arg); // f runs once, before the kernel is launched again: the weights may still be on their way
void gpu_stop(Gpu * g);                 // lets the kernel end (before other CUDA work)
int  gpu_peek(Gpu * g, const char * what, float * out, int n); // tests: a device buffer; stops the kernel

} // namespace rx
