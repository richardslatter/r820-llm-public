#pragma once
// The card's side of a prompt. Work is queued in order on one stream; copies run on others. Plain interface, see gpu.h.
#include "config.h"
#include "gpu.h"

namespace rx {

constexpr int P_CH = 256;                       // queries of an attention pass
constexpr int P_CAP = WIN + TOPK;               // rows a query can see
constexpr int P_WAVE = MAX_BATCH;               // tokens of a wave, most
constexpr int P_KWIN = WIN + 2 * P_WAVE;        // window rows: 128 before the waves, then theirs
constexpr int D4 = 36;                          // ints for 128 values: 4 float scales, 128 int8
constexpr size_t d4_row(int n) { return (size_t) n / 128 * D4 * 4; }
constexpr size_t P_SLOT = (size_t) FF * 2 * 2608 + (size_t) E * 1184; // an expert's packed rows: up, gate, down

// A layer's weights as they travel: byte offsets into its two pieces. Matrices as D4 rows, one scale per 32 weights.
struct PAtt { size_t fn, nw, qn, kn, sink, cn, ikn, hc, kv, qb, woa, wob, ixq, ixk, size; int nk; }; // kv: q_a, attn_kv, [compressor kv, [gate]], [indexer proj]: nk rows
struct PFfn { size_t fn, nw, bias, hc, rt, ug, down, size; }; // bias: the router's, for text and for pictures
constexpr size_t p_pad(size_t n) { return (n + 255) & ~(size_t) 255; }
constexpr PAtt p_att(int l) {
    PAtt a{}; size_t at = 0; const auto put = [&](size_t n) { const size_t o = at; at += p_pad(n); return o; };
    a.fn = put((size_t) MIX * S * E * 4); a.nw = put(E * 4); a.qn = put(QR * 4); a.kn = put(D * 4); a.sink = put(N_HEAD * 4); a.cn = put(D * 4); a.ikn = put(IDX_D * 4); a.hc = put((3 + MIX) * 4);
    a.nk = QR + D + (is_kv_source(l) ? ratio(l) * D : 0) + (is_index_layer(l) ? IDX_H : 0);
    a.kv = put(d4_row(E) * (size_t) a.nk); a.qb = put(d4_row(QR) * N_HEAD * D); a.woa = put(d4_row(GRP_IN) * N_GRP * GRP_OUT); a.wob = put(d4_row(N_GRP * GRP_OUT) * E);
    if (is_index_layer(l)) a.ixq = put(d4_row(QR) * IDX_H * IDX_D);
    if (is_kv_source(l)) a.ixk = put(d4_row(D) * IDX_D);
    a.size = at; return a;
}
constexpr PFfn p_ffn() {
    PFfn f{}; size_t at = 0; const auto put = [&](size_t n) { const size_t o = at; at += p_pad(n); return o; };
    f.fn = put((size_t) MIX * S * E * 4); f.nw = put(E * 4); f.bias = put(2 * N_EXP * 4); f.hc = put((3 + MIX) * 4);
    f.rt = put(d4_row(E) * N_EXP); f.ug = put(d4_row(E) * 2 * FF); f.down = put(d4_row(FF) * E); f.size = at; return f;
}
constexpr size_t P_ENG = p_pad((size_t) S * E * 4) + d4_row(NG_IN) * (S + 1) * E; // gates, then the projection

// Pictures: an encoder over patches of 14 x 14 pixels, then 3 x 3 patches become one row of the language model.
constexpr int V_W = 1024, V_HEAD = 16, V_FF = 2816, V_LAYER = 32, V_PATCH = 14, V_JOIN = 3, V_TOKENS = 1024, V_MOST = 9216; // width, heads of 64, .., tokens and patches of a picture, most
struct PVis { size_t n1, qkv, qkvb, wo, wob, n2, gu, down, size; }; // a layer; then the last norm and the two matrices of the join
struct PJoin { size_t norm, a, ab, b, bb, size; };
constexpr PVis p_vis() {
    PVis v{}; size_t at = 0; const auto put = [&](size_t n) { const size_t o = at; at += p_pad(n); return o; };
    v.n1 = put(V_W * 4); v.qkv = put(d4_row(V_W) * 3 * V_W); v.qkvb = put(3 * V_W * 4); v.wo = put(d4_row(V_W) * V_W); v.wob = put(V_W * 4); v.n2 = put(V_W * 4);
    v.gu = put(d4_row(V_W) * 2 * V_FF); v.down = put(d4_row(V_FF) * V_W); v.size = at; return v;
}
constexpr PJoin p_join() {
    PJoin v{}; size_t at = 0; const auto put = [&](size_t n) { const size_t o = at; at += p_pad(n); return o; };
    v.norm = put(V_W * 4); v.a = put(d4_row(V_JOIN * V_JOIN * V_W) * E); v.ab = put(E * 4); v.b = put(d4_row(E) * E); v.bb = put(E * 4); v.size = at; return v;
}
constexpr size_t P_VIS = p_vis().size * V_LAYER + p_join().size;

struct PgConf {
    int waves, n;                               // waves in flight, most tokens of one
    int rows, keys;                             // compressed rows and index keys the card must hold
    bool engram; int slots;                     // expert slots wanted, most
    const float * dims;                         // [N_LAYER][D]: about how large each dim of a layer's K rows is
};
struct PWaveIn { int w, n, p0, pos0; };         // wave, its tokens, first position, the position of window row 128
// A chat's part of a wave: tokens t0 .. t0+n-1 of it at positions p0 .. ; where its window (128 rows, then the tokens'), compressed
// rows, keys and ropes begin on the card; its number
struct PSeg { int t0, n, p0, win, rows, keys, rope, id; };

struct PGpu;
PGpu * pg_open(Gpu * g, size_t block, const char ** err);
void   pg_close(PGpu * p);
int    pg_begin(PGpu * p, const PgConf & c);    // lays the workspace over the end of the weight block; expert slots it has, < 0: does not fit
void   pg_restore_half(PGpu * p, int half);     // queues decode-weight restore for an unused expert-slot half once st is past it
void   pg_end(PGpu * p);                        // queues the decode weights' way back
void   pg_ready(PGpu * p);                      // waits for them
size_t pg_used(PGpu * p);                       // bytes of the block the workspace covers

// weights: pieces of the pinned image, each into its buffer once the queued work that uses the last one is done
void pg_att_weights(PGpu * p, const char * src, size_t n);
void pg_ffn_weights(PGpu * p, const char * src, size_t n);
void pg_eng_weights(PGpu * p, const char * src, size_t n);
void pg_way(PGpu * p, int i, float * ms);        // the last trip of one of the three: ms until it began, ms it took
bool pg_weights_move(PGpu * p);                 // some are on their way now: the experts' pieces should wait

void pg_ropes(PGpu * p, int64_t pos0, int n);   // tables for positions pos0 .. pos0+n-1
void pg_embed(PGpu * p, const PWaveIn & w, const uint16_t * bf16);  // R and the first mix; pinned
void pg_drop(PGpu * p, int w, int n);           // the wave goes on without its first n tokens; between any two calls
// at the start of an attention sublayer: wave `to` keeps its a tokens and takes the first m of wave `from`, which goes on without
// them. false, and nothing done: the places overlap
bool pg_relay(PGpu * p, int to, int a, int from, int m);
void pg_window(PGpu * p, int l, int n, const int16_t * rows, int ring, int64_t pos, const float * d); // n rows before the waves (pinned ring of `ring` rows)
void pg_window_keep(PGpu * p, int l, int end);  // the 128 rows before row `end` of the window become those before the next waves
void pg_window_kept(PGpu * p, int l);
void pg_rows(PGpu * p, int n, const int16_t * rows, const float * d); // compressed rows 0 .. n-1 (pinned)
void pg_keys(PGpu * p, int n, const int16_t * keys, const float * d);
void pg_pend(PGpu * p, const float * sg);       // pooling inputs of the token before the first wave: [2][D]

// a sublayer's start: the streams take the last output (cpu: the host's experts too), then its input and mixes. l = N_LAYER: only the first half
void pg_att_in(PGpu * p, const PWaveIn & w, int l, bool post, bool cpu, bool pre);
void pg_engram(PGpu * p, const PWaveIn & w, const int * acts, const uint8_t * image); // act [n][NG_IN/128*D4], pinned; image: tokens without one
struct PKvOut { int16_t * kv; float * kvd; int16_t * row; float * rowd; int16_t * key; float * keyd; float * sg; int sg_from; }; // pinned; null: not wanted
void pg_kv(PGpu * p, const PWaveIn & w, int l, const PKvOut & o, bool rows_only);
void pg_pick(PGpu * p, const PWaveIn & w, int l);
void pg_attend(PGpu * p, const PWaveIn & w, int l, int lo); // lo: first position whose window row is held
void pg_ffn_in(PGpu * p, const PWaveIn & w, const uint8_t * image, char * xcpu /* pinned: [n][40] PGroup */, int * ids, float * wts); // [n][6]; image: null when there is none
void pg_shexp(PGpu * p, const PWaveIn & w);
// one expert of a slot for n tokens; tok, wt: pinned lists, on the card from pg_pairs
void pg_pairs(PGpu * p, int w, const int * tok, const float * wt, int n);
void pg_expert(PGpu * p, const PWaveIn & w, int slot, int at, int n);
void pg_host_y(PGpu * p, const PWaveIn & w, const float * y); // the host's experts: [160][n][32], pinned
void pg_features(PGpu * p, const PWaveIn & w, int from, float * out, int stride); // of its tokens from `from` on; pinned
void pg_last(PGpu * p, const PWaveIn & w, float * R, float * pre); // the last token's streams and mix, pinned

// The same for waves of several chats. Every one's prompt lies in one wave, all layers run on all tokens.
void pgs_ropes(PGpu * p, const PSeg & s);
void pgs_window(PGpu * p, const PSeg & s, int l, int n, const int16_t * rows, int ring, int64_t pos, const float * d);
void pgs_rows(PGpu * p, const PSeg & s, int n, const int16_t * rows, const float * d);
void pgs_keys(PGpu * p, const PSeg & s, int n, const int16_t * keys, const float * d);
void pgs_pend(PGpu * p, const PSeg & s, const float * sg);
void pgs_kv(PGpu * p, const PWaveIn & w, int l, const PSeg * s, const PKvOut * o, int n); // o: where each chat's rows go
void pgs_pick(PGpu * p, const PWaveIn & w, int l, const PSeg * s, int n);
void pgs_attend(PGpu * p, const PWaveIn & w, int l, const PSeg * s, const int * lo, int n);
void pgs_last(PGpu * p, const PWaveIn & w, const PSeg & s, float * R, float * pre);
void pgs_features(PGpu * p, const PWaveIn & w, const PSeg & s, int last, float * out, int stride); // of its last tokens

// a picture of vh x vw patches. x: the patches' first rows [vh * vw][V_W]; turns: [max(vh, vw)][cos 16, sin 16]; weights: P_VIS bytes; all pinned.
// Takes the end of the weight block, as pg_begin does; pg_end puts the decode weights back
void pg_pic_begin(PGpu * p, const char * weights, const float * x, const float * turns, int vh, int vw);
void pg_pic_layer(PGpu * p, int l);
void pg_pic_end(PGpu * p, uint16_t * out);      // BF16 [ceil(vh / 3) * ceil(vw / 3)][E], pinned

// expert slots, called by the copying threads: queues a piece; the last one of an expert records its event
void pg_fill(PGpu * p, size_t at, const void * src, size_t n, int ring);
bool pg_fill_free(PGpu * p, int ring);          // the piece queued last with this ring entry has left the host
void pg_filled(PGpu * p, int slot);
void pg_use(PGpu * p, int slot);                // the queued work waits for the slot's event
void pg_bind(PGpu * p);                         // once per thread

int  pg_mark(PGpu * p);                         // an event in the queue: its number
bool pg_done(PGpu * p, int mark);
double pg_ms(PGpu * p, int from, int to);       // time between two marks (only after both are done, of the last 4096)
void pg_sync(PGpu * p);
void pg_prof(PGpu * p, bool on);                // an event after every kind of work
void pg_prof_print(PGpu * p);                   // the card's time by kind since then
int  pg_peek(PGpu * p, int w, const char * what, void * out, size_t bytes); // tests: a device buffer
void pg_poke(PGpu * p, int w, const char * what, const void * in, size_t bytes);
void pg_test_mul(PGpu * p, bool fp4, int rows, int k, int n);

} // namespace rx
