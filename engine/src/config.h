#pragma once
// Shapes of DeepSeek V4.1 Flash 1214 and of the machine. Checked against the GGUF at load.
#include <cstddef>
#include <cstdint>

namespace rx {

constexpr int N_LAYER = 40, E = 5120, S = 4, N_HEAD = 64, D = 512, ROT = 64;
constexpr int QR = 1280, N_GRP = 8, GRP_IN = 4096, GRP_OUT = 1024, HEADS_PER_GRP = 8;
constexpr int N_EXP = 384, N_USED = 6, FF = 2304;
constexpr int IDX_H = 32, IDX_D = 128, TOPK = 512, WIN = 128;
constexpr int CAND_LAYER = 20, CAND_BLOCKS = 2048, CAND_SIZE = 8; // the index layers after it search only the blocks of rows that it scored best
constexpr int CAND_ALL = CAND_BLOCKS * CAND_SIZE;     // up to here they are all of them
constexpr int N_VOCAB = 129280;
constexpr int NG_COLS = 24, NG_KEY = 256, NG_IN = NG_COLS * NG_KEY;
constexpr float CLAMP = 10.0f, NORM_EPS = 1e-20f, HC_EPS = 1e-6f, MOE_SCALE = 1.5f;
constexpr int MIX = S * S + 2 * S; // 24

constexpr int DR_LAYER = 3, DR_EXP = 128, DR_USED = 3, DR_BLOCK = 6, DR_FEW = 5, DR_FEAT = 3 * E, DR_NOISE = 128799, MARKOV = 256;

constexpr int N_ALL = N_LAYER + DR_LAYER; // the draft's layers follow the target's
constexpr int DR_CTX = 128;               // target rows the draft sees
constexpr int DR_FROM = 36;               // it reads the outputs of layers 36, 37, 38 (the file counts them from 1)

constexpr int N_NODE = 4, N_THREAD = 64, TPN = N_THREAD / N_NODE;
constexpr int LANE_STEP = 8;   // tokens of one chat in a decode step with others
constexpr int SOLO_STEP = 16;  // .. in a step of its own: copied text and short reads
constexpr int N_LANE = 4;      // chats that can run at the same time
constexpr int MAX_STEP = 20;   // tokens in a decode step, all chats together
constexpr int MAX_BATCH = 2048;
constexpr int REPLAY = 1024;   // prompt tokens the decoder layers run on; as many must follow a snapshot without their windows
constexpr int DEC_FIRST = 20;  // first decoder layer

constexpr int IMAGE_TOKEN = 129264;
constexpr bool is_image(int32_t t) { return t < 0 || t == IMAGE_TOKEN; } // the places of a picture hold negative ids, see Picture::token

constexpr int ratio(int l) { return l < 2 || l >= N_LAYER ? 0 : l < DEC_FIRST ? 2 : 1; }
constexpr bool yarn_layer(int l) { return ratio(l) != 0; }
constexpr int kv_source(int l) { return l < 2 ? -1 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : 20; }
constexpr int source_slot(int src) { return src == 2 ? 0 : src == 8 ? 1 : src == 14 ? 2 : 3; } // of 4 compressed streams
constexpr bool is_kv_source(int l) { return l == 2 || l == 8 || l == 14 || l == 20; }
constexpr bool is_index_layer(int l) { return is_kv_source(l) || l == 24 || l == 28 || l == 32 || l == 36; }
constexpr int engram_slot(int l) { return l == 1 ? 0 : l == 14 ? 1 : -1; }

} // namespace rx
