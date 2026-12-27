// Dumps named tensors of the old engine (libllama) for a fixed token list: refdump MODEL TOKENS.txt OUTDIR
// TOKENS.txt: one step a line, token ids separated by spaces. The first step is the prompt (only the last 4 tokens of
// l_out are kept), every later step dumps all wanted tensors. Files: OUTDIR/s<step>/<name>.bin (f32 or i32) + index.txt
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

static int g_step = 0;
static std::string g_out;
static FILE * g_idx;
static std::set<std::string> g_want = {
    "hc_attn_pre", "attn_norm", "qr_norm", "q_rope", "kv_rope", "lid_top_k", "attn_shared", "attn_raw", "attn", "attn_wo_a", "attn_out",
    "hc_attn_post", "hc_ffn_pre", "ffn_norm", "ffn_moe_logits", "ffn_moe_topk", "ffn_moe_weights_scaled", "ffn_moe_weighted", "ffn_moe_out",
    "ffn_shexp", "ffn_out", "l_out", "engram_embd", "engram_kv", "engram_gate", "engram_out", "hc_out", "result_norm", "result_output",
    "lid_k_new", "hca_state_compress", "csa_state_compress", "hc_pre_mixes" };

static bool wanted(const ggml_tensor * t) {
    std::string n = t->name;
    const size_t d = n.rfind('-');
    if (n.find(" (") != std::string::npos) return false; // views
    const std::string base = d == std::string::npos ? n : n.substr(0, d);
    if (g_step == 0 && !getenv("ALL")) return base == "l_out" || base == "result_output";
    return g_want.count(base) > 0;
}

static int cb(ggml_tensor * t, bool ask, void *) {
    if (ask) return wanted(t);
    if (!wanted(t)) return true;
    int64_t skip = 0;
    int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    if (g_step == 0 && !getenv("ALL") && ne[2] > 4) { skip = ne[2] - 4; ne[2] = 4; }
    std::vector<char> raw(ggml_nbytes(t));
    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
    std::string path = g_out + "/s" + std::to_string(g_step) + "/" + t->name + ".bin";
    FILE * f = fopen(path.c_str(), "wb");
    if (!f) { perror(path.c_str()); exit(1); }
    std::vector<float> row(ne[0]);
    for (int64_t i3 = 0; i3 < ne[3]; ++i3) for (int64_t i2 = 0; i2 < ne[2]; ++i2) for (int64_t i1 = 0; i1 < ne[1]; ++i1) {
        const char * p = raw.data() + i3*t->nb[3] + (i2 + skip)*t->nb[2] + i1*t->nb[1];
        for (int64_t i0 = 0; i0 < ne[0]; ++i0) {
            const char * q = p + i0*t->nb[0];
            if (t->type == GGML_TYPE_F16) row[i0] = ggml_fp16_to_fp32(*(const ggml_fp16_t *) q);
            else memcpy(&row[i0], q, 4);
        }
        fwrite(row.data(), 4, ne[0], f);
    }
    fclose(f);
    fprintf(g_idx, "%d %s %s %ld %ld %ld %ld\n", g_step, t->name, ggml_type_name(t->type), (long) ne[0], (long) ne[1], (long) ne[2], (long) ne[3]);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) return 1;
    std::vector<std::vector<llama_token>> steps;
    { std::ifstream in(argv[2]); std::string l; while (std::getline(in, l)) { std::istringstream s(l); std::vector<llama_token> v; int t; while (s >> t) v.push_back(t); if (!v.empty()) steps.push_back(v); } }
    g_out = argv[3];
    mkdir(g_out.c_str(), 0755);
    for (size_t i = 0; i < steps.size(); ++i) mkdir((g_out + "/s" + std::to_string(i)).c_str(), 0755);
    g_idx = fopen((g_out + "/index.txt").c_str(), "w");
    llama_backend_init();
    llama_numa_init(GGML_NUMA_STRATEGY_DISTRIBUTE);
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096; cp.n_batch = 2048; cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 64; cp.flash_attn = true;
    cp.cb_eval = cb;
    llama_context * c = llama_init_from_model(m, cp);
    if (!c) return 3;
    int pos = 0;
    for (auto & s : steps) {
        llama_batch b = llama_batch_init((int) s.size(), 0, 1);
        b.n_tokens = (int) s.size();
        for (int i = 0; i < b.n_tokens; ++i) { b.token[i] = s[i]; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = g_step > 0 || i == b.n_tokens - 1; }
        const int64_t t0 = ggml_time_us();
        if (llama_decode(c, b)) { fprintf(stderr, "decode failed\n"); return 4; }
        fprintf(stderr, "step %d: %d tokens, %.1f ms\n", g_step, b.n_tokens, (ggml_time_us() - t0)/1e3);
        pos += b.n_tokens; ++g_step;
        llama_batch_free(b);
        fflush(g_idx);
    }
    fclose(g_idx);
    return 0;
}
