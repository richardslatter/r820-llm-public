// r820d: DeepSeek V4.1 Flash 1214 on the R820, OpenAI-style API.
#include "chat.h"
#include "engine.h"
#include "prompt.h"
#include "reader.h"
#include "server.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <malloc.h>
#include <sstream>
#include <sys/prctl.h>
using namespace rx;

// the fast prompt path, with the draft's features handed over
struct FastReader : Reader {
    Engine & e; Prompt p; std::vector<float> f = std::vector<float>((size_t) DR_CTX * DR_FEAT);
    FastReader(Engine & e_, const PromptOpts & o) : e(e_), p(e_, o) {}
    int least() const override { return p.least(); }
    bool broken() const override { return p.broken(); }
    bool paused() const override { return p.paused(); }
    void pictures(const std::vector<PictureAt> * v) override { p.pictures = v; }
    bool read(const int32_t * t, int n, const std::function<bool(int)> & progress, const std::function<bool()> & alive) override {
        p.pause = pause; const bool ok = p.read(t, n, progress, alive);
        const int k = ok ? p.features(f.data(), std::min(n, DR_CTX)) : 0, z = e.n();
        for (int i = 0; i < k; ++i) memcpy(e.features(z - k + i), f.data() + (size_t) i * DR_FEAT, DR_FEAT * 4);
        if (k < n) e.draft_reset(z - k); // else the draft's rows go on from the ones it has
        return ok;
    }
    const float * logits() const override { return p.logits(); }
    int  many_each() const override { return Prompt::MANY_EACH; }
    int  many_all() const override { return Prompt::MANY_ALL; }
    bool read_many(Reading * q, int n, const std::function<bool()> & alive) override { return p.read_many(q, n, alive); }
};

static const char * const usage = R"(r820d [options]
  --model FILE         first shard of the target
  --allow-origin LIST  sites whose pages may use the server from a browser, separated by commas; *: all
  --chats N            chats that run side by side, 1 to 4 (default)
  --draft FILE         the DSpark draft; "" for none
  --vision FILE        the image encoder (mmproj, BF16); without it images are refused
  --ctx N              context (1048576)
  --host A --port N    (0.0.0.0 8080)
  --alias NAME         model name shown
  --api-key KEYS       comma separated; none: open
  --prefix-dir DIR     system prompts kept across restarts
  --cache-ram MIB      conversations kept in memory (65536)
  --slot-save-path DIR for /slots/0?action=save|restore
  --temp T --top-p P --top-k K --min-p P   defaults of a request (1 1 0 0)
  --groups N           head groups of 8 on the GPU, for single tokens and for batches (56)
  --shexp N            layers from N on have their shared expert on the GPU (12)
  --head F             share of the output head on the GPU (0.70)
  --engram 0|1         run Engram projections on the GPU (1)
  --key-tokens N       context tokens indexed on the GPU (250000)
  --prior FILE         expert statistics the prompt path starts from
  --draft-stop A,B,C,D,E   confidence under which a draft ends, by its length
  --cpu                no GPU
)";

int main(int argc, char ** argv) {
    ModelOpts m; m.target = "/mnt/models/dq6k-abl/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf"; m.draft = "/mnt/models/dspark/dspark-1214-ik-q6k.gguf";
    CardPlan plan; ServerConfig sc; SessionOpts so; sc.host = "0.0.0.0"; PromptOpts po; bool gpu = true; int ctx = 1 << 20; std::string vis;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto v = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return argv[++i]; };
        if (a == "--model") m.target = v(); else if (a == "--draft") m.draft = v(); else if (a == "--vision") vis = v(); else if (a == "--ctx") ctx = atoi(v().c_str());
        else if (a == "--host") sc.host = v(); else if (a == "--allow-origin") sc.origins = v(); else if (a == "--chats") sc.chats = std::clamp(atoi(v().c_str()), 1, N_CHATS); else if (a == "--port") sc.port = atoi(v().c_str()); else if (a == "--alias") sc.alias = v(); else if (a == "--api-key") sc.api_key = v();
        else if (a == "--prefix-dir") so.prefix_dir = v(); else if (a == "--cache-ram") so.cache_bytes = (size_t) atol(v().c_str()) << 20; else if (a == "--slot-save-path") sc.slot_save_path = v();
        else if (a == "--temp") sc.sampling.temp = (float) atof(v().c_str()); else if (a == "--top-p") sc.sampling.top_p = (float) atof(v().c_str());
        else if (a == "--top-k") sc.sampling.top_k = atoi(v().c_str()); else if (a == "--min-p") sc.sampling.min_p = (float) atof(v().c_str());
        else if (a == "--groups") { const int n = atoi(v().c_str()); plan.groups[0] = n / 10; plan.groups[1] = n % 10; if (std::min(n / 10, n % 10) < 3 || std::max(n / 10, n % 10) > 6) { fputs("--groups: 3 to 6 each\n", stderr); return 2; } } else if (a == "--shexp") plan.shexp_from = atoi(v().c_str()); else if (a == "--head") plan.head = (float) atof(v().c_str()); else if (a == "--engram") plan.engram = atoi(v().c_str()) != 0; else if (a == "--key-tokens") plan.key_tokens = atoi(v().c_str()); else if (a == "--cpu") gpu = false; else if (a == "--prior") po.prior = v();
        else if (a == "--draft-stop") { const std::string s = v(); if (sscanf(s.c_str(), "%f,%f,%f,%f,%f", so.stop, so.stop + 1, so.stop + 2, so.stop + 3, so.stop + 4) != 5) { fputs(usage, stderr); return 2; } }
        else { fputs(usage, a == "--help" || a == "-h" ? stdout : stderr); return a == "--help" || a == "-h" ? 0 : 2; }
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    mallopt(M_MMAP_THRESHOLD, 32 << 20); mallopt(M_TRIM_THRESHOLD, 512 << 20); // a round's rows of logits would be mapped and cleared anew each time
    try {
        const double t0 = now_ms();
        const auto tok = Tokenizer::load(m.target);
        Engine e(m, ctx, gpu ? &plan : nullptr);
        for (const char c : m.target) so.model_tag = so.model_tag * 131 + (unsigned char) c;
        so.drafts = true;
        std::unique_ptr<FastReader> rd; if (gpu) rd = std::make_unique<FastReader>(e, po);
        if (!vis.empty() && !rd) fprintf(stderr, "r820d: --vision ignored with --cpu\n");
        std::unique_ptr<Vision> eye; if (rd && !vis.empty()) { eye = std::make_unique<Vision>(vis, e.pool()); rd->p.vision = eye.get(); sc.vision = true; }
        const auto ses = make_session(so, e, *tok, rd.get());
        if (!e.can_share()) sc.chats = 1;
        sc.model_path = m.target; sc.n_ctx = ctx; sc.n_params = 748494643824; sc.model_size = (int64_t) e.model().file().file_bytes();
        sc.chat_template = e.model().file().has("tokenizer.chat_template") ? e.model().file().str("tokenizer.chat_template") : "";
        printf("ready in %.1f s: %.2f GB repacked, %s\n", (now_ms() - t0) / 1e3, (double) e.model().bytes / 1e9, e.card() ? (std::to_string(e.card()->bytes >> 20) + " MiB of weights on the card").c_str() : "no GPU");
        return run_server(sc, *ses, *tok);
    } catch (const std::exception & x) { fprintf(stderr, "r820d: %s\n", x.what()); return 1; }
}
