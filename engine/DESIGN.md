# r820d: one engine for one model on one machine

DeepSeek V4.1 Flash 1214 on the R820 (4 × E5-4640, AVX1 only, 64 threads, 4 NUMA nodes, 768 GB; Quadro P2200, sm_61, 5 GB). No ggml, no llama.cpp, no graph: the forward pass is code. Up to four conversations at a time. Shapes are compile-time constants (`src/config.h`).

No third-party code beyond libc, libstdc++, pthreads, zlib (not needed so far) and CUDA 12.4. C++20, namespace `rx`. CPU code: g++-15, `-O3 -march=sandybridge`. CUDA: nvcc 12.4, host compiler g++-13, `sm_61`. The two meet at plain C structs (`src/gpu.h`).

## Files read
- Target: `/mnt/models/dq6k/…-0000N-of-00009.gguf` (`VARIANT=abl`: `dq6k-abl`), on tmpfs, pages already on their nodes. Mapped `MAP_SHARED`, never copied for the experts and the Engram table.
- Draft: `/mnt/models/dspark/dspark-1214-ik-q6k.gguf`.
- Image encoder: `/mnt/models/vision/mmproj-BF16.gguf` (Unsloth's; the weights equal the published ones).

| Tensor | GGUF type | Layout |
|---|---|---|
| experts, target | 354 MXFP4_P | matrix = 4 quarters of its rows, one per node. Packed quarter: rows back to back, unused bytes, 16-byte mark. Row of n: 4 exponent bytes, n/128 code bytes (2 bits per 32 weights), pad to 16, n/2 nibble bytes. Unpacked quarter: MXFP4 rows |
| experts, draft | 39 MXFP4 | per 32 weights: exponent byte, 16 bytes of nibbles (low nibble = weights 0–15, high = 16–31) |
| dense | 14 Q6_K | per 256: ql[128], qh[64], int8 scales[16], fp16 d (210 bytes) |
| `attn_kv` of the draft | 8 Q8_0 | per 32: fp16 d, int8[32] |
| `token_embd`, `markov_w1/w2` | 30 BF16 | |
| Engram table | 43 MXFP8 | per 32: exponent byte, 32 E4M3 bytes (33 bytes) |
| router, hyper-connections, norms, biases, sinks, `engram_gate`, `conf_proj` | 0 F32 | |

MXFP4 value = `{0,1,2,3,4,6,8,12,-0,-1,-2,-3,-4,-6,-8,-12}[nibble] * 0.5 * 2^(e-127)`. GGUF shapes are `ne0 × ne1`: ne0 inputs, ne1 outputs (rows of ne0 weights).

## The model
`E=5120` width, `S=4` streams, `H=64` heads of `D=512` (K = V, one KV head), rope on the **last** 64 of the 512 dims (pairs `(448+2i, 449+2i)`).

rms_norm(x, w) = x / sqrt(mean(x²) + 1e-20) · w.

**Rope.** `theta_i = pos · base^(-2i/64)`, i = 0..31. Layers 0, 1 and the draft: base 10000, no scaling. Layers 2–39, compressed rows and the indexer: base 160000, YaRN with `freq_scale` 1/16, orig ctx 65536, beta 32/1: `theta = theta·(fs·(1-r) + r)`, `r = 1 - clamp((i - lo)/max(.001, hi-lo), 0, 1)`, `lo = floor(dim(32))`, `hi = ceil(dim(1))`, `dim(b) = 64·ln(65536/(2πb))/(2·ln 160000)`. Magnitude 1. x0' = x0·c − x1·s, x1' = x0·s + x1·c. The attention output is rotated back (sin negated) per head at the query's position.

**State.** `R[S][E]` per token, all four streams = the token embedding. `pre` = {1,0,0,0} before layer 0.

**A sublayer** (attention, then FFN; 80 in all), lagged hyper-connections:
1. `x = Σ_j pre_prev[j]·R[j]`; `pre_prev` is the mix made by the previous sublayer.
2. `m = fn · rms_norm(flat R)` (24 outputs of 20480 inputs, no weight in the norm). `pre[i] = sigmoid(m[i]·scale[0]+base[i]) + 1e-6`; `post[i] = 2·sigmoid(m[4+i]·scale[1]+base[4+i])`; `C = m[8..23]·scale[2]+base[8..]`, 4×4 row-major, softmax per row + 1e-6, columns divided by (sum+1e-6), then 19 × (rows, then columns) the same way.
3. `y = sublayer(rms_norm(x, w))`.
4. `R'[i] = post[i]·y + Σ_j C[j·4+i]·R[j]`.

Output: `x = Σ pre_last[j]·R[j]`, rms_norm(`output_norm`), `output.weight`.

**Attention, layer l.** `qr = rms_norm(q_a·x, q_a_norm)` (1280). `q = q_b·qr` (64×512), rope. `kv = rms_norm(attn_kv·x, kv_a_norm)` (512), rope: the window's row for this token. Score `q·k/sqrt(512)`, softmax with one extra logit `sinks[h]` whose value is 0. Rows seen by the query at pos p: window rows p−127…p of this layer, plus compressed rows (below). Output per head rotated back; `wo_a`: 8 groups of 8 heads, each 4096 → 1024 (rows g·1024… of the 8192-row matrix); `wo_b`: 8192 → 5120.

**Compressed rows.** Layers 2–19 pool 2 tokens a row, sources 2, 8, 14; layers 20–39 one token a row, source 20. A source computes `s = attn_compressor_kv·x`, `g = attn_compressor_gate·x` for every token; row b covers tokens r·b … r·b+r−1: `row = Σ softmax_t(g)·s` per dim (ratio 1: `s`), rms_norm(`compressor_norm`); its index key `ik = rms_norm(indexer.attn_k·row, k_norm)` (128), before rope; then rope at position r·b (first token of the group) for the row (last 64 of 512) and for the key (last 64 of 128), YaRN base. A query at p sees rows b < (p+1)/r of its layer's source (2–7: 2, 8–13: 8, 14–19: 14, 20–39: 20).

**Indexer** (layers 2, 8, 14, 20, 24, 28, 32, 36; the layers after one reuse its pick). `iq = indexer.attn_q_b·qr` → 32 heads × 128, rope at p (YaRN base); `w = indexer.proj·x / sqrt(128·32)` (32). Score of row b = `Σ_h w[h]·relu(iq[h]·ik[b])` over the keys of the layer's **source**. The 512 best visible rows; with fewer visible rows than that, all of them. Two levels over 16,384 tokens: layer 20 also ranks aligned blocks of 8 rows by their best score, the newest block first, and layers 24, 28, 32 and 36 pick only inside its 2,048 best blocks. (The old engine rotates q and k by the same Hadamard matrix first: same dot products, not needed.)

**FFN.** Router `p = sqrt(softplus(gate_inp·x))` (384), pick the 6 largest of `p + exp_probs_b` (a picture's tokens: `exp_probs_b_vl`; ties: lower id), weights `p_e / Σp · 1.5`. Expert: `down · (silu(min(gate·x, 10)) · clamp(up·x, ±10))`. Shared expert the same with its own three matrices, weight 1. Sum.

**Engram**, layers 1 and 14, before the attention sublayer. Token ids through `token_map`; `ctx[0]` = this token, `ctx[s]` = s tokens back, pad (= token_map[2]) before the start and, after an image token, from there back. `roll = ctx[0]·mult[0]`; for s = 1..3: `roll ^= ctx[s]·mult[s]` (u64), 8 heads: `row = roll % prime[b] + offset[b]`, b = (s−1)·8+h. 24 rows × 256 = 6144 inputs. `kv = engram_kv·emb` = 4 keys of 5120 and one value. Per stream j: `k = rms_norm(key_j)·gate_w_j`, `q = rms_norm(R[j])` (no weight), `s = Σ k·q / sqrt(5120)`, `gate = sigmoid(sign(s)·sqrt(max(|s|,1e-6)))` (0 for the image token), `R[j] += gate·value`.

**Decoder replay.** Only the end of a prompt needs layers 20–39: a layer's rows matter as far back as the 128-token windows of the layers after it reach. Layer l makes rows for its last min(K, 128·(40−l) + 32) tokens, K = 1024; the source rows and index keys of layer 20 are made for every token. The old engine ran 256 tokens in every layer, which cost +0.010 to +0.023 nll on the first tokens after a prompt (paired, 903 and 963 tokens); K = 1024 is within the noise of running everything (+0.001 ± 0.003).

**DSpark draft.** 3 layers, block of 5, 128 experts, 3 used, base-10000 rope, no compression, window 128. Features per target token: mean over the 4 streams after layers 36, 37, 38 (15360; the file's `target_layers` 37, 38, 39 count from 1) → `fc` → rms_norm(`enc.output_norm`) → per layer `kv = rms_norm(attn_kv·f, kv_a_norm)`, rope at the token's position: context rows. Query block: last accepted token, then 4 × noise token (128799), positions p+1…; rows of the block see the 128 context rows and all rows of the block. After 3 layers collapse (`pre_last`), h = the hidden state; base logits = output(rms_norm(h, draft's `output_norm`)) with the target's `output.weight` and `token_embd`. Then left to right: `logits_i += markov_w2·markov_w1[prev]`, token = argmax with the target's noise; confidence_i = sigmoid(`conf_proj`·[h_i ; markov_w1[prev]]). Cut where the running product falls under 0.56, 0.52, 0.48, 0.48, 0.48. After a draft that stood whole, one chat alone drafts a sixth token (limit 0.62); the first five places do not see it, so they stay as they were.

**Before the draft** a round tries, in this order: the rest of a tool call's fixed text, as far as the last four such frames agree (`Frames`; also behind a sure draft); a copy of earlier text (`Suffix`): 20 equal tokens, 7 at once, 15 from 40 on, only as far as every source with 12 equal tokens agrees. Over all saved chats this rule is 1.6% faster than copying from 14 equal tokens (simulated); a whole file copied word for word is 0.7% slower.

## Decode: heads, not matmuls
The old engine splits every dense matmul between CPU and GPU and joins the halves each time. Here the GPU owns whole **head groups**: `wo_a` is block-diagonal in groups of 8 heads and `wo_b` is a sum over groups, so a group runs from the query to its share of the output with nothing exchanged. Both sides compute `qr` and `kv` from the same activation.
- Up: the activation of the sublayer (and the 512 picks where the index layer's score ran on the other side). Down: one 5120-vector per token.
- GPU: `ngl[l]` of 8 groups (about 5), the shared expert, the indexer score, Engram projections, part of the output head. CPU: the other groups, the routed experts, the rest.
- Expert rows: a node's quarter comes in four parts, 480 + 3 × 32 rows of up and gate, 1088 + 3 × 64 of down. 13 of its threads take the first part from a shared counter; the others belong to one thread of each other node, on its own free request slots. Which node reads a line never changes, whatever the size of the step: a split that depends on the step made steps of 4 and 6 tokens 9–10% slower, likely because these CPUs note in memory which sockets may hold a line. The sums are the same bits as with local threads alone.
- Experts and everything else on the CPU: rows by node, threads own fixed column slices (80 floats) of every 5120-vector, `R` is never gathered.
- The norm is a scalar: activations are quantised before the reduction that yields it and the scalar is applied to the results.

## Prompts
Two waves of up to 2048 tokens are in flight (from 280 tokens on; under 40, decode steps). The card runs everything but part of the routed experts: they stream to it through a small pinned ring (pinning all of them would take 540 MiB of the card), most used first; the CPU takes those the card has no time for while the card is on the other wave. The workspace lies over the decode weights, which go back when the logits are ready.
- A wave never holds more than 2048 tokens: every host buffer has that size.
- `alive` is asked once a layer. A read that is left leaves the windows unfinished (`broken`): the session goes back to its last snapshot.

## Pictures
A file becomes pixels (`image.cpp`, bit for bit what Pillow gives), then a grid of 14 × 14 patches, padded and resized as in the model's own preprocessing (`picture_grid`): at least 544² pixels, at most 1,024 tokens. 3 × 3 patches make a token; the prompt holds `start, (tokens of a line, line end) per line, end`. Their rows replace `token_embd`; they take no part in an Engram n-gram and have their own router bias. The draft and the decode steps never see one: any read with a picture in it goes through the prompt path.

- **Ids.** A picture's places hold negative ids made from its file's hash and the place, so prefix reuse, snapshots, saved chats and the shelf work as for text, and two pictures of one size differ. The last 512 pictures stay in memory with their rows.
- **Encoder.** 32 layers, width 1024, 16 heads, full attention over up to 9,216 patches, 2D rope (16 pairs by line, 16 by column), silu GLU of 2816; norm, 9 patches side by side, two matrices with gelu between. It runs in the prompt's workspace before the read (`Prompt::look`), a layer at a time; `pg_end` puts the decode weights back once for both.
- **Precision.** Int8 with a scale per 32 values, activations in two passes (high and low byte, 15 bits), attention weights in 8 bits. Its rows are 1.5–3.7% from FP32's; the published code, which runs in BF16, is 2.2–4.4% away on the same pictures. Single int8 activations: 3.8–6.7%.
- **Attention.** 128 queries of a head stay in shared memory while all patches pass by: scores, `exp`, 8 bits, times V. The score table never reaches the card's memory (it would be 340 MB a head).
- Three things differ from the published preprocessing on purpose. A JPEG is turned upright by its Exif orientation. Grey of 16 bits keeps its high byte (Pillow clips it, which turns nearly everything white). See-through pictures lie on white, or on black when what shows is light: the published code drops the alpha channel, and black text on nothing becomes black on black.

## Conversations
Compressed rows and keys are append-only, so a snapshot is the windows alone (5 MB) and a chat switch swaps pointers. Snapshots: one token before a prompt's end (the next turn differs from `<think>` on), at an answer's end, at a system prompt's end (that one goes to disk too), after every pair of waves. One taken inside a prompt has no decoder windows and serves only when K tokens or more follow it.

A harness that sends its own `<system-reminder>` messages after a chat's first words has them put before those words: they are the same in every chat, so all but the last one (the time) is kept with the system prompt, on disk too. A new chat then reads the time and the words alone.

## Several chats
What belongs to a running chat is a `Lane`: its rows, windows, pooling inputs, features and what the card holds of them. A step takes up to 20 tokens of up to four lanes, at most 8 of one; everything that looks at positions runs per lane, everything else per token. Four chats write 25-45% more together than one alone (experts met by two of them are read once, and the fixed part of a step is shared). The drafts of several chats are made in one pass too.
- **The card has two layouts.** For one chat it is as before. For several, their windows, a pool and buffers for 20 tokens lie over the last part of the output head, whose rows the CPU takes meanwhile (`Engine::share`, 10 ms back). One chat alone always gets the first layout, and the same bits as without lanes.
- **Fibers.** A request runs on a stack of its own (`fiber.h`) and yields where it needs a step, a draft or a turn to read; `Live::pump` gathers what waits. A step with too many tokens cuts the longest drafts.
- **Reading** goes first, the shortest prompt before longer ones, but after a read the writers get half its time. A long prompt makes a break after a pair of waves when someone waits: the decoder layers run only at its end, so a break costs under a second. Prompts of 40 to 1,024 tokens that wait at the same time are read in one pair of waves with all layers for all tokens (`Prompt::read_many`): four of 220 to 500 tokens in 10.0 s for 18.3.
- **One chat comes first.** Nothing here may cost a chat that runs alone speed or bits; `q6_wide` in `gpu.cu` is apart for that reason. It gains too: copied text goes in steps of 16 tokens (`SOLO_STEP`, as two parts of one lane), about 32.3 tok/s for 29.5.
- **What did not help:** half as large slices of a long prompt (pauses of 7 s for 11, but everything done later), and letting the card take the busiest experts of a shared step. While the CPU reads at full speed the card gets 4-5 GB/s of its 11 and slows the CPU by 8%: they share the sockets' request slots.

## Placement
Thread t runs on CPU t; node = t % 4. Node-local thread index = t / 4. Dense weights are repacked at load into anonymous memory on their nodes.

## Rules
- Exactness gates: each kernel against a scalar double reference; each layer against dumps of the old engine; perplexity and KLD on wikitext; served tests. Speed gates last.
- No attribution lines, no vendor names in code or commits.
