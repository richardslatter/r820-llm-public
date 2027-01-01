# r820-llm

https://github.com/user-attachments/assets/a6b57210-ad57-4abd-82e3-a5a84b595850

Real time: an 8,164-token prompt at **315 tok/s**, then a bug fixed and three classes written back at **31.7 tok/s** on average, 33.5 over 3 s (1,433 tokens; the draft's best case) ([MP4](media/r820-deepseek-demo-top-speed.mp4?raw=true)). It opens with the result. Recorded on the abliterated model.

DeepSeek V4.1 Flash (552B MoE) on a 2012 Dell PowerEdge R820, with no new parts.

- 4 × Xeon E5-4640 (Sandy Bridge: AVX only, no AVX2, FMA or F16C), 64 threads, 4 NUMA nodes.
- 768 GB DDR3-1333 (48 × 16 GB).
- Quadro P2200 (Pascal, 5 GB).
- Model: Unsloth's UD-Q8_K_XL of the 1214 release, with the BF16 dense weights requantised to Q6_K. The experts stay MXFP4, repacked losslessly. It runs from a RAM disk, standard or abliterated.
- Engine: `r820d` ([`engine/`](engine/DESIGN.md)), written from scratch in C++20 and CUDA for this one model on this one machine: no ggml, no llama.cpp. Before it: [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) at `bdebfb6a` with `ik_llama/r820.patch`, which `tools/serve.sh` still runs.

| Served, with the draft | ik_llama.cpp | r820d |
|---|---:|---:|
| Decode, new code with thinking on, 12k context (`tools/draftbench.py`) | 14.8 | **21.7** |
| Decode, rewriting two classes (`tools/demo/prompt-inventory-classes.txt`) | 19.9 | **28.8** |
| Decode, whole 150k agent session (`tools/agentbench.py`) | 13.8 | **21.7** |
| Prefill, 5.7k tokens | 227 | **293** |
| Prefill, 30k tokens | – | **350** |
| Prefill, whole 150k agent session | 201 | **282** |

tok/s. Same output quality: top tokens equal to the old engine's in 19 of 19 places, perplexity 2.810 (old: 2.786–2.853). A prompt of about 2,048 tokens reads no faster than before. Sampled answers vary by about 3% from run to run. Up to four chats run side by side: four short ones write 20 tok/s together, reading included, and a chat alone keeps its full speed.

## Setup

Ubuntu 26.04, NVIDIA driver 580, `nvidia-cuda-toolkit` 12.4, `g++-13` (nvcc's host compiler), g++ 15, `libsimde-dev`, `ninja-build`, `cmake`. The engine is for this machine and nothing else: four NUMA nodes, 64 threads, AVX1, a 5 GB Pascal card and this model's shapes are compiled in.

1. `scripts/build-cuda.sh` clones ik_llama.cpp, applies the patch and builds it. The next script needs its sources.
2. Download `UD-Q8_K_XL`, the DSpark draft and the image encoder from [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) (~517 GB; the command is in the next script).
3. `scripts/make-model.sh <download>` makes the model on a RAM disk in `/mnt/models` (~476 GiB). It is gone after a reboot. With `ABL=1` it also makes the abliterated model.
4. `scripts/build-engine.sh` builds `r820d`, on the server.
5. `engine/start.sh` serves it on :8080: OpenAI chat completions and responses, Anthropic messages, web UI, tools, thinking, images, 1M context, up to four chats side by side. There is no key, so keep it on a network you trust. Pages of other web sites are refused unless `--allow-origin` lists them. `VARIANT=abl` serves the abliterated model.

The abliterated model is the refusal edit published by D-Voss in [deepseek-v4.1-flash-1214-abliterated-ara](https://huggingface.co/D-Voss/deepseek-v4.1-flash-1214-abliterated-ara) (MIT), applied to 62 dense matrices before they are requantised. It takes 8 GB more, since the experts are shared, and runs at the same speed. Perplexity on wikitext is level with the standard model (2.81 and 2.84 ± 0.24).

`system/` holds the host's settings. `grub-cmdline.txt` includes `mitigations=off`, which turns off the CPU's security mitigations: leave it out if the machine runs anything you don't trust. `sbin/nvidia-match.sh`, run as root before the server starts, loads the driver module again when an update has replaced its files, without a reboot that would empty the RAM disk. The power profile in the BIOS is performance (C-states make no difference), and a power cap left in the iDRAC cost a fifth of the speed until it was removed.

## Decode

64 threads. Each row adds one change to the row above; all but the last four are llama.cpp and ik_llama.cpp. The rows without a draft are `llama-bench` tg32. The rows from **+ MTP draft** on are served coding answers, which vary with what the model writes; best is short or repeated code. They were measured as each change arrived, so the first starts from 11.73, not 12.3.

| Change | tok/s |
|---|---:|
| Stock llama.cpp, model as downloaded (BF16 dense) | 0.43 |
| Dense weights BF16 → Q8_0 | 1.22 |
| Server power limits removed | 1.58 |
| ik_llama.cpp ported to AVX1 | 2.60 |
| NUMA-local engine: threads pinned per node, each weight's row quarters on their node | 3.27 |
| Native 128-bit matmul kernels | 3.90 |
| Two-level NUMA barrier, even split for small matmuls | 5.08 |
| NUMA-local output projection, Engram projections placed, exact fp16 without F16C, split norms | 5.94 |
| Dense weights Q8_0 → Q6_K with its own kernel, lazy K/V concat | 6.68 |
| Half of every dense matmul and the shared expert on the GPU (persistent kernel polling pinned memory) | 8.29 |
| Allocator plans kept per graph shape, router in Q8_0, activations quantised into the GPU's pinned buffer | 9.41 |
| One decode graph reused every token, router and hyper-connection steps as one node each | 9.95 |
| GPU weight loads kept in flight, attention inside each node, Q and K/V projections as one weight | 11.19 |
| Plans and attention's K rows kept between tokens, 16-byte GPU transfers | 11.73 |
| Faster Q6_K GPU kernel (~160 GB/s of 200) | 11.81 |
| Experts repacked with 2-bit scale codes: 4% fewer bytes to read | 11.90 |
| Engram projections on the GPU while the CPU reads experts, expert rows in turns across a socket's threads, Engram table mapped at load | 12.09 |
| **GPU weights without padding, larger GPU shares in the room that frees** | **12.3** |
| **+ MTP draft** (DSpark), 5 tokens a round, sharing the model's sampling noise | 12.2 |
| + Draft checked in batches with their own AVX1 kernels, its Markov head on all threads | 13.4 |
| + Indexer's top-k on the GPU, the draft stops where its confidence head says it no longer pays | 13.6, best 16.8 |
| + Suffix drafting: 7 tokens a round once 14 repeat the conversation | 13.3, best 18.1 |
| + Block verification keeps more of each draft; packed experts | 13.1, best 18.3 |
| + Engram projections early, GPU weights without padding, with the draft | 12.7–13.8, best 20.6 |
| + Indexer and part of batch attention in the persistent GPU kernel, activations over all four nodes | +7.8% at 10k, best 21.7 |
| `r820d`: whole attention head groups on the GPU instead of half of every matmul, no graph, draft features from the right layers, up to 8 tokens a step | 18.9, best 25.7 |
| + Index search and queries at the same time, faster attention and search kernels on the card, 0.70 of the output head there, a draft that ends sooner | 19.8, best 26.8 |
| + Part of the experts' rows read through the neighbour sockets' idle request slots, prefetches in the kernels, two memory controller settings: same bits | +4% on replayed agent chats, best 29.5 |
| **+ Copied text in steps of 16 tokens, stricter copies, a tool call's fixed text predicted, a sixth drafted token after a draft that stood whole** | **+1–2% on replayed agent chats, 21.7, best 33.5** |

Without a draft `r820d` runs at 12.9 (800-token context). At 150k context with the draft, decode holds 18–22 tok/s (65–84 tokens an answer, so rough; the old engine: 13.1–14.7).

## Prefill

Each row adds one change to the row above; all but the last are llama.cpp and ik_llama.cpp. The rows are from different tests as it got faster: 512 tokens, then wikitext in batches of 2048, then served prompts.

| Change | tok/s |
|---|---:|
| Stock llama.cpp, model as downloaded | 4.2 |
| ik_llama.cpp, NUMA-local engine, CPU only | 10.6 |
| Batched AVX1 kernels for the MXFP4 experts and Q6_K dense | 23.9 |
| Prompt attention on the GPU as gathered GEMMs, dense weights pinned for uploads | 41.9 |
| The busiest experts of each batch on the GPU while the CPU does the rest | 62.7 |
| Experts' GPU output kept on the device, next layer's experts uploaded early, 2048-token batches | 85.6 |
| dp4a GPU kernels for matmuls and attention, shared expert on the GPU | 114.2 |
| Int8 softmax output, early Engram gathers, a prior for which experts are busy | 127.6 |
| Decoder replay: layers 21–39 only on a prompt's last 256 tokens | 189–198 |
| Sparse dp4a attention and indexer, PCIe read requests of 4096 bytes | 212 |
| CPU and GPU expert work interleaved, 8-bit activations shared by a layer's experts | 228–235 |
| **`r820d`: two batches in flight, experts streamed through a small pinned ring, new CPU expert kernel** | **282–350** |

At 93k–150k context, prefill holds 302 tok/s (the old engine: 200); a single prompt of 151k tokens reads at 317. `r820d` runs the decoder layers on up to the last 1024 tokens of a prompt instead of 256: 256 cost about 0.01–0.02 nll on the first tokens of an answer, 1024 costs nothing measurable.

## Images

`r820d` reads PNG, JPEG, WebP, GIF and BMP pictures, as base64 or http(s) URLs, in chat completions, responses and messages (in tool results too) and in its web page. The encoder is the model's own (Unsloth's `mmproj-BF16.gguf`, in `/mnt/models/vision/`). It runs on the P2200 in the workspace prompts already use, so text chats lose nothing: same speed, same output within a run's own noise.

| A code screenshot at | Tokens | First word after | Next question |
|---|---:|---:|---:|
| 640 × 480 | 219 | 4.4 s | 0.4 s |
| 1024 × 768 | 509 | 6.8 s | 0.4 s |
| 1280 × 720 | 591 | 7.8 s | 0.4 s |
| 1920 × 1080 and larger | 981 | 11.7–12.7 s | 0.4 s |

New chats; about half the wait is the encoder. A picture is encoded once: later turns find it in the conversation like text.

Read right: 56 of 56 table cells, five of five bar heights, 24 numbers on 24 pictures, a 38-line code screenshot to 99.9% of its characters. Answers differ from those with a full-precision encoder by KLD 0.010; the published code, which runs in BF16, by 0.012. The picture reaches the encoder bit for bit as in the published preprocessing (own decoders and resize, equal to Pillow on 3,760 files), except that see-through pictures are put on a background instead of losing what is black.

## What didn't work

- **512 GB at 1600 MT/s in place of 768 GB at 1333.** +2–4% decode, prompts unchanged.
- **Dense layers on the GPU through ggml's scheduler.** Each CPU↔GPU hand-off costs 100–165 µs: 13–19% slower.
- **More than ~60% of each dense matmul on the GPU.** The card becomes the slower half.
- **Faster MXFP4 expert kernels, fewer threads.** The experts already stream at the memory ceiling, ~110 GB/s.
- **Prefetching weights into L3, a VRAM expert cache.** 4% slower, and ~17% of expert reads served.
- **Pinning only the busiest experts,** to free the GPU memory the driver spends on page tables. Which are busy depends on the text: code prompts halved in speed.
- **The draft on the GPU.** 10% slower than on the CPU.
- **Longer drafts, draft trees, suffix drafts on shorter matches.** More experts to read than tokens gained.
- **In `r820d`: draft trees, tokens a grammar forces, copies from matches under 20 tokens, draft limits that follow the speed.** One more token in a step costs about 30 ms of expert reads, so it has to stand about half the time.
- **Another draft model (DSpine2, blocks of 8).** Replayed in whole rounds, at best: code +1.3%, edits +1.4%, prose -0.3%, JSON -1.2%.
- **Dropping drafted tokens half-way through the layers, correcting the draft's output with a small trained layer.** +0.3% at best, and nothing.
- **4-bit dense weights, 5 of 6 experts.** +5–11%, but KLD 0.07–0.15 against 0.018.
- **Write-combined memory, prefetcher settings, a GPU overclock.** Slower, level, and locked by the driver.

## The server

![Dell PowerEdge R820 with the lid off](media/r820.jpg)
