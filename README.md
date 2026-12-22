# r820-llm

[![Real time: a 5,721-token prompt at 232 tok/s, then decode at up to 20.5 tok/s with the MTP draft](media/r820-deepseek-demo.gif)](media/r820-deepseek-demo.mp4?raw=true)

Real time: a 5,721-token prompt at 232 tok/s, then two classes rewritten with their bugs fixed at **up to 20.5 tok/s** over 3 s (18.8 on average, 946 tokens) with the MTP draft ([MP4](media/r820-deepseek-demo.mp4?raw=true)). Recorded on the abliterated model; the standard one averages 17.8 and peaks at 20.4 on the same prompt.

DeepSeek V4.1 Flash (552B MoE) on a 2012 Dell PowerEdge R820, with no new parts.

- 4 × Xeon E5-4640 (Sandy Bridge: AVX only, no AVX2, FMA or F16C), 64 threads, 4 NUMA nodes.
- 768 GB DDR3-1333 (48 × 16 GB).
- Quadro P2200 (Pascal, 5 GB).
- Model: Unsloth's UD-Q8_K_XL of the 1214 release, with the BF16 dense weights requantised to Q6_K. The experts stay MXFP4, repacked losslessly. It runs from a RAM disk, standard or abliterated.
- Engine: [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) at `bdebfb6a` with `ik_llama/r820.patch`: an AVX1 port, a NUMA-local engine, and the GPU taking about half of every dense matmul in decode and most of the prompt work.

## Setup

Ubuntu 26.04, NVIDIA driver 580, `nvidia-cuda-toolkit` 12.4, `g++-13`, `libsimde-dev`, `ninja-build`, `cmake`. The settings are for this machine: four NUMA nodes, 64 threads, a 5 GB Pascal card.

1. `scripts/build-cuda.sh` clones ik_llama.cpp, applies the patch and builds it.
2. Download `UD-Q8_K_XL` and the DSpark draft from [unsloth/DeepSeek-V4.1-Flash-1214-GGUF](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1214-GGUF) (~516 GB; the command is in the next script).
3. `scripts/make-model.sh <download>` makes the model on a RAM disk in `/mnt/models` (~475 GiB). It is gone after a reboot. With `ABL=1` it also makes the abliterated model.
4. `tools/serve.sh` serves it on :8080: OpenAI API, web UI, tools, thinking, 1M context. `VARIANT=abl` serves the abliterated model.

The abliterated model is the refusal edit published by D-Voss in [deepseek-v4.1-flash-1214-abliterated-ara](https://huggingface.co/D-Voss/deepseek-v4.1-flash-1214-abliterated-ara) (MIT), applied to 62 dense matrices before they are requantised. It takes 8 GB more, since the experts are shared, and runs at the same speed. Perplexity on wikitext is level with the standard model (2.81 and 2.84 ± 0.24).

`system/` holds the host's settings. `grub-cmdline.txt` includes `mitigations=off`, which turns off the CPU's security mitigations: leave it out if the machine runs anything you don't trust. The power profile in the BIOS is performance, with C-states off, and a power cap left in the iDRAC cost a fifth of the speed until it was removed.

## Decode

64 threads. Each row adds one change to the row above. The rows without a draft are `llama-bench` tg32. The rows from **+ MTP draft** on are served coding answers, which vary with what the model writes; best is short or repeated code. They were measured as each change arrived, so the first starts from 11.73, not 12.3.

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
| **+ Engram projections early, GPU weights without padding, with the draft** | **12.7–13.8, best 20.6** |

## Prefill

Each row adds one change to the row above. The rows are from different tests as it got faster: 512 tokens, then wikitext in batches of 2048, then served prompts.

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
| **CPU and GPU expert work interleaved, 8-bit activations shared by a layer's experts** | **228–235** |

## What didn't work

- **512 GB at 1600 MT/s in place of 768 GB at 1333.** +2–4% decode, prompts unchanged.
- **Dense layers on the GPU through ggml's scheduler.** Each CPU↔GPU hand-off costs 100–165 µs: 13–19% slower.
- **More than ~60% of each dense matmul on the GPU.** The card becomes the slower half.
- **Faster MXFP4 expert kernels, fewer threads.** The experts already stream at the memory ceiling, ~110 GB/s.
- **Prefetching weights into L3, a VRAM expert cache.** 4% slower, and ~17% of expert reads served.
- **Pinning only the busiest experts,** to free the GPU memory the driver spends on page tables. Which are busy depends on the text: code prompts halved in speed.
- **The draft on the GPU.** 10% slower than on the CPU.
- **Longer drafts, draft trees, suffix drafts on shorter matches.** More experts to read than tokens gained.
- **4-bit dense weights, 5 of 6 experts.** +5–11%, but KLD 0.07–0.15 against 0.018.
- **Write-combined memory, prefetcher settings, a GPU overclock.** Slower, level, and locked by the driver.

## The server

![Dell PowerEdge R820 with the lid off](media/r820.jpg)
