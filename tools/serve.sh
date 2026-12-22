#!/bin/bash
# serve.sh: DeepSeek-V4.1-Flash-1214 with tools and thinking, OpenAI API and web UI on :8080 (all interfaces, no key), 1M context.
# VARIANT=abl: the abliterated model. DRAFT= (empty): no draft. CTX: context size. The first start moves every weight to its socket's memory and takes longer.
cd "$(dirname "$0")"
MODEL_DIR=${MODEL_DIR:-/mnt/models/dq6k${VARIANT:+-$VARIANT}}
DRAFT=${DRAFT-/mnt/models/dspark/dspark-1214-ik-q6k.gguf}
IK=${IK:-$HOME/src/ik_llama.cpp}
# read system prompts are kept here between runs, apart for each model
PREFIX_CACHE_DIR=${PREFIX_CACHE_DIR:-$HOME/.cache/r820-llm/$(basename "$MODEL_DIR")}
mkdir -p "$PREFIX_CACHE_DIR"
exec env GGML_NUMA_BLOCKED=1 GGML_NUMA_PLACE=1 GGML_CUDA_PIN_MAX_GB=60 LLAMA_OT_CPU_MMAP=1 LLAMA_F32_Q8=ffn_gate_inp \
  GGML_DENSE_GPU=1 GGML_DENSE_GPU_Q8=1 GGML_VRAM_SWITCH=1 GGML_DENSE_GPU_RESERVE_MB=${RESERVE:-160} GGML_DENSE_GPU_FRAC=0.55 GGML_DENSE_GPU_FRACS=${FRACS:-fc.weight:0,indexer.attn_q_b:0.78,output.weight:0.60,attn_q_b:0.57,attn_output_b:0.56,attn_output_a:0.54,attn_qkv_a:0.57,engram_kv:0.62} \
  GGML_CUDA_DISABLE_GRAPHS=1 GGML_EXP_DYN=0 LLAMA_SHEXP_DECODE_FIRST=0 GGML_HB_GLOBAL_NODE=1 GGML_PLAN_CACHE=3 GGML_MP=32 GGML_ROUTE_SOLO=1 GGML_QSPLIT=2 GGML_Q1_NODE=7 GGML_EXP_TURNS=4 LLAMA_ENGRAM_MAP=8 \
  GGML_MOE_GPU_PRIOR=${PRIOR:-$PWD/moe_prior_wiki_train.txt} LLAMA_SMALL_UBATCH=8 LLAMA_CTX_RESERVE=${LLAMA_CTX_RESERVE:-131072} LLAMA_SPEC_GATE=${LLAMA_SPEC_GATE:-0} \
  LLAMA_SPEC_COUPLE=${LLAMA_SPEC_COUPLE:-1} LLAMA_DSPARK_CONF_CUM=1 LLAMA_DSPARK_CONF_MIN=${LLAMA_DSPARK_CONF_MIN:-0.50} LLAMA_DSPARK_CONF_TH=${LLAMA_DSPARK_CONF_TH:-0.50,0.45,0.42,0.40,0.38} \
  LLAMA_PREFIX_CACHE_DIR=$PREFIX_CACHE_DIR \
  ${BIN:-$IK/build-cuda/bin}/llama-server -m "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf" \
  -t 64 --numa distribute -fa on -ngl 0 -ngld 0 -cuda offload-batch-size=64 -b 2048 -ub 2048 -ctx-ckpt-t 0 --swa-compress --dsv41-replay-keep 256 \
  ${DRAFT:+-md $DRAFT --spec-type suffix:${SSPEC:-n_max=7,n_min=5,suffix_min_match_len=14} --spec-type dspark:${DSPEC:-n_max=5,p_min=0}} \
  -c ${CTX:-1048576} -np 1 --cache-ram 65536 --jinja --parallel-tool-calls --chat-template-file chat_template.jinja --reasoning-format deepseek \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 -to 7200 --host 0.0.0.0 --port ${PORT:-8080} -a deepseek-v4.1-flash-1214 "$@"
