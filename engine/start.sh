#!/bin/bash
# start.sh: DeepSeek-V4.1-Flash-1214 with tools, thinking and images on :8080 (all interfaces, no key), 1M context.
# VARIANT=abl: the abliterated model. DRAFT= (empty): no draft. CTX: context size. Options are passed on.
D=$(dirname "$(readlink -f "$0")")
M=${MODEL_DIR:-/mnt/models/dq6k${VARIANT:+-$VARIANT}}
# read system prompts are kept here between runs, apart for each model
P=${PREFIX_CACHE_DIR:-$HOME/.cache/r820d/$(basename "$M")}
mkdir -p "$P"
V=${VISION-/mnt/models/vision/mmproj-BF16.gguf}; [ -f "$V" ] || V= # without it the server runs, and refuses images
exec "$D/build/r820d" --model "$M/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf" \
  --draft "${DRAFT-/mnt/models/dspark/dspark-1214-ik-q6k.gguf}" --vision "$V" --prior "$D/../tools/moe_prior_wiki_train.txt" \
  --prefix-dir "$P" --ctx "${CTX:-1048576}" --port "${PORT:-8080}" "$@"
