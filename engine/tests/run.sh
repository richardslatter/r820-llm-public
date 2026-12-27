#!/bin/bash
# run.sh TARGET ARGS...: builds (build.sh) and runs a test on the R820, one at a time (lock). It is given the model's path first.
# env: ENVS="A=1 B=2" for the program, LIMIT=seconds
cd "$(dirname "$0")/.." || exit 1
T=$1; shift
tests/build.sh $T || exit 1
R=${R820:?set R820=user@host, the server}; D=rx/engine
ssh $R "cd ~/$D; M=${MODEL_DIR:-/mnt/models/dq6k}/DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL-00001-of-00009.gguf; flock ~/rx/lock env $ENVS timeout ${LIMIT:-90} stdbuf -oL ./build/$T \$M $*; echo rc=\$?"
