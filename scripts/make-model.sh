#!/bin/bash
# [ABL=1] make-model.sh SRC: the model on a RAM disk, from Unsloth's files. Run scripts/build-cuda.sh first.
#   SRC: UD-Q8_K_XL's nine shards, dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf and mmproj-BF16.gguf of unsloth/DeepSeek-V4.1-Flash-1214-GGUF, in one directory:
#     hf download unsloth/DeepSeek-V4.1-Flash-1214-GGUF --include 'UD-Q8_K_XL/*' 'dspark-*Q8_0.gguf' mmproj-BF16.gguf --local-dir dl && mv dl/UD-Q8_K_XL/* dl/
# - Shards 2-7, the experts: repacked losslessly, 4% fewer bytes to read. Each is decoded again and compared with its input.
# - Shard 9, the BF16 dense weights: Q6_K, with mainline llama.cpp's quantiser (ML; cloned and built if missing).
# - The draft (DSpark): dense weights in Q6_K, and three keys ik_llama.cpp asks for.
# - The image encoder (mmproj): as it is; r820d only.
# - ABL=1: also the abliterated model, in dq6k-abl. It differs in shard 9 only: the refusal edit published in
#   D-Voss/deepseek-v4.1-flash-1214-abliterated-ara (MIT), on 62 dense matrices before they become Q6_K. Needs python3-numpy.
# It takes ~475 GiB of a 560 GiB RAM disk, which is empty again after a reboot.
set -e
SRC=$(realpath "$1")
D=${D:-/mnt/models}
IK=${IK:-$HOME/src/ik_llama.cpp}
ML=${ML:-$HOME/src/llama.cpp}
MLB=${MLB:-$ML/build/bin}
N=DeepSeek-V4.1-Flash-1214-UD-Q8_K_XL
DS=dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
cd "$(dirname "$0")/.."

# huge=never: a socket's share of an expert (1.6 MB) is smaller than a 2 MB page
if [ "$D" = /mnt/models ] && ! mountpoint -q $D; then
    sudo mkdir -p $D
    sudo mount -t tmpfs -o size=560G,mpol=interleave,huge=never,uid=$(id -u),gid=$(id -g),mode=0755 tmpfs $D
fi
mkdir -p $D/dq6k $D/dspark $D/vision

if [ ! -e $MLB/libggml-base.so ]; then
    if [ ! -d $ML ]; then
        git clone https://github.com/ggml-org/llama.cpp $ML && git -C $ML checkout -q f7c01c5226cac1de1052c17920ff38cdefea0ae6
    fi
    cmake -S $ML -B $ML/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF && cmake --build $ML/build -j --target ggml-base
fi
gcc -O2 -march=native -fopenmp -I$ML/ggml/include tools/requant_shard.c -o requant_shard -L$MLB -lggml-base -Wl,-rpath,$MLB
g++ -O3 -march=native -std=c++17 -pthread -I$IK/ggml/src tools/pack_experts.cpp -o pack_experts

for i in ${SHARDS:-1 2 3 4 5 6 7 8 9}; do
    f=$N-0000$i-of-00009.gguf; t=$D/dq6k/.part
    [ -e $D/dq6k/$f ] && continue
    rm -f $t
    case $i in
        1|8) cp "$SRC"/$f $t;;
        9)   ./requant_shard "$SRC"/$f $t q6_K token_embd.weight=keep;;
        *)   ./pack_experts "$SRC"/$f $t;;
    esac
    mv $t $D/dq6k/$f
done

if [ ! -e $D/dspark/dspark-1214-ik-q6k.gguf ]; then
    python3 tools/gguf_set_kv.py "$SRC"/$DS $D/dspark/.keys dflash.attention.indexer.head_count=u32:32 \
        dflash.attention.indexer.key_length=u32:128 dflash.attention.indexer.top_k=u32:512
    ./requant_shard $D/dspark/.keys $D/dspark/.part keep attn_output_a=q6_K attn_output_b=q6_K attn_q_a=q6_K attn_q_b=q6_K \
        ffn_gate_shexp=q6_K ffn_down_shexp=q6_K ffn_up_shexp=q6_K fc.weight=q6_K
    mv $D/dspark/.part $D/dspark/dspark-1214-ik-q6k.gguf
    rm $D/dspark/.keys
fi

[ -e $D/vision/mmproj-BF16.gguf ] || [ ! -e "$SRC"/mmproj-BF16.gguf ] || cp "$SRC"/mmproj-BF16.gguf $D/vision/

if [ -n "$ABL" ] && [ ! -e $D/dq6k-abl/$N-00009-of-00009.gguf ]; then
    HF=https://huggingface.co/D-Voss/deepseek-v4.1-flash-1214-abliterated-ara/resolve/main/repro
    T=$(mktemp -d)
    curl -fsSL -o $T/basis.npy $HF/ara_basis_k8.npy
    curl -fsSL -o $T/strengths.json $HF/trial_03_strengths.json
    python3 tools/ablit_edit.py $T/basis.npy $T/strengths.json $T/edit.bin
    g++ -O3 -march=native -std=c++17 -fopenmp tools/project_shard.cpp -o project_shard
    mkdir -p $D/dq6k-abl
    rm -f $D/dq6k-abl/.edited $D/dq6k-abl/.part
    ./project_shard "$SRC"/$N-00009-of-00009.gguf $T/edit.bin $D/dq6k-abl/.edited
    ./requant_shard $D/dq6k-abl/.edited $D/dq6k-abl/.part q6_K token_embd.weight=keep
    rm -r $D/dq6k-abl/.edited $T
    ln -f $D/dq6k/$N-0000[1-8]-of-00009.gguf $D/dq6k-abl/
    mv $D/dq6k-abl/.part $D/dq6k-abl/$N-00009-of-00009.gguf
fi
