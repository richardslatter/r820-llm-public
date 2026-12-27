#!/bin/bash
# build-engine.sh: engine/build/r820d, on the server itself. Needs g++ 15, nvcc 12.4 and g++-13, its host compiler.
set -e
cd "$(dirname "$0")/../engine"
mkdir -p build
cp /usr/lib/x86_64-linux-gnu/libcudart_static.a build/
nv() { nvcc -std=c++17 -O3 -ccbin g++-13 --generate-code=arch=compute_61,code=sm_61 -Xcudafe --diag_suppress=177 -c src/$1.cu -o build/$2; }
nv gpu gpu.o
nv prompt prompt_cu.o
make -j "$(nproc)" build/r820d
