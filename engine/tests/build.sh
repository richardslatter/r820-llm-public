#!/bin/bash
# build.sh TARGET: builds on this machine (the R820's CPUs are all in use while an engine runs there; the CUDA object
# alone is compiled there, under the lock) and copies the binary. env: NV="extra nvcc flags"
cd "$(dirname "$0")/.." || exit 1
R=${R820:?set R820=user@host, the server}; D=rx/engine; mkdir -p build
ssh $R "mkdir -p ~/$D/build ~/$D/src ~/$D/tests"
[ -f build/libcudart_static.a ] || scp -q $R:/usr/lib/x86_64-linux-gnu/libcudart_static.a build/
cuda() { # source, object
  [ -f build/$2 ] && [ -z "$(find src/$1.cu src/*gpu.h src/config.h -newer build/$2)" ] && return
  rm -f build/$2
  if [ -n "$NVCC" ]; then # a copy of the R820's toolkit on this machine
    $NVCC -std=c++17 -O3 --generate-code=arch=compute_61,code=sm_61 -Xcudafe --diag_suppress=177 $NV -c src/$1.cu -o build/$2 2>&1 | grep -E 'error|warning'
  else
    rsync -a src/ $R:$D/src/ && ssh $R "cd ~/$D && flock ~/rx/lock nvcc -std=c++17 -O3 -ccbin g++-13 --generate-code=arch=compute_61,code=sm_61 -Xcudafe --diag_suppress=177 $NV -c src/$1.cu -o build/$2" 2>&1 | grep -E 'error|warning'
    scp -q $R:$D/build/$2 build/$2 && touch build/$2
  fi
  [ -f build/$2 ] || { echo "BUILD FAILED: $1.cu"; exit 1; }
}
cuda gpu gpu.o; cuda prompt prompt_cu.o
T=$1; shift
make -j12 build/$T > build/make.log 2>&1 || { grep -E 'error|Error' build/make.log; echo 'BUILD FAILED'; exit 1; }
grep warning build/make.log
rsync -a build/$T $R:$D/build/ && rsync -a --exclude ref --exclude ref_server tests/ $R:$D/tests/ || exit 1
