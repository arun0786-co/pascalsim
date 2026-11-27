#!/bin/sh
# Compile the vendored kernels to PTX for sm_61 with clang's NVPTX backend.
# PTX 8.4 is what CUDA 12.4 emits. libdevice supplies expf, tanhf and logf.
# The higher unroll threshold makes clang fully unroll the register-blocked
# matmuls' fixed-size loops, as nvcc does; without it the 2d kernel keeps its
# 8 x 8 accumulators in local memory (nvcc keeps them in 120 registers). It
# changes only the three blocked matmul kernels.
# The result is committed (ptx/clang/kernels.ptx), so the simulator does not
# need LLVM or CUDA to run.
set -e
CLANG=${CLANG:-/opt/homebrew/opt/llvm/bin/clang}
[ -f build/libdevice.10.bc ] || sh cuda/fetch_libdevice.sh
mkdir -p ptx/clang
"$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_61 -nocudainc -nocudalib -O3 -S \
    -Xclang -target-feature -Xclang +ptx84 -mllvm -unroll-threshold=1000 \
    -Xclang -mlink-builtin-bitcode -Xclang build/libdevice.10.bc \
    -Icuda cuda/kernels.cu -o ptx/clang/kernels.ptx
"$CLANG" --version | head -1 > ptx/clang/VERSION
grep -c "^\.visible \.entry" ptx/clang/kernels.ptx
