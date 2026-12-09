#!/bin/sh
# Compile the phase 3 kernels (cuda/kernels3.cu) to PTX, with the same flags
# as cuda/build_ptx.sh, into a separate file so ptx/clang/kernels.ptx is
# not rebuilt.
set -e
CLANG=${CLANG:-/opt/homebrew/opt/llvm/bin/clang}
[ -f build/libdevice.10.bc ] || sh cuda/fetch_libdevice.sh
"$CLANG" -x cuda --cuda-device-only --cuda-gpu-arch=sm_61 -nocudainc -nocudalib -O3 -S \
    -Xclang -target-feature -Xclang +ptx84 -mllvm -unroll-threshold=1000 \
    -Xclang -mlink-builtin-bitcode -Xclang build/libdevice.10.bc \
    -Icuda cuda/kernels3.cu -o ptx/clang/kernels3.ptx
"$CLANG" --version | head -1 > ptx/clang/VERSION3
grep -c "^\.visible \.entry" ptx/clang/kernels3.ptx
