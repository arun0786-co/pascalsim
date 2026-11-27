#!/bin/sh
# libdevice.10.bc is NVIDIA's math library (expf, tanhf, ...) as LLVM bitcode, the
# same code nvcc links. It comes from the CUDA 12.4 nvcc wheel on PyPI, the version
# the README times were measured with. Not committed: it is under NVIDIA's license.
set -e
mkdir -p build/wheel
cd build/wheel
python3 -m pip download -q "nvidia-cuda-nvcc-cu12==12.4.131" --no-deps --only-binary=:all: \
    --platform manylinux2014_x86_64 --python-version 3.11 -d .
unzip -o -q -j nvidia_cuda_nvcc_cu12-12.4.131-*.whl nvidia/cuda_nvcc/nvvm/libdevice/libdevice.10.bc -d ..
cd ..
shasum -a 256 libdevice.10.bc
