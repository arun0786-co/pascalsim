// Every kernel the README times, with the template arguments its host code
// launches with (macrograd-cuda kernels/*.cu, the launch_* functions).
// Each vendored file goes in its own namespace, since several define
// THREADS, matmul_tiled or matmul_naive.

#include "shim.h"

namespace vector_add_k {
#include "src/vector_add.cu"
}
namespace elementwise_k {
#include "src/elementwise.cu"
template __global__ void forward_kernel<Relu>(const float *, float *, int);
template __global__ void forward_kernel<Tanh>(const float *, float *, int);
template __global__ void forward_kernel<Sigmoid>(const float *, float *, int);
template __global__ void forward_kernel<Gelu>(const float *, float *, int);
template __global__ void backward_kernel<Relu>(const float *, const float *, float *, int);
template __global__ void backward_kernel<Tanh>(const float *, const float *, float *, int);
template __global__ void backward_kernel<Sigmoid>(const float *, const float *, float *, int);
template __global__ void backward_kernel<Gelu>(const float *, const float *, float *, int);
}
namespace reduction_k {
#include "src/reduction.cu"
}
namespace softmax_k {
#include "src/softmax.cu"
}
namespace matmul_naive_k {
#include "src/matmul_naive.cu"
}
namespace matmul_tiled_k {
#include "src/matmul_tiled.cu"
template __global__ void matmul_tiled<16>(const float *, const float *, float *, int, int, int);
template __global__ void matmul_tiled<32>(const float *, const float *, float *, int, int, int);
}
namespace matmul_blocked_k {
#include "src/matmul_blocked.cu"
#include "src/matmul_1d_free.cu"
template __global__ void matmul_1d<64, 64, 8, 8>(const float *, const float *, float *, int, int, int);
template __global__ void matmul_1d_free<64, 64, 8, 8>(const float *, const float *, float *, int, int, int);
template __global__ void matmul_2d<128, 128, 8, 8, 8>(const float *, const float *, float *, int, int, int);
}

namespace cross_entropy_k {
#include "src/cross_entropy.cu"
}
namespace optim_k {
#include "src/optim.cu"
}
namespace linear_k {
#include "src/linear_matmul.cu"
#include "src/linear_colsum.cu"
// x @ W, dy @ W^T, x^T @ dy, with both tile sizes
template __global__ void matmul_2d<Big, false, false>(const float *, const float *, float *, const float *, bool, int, int, int, int);
template __global__ void matmul_2d<Big, false, true>(const float *, const float *, float *, const float *, bool, int, int, int, int);
template __global__ void matmul_2d<Big, true, false>(const float *, const float *, float *, const float *, bool, int, int, int, int);
template __global__ void matmul_2d<Small, false, false>(const float *, const float *, float *, const float *, bool, int, int, int, int);
template __global__ void matmul_2d<Small, false, true>(const float *, const float *, float *, const float *, bool, int, int, int, int);
template __global__ void matmul_2d<Small, true, false>(const float *, const float *, float *, const float *, bool, int, int, int, int);
}

// a plain copy, standing in for cudaMemcpy device to device
__global__ void copy_kernel(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = x[i];
    }
}
