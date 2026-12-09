// The phase 3 kernels (macrograd-cuda at the phase 3 commit), with the
// template arguments their host code launches with. Built to a separate
// PTX file so the phase 1 and 2 kernels' PTX stays as it was.

#include "shim.h"

namespace transpose_k {
#include "src3/transpose.cu"
template __global__ void transpose_tiled<0>(const float *, float *, int, int);
template __global__ void transpose_tiled<1>(const float *, float *, int, int);
}
namespace layer_norm_k {
#include "src3/layer_norm.cu"
template __global__ void ln_forward<32>(const float *, const float *, const float *, float *, float *, float *, int, int, float);
template __global__ void ln_forward<256>(const float *, const float *, const float *, float *, float *, float *, int, int, float);
template __global__ void ln_backward_dx<32>(const float *, const float *, const float *, const float *, const float *, float *, int, int);
template __global__ void ln_backward_dx<256>(const float *, const float *, const float *, const float *, const float *, float *, int, int);
}
namespace rms_norm_k {
#include "src3/rms_norm.cu"
template __global__ void rms_forward<32>(const float *, const float *, float *, float *, int, int, float);
template __global__ void rms_forward<256>(const float *, const float *, float *, float *, int, int, float);
template __global__ void rms_backward_dx<32>(const float *, const float *, const float *, const float *, float *, int, int);
template __global__ void rms_backward_dx<256>(const float *, const float *, const float *, const float *, float *, int, int);
}
namespace cumsum_k {
#include "src3/cumsum.cu"
template __global__ void scan_rows<false, false>(const float *, float *, int);
template __global__ void scan_rows<true, true>(const float *, float *, int);
template __global__ void tile_sums<false>(const float *, float *, int, int);
template __global__ void tile_sums<true>(const float *, float *, int, int);
template __global__ void scan_tiles<false, false>(const float *, float *, const float *, const float *, int, int);
template __global__ void scan_tiles<true, true>(const float *, float *, const float *, const float *, int, int);
}
namespace elementwise3_k {
#include "src3/elementwise.cu"
template __global__ void forward_kernel<Silu>(const float *, float *, int);
template __global__ void backward_kernel<Silu>(const float *, const float *, float *, int);
}
