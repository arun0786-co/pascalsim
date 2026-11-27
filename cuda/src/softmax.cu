// copied from macrograd-cuda kernels/softmax.cu lines 38-192, commit 762c972705f4

const int THREADS = 256;

struct Max {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};
struct Sum {
    __device__ float operator()(float a, float b) const { return a + b; }
};

// every lane ends up with the result of all 32 lanes. __shfl_xor_sync swaps values
// between lanes whose numbers differ in one bit, so after 5 swaps (16, 8, 4, 2, 1) each
// lane has combined all 32, unlike __shfl_down_sync where only lane 0 has the total.
template <typename Op>
__device__ float warp_reduce(float v, Op op) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = op(v, __shfl_xor_sync(0xffffffff, v, offset));
    }
    return v;
}

// every thread of the block gets the result. blockDim.x must be a multiple of 32.
template <typename Op>
__device__ float block_reduce(float v, Op op, float identity) {
    __shared__ float warps[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_reduce(v, op);
    // an earlier call may still be reading warps[]
    __syncthreads();
    if (lane == 0) {
        warps[warp] = v;
    }
    __syncthreads();
    // every warp combines the per-warp results, so every thread has the answer
    v = lane < blockDim.x / 32 ? warps[lane] : identity;
    return warp_reduce(v, op);
}

// ---- 1. naive: one thread per row ----

__global__ void softmax_naive(const float *x, float *y, int rows, int cols) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) {
        return;
    }
    const float *xr = x + (size_t)r * cols;
    float *yr = y + (size_t)r * cols;
    float m = -INFINITY;
    for (int i = 0; i < cols; i++) {
        m = fmaxf(m, xr[i]);
    }
    float s = 0.0f;
    for (int i = 0; i < cols; i++) {
        s += expf(xr[i] - m);
    }
    for (int i = 0; i < cols; i++) {
        yr[i] = expf(xr[i] - m) / s;
    }
}

// ---- 2. one block per row, three passes ----

__global__ void softmax_block(const float *x, float *y, int cols) {
    const float *xr = x + (size_t)blockIdx.x * cols;
    float *yr = y + (size_t)blockIdx.x * cols;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        m = fmaxf(m, xr[i]);
    }
    m = block_reduce(m, Max(), -INFINITY);
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        s += expf(xr[i] - m);
    }
    s = block_reduce(s, Sum(), 0.0f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = expf(xr[i] - m) / s;
    }
}

// ---- 3. one block per row, online max and sum ----

// m is the largest value seen so far and d is the sum of exp(value - m) over them.
// m = -inf, d = 0 means nothing seen yet.
struct MD {
    float m, d;
};

// two partial results put together: move both sums onto the larger max
__device__ MD md_merge(MD a, MD b) {
    float m = fmaxf(a.m, b.m);
    // if one side is empty its d is 0 and exp(-inf) is 0, so the sum below is right. if
    // both are, exp(-inf - -inf) would be nan
    if (m == -INFINITY) {
        return a;
    }
    return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}

__device__ MD warp_reduce_md(MD v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        MD other = {__shfl_xor_sync(0xffffffff, v.m, offset), __shfl_xor_sync(0xffffffff, v.d, offset)};
        v = md_merge(v, other);
    }
    return v;
}

__device__ MD block_reduce_md(MD v) {
    __shared__ MD warps[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_reduce_md(v);
    __syncthreads();
    if (lane == 0) {
        warps[warp] = v;
    }
    __syncthreads();
    v = lane < blockDim.x / 32 ? warps[lane] : MD{-INFINITY, 0.0f};
    return warp_reduce_md(v);
}

__global__ void softmax_online(const float *x, float *y, int cols) {
    const float *xr = x + (size_t)blockIdx.x * cols;
    float *yr = y + (size_t)blockIdx.x * cols;
    MD md = {-INFINITY, 0.0f};
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = xr[i];
        if (v > md.m) {
            // a new max: the old sum was relative to the old max, so scale it down
            md.d = md.d * expf(md.m - v) + 1.0f;
            md.m = v;
        } else if (v != -INFINITY) {
            // a masked value (-inf) adds exp(-inf) = 0. skipping it also avoids
            // exp(-inf - -inf) = nan while m is still -inf
            md.d += expf(v - md.m);
        }
    }
    md = block_reduce_md(md);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        yr[i] = expf(xr[i] - md.m) / md.d;
    }
}

// ---- backward: one block per row ----

__global__ void softmax_backward(const float *y, const float *dy, float *dx, int cols) {
    size_t row = (size_t)blockIdx.x * cols;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dot += dy[row + i] * y[row + i];
    }
    dot = block_reduce(dot, Sum(), 0.0f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        dx[row + i] += y[row + i] * (dy[row + i] - dot);
    }
}

