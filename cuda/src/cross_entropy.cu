// copied from macrograd-cuda kernels/cross_entropy.cu lines 41-182, commit 762c972705f4

const int THREADS = 256;

// m is the largest value seen so far and d is the sum of exp(value - m) over them.
// m = -inf, d = 0 means nothing seen yet
struct MD {
    float m, d;
};

// two partial results put together: move both sums onto the larger max
__device__ MD md_merge(MD a, MD b) {
    float m = fmaxf(a.m, b.m);
    // both empty: exp(-inf - -inf) would be nan
    if (m == -INFINITY) {
        return a;
    }
    return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}

// every lane ends up with the result of all 32
__device__ MD warp_reduce_md(MD v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        MD other = {__shfl_xor_sync(0xffffffff, v.m, offset), __shfl_xor_sync(0xffffffff, v.d, offset)};
        v = md_merge(v, other);
    }
    return v;
}

// every thread of the block gets the result. blockDim.x must be a multiple of 32
__device__ MD block_reduce_md(MD v) {
    __shared__ MD warps[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_reduce_md(v);
    if (lane == 0) {
        warps[warp] = v;
    }
    __syncthreads();
    v = lane < blockDim.x / 32 ? warps[lane] : MD{-INFINITY, 0.0f};
    return warp_reduce_md(v);
}

// what each thread adds to the row's (m, d), going through every `step`-th value from `first`.
// a running max and sum: a bigger value moves the sum onto it first
__device__ MD row_part(const float *xr, int C, int first, int step) {
    MD v = {-INFINITY, 0.0f};
    for (int j = first; j < C; j += step) {
        v = md_merge(v, {xr[j], 1.0f});
    }
    return v;
}

// the row's loss from its (m, d), and m and 1 / d saved for the backward
__device__ void finish_row(const float *xr, int C, int label, MD v, float *row_loss, float2 *stats, int r) {
    float x_label = label >= 0 && label < C ? xr[label] : NAN;
    row_loss[r] = logf(v.d) + (v.m - x_label);
    stats[r] = make_float2(v.m, 1.0f / v.d);
}

// ---- 1. thread per row ----

__global__ void ce_forward_thread(const float *x, const int *labels, float *row_loss, float2 *stats, int R, int C) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= R) {
        return;
    }
    const float *xr = x + (size_t)r * C;
    float m = -INFINITY;
    for (int j = 0; j < C; j++) {
        m = fmaxf(m, xr[j]);
    }
    float d = 0.0f;
    for (int j = 0; j < C; j++) {
        d += expf(xr[j] - m);
    }
    finish_row(xr, C, labels[r], {m, d}, row_loss, stats, r);
}

// ---- 2. warp per row ----

__global__ void ce_forward_warp(const float *x, const int *labels, float *row_loss, float2 *stats, int R, int C) {
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x % 32;
    // a whole warp has the same r, so it leaves together and the shuffles below see all 32 lanes
    if (r >= R) {
        return;
    }
    const float *xr = x + (size_t)r * C;
    MD v = warp_reduce_md(row_part(xr, C, lane, 32));
    if (lane == 0) {
        finish_row(xr, C, labels[r], v, row_loss, stats, r);
    }
}

// ---- 3. block per row ----

__global__ void ce_forward_block(const float *x, const int *labels, float *row_loss, float2 *stats, int C) {
    int r = blockIdx.x;
    const float *xr = x + (size_t)r * C;
    MD v = block_reduce_md(row_part(xr, C, threadIdx.x, blockDim.x));
    if (threadIdx.x == 0) {
        finish_row(xr, C, labels[r], v, row_loss, stats, r);
    }
}

// ---- the mean ----

// one block of 1024: thread t adds rows t, t + 1024, ..., then the 1024 partial sums are
// added in a tree. the order never changes, so neither does the result
__global__ void mean_rows(const float *row_loss, float *loss, int R) {
    __shared__ float part[1024];
    float s = 0.0f;
    for (int r = threadIdx.x; r < R; r += blockDim.x) {
        s += row_loss[r];
    }
    part[threadIdx.x] = s;
    __syncthreads();
    for (int half = blockDim.x / 2; half > 0; half >>= 1) {
        if (threadIdx.x < half) {
            part[threadIdx.x] += part[threadIdx.x + half];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *loss = part[0] / R;
    }
}

// ---- backward ----

// one thread per value. dloss is on the GPU, so the loss can come from a later kernel
// without a copy back to the CPU
__global__ void ce_backward(const float *x, const int *labels, const float2 *stats, const float *dloss, float *dx,
                            int R, int C) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)R * C) {
        return;
    }
    int r = i / C, j = i % C;
    float2 s = stats[r];
    float p = expf(x[i] - s.x) * s.y;
    dx[i] += *dloss / R * (p - (j == labels[r] ? 1.0f : 0.0f));
}

