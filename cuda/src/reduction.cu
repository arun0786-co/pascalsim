// copied from macrograd-cuda kernels/reduction.cu lines 25-96, commit 762c972705f4

const int THREADS = 256;

// ---- 1. atomic ----

__global__ void sum_atomic(const float *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(out, x[i]);
    }
}

// ---- 2. shared memory tree ----

// sums x[blockIdx.x * 256 ... + 255] into partial[blockIdx.x]. each step halves the
// number of active threads, and thread t adds the value s places to its right. the
// active threads stay packed at the front (sequential addressing), so whole warps go
// idle together instead of every warp having a few threads left doing work.
__global__ void sum_shared(const float *x, float *partial, int n) {
    __shared__ float sh[THREADS];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    sh[t] = i < n ? x[i] : 0.0f;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            sh[t] += sh[t + s];
        }
        // every thread has to see this step's sums before the next step reads them
        __syncthreads();
    }
    if (t == 0) {
        partial[blockIdx.x] = sh[0];
    }
}

// ---- 3. warp shuffle ----

// after this, lane 0 holds the sum of all 32 lanes' v. each step every lane adds the
// value from the lane `offset` above it: 16, 8, 4, 2, 1.
__device__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffff, v, offset);
    }
    return v;
}

// one partial sum per block. the grid is fixed and smaller than n, so each thread first
// walks the array in steps of the whole grid's size, which keeps neighbouring threads
// reading neighbouring floats. needs blockDim.x to be a multiple of 32, at most 1024.
__global__ void sum_shuffle(const float *x, float *partial, int n) {
    float v = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        v += x[i];
    }
    v = warp_sum(v);

    // lane 0 of each warp now has its warp's sum. the first warp adds those up
    __shared__ float warps[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) {
        warps[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        v = lane < blockDim.x / 32 ? warps[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) {
            partial[blockIdx.x] = v;
        }
    }
}

