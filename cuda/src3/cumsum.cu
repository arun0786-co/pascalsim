// copied from macrograd-cuda kernels/cumsum.cu lines 35-139, commit b6a8d59d4caf

const int THREADS = 256, PER_THREAD = 4, TILE = THREADS * PER_THREAD;

// where the k-th value of a row sits: from the start, or from the end for the backward
template <bool REVERSE>
__device__ size_t at(int k, int C) {
    return REVERSE ? (size_t)(C - 1 - k) : (size_t)k;
}

// inclusive scan of one value per thread across the block, and the block's total.
// blockDim.x == THREADS
__device__ float block_scan(float v, float *total) {
    __shared__ float warps[THREADS / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int offset = 1; offset < 32; offset <<= 1) {
        float n = __shfl_up_sync(0xffffffff, v, offset);
        if (lane >= offset) {
            v += n;
        }
    }
    __syncthreads();  // an earlier call may still be reading warps[]
    if (lane == 31) {
        warps[warp] = v;
    }
    __syncthreads();
    if (warp == 0) {
        float w = lane < THREADS / 32 ? warps[lane] : 0.0f;
        for (int offset = 1; offset < 32; offset <<= 1) {
            float n = __shfl_up_sync(0xffffffff, w, offset);
            if (lane >= offset) {
                w += n;
            }
        }
        if (lane < THREADS / 32) {
            warps[lane] = w;
        }
    }
    __syncthreads();
    *total = warps[THREADS / 32 - 1];
    return v + (warp > 0 ? warps[warp - 1] : 0.0f);
}

// scans this block's TILE values of a row from position base, adding start to all of
// them, and returns the tile's total. thread t has positions base + 4t .. base + 4t + 3
template <bool REVERSE, bool ADD>
__device__ float scan_tile(const float *in, float *out, int C, int base, float start) {
    float v[PER_THREAD];
    int k0 = base + threadIdx.x * PER_THREAD;
    for (int i = 0; i < PER_THREAD; i++) {
        v[i] = k0 + i < C ? in[at<REVERSE>(k0 + i, C)] : 0.0f;
    }
    for (int i = 1; i < PER_THREAD; i++) {
        v[i] += v[i - 1];
    }
    float total;
    float before = block_scan(v[PER_THREAD - 1], &total) - v[PER_THREAD - 1] + start;
    for (int i = 0; i < PER_THREAD; i++) {
        if (k0 + i < C) {
            size_t p = at<REVERSE>(k0 + i, C);
            out[p] = (ADD ? out[p] : 0.0f) + v[i] + before;
        }
    }
    return total;
}

// ---- 1. a block per row ----

template <bool REVERSE, bool ADD>
__global__ void scan_rows(const float *x, float *out, int C) {
    const float *in = x + (size_t)blockIdx.x * C;
    float *o = out + (size_t)blockIdx.x * C;
    float carry = 0.0f;
    for (int base = 0; base < C; base += TILE) {
        carry += scan_tile<REVERSE, ADD>(in, o, C, base, carry);
    }
}

// ---- 2. tiles ----

// sums[r][t] = the sum of tile t of row r (in REVERSE order, tile 0 is at the row's end)
template <bool REVERSE>
__global__ void tile_sums(const float *x, float *sums, int C, int tiles) {
    int r = blockIdx.x, t = blockIdx.y;
    const float *in = x + (size_t)r * C;
    float s = 0.0f;
    int k0 = t * TILE + threadIdx.x * PER_THREAD;
    for (int i = 0; i < PER_THREAD; i++) {
        s += k0 + i < C ? in[at<REVERSE>(k0 + i, C)] : 0.0f;
    }
    float total;
    block_scan(s, &total);
    if (threadIdx.x == 0) {
        sums[(size_t)r * tiles + t] = total;
    }
}

// each tile scanned again, starting from the total of the tiles before it: the scanned
// sums (inclusive) minus the tile's own sum
template <bool REVERSE, bool ADD>
__global__ void scan_tiles(const float *x, float *out, const float *sums, const float *scanned, int C, int tiles) {
    int r = blockIdx.x, t = blockIdx.y;
    size_t i = (size_t)r * tiles + t;
    float start = scanned[i] - sums[i];
    scan_tile<REVERSE, ADD>(x + (size_t)r * C, out + (size_t)r * C, C, t * TILE, start);
}

