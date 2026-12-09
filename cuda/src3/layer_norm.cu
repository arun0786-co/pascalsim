// copied from macrograd-cuda kernels/layer_norm.cu lines 44-182, commit b6a8d59d4caf

const int THREADS = 256;

// the sum over a group of GROUP threads, which every thread of the group gets: a warp
// (GROUP = 32) or the whole block (GROUP = blockDim.x = 256)
template <int GROUP>
__device__ float group_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    if (GROUP == 32) {
        return v;
    }
    __shared__ float warps[GROUP / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __syncthreads();  // an earlier call may still be reading warps[]
    if (lane == 0) {
        warps[warp] = v;
    }
    __syncthreads();
    v = lane < GROUP / 32 ? warps[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

// which row this thread works on, and its place in the row's group
template <int GROUP>
__device__ void my_row(int *r, int *lane) {
    if (GROUP == 32) {
        *r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        *lane = threadIdx.x % 32;
    } else {
        *r = blockIdx.x;
        *lane = threadIdx.x;
    }
}

template <int GROUP>
__global__ void ln_forward(const float *x, const float *gamma, const float *beta, float *y, float *mean_out,
                           float *rstd_out, int R, int C, float eps) {
    int r, lane;
    my_row<GROUP>(&r, &lane);
    // a whole warp has the same r, so it leaves together and the shuffles see all 32 lanes
    if (r >= R) {
        return;
    }
    const float *xr = x + (size_t)r * C;
    float shift = xr[0];
    float s = 0.0f;
    for (int j = lane; j < C; j += GROUP) {
        s += xr[j] - shift;
    }
    float mean = group_sum<GROUP>(s) / C;  // of x - x_0
    float ss = 0.0f;
    for (int j = lane; j < C; j += GROUP) {
        float d = (xr[j] - shift) - mean;
        ss += d * d;
    }
    float rstd = 1.0f / sqrtf(group_sum<GROUP>(ss) / C + eps);
    float *yr = y + (size_t)r * C;
    for (int j = lane; j < C; j += GROUP) {
        yr[j] = gamma[j] * (((xr[j] - shift) - mean) * rstd) + beta[j];
    }
    if (lane == 0) {
        mean_out[r] = mean;
        rstd_out[r] = rstd;
    }
}

template <int GROUP>
__global__ void ln_backward_dx(const float *x, const float *gamma, const float *dy, const float *mean,
                               const float *rstd, float *dx, int R, int C) {
    int r, lane;
    my_row<GROUP>(&r, &lane);
    if (r >= R) {
        return;
    }
    const float *xr = x + (size_t)r * C, *dyr = dy + (size_t)r * C;
    float shift = xr[0], m = mean[r], rs = rstd[r];
    float sg = 0.0f, sgx = 0.0f;
    for (int j = lane; j < C; j += GROUP) {
        float g = dyr[j] * gamma[j];
        sg += g;
        sgx += g * (((xr[j] - shift) - m) * rs);
    }
    float mean_g = group_sum<GROUP>(sg) / C;
    float mean_gx = group_sum<GROUP>(sgx) / C;
    float *dxr = dx + (size_t)r * C;
    for (int j = lane; j < C; j += GROUP) {
        float g = dyr[j] * gamma[j];
        float x_hat = ((xr[j] - shift) - m) * rs;
        dxr[j] += rs * (g - mean_g - x_hat * mean_gx);
    }
}

// part p of the rows: rows p * rows_per_part to the next part. 32 x 8 threads cover 32
// columns: the warps take every 8th row and their sums are added in a fixed order.
// parts[p][0][c] gets the part's sum of dy * x_hat and parts[p][1][c] its sum of dy
__global__ void ln_param_parts(const float *x, const float *dy, const float *mean, const float *rstd, float *parts,
                               int R, int C, int rows_per_part) {
    __shared__ float sg[8][32], sb[8][32];
    int c = blockIdx.x * 32 + threadIdx.x;
    int r0 = blockIdx.y * rows_per_part, r1 = min(R, r0 + rows_per_part);
    float g = 0.0f, b = 0.0f;
    if (c < C) {
        for (int r = r0 + threadIdx.y; r < r1; r += 8) {
            float d = dy[(size_t)r * C + c];
            g += d * (((x[(size_t)r * C + c] - x[(size_t)r * C]) - mean[r]) * rstd[r]);
            b += d;
        }
    }
    sg[threadIdx.y][threadIdx.x] = g;
    sb[threadIdx.y][threadIdx.x] = b;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        float tg = 0.0f, tb = 0.0f;
        for (int w = 0; w < 8; w++) {
            tg += sg[w][threadIdx.x];
            tb += sb[w][threadIdx.x];
        }
        parts[(size_t)blockIdx.y * 2 * C + c] = tg;
        parts[(size_t)blockIdx.y * 2 * C + C + c] = tb;
    }
}

__global__ void ln_param_add(const float *parts, int count, float *dgamma, float *dbeta, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < C) {
        float g = 0.0f, b = 0.0f;
        for (int p = 0; p < count; p++) {
            g += parts[(size_t)p * 2 * C + c];
            b += parts[(size_t)p * 2 * C + C + c];
        }
        dgamma[c] += g;
        dbeta[c] += b;
    }
}

