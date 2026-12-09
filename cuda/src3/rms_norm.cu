// copied from macrograd-cuda kernels/rms_norm.cu lines 28-141, commit b6a8d59d4caf

const int THREADS = 256;

// the sum over a warp (GROUP = 32) or the whole block (GROUP = 256), which every thread of it gets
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
__global__ void rms_forward(const float *x, const float *gamma, float *y, float *rstd_out, int R, int C, float eps) {
    int r, lane;
    my_row<GROUP>(&r, &lane);
    if (r >= R) {
        return;  // a whole warp has the same r
    }
    const float *xr = x + (size_t)r * C;
    float ss = 0.0f;
    for (int j = lane; j < C; j += GROUP) {
        ss += xr[j] * xr[j];
    }
    float rstd = 1.0f / sqrtf(group_sum<GROUP>(ss) / C + eps);
    float *yr = y + (size_t)r * C;
    for (int j = lane; j < C; j += GROUP) {
        yr[j] = gamma[j] * (xr[j] * rstd);
    }
    if (lane == 0) {
        rstd_out[r] = rstd;
    }
}

template <int GROUP>
__global__ void rms_backward_dx(const float *x, const float *gamma, const float *dy, const float *rstd, float *dx,
                                int R, int C) {
    int r, lane;
    my_row<GROUP>(&r, &lane);
    if (r >= R) {
        return;
    }
    const float *xr = x + (size_t)r * C, *dyr = dy + (size_t)r * C;
    float rs = rstd[r];
    float sgx = 0.0f;
    for (int j = lane; j < C; j += GROUP) {
        sgx += dyr[j] * gamma[j] * (xr[j] * rs);
    }
    float mean_gx = group_sum<GROUP>(sgx) / C;
    float *dxr = dx + (size_t)r * C;
    for (int j = lane; j < C; j += GROUP) {
        dxr[j] += rs * (dyr[j] * gamma[j] - (xr[j] * rs) * mean_gx);
    }
}

// part p of the rows into parts[p][c]: the part's sum of dy * x_hat. 32 x 8 threads cover
// 32 columns, the warps every 8th row, their sums added in a fixed order
__global__ void rms_gamma_parts(const float *x, const float *dy, const float *rstd, float *parts, int R, int C,
                                int rows_per_part) {
    __shared__ float sg[8][32];
    int c = blockIdx.x * 32 + threadIdx.x;
    int r0 = blockIdx.y * rows_per_part, r1 = min(R, r0 + rows_per_part);
    float g = 0.0f;
    if (c < C) {
        for (int r = r0 + threadIdx.y; r < r1; r += 8) {
            g += dy[(size_t)r * C + c] * (x[(size_t)r * C + c] * rstd[r]);
        }
    }
    sg[threadIdx.y][threadIdx.x] = g;
    __syncthreads();
    if (threadIdx.y == 0 && c < C) {
        float t = 0.0f;
        for (int w = 0; w < 8; w++) {
            t += sg[w][threadIdx.x];
        }
        parts[(size_t)blockIdx.y * C + c] = t;
    }
}

__global__ void rms_gamma_add(const float *parts, int count, float *dgamma, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < C) {
        float g = 0.0f;
        for (int p = 0; p < count; p++) {
            g += parts[(size_t)p * C + c];
        }
        dgamma[c] += g;
    }
}

