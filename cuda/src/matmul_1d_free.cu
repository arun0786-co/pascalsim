// matmul_1d from macrograd-cuda kernels/matmul_blocked.cu, commit 762c972705f4, with
// __launch_bounds__ removed (the README's 68 register case)

template <int BM, int BN, int BK, int TM>
__global__ void matmul_1d_free(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BM * BK];  // As[r * BK + k]
    __shared__ float Bs[BK * BN];  // Bs[k * BN + c]
    const int threads = BM / TM * BN;
    // this thread's column of the block, and which group of TM rows
    int tcol = threadIdx.x % BN, trow = threadIdx.x / BN;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TM] = {};
    for (int k0 = 0; k0 < K; k0 += BK) {
        load_tiles<BM, BN, BK>(A, B, As, Bs, M, N, K, row0, col0, k0, threads);
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            // one read of B, used for all TM rows. the 32 threads of a warp have
            // neighbouring columns, so this read has no bank conflicts, and they all
            // read the same float of A, which shared memory sends to all of them at once
            float b = Bs[k * BN + tcol];
            for (int t = 0; t < TM; t++) {
                acc[t] += As[(trow * TM + t) * BK + k] * b;
            }
        }
        __syncthreads();
    }
    for (int t = 0; t < TM; t++) {
        int r = row0 + trow * TM + t, c = col0 + tcol;
        if (r < M && c < N) {
            C[(size_t)r * N + c] = acc[t];
        }
    }
}

