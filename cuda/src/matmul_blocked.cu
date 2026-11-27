// copied from macrograd-cuda kernels/matmul_blocked.cu lines 47-231, commit 762c972705f4

// the 32 x 32 tiled version from matmul_tiled.cu, for comparison
const int T = 32;

__global__ void matmul_tiled(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * T + ty;
    int j = blockIdx.x * T + tx;
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        As[ty][tx] = i < M && k0 + tx < K ? A[(size_t)i * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = k0 + ty < K && j < N ? B[(size_t)(k0 + ty) * N + j] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    if (i < M && j < N) {
        C[(size_t)i * N + j] = acc;
    }
}

// loads the (BM x BK) tile of A starting at (row0, k0) and the (BK x BN) tile of B starting
// at (k0, col0) into shared memory, `threads` threads together, 0 past the edges.
// neighbouring threads load neighbouring floats of a row
template <int BM, int BN, int BK>
__device__ void load_tiles(const float *A, const float *B, float *As, float *Bs, int M, int N, int K,
                           int row0, int col0, int k0, int threads) {
    for (int idx = threadIdx.x; idx < BM * BK; idx += threads) {
        int r = row0 + idx / BK, c = k0 + idx % BK;
        As[idx] = r < M && c < K ? A[(size_t)r * K + c] : 0.0f;
    }
    for (int idx = threadIdx.x; idx < BK * BN; idx += threads) {
        int r = k0 + idx / BN, c = col0 + idx % BN;
        Bs[idx] = r < K && c < N ? B[(size_t)r * N + c] : 0.0f;
    }
}

// ---- 1. 1d blocking: TM values down a column per thread ----

// __launch_bounds__(threads, 2) tells the compiler to fit 2 blocks on an SM. left alone
// it uses 68 registers a thread, and 512 threads x 68 is more than half the SM's 65,536
// registers, so only one block fits and the SM has 512 threads to switch between while
// they wait on shared memory. capped at 64 (no spills) two blocks fit, and at 4096 it goes
// from 1460 to 2561 GFLOPS
template <int BM, int BN, int BK, int TM>
__global__ void __launch_bounds__(BM / TM * BN, 2) matmul_1d(const float *A, const float *B, float *C, int M, int N, int K) {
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

// ---- 2. 2d blocking: a TM x TN square per thread ----

template <int BM, int BN, int BK, int TM, int TN>
__global__ void matmul_2d(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    const int threads = (BM / TM) * (BN / TN);
    // this thread's square starts at row trow * TM and column tcol * TN of the block
    int tcol = threadIdx.x % (BN / TN), trow = threadIdx.x / (BN / TN);
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TM][TN] = {};
    float a[TM], b[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
        load_tiles<BM, BN, BK>(A, B, As, Bs, M, N, K, row0, col0, k0, threads);
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            // TM + TN reads from shared memory, then TM * TN multiply-adds from registers.
            // the loops have fixed sizes, so the compiler unrolls them and a, b and acc
            // stay in registers
            for (int i = 0; i < TM; i++) {
                a[i] = As[(trow * TM + i) * BK + k];
            }
            for (int j = 0; j < TN; j++) {
                b[j] = Bs[k * BN + tcol * TN + j];
            }
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int r = row0 + trow * TM + i, c = col0 + tcol * TN + j;
            if (r < M && c < N) {
                C[(size_t)r * N + c] = acc[i][j];
            }
        }
    }
}

// ---- 3. 2d blocking with float4 loads and a transposed A tile ----

// BM = BN = 128, BK = 8, TM = TN = 8 and 256 threads, as in matmul_2d. K % 4 == 0 and
// N % 4 == 0, so every float4 below starts on a 16-byte boundary, and a group of 4 is
// either all inside the matrix or all outside it
__global__ void matmul_2d_vec(const float *A, const float *B, float *C, int M, int N, int K) {
    const int BM = 128, BN = 128, BK = 8, TM = 8, TN = 8;
    __shared__ float4 As4[BK * BM / 4];  // As[k][r]: A's tile transposed, BK rows of BM
    __shared__ float4 Bs4[BK * BN / 4];  // Bs[k][c]
    float *As = (float *)As4, *Bs = (float *)Bs4;
    int tcol = threadIdx.x % (BN / TN), trow = threadIdx.x / (BN / TN);
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    // each thread loads one float4 of each tile: of A, row threadIdx.x / 2 and columns
    // 4 * (threadIdx.x % 2) to + 3; of B, row threadIdx.x / 32 and 4 columns from 4 * (threadIdx.x % 32)
    int a_r = threadIdx.x / 2, a_c = 4 * (threadIdx.x % 2);
    int b_r = threadIdx.x / 32, b_c = 4 * (threadIdx.x % 32);
    float acc[TM][TN] = {};
    float a[TM], b[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
        float4 av = make_float4(0.0f, 0.0f, 0.0f, 0.0f), bv = av;
        if (row0 + a_r < M && k0 + a_c < K) {
            av = *(const float4 *)&A[(size_t)(row0 + a_r) * K + k0 + a_c];
        }
        // transposed as it goes into shared memory
        As[(a_c + 0) * BM + a_r] = av.x;
        As[(a_c + 1) * BM + a_r] = av.y;
        As[(a_c + 2) * BM + a_r] = av.z;
        As[(a_c + 3) * BM + a_r] = av.w;
        if (k0 + b_r < K && col0 + b_c < N) {
            bv = *(const float4 *)&B[(size_t)(k0 + b_r) * N + col0 + b_c];
        }
        Bs4[(b_r * BN + b_c) / 4] = bv;
        __syncthreads();
        for (int k = 0; k < BK; k++) {
            // this thread's 8 values of A and 8 of B for this k, 4 at a time
            for (int i = 0; i < TM; i += 4) {
                float4 v = As4[(k * BM + trow * TM + i) / 4];
                a[i] = v.x, a[i + 1] = v.y, a[i + 2] = v.z, a[i + 3] = v.w;
            }
            for (int j = 0; j < TN; j += 4) {
                float4 v = Bs4[(k * BN + tcol * TN + j) / 4];
                b[j] = v.x, b[j + 1] = v.y, b[j + 2] = v.z, b[j + 3] = v.w;
            }
            for (int i = 0; i < TM; i++) {
                for (int j = 0; j < TN; j++) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        __syncthreads();
    }
    // 4 values of a row at a time. a row's 8 start at a multiple of 4 and N is one, so a
    // group of 4 is all in or all out
    for (int i = 0; i < TM; i++) {
        int r = row0 + trow * TM + i;
        for (int j = 0; j < TN; j += 4) {
            int c = col0 + tcol * TN + j;
            if (r < M && c < N) {
                *(float4 *)&C[(size_t)r * N + c] = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
            }
        }
    }
}

