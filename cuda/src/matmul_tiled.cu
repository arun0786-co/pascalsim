// copied from macrograd-cuda kernels/matmul_tiled.cu lines 44-84, commit 762c972705f4

const int NAIVE = 32;  // the naive version's blocks are 32 x 32 threads

// the naive column version from matmul_naive.cu, for comparison
__global__ void matmul_naive(const float *A, const float *B, float *C, int M, int N, int K) {
    int j = blockIdx.x * NAIVE + threadIdx.x;
    int i = blockIdx.y * NAIVE + threadIdx.y;
    if (i < M && j < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
        }
        C[(size_t)i * N + j] = acc;
    }
}

// blocks of T x T threads, each block makes a T x T piece of C
template <int T>
__global__ void matmul_tiled(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[T][T];
    __shared__ float Bs[T][T];
    int tx = threadIdx.x, ty = threadIdx.y;
    int i = blockIdx.y * T + ty;  // row of C
    int j = blockIdx.x * T + tx;  // column of C
    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += T) {
        // this thread's float of each tile: A[i][k0 + tx] and B[k0 + ty][j]. neighbouring
        // threads load neighbouring floats of a row, so both loads are coalesced
        As[ty][tx] = i < M && k0 + tx < K ? A[(size_t)i * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = k0 + ty < K && j < N ? B[(size_t)(k0 + ty) * N + j] : 0.0f;
        __syncthreads();
        for (int k = 0; k < T; k++) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }
    // threads past the edge still had to load their part of the tiles, so they only stop here
    if (i < M && j < N) {
        C[(size_t)i * N + j] = acc;
    }
}

