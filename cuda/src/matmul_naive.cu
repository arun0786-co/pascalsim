// copied from macrograd-cuda kernels/matmul_naive.cu lines 43-72, commit 762c972705f4

const int TILE = 32;  // each block is 32 x 32 threads and covers a 32 x 32 piece of C

// ---- 1. rows across the warp ----

__global__ void matmul_rows(const float *A, const float *B, float *C, int M, int N, int K) {
    int i = blockIdx.x * TILE + threadIdx.x;
    int j = blockIdx.y * TILE + threadIdx.y;
    if (i < M && j < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
        }
        C[(size_t)i * N + j] = acc;
    }
}

// ---- 2. columns across the warp ----

__global__ void matmul_cols(const float *A, const float *B, float *C, int M, int N, int K) {
    int j = blockIdx.x * TILE + threadIdx.x;
    int i = blockIdx.y * TILE + threadIdx.y;
    if (i < M && j < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; k++) {
            acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
        }
        C[(size_t)i * N + j] = acc;
    }
}

