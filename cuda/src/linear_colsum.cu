// copied from macrograd-cuda kernels/linear.cu lines 245-268, commit 762c972705f4

// db[o] += sum over r of dy[r][o]. a block covers 32 columns with 32 x 8 threads: the 32
// threads of a warp take neighbouring columns, so each row is read in one go, and the 8
// warps take every 8th row. then the 8 partial sums of each column are added in shared
// memory, always in the same order, so the result doesn't change from run to run
__global__ void column_sum(const float *dy, float *db, int R, int O) {
    __shared__ float part[8][32];
    int c = blockIdx.x * 32 + threadIdx.x;
    float s = 0.0f;
    if (c < O) {
        for (int r = threadIdx.y; r < R; r += 8) {
            s += dy[(size_t)r * O + c];
        }
    }
    part[threadIdx.y][threadIdx.x] = s;
    __syncthreads();
    if (threadIdx.y == 0 && c < O) {
        float total = 0.0f;
        for (int w = 0; w < 8; w++) {
            total += part[w][threadIdx.x];
        }
        db[c] += total;
    }
}

