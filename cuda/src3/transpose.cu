// copied from macrograd-cuda kernels/transpose.cu lines 29-62, commit b6a8d59d4caf

const int TILE = 32, ROWS = 8;  // blocks of TILE x ROWS threads, each covering TILE / ROWS rows

__global__ void transpose_naive(const float *in, float *out, int R, int C) {
    int c = blockIdx.x * TILE + threadIdx.x;
    for (int k = 0; k < TILE; k += ROWS) {
        int r = blockIdx.y * TILE + threadIdx.y + k;
        if (r < R && c < C) {
            out[(size_t)c * R + r] = in[(size_t)r * C + c];
        }
    }
}

template <int PAD>
__global__ void transpose_tiled(const float *in, float *out, int R, int C) {
    __shared__ float tile[TILE][TILE + PAD];
    int c = blockIdx.x * TILE + threadIdx.x;
    for (int k = 0; k < TILE; k += ROWS) {
        int r = blockIdx.y * TILE + threadIdx.y + k;
        if (r < R && c < C) {
            tile[threadIdx.y + k][threadIdx.x] = in[(size_t)r * C + c];
        }
    }
    __syncthreads();
    // the block's tile of out starts at row blockIdx.x * TILE and column blockIdx.y * TILE.
    // threadIdx.x now runs along a row of out, which is down a column of the tile
    int oc = blockIdx.y * TILE + threadIdx.x;
    for (int k = 0; k < TILE; k += ROWS) {
        int orow = blockIdx.x * TILE + threadIdx.y + k;
        if (orow < C && oc < R) {
            out[(size_t)orow * R + oc] = tile[threadIdx.x][threadIdx.y + k];
        }
    }
}

