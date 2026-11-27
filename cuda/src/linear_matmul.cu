// copied from macrograd-cuda kernels/linear.cu lines 52-166, commit 762c972705f4

// the tile sizes: a block makes a BM x BN piece of C, each thread a TM x TN square of it,
// walking along K BK at a time. Big is the kernel from matmul_blocked.cu. Small has a
// quarter of the area, for shapes where Big would leave SMs with nothing to do
template <int BM_, int BN_, int TM_, int TN_>
struct Tile {
    static constexpr int BM = BM_, BN = BN_, BK = 8, TM = TM_, TN = TN_;
    static constexpr int THREADS = (BM / TM) * (BN / TN);
};
using Big = Tile<128, 128, 8, 8>;
using Small = Tile<64, 64, 4, 4>;
const int THREADS = 256;  // both tiles use 256 threads, and so do the small kernels below

// A(r, c) is A[r * K + c], or A[c * M + r] when A is stored transposed, as a (K, M) matrix.
// B(r, c) is B[r * N + c], or B[c * K + r] when B is stored as (N, K).
// the tile index idx is split so that neighbouring threads load neighbouring floats of
// the stored matrix, down a row of it either way. k_end is where this block's part of K
// stops (K itself unless K is split), and everything from there on loads as 0
template <typename T, bool TA, bool TB>
__device__ void load_tiles(const float *A, const float *B, float *As, float *Bs, int M, int N, int K, int k_end,
                           int row0, int col0, int k0) {
    for (int idx = threadIdx.x; idx < T::BM * T::BK; idx += T::THREADS) {
        int r = TA ? idx % T::BM : idx / T::BK, c = TA ? idx / T::BM : idx % T::BK;
        int gr = row0 + r, gc = k0 + c;
        float v = 0.0f;
        if (gr < M && gc < k_end) {
            v = TA ? A[(size_t)gc * M + gr] : A[(size_t)gr * K + gc];
        }
        As[r * T::BK + c] = v;
    }
    for (int idx = threadIdx.x; idx < T::BK * T::BN; idx += T::THREADS) {
        int r = TB ? idx % T::BK : idx / T::BN, c = TB ? idx / T::BK : idx % T::BN;
        int gr = k0 + r, gc = col0 + c;
        float v = 0.0f;
        if (gr < k_end && gc < N) {
            v = TB ? B[(size_t)gc * K + gr] : B[(size_t)gr * N + gc];
        }
        Bs[r * T::BN + c] = v;
    }
}

// each thread makes a TM x TN square of C in registers, as in matmul_blocked.cu, from the
// part of K from blockIdx.z * k_chunk on. with one part (gridDim.z == 1):
//   C = A @ B + bias          when bias is given (one value per column)
//   C = C + A @ B             when accumulate is set
// with several, block z writes its partial sum to the z-th M x N slice of C, which is
// then a scratch buffer, and add_parts finishes the job
template <typename T, bool TA, bool TB>
__global__ void matmul_2d(const float *A, const float *B, float *C, const float *bias, bool accumulate,
                          int M, int N, int K, int k_chunk) {
    constexpr int BM = T::BM, BN = T::BN, BK = T::BK, TM = T::TM, TN = T::TN;
    __shared__ float As[BM * BK];
    __shared__ float Bs[BK * BN];
    int tcol = threadIdx.x % (BN / TN), trow = threadIdx.x / (BN / TN);
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    int k_begin = blockIdx.z * k_chunk, k_end = min(K, k_begin + k_chunk);
    float acc[TM][TN] = {};
    float a[TM], b[TN];
    for (int k0 = k_begin; k0 < k_end; k0 += BK) {
        load_tiles<T, TA, TB>(A, B, As, Bs, M, N, K, k_end, row0, col0, k0);
        __syncthreads();
        for (int k = 0; k < BK; k++) {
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
    float *out = C + (gridDim.z > 1 ? (size_t)blockIdx.z * M * N : 0);
    for (int i = 0; i < TM; i++) {
        for (int j = 0; j < TN; j++) {
            int r = row0 + trow * TM + i, c = col0 + tcol * TN + j;
            if (r < M && c < N) {
                float v = acc[i][j];
                if (gridDim.z == 1) {
                    if (bias) {
                        v += bias[c];
                    }
                    if (accumulate) {
                        v += C[(size_t)r * N + c];
                    }
                }
                out[(size_t)r * N + c] = v;
            }
        }
    }
}

// adds the parts in order z = 0, 1, 2, ..., so the result is the same on every run, then
// the bias or what C held
__global__ void add_parts(const float *parts, int count, float *C, const float *bias, bool accumulate, int M, int N) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t MN = (size_t)M * N;
    if (i < MN) {
        float v = 0.0f;
        for (int z = 0; z < count; z++) {
            v += parts[z * MN + i];
        }
        if (bias) {
            v += bias[i % N];
        }
        if (accumulate) {
            v += C[i];
        }
        C[i] = v;
    }
}

