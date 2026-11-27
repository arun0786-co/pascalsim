// copied from macrograd-cuda kernels/optim.cu lines 37-72, commit 762c972705f4

const int THREADS = 256;

// a grid-stride loop: a fixed number of blocks walks over any n, so a launch for a
// hundred million weights doesn't need a hundred million threads
__global__ void sgd_step(float *w, const float *grad, float *vel, float lr, float momentum, float weight_decay,
                         size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float wi = w[i];
        float g = grad[i] + weight_decay * wi;
        float v = momentum * vel[i] + g;
        vel[i] = v;
        w[i] = wi - lr * v;
    }
}

// the numbers that only depend on the settings and t, worked out on the CPU in double.
// 1 - beta2 is one of them: 0.999 isn't exact in float, and 1.0f - 0.999f is 0.00099998713,
// 1.3e-5 away from 0.001. in v and in the bias correction that moves every step by about
// 6e-6 of its size, 100 times a float rounding
struct AdamConsts {
    float lr, beta1, one_minus_beta1, beta2, one_minus_beta2, eps, shrink, correct1, correct2;
};

__global__ void adamw_step(float *w, const float *grad, float *m, float *v, AdamConsts k, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float g = grad[i];
        float mi = k.beta1 * m[i] + k.one_minus_beta1 * g;
        float vi = k.beta2 * v[i] + k.one_minus_beta2 * g * g;
        m[i] = mi;
        v[i] = vi;
        float wi = w[i] * k.shrink;
        w[i] = wi - k.lr * (mi * k.correct1) / (sqrtf(vi * k.correct2) + k.eps);
    }
}

// enough blocks to fill the GPU several times over, and no more than the weights need
