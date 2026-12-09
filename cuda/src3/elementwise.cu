// copied from macrograd-cuda kernels/elementwise.cu lines 24-91, commit b6a8d59d4caf

struct Relu {
    // max(x, 0). the slope is 1 for x > 0 and 0 otherwise, 0 at x = 0 too, as in macrograd
    static constexpr bool slope_from_output = false;
    __device__ static float forward(float x) { return x > 0.0f ? x : 0.0f; }
    __device__ static float slope(float x) { return x > 0.0f ? 1.0f : 0.0f; }
};

struct Tanh {
    static constexpr bool slope_from_output = true;
    __device__ static float forward(float x) { return tanhf(x); }
    __device__ static float slope(float y) { return 1.0f - y * y; }
};

struct Sigmoid {
    // 1 / (1 + e^-x). for very negative x, e^-x overflows to inf and the result is 0,
    // which is the right limit, so this form needs no special case in float
    static constexpr bool slope_from_output = true;
    __device__ static float forward(float x) { return 1.0f / (1.0f + expf(-x)); }
    __device__ static float slope(float y) { return y * (1.0f - y); }
};

struct Gelu {
    // the tanh approximation, the same one macrograd uses:
    //   gelu(x) = 0.5 * x * (1 + t),  t = tanh(u),  u = sqrt(2/pi) * (x + 0.044715 * x^3)
    //   gelu'(x) = 0.5 * (1 + t) + 0.5 * x * (1 - t^2) * du/dx,  du/dx = sqrt(2/pi) * (1 + 3 * 0.044715 * x^2)
    // the slope can't be had from y alone, so it works out t again from x
    static constexpr bool slope_from_output = false;
    static constexpr float k = 0.7978845608028654f;  // sqrt(2/pi)
    __device__ static float forward(float x) {
        float t = tanhf(k * (x + 0.044715f * x * x * x));
        return 0.5f * x * (1.0f + t);
    }
    __device__ static float slope(float x) {
        float t = tanhf(k * (x + 0.044715f * x * x * x));
        float du_dx = k * (1.0f + 3.0f * 0.044715f * x * x);
        return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * du_dx;
    }
};

struct Silu {
    // x * sigmoid(x), the gate in swiglu (LLaMA's feed-forward), as macrograd's silu.
    // written x / (1 + e^-x): for very negative x, e^-x is inf and the result is -0, the
    // right limit. slope: s + x s (1 - s) with s = sigmoid(x), which needs x
    static constexpr bool slope_from_output = false;
    __device__ static float forward(float x) { return x / (1.0f + expf(-x)); }
    __device__ static float slope(float x) {
        float s = 1.0f / (1.0f + expf(-x));
        return s + x * s * (1.0f - s);
    }
};

template <typename Op>
__global__ void forward_kernel(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = Op::forward(x[i]);
    }
}

// in is x or y, depending on Op::slope_from_output
template <typename Op>
__global__ void backward_kernel(const float *in, const float *dy, float *dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dx[i] += dy[i] * Op::slope(in[i]);
    }
}

