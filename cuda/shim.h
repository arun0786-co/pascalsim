// What the vendored kernels need from the CUDA headers, for clang's NVPTX
// backend without a CUDA install (clang -nocudainc -nocudalib). Math
// functions come from NVIDIA's libdevice, linked as bitcode, so expf and
// tanhf compile to the same code nvcc would use.
#pragma once

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __launch_bounds__(...) __attribute__((launch_bounds(__VA_ARGS__)))

typedef unsigned long size_t;

// threadIdx, blockIdx, blockDim, gridDim, warpSize
#include <__clang_cuda_builtin_vars.h>

#define INFINITY __builtin_huge_valf()

extern "C" __device__ float __nv_expf(float);
extern "C" __device__ float __nv_tanhf(float);
extern "C" __device__ float __nv_logf(float);
extern "C" __device__ float __nv_fmaxf(float, float);

__device__ static inline float expf(float x) { return __nv_expf(x); }
__device__ static inline float tanhf(float x) { return __nv_tanhf(x); }
__device__ static inline float logf(float x) { return __nv_logf(x); }
__device__ static inline float fmaxf(float a, float b) { return __nv_fmaxf(a, b); }

__device__ static inline void __syncthreads() { __nvvm_barrier_sync(0); }

__device__ static inline float __shfl_down_sync(unsigned mask, float v, int delta) {
    return __nvvm_shfl_sync_down_f32(mask, v, delta, 0x1f);
}
__device__ static inline float __shfl_xor_sync(unsigned mask, float v, int lane_mask) {
    return __nvvm_shfl_sync_bfly_f32(mask, v, lane_mask, 0x1f);
}

__device__ static inline float atomicAdd(float *p, float v) { return __nvvm_atom_add_gen_f(p, v); }

struct __attribute__((aligned(16))) float4 {
    float x, y, z, w;
};
__device__ static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
