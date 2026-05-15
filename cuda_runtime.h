#pragma once

#include <stddef.h>

// CUDA keywords, written as the attributes clang understands
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))

struct uint3 {
    unsigned int x, y, z;
};

// Grid and block sizes, where any size left out is 1
struct dim3 {
    unsigned int x, y, z;

    __host__ __device__ dim3(unsigned int x = 1, unsigned int y = 1, unsigned int z = 1)
        : x(x), y(y), z(z) {}
};

// Position of the current thread, only available inside kernels
extern __device__ const uint3 threadIdx;
extern __device__ const uint3 blockIdx;
extern __device__ const uint3 blockDim;
extern __device__ const uint3 gridDim;

enum cudaError_t {
    cudaSuccess = 0
};

typedef struct CUDAStream* cudaStream_t;

// Clang turns kernel<<<grid, block>>>(...) into a call to this function
extern "C" cudaError_t cudaConfigureCall(dim3 grid_size, dim3 block_size, size_t shared_size = 0, cudaStream_t stream = 0);
