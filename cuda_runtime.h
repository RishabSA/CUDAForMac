#pragma once

#include <stddef.h>

// CUDA keywords, only used when clang compiles a .cu file
#ifdef __CUDA__
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
#else
#define __global__
#define __device__
#define __host__
#define __shared__
#endif

// Vector types with the same sizes and alignment as in CUDA
struct alignas(8) float2 {
    float x, y;
};

struct float3 {
    float x, y, z;
};

struct alignas(16) float4 {
    float x, y, z, w;
};

struct alignas(8) int2 {
    int x, y;
};

struct int3 {
    int x, y, z;
};

struct alignas(16) int4 {
    int x, y, z, w;
};

struct uint3 {
    unsigned int x, y, z;
};

__host__ __device__ inline float2 make_float2(float x, float y) { return {x, y}; }
__host__ __device__ inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
__host__ __device__ inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
__host__ __device__ inline int2 make_int2(int x, int y) { return {x, y}; }
__host__ __device__ inline int3 make_int3(int x, int y, int z) { return {x, y, z}; }
__host__ __device__ inline int4 make_int4(int x, int y, int z, int w) { return {x, y, z, w}; }
__host__ __device__ inline uint3 make_uint3(unsigned int x, unsigned int y, unsigned int z) { return {x, y, z}; }

// Grid and block sizes
struct dim3 {
    unsigned int x, y, z;

    dim3(unsigned int x = 1, unsigned int y = 1, unsigned int z = 1) : x(x), y(y), z(z) {}
};

// Position of the current thread
extern __device__ const uint3 threadIdx;
extern __device__ const uint3 blockIdx;
extern __device__ const uint3 blockDim;
extern __device__ const uint3 gridDim;

// Math functions for kernels, which the translator replaces with the Metal versions
#ifdef __CUDA__
__device__ float sqrtf(float value);
__device__ float expf(float value);
__device__ float logf(float value);
__device__ float sinf(float value);
__device__ float cosf(float value);
__device__ float tanf(float value);
__device__ float floorf(float value);
__device__ float ceilf(float value);
__device__ float fabsf(float value);
__device__ float fminf(float first, float second);
__device__ float fmaxf(float first, float second);
__device__ float powf(float base, float exponent);
#endif

// Make every thread in a block wait until the others get to the same line
#ifdef __CUDA__
__device__ void __syncthreads();
#endif

// Atomic functions: change a value in memory without other threads getting in the way, and return the old value
#ifdef __CUDA__
__device__ int atomicAdd(int* address, int value);
__device__ unsigned int atomicAdd(unsigned int* address, unsigned int value);
__device__ float atomicAdd(float* address, float value);
__device__ int atomicSub(int* address, int value);
__device__ unsigned int atomicSub(unsigned int* address, unsigned int value);
__device__ int atomicMin(int* address, int value);
__device__ unsigned int atomicMin(unsigned int* address, unsigned int value);
__device__ int atomicMax(int* address, int value);
__device__ unsigned int atomicMax(unsigned int* address, unsigned int value);
__device__ int atomicAnd(int* address, int value);
__device__ unsigned int atomicAnd(unsigned int* address, unsigned int value);
__device__ int atomicOr(int* address, int value);
__device__ unsigned int atomicOr(unsigned int* address, unsigned int value);
__device__ int atomicXor(int* address, int value);
__device__ unsigned int atomicXor(unsigned int* address, unsigned int value);

// Replace the value
__device__ int atomicExch(int* address, int value);
__device__ unsigned int atomicExch(unsigned int* address, unsigned int value);
__device__ float atomicExch(float* address, float value);

// Replace the value only if it equals compare
__device__ int atomicCAS(int* address, int compare, int value);
__device__ unsigned int atomicCAS(unsigned int* address, unsigned int compare, unsigned int value);

// Count up to the limit and start again from 0, or count down to 0 and start again from the limit
__device__ unsigned int atomicInc(unsigned int* address, unsigned int limit);
__device__ unsigned int atomicDec(unsigned int* address, unsigned int limit);
#endif

enum cudaError_t {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidDevicePointer = 17
};

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
};

typedef struct CUDAStream* cudaStream_t;

// Memory functions
extern "C" cudaError_t cudaMalloc(void** pointer, size_t size);
extern "C" cudaError_t cudaFree(void* pointer);
extern "C" cudaError_t cudaMemcpy(void* destination, const void* source, size_t size, cudaMemcpyKind kind);
extern "C" cudaError_t cudaMemset(void* pointer, int value, size_t size);

extern "C" cudaError_t cudaDeviceSynchronize();
extern "C" cudaError_t cudaGetLastError();

// Clang turns kernel<<<grid, block>>>() into a call to this
extern "C" cudaError_t cudaConfigureCall(dim3 grid_size, dim3 block_size, size_t shared_size = 0, cudaStream_t stream = 0);
