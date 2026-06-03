#include <metal_stdlib>
using namespace metal;

#define sqrtf sqrt
#define expf exp
#define logf log
#define sinf sin
#define cosf cos
#define tanf tan
#define floorf floor
#define ceilf ceil
#define fabsf fabs
#define fminf fmin
#define fmaxf fmax
#define powf pow

// Metal's normal 3-value types take up 16 bytes, but CUDA's take up 12
typedef uint3 thread_position;
#define float3 packed_float3
#define int3 packed_int3
#define uint3 packed_uint3

#define make_float2 float2
#define make_float3 float3
#define make_float4 float4
#define make_int2 int2
#define make_int3 int3
#define make_int4 int4
#define make_uint3 uint3

#define __shared__ threadgroup
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

template <typename Type, typename Value>
Type atomicAdd(device Type* address, Value value) {
    return atomic_fetch_add_explicit((device atomic<Type>*)address, value, memory_order_relaxed);
}

constant const int block_size = 256;
kernel void sum_blocks(constant int& count [[buffer(0)]], device const int * values [[buffer(1)]], device int * block_sums [[buffer(2)]], thread_position threadIdx [[thread_position_in_threadgroup]], thread_position blockIdx [[threadgroup_position_in_grid]], thread_position blockDim [[threads_per_threadgroup]], thread_position gridDim [[threadgroups_per_grid]]) {
    // Memory that all threads in the block can use
    __shared__ int block_values[block_size];

    int position = threadIdx.x;
    int index = blockIdx.x * block_size + position;

    block_values[position] = index < count ? values[index] : 0;
    __syncthreads();

    // Add pairs of values until the total is in the first position
    for (int distance = 1; distance < block_size; distance *= 2) {
        if (position % (distance * 2) == 0) {
            block_values[position] += block_values[position + distance];
        }
        __syncthreads();
    }

    if (position == 0) {
        block_sums[blockIdx.x] = block_values[0];
    }
}