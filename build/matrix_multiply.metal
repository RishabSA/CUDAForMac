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

kernel void matrix_multiply(constant int& size [[buffer(0)]], device const float * first [[buffer(1)]], device const float * second [[buffer(2)]], device float * result [[buffer(3)]], thread_position threadIdx [[thread_position_in_threadgroup]], thread_position blockIdx [[threadgroup_position_in_grid]], thread_position blockDim [[threads_per_threadgroup]], thread_position gridDim [[threadgroups_per_grid]]) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < size && column < size) {
        // Multiply a row of the first matrix with a column of the second
        float total = 0.0f;
        for (int index = 0; index < size; index++) {
            total += first[row * size + index] * second[index * size + column];
        }

        result[row * size + column] = total;
    }
}