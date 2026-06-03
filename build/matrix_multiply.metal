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

#define __shared__ threadgroup
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

template <typename Type, typename Value>
Type atomicAdd(device Type* address, Value value) {
    return atomic_fetch_add_explicit((device atomic<Type>*)address, value, memory_order_relaxed);
}

kernel void matrix_multiply(constant int& size [[buffer(0)]], device const float * first [[buffer(1)]], device const float * second [[buffer(2)]], device float * result [[buffer(3)]], uint3 threadIdx [[thread_position_in_threadgroup]], uint3 blockIdx [[threadgroup_position_in_grid]], uint3 blockDim [[threads_per_threadgroup]], uint3 gridDim [[threadgroups_per_grid]]) {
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