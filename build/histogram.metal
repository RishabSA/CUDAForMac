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

constant const int bin_count = 64;
kernel void histogram(constant int& count [[buffer(0)]], device const int * values [[buffer(1)]], device int * bins [[buffer(2)]], uint3 threadIdx [[thread_position_in_threadgroup]], uint3 blockIdx [[threadgroup_position_in_grid]], uint3 blockDim [[threads_per_threadgroup]], uint3 gridDim [[threadgroups_per_grid]]) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < count) {
        // Many threads can use the same bin at once, so the addition has to be atomic
        atomicAdd(&bins[values[index]], 1);
    }
}