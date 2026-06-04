#include <metal_stdlib>
using namespace metal;

// Metal has different names for math functions from CUDA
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

// Metal's atomic functions need atomic pointers, for GPU memory and for shared memory
template <typename Type>
device atomic<Type>* make_atomic(device Type* address) {
    return (device atomic<Type>*)address;
}

template <typename Type>
threadgroup atomic<Type>* make_atomic(threadgroup Type* address) {
    return (threadgroup atomic<Type>*)address;
}

template <typename Pointer, typename Value>
auto atomicAdd(Pointer address, Value value) {
    return atomic_fetch_add_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicSub(Pointer address, Value value) {
    return atomic_fetch_sub_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicMin(Pointer address, Value value) {
    return atomic_fetch_min_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicMax(Pointer address, Value value) {
    return atomic_fetch_max_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicAnd(Pointer address, Value value) {
    return atomic_fetch_and_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicOr(Pointer address, Value value) {
    return atomic_fetch_or_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicXor(Pointer address, Value value) {
    return atomic_fetch_xor_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Value>
auto atomicExch(Pointer address, Value value) {
    return atomic_exchange_explicit(make_atomic(address), value, memory_order_relaxed);
}

template <typename Pointer, typename Compare, typename Value>
auto atomicCAS(Pointer address, Compare compare, Value value) {
    // Give the compare value the same type as the value in memory
    auto expected = *address;
    expected = compare;

    auto old_value = expected;
    bool changed = false;

    while (!changed && old_value == expected) {
        changed = atomic_compare_exchange_weak_explicit(make_atomic(address), &old_value, value, memory_order_relaxed, memory_order_relaxed);
    }

    return old_value;
}

// Metal does not have atomicInc or atomicDec, so try again whenever another thread changes the value first
template <typename Pointer>
uint atomicInc(Pointer address, uint limit) {
    uint old_value = *address;

    while (true) {
        uint new_value = old_value >= limit ? 0 : old_value + 1;
        uint current_value = atomicCAS(address, old_value, new_value);
        
        if (current_value == old_value) {
            return old_value;
        }

        old_value = current_value;
    }
}

template <typename Pointer>
uint atomicDec(Pointer address, uint limit) {
    uint old_value = *address;

    while (true) {
        uint new_value = old_value == 0 || old_value > limit ? limit : old_value - 1;
        uint current_value = atomicCAS(address, old_value, new_value);

        if (current_value == old_value) {
            return old_value;
        }

        old_value = current_value;
    }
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