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

int count_steps(float point_x, float point_y, int maximum_steps) {
    float x = 0.0f;
    float y = 0.0f;
    int steps = 0;

    while (x * x + y * y < 4.0f && steps < maximum_steps) {
        float next_x = x * x - y * y + point_x;
        y = 2.0f * x * y + point_y;
        x = next_x;
        steps++;
    }

    return steps;
}
kernel void mandelbrot(constant int& width [[buffer(0)]], constant int& height [[buffer(1)]], constant int& maximum_steps [[buffer(2)]], device int * steps [[buffer(3)]], uint3 threadIdx [[thread_position_in_threadgroup]], uint3 blockIdx [[threadgroup_position_in_grid]], uint3 blockDim [[threads_per_threadgroup]], uint3 gridDim [[threadgroups_per_grid]]) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (column < width && row < height) {
        // Turn the pixel into a point between -2 and 1 across, and -1 and 1 down
        float point_x = -2.0f + 3.0f * column / width;
        float point_y = -1.0f + 2.0f * row / height;

        steps[row * width + column] = count_steps(point_x, point_y, maximum_steps);
    }
}