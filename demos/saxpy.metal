#include <metal_stdlib>
using namespace metal;

kernel void saxpy(constant int& count [[buffer(0)]],
                  constant float& scale [[buffer(1)]],
                  device const float* x [[buffer(2)]],
                  device float* y [[buffer(3)]],
                  uint3 threadIdx [[thread_position_in_threadgroup]],
                  uint3 blockIdx [[threadgroup_position_in_grid]],
                  uint3 blockDim [[threads_per_threadgroup]]) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < count) {
        y[index] = scale * x[index] + y[index];
    }
}
