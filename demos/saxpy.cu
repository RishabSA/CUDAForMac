// Single Precision A * X + Y

#include <math.h>
#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"
#include "helpers/timer.h"

// Computes y = scale * x + y, with one thread for each element
__global__ void saxpy(int count, float scale, const float* x, float* y) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < count) {
        y[index] = scale * x[index] + y[index];
    }
}

int main() {
    const int count = 1000000;
    const int block_size = 256;
    const float scale = 2.5f;

    // Create the input values
    std::vector<float> x(count), y(count), result(count), expected(count);
    for (int index = 0; index < count; index++) {
        x[index] = index * 0.001f;
        y[index] = 1.0f;
    }

    // Copy the inputs to the GPU
    size_t size = count * sizeof(float);
    float* gpu_x;
    float* gpu_y;
    cudaMalloc((void**)&gpu_x, size);
    cudaMalloc((void**)&gpu_y, size);
    cudaMemcpy(gpu_x, x.data(), size, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_y, y.data(), size, cudaMemcpyHostToDevice);

    // Launch once with nothing to do, so the time to compile the kernel is not counted
    saxpy<<<1, 1>>>(0, scale, gpu_x, gpu_y);

    // Run the kernel with enough blocks to cover every element
    int block_count = (count + block_size - 1) / block_size;
    double gpu_start = get_milliseconds();
    saxpy<<<block_count, block_size>>>(count, scale, gpu_x, gpu_y);
    cudaDeviceSynchronize();
    double gpu_time = get_milliseconds() - gpu_start;

    cudaMemcpy(result.data(), gpu_y, size, cudaMemcpyDeviceToHost);
    cudaFree(gpu_x);
    cudaFree(gpu_y);

    // Do the same calculation on the CPU
    double cpu_start = get_milliseconds();
    for (int index = 0; index < count; index++) {
        expected[index] = scale * x[index] + y[index];
    }
    double cpu_time = get_milliseconds() - cpu_start;

    // Compare the results
    float largest_error = 0.0f;
    for (int index = 0; index < count; index++) {
        largest_error = fmaxf(largest_error, fabsf(result[index] - expected[index]));
    }

    bool passed = largest_error < 0.001f;
    printf("Single Precision A * X + Y on %d elements\n", count);
    printf("Largest error: %g\n", largest_error);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
