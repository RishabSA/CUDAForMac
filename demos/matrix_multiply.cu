// Matrix Multiplication

#include <math.h>
#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"
#include "helpers/timer.h"

// Computes result = first * second, with one thread for each value in the result
__global__ void matrix_multiply(int size, const float* first, const float* second, float* result) {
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

int main() {
    const int size = 500;
    const int block_size = 16;
    const int value_count = size * size;

    // Create two matrices, stored one row after another
    std::vector<float> first(value_count), second(value_count), result(value_count), expected(value_count);
    for (int index = 0; index < value_count; index++) {
        first[index] = (index % 7) * 0.5f;
        second[index] = (index % 5) - 2.0f;
    }

    // Copy to the GPU
    size_t memory_size = value_count * sizeof(float);
    float* gpu_first;
    float* gpu_second;
    float* gpu_result;
    cudaMalloc((void**)&gpu_first, memory_size);
    cudaMalloc((void**)&gpu_second, memory_size);
    cudaMalloc((void**)&gpu_result, memory_size);
    cudaMemcpy(gpu_first, first.data(), memory_size, cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_second, second.data(), memory_size, cudaMemcpyHostToDevice);

    // Launch once with nothing to do, so the time to compile the kernel is not counted
    matrix_multiply<<<1, 1>>>(0, gpu_first, gpu_second, gpu_result);

    // Run the kernel on a 2D grid that covers the whole result
    int block_count = (size + block_size - 1) / block_size;
    double gpu_start = get_milliseconds();
    matrix_multiply<<<dim3(block_count, block_count), dim3(block_size, block_size)>>>(size, gpu_first, gpu_second, gpu_result);
    cudaDeviceSynchronize();
    double gpu_time = get_milliseconds() - gpu_start;

    cudaMemcpy(result.data(), gpu_result, memory_size, cudaMemcpyDeviceToHost);
    cudaFree(gpu_first);
    cudaFree(gpu_second);
    cudaFree(gpu_result);

    // Do the same calculation on the CPU
    double cpu_start = get_milliseconds();
    for (int row = 0; row < size; row++) {
        for (int column = 0; column < size; column++) {
            float total = 0.0f;
            for (int index = 0; index < size; index++) {
                total += first[row * size + index] * second[index * size + column];
            }

            expected[row * size + column] = total;
        }
    }
    double cpu_time = get_milliseconds() - cpu_start;

    // Compare the results
    float largest_error = 0.0f;
    for (int index = 0; index < value_count; index++) {
        largest_error = fmaxf(largest_error, fabsf(result[index] - expected[index]));
    }

    bool passed = largest_error < 0.001f;
    printf("Matrix multiply on two %d x %d matrices\n", size, size);
    printf("Largest error: %g\n", largest_error);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
