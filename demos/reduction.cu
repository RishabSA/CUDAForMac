// Reduction

#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"

const int block_size = 256;

// Each block adds up its own part of the list
__global__ void sum_blocks(int count, const int* values, int* block_sums) {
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

int main() {
    const int count = 1000000;
    const int block_count = (count + block_size - 1) / block_size;

    // Create the numbers and add them up on the CPU
    std::vector<int> values(count), block_sums(block_count);
    int expected = 0;
    for (int index = 0; index < count; index++) {
        values[index] = index % 100;
        expected += values[index];
    }

    // Copy the numbers to the GPU
    int* gpu_values;
    int* gpu_block_sums;
    cudaMalloc((void**)&gpu_values, count * sizeof(int));
    cudaMalloc((void**)&gpu_block_sums, block_count * sizeof(int));
    cudaMemcpy(gpu_values, values.data(), count * sizeof(int), cudaMemcpyHostToDevice);

    sum_blocks<<<block_count, block_size>>>(count, gpu_values, gpu_block_sums);

    cudaMemcpy(block_sums.data(), gpu_block_sums, block_count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(gpu_values);
    cudaFree(gpu_block_sums);

    // Add the block sums together to get the final total
    int total = 0;
    for (int block_sum : block_sums) {
        total += block_sum;
    }

    bool passed = total == expected;
    printf("Reduction of %d numbers\n", count);
    printf("GPU total: %d\n", total);
    printf("CPU total: %d\n", expected);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
