// Histogram (counting how often each value appears)

#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"

const int bin_count = 64;

// Each thread reads one value and adds 1 to the bin for that value
__global__ void histogram(int count, const int* values, int* bins) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < count) {
        // Many threads can use the same bin at once, so the addition has to be atomic
        atomicAdd(&bins[values[index]], 1);
    }
}

int main() {
    const int count = 1000000;
    const int block_size = 256;

    // Create the values and count them on the CPU
    std::vector<int> values(count), bins(bin_count, 0), expected(bin_count, 0);
    for (int index = 0; index < count; index++) {
        values[index] = (index % 1000) * (index % 7) % bin_count;
        expected[values[index]]++;
    }

    // Copy the values and the empty bins to the GPU
    int* gpu_values;
    int* gpu_bins;
    cudaMalloc((void**)&gpu_values, count * sizeof(int));
    cudaMalloc((void**)&gpu_bins, bin_count * sizeof(int));
    cudaMemcpy(gpu_values, values.data(), count * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_bins, bins.data(), bin_count * sizeof(int), cudaMemcpyHostToDevice);

    int block_count = (count + block_size - 1) / block_size;
    histogram<<<block_count, block_size>>>(count, gpu_values, gpu_bins);

    cudaMemcpy(bins.data(), gpu_bins, bin_count * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(gpu_values);
    cudaFree(gpu_bins);

    // Count the bins that differ from the CPU
    int different_bins = 0;
    for (int bin = 0; bin < bin_count; bin++) {
        if (bins[bin] != expected[bin]) {
            different_bins++;
        }
    }

    bool passed = different_bins == 0;
    printf("Histogram of %d values in %d bins\n", count, bin_count);
    printf("Different bins: %d\n", different_bins);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
