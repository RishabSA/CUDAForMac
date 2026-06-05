// Histogram (counting how often each value appears)

#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"
#include "timer.h"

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

    // Create the values
    std::vector<int> values(count), bins(bin_count), expected(bin_count, 0);
    for (int index = 0; index < count; index++) {
        values[index] = (index % 1000) * (index % 7) % bin_count;
    }

    // Count them on the CPU
    double cpu_start = get_milliseconds();
    for (int index = 0; index < count; index++) {
        expected[values[index]]++;
    }
    double cpu_time = get_milliseconds() - cpu_start;

    // Copy the values to the GPU and set every bin to 0
    int* gpu_values;
    int* gpu_bins;
    cudaMalloc((void**)&gpu_values, count * sizeof(int));
    cudaMalloc((void**)&gpu_bins, bin_count * sizeof(int));
    cudaMemcpy(gpu_values, values.data(), count * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemset(gpu_bins, 0, bin_count * sizeof(int));

    // Launch once with nothing to do, so the time to compile the kernel is not counted
    histogram<<<1, 1>>>(0, gpu_values, gpu_bins);

    int block_count = (count + block_size - 1) / block_size;
    double gpu_start = get_milliseconds();
    histogram<<<block_count, block_size>>>(count, gpu_values, gpu_bins);
    cudaDeviceSynchronize();
    double gpu_time = get_milliseconds() - gpu_start;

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
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
