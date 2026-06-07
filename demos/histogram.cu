// Histogram (counting how often each value appears)

#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <vector>

#include "cuda_runtime.h"
#include "helpers/image.h"
#include "helpers/timer.h"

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

    // Create values by adding four random numbers, which makes middle values more common
    std::vector<int> values(count), bins(bin_count), expected(bin_count, 0);
    for (int index = 0; index < count; index++) {
        values[index] = rand() % 16 + rand() % 16 + rand() % 16 + rand() % 16;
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

    // Draw a bar for each bin, where the largest bin fills the height of the image
    const int bar_width = 12;
    const int width = bin_count * bar_width;
    const int height = 400;
    int largest_bin = *std::max_element(bins.begin(), bins.end());

    Image image;
    for (int row = 0; row < height; row++) {
        for (int column = 0; column < width; column++) {
            int bar_height = (long)bins[column / bar_width] * height / largest_bin;

            // Leave a small gap between the bars
            bool inside_bar = height - row <= bar_height && column % bar_width < bar_width - 2;
            image.push_back(inside_bar ? 90 : 0);
            image.push_back(inside_bar ? 170 : 0);
            image.push_back(inside_bar ? 255 : 0);
        }
    }

    bool passed = different_bins == 0;
    printf("Histogram of %d values in %d bins\n", count, bin_count);
    printf("Different bins: %d\n", different_bins);
    save_png("results/histogram.png", width, height, image);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
