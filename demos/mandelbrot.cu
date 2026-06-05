// Mandelbrot Set

#include <math.h>
#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"
#include "timer.h"

// Counts how many steps a point takes to escape, up to the maximum
__host__ __device__ int count_steps(float point_x, float point_y, int maximum_steps) {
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

// Calculates the image with one thread for each pixel
__global__ void mandelbrot(int width, int height, int maximum_steps, int* steps) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (column < width && row < height) {
        // Turn the pixel into a point between -2 and 1 across, and -1 and 1 down
        float point_x = -2.0f + 3.0f * column / width;
        float point_y = -1.0f + 2.0f * row / height;

        steps[row * width + column] = count_steps(point_x, point_y, maximum_steps);
    }
}

int main() {
    const int width = 1536;
    const int height = 1024;
    const int block_size = 16;
    const int maximum_steps = 200;
    const char* image_path = "build/mandelbrot.ppm";

    std::vector<int> steps(width * height), expected(width * height);
    size_t memory_size = steps.size() * sizeof(int);
    int* gpu_steps;
    cudaMalloc((void**)&gpu_steps, memory_size);

    // Launch once with nothing to do, so the time to compile the kernel is not counted
    mandelbrot<<<1, 1>>>(0, 0, maximum_steps, gpu_steps);

    // The image size divides evenly into blocks
    dim3 grid(width / block_size, height / block_size);
    dim3 block(block_size, block_size);
    double gpu_start = get_milliseconds();
    mandelbrot<<<grid, block>>>(width, height, maximum_steps, gpu_steps);
    cudaDeviceSynchronize();
    double gpu_time = get_milliseconds() - gpu_start;

    cudaMemcpy(steps.data(), gpu_steps, memory_size, cudaMemcpyDeviceToHost);
    cudaFree(gpu_steps);

    // Do the same calculation on the CPU
    double cpu_start = get_milliseconds();
    for (int row = 0; row < height; row++) {
        for (int column = 0; column < width; column++) {
            float point_x = -2.0f + 3.0f * column / width;
            float point_y = -1.0f + 2.0f * row / height;

            expected[row * width + column] = count_steps(point_x, point_y, maximum_steps);
        }
    }
    double cpu_time = get_milliseconds() - cpu_start;

    // Count the pixels that differ
    int different_pixels = 0;
    for (int index = 0; index < width * height; index++) {
        if (steps[index] != expected[index]) {
            different_pixels++;
        }
    }

    // Save the image, with points that never escape in black and slower points brighter
    FILE* image = fopen(image_path, "wb");
    fprintf(image, "P6\n%d %d\n255\n", width, height);
    for (int step_count : steps) {
        float brightness = 0.0f;
        if (step_count < maximum_steps) {
            brightness = sqrtf((float)step_count / maximum_steps);
        }

        int red = 255 * brightness * brightness;
        int green = 255 * brightness;
        int blue = 255 * sqrtf(brightness);
        fprintf(image, "%c%c%c", red, green, blue);
    }
    fclose(image);

    bool passed = different_pixels == 0;
    printf("Mandelbrot image of %d x %d pixels\n", width, height);
    printf("Different pixels: %d\n", different_pixels);
    printf("Saved to %s\n", image_path);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
