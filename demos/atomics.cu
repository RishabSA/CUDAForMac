// Atomics

#include <stdio.h>

#include <vector>

#include "cuda_runtime.h"
#include "helpers/timer.h"

// One value for each atomic function
struct Results {
    int added;
    int subtracted;
    int smallest;
    int largest;
    int and_bits;
    int or_bits;
    int xor_bits;
    int exchanged;
    int exchanged_total;
    int claimed;
    int claim_count;
    unsigned int counted_up;
    unsigned int counted_down;
};

const unsigned int counter_limit = 99;

__global__ void run_atomics(int count, const int* values, Results* results) {
    __shared__ int block_largest;

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int value = index < count ? values[index] : 0;

    // Find the largest value in this block using shared memory
    if (threadIdx.x == 0) {
        block_largest = 0;
    }
    __syncthreads();
    atomicMax(&block_largest, value);
    __syncthreads();

    if (threadIdx.x == 0) {
        atomicMax(&results->largest, block_largest);
    }

    if (index < count) {
        atomicAdd(&results->added, value);
        atomicSub(&results->subtracted, value);
        atomicMin(&results->smallest, value);
        atomicAnd(&results->and_bits, value);
        atomicOr(&results->or_bits, value);
        atomicXor(&results->xor_bits, value);

        // Swap in a new value and add up the old ones, so no value gets lost
        int old_value = atomicExch(&results->exchanged, value);
        atomicAdd(&results->exchanged_total, old_value);

        // Every thread tries to change 0 to 1, but only the first one can
        if (atomicCAS(&results->claimed, 0, 1) == 0) {
            atomicAdd(&results->claim_count, 1);
        }

        atomicInc(&results->counted_up, counter_limit);
        atomicDec(&results->counted_down, counter_limit);
    }
}

bool passed = true;

void check(const char* name, int result, int expected) {
    printf("%-10s GPU: %-10d CPU: %d\n", name, result, expected);

    if (result != expected) {
        passed = false;
    }
}

int main() {
    const int count = 100050;
    const int block_size = 256;

    // Results that need a starting value other than 0
    Results results = {};
    results.smallest = 1000000;
    results.and_bits = -1;
    Results expected = results;

    // Create the values
    std::vector<int> values(count);
    for (int index = 0; index < count; index++) {
        values[index] = (index * 37 % 1000 + 1) * 8 + 5;
    }

    // Do the same work on the CPU, one value at a time
    double cpu_start = get_milliseconds();
    for (int value : values) {
        expected.added += value;
        expected.subtracted -= value;
        expected.smallest = value < expected.smallest ? value : expected.smallest;
        expected.largest = value > expected.largest ? value : expected.largest;
        expected.and_bits &= value;
        expected.or_bits |= value;
        expected.xor_bits ^= value;
        expected.counted_up = expected.counted_up >= counter_limit ? 0 : expected.counted_up + 1;
        expected.counted_down = expected.counted_down == 0 ? counter_limit : expected.counted_down - 1;
    }
    double cpu_time = get_milliseconds() - cpu_start;

    // Copy the values to the GPU
    int* gpu_values;
    Results* gpu_results;
    cudaMalloc((void**)&gpu_values, count * sizeof(int));
    cudaMalloc((void**)&gpu_results, sizeof(Results));
    cudaMemcpy(gpu_values, values.data(), count * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(gpu_results, &results, sizeof(Results), cudaMemcpyHostToDevice);

    // Launch once with nothing to do, so the time to compile the kernel is not counted
    run_atomics<<<1, 1>>>(0, gpu_values, gpu_results);

    int block_count = (count + block_size - 1) / block_size;
    double gpu_start = get_milliseconds();
    run_atomics<<<block_count, block_size>>>(count, gpu_values, gpu_results);
    cudaDeviceSynchronize();
    double gpu_time = get_milliseconds() - gpu_start;

    cudaMemcpy(&results, gpu_results, sizeof(Results), cudaMemcpyDeviceToHost);
    cudaFree(gpu_values);
    cudaFree(gpu_results);

    check("atomicAdd", results.added, expected.added);
    check("atomicSub", results.subtracted, expected.subtracted);
    check("atomicMin", results.smallest, expected.smallest);
    check("atomicMax", results.largest, expected.largest);
    check("atomicAnd", results.and_bits, expected.and_bits);
    check("atomicOr", results.or_bits, expected.or_bits);
    check("atomicXor", results.xor_bits, expected.xor_bits);
    check("atomicExch", results.exchanged_total + results.exchanged, expected.added);
    check("atomicCAS", results.claim_count, 1);
    check("atomicInc", results.counted_up, expected.counted_up);
    check("atomicDec", results.counted_down, expected.counted_down);
    printf("GPU time: %.2f ms\n", gpu_time);
    printf("CPU time: %.2f ms\n", cpu_time);
    printf("%s\n", passed ? "PASSED" : "FAILED");

    return passed ? 0 : 1;
}
