#import <Metal/Metal.h>

#include <map>
#include <string.h>

#include "cuda_runtime.h"

static id<MTLDevice> device = MTLCreateSystemDefaultDevice();

// Every allocated buffer, stored by the address the program sees
static std::map<void*, id<MTLBuffer>> buffers;

cudaError_t cudaMalloc(void** pointer, size_t size) {
    id<MTLBuffer> buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (buffer == nullptr) {
        return cudaErrorMemoryAllocation;
    }

    *pointer = buffer.contents;
    buffers[*pointer] = buffer;

    return cudaSuccess;
}

cudaError_t cudaFree(void* pointer) {
    // CUDA allows freeing a null pointer
    if (pointer == nullptr) {
        return cudaSuccess;
    }

    // Removing the buffer from the map releases its memory
    if (buffers.erase(pointer) == 0) {
        return cudaErrorInvalidDevicePointer;
    }

    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* destination, const void* source, size_t size, cudaMemcpyKind kind) {
    // The CPU and GPU share memory on Apple Silicon, so every direction is a normal copy
    memcpy(destination, source, size);
    return cudaSuccess;
}
