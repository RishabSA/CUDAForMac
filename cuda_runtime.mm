#import <Metal/Metal.h>

#include <cxxabi.h>
#include <dlfcn.h>
#include <map>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <vector>

#include "cuda_runtime.h"

static id<MTLDevice> device = MTLCreateSystemDefaultDevice();

// Every allocated buffer, stored by the address the program sees
static std::map<void*, id<MTLBuffer>> buffers;

// Saved for cudaGetLastError
static cudaError_t last_error = cudaSuccess;

// Launch details
static dim3 launch_grid_size;
static dim3 launch_block_size;
static std::vector<std::vector<char>> launch_arguments;

static void stop_with_error(NSString* message) {
    fprintf(stderr, "CUDAForMac error: %s\n", message.UTF8String);
    exit(1);
}

cudaError_t cudaMalloc(void** pointer, size_t size) {
    id<MTLBuffer> buffer = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (buffer == nullptr) {
        last_error = cudaErrorMemoryAllocation;
        return last_error;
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
        last_error = cudaErrorInvalidDevicePointer;
        return last_error;
    }

    return cudaSuccess;
}

cudaError_t cudaMemcpy(void* destination, const void* source, size_t size, cudaMemcpyKind kind) {
    // CPU and GPU share memory on Apple Silicon
    memcpy(destination, source, size);
    return cudaSuccess;
}

cudaError_t cudaMemset(void* pointer, int value, size_t size) {
    memset(pointer, value, size);
    return cudaSuccess;
}

cudaError_t cudaDeviceSynchronize() {
    return cudaSuccess;
}

cudaError_t cudaGetLastError() {
    cudaError_t error = last_error;
    last_error = cudaSuccess;

    return error;
}

// Compiles the Metal file that sits next to the program, such as build/saxpy.metal for build/saxpy
static id<MTLLibrary> load_metal_library() {
    NSString* metal_path = [NSBundle.mainBundle.executablePath stringByAppendingPathExtension:@"metal"];
    NSError* error = nullptr;

    NSString* source = [NSString stringWithContentsOfFile:metal_path encoding:NSUTF8StringEncoding error:&error];
    if (source == nullptr) {
        stop_with_error(error.localizedDescription);
    }

    MTLCompileOptions* options = [MTLCompileOptions new];
    options.mathMode = MTLMathModeSafe;

    id<MTLLibrary> library = [device newLibraryWithSource:source options:options error:&error];
    if (library == nullptr) {
        stop_with_error(error.localizedDescription);
    }

    return library;
}

// Clang names the CPU side of a kernel "__device_stub__name(int, float)", so return "name"
static std::string get_kernel_name(const void* kernel) {
    Dl_info symbol;
    dladdr(kernel, &symbol);

    char* readable_name = abi::__cxa_demangle(symbol.dli_sname, nullptr, nullptr, nullptr);
    std::string name = readable_name;
    free(readable_name);

    size_t start = strlen("__device_stub__");
    return name.substr(start, name.find('(') - start);
}

// A launch calls cudaConfigureCall, then cudaSetupArgument for each argument, then cudaLaunch
cudaError_t cudaConfigureCall(dim3 grid_size, dim3 block_size, size_t shared_size, cudaStream_t stream) {
    launch_grid_size = grid_size;
    launch_block_size = block_size;
    launch_arguments.clear();

    return cudaSuccess;
}

extern "C" cudaError_t cudaSetupArgument(const void* argument, size_t size, size_t offset) {
    const char* bytes = (const char*)argument;
    launch_arguments.push_back(std::vector<char>(bytes, bytes + size));

    return cudaSuccess;
}

static void set_kernel_argument(id<MTLComputeCommandEncoder> encoder, const std::vector<char>& argument, int index) {
    // Check if the argument is a pointer into a buffer
    if (argument.size() == sizeof(void*)) {
        char* pointer;
        memcpy(&pointer, argument.data(), sizeof(pointer));

        for (const auto& [start, buffer] : buffers) {
            size_t offset = pointer - (char*)start;
            if (offset < buffer.length) {
                [encoder setBuffer:buffer offset:offset atIndex:index];
                return;
            }
        }
    }

    [encoder setBytes:argument.data() length:argument.size() atIndex:index];
}

extern "C" cudaError_t cudaLaunch(const void* kernel) {
    @autoreleasepool {
        static id<MTLLibrary> library = load_metal_library();
        static id<MTLCommandQueue> command_queue = [device newCommandQueue];

        // Find the translated kernel
        NSString* kernel_name = @(get_kernel_name(kernel).c_str());
        id<MTLFunction> function = [library newFunctionWithName:kernel_name];
        if (function == nullptr) {
            stop_with_error([NSString stringWithFormat:@"Kernel %@ is not in the Metal file", kernel_name]);
        }

        NSError* error = nullptr;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nullptr) {
            stop_with_error(error.localizedDescription);
        }

        // Apple GPUs have a limit on how many threads can be in one block
        unsigned long threads_per_block = (unsigned long)launch_block_size.x * launch_block_size.y * launch_block_size.z;
        if (threads_per_block > pipeline.maxTotalThreadsPerThreadgroup) {
            stop_with_error([NSString stringWithFormat:@"Kernel %@ uses %lu threads per block, but the limit is %lu", kernel_name, threads_per_block, pipeline.maxTotalThreadsPerThreadgroup]);
        }

        id<MTLCommandBuffer> command_buffer = [command_queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command_buffer computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];

        for (int index = 0; index < launch_arguments.size(); index++) {
            set_kernel_argument(encoder, launch_arguments[index], index);
        }

        // A CUDA block is a Metal threadgroup
        MTLSize grid = MTLSizeMake(launch_grid_size.x, launch_grid_size.y, launch_grid_size.z);
        MTLSize block = MTLSizeMake(launch_block_size.x, launch_block_size.y, launch_block_size.z);
        [encoder dispatchThreadgroups:grid threadsPerThreadgroup:block];
        [encoder endEncoding];

        // Run the kernel and wait for it to finish
        [command_buffer commit];
        [command_buffer waitUntilCompleted];
        if (command_buffer.error != nullptr) {
            stop_with_error(command_buffer.error.localizedDescription);
        }
    }

    return cudaSuccess;
}
