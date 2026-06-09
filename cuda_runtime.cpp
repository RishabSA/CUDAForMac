#define NS_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION
#include <Metal/Metal.hpp>

#include <cxxabi.h>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <sstream>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <vector>

#include "cuda_runtime.h"

static MTL::Device* device = MTL::CreateSystemDefaultDevice();

// Every allocated buffer, stored by the address the program sees
static std::map<void*, NS::SharedPtr<MTL::Buffer>> buffers;

static cudaError_t last_error = cudaSuccess;

// Launch details
static dim3 launch_grid_size;
static dim3 launch_block_size;
static std::vector<std::vector<char>> launch_arguments;

static void stop_with_error(const std::string& message) {
    fprintf(stderr, "CUDAForMac error: %s\n", message.c_str());
    exit(1);
}

cudaError_t cudaMalloc(void** pointer, size_t size) {
    if (size == 0) {
        *pointer = nullptr;
        return cudaSuccess;
    }

    NS::SharedPtr<MTL::Buffer> buffer = NS::TransferPtr(device->newBuffer(size, MTL::ResourceStorageModeShared));
    if (!buffer) {
        last_error = cudaErrorMemoryAllocation;
        return last_error;
    }

    *pointer = buffer->contents();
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

static NS::String* make_metal_string(const std::string& text) {
    return NS::String::string(text.c_str(), NS::UTF8StringEncoding);
}

// Compiles the Metal file that sits next to the program, such as build/saxpy.metal for build/saxpy
static MTL::Library* load_metal_library() {
    std::string metal_path = NS::Bundle::mainBundle()->executablePath()->utf8String();
    metal_path += ".metal";

    std::ifstream file(metal_path);
    if (!file) {
        stop_with_error("Could not open " + metal_path);
    }

    std::stringstream source;
    source << file.rdbuf();

    NS::SharedPtr<MTL::CompileOptions> options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setMathMode(MTL::MathModeSafe);

    NS::Error* error = nullptr;
    MTL::Library* library = device->newLibrary(make_metal_string(source.str()), options.get(), &error);
    if (library == nullptr) {
        stop_with_error(error->localizedDescription()->utf8String());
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

static void set_kernel_argument(MTL::ComputeCommandEncoder* encoder, const std::vector<char>& argument, int index) {
    // Check if the argument is a pointer into a buffer
    if (argument.size() == sizeof(void*)) {
        char* pointer;
        memcpy(&pointer, argument.data(), sizeof(pointer));

        for (const auto& [start, buffer] : buffers) {
            size_t offset = pointer - (char*)start;
            if (offset < buffer->length()) {
                encoder->setBuffer(buffer.get(), offset, index);
                return;
            }
        }
    }

    encoder->setBytes(argument.data(), argument.size(), index);
}

extern "C" cudaError_t cudaLaunch(const void* kernel) {
    // Releases the temporary Metal objects when this function ends
    NS::SharedPtr<NS::AutoreleasePool> pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());

    static MTL::Library* library = load_metal_library();
    static MTL::CommandQueue* command_queue = device->newCommandQueue();

    // Find the translated kernel
    std::string kernel_name = get_kernel_name(kernel);
    NS::SharedPtr<MTL::Function> function = NS::TransferPtr(library->newFunction(make_metal_string(kernel_name)));
    if (!function) {
        stop_with_error("Kernel " + kernel_name + " is not in the Metal file");
    }

    NS::Error* error = nullptr;
    NS::SharedPtr<MTL::ComputePipelineState> pipeline = NS::TransferPtr(device->newComputePipelineState(function.get(), &error));
    if (!pipeline) {
        stop_with_error(error->localizedDescription()->utf8String());
    }

    // Apple GPUs have a limit on how many threads can be in one block
    unsigned long threads_per_block = (unsigned long)launch_block_size.x * launch_block_size.y * launch_block_size.z;
    unsigned long thread_limit = pipeline->maxTotalThreadsPerThreadgroup();
    if (threads_per_block > thread_limit) {
        stop_with_error("Kernel " + kernel_name + " uses " + std::to_string(threads_per_block) + " threads per block, but the limit is " + std::to_string(thread_limit));
    }

    MTL::CommandBuffer* command_buffer = command_queue->commandBuffer();
    MTL::ComputeCommandEncoder* encoder = command_buffer->computeCommandEncoder();
    encoder->setComputePipelineState(pipeline.get());

    for (int index = 0; index < launch_arguments.size(); index++) {
        set_kernel_argument(encoder, launch_arguments[index], index);
    }

    // A CUDA block is a Metal threadgroup
    MTL::Size grid(launch_grid_size.x, launch_grid_size.y, launch_grid_size.z);
    MTL::Size block(launch_block_size.x, launch_block_size.y, launch_block_size.z);
    encoder->dispatchThreadgroups(grid, block);
    encoder->endEncoding();

    // Run the kernel and wait for it to finish
    command_buffer->commit();
    command_buffer->waitUntilCompleted();
    if (command_buffer->error() != nullptr) {
        stop_with_error(command_buffer->error()->localizedDescription()->utf8String());
    }

    return cudaSuccess;
}
