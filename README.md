# CUDAForMac

Run simple CUDA kernels on a Mac.

CUDA code normally needs an NVIDIA GPU. This project translates CUDA kernels to Metal, Apple's GPU language, so the same `.cu` file can run on Apple Silicon.

## How it will work

1. **Translator:** a Python script reads the kernels in a `.cu` file and rewrites them as Metal code. For example, `threadIdx` becomes Metal's thread position, and `__shared__` memory becomes `threadgroup` memory.
2. **Runtime:** a small library provides the CUDA functions that the rest of the program calls, such as `cudaMalloc` and `cudaMemcpy`, and runs them with Metal.
3. **Demos:** each example runs a CUDA kernel on the Mac's GPU and checks the result against the same calculation on the CPU.

## Limits

This covers a small part of CUDA, enough for simple kernels. Apple GPUs do not support `double`, so kernels need to use `float`. Textures, multiple GPUs, and CUDA libraries such as cuBLAS are not supported.
