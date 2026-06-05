# CUDAForMac

Run simple CUDA kernels on a Mac.

CUDA code normally needs an NVIDIA GPU. This project translates CUDA kernels to Metal, Apple's GPU language, so the same `.cu` file can run on Apple Silicon.

## Running the demos

You need a Mac with Apple Silicon, macOS 15 or newer, [Xcode](https://developer.apple.com/xcode/), and [uv](https://docs.astral.sh/uv/).

```
make saxpy
```

This translates, builds, and runs one demo. Use `make` to run all of them.

| Demo | What it does |
| --- | --- |
| `saxpy` | Computes `scale * x + y` for a million numbers |
| `matrix_multiply` | Multiplies two 500 x 500 matrices |
| `mandelbrot` | Draws the Mandelbrot set and saves it to `build/mandelbrot.ppm` |
| `reduction` | Adds up a million numbers using shared memory |
| `histogram` | Counts how often each value appears using atomics |
| `atomics` | Checks every atomic function with many threads at once |

Each demo does the same calculation on the CPU, shows how long the GPU and CPU took, and prints `PASSED` if the results match.

To run your own kernel, add a `.cu` file to `demos/` and put its name in the `DEMOS` list in the `Makefile`.

## How it works

1. **Translator:** `translator.py` reads the kernels in a `.cu` file with clang and rewrites them as Metal code. For example, pointers become GPU buffers, and `__shared__` memory becomes `threadgroup` memory.
2. **Runtime:** `cuda_runtime.mm` provides the CUDA functions that the rest of the program calls, such as `cudaMalloc` and `cudaMemcpy`, and launches the kernels with Metal.
3. **Build:** the `Makefile` compiles the CPU side of the `.cu` file with clang, which already understands CUDA syntax such as `kernel<<<grid, block>>>()`.

## What works

- `cudaMalloc`, `cudaFree`, `cudaMemcpy`, `cudaMemset`, `cudaDeviceSynchronize` and `cudaGetLastError`
- `threadIdx`, `blockIdx`, `blockDim` and `gridDim`, in up to three dimensions
- `__device__` helper functions
- `#define` and `const` values at the top of the file
- Structs, and vector types such as `float2`, `float3` and `float4`
- `__shared__` memory and `__syncthreads()`
- All of CUDA's basic atomic functions, such as `atomicAdd`, `atomicMax` and `atomicCAS`
- Common `float` math functions such as `sqrtf`, `expf` and `powf`

## Limits

This covers a small part of CUDA, enough for simple kernels. Apple GPUs do not support `double`, so kernels need to use `float`. Textures, templates, multiple GPUs, and CUDA libraries such as cuBLAS are not supported.
