DEMOS = saxpy matrix_multiply mandelbrot reduction histogram atomics

CXXFLAGS = -std=c++17 -O2 -Wall -I.

# nvcc includes cuda_runtime.h in every .cu file, so do the same here
CUDAFLAGS = -x cuda --cuda-host-only -nocudainc -nocudalib -include cuda_runtime.h

.PHONY: all clean $(DEMOS)

all: $(DEMOS)

# Build and run one demo, such as "make saxpy"
$(DEMOS): %: build/% build/%.metal
	./build/$@

build/%: build/%.o build/cuda_runtime.o
	clang++ $^ -framework Metal -framework Foundation -o $@

build/%.o: demos/%.cu demos/timer.h cuda_runtime.h | build
	clang++ $(CXXFLAGS) $(CUDAFLAGS) -c $< -o $@

build/cuda_runtime.o: cuda_runtime.mm cuda_runtime.h | build
	clang++ $(CXXFLAGS) -fobjc-arc -c $< -o $@

build/%.metal: demos/%.cu translator.py cuda_runtime.h cuda_functions.metal | build
	uv run translator.py $< $@

build:
	mkdir -p build

clean:
	rm -rf build
