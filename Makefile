DEMOS = saxpy matrix_multiply mandelbrot reduction histogram atomics n_body

METAL_CPP_VERSION = release/metal-cpp_macOS15.2_iOS18.2

CXXFLAGS = -std=c++17 -O2 -Wall -I.

# nvcc includes cuda_runtime.h in every .cu file, so do the same here
CUDAFLAGS = -x cuda --cuda-host-only -nocudainc -nocudalib -include cuda_runtime.h

.PHONY: all clean $(DEMOS)

all: $(DEMOS)

# Build and run one demo, such as "make saxpy"
$(DEMOS): %: build/% build/%.metal | results
	./build/$@

build/%: build/%.o build/cuda_runtime.o build/image.o build/timer.o
	clang++ $^ -framework Metal -framework Foundation -framework CoreGraphics -framework ImageIO -o $@

build/%.o: demos/%.cu demos/helpers/timer.h demos/helpers/image.h cuda_runtime.h | build
	clang++ $(CXXFLAGS) $(CUDAFLAGS) -c $< -o $@

build/cuda_runtime.o: cuda_runtime.cpp cuda_runtime.h | build metal-cpp
	clang++ $(CXXFLAGS) -isystem metal-cpp -c $< -o $@

build/%.o: demos/helpers/%.cpp demos/helpers/%.h | build
	clang++ $(CXXFLAGS) -c $< -o $@

build/%.metal: demos/%.cu translator.py cuda_runtime.h cuda_functions.metal | build
	uv run translator.py $< $@

# Download Apple's C++ headers for Metal
metal-cpp:
	git -c advice.detachedHead=false clone --quiet --depth 1 --branch $(METAL_CPP_VERSION) https://github.com/apple/metal-cpp

build results:
	mkdir -p $@

clean:
	rm -rf build
