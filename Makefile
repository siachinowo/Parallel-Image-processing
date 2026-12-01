# Build with:   make            (needs nvcc, the CUDA compiler)
# Other GPUs:   make ARCH=sm_75 (T4 = sm_75, V100 = sm_70, A100 = sm_80, L4 = sm_89)
# Clean up:     make clean
#
# Everything is compiled by nvcc in one command: it sends the .cpp files to g++ and the .cu file to the GPU compiler.
# -O2 is used for the CPU code too, so the CPU baseline is a fair, optimised (but single-threaded) one.

NVCC  ?= nvcc
ARCH  ?= native
FLAGS  = -O2 -std=c++17 -arch=$(ARCH) -Ithird_party -Isrc

SRC = src/main.cpp src/image.cpp src/cpu_filters.cpp src/gpu_filters.cu

imgproc: $(SRC) $(wildcard src/*.h)
	$(NVCC) $(FLAGS) $(SRC) -o imgproc

clean:
	rm -f imgproc

.PHONY: clean
