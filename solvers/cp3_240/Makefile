CXX      ?= clang++
NVCC     ?= nvcc
SM       ?= 120
CXXFLAGS ?= -O3 -std=c++20 -pthread -Wall -Wextra -Werror
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(SM) --use_fast_math -Xcompiler "-pthread -Wall -Wextra"

.PHONY: all clean test gpu

all: las_cpu

las_cpu: las_cpu.cpp las_common.h
	$(CXX) $(CXXFLAGS) las_cpu.cpp -o las_cpu

las_gpu: las_gpu.cu las_common.h
	$(NVCC) $(NVCCFLAGS) las_gpu.cu -o las_gpu

gpu: las_gpu

test: las_cpu
	./las_cpu --self-test

clean:
	rm -f las_cpu las_gpu
