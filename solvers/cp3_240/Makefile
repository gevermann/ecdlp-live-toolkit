CC           ?= cc
CXX          ?= c++
NVCC         ?= nvcc
SM           ?= 89
UNAME_S      := $(shell uname -s)
UNAME_M      := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS   ?= -mcpu=native
else
ARCH_FLAGS   ?= -march=native
endif
CXXFLAGS     ?= -O3 $(ARCH_FLAGS) -std=c++20 -pthread -Wall -Wextra -Werror
EMU_CXXFLAGS ?= -O3 -std=c++17 -pthread -Wall -Wextra -Werror
NVCCFLAGS    ?= -O3 -std=c++17 -arch=sm_$(SM) --use_fast_math -Xcompiler "-pthread -Wall -Wextra"
ifeq ($(UNAME_S),Darwin)
GMP_OMP_FLAGS ?= -Xpreprocessor -fopenmp -I/opt/homebrew/include -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/lib -L/opt/homebrew/opt/libomp/lib -lomp -lgmp -lm
else
GMP_OMP_FLAGS ?= -fopenmp -lgmp -lm
endif

.PHONY: all clean test test-gpu-emu gpu init-split

all: las_cpu

las_cpu: las_cpu.cpp las_common.h cofac_u192.hpp
	$(CXX) $(CXXFLAGS) las_cpu.cpp -o las_cpu

las_gpu: las_gpu.cu las_gpu_kernels.h las_common.h
	$(NVCC) $(NVCCFLAGS) las_gpu.cu -o las_gpu

test_gpu_emu: test_gpu_emu.cpp las_gpu_kernels.h las_common.h
	$(CXX) $(EMU_CXXFLAGS) test_gpu_emu.cpp -o test_gpu_emu

init_split_sieve: init_split_sieve.c
	$(CC) -O3 init_split_sieve.c $(GMP_OMP_FLAGS) -o init_split_sieve

init-split: init_split_sieve

gpu: las_gpu

test: las_cpu test_gpu_emu
	./las_cpu --self-test
	./test_gpu_emu
	python3 -W error::ResourceWarning test_colab_g4_runner.py

test-gpu-emu: test_gpu_emu
	./test_gpu_emu

clean:
	rm -f las_cpu las_gpu test_gpu_emu init_split_sieve
