CXX       ?= c++
NVCC      ?= nvcc
SM        ?= 89
UNAME_M   := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif
CXXFLAGS  ?= -O3 $(ARCH_FLAGS) -std=c++20 -Wall -Wextra -Werror -pthread
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler "-Wall -Wextra"

.PHONY: all test bench plan gpu clean

all: bn128_cc

bn128_cc: bn128_cc.cpp bn128_cc_field.hpp bn128_cc_config.hpp bn128_cc_comb.hpp bn128_cc_ntt.hpp bn128_cc_engine.hpp
	$(CXX) $(CXXFLAGS) bn128_cc.cpp -o bn128_cc

bn128_cc_gpu: bn128_cc_gpu.cu
	$(NVCC) $(NVCCFLAGS) bn128_cc_gpu.cu -o bn128_cc_gpu

gpu: bn128_cc_gpu

test: bn128_cc
	./bn128_cc selftest

bench: bn128_cc
	./bn128_cc bench

plan: bn128_cc
	./bn128_cc plan

clean:
	rm -f bn128_cc bn128_cc_gpu
