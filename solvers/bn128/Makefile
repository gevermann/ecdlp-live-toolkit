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

.PHONY: all test gpu gpu_e2e multi_gpu solinas scale clean

all: test_gcs_dupset test_bn128_e2e test_bn128_scale

test_gcs_dupset: test_gcs_dupset.cpp gcs_dupset.hpp
	$(CXX) $(CXXFLAGS) test_gcs_dupset.cpp -o test_gcs_dupset

test_bn128_e2e: test_bn128_e2e.cpp bn128_field.hpp frob_bsgs128.hpp gcs_dupset.hpp gcs_external.hpp orbit_bn128.hpp
	$(CXX) $(CXXFLAGS) test_bn128_e2e.cpp -o test_bn128_e2e

test_bn128_scale: test_bn128_scale.cpp bn128_field.hpp frob_bsgs128.hpp gcs_dupset.hpp gcs_external.hpp gcs_fast.hpp orbit_bn128.hpp
	$(CXX) $(CXXFLAGS) test_bn128_scale.cpp -o test_bn128_scale

scale: test_bn128_scale

ntt62_gpu: ntt62_gpu.cu
	$(NVCC) $(NVCCFLAGS) ntt62_gpu.cu -o ntt62_gpu

orbit_gpu_test: orbit_gpu_test.cu ntt62_gpu.cuh bn128_field.hpp frob_bsgs128.hpp gcs_dupset.hpp gcs_external.hpp orbit_bn128.hpp
	$(NVCC) $(NVCCFLAGS) orbit_gpu_test.cu -o orbit_gpu_test

multi_gpu_ntt: multi_gpu_ntt.cu ntt62_gpu.cuh bn128_field.hpp
	$(NVCC) $(NVCCFLAGS) multi_gpu_ntt.cu -o multi_gpu_ntt

solinas64_ntt_gpu: solinas64_ntt_gpu.cu
	$(NVCC) $(NVCCFLAGS) solinas64_ntt_gpu.cu -o solinas64_ntt_gpu

solinas: solinas64_ntt_gpu

gpu: ntt62_gpu

gpu_e2e: orbit_gpu_test

multi_gpu: multi_gpu_ntt

test: all
	./test_gcs_dupset
	./test_bn128_e2e
	./test_bn128_scale

clean:
	rm -f test_gcs_dupset test_bn128_e2e test_bn128_scale ntt62_gpu orbit_gpu_test multi_gpu_ntt solinas64_ntt_gpu
