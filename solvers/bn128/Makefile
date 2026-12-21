CXX       ?= c++
NVCC      ?= nvcc
SM        ?= 89
UNAME_M   := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif
CXXFLAGS  ?= -O3 $(ARCH_FLAGS) -std=c++20 -Wall -Wextra -Werror
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler "-Wall -Wextra"

.PHONY: all test gpu clean

all: test_gcs_dupset

test_gcs_dupset: test_gcs_dupset.cpp gcs_dupset.hpp
	$(CXX) $(CXXFLAGS) test_gcs_dupset.cpp -o test_gcs_dupset

ntt62_gpu: ntt62_gpu.cu
	$(NVCC) $(NVCCFLAGS) ntt62_gpu.cu -o ntt62_gpu

gpu: ntt62_gpu

test: test_gcs_dupset
	./test_gcs_dupset

clean:
	rm -f test_gcs_dupset ntt62_gpu
