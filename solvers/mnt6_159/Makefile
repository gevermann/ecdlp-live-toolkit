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
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler "-Wall -Wextra -fPIC"

GMP_FLAGS ?=
ifeq ($(GMP_FLAGS),)
ifneq ($(wildcard /opt/homebrew/include/gmp.h),)
  GMP_FLAGS := -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
else ifneq ($(wildcard /usr/local/include/gmp.h),)
  GMP_FLAGS := -I/usr/local/include -L/usr/local/lib -lgmp
else ifneq ($(wildcard /usr/include/x86_64-linux-gnu/gmp.h),)
  GMP_FLAGS := -lgmp
else ifneq ($(wildcard /usr/include/aarch64-linux-gnu/gmp.h),)
  GMP_FLAGS := -lgmp
else
  GMP_FLAGS := -lgmp
endif
endif

CUDA_HOME ?= /usr/local/cuda
CUDA_LIB  := $(if $(wildcard $(CUDA_HOME)/lib64/libcudart.*),$(CUDA_HOME)/lib64,$(CUDA_HOME)/lib)

.PHONY: all test gpu cofac cofac-gpu clean

all: test_sieve6d_159 test_bucket6d_159 cofac_ipc_159

test_sieve6d_159: test_sieve6d_159.cpp mnt6_159_sieve6d.h
	$(CXX) $(CXXFLAGS) test_sieve6d_159.cpp -o test_sieve6d_159

test_bucket6d_159: test_bucket6d_159.cpp mnt6_159_bucket6d.h mnt6_159_sieve6d.h
	$(CXX) $(CXXFLAGS) test_bucket6d_159.cpp -o test_bucket6d_159

cofac_ipc_159: cofac_ipc_159.cpp mnt6_159_cand_ipc.hpp
	$(CXX) $(CXXFLAGS) cofac_ipc_159.cpp $(GMP_FLAGS) -o cofac_ipc_159

sieve6d_sq_159.o: sieve6d_sq_159.cu mnt6_159_sieve6d.h
	$(NVCC) $(NVCCFLAGS) -c sieve6d_sq_159.cu -o sieve6d_sq_159.o

sieve6d_bucket_159.o: sieve6d_bucket_159.cu mnt6_159_bucket6d.h mnt6_159_sieve6d.h
	$(NVCC) $(NVCCFLAGS) -c sieve6d_bucket_159.cu -o sieve6d_bucket_159.o

sieve6d_h32_159: sieve6d_h32_159.cu mnt6_159_cand_ipc.hpp
	$(NVCC) $(NVCCFLAGS) -maxrregcount=72 sieve6d_h32_159.cu $(GMP_FLAGS) -o sieve6d_h32_159

cofac128_159: cofac128_159.cu
	$(NVCC) $(NVCCFLAGS) cofac128_159.cu -o cofac128_159

cofac_bench_159: cofac_bench_159.cpp mnt6_159_sieve6d.h mnt6_159_bucket6d.h
	$(CXX) $(CXXFLAGS) -pthread cofac_bench_159.cpp $(GMP_FLAGS) -o cofac_bench_159

cofac_bench_159_gpu: cofac_bench_159.cpp sieve6d_sq_159.o sieve6d_bucket_159.o mnt6_159_sieve6d.h mnt6_159_bucket6d.h
	$(CXX) $(CXXFLAGS) -pthread -DUSE_CUDA cofac_bench_159.cpp sieve6d_sq_159.o sieve6d_bucket_159.o $(GMP_FLAGS) -L$(CUDA_LIB) -lcudart -o cofac_bench_159_gpu

cofac: cofac_bench_159
cofac-gpu: cofac_bench_159_gpu
gpu: sieve6d_sq_159.o sieve6d_bucket_159.o sieve6d_h32_159 cofac128_159

test: test_sieve6d_159 test_bucket6d_159 cofac_ipc_159
	./test_sieve6d_159
	./test_bucket6d_159
	./cofac_ipc_159 selftest
	python3 mnt6_159_algebra.py

clean:
	rm -f test_sieve6d_159 test_bucket6d_159 cofac_ipc_159 sieve6d_sq_159.o sieve6d_bucket_159.o sieve6d_h32_159 cofac128_159 cofac_bench_159 cofac_bench_159_gpu
