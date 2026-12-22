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

.PHONY: all test gpu clean

all: test_sieve6d_159

test_sieve6d_159: test_sieve6d_159.cpp mnt6_159_sieve6d.h
	$(CXX) $(CXXFLAGS) test_sieve6d_159.cpp -o test_sieve6d_159

sieve6d_sq_159.o: sieve6d_sq_159.cu mnt6_159_sieve6d.h
	$(NVCC) $(NVCCFLAGS) -c sieve6d_sq_159.cu -o sieve6d_sq_159.o

gpu: sieve6d_sq_159.o

test: test_sieve6d_159
	./test_sieve6d_159
	python3 mnt6_159_algebra.py

clean:
	rm -f test_sieve6d_159 sieve6d_sq_159.o
