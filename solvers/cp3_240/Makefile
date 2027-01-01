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
NO_OMP ?= 0
ifeq ($(UNAME_S),Darwin)
ifneq ($(wildcard /opt/homebrew/include/gmp.h),)
  GMP_CFLAGS := -I/opt/homebrew/include
  GMP_LDFLAGS := -L/opt/homebrew/lib
else ifneq ($(wildcard /usr/local/include/gmp.h),)
  GMP_CFLAGS := -I/usr/local/include
  GMP_LDFLAGS := -L/usr/local/lib
else
  GMP_CFLAGS :=
  GMP_LDFLAGS :=
endif
OMP_H := $(firstword $(wildcard /opt/homebrew/opt/libomp/include/omp.h /usr/local/opt/libomp/include/omp.h))
ifeq ($(NO_OMP),1)
  OMP_H :=
endif
ifneq ($(OMP_H),)
  OMP_PREFIX := $(patsubst %/include/omp.h,%,$(OMP_H))
  GMP_OMP_FLAGS ?= -Xpreprocessor -fopenmp -I$(OMP_PREFIX)/include -L$(OMP_PREFIX)/lib -lomp $(GMP_CFLAGS) $(GMP_LDFLAGS) -lgmp -lm
else
  GMP_OMP_FLAGS ?= -Wno-unknown-pragmas $(GMP_CFLAGS) $(GMP_LDFLAGS) -lgmp -lm
endif
else
ifeq ($(NO_OMP),1)
  GMP_OMP_FLAGS ?= -Wno-unknown-pragmas -lgmp -lm
else
  GMP_OMP_FLAGS ?= -fopenmp -lgmp -lm
endif
endif

ifeq ($(UNAME_S),Darwin)
  SHLIB := libcp3_fast.dylib
  SHLIB_FLAGS := -dynamiclib
else
  SHLIB := libcp3_fast.so
  SHLIB_FLAGS := -shared
endif

.PHONY: all clean test test-gpu-emu gpu init-split

ifeq ($(GMP_LDFLAGS),)
  GMP_LIB_ONLY := $(GMP_CFLAGS) -lgmp
else
  GMP_LIB_ONLY := $(GMP_CFLAGS) $(GMP_LDFLAGS) -lgmp
endif
HAS_GMP_H := $(wildcard /opt/homebrew/include/gmp.h /usr/local/include/gmp.h /usr/include/gmp.h /usr/include/x86_64-linux-gnu/gmp.h /usr/include/aarch64-linux-gnu/gmp.h)

ifeq ($(HAS_GMP_H),)
all: las_cpu
FAST_TARGET :=
else
all: las_cpu $(SHLIB)
FAST_TARGET := $(SHLIB)
endif

$(SHLIB): cp3_fast.cpp
	$(CXX) $(CXXFLAGS) -fPIC $(SHLIB_FLAGS) cp3_fast.cpp $(GMP_LIB_ONLY) -o $@

las_cpu: las_cpu.cpp las_engine.hpp las_common.h cofac_u192.hpp
	$(CXX) $(CXXFLAGS) las_cpu.cpp -o las_cpu

las_gpu: las_gpu.cu las_gpu_kernels.h las_common.h
	$(NVCC) $(NVCCFLAGS) las_gpu.cu -o las_gpu

test_gpu_emu: test_gpu_emu.cpp las_gpu_kernels.h las_common.h
	$(CXX) $(EMU_CXXFLAGS) test_gpu_emu.cpp -o test_gpu_emu

init_split_sieve: init_split_sieve.c
	$(CC) -O3 -Wall -Wextra -Werror init_split_sieve.c $(GMP_OMP_FLAGS) -o init_split_sieve

init-split: init_split_sieve

gpu: las_gpu

test: las_cpu test_gpu_emu $(FAST_TARGET)
	./las_cpu --self-test
	./test_gpu_emu
ifneq ($(HAS_GMP_H),)
	$(CXX) $(CXXFLAGS) -DCP3_FAST_MAIN cp3_fast.cpp $(GMP_LIB_ONLY) -o test_cp3_fast
	./test_cp3_fast
	rm -f test_cp3_fast
endif
	python3 -W error::ResourceWarning test_colab_g4_runner.py

test-gpu-emu: test_gpu_emu
	./test_gpu_emu

clean:
	rm -f las_cpu las_gpu test_gpu_emu init_split_sieve libcp3_fast.dylib libcp3_fast.so test_cp3_fast
