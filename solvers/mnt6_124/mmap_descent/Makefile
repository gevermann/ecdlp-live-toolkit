# MNT6-124 mmap-descent solver + Raullen table converter
#   make                 CPU descent library (libdescent_mnt6.so) + convert_table
#   make USE_CUDA=1      + CUDA Stage 5b sieve / Stage 2 cofactoring (needs nvcc)
#   make USE_CUDA=1 SM=89   single architecture (default SM=120, Blackwell; needs CUDA 12.8+)
#   make fatbin          portable multi-GPU CUDA library for sm_86, sm_89 and sm_120
#   make stage5a-cpu     CPU-only library for Stage 5a cluster workers (libdescent_mnt6_cpu.so)
#   make convert_table   the Raullen vlogs -> MNT6HT01 mmap table converter
UNAME_S := $(shell uname -s)
CXX ?= c++
NVCC ?= nvcc
SM ?= 120
CUDA_HOME ?= /usr/local/cuda

ifeq ($(UNAME_S),Darwin)
  EXT = dylib
  ARCHFLAGS ?= -mcpu=native
else
  EXT = so
  ARCHFLAGS ?= -march=x86-64-v2
endif

CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -fPIC -pthread

GMP_FLAGS :=
ifneq ($(wildcard /opt/homebrew/include/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
else ifneq ($(wildcard /usr/local/include/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -I/usr/local/include -L/usr/local/lib -lgmp
else ifneq ($(wildcard /usr/include/x86_64-linux-gnu/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -lgmp
else ifneq ($(wildcard /usr/include/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -lgmp
endif

LIB = libdescent_mnt6.$(EXT)
CPU_LIB = libdescent_mnt6_cpu.$(EXT)

CUDA_OBJS :=
CUDA_FLAGS :=
ifeq ($(USE_CUDA),1)
  CUDA_OBJS := descent_sieve_cuda.o descent_stage2_cuda.o
  CUDA_FLAGS := -DUSE_CUDA -L$(CUDA_HOME)/lib64 -lcudart
endif

FAT_GENCODE = -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120

.PHONY: all fatbin stage5a-cpu clean

all: $(LIB) convert_table

descent_sieve_cuda.o: descent_sieve_cuda.cu descent_sieve_cuda.h
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ descent_sieve_cuda.cu

descent_stage2_cuda.o: descent_stage2_cuda.cu descent_sieve_cuda.h
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ descent_stage2_cuda.cu

$(LIB): descent_mnt6.cpp $(CUDA_OBJS) descent_sieve_cuda.h
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -shared -o $@ descent_mnt6.cpp $(CUDA_OBJS) $(GMP_FLAGS) $(CUDA_FLAGS)

stage5a-cpu: $(CPU_LIB)

$(CPU_LIB): descent_mnt6.cpp
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -shared -o $@ descent_mnt6.cpp $(GMP_FLAGS)

fatbin: descent_mnt6.cpp descent_sieve_cuda.cu descent_stage2_cuda.cu descent_sieve_cuda.h
	$(NVCC) -O3 -std=c++17 $(FAT_GENCODE) -Xcompiler -fPIC -c -o descent_sieve_cuda_fat.o descent_sieve_cuda.cu
	$(NVCC) -O3 -std=c++17 $(FAT_GENCODE) -Xcompiler -fPIC -c -o descent_stage2_cuda_fat.o descent_stage2_cuda.cu
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -DUSE_CUDA -shared -o $(LIB) descent_mnt6.cpp \
	  descent_sieve_cuda_fat.o descent_stage2_cuda_fat.o $(GMP_FLAGS) \
	  $(CUDA_HOME)/lib64/libcudart_static.a -ldl -lrt

convert_table: convert_table.cpp
	$(CXX) -O2 -std=c++17 -Wall -Wextra -o $@ convert_table.cpp

clean:
	rm -f $(LIB) $(CPU_LIB) convert_table descent_sieve_cuda.o descent_stage2_cuda.o \
	  descent_sieve_cuda_fat.o descent_stage2_cuda_fat.o
