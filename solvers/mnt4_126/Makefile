# Clean-room MIT MNT4-126 Phase-B CPU descent helper library
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CXX ?= c++

ifeq ($(UNAME_S),Darwin)
  LIB = libsieve_mnt4.dylib
  ifeq ($(UNAME_M),arm64)
    ARCHFLAGS ?= -mcpu=native
  else
    ARCHFLAGS ?= -march=native
  endif
else
  LIB = libsieve_mnt4.so
  ARCHFLAGS ?= -march=native
endif

CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -fPIC -pthread

# Optional GMP acceleration for Stage-5A Bernstein batch smoothness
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

METAL_SRCS :=
METAL_FLAGS :=
ifeq ($(UNAME_S),Darwin)
  ifneq ($(NO_METAL),1)
    METAL_SRCS := stage5a_metal.mm
    METAL_FLAGS := -DUSE_METAL -framework Metal -framework Foundation -fobjc-arc
  endif
endif

# Optional NVIDIA CUDA 4D sieve (Linux): make USE_CUDA=1 SM=120
CUDA_OBJS :=
CUDA_FLAGS :=
NVCC ?= nvcc
SM ?= 89
CUDA_HOME ?= /usr/local/cuda
ifeq ($(USE_CUDA),1)
  CUDA_OBJS := sieve4d_cuda.o rho_cuda.o stage5a_cuda.o
  CUDA_FLAGS := -DUSE_CUDA -L$(CUDA_HOME)/lib64 -lcudart
endif

BUILD_FLAGS := USE_CUDA=$(USE_CUDA) SM=$(SM) NO_METAL=$(NO_METAL)
.PHONY: all clean FORCE
all: $(LIB)

.build_flags: FORCE
	@printf '%s\n' '$(BUILD_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(BUILD_FLAGS)' > $@

sieve4d_cuda.o: sieve4d.cu .build_flags
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ sieve4d.cu

rho_cuda.o: rho_cuda.cu .build_flags
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ rho_cuda.cu

stage5a_cuda.o: stage5a_cuda.cu .build_flags
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ stage5a_cuda.cu

$(LIB): sieve_cpu.cpp $(METAL_SRCS) $(CUDA_OBJS) .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -shared -o $@ sieve_cpu.cpp $(METAL_SRCS) $(CUDA_OBJS) $(GMP_FLAGS) $(METAL_FLAGS) $(CUDA_FLAGS)

clean:
	rm -f libsieve_mnt4.dylib libsieve_mnt4.so sieve4d_cuda.o rho_cuda.o stage5a_cuda.o .build_flags
