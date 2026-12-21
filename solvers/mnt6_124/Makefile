# Clean-room MIT MNT6-124 SexTNFS CUDA descent/special-Q sieve library
UNAME_S := $(shell uname -s)
CXX ?= c++
NVCC ?= nvcc
# Default SM=120 targets Blackwell (RTX 5090, requires CUDA 12.8+). Override e.g. SM=89 for Ada/RTX 4090.
SM ?= 120
CUDA_HOME ?= /usr/local/cuda

ifeq ($(UNAME_S),Darwin)
  DESCENT_LIB = libdescent_mnt6.dylib
  ARCHFLAGS ?= -mcpu=native
else
  DESCENT_LIB = libdescent_mnt6.so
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

DESCENT_CUDA_OBJS :=
DESCENT_HDRS :=
CUDA_FLAGS :=
ifeq ($(USE_CUDA),1)
  DESCENT_CUDA_OBJS := stage5a_cuda.o sieve6d_sq.o rho_cuda.o
  DESCENT_HDRS := mnt6_cuda.h
  CUDA_FLAGS := -DUSE_CUDA -L$(CUDA_HOME)/lib64 -lcudart
endif

BUILD_FLAGS := USE_CUDA=$(USE_CUDA) SM=$(SM)
.PHONY: all clean FORCE
all: $(DESCENT_LIB)

.build_flags: FORCE
	@printf '%s\n' '$(BUILD_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(BUILD_FLAGS)' > $@

stage5a_cuda.o: stage5a_cuda.cu mnt6_cuda.h .build_flags
	$(NVCC) -O3 -std=c++17 -DUSE_CUDA -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ stage5a_cuda.cu

sieve6d_sq.o: sieve6d_sq.cu mnt6_cuda.h .build_flags
	$(NVCC) -O3 -std=c++17 -DUSE_CUDA -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ sieve6d_sq.cu

rho_cuda.o: ../mnt4_126/rho_cuda.cu .build_flags
	$(NVCC) -O3 -std=c++17 -DUSE_CUDA -arch=sm_$(SM) -Xcompiler -fPIC -c -o $@ ../mnt4_126/rho_cuda.cu

$(DESCENT_LIB): descent6d.cpp $(DESCENT_CUDA_OBJS) $(DESCENT_HDRS) .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -shared -o $@ descent6d.cpp $(DESCENT_CUDA_OBJS) $(GMP_FLAGS) $(CUDA_FLAGS)

clean:
	rm -f libdescent_mnt6.dylib libdescent_mnt6.so stage5a_cuda.o sieve6d_sq.o rho_cuda.o .build_flags
