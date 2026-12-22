CXX       ?= c++
NVCC      ?= nvcc
SM        ?= 89
UNAME_M   := $(shell uname -m)
UNAME_S   := $(shell uname -s)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif

# Auto-detect liburing on Linux for O_DIRECT + io_uring NVMe RAID-0 acceleration
URING_FLAGS :=
URING_LIBS  :=
ifeq ($(UNAME_S),Linux)
HAS_URING := $(shell pkg-config --exists liburing 2>/dev/null && echo 1 || echo 0)
ifeq ($(HAS_URING),1)
URING_FLAGS := -DHAS_LIBURING $(shell pkg-config --cflags liburing)
URING_LIBS  := $(shell pkg-config --libs liburing)
endif
endif

CXXFLAGS  ?= -O3 $(ARCH_FLAGS) -std=c++20 -Wall -Wextra -Werror -pthread
override CXXFLAGS += $(URING_FLAGS)
LDFLAGS   ?=
override LDFLAGS  += $(URING_LIBS)
NVCCFLAGS ?= -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler "-Wall -Wextra"

HDRS := bn128_cc_field.hpp bn128_cc_config.hpp bn128_cc_comb.hpp \
        bn128_cc_simd.hpp bn128_cc_ntt.hpp bn128_cc_io.hpp \
        bn128_cc_engine.hpp bn128_cc_stream.hpp bn128_cc_campaign.hpp

.PHONY: all test bench plan io_bench gpu clean

all: bn128_cc

bn128_cc: bn128_cc.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) bn128_cc.cpp -o bn128_cc $(LDFLAGS)

bn128_cc_gpu: bn128_cc_gpu.cu bn128_cc_config.hpp
	$(NVCC) $(NVCCFLAGS) bn128_cc_gpu.cu -o bn128_cc_gpu

gpu: bn128_cc_gpu

test: bn128_cc
	./bn128_cc selftest

bench: bn128_cc
	./bn128_cc bench

plan: bn128_cc
	./bn128_cc plan

io_bench: bn128_cc
	./bn128_cc io_bench /tmp 256

clean:
	rm -f bn128_cc bn128_cc_gpu
