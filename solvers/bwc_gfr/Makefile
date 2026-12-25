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

all: test_bwc_gfr test_bm_hgcd

test_bwc_gfr: test_bwc_gfr.cpp bwc_gfr_cpu.hpp bwc_csr.hpp gfr_field.hpp gfr_field_n.hpp
	$(CXX) $(CXXFLAGS) test_bwc_gfr.cpp -o test_bwc_gfr

test_bm_hgcd: test_bm_hgcd.cpp bm_hgcd.hpp gfr_field_n.hpp
	$(CXX) $(CXXFLAGS) test_bm_hgcd.cpp -o test_bm_hgcd

bwc_gfr: bwc_gfr.cu bwc_gfr_cpu.hpp bwc_csr.hpp gfr_field.hpp gfr_field_n.hpp
	$(NVCC) $(NVCCFLAGS) bwc_gfr.cu -o bwc_gfr

bwc_phi6_192: bwc_phi6_192.cu gfr_field.hpp gfr_field_n.hpp
	$(NVCC) $(NVCCFLAGS) bwc_phi6_192.cu -o bwc_phi6_192

bwc_phi6_slab_192: bwc_phi6_slab_192.cu gfr_field.hpp gfr_field_n.hpp bm_hgcd.hpp
	$(NVCC) $(NVCCFLAGS) bwc_phi6_slab_192.cu -o bwc_phi6_slab_192

bwc_u384: bwc_u384.cu gfr_field.hpp gfr_field_n.hpp bm_hgcd.hpp
	$(NVCC) $(NVCCFLAGS) bwc_u384.cu -o bwc_u384

gpu: bwc_gfr bwc_phi6_192 bwc_phi6_slab_192 bwc_u384

test: test_bwc_gfr test_bm_hgcd
	./test_bwc_gfr
	./test_bm_hgcd

clean:
	rm -f test_bwc_gfr test_bm_hgcd bwc_gfr bwc_phi6_192 bwc_phi6_slab_192 bwc_u384
