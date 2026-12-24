# Self-contained C++20 BLS12-184 orbit-batch solver & 4-step 58-bit NTT benchmark
UNAME_M := $(shell uname -m)
CXX ?= c++

ifneq ($(filter arm64 aarch64,$(UNAME_M)),)
  ARCHFLAGS ?= -mcpu=native
else
  ARCHFLAGS ?= -march=native
endif

CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror -pthread

NVCC ?= nvcc
SM ?= 120
TARGETS := test_phase1 test_phase2 test_phase3_dlp test_phase4_bucket ntt_bench bls12_184_cc
BUILD_FLAGS := CXX=$(CXX) CXXFLAGS=$(CXXFLAGS) ARCHFLAGS=$(ARCHFLAGS)

.PHONY: all test cc-gpu clean FORCE

all: $(TARGETS)

.build_flags: FORCE
	@printf '%s\n' '$(BUILD_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(BUILD_FLAGS)' > $@

test_phase1: test_phase1.cpp fp184.hpp pairing184.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase1.cpp

test_phase2: test_phase2.cpp fp184.hpp pairing184.hpp ntt62.hpp poly_crt.hpp frob_bsgs.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase2.cpp

test_phase3_dlp: test_phase3_dlp.cpp fp184.hpp pairing184.hpp ntt62.hpp poly_crt.hpp frob_bsgs.hpp orbit_solver.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase3_dlp.cpp

test_phase4_bucket: test_phase4_bucket.cpp fp184.hpp ntt62.hpp bucket_sort.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase4_bucket.cpp

ntt_bench: ntt_bench.cpp ntt62.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ ntt_bench.cpp

bls12_184_cc: bls12_184_cc.cpp bls12_184_cc.hpp bls12_184_cc_primes.hpp fp184.hpp pairing184.hpp ../bn128_cc/bn128_cc_ntt.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -I../bn128_cc -o $@ bls12_184_cc.cpp

cc-gpu: bls12_184_cc_gpu
bls12_184_cc_gpu: bls12_184_cc_gpu.cu ../bn128_cc/bn128_cc_gpu.cu
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) -Xcompiler "-Wall -Wextra" bls12_184_cc_gpu.cu -o $@

test: all
	./test_phase1
	./test_phase2
	./test_phase3_dlp --quick
	./test_phase4_bucket
	./ntt_bench --suite smoke --verify
	./ntt_bench --suite epyc --dry-run
	./bls12_184_cc selftest

clean:
	rm -f $(TARGETS) bls12_184_cc_gpu .build_flags
