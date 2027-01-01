# Self-contained C++20 BLS12-184 orbit-batch solver & 4-step 58-bit NTT benchmark
UNAME_M := $(shell uname -m)
UNAME_S := $(shell uname -s)
CXX ?= c++

ifneq ($(filter arm64 aarch64,$(UNAME_M)),)
  ARCHFLAGS ?= -mcpu=native
else
  ARCHFLAGS ?= -march=native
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

CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror -pthread
override CXXFLAGS += $(URING_FLAGS)
LDFLAGS ?=
override LDFLAGS += $(URING_LIBS)

NVCC ?= nvcc
SM ?= 120
TARGETS := test_phase1 test_phase2 test_phase3_dlp test_phase4_bucket ntt_bench bls12_184_cc
BUILD_FLAGS := CXX=$(CXX) CXXFLAGS=$(CXXFLAGS) ARCHFLAGS=$(ARCHFLAGS)

BN128_CC_HDRS := ../bn128_cc/bn128_cc_field.hpp ../bn128_cc/bn128_cc_config.hpp \
                 ../bn128_cc/bn128_cc_simd.hpp ../bn128_cc/bn128_cc_ntt.hpp \
                 ../bn128_cc/bn128_cc_io.hpp ../bn128_cc/bn128_cc_stream.hpp
BLS12_184_CC_HDRS := bls12_184_cc.hpp bls12_184_cc_comb.hpp bls12_184_cc_stream.hpp \
                     bls12_184_cc_campaign.hpp bls12_184_cc_primes.hpp fp184.hpp pairing184.hpp \
                     $(BN128_CC_HDRS)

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

bls12_184_cc: bls12_184_cc.cpp $(BLS12_184_CC_HDRS) .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -I../bn128_cc -o $@ bls12_184_cc.cpp $(LDFLAGS)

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
