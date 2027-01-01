
# bn96 host build: macOS (clang, arm64 -> -mcpu=native) and Linux (gcc, -march=native)
#
# Montgomery radix: W109_R96=1 (default) builds with -DW109_R96 (R = 2^96), the
# same as the bn-96 CUDA walker (nvcc -DW109_R96 ... src/rho109.cu).  The radix
# changes the walk (branch index and DP keys use Montgomery x) and the step
# digest, so rho109cpu / dpserver109 MUST be built the same way as the walkers.
# W109_R96=0 builds the generic R = 2^128 variant.
#
# Step-table size: r = 2^W109_STEP_BITS (default 13, set in src/walk109.h).
# Override for ALL binaries of a run (the CUDA build must use the same value):
#   make clean && make W109_STEP_BITS=14
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

CC ?= cc
CXX ?= c++
PYTHON ?= python3

ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    ARCHFLAGS ?= -mcpu=native
  else
    ARCHFLAGS ?= -march=native
  endif
else
  ARCHFLAGS ?= -march=native
endif

DEFS ?=
W109_R96 ?= 1
RBITS := 128
VARIANT_DEFS :=
ifdef W109_STEP_BITS
  VARIANT_DEFS += -DW109_STEP_BITS=$(W109_STEP_BITS)
endif
# generic R = 2^128 build, also run by `make test`
DEFS_R128 := $(VARIANT_DEFS) $(DEFS)
ifneq ($(W109_R96),0)
  VARIANT_DEFS += -DW109_R96
  RBITS := 96
endif

CFLAGS ?= -O3 -std=gnu11 -Wall -Wextra
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror
ALLCFLAGS = $(CFLAGS) $(ARCHFLAGS) $(VARIANT_DEFS) $(DEFS) -pthread
ALLCXXFLAGS = $(CXXFLAGS) $(ARCHFLAGS) -pthread
LDLIBS ?= -lm

HDR = src/walk109.h ../common/w109/walk109.h

# rho109cpu / dpserver109 are built by `all` as soon as their sources exist
BINS = hosttest bn96_cc
ifneq ($(wildcard src/rho109cpu.c),)
  BINS += rho109cpu
endif
ifneq ($(wildcard src/dpserver109.c),)
  BINS += dpserver109
endif

.PHONY: all test cxxcheck clean

all: $(BINS)

hosttest: src/hosttest.c ../common/w109/hosttest.c $(HDR)
	$(CC) $(ALLCFLAGS) -o $@ src/hosttest.c $(LDLIBS)

hosttest_r128: src/hosttest.c ../common/w109/hosttest.c $(HDR)
	$(CC) $(CFLAGS) $(ARCHFLAGS) $(DEFS_R128) -pthread -o $@ src/hosttest.c $(LDLIBS)

rho109cpu: src/rho109cpu.c ../common/w109/rho109cpu.c $(HDR)
	$(CC) $(ALLCFLAGS) -o $@ src/rho109cpu.c $(LDLIBS)

dpserver109: src/dpserver109.c ../common/w109/dpserver109.c $(HDR)
	$(CC) $(ALLCFLAGS) -o $@ src/dpserver109.c $(LDLIBS)

bn96_cc: bn96_cc.cpp
	$(CXX) $(ALLCXXFLAGS) -o $@ bn96_cc.cpp $(LDLIBS)

# walk109.h must also be valid C++17 (it is included by the nvcc .cu host part)
cxxcheck: src/hosttest.c $(HDR)
	$(CXX) -std=c++17 -x c++ -Wall $(VARIANT_DEFS) $(DEFS) -fsyntax-only src/hosttest.c

# runs the configured build (R = 2^96 by default) and the generic R = 2^128
# build, each cross-checked against Python big integers
test: hosttest hosttest_r128 bn96_cc cxxcheck
	mkdir -p build
	./hosttest params build/hosttest_ops.txt
	W109_RBITS=$(RBITS) $(PYTHON) tools/check_field.py build/hosttest_ops.txt
	./hosttest_r128 params build/hosttest_r128_ops.txt
	W109_RBITS=128 $(PYTHON) tools/check_field.py build/hosttest_r128_ops.txt
	./bn96_cc selftest
	rm -f build/hosttest_ops.txt build/hosttest_r128_ops.txt

clean:
	rm -f hosttest hosttest_r128 rho109cpu dpserver109 bn96_cc
	rm -rf build
