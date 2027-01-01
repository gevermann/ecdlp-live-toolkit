
# eccp109 host build: macOS (clang, arm64 -> -mcpu=native) and Linux (gcc, -march=native)
#
# Step-table size: r = 2^W109_STEP_BITS (default 13, set in src/walk109.h).
# Fast W109_R116 kernels pack branch indices in 13 bits (W109_STEP_BITS <= 13).
# To use W109_STEP_BITS > 13 (up to 16), also set W109_R116=0 for ALL binaries:
#   make clean && make W109_R116=0 W109_STEP_BITS=14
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
W109_R116 ?= 1
RBITS := 128
VARIANT_DEFS :=
ifdef W109_STEP_BITS
  VARIANT_DEFS += -DW109_STEP_BITS=$(W109_STEP_BITS)
endif
DEFS_R128 := $(VARIANT_DEFS) $(DEFS)
ifneq ($(W109_R116),0)
  VARIANT_DEFS += -DW109_R116
  RBITS := 116
endif

CFLAGS ?= -O3 -std=gnu11 -Wall -Wextra
ALLCFLAGS = $(CFLAGS) $(ARCHFLAGS) $(VARIANT_DEFS) $(DEFS) -pthread
LDLIBS ?= -lm

HDR = src/walk109.h ../common/w109/walk109.h

# rho109cpu / dpserver109 are built by `all` as soon as their sources exist
BINS = hosttest
ifneq ($(wildcard src/rho109cpu.c),)
  BINS += rho109cpu
endif
ifneq ($(wildcard src/dpserver109.c),)
  BINS += dpserver109
endif
ifneq ($(wildcard src/mkfilter109.c),)
  BINS += mkfilter109
endif
ifneq ($(wildcard src/hitwatch109.c),)
  BINS += hitwatch109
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

mkfilter109: src/mkfilter109.c src/dpfilter109.h $(HDR)
	$(CC) $(ALLCFLAGS) -o $@ src/mkfilter109.c $(LDLIBS)

hitwatch109: src/hitwatch109.c src/fastinv109.h $(HDR)
	$(CC) $(ALLCFLAGS) -o $@ src/hitwatch109.c $(LDLIBS)

fastinv109_test: src/fastinv109_test.c src/fastinv109.h $(HDR)
	$(CC) $(ALLCFLAGS) -o $@ src/fastinv109_test.c $(LDLIBS)

fastinv109_test_r128: src/fastinv109_test.c src/fastinv109.h $(HDR)
	$(CC) $(CFLAGS) $(ARCHFLAGS) $(DEFS_R128) -pthread -o $@ src/fastinv109_test.c $(LDLIBS)

# walk109.h and fastinv109.h must also be valid C++17 (included by nvcc .cu / host tools)
cxxcheck: src/hosttest.c src/fastinv109_test.c src/fastinv109.h $(HDR)
	$(CXX) -std=c++17 -x c++ -Wall -Wextra $(VARIANT_DEFS) $(DEFS) -fsyntax-only src/hosttest.c
	$(CXX) -std=c++17 -x c++ -Wall -Wextra $(VARIANT_DEFS) $(DEFS) -fsyntax-only src/fastinv109_test.c

test: hosttest hosttest_r128 fastinv109_test fastinv109_test_r128 hitwatch109 cxxcheck
	mkdir -p build
	./hosttest params build/hosttest_ops.txt
	W109_RBITS=$(RBITS) $(PYTHON) tools/check_field.py build/hosttest_ops.txt
	./hosttest_r128 params build/hosttest_r128_ops.txt
	W109_RBITS=128 $(PYTHON) tools/check_field.py build/hosttest_r128_ops.txt
	./fastinv109_test
	./fastinv109_test_r128
	rm -f build/hosttest_ops.txt build/hosttest_r128_ops.txt

clean:
	rm -f hosttest hosttest_r128 rho109cpu dpserver109 mkfilter109 hitwatch109 fastinv109_test fastinv109_test_r128
	rm -rf build
