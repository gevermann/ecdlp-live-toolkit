CXX       ?= c++
UNAME_S   := $(shell uname -s)
UNAME_M   := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif
CXXFLAGS  ?= -O3 $(ARCH_FLAGS) -std=c++20 -Wall -Wextra -Werror
PYTHON    ?= python3

ifeq ($(UNAME_S),Darwin)
  SHLIB := libss128_fast.dylib
  SHLIB_FLAGS := -dynamiclib
else
  SHLIB := libss128_fast.so
  SHLIB_FLAGS := -shared
endif

GMP_INC :=
GMP_LIB :=
ifneq ($(wildcard /opt/homebrew/include/gmp.h),)
  GMP_INC := -I/opt/homebrew/include
  GMP_LIB := -L/opt/homebrew/lib -lgmp
else ifneq ($(wildcard /usr/local/include/gmp.h),)
  GMP_INC := -I/usr/local/include
  GMP_LIB := -L/usr/local/lib -lgmp
else ifneq ($(wildcard /usr/include/gmp.h),)
  GMP_LIB := -lgmp
else ifneq ($(wildcard /usr/include/x86_64-linux-gnu/gmp.h),)
  GMP_LIB := -lgmp
else ifneq ($(wildcard /usr/include/aarch64-linux-gnu/gmp.h),)
  GMP_LIB := -lgmp
endif

.PHONY: all test clean

ifeq ($(GMP_LIB),)
all:
	@echo "[skip] gmp.h not found; ss_128 pure-Python fallback active"

test: all
	$(PYTHON) ss128_algebra.py
	$(PYTHON) solve_ss128.py --selftest
else
all: $(SHLIB)

$(SHLIB): ss128_fast.cpp
	$(CXX) $(CXXFLAGS) -fPIC $(SHLIB_FLAGS) ss128_fast.cpp $(GMP_INC) $(GMP_LIB) -o $@

test: all
	$(CXX) $(CXXFLAGS) -DSS128_FAST_MAIN ss128_fast.cpp $(GMP_INC) $(GMP_LIB) -o test_ss128_fast
	./test_ss128_fast
	rm -f test_ss128_fast
	$(PYTHON) ss128_algebra.py
	$(PYTHON) solve_ss128.py --selftest
endif

clean:
	rm -f libss128_fast.dylib libss128_fast.so test_ss128_fast
