UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CXX ?= c++
ifeq ($(UNAME_S),Darwin)
  SHLIB := libss_k2_fast.dylib
  SHLIB_FLAGS := -dynamiclib
  ifeq ($(UNAME_M),arm64)
    ARCHFLAGS ?= -mcpu=native
  else
    ARCHFLAGS ?= -march=native
  endif
else
  SHLIB := libss_k2_fast.so
  SHLIB_FLAGS := -shared
  ARCHFLAGS ?= -march=native
endif
CXXFLAGS ?= -O3 $(ARCHFLAGS) -std=c++20 -pthread -Wall -Wextra -Werror
PYTHON ?= python3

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
all: solve_mat_gfr
	@echo "[skip] gmp.h not found; ss_k2 pure-Python fallback active"

solve_mat_gfr: solve_mat_gfr.cpp ../bwc_gfr/gfr_field_n.hpp
	$(CXX) $(CXXFLAGS) -I../bwc_gfr solve_mat_gfr.cpp -o $@

test: all
	./solve_mat_gfr --selftest
	$(PYTHON) ss_k2_curves.py
	$(PYTHON) polyselect_ss_k2.py --verify-only
	$(PYTHON) filter_ss_k2.py --selftest
	$(PYTHON) solve_ss_k2.py unit-test
else
all: solve_mat_gfr $(SHLIB)

solve_mat_gfr: solve_mat_gfr.cpp ../bwc_gfr/gfr_field_n.hpp
	$(CXX) $(CXXFLAGS) -I../bwc_gfr solve_mat_gfr.cpp -o $@

$(SHLIB): ss_k2_fast.cpp ../cp3_240/las_engine.hpp ../cp3_240/las_common.h ../cp3_240/cofac_u192.hpp
	$(CXX) $(CXXFLAGS) -fPIC $(SHLIB_FLAGS) -I../cp3_240 ss_k2_fast.cpp $(GMP_INC) $(GMP_LIB) -o $@

test: all
	./solve_mat_gfr --selftest
	$(CXX) $(CXXFLAGS) -DSSK2_FAST_MAIN -I../cp3_240 ss_k2_fast.cpp $(GMP_INC) $(GMP_LIB) -o test_ss_k2_fast
	./test_ss_k2_fast
	rm -f test_ss_k2_fast
	$(PYTHON) ss_k2_curves.py
	$(PYTHON) polyselect_ss_k2.py --verify-only
	$(PYTHON) filter_ss_k2.py --selftest
	$(PYTHON) solve_ss_k2.py unit-test
endif

clean:
	rm -f solve_mat_gfr libss_k2_fast.dylib libss_k2_fast.so test_ss_k2_fast
