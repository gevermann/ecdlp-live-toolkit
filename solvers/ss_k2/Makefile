UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CXX ?= c++
ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    ARCHFLAGS ?= -mcpu=native
  else
    ARCHFLAGS ?= -march=native
  endif
else
  ARCHFLAGS ?= -march=native
endif
CXXFLAGS ?= -O3 -std=c++20 -pthread -Wall -Wextra -Werror $(ARCHFLAGS)
PYTHON ?= python3

.PHONY: all test clean
all: solve_mat_gfr

solve_mat_gfr: solve_mat_gfr.cpp ../bwc_gfr/gfr_field_n.hpp
	$(CXX) $(CXXFLAGS) -I../bwc_gfr solve_mat_gfr.cpp -o $@

test: all
	./solve_mat_gfr --selftest
	$(PYTHON) ss_k2_curves.py
	$(PYTHON) polyselect_ss_k2.py --verify-only
	$(PYTHON) filter_ss_k2.py --selftest
	$(PYTHON) solve_ss_k2.py unit-test

clean:
	rm -f solve_mat_gfr
