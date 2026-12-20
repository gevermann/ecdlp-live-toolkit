# Self-contained C++20 characteristic-3 pairing DLP solver (char3-97 & char3-163)
UNAME_M := $(shell uname -m)
CXX ?= c++

ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
  ARCHFLAGS ?= -mcpu=native
else
  ARCHFLAGS ?= -march=native
endif

CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Werror -pthread

TARGETS := test_phase1 test_phase2 test_phase2_163 test_phase3 precompute_fb precompute_fb_163 solve_char3_97 solve_char3_163
BUILD_FLAGS := CXX=$(CXX) CXXFLAGS=$(CXXFLAGS) ARCHFLAGS=$(ARCHFLAGS)

.PHONY: all test clean FORCE

all: $(TARGETS)

.build_flags: FORCE
	@printf '%s\n' '$(BUILD_FLAGS)' | cmp -s - $@ || printf '%s\n' '$(BUILD_FLAGS)' > $@

test_phase1: test_phase1.cpp gf3m.hpp pairing3.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase1.cpp

test_phase2: test_phase2.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase2.cpp

test_phase2_163: test_phase2_163.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep.hpp frob_rep_163.hpp lin_alg.hpp lin_alg_block.hpp descent.hpp descent_163.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase2_163.cpp

test_phase3: test_phase3.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep.hpp lin_alg.hpp descent.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ test_phase3.cpp

precompute_fb: precompute_fb.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep.hpp lin_alg.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ precompute_fb.cpp

precompute_fb_163: precompute_fb_163.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep_163.hpp lin_alg_block.hpp block_wiedemann.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ precompute_fb_163.cpp

solve_char3_97: solve_char3_97.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep.hpp lin_alg.hpp descent.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ solve_char3_97.cpp

solve_char3_163: solve_char3_163.cpp gf3m.hpp pairing3.hpp gf3_12.hpp frob_rep.hpp frob_rep_163.hpp lin_alg.hpp lin_alg_block.hpp descent.hpp descent_163.hpp .build_flags
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -o $@ solve_char3_163.cpp

test: test_phase1 test_phase2 test_phase2_163 test_phase3 precompute_fb_163
	./test_phase1
	./test_phase2
	./test_phase2_163
	./test_phase3
	./precompute_fb_163 --test-only

clean:
	rm -f $(TARGETS) .build_flags
