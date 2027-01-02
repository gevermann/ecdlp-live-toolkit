CXX      ?= c++
NVCC     ?= nvcc
SM       ?= 120
UNAME_M  := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif
CXXFLAGS ?= -O3 $(ARCH_FLAGS) -std=c++20 -Wall -Wextra -Werror

.PHONY: all test gpu curve125-ws test-curve125 clean

all: prime_mid_host prime_mid_replay curve125_replay

prime_mid_host: prime_mid_host.cpp prime_mid.hpp fp64_modmul.hpp prime_mid_field.hpp prime_mid_glv.hpp curve125_dp.hpp
	$(CXX) $(CXXFLAGS) prime_mid_host.cpp -o prime_mid_host

prime_mid_replay: prime_mid_replay.cpp prime_mid.hpp prime_mid_field.hpp prime_mid_glv.hpp curve125_dp.hpp
	$(CXX) $(CXXFLAGS) prime_mid_replay.cpp -o prime_mid_replay

curve125_replay: curve125_replay.cpp curve125_dp.hpp
	$(CXX) $(CXXFLAGS) curve125_replay.cpp -o curve125_replay

gpu: prime_mid_rho.cu prime_mid.hpp prime_mid_field.hpp prime_mid_glv.hpp curve125_dp.hpp
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) prime_mid_rho.cu -o prime_mid_rho -lpthread

curve125-ws: curve125_ws.cu curve125_dp.hpp
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) curve125_ws.cu -o curve125_ws -lpthread

test-curve125: curve125_replay
	./curve125_replay selftest

test: prime_mid_host prime_mid_replay curve125_replay
	./prime_mid_host
	./prime_mid_replay selftest
	./curve125_replay selftest

clean:
	rm -f prime_mid_host prime_mid_replay prime_mid_rho curve125_ws curve125_replay
