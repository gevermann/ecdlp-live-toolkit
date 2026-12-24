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

.PHONY: all test gpu curve125-ws clean

all: prime_mid_host

prime_mid_host: prime_mid_host.cpp prime_mid.hpp
	$(CXX) $(CXXFLAGS) prime_mid_host.cpp -o prime_mid_host

gpu: prime_mid_rho.cu prime_mid.hpp
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) prime_mid_rho.cu -o prime_mid_rho

curve125-ws: curve125_ws.cu
	$(NVCC) -O3 -std=c++17 -arch=sm_$(SM) curve125_ws.cu -o curve125_ws

test: prime_mid_host
	./prime_mid_host

clean:
	rm -f prime_mid_host prime_mid_rho curve125_ws
