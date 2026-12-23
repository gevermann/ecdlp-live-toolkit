CXX       ?= c++
UNAME_M   := $(shell uname -m)
ifneq (,$(filter arm64 aarch64,$(UNAME_M)))
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif
CXXFLAGS  ?= -O3 $(ARCH_FLAGS) -std=c++20 -Wall -Wextra -Werror -pthread

GMP_FLAGS ?=
ifeq ($(GMP_FLAGS),)
ifneq ($(wildcard /opt/homebrew/include/gmp.h),)
  GMP_FLAGS := -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
else ifneq ($(wildcard /usr/local/include/gmp.h),)
  GMP_FLAGS := -I/usr/local/include -L/usr/local/lib -lgmp
else ifneq ($(wildcard /usr/include/x86_64-linux-gnu/gmp.h),)
  GMP_FLAGS := -lgmp
else ifneq ($(wildcard /usr/include/aarch64-linux-gnu/gmp.h),)
  GMP_FLAGS := -lgmp
else
  GMP_FLAGS := -lgmp
endif
endif

.PHONY: all test clean

all: filter_ss384

filter_ss384: filter_ss384.cpp
	$(CXX) $(CXXFLAGS) filter_ss384.cpp $(GMP_FLAGS) -o filter_ss384

test: filter_ss384
	./filter_ss384 selftest
	python3 filter_ss384.py selftest
	python3 verify_ss384_dlog.py selftest
	python3 shard_ss384.py selftest
	python3 descend_ss384.py selftest

clean:
	rm -f filter_ss384
