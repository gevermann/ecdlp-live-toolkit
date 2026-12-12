# Clean-room MIT MNT4-126 Phase-B CPU descent helper library
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
CXX ?= c++

ifeq ($(UNAME_S),Darwin)
  LIB = libsieve_mnt4.dylib
  ifeq ($(UNAME_M),arm64)
    ARCHFLAGS ?= -mcpu=native
  else
    ARCHFLAGS ?= -march=native
  endif
else
  LIB = libsieve_mnt4.so
  ARCHFLAGS ?= -march=native
endif

CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -fPIC -pthread

# Optional GMP acceleration for Stage-5A Bernstein batch smoothness
GMP_FLAGS :=
ifneq ($(wildcard /opt/homebrew/include/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -I/opt/homebrew/include -L/opt/homebrew/lib -lgmp
else ifneq ($(wildcard /usr/local/include/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -I/usr/local/include -L/usr/local/lib -lgmp
else ifneq ($(wildcard /usr/include/gmp.h),)
  GMP_FLAGS := -DUSE_GMP -lgmp
endif

METAL_SRCS :=
METAL_FLAGS :=
ifeq ($(UNAME_S),Darwin)
  ifneq ($(NO_METAL),1)
    METAL_SRCS := stage5a_metal.mm
    METAL_FLAGS := -DUSE_METAL -framework Metal -framework Foundation -fobjc-arc
  endif
endif

.PHONY: all clean
all: $(LIB)

$(LIB): sieve_cpu.cpp $(METAL_SRCS)
	$(CXX) $(CXXFLAGS) $(ARCHFLAGS) -shared -o $@ sieve_cpu.cpp $(METAL_SRCS) $(GMP_FLAGS) $(METAL_FLAGS)

clean:
	rm -f libsieve_mnt4.dylib libsieve_mnt4.so
