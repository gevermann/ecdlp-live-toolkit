# ecdlp-96 (Bernstein-Lange precomputed rho) build + test.
#   make test       # CPU host self-test (no GPU) -- run anywhere
#   make inccheck   # verify shared reference is valid C++17 (nvcc host side)
#   make cuda       # build CUDA walker (requires nvcc; set SM=120 for RTX 5090, SM=89 for RTX 4090)
#   make clean
CC ?= cc
CFLAGS ?= -O2 -std=gnu11 -Wall -Wextra -Werror
SM ?= 120

.PHONY: all test inccheck cuda clean
all: hosttest96

hosttest96: hosttest96.c field96_host.inc pre96_host.inc
	$(CC) $(CFLAGS) -I . -o $@ hosttest96.c

test: hosttest96
	./hosttest96

inccheck: field96_host.inc pre96_host.inc
	@tmp=$$(mktemp $${TMPDIR:-/tmp}/pre96_inccheck.XXXXXX.cpp); \
	printf '#include <cstdio>\n#include <cstdint>\n#include <cstdlib>\n#include <cstring>\n#include "field96_host.inc"\n#include "pre96_host.inc"\nint main(void){setup_curve();return 0;}\n' > "$$tmp"; \
	c++ -std=c++17 -Wall -Wextra -Werror -I . -fsyntax-only "$$tmp" && echo "inccheck: ok (valid C++17)"; \
	rc=$$?; rm -f "$$tmp"; exit $$rc

cuda: pre96.cu pre96_field.cuh pre96_field32.cuh field96_host.inc pre96_host.inc
	nvcc -O3 -std=c++17 -arch=sm_$(SM) -I . pre96.cu -o pre96 -lpthread

clean:
	rm -f hosttest96 pre96
