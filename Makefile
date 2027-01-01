PYTHON ?= python3
SM ?= 120

.PHONY: help doctor list check-curves verify-ptx test-fast test-all bench-gpu lint-docs

help:
	@echo "ecdlp-live-toolkit targets:"
	@echo "  make doctor        Inspect local compilers, proof tools, and prebuilt tables"
	@echo "  make list          Show curve catalog (docs/curves.json)"
	@echo "  make check-curves  Validate docs/curves.json schema and solver paths"
	@echo "  make verify-ptx    Run bit-exact PTX/bound & algebra formal verifier"
	@echo "  make test-fast     Fast local checks (catalog, formal PTX, small_hosttest, pre96, prime_mid, ss_128, ss_k2, cp3_240)"
	@echo "  make test-all      Full offline host test suite (incl. bn96/bn96_cc, eccp109, runner lifecycle, test_e2e_offline.py)"
	@echo "  make bench-gpu     Run CUDA fieldtest/selftest/bench (SM=$(SM), TARGET=all)"
	@echo "  make lint-docs     Verify relative markdown links across root/docs/solver READMEs"

doctor:
	$(PYTHON) tools/toolkit.py doctor

list:
	$(PYTHON) tools/toolkit.py list

check-curves:
	$(PYTHON) tools/toolkit.py verify-curves

verify-ptx:
	$(PYTHON) formal/verify_field_ptx.py

test-fast: check-curves verify-ptx
	cc -O2 -std=gnu11 -Wall -Wextra -Werror -I solvers/small solvers/small/small_hosttest.c -o solvers/small/small_hosttest
	./solvers/small/small_hosttest
	$(MAKE) -C solvers/pre96 test inccheck
	$(MAKE) -C solvers/prime_mid test
	$(MAKE) -C solvers/ss_128 PYTHON=$(PYTHON) test
	$(MAKE) -C solvers/ss_k2 PYTHON=$(PYTHON) test
	$(MAKE) -C solvers/cp3_240 test

test-all: test-fast
	$(MAKE) -C solvers/bn96 PYTHON=$(PYTHON) test
	$(MAKE) -C solvers/eccp109 PYTHON=$(PYTHON) test
	$(PYTHON) tests/test_runner_lifecycle.py
	$(PYTHON) tests/test_e2e_offline.py
	$(PYTHON) tests/test_table_lineage.py
	$(PYTHON) tests/test_audit_regressions.py
	$(PYTHON) tests/test_cp3_240.py
	$(PYTHON) tests/test_mnt6_124.py

bench-gpu:
	SM=$(SM) bash tools/gpu_bench.sh $(or $(TARGET),all)

lint-docs:
	$(PYTHON) tools/toolkit.py lint-docs
