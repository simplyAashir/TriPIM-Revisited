# =============================================================================
# Makefile - TriPIM Revisited: exact triangle counting with MPI + OpenMP + SIMD
#   make            build all binaries into bin/
#   make test       run the correctness suite (shared memory + MPI)
#   make clean      remove bin/
# Compiler: g++ (GCC 11 or newer, C++20), Open MPI (mpicxx).
# =============================================================================
CXX      ?= g++
MPICXX   ?= mpicxx
CXXFLAGS ?= -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -Wno-unused-parameter
# -march=native turns on AVX2 on the i5-7200U. The AVX2 functions also carry
# __attribute__((target("avx2"))), so the code still builds on other CPUs.

SRC  = src
BIN  = bin
HDRS = $(wildcard $(SRC)/*.h)

all: $(BIN)/tc_bench $(BIN)/tc_bench_ops $(BIN)/tc_mpi

$(BIN):
	mkdir -p $(BIN)

# Shared-memory driver (OpenMP + SIMD)
$(BIN)/tc_bench: $(SRC)/tc_bench.cpp $(HDRS) | $(BIN)
	$(CXX) $(CXXFLAGS) $< -o $@

# Same driver, but counts element comparisons (slower; used for "work" plots)
$(BIN)/tc_bench_ops: $(SRC)/tc_bench.cpp $(HDRS) | $(BIN)
	$(CXX) $(CXXFLAGS) -DTC_COUNT_OPS $< -o $@

# MPI engine (MPI + OpenMP + SIMD)
$(BIN)/tc_mpi: $(SRC)/tc_mpi.cpp $(HDRS) | $(BIN)
	$(MPICXX) $(CXXFLAGS) $< -o $@

test: all
	bash tests/run_tests.sh
	./$(BIN)/tc_bench --mode verify
	./$(BIN)/tc_bench --mode overflow --n 3000
	bash scripts/test_mpi.sh

clean:
	rm -rf $(BIN)

.PHONY: all test clean
