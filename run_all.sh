#!/usr/bin/env bash
# =============================================================================
# run_all.sh - ONE command for the whole project (Ubuntu / WSL2):
#
#   bash run_all.sh          install missing tools -> build -> correctness tests
#                            -> all experiments (synthetic + real SNAP graphs)
#                            -> results/RESULTS.md, results_snap/summary.md,
#                               tables (*.csv) and figures (*.png)
#                            (~2-2.5 h on an i7-13650HX; SNAP downloads ~300 MB)
#   bash run_all.sh quick    the same with small graphs, no SNAP (~10 min)
#   bash run_all.sh test     build + all correctness tests only (~2-4 min)
#   bash run_all.sh demo     build + the live demo (~2 min)
#
# Options: SKIP_SNAP=1 (no real graphs), SKIP_GAP=1 (no internet for the
# authors'-code check), REPS=5 (repetitions per timing).
# Before a timed run: plug in the laptop, "Best performance", close programs.
# =============================================================================
set -e
cd "$(dirname "$0")"
MODE=${1:-full}
T0=$(date +%s)

echo "=== 0. tools ==="
need=""
command -v g++     >/dev/null || need="$need build-essential g++"
command -v make    >/dev/null || need="$need make"
command -v mpicxx  >/dev/null || need="$need openmpi-bin libopenmpi-dev"
command -v git     >/dev/null || need="$need git"
command -v wget    >/dev/null || need="$need wget"
python3 -c "import pandas, matplotlib" 2>/dev/null || need="$need python3 python3-pandas python3-matplotlib"
if [ -n "$need" ]; then
  echo "installing:$need"
  SUDO=""; [ "$(id -u)" = "0" ] || SUDO="sudo"
  $SUDO apt-get update -y && $SUDO apt-get install -y $need
fi
grep -q avx2 /proc/cpuinfo && echo "AVX2: yes, threads: $(nproc)" || echo "WARNING: no AVX2 - the AVX2 kernels are skipped"

echo "=== 1. build ==="
make -j"$(nproc)" all

if [ "$MODE" = "demo" ]; then bash scripts/demo.sh; exit 0; fi

echo "=== 2. correctness tests ==="
bash tests/run_tests.sh                     # small test graphs in tests/graphs/
./bin/tc_bench --mode verify --random 10 --maxgrid 3 | tail -2
if [ "$MODE" = "test" ]; then
  ./bin/tc_bench --mode overflow --n 3000 | tail -3
  bash scripts/test_mpi.sh
  echo "All tests done in $(( ($(date +%s) - T0) / 60 )) min."; exit 0
fi

echo "=== 3. experiments on the synthetic graphs (the paper's Kronecker / uniform graphs) ==="
if [ "$MODE" = "quick" ]; then QUICK=1 bash scripts/run_experiments.sh; else bash scripts/run_experiments.sh; fi

if [ "$MODE" != "quick" ] && [ "${SKIP_SNAP:-0}" != "1" ]; then
  echo "=== 4. experiments on the real SNAP graphs (Amazon, YouTube, LiveJournal) ==="
  bash scripts/run_snap.sh
fi

echo
cat results/RESULTS.md
echo
echo "All done in $(( ($(date +%s) - T0) / 60 )) min."
echo "Results: results/RESULTS.md (synthetic graphs), results_snap/summary.md (SNAP graphs),"
echo "         tables results*/ *.csv, figures figures*/ *.png, raw output results*/raw/."
