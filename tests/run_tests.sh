#!/usr/bin/env bash
# =============================================================================
# run_tests.sh - checks the small test graphs in tests/graphs/ against the
# triangle counts in tests/graphs/expected.txt (computed by brute force).
#   * tc_bench (OpenMP + SIMD, Layout B)   -> must give the expected count
#   * tc_mpi host mode, 2 ranks, 2x2 grid  -> must give the expected count
# Usage: bash tests/run_tests.sh      (after `make`)
# =============================================================================
set -u
cd "$(dirname "$0")/.."
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
if [ "$(id -u)" = "0" ]; then MPIRUN="$MPIRUN --allow-run-as-root"; fi
fails=0; checks=0
while read -r name want; do
  case "$name" in ''|'#'*) continue;; esac
  g=tests/graphs/$name.el
  got=$(./bin/tc_bench --mode info --graph "$g" 2>/dev/null | grep -o 'triangles=[0-9]*' | head -1 | cut -d= -f2)
  checks=$((checks+1)); [ "$got" = "$want" ] || { echo "FAIL tc_bench $name: got '$got' want $want"; fails=$((fails+1)); }
  got=$($MPIRUN -np 2 ./bin/tc_mpi --graph "$g" --mode host --grid 2 --assign cube --threads 1 2>/dev/null </dev/null | grep -o 'count=[0-9]*' | head -1 | cut -d= -f2)
  checks=$((checks+1)); [ "$got" = "$want" ] || { echo "FAIL tc_mpi  $name: got '$got' want $want"; fails=$((fails+1)); }
  printf "  %-16s expected %-5s ok\n" "$name" "$want"
done < tests/graphs/expected.txt
echo "test graphs: $checks checks, $fails failures"
[ $fails -eq 0 ]
