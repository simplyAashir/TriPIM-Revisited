#!/usr/bin/env bash
# =============================================================================
# check_authors_code.sh - builds and runs the ORIGINAL code from the TriPIM
# repository (UVA-LavaLab/TriPIM, commit ffde2b4) without changes:
#   * bench/src/host/cpu/tc.cc   : GAP Benchmark Suite tc (OpenMP baseline)
#   * bench/src/host/cpu/tc_p.cc : the authors' CPU version of the partitioned
#                                  local + cross counting (not built by their
#                                  Makefile)
# Both generate the same GAP graphs internally (-g / -u flags), so the counts
# can be compared with ours. Output: RESULT lines.
# Usage: bash scripts/check_authors_code.sh "kron_13_20 urand_13_16 ..."
# =============================================================================
set -u
cd "$(dirname "$0")/.."
GRAPHS=${1:-"kron_13_20 kron_16_18"}
EXT=external/TriPIM
if [ ! -d "$EXT" ]; then
  mkdir -p external
  git clone -q https://github.com/UVA-LavaLab/TriPIM.git "$EXT" || { echo "clone failed (no network?)"; exit 1; }
  (cd "$EXT" && git checkout -q ffde2b4 2>/dev/null || true)
fi
mkdir -p external/bin
FLAGS="-std=c++17 -O3 -fopenmp -w -I$EXT/bench/include/gapbs"
[ -x external/bin/gap_tc ] || g++ $FLAGS $EXT/bench/src/host/cpu/tc.cc -o external/bin/gap_tc || exit 1
[ -x external/bin/tc_p ]   || g++ $FLAGS $EXT/bench/src/host/cpu/tc_p.cc -o external/bin/tc_p || exit 1
T=$(nproc)
for g in $GRAPHS; do
  kind=${g%%_*}; rest=${g#*_}; s=${rest%%_*}; d=${rest#*_}
  flag="-g"; [ "$kind" = "urand" ] && flag="-u"
  for th in 1 $T; do
    out=$(OMP_NUM_THREADS=$th ./external/bin/gap_tc $flag$s -k$d -n 3 -a 2>&1)
    tri=$(echo "$out" | grep "triangles" | tail -1 | tr -d ',' | awk '{print $1}')
    avg=$(echo "$out" | grep "Average Time" | awk '{print $3}')
    echo "RESULT,exp=gap,graph=$g,threads=$th,time=$avg,count=$tri"
  done
  # authors' partitioned counter on three grids (p_type 1 = TRUST)
  for j in 1:1:1 1:2:2 1:2:3; do
    out=$(OMP_NUM_THREADS=$T timeout 600 ./external/bin/tc_p $flag$s -k$d -n 1 -a -j$j 2>&1)
    tot=$(echo "$out" | grep "Total TC_P:" | tail -1 | awk '{print $3}')
    ref=$(echo "$out" | grep "triangles" | tail -1 | tr -d "," | awk "{print \$1}")
    [ -z "$tot" ] && tot="crash"
    echo "RESULT,exp=authors_tc_p,graph=$g,grid=$j,tc_p_total=$tot,true_count=$ref"
  done
done
