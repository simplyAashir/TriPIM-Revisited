#!/usr/bin/env bash
# =============================================================================
# test_mpi.sh - checks that every MPI mode returns exactly the reference count
# for several graphs, rank counts, grids and assignment rules.
# Reference = tc_bench --mode info (already checked against brute force and
# against the GAP benchmark counts).
# =============================================================================
set -u
cd "$(dirname "$0")/.."
MPIRUN=${MPIRUN:-"mpirun --oversubscribe"}
if [ "$(id -u)" = "0" ]; then MPIRUN="$MPIRUN --allow-run-as-root"; fi
mkdir -p data
fails=0; checks=0
for spec in kron:12:16 urand:12:8 kron:13:20; do
  name=$(echo "$spec" | tr ':' '_')
  bin=data/test_${name}.bin
  [ -f "$bin" ] || ./bin/tc_bench --mode convert --graph "$spec" --out "$bin" >/dev/null 2>&1
  ref=$(./bin/tc_bench --mode info --graph "$bin" 2>/dev/null | grep -o 'triangles=[0-9]*' | head -1 | cut -d= -f2)
  for R in 1 2 3 4; do
    runs=("--mode replicated --layout A --kernel paper_bs"
          "--mode replicated --layout B --kernel K5 --rank_split cost"
          "--mode host --grid 2 --assign lpt"
          "--mode host --grid 3 --assign cube --order col"
          "--mode host --grid 2 --assign glpt --host_works 0"
          "--mode peer --grid 2 --assign lpt"
          "--mode peer --grid 3 --assign cube")
    for args in "${runs[@]}"; do
      if [[ "$args" == *"host_works 0"* && $R -lt 2 ]]; then continue; fi
      got=$($MPIRUN -np $R ./bin/tc_mpi --graph "$bin" --threads 1 $args 2>/dev/null | grep -o 'count=[0-9]*' | head -1 | cut -d= -f2)
      checks=$((checks+1))
      if [ "$got" != "$ref" ]; then
        echo "FAIL graph=$spec R=$R $args : got=$got want=$ref"; fails=$((fails+1))
      fi
    done
  done
  echo "  $spec (triangles=$ref): done"
done
echo "test_mpi: $checks checks, $fails failures"
echo "RESULT,exp=verify_mpi,checks=$checks,fails=$fails"
[ $fails -eq 0 ]
