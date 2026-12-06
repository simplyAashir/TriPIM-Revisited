#!/usr/bin/env bash
# =============================================================================
# demo.sh - guided live demonstration (about 1-2 minutes).
# Shows, in order: the bug in the paper's scheme and our fix, the 32-bit
# overflow, the row-major layout and kernels, row- vs column-major storage,
# and the MPI engine. Run after "make": bash scripts/demo.sh
# =============================================================================
cd "$(dirname "$0")/.."
[ -x bin/tc_bench ] || make all
MPIRUN="mpirun --oversubscribe"; [ "$(id -u)" = "0" ] && MPIRUN="$MPIRUN --allow-run-as-root"
pause() { echo; read -r -p "--- press Enter for the next part ---" _; echo; }
mkdir -p data
[ -f data/kron_16_18.bin ] || ./bin/tc_bench --mode convert --graph kron:16:18 --out data/kron_16_18.bin >/dev/null 2>&1

echo "== 1. One triangle, 2x3 grid: the paper's local+cross scheme vs our ownership rule =="
./bin/tc_bench --mode counter --pn 2 --pm 3 | grep -v RESULT
pause
echo "== 2. 32-bit counters (released code) vs 64-bit (ours) on the complete graph K_3000 =="
./bin/tc_bench --mode overflow --n 3000 | grep -v RESULT
pause
echo "== 3. Layout A (paper) vs row-major Layout B + kernels, Kron_16_18, 1 thread =="
./bin/tc_bench --mode kernels --graph data/kron_16_18.bin --name kron_16_18 --threads 1 --reps 1 2>/dev/null | grep -E "^  " | grep -E "paper_bs|B_oriented"
pause
echo "== 4. Same arithmetic, row-major vs column-major bit matrix (hub core) =="
./bin/tc_bench --mode hubcore --graph data/kron_16_18.bin --name kron_16_18 --threads 1 --reps 1 --H 4096 2>/dev/null | grep -E "core (row|col)" | tail -3
pause
echo "== 5. MPI: replicated (paper) vs partitioned with C1, 4 ranks =="
$MPIRUN -np 4 ./bin/tc_mpi --graph data/kron_16_18.bin --threads 1 --mode replicated --layout A --kernel paper_bs 2>/dev/null | grep "^\["
$MPIRUN -np 4 ./bin/tc_mpi --graph data/kron_16_18.bin --threads 1 --mode host --grid 4 --assign cube 2>/dev/null | grep "^\["
echo; echo "Demo finished. All counts above are exact except the paper scheme in part 1."
