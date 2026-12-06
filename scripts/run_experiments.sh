#!/usr/bin/env bash
# =============================================================================
# run_experiments.sh - runs EVERY experiment of the project and stores the raw
# output in results/raw/. Nothing is tuned by hand: the numbers in the report,
# the paper and the slides all come from these files.
#
#   QUICK=1 bash scripts/run_experiments.sh    (~5 min, smaller graphs)
#   bash scripts/run_experiments.sh            (full, ~25-40 min on i5-7200U)
#
# Options (environment variables):
#   REPS=3        repetitions per timing (the median is used)
#   THREADS=4     logical cores to use (default: nproc)
#   SKIP_GAP=1    do not clone/build the external GAP / TriPIM reference
# =============================================================================
set -u
cd "$(dirname "$0")/.."
QUICK=${QUICK:-0}
REPS=${REPS:-3}
THREADS=${THREADS:-$(nproc)}
MPIRUN=${MPIRUN:-"mpirun --oversubscribe --bind-to none"}
if [ "$(id -u)" = "0" ]; then MPIRUN="$MPIRUN --allow-run-as-root"; fi
RAW=results/raw
mkdir -p $RAW data results figures
B=./bin/tc_bench
BO=./bin/tc_bench_ops
M=./bin/tc_mpi
log() { echo "[$(date +%H:%M:%S)] $*"; }

# ------------------------------------------------------------------ graphs --
# The six synthetic graphs of the TriPIM paper (Table 4), GAP generator.
if [ "$QUICK" = "1" ]; then
  SMALL="kron_13_20 urand_13_16"; MED="kron_16_18 urand_16_16"; BIG="kron_16_18 urand_16_16"
else
  SMALL="kron_13_20 urand_13_16"; MED="kron_16_18 urand_16_16"; BIG="kron_18_17 urand_17_32"
fi
ALL=$(echo "$SMALL $MED $BIG" | tr ' ' '\n' | awk '!s[$0]++' | tr '\n' ' ')
spec_of() { echo "$1" | sed -E 's/^(kron|urand)_([0-9]+)_([0-9]+)$/\1:\2:\3/'; }

log "0) environment"
{
  echo "date: $(date)"; uname -a
  echo "nproc: $(nproc)"
  lscpu 2>/dev/null | grep -E "Model name|Thread|Core|Socket|L1d|L2|L3|MHz|Flags" | sed 's/Flags:.*avx2.*/Flags: ... avx2 ... (AVX2 available)/'
  free -m | head -2
  g++ --version | head -1
  mpirun --version 2>/dev/null | head -1
  python3 --version
  grep -qi microsoft /proc/version && echo "WSL: yes" || echo "WSL: no"
  echo "QUICK=$QUICK REPS=$REPS THREADS=$THREADS"
} > results/env.txt 2>&1
cat results/env.txt

log "1) generating graphs (binary edge files in data/)"
for g in $ALL; do
  [ -f data/$g.bin ] || $B --mode convert --graph $(spec_of $g) --out data/$g.bin 2>&1 | tail -1
done
EXTRA=""

log "2) graph statistics"
: > $RAW/info.txt
for g in $ALL $EXTRA; do $B --mode info --graph data/$g.bin --name $g >> $RAW/info.txt 2>/dev/null; done
grep "^graph" $RAW/info.txt

log "3) correctness: shared memory suite, 32-bit overflow, MPI suite"
if [ "$QUICK" = "1" ]; then VR=30; VG=4; else VR=80; VG=6; fi
$B --mode verify --random $VR --maxgrid $VG > $RAW/verify.txt 2>&1; tail -3 $RAW/verify.txt
$B --mode overflow --n 3000 > $RAW/overflow.txt 2>&1; cat $RAW/overflow.txt | head -1
bash scripts/test_mpi.sh > $RAW/verify_mpi.txt 2>&1; tail -2 $RAW/verify_mpi.txt

log "4) layouts x kernels, 1 thread (E5 + row-major layout)"
: > $RAW/kernels.txt
for g in $SMALL $MED $BIG $EXTRA; do
  skip=""; case " $BIG $EXTRA " in *" $g "*) [ "$QUICK" = "1" ] || skip="--skip scan";; esac
  log "   $g"
  $B --mode kernels --graph data/$g.bin --name $g --threads 1 --reps $REPS $skip >> $RAW/kernels.txt 2>/dev/null
done
log "   comparison counts (instrumented build)"
: > $RAW/kernels_ops.txt
for g in $MED; do $BO --mode kernels --graph data/$g.bin --name $g --threads 1 --reps 1 >> $RAW/kernels_ops.txt 2>/dev/null; done

log "5) OpenMP threads and thread splits (E6)"
: > $RAW/threads.txt
for g in $BIG; do $B --mode threads --graph data/$g.bin --name $g --maxthreads $THREADS --reps $REPS --kernel K5 >> $RAW/threads.txt 2>/dev/null; done

log "6) hub core: row-major vs column-major, hybrid (RM)"
: > $RAW/hubcore.txt
for g in kron_16_18 $(echo $BIG | cut -d' ' -f1); do
  $B --mode hubcore --graph data/$g.bin --name $g --threads 1 --reps $REPS --H 8192 >> $RAW/hubcore.txt 2>/dev/null
done

log "7) grid: paper scheme vs corrected rule, plans, task order (E1, E4)"
: > $RAW/grid.txt
for g in $MED $(echo $BIG | cut -d' ' -f1); do
  $B --mode grid --graph data/$g.bin --name $g --maxgrid 8 --ranks 4 --threads $THREADS --reps 1 >> $RAW/grid.txt 2>/dev/null
done

log "8) memory per worker vs number of ranks (model on real blocks, E2)"
# same graph as the measured MPI memory runs (step 10), so the dots can be compared
$B --mode memplan --graph data/kron_16_18.bin --name kron_16_18 --grid 8 > $RAW/memplan.txt 2>/dev/null

log "9) MPI: time breakdown, ranks x threads (E3, E7)"
: > $RAW/mpi.txt
run_mpi() {   # R T args...
  local R=$1 T=$2; shift 2
  for rep in $(seq 1 $REPS); do
    $MPIRUN -np $R $M --threads $T "$@" >> $RAW/mpi.txt 2>/dev/null
  done
}
for g in $BIG; do
  log "   $g"
  RTS="1 1|1 $THREADS|2 $((THREADS/2))"
  [ $THREADS -ge 8 ] && RTS="$RTS|4 $((THREADS/4))"
  RTS="$RTS|$THREADS 1"
  IFS='|' read -ra RTLIST <<< "$RTS"
  for RT in "${RTLIST[@]}"; do
    set -- $RT; R=$1; T=$2; [ $T -lt 1 ] && T=1
    run_mpi $R $T --graph data/$g.bin --name $g --mode replicated --layout A --kernel paper_bs
    run_mpi $R $T --graph data/$g.bin --name $g --mode replicated --layout B --kernel K5 --rank_split cost --split dynamic
    run_mpi $R $T --graph data/$g.bin --name $g --mode replicated --layout B --kernel K6 --rank_split cost --split cost
    run_mpi $R $T --graph data/$g.bin --name $g --mode host --grid 2 --assign lpt
    run_mpi $R $T --graph data/$g.bin --name $g --mode host --grid 4 --assign cube
    run_mpi $R $T --graph data/$g.bin --name $g --mode peer --grid 2 --assign lpt
    run_mpi $R $T --graph data/$g.bin --name $g --mode peer --grid 4 --assign cube
  done
done

# rank counts for the scaling sweeps: 1,2,4,... up to THREADS (always include THREADS)
RANKS=""
for R in 1 2 4 6 8 10 12 14 16 20 24 32; do [ $R -le $THREADS ] && RANKS="$RANKS $R"; done
case " $RANKS " in *" $THREADS "*) ;; *) RANKS="$RANKS $THREADS";; esac

log "9b) MPI strong scaling: same graph, 1 thread per rank, R =$RANKS"
: > $RAW/mpi_scale.txt
GS=$(echo $BIG | cut -d' ' -f1)
SG=6   # 6x6 grid = 216 tasks: enough tasks to balance up to ~24 ranks
for R in $RANKS; do
  log "   R=$R"
  for rep in $(seq 1 $REPS); do
    $MPIRUN -np $R $M --threads 1 --graph data/$GS.bin --name $GS --mode replicated --layout B --kernel K6 --rank_split cost --split cost >> $RAW/mpi_scale.txt 2>/dev/null
    $MPIRUN -np $R $M --threads 1 --graph data/$GS.bin --name $GS --mode host --grid $SG --assign lpt >> $RAW/mpi_scale.txt 2>/dev/null
    $MPIRUN -np $R $M --threads 1 --graph data/$GS.bin --name $GS --mode peer --grid $SG --assign lpt >> $RAW/mpi_scale.txt 2>/dev/null
  done
done

log "9c) MPI weak scaling: Kronecker scale grows with the rank count"
# Kron scale s has about 2x the edges of scale s-1, so R doubles with s.
: > $RAW/mpi_weak.txt
: > $RAW/weak_info.txt
if [ "$QUICK" = "1" ]; then WBASE=13; else WBASE=16; fi
s=$WBASE
for R in 1 2 4 8 16; do
  [ $R -gt $THREADS ] && break
  wg=kron_${s}_16
  [ -f data/$wg.bin ] || $B --mode convert --graph kron:$s:16 --out data/$wg.bin 2>&1 | tail -1
  $B --mode info --graph data/$wg.bin --name $wg >> $RAW/weak_info.txt 2>/dev/null
  log "   R=$R graph=$wg"
  for rep in $(seq 1 $REPS); do
    $MPIRUN -np $R $M --threads 1 --graph data/$wg.bin --name $wg --mode host --grid $SG --assign lpt >> $RAW/mpi_weak.txt 2>/dev/null
    $MPIRUN -np $R $M --threads 1 --graph data/$wg.bin --name $wg --mode replicated --layout B --kernel K6 --rank_split cost --split cost >> $RAW/mpi_weak.txt 2>/dev/null
  done
  s=$((s+1))
done

log "10) MPI: measured memory per worker, many ranks (oversubscribed, E2)"
: > $RAW/mpi_mem.txt
g=kron_16_18
for R in 1 2 4 8 16; do
  $MPIRUN -np $R $M --threads 1 --graph data/$g.bin --name $g --mode replicated --layout B --kernel K5 >> $RAW/mpi_mem.txt 2>/dev/null
  $MPIRUN -np $R $M --threads 1 --graph data/$g.bin --name $g --mode host --grid 8 --assign cube >> $RAW/mpi_mem.txt 2>/dev/null
  $MPIRUN -np $R $M --threads 1 --graph data/$g.bin --name $g --mode host --grid 8 --assign lpt >> $RAW/mpi_mem.txt 2>/dev/null
done
# budget demo: each worker may hold at most 85% of the oriented graph
ori=$(grep "graph $g:" $RAW/info.txt | grep -o 'oriented_csr_MB=[0-9.]*' | cut -d= -f2)
half=$(python3 -c "print(round($ori*0.85,2))")
$MPIRUN -np 16 $M --threads 1 --graph data/$g.bin --name $g --mode host --assign cube --budget $half --maxgrid 12 > $RAW/mpi_budget.txt 2>/dev/null
cat $RAW/mpi_budget.txt | grep -E "^\[plan|^\[host" | tail -3

if [ "${SKIP_GAP:-0}" != "1" ]; then
  log "11) external references: GAP tc and the authors' tc_p.cc (TriPIM repository)"
  bash scripts/check_authors_code.sh "$SMALL $MED $BIG" > $RAW/external.txt 2>&1 || echo "   (external reference skipped: see $RAW/external.txt)"
  tail -5 $RAW/external.txt
fi

log "12) analysis: CSV tables, figures, results/RESULTS.md"
python3 scripts/analyze.py
log "done. Results in results/, figures in figures/."
