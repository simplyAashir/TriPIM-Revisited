#!/usr/bin/env bash
# =============================================================================
# run_snap.sh - the experiments on REAL graphs from SNAP (Leskovec & Krevl,
# https://snap.stanford.edu/data). Run from the project folder after `make`.
#
#   S1 download + clean + check the triangle count against SNAP's own number
#   S2 one thread: paper replica vs our layouts and kernels
#   S3 OpenMP strong scaling (paper replica and our splits)
#   S4 paper's grid scheme (Alg. 3-4) vs our exact rule C1 on real graphs
#   S5 MPI strong scaling on the largest graph (replicated, host C1, peer C1)
#   S6 analysis -> results_snap/ and figures_snap/
#
# Options: QUICK=1 (only com-Amazon, 1 rep), REPS=3, THREADS=$(nproc)
# =============================================================================
set -e
cd "$(dirname "$0")/.."
QUICK=${QUICK:-0}
REPS=${REPS:-3}
THREADS=${THREADS:-$(nproc)}
B=./bin/tc_bench
M=./bin/tc_mpi
RAW=results_snap/raw
mkdir -p data $RAW figures_snap
MPIRUN="mpirun --oversubscribe --bind-to none"
[ "$(id -u)" = "0" ] && MPIRUN="$MPIRUN --allow-run-as-root"
log() { echo "[$(date +%H:%M:%S)] $*"; }

# name | SNAP file | nodes | edges | triangles (from the SNAP dataset pages)
DATASETS="com-Amazon|com-amazon.ungraph.txt.gz|334863|925872|667129
com-Youtube|com-youtube.ungraph.txt.gz|1134890|2987624|3056386
com-LiveJournal|com-lj.ungraph.txt.gz|3997962|34681189|177820130"
[ "$QUICK" = "1" ] && DATASETS=$(echo "$DATASETS" | head -1)
URL=https://snap.stanford.edu/data/bigdata/communities

log "S0) environment"
{
  echo "date: $(date)"; echo "nproc: $(nproc)"
  lscpu 2>/dev/null | grep -E "Model name|Thread|Core|Socket|L2|L3"
  free -m | head -2; g++ --version | head -1; mpirun --version 2>/dev/null | head -1
  echo "QUICK=$QUICK REPS=$REPS THREADS=$THREADS"
} > results_snap/env.txt 2>&1
cat results_snap/env.txt

log "S1) download, clean, convert, check triangle counts"
: > $RAW/snap_ref.csv; echo "graph,snap_nodes,snap_edges,snap_triangles" > $RAW/snap_ref.csv
: > $RAW/info.txt
GRAPHS=""
while IFS='|' read -r name file nodes edges tri; do
  [ -z "$name" ] && continue
  echo "$name,$nodes,$edges,$tri" >> $RAW/snap_ref.csv
  if [ ! -f data/$name.bin ]; then
    log "   downloading $name ($file)"
    ok=0
    for try in 1 2 3; do
      if command -v wget >/dev/null; then wget -q -O data/$name.txt.gz "$URL/$file" && ok=1 && break
      else curl -sSfL -o data/$name.txt.gz "$URL/$file" && ok=1 && break; fi
      log "   download failed, retry $try"; sleep 5
    done
    [ $ok = 1 ] || { echo "ERROR: could not download $URL/$file (check the internet connection)"; exit 1; }
    gunzip -f data/$name.txt.gz
    $B --mode convert --graph data/$name.txt --out data/$name.bin | tail -1
    rm -f data/$name.txt
  fi
  $B --mode info --graph data/$name.bin --name $name >> $RAW/info.txt 2>/dev/null
  got=$(grep "^RESULT,exp=info,graph=$name," $RAW/info.txt | tail -1 | sed 's/.*,triangles=\([0-9]*\).*/\1/')
  if [ "$got" = "$tri" ]; then echo "   $name: $got triangles = SNAP's count (exact)"
  else echo "   WARNING $name: we count $got, SNAP lists $tri"; fi
  GRAPHS="$GRAPHS $name"
done <<< "$DATASETS"
LARGEST=$(echo $GRAPHS | awk '{print $NF}')

log "S2) one thread: paper replica vs our layouts and kernels"
: > $RAW/kernels.txt
for g in $GRAPHS; do
  log "   $g"
  $B --mode kernels --graph data/$g.bin --name $g --threads 1 --reps $REPS --skip scan,asym >> $RAW/kernels.txt 2>/dev/null
done

log "S3) OpenMP strong scaling"
: > $RAW/threads.txt
TL="1,2,4,6,8,10,12,14,16,20"
for g in $GRAPHS; do
  log "   $g"
  $B --mode threads --graph data/$g.bin --name $g --maxthreads $THREADS --tlist $TL --reps $REPS --kernel K5 >> $RAW/threads.txt 2>/dev/null
done

log "S4) paper's grid scheme vs exact C1 rule on real graphs"
: > $RAW/grid.txt
for g in $GRAPHS; do
  log "   $g"
  $B --mode grid --graph data/$g.bin --name $g --maxgrid 6 --ranks 4 --threads $THREADS --reps 1 >> $RAW/grid.txt 2>/dev/null
done

log "S5) MPI strong scaling on $LARGEST (1 thread per rank)"
: > $RAW/mpi_scale.txt
RANKS=""
for R in 1 2 4 8 14 20; do [ $R -le $THREADS ] && RANKS="$RANKS $R"; done
[ "$QUICK" = "1" ] && RANKS="1 2 4"
for R in $RANKS; do
  log "   R=$R"
  for rep in $(seq 1 $REPS); do
    $MPIRUN -np $R $M --threads 1 --graph data/$LARGEST.bin --name $LARGEST --mode replicated --layout B --kernel K6 --rank_split cost --split cost >> $RAW/mpi_scale.txt 2>/dev/null
    $MPIRUN -np $R $M --threads 1 --graph data/$LARGEST.bin --name $LARGEST --mode host --grid 6 --assign lpt >> $RAW/mpi_scale.txt 2>/dev/null
    $MPIRUN -np $R $M --threads 1 --graph data/$LARGEST.bin --name $LARGEST --mode peer --grid 6 --assign lpt >> $RAW/mpi_scale.txt 2>/dev/null
  done
done

log "S6) analysis"
python3 scripts/analyze_snap.py
log "done. Results in results_snap/, figures in figures_snap/."
