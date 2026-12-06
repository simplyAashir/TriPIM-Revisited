#!/usr/bin/env bash
# =============================================================================
# profile.sh - perf profile of the baseline (paper replica) and of our kernel.
#
#   bash scripts/profile.sh            (~3-5 min, needs sudo once for perf)
#
# Runs the same graph (Kron_18_17) on one thread twice:
#   baseline : symmetric CSR + the paper's binary-search kernel (layout A, paper_bs)
#   ours     : row-major oriented CSR + dense-row bitmap kernel   (layout B, K6)
# and writes perf_results/ + perf_results.zip:
#   perf_stat_*.txt     time, instructions, cache misses (where the CPU exposes them)
#   hotspots_*.txt      functions ranked by share of CPU samples
#   hotlines_*.txt      source lines ranked by share of samples (the hot loop)
#   runs.txt            program output (same triangle count in both runs)
# =============================================================================
set -e
cd "$(dirname "$0")/.."
GRAPH=${GRAPH:-kron:18:17}
OUT=perf_results
SUDO=""; [ "$(id -u)" = "0" ] || SUDO="sudo"

echo "=== 1. perf ==="
PERF=$(command -v perf 2>/dev/null || true)
if [ -z "$PERF" ] || ! "$PERF" --version >/dev/null 2>&1; then
  $SUDO apt-get update -y >/dev/null
  $SUDO apt-get install -y linux-tools-common linux-tools-generic >/dev/null || true
  # WSL2 kernels have no matching linux-tools package: use the generic perf binary directly
  PERF=$(ls /usr/lib/linux-tools/*/perf 2>/dev/null | sort -V | tail -1)
fi
[ -n "$PERF" ] && "$PERF" --version || { echo "ERROR: perf could not be installed"; exit 1; }
$SUDO sysctl -q kernel.perf_event_paranoid=-1 || true
$SUDO sysctl -q kernel.kptr_restrict=0 || true

echo "=== 2. build with debug symbols (same -O3 code, plus -g for source lines) ==="
make clean >/dev/null
make -j"$(nproc)" all CXXFLAGS="-O3 -march=native -std=c++20 -fopenmp -g -fno-omit-frame-pointer -Wall -Wno-unused-parameter" >/dev/null
mkdir -p data "$OUT"
NAME=$(echo "$GRAPH" | tr ':' '_')
[ -f data/$NAME.bin ] || ./bin/tc_bench --mode convert --graph "$GRAPH" --out data/$NAME.bin >/dev/null

# sampling event: hardware cycles if available, else the CPU clock (WSL2 often has no PMU)
EV=cycles; "$PERF" stat -e cycles true >/dev/null 2>&1 || EV=cpu-clock
echo "sampling event: $EV" | tee "$OUT/env.txt"
{ lscpu | grep -E "Model name|^CPU\(s\)|L1d|L2|L3"; uname -r; g++ --version | head -1; "$PERF" --version; } >> "$OUT/env.txt"

: > "$OUT/runs.txt"
for cfg in "baseline:A:paper_bs" "ours:B:K6"; do
  IFS=: read -r tag layout kern <<< "$cfg"
  CMD="./bin/tc_mpi --graph data/$NAME.bin --name $NAME --mode replicated --layout $layout --kernel $kern --threads 1"
  echo "=== 3. $tag: $CMD ==="
  # (a) counters
  "$PERF" stat -e task-clock,cycles,instructions,branches,branch-misses,cache-references,cache-misses,L1-dcache-loads,L1-dcache-load-misses,LLC-load-misses \
      -o "$OUT/perf_stat_$tag.txt" $CMD >> "$OUT/runs.txt" 2>&1 || true
  # (b) sampling profile
  "$PERF" record -q --all-user -e $EV -F 2000 -g -o "$OUT/$tag.data" $CMD >> "$OUT/runs.txt" 2>&1
  "$PERF" report -i "$OUT/$tag.data" --stdio --no-children --sort symbol --percent-limit 1 -g none 2>/dev/null \
      | grep -v "^$" | head -60 > "$OUT/hotspots_$tag.txt"
  "$PERF" report -i "$OUT/$tag.data" --stdio --no-children --sort srcline --percent-limit 2 -g none 2>/dev/null \
      | grep -v "^$" | head -40 > "$OUT/hotlines_$tag.txt"
  rm -f "$OUT/$tag.data"
  echo "--- top of hotspots_$tag.txt ---"; grep -E "^ +[0-9]" "$OUT/hotspots_$tag.txt" | head -5
done

grep "count=" "$OUT/runs.txt" | tee -a "$OUT/env.txt"
rm -f perf_results.zip; (command -v zip >/dev/null || $SUDO apt-get install -y zip >/dev/null) && zip -qr perf_results.zip "$OUT"
make clean >/dev/null; make -j"$(nproc)" all >/dev/null   # back to the normal build
echo
echo "Done. Send back: $(pwd)/perf_results.zip"
