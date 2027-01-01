#!/bin/bash
#SBATCH --job-name=A-p430.3-t14-1t
#SBATCH --partition=perf
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --nice=11000
#SBATCH --output=run-1t.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
SCRIPT_DIR="scripts"
if [ ! -f "$SCRIPT_DIR/record_meta.py" ]; then
  SCRIPT_DIR="."
fi
# shellcheck source=benchmark_host_idle.sh
source "$SCRIPT_DIR/benchmark_host_idle.sh"
mkdir -p results results/meta
BIN="$SLURM_SUBMIT_DIR/target/release/examples"
for name in fft ops structural indexing reduce softmax norm; do
  echo "=== $name ==="
  cmd=(taskset -c 0 "$BIN/${name}_cpu_overhead_gate")
  meta="results/meta/${name}.meta.txt"
  if ! BENCHMARK_MEASURED_CPUS=0 BENCHMARK_IDLE_WINDOW_SECONDS=3 BENCHMARK_IDLE_MAX_BUSY=0.05 \
      assert_benchmark_host_idle; then
    echo "ERROR: 3 s idle gate failed for $name" >&2
    exit 75
  fi
  python3 "$SCRIPT_DIR/record_meta.py" --out "$meta" --label "$name" --pin "taskset -c 0" \
    --idle-window 3 --idle-max-busy 0.05 --idle-result passed -- "${cmd[@]}"
  rc=0
  "${cmd[@]}" > "results/${name}.log" 2>&1 || rc=$?
  {
    echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "rc=$rc"
  } >> "$meta"
  if (( rc != 0 )); then
    echo "ERROR: $name exited $rc" >&2
    exit "$rc"
  fi
  echo "RUN_OK $name"
done
echo "ALL_1T_OK $(date -Is)"
