#!/bin/bash
#SBATCH --job-name=A-p430.3-t14-1t
#SBATCH --partition=perf
#SBATCH --exclusive
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --nice=11000
#SBATCH --output=run-1t.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p results
BIN="$SLURM_SUBMIT_DIR/target/release/examples"
for name in fft ops structural indexing reduce softmax norm; do
  echo "=== $name ==="
  taskset -c 0 "$BIN/${name}_cpu_overhead_gate" > "results/${name}.log" 2>&1
  echo "RUN_OK $name"
done
echo "ALL_1T_OK $(date -Is)"
