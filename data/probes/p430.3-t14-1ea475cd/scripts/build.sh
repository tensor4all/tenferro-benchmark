#!/bin/bash
#SBATCH --job-name=A-p430.3-t14-build
#SBATCH --partition=perf
#SBATCH --exclusive
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --output=build.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
SCRIPT_DIR="scripts"
if [ ! -f "$SCRIPT_DIR/record_meta.py" ]; then
  SCRIPT_DIR="."
fi
export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CARGO_TARGET_DIR="$SLURM_SUBMIT_DIR/target"
export RUSTC_WRAPPER=""
export CARGO_BUILD_JOBS=4
mkdir -p results logs
python3 "$SCRIPT_DIR/record_meta.py" --out "logs/build.meta.txt" --label build \
  --extra-var PATH --extra-var CARGO_TARGET_DIR --extra-var RUSTC_WRAPPER \
  --extra-var CARGO_BUILD_JOBS -- "$SCRIPT_DIR/build.sh"
cd "$SLURM_SUBMIT_DIR/tenferro-rs"
cargo build --release -j4 -p tenferro-one-route-fft --example cpu_overhead_gate
cp "$CARGO_TARGET_DIR/release/examples/cpu_overhead_gate" "$CARGO_TARGET_DIR/release/examples/fft_cpu_overhead_gate"
cargo build --release -j4 -p tenferro-one-route-linalg --example cpu_overhead_gate
cp "$CARGO_TARGET_DIR/release/examples/cpu_overhead_gate" "$CARGO_TARGET_DIR/release/examples/linalg_cpu_overhead_gate"
cargo build --release -j4 -p tenferro-ops \
  --example ops_cpu_overhead_gate \
  --example contraction_cpu_overhead_gate \
  --example structural_cpu_overhead_gate \
  --example indexing_cpu_overhead_gate \
  --example reduce_cpu_overhead_gate \
  --example softmax_cpu_overhead_gate \
  --example norm_cpu_overhead_gate
echo "BUILD_OK $(date -Is)"
