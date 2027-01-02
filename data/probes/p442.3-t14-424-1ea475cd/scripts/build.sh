#!/bin/bash
#SBATCH --job-name=B-p442.3-t14-build
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --cpus-per-task=4
#SBATCH --mem=29000M
#SBATCH --time=00:30:00
#SBATCH --nice=23000
#SBATCH --output=logs/build.%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
D="${SLURM_SUBMIT_DIR:-$(pwd)}"
SCRIPT_DIR="$D/scripts"
source "$SCRIPT_DIR/power_state.sh"

EXPECTED_REV=1ea475cd3ca248c08965080c89bb9b59553df6fe
EXPECTED_STRIDED_REV=05e1942ea5cf83d552a81499f5bfec75841e7a39

export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export CARGO_TARGET_DIR="$D/target"
export RUSTC_WRAPPER=""
export CARGO_BUILD_JOBS=4
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS
mkdir -p results logs bin

: "${SLURM_JOB_ID:?must run inside a Slurm job}"
trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=build rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

POWER_BEFORE="$(verify_evo2_power_state)"
echo "POWER_BEFORE $POWER_BEFORE"

python3 "$SCRIPT_DIR/record_meta.py" --out "logs/build.meta.txt" --label build \
  --extra-var PATH --extra-var CARGO_TARGET_DIR --extra-var RUSTC_WRAPPER \
  --extra-var CARGO_BUILD_JOBS -- "$SCRIPT_DIR/build.sh"
{
  echo "revision=$EXPECTED_REV"
  echo "strided_patch_rev=$EXPECTED_STRIDED_REV"
  echo "power_before=$POWER_BEFORE"
  echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> logs/build.meta.txt

cd "$D/tenferro-rs"
ACTUAL_REV="$(git rev-parse HEAD)"
if [[ "$ACTUAL_REV" != "$EXPECTED_REV" ]]; then
  echo "ERROR: tenferro-rs HEAD $ACTUAL_REV != $EXPECTED_REV" >&2
  exit 2
fi
if [[ -n "$(git status --short)" ]]; then
  echo "ERROR: tenferro-rs working tree is dirty" >&2
  git status --short >&2
  exit 2
fi
for crate in strided-view strided-perm strided-basic strided-nn strided-fused strided-kernel; do
  if ! grep -q "^$crate = { git = \"https://github.com/tensor4all/strided-rs\", rev = \"$EXPECTED_STRIDED_REV\" }" Cargo.toml; then
    echo "ERROR: Cargo.toml patch entry for $crate is not at $EXPECTED_STRIDED_REV" >&2
    exit 2
  fi
done
echo "SOURCE_OK rev=$ACTUAL_REV strided_patch=$EXPECTED_STRIDED_REV"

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

for s in fft ops linalg contraction; do
  bin="$CARGO_TARGET_DIR/release/examples/${s}_cpu_overhead_gate"
  if [[ ! -x "$bin" ]]; then
    echo "ERROR: missing built binary $bin" >&2
    exit 1
  fi
  cp "$bin" "$D/bin/${s}_cpu_overhead_gate"
  chmod 0755 "$D/bin/${s}_cpu_overhead_gate"
  sha256sum "$D/bin/${s}_cpu_overhead_gate" | awk '{print $1}' >"$D/bin/${s}_cpu_overhead_gate.sha256"
done

POWER_AFTER="$(verify_evo2_power_state)"
{
  echo "rustc=$(rustc -V | tr '\n' ';')"
  echo "cargo=$(cargo --version)"
  echo "power_after=$POWER_AFTER"
  for s in fft ops linalg contraction; do
    echo "${s}_binary_sha256=$(cat "$D/bin/${s}_cpu_overhead_gate.sha256")"
  done
  echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >> logs/build.meta.txt
echo "POWER_AFTER $POWER_AFTER"
for s in fft ops linalg contraction; do
  echo "${s}_binary_sha256=$(cat "$D/bin/${s}_cpu_overhead_gate.sha256")"
done
echo "BUILD_OK $(date -Is)"
