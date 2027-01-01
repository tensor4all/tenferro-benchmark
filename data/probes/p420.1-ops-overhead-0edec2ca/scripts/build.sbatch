#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p420.1-ops-build
#SBATCH --output=logs/build.%j.log
cd "$SLURM_SUBMIT_DIR"
# Build the tenferro-ops CPU overhead gate binaries for BEFORE and AFTER.
#   BEFORE = 1b426e72cb051c60ce54fc140260c2ec1cdd2e23 (previous one-route head)
#   AFTER  = 0edec2cab3abc6dd0b389f2231221c32a8b64c69 (T12 closing head)
# Suites:
#   ops          crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs
#                sha256 1ea3d9a5bfee57e0ab278d77d44a7d7c3db6ca966d8ebba0308951a72a61e7e3
#   contraction  crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
#                sha256 866c8c6c66a41751681dca4eadaefc206bbc73a966149734931d0f05a25ef843
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
BEFORE_REV=1b426e72cb051c60ce54fc140260c2ec1cdd2e23
AFTER_REV=0edec2cab3abc6dd0b389f2231221c32a8b64c69
OPS_REL=crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs
OPS_SHA=1ea3d9a5bfee57e0ab278d77d44a7d7c3db6ca966d8ebba0308951a72a61e7e3
CONTRACTION_REL=crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
CONTRACTION_SHA=866c8c6c66a41751681dca4eadaefc206bbc73a966149734931d0f05a25ef843
REHEARSE="${REHEARSE:-0}"

DRY=0
if [[ "${1:-}" == --dry-run ]]; then DRY=1; shift; fi

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

for pair in "before:$BEFORE_REV" "after:$AFTER_REV"; do
    side="${pair%%:*}"
    rev="${pair#*:}"
    src="$D/$side"
    [[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
    [[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "ERROR: $side tree not at $rev" >&2; exit 2; }
    [[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: $side tree is dirty" >&2; exit 2; }
    [[ -f "$src/$OPS_REL" ]] || { echo "ERROR: missing $side $OPS_REL" >&2; exit 2; }
    [[ -f "$src/$CONTRACTION_REL" ]] || { echo "ERROR: missing $side $CONTRACTION_REL" >&2; exit 2; }
    [[ "$(sha256sum "$src/$OPS_REL" | awk '{print $1}')" == "$OPS_SHA" ]] || { echo "ERROR: $side ops example sha mismatch" >&2; exit 2; }
    [[ "$(sha256sum "$src/$CONTRACTION_REL" | awk '{print $1}')" == "$CONTRACTION_SHA" ]] || { echo "ERROR: $side contraction example sha mismatch" >&2; exit 2; }
done

if (( DRY )); then
    cargo --version
    rustc --version
    echo "dry-run ok: before=$BEFORE_REV after=$AFTER_REV host=$(hostname)"
    exit 0
fi

if [[ "$REHEARSE" != 1 ]]; then
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
fi
mkdir -p "$D/logs" "$D/results" "$D/bin"

if [[ "$REHEARSE" != 1 ]]; then
    trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=build after=$AFTER_REV rc=$rc" >>"$D/events.log"' EXIT
fi

echo "build start=$(date -u -Is) host=$(hostname) nproc=$(nproc) job=${SLURM_JOB_ID:-rehearsal} after=$AFTER_REV before=$BEFORE_REV"

for side in before after; do
    case "$side" in
        before) rev="$BEFORE_REV" ;;
        after) rev="$AFTER_REV" ;;
    esac
    src="$D/$side"
    export CARGO_TARGET_DIR="$D/target-$side"
    cd "$src"
    echo "side=$side rev=$rev cargo_target=$CARGO_TARGET_DIR start=$(date -u -Is)"

    cargo build --release --locked -p tenferro-ops --example ops_cpu_overhead_gate
    [[ -x "$CARGO_TARGET_DIR/release/examples/ops_cpu_overhead_gate" ]] || {
        echo "ERROR: missing ops binary for $side" >&2; exit 1;
    }
    cp "$CARGO_TARGET_DIR/release/examples/ops_cpu_overhead_gate" "$D/bin/ops_cpu_overhead_gate-$side"
    chmod 0755 "$D/bin/ops_cpu_overhead_gate-$side"
    sha256sum "$D/bin/ops_cpu_overhead_gate-$side" | awk '{print $1}' >"$D/bin/ops_cpu_overhead_gate-$side.sha256"

    cargo build --release --locked -p tenferro-ops --example contraction_cpu_overhead_gate
    [[ -x "$CARGO_TARGET_DIR/release/examples/contraction_cpu_overhead_gate" ]] || {
        echo "ERROR: missing contraction binary for $side" >&2; exit 1;
    }
    cp "$CARGO_TARGET_DIR/release/examples/contraction_cpu_overhead_gate" "$D/bin/contraction_cpu_overhead_gate-$side"
    chmod 0755 "$D/bin/contraction_cpu_overhead_gate-$side"
    sha256sum "$D/bin/contraction_cpu_overhead_gate-$side" | awk '{print $1}' >"$D/bin/contraction_cpu_overhead_gate-$side.sha256"
done

for side in before after; do
    [[ -z "$(git -C "$D/$side" status --porcelain)" ]] || { echo "ERROR: $side tree dirty after build" >&2; exit 2; }
done

rustc -V
cargo --version
echo "revision_before=$BEFORE_REV"
echo "revision_after=$AFTER_REV"
echo "ops_example_sha256=$OPS_SHA"
echo "contraction_example_sha256=$CONTRACTION_SHA"
for side in before after; do
    echo "${side}_ops_binary_sha256=$(cat "$D/bin/ops_cpu_overhead_gate-$side.sha256")"
    echo "${side}_contraction_binary_sha256=$(cat "$D/bin/contraction_cpu_overhead_gate-$side.sha256")"
done
echo "build done=$(date -u -Is)"
