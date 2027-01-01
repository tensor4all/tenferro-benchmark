#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p430.1-build
#SBATCH --output=logs/build.%j.log
cd "$SLURM_SUBMIT_DIR"
# Build one head's tenferro-ops CPU overhead gate binaries (and, for AFTER,
# the non-timed path-count example). One build job per head; cells depend on
# both build jobs with afterok.
#   usage: sbatch --job-name=A-p430.1-build-before scripts/build.sbatch before
#          sbatch --job-name=A-p430.1-build-after  scripts/build.sbatch after
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
SIDE="${1:?usage: build.sbatch before|after}"
REHEARSE="${REHEARSE:-0}"

case "$SIDE" in
    before)
        REV=4611b2d66e55ca9e94ad090841f779bd44930402
        OPS_REL=crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs
        OPS_SHA=1ea3d9a5bfee57e0ab278d77d44a7d7c3db6ca966d8ebba0308951a72a61e7e3
        CONTRACTION_REL=crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
        CONTRACTION_SHA=564a4a4051c1948d7c9c06132521ca3f7a3c8023d66bb2eda2f9c37db0cae637
        ;;
    after)
        REV=1ea475cd3ca248c08965080c89bb9b59553df6fe
        OPS_REL=crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs
        OPS_SHA=0770a6e7a3af967bca71047a26a601e1abc3e8600b1640ede6488a6fc281e3c1
        CONTRACTION_REL=crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
        CONTRACTION_SHA=297b5524376c31a402db655f9bd1ad3892366d0930c8b64970a1fa5ebffdb86b
        PATH_COUNTS_REL=crates/tenferro-ops/examples/ops_path_counts.rs
        PATH_COUNTS_SHA=cb4a929901c24d8599d502bf90d43ddf90ab0ee80bead42be1ee3c6b04b03218
        ;;
    *) echo "ERROR: unknown side '$SIDE'" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-16}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

src="$D/$SIDE"
[[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
[[ "$(git -C "$src" rev-parse HEAD)" == "$REV" ]] || { echo "ERROR: $SIDE tree not at $REV" >&2; exit 2; }
[[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: $SIDE tree is dirty" >&2; exit 2; }
[[ "$(sha256sum "$src/$OPS_REL" | awk '{print $1}')" == "$OPS_SHA" ]] || { echo "ERROR: $SIDE ops example sha mismatch" >&2; exit 2; }
[[ "$(sha256sum "$src/$CONTRACTION_REL" | awk '{print $1}')" == "$CONTRACTION_SHA" ]] || { echo "ERROR: $SIDE contraction example sha mismatch" >&2; exit 2; }
if [[ "$SIDE" == after ]]; then
    [[ "$(sha256sum "$src/$PATH_COUNTS_REL" | awk '{print $1}')" == "$PATH_COUNTS_SHA" ]] || { echo "ERROR: after path-counts example sha mismatch" >&2; exit 2; }
fi

if [[ "$REHEARSE" != 1 ]]; then
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
fi
mkdir -p "$D/logs" "$D/results" "$D/bin"

if [[ "$REHEARSE" != 1 ]]; then
    trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=build-'"$SIDE"' after=$REV rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT
fi

fsync_file() { sync -f "$1" 2>/dev/null || sync; }
fsync_dir() { sync -f "$1" 2>/dev/null || sync; }

export CARGO_TARGET_DIR="${BUILD_TARGET_DIR:-$D/target-$SIDE}"
echo "build start=$(date -u -Is) host=$(hostname) nproc=$(nproc) job=${SLURM_JOB_ID:-rehearsal} side=$SIDE rev=$REV target=$CARGO_TARGET_DIR"
cd "$src"

cargo build --release --locked -p tenferro-ops --example ops_cpu_overhead_gate
[[ -x "$CARGO_TARGET_DIR/release/examples/ops_cpu_overhead_gate" ]] || { echo "ERROR: missing ops binary" >&2; exit 1; }
cp "$CARGO_TARGET_DIR/release/examples/ops_cpu_overhead_gate" "$D/bin/ops_cpu_overhead_gate-$SIDE"
chmod 0755 "$D/bin/ops_cpu_overhead_gate-$SIDE"
sha256sum "$D/bin/ops_cpu_overhead_gate-$SIDE" | awk '{print $1}' >"$D/bin/ops_cpu_overhead_gate-$SIDE.sha256"
fsync_file "$D/bin/ops_cpu_overhead_gate-$SIDE"
fsync_file "$D/bin/ops_cpu_overhead_gate-$SIDE.sha256"

cargo build --release --locked -p tenferro-ops --example contraction_cpu_overhead_gate
[[ -x "$CARGO_TARGET_DIR/release/examples/contraction_cpu_overhead_gate" ]] || { echo "ERROR: missing contraction binary" >&2; exit 1; }
cp "$CARGO_TARGET_DIR/release/examples/contraction_cpu_overhead_gate" "$D/bin/contraction_cpu_overhead_gate-$SIDE"
chmod 0755 "$D/bin/contraction_cpu_overhead_gate-$SIDE"
sha256sum "$D/bin/contraction_cpu_overhead_gate-$SIDE" | awk '{print $1}' >"$D/bin/contraction_cpu_overhead_gate-$SIDE.sha256"
fsync_file "$D/bin/contraction_cpu_overhead_gate-$SIDE"
fsync_file "$D/bin/contraction_cpu_overhead_gate-$SIDE.sha256"

if [[ "$SIDE" == after ]]; then
    cargo build --release --locked -p tenferro-ops --features path-counters --example ops_path_counts
    [[ -x "$CARGO_TARGET_DIR/release/examples/ops_path_counts" ]] || { echo "ERROR: missing path-counts binary" >&2; exit 1; }
    cp "$CARGO_TARGET_DIR/release/examples/ops_path_counts" "$D/bin/ops_path_counts-after"
    chmod 0755 "$D/bin/ops_path_counts-after"
    sha256sum "$D/bin/ops_path_counts-after" | awk '{print $1}' >"$D/bin/ops_path_counts-after.sha256"
    fsync_file "$D/bin/ops_path_counts-after"
    fsync_file "$D/bin/ops_path_counts-after.sha256"

    ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
    MEASURE_CPU=0
    if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$MEASURE_CPU"; then
        MEASURE_CPU=$(expand_cpu_list "$ALLOC_CPUS" | head -n 1)
    fi
    PC_TMP="$D/results/.path-counts-after.txt.tmp.$$"
    {
        echo "revision=1ea475cd3ca248c08965080c89bb9b59553df6fe"
        echo "binary_sha256=$(cat "$D/bin/ops_path_counts-after.sha256")"
        echo "example_sha256=$PATH_COUNTS_SHA"
        echo "job=${SLURM_JOB_ID:-rehearsal}"
        echo "host=$(hostname)"
        echo "nproc=$(nproc)"
        echo "start=$(date -u -Is)"
        echo
        taskset -c "$MEASURE_CPU" "$D/bin/ops_path_counts-after"
        echo
        echo "end=$(date -u -Is)"
    } >"$PC_TMP" 2>&1
    mv "$PC_TMP" "$D/results/path-counts-after.txt"
    fsync_file "$D/results/path-counts-after.txt"
    fsync_dir "$D/results"
    echo "path_counts: results/path-counts-after.txt"
    cat "$D/results/path-counts-after.txt"
fi

[[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: $SIDE tree dirty after build" >&2; exit 2; }
rustc -V
cargo --version
echo "side=$SIDE revision=$REV"
echo "ops_example_sha256=$OPS_SHA"
echo "contraction_example_sha256=$CONTRACTION_SHA"
echo "${SIDE}_ops_binary_sha256=$(cat "$D/bin/ops_cpu_overhead_gate-$SIDE.sha256")"
echo "${SIDE}_contraction_binary_sha256=$(cat "$D/bin/contraction_cpu_overhead_gate-$SIDE.sha256")"
if [[ "$SIDE" == after ]]; then
    echo "after_path_counts_binary_sha256=$(cat "$D/bin/ops_path_counts-after.sha256")"
fi
echo "build done=$(date -u -Is)"
