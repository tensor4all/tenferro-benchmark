#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --nice=14000
#SBATCH --job-name=A-p454.5-build
#SBATCH --output=logs/build.%j.log
cd "$SLURM_SUBMIT_DIR"
# Build the four first-touch harness binaries on evo2 (one per revision):
#   main_base c8a999c2 (PR #3529 merge base with main)
#   main_head ceb49844 (PR #3529 head)
#   or_base   e28b504c (PR #3530 base redesign/one-route)
#   or_head   45d57007 (PR #3530 head)
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=4
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$D/harness/scripts/evo2/run.sbatch"
verify_evo2_host
verify_evo2_power_state

mkdir -p "$D/logs" "$D/bin"
JOB_LABEL="${SLURM_JOB_ID:-rehearsal}"
trap 'rc=$?; echo "job=${SLURM_JOB_ID:-rehearsal} kind=build rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

declare -A TREE=(
    [main_base]=base_main
    [main_head]=head_main
    [or_base]=base_or
    [or_head]=head_or
)
declare -A REV=(
    [main_base]=c8a999c25640421fcde013d720c242c5d0d6b6fd
    [main_head]=ceb498444097f5a8b0bc3e494ea614bfcddf5666
    [or_base]=e28b504c99660ccd70c4de75fd2aa16b11958847
    [or_head]=45d57007763d0d966a194e937bc7790cb29eaf38
)
declare -A PKG=(
    [main_base]=bench_main_base
    [main_head]=bench_main_head
    [or_base]=bench_or_base
    [or_head]=bench_or_head
)

{
    echo "label=build"
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host=$(hostname)"
    echo "slurm_job_id=$JOB_LABEL"
    echo "slurm_job_name=${SLURM_JOB_NAME:-UNSET}"
    echo "slurm_partition=${SLURM_JOB_PARTITION:-UNSET}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-UNSET}"
    echo "nproc=$(nproc)"
    echo "cpus_allowed_list=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)"
    echo "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"
    echo "RUSTUP_TOOLCHAIN=$RUSTUP_TOOLCHAIN"
    verify_evo2_power_state
} >"$D/logs/build.meta.txt"

export CARGO_TARGET_DIR="$D/target"
: >"$D/binaries_sha256.tsv"
printf 'build_label\tbin_sha256\tlock_sha256\tgit_head\n' >>"$D/binaries_sha256.tsv"

for label in main_base main_head or_base or_head; do
    tree="${TREE[$label]}"
    rev="${REV[$label]}"
    pkg="${PKG[$label]}"
    cdir="$D/harness/$tree"
    # Use the revision's committed dependency lock so the harness links the
    # same strided/threadteam versions as the PR's own build.
    cp "$D/src/$tree/Cargo.lock" "$cdir/Cargo.lock"
    echo "build label=$label tree=$tree rev=$rev pkg=$pkg start=$(date -u -Is)"
    (cd "$cdir" && cargo metadata --format-version 1 >/dev/null)
    (cd "$cdir" && cargo build --release -j4)
    built="$CARGO_TARGET_DIR/release/$pkg"
    [[ -x "$built" ]] || { echo "ERROR: missing $built" >&2; exit 1; }
    cp "$built" "$D/bin/bench_$label"
    chmod 0755 "$D/bin/bench_$label"
    bin_sha=$(sha256sum "$D/bin/bench_$label" | awk '{print $1}')
    lock_sha=$(sha256sum "$cdir/Cargo.lock" | awk '{print $1}')
    cp "$cdir/Cargo.lock" "$D/logs/Cargo.$label.lock"
    printf '%s\t%s\t%s\t%s\n' "$label" "$bin_sha" "$lock_sha" "$rev" >>"$D/binaries_sha256.tsv"
    sync -f "$D/binaries_sha256.tsv" 2>/dev/null || true
    echo "built label=$label sha=$bin_sha lock=$lock_sha"
done

{
    echo "rustc=$(rustc -V | tr '\n' ';')"
    echo "cargo=$(cargo --version)"
    echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    verify_evo2_power_state
} >>"$D/logs/build.meta.txt"
sync -f "$D/logs/build.meta.txt" 2>/dev/null || true
echo "BUILD_OK job=$JOB_LABEL done=$(date -u -Is)"
