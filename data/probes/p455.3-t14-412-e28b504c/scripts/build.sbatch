#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p455.3-t14-build
#SBATCH --output=logs/build.%j.log
cd "${SLURM_SUBMIT_DIR:-$PWD}"
# Build one T14 arm's four benchmark binaries.
#   usage: sbatch scripts/build.sbatch before|after
# BEFORE is crates.io tenferro 0.19.1 (tenferro-cpu/tensor/linalg/runtime/ad
# = "=0.19.1", release commit c86b7f13d505f183db97e896f4cf1eb9f6f41641).
# AFTER is redesign/one-route head e28b504c99660ccd70c4de75fd2aa16b11958847.
set -euo pipefail

D="${SLURM_SUBMIT_DIR:-$PWD}"
HARNESS="$D/harness"
SIDE="${1:?usage: build.sbatch before|after}"
REHEARSE="${REHEARSE:-0}"

case "$SIDE" in
    before) REV=c86b7f13d505f183db97e896f4cf1eb9f6f41641 ;;
    after)  REV=e28b504c99660ccd70c4de75fd2aa16b11958847 ;;
    *) echo "ERROR: unknown side '$SIDE'" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=4
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
unset OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"
if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

[[ -d "$D/$SIDE" ]] || { echo "ERROR: missing $D/$SIDE" >&2; exit 2; }
[[ -f "$D/manifests/$SIDE.manifest" ]] || { echo "ERROR: missing manifest" >&2; exit 2; }
(cd "$D" && sha256sum --quiet -c "manifests/$SIDE.manifest") || {
    echo "ERROR: $SIDE source manifest mismatch" >&2; exit 2;
}

mkdir -p "$D/logs" "$D/bin/$SIDE" "$D/results"
JOB_LABEL="${SLURM_JOB_ID:-rehearsal}"
trap 'rc=$?; echo "job=$JOB_LABEL kind=build side='"$SIDE"' rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

fsync_file() { sync -f "$1" 2>/dev/null || sync; }
ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
{
    echo "label=build-$SIDE"
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host=$(hostname)"
    echo "slurm_job_id=$JOB_LABEL"
    echo "slurm_job_name=${SLURM_JOB_NAME:-UNSET}"
    echo "slurm_partition=${SLURM_JOB_PARTITION:-rehearsal}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-UNSET}"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "cpus_allowed_list=$ALLOC_CPUS"
    echo "side=$SIDE"
    echo "revision=$REV"
    if [[ "$SIDE" == before ]]; then
        echo "source=crates.io tenferro 0.19.1 (release commit $REV); extern/tenferro-rs symlink only for build.rs API probe"
    else
        echo "source=path checkout tenferro-rs head $REV"
    fi
    for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS; do
        if [[ -n "${!v+x}" ]]; then echo "$v=SET=${!v}"; else echo "$v=UNSET"; fi
    done
    echo "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"
    echo "RUSTC_WRAPPER=$RUSTC_WRAPPER"
} >"$D/logs/build-$SIDE.meta.txt"

BUILD_START=$(date +%s)
export CARGO_TARGET_DIR="$D/target-$SIDE"
cd "$D/$SIDE"
echo "build start=$(date -u -Is) host=$(hostname) nproc=$(nproc) job=$JOB_LABEL side=$SIDE rev=$REV target=$CARGO_TARGET_DIR"
cargo build --release --locked -j4 --no-default-features --features native \
    --bin benchmark_cpu_public_api --bin perf_issue_case --bin publication_gate

cp "$CARGO_TARGET_DIR/release/benchmark_cpu_public_api" "$D/bin/$SIDE/benchmark_cpu_public_api"
cp "$CARGO_TARGET_DIR/release/perf_issue_case" "$D/bin/$SIDE/perf_issue_case"
cp "$CARGO_TARGET_DIR/release/publication_gate" "$D/bin/$SIDE/publication_gate"

export CARGO_TARGET_DIR="$D/target-$SIDE-mwe"
echo "build mwe start=$(date -u -Is) side=$SIDE target=$CARGO_TARGET_DIR"
cargo build --release --locked -j4 --manifest-path "$D/$SIDE/mwe/cpu_followup/Cargo.toml"
cp "$CARGO_TARGET_DIR/release/cpu-followup-mwe" "$D/bin/$SIDE/cpu-followup-mwe"

for b in benchmark_cpu_public_api perf_issue_case publication_gate cpu-followup-mwe; do
    out="$D/bin/$SIDE/$b"
    [[ -x "$out" ]] || { echo "ERROR: missing binary $out" >&2; exit 1; }
    chmod 0755 "$out"
    sha256sum "$out" | awk '{print $1}' >"$out.sha256"
    fsync_file "$out"
    fsync_file "$out.sha256"
done

(cd "$D" && sha256sum --quiet -c "manifests/$SIDE.manifest") || {
    echo "ERROR: $SIDE source manifest mismatch after build" >&2; exit 2;
}

rm -rf "$D/target-$SIDE" "$D/target-$SIDE-mwe"

{
    echo "rustc=$(rustc -V | tr '\n' ';')"
    echo "cargo=$(cargo --version)"
    echo "revision=$REV"
    echo "side=$SIDE"
    for b in benchmark_cpu_public_api perf_issue_case publication_gate cpu-followup-mwe; do
        echo "${b}_binary_sha256=$(cat "$D/bin/$SIDE/$b.sha256")"
    done
    echo "build_wall_s=$(( $(date +%s) - BUILD_START ))"
    echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >>"$D/logs/build-$SIDE.meta.txt"
fsync_file "$D/logs/build-$SIDE.meta.txt"

echo "BUILD_OK side=$SIDE revision=$REV done=$(date -u -Is)"
for b in benchmark_cpu_public_api perf_issue_case publication_gate cpu-followup-mwe; do
    echo "${SIDE}_${b}_binary_sha256=$(cat "$D/bin/$SIDE/$b.sha256")"
done
