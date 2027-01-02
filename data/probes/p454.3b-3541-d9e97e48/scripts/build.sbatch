#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p454.3b-build
#SBATCH --output=logs/build.%j.log
cd "$SLURM_SUBMIT_DIR"
# Build both heads' six tenferro-ops CPU overhead gate binaries in one job.
# BEFORE: e28b504c99660ccd70c4de75fd2aa16b11958847 (PR #3541 base; squash of
#         #3539) with the six gate example sources overlaid from AFTER.
# AFTER:  d9e97e48e63cd078edb5559aee73a21a3fd71940 (PR #3541 new head).
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
SUITES="reduce indexing structural softmax norm contraction"

BEFORE_REV=e28b504c99660ccd70c4de75fd2aa16b11958847
AFTER_REV=d9e97e48e63cd078edb5559aee73a21a3fd71940
REHEARSE="${REHEARSE:-0}"

example_sha() {
    case "$1" in
        reduce)      echo df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7 ;;
        indexing)    echo d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e ;;
        structural)  echo 75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459 ;;
        softmax)     echo e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a ;;
        norm)        echo d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03 ;;
        contraction) echo 297b5524376c31a402db655f9bd1ad3892366d0930c8b64970a1fa5ebffdb86b ;;
    esac
}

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
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
fi

mkdir -p "$D/logs" "$D/results" "$D/bin"
JOB_LABEL="${SLURM_JOB_ID:-rehearsal}"
if [[ "$REHEARSE" != 1 ]]; then
    trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=build rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT
fi

fsync_file() { sync -f "$1" 2>/dev/null || sync; }

for pair in "before:$BEFORE_REV" "after:$AFTER_REV"; do
    side="${pair%%:*}"
    rev="${pair#*:}"
    src="$D/$side"
    [[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
    [[ "$(cat "$D/$side.rev")" == "$rev" ]] || { echo "ERROR: $side rev file mismatch" >&2; exit 2; }
    (cd "$src" && sha256sum --quiet -c "$D/$side.manifest") || { echo "ERROR: $side tree manifest mismatch" >&2; exit 2; }
    for s in $SUITES; do
        rel="crates/tenferro-ops/examples/${s}_cpu_overhead_gate.rs"
        want="$(example_sha "$s")"
        got="$(sha256sum "$src/$rel" | awk '{print $1}')"
        [[ "$got" == "$want" ]] || { echo "ERROR: $side $s example sha $got != $want" >&2; exit 2; }
    done
done

{
    echo "label=build"
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host=$(hostname)"
    echo "slurm_job_id=$JOB_LABEL"
    echo "slurm_job_name=${SLURM_JOB_NAME:-UNSET}"
    echo "slurm_partition=${SLURM_JOB_PARTITION:-rehearsal}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-UNSET}"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "cpus_allowed_list=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)"
    echo "before_revision=$BEFORE_REV"
    echo "after_revision=$AFTER_REV"
    for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS; do
        if [[ -n "${!v+x}" ]]; then echo "$v=SET=${!v}"; else echo "$v=UNSET"; fi
    done
    echo "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"
    echo "RUSTC_WRAPPER=$RUSTC_WRAPPER"
} >"$D/logs/build.meta.txt"

for pair in "before:$BEFORE_REV" "after:$AFTER_REV"; do
    side="${pair%%:*}"
    rev="${pair#*:}"
    src="$D/$side"
    export CARGO_TARGET_DIR="$D/target-$side"
    echo "build side=$side start=$(date -u -Is) host=$(hostname) nproc=$(nproc) job=$JOB_LABEL rev=$rev target=$CARGO_TARGET_DIR"
    cd "$src"
    cargo build --release --locked -j4 -p tenferro-ops \
        --example reduce_cpu_overhead_gate \
        --example indexing_cpu_overhead_gate \
        --example structural_cpu_overhead_gate \
        --example softmax_cpu_overhead_gate \
        --example norm_cpu_overhead_gate \
        --example contraction_cpu_overhead_gate
    for s in $SUITES; do
        bin="$CARGO_TARGET_DIR/release/examples/${s}_cpu_overhead_gate"
        [[ -x "$bin" ]] || { echo "ERROR: missing $s binary" >&2; exit 1; }
        cp "$bin" "$D/bin/${s}_cpu_overhead_gate-$side"
        chmod 0755 "$D/bin/${s}_cpu_overhead_gate-$side"
        sha256sum "$D/bin/${s}_cpu_overhead_gate-$side" | awk '{print $1}' >"$D/bin/${s}_cpu_overhead_gate-$side.sha256"
        fsync_file "$D/bin/${s}_cpu_overhead_gate-$side"
        fsync_file "$D/bin/${s}_cpu_overhead_gate-$side.sha256"
    done
    (cd "$src" && sha256sum --quiet -c "$D/$side.manifest") || { echo "ERROR: $side tree changed during build" >&2; exit 2; }
    rm -rf "$CARGO_TARGET_DIR"
done

{
    echo "rustc=$(rustc -V | tr '\n' ';')"
    echo "cargo=$(cargo --version)"
    for pair in "before:$BEFORE_REV" "after:$AFTER_REV"; do
        side="${pair%%:*}"
        rev="${pair#*:}"
        echo "side=$side revision=$rev"
        for s in $SUITES; do
            echo "${side}_${s}_example_sha256=$(example_sha "$s")"
            echo "${side}_${s}_binary_sha256=$(cat "$D/bin/${s}_cpu_overhead_gate-$side.sha256")"
        done
    done
    echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >>"$D/logs/build.meta.txt"
fsync_file "$D/logs/build.meta.txt"

echo "BUILD_OK job=$JOB_LABEL done=$(date -u -Is)"
for side in before after; do
    for s in $SUITES; do
        echo "${side}_${s}_binary_sha256=$(cat "$D/bin/${s}_cpu_overhead_gate-$side.sha256")"
    done
done
