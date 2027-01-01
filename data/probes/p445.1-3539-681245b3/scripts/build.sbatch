#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --nice=13000
#SBATCH --job-name=A-p445.1-build
#SBATCH --output=logs/build.%j.log
cd "$SLURM_SUBMIT_DIR"
# Build one head's five tenferro-ops CPU overhead gate binaries (-j4, 4 CPUs).
#   usage: sbatch --job-name=A-p445.1-build-before --output=logs/build-before.%j.log scripts/build.sbatch before
#          sbatch --job-name=A-p445.1-build-after  --output=logs/build-after.%j.log  scripts/build.sbatch after
#
# BEFORE tree: base 555aa459d1314bff57befeae1ac8eb0e66e7bb52 with the five
# expanded gate example sources overlaid from 681245b31c50cc5761f05fabbcbd94d9e6035ff0
# (identical to a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0, the harness revision of
# the PR body's local table). Production code is entirely the base commit.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
SIDE="${1:?usage: build.sbatch before|after}"

SUITES="reduce indexing structural softmax norm"
case "$SIDE" in
    before) REV=555aa459d1314bff57befeae1ac8eb0e66e7bb52 ;;
    after)  REV=681245b31c50cc5761f05fabbcbd94d9e6035ff0 ;;
    *) echo "ERROR: unknown side '$SIDE'" >&2; exit 2 ;;
esac

example_sha() {
    case "$1" in
        reduce)     echo df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7 ;;
        indexing)   echo d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e ;;
        structural) echo 75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459 ;;
        softmax)    echo e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a ;;
        norm)       echo d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03 ;;
    esac
}

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=4
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"
verify_evo2_host
verify_evo2_power_state

src="$D/$SIDE"
[[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
[[ "$(git -C "$src" rev-parse HEAD)" == "$REV" ]] || { echo "ERROR: $SIDE tree not at $REV" >&2; exit 2; }
for s in $SUITES; do
    rel="crates/tenferro-ops/examples/${s}_cpu_overhead_gate.rs"
    want="$(example_sha "$s")"
    got="$(sha256sum "$src/$rel" | awk '{print $1}')"
    [[ "$got" == "$want" ]] || { echo "ERROR: $SIDE $s example sha $got != $want" >&2; exit 2; }
done
if [[ "$SIDE" == before ]]; then
    changed="$(git -C "$src" status --porcelain | awk '{print $2}' | sort | tr '\n' ' ')"
    expected="crates/tenferro-ops/examples/indexing_cpu_overhead_gate.rs crates/tenferro-ops/examples/norm_cpu_overhead_gate.rs crates/tenferro-ops/examples/reduce_cpu_overhead_gate.rs crates/tenferro-ops/examples/softmax_cpu_overhead_gate.rs crates/tenferro-ops/examples/structural_cpu_overhead_gate.rs "
    [[ "$changed" == "$expected" ]] || { echo "ERROR: BEFORE tree has unexpected changes: $changed" >&2; exit 2; }
else
    [[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: AFTER tree is dirty" >&2; exit 2; }
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"
mkdir -p "$D/logs" "$D/results" "$D/bin"

trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=build-'"$SIDE"' after=$REV rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT

fsync_file() { sync -f "$1" 2>/dev/null || sync; }
ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
{
    echo "label=build-$SIDE"
    echo "start_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host=$(hostname)"
    echo "slurm_job_id=$SLURM_JOB_ID"
    echo "slurm_job_name=${SLURM_JOB_NAME:-UNSET}"
    echo "slurm_partition=${SLURM_JOB_PARTITION:-UNSET}"
    echo "slurm_cpus_per_task=${SLURM_CPUS_PER_TASK:-UNSET}"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "cpus_allowed_list=$ALLOC_CPUS"
    echo "revision=$REV"
    echo "side=$SIDE"
    for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS; do
        if [[ -n "${!v+x}" ]]; then echo "$v=SET=${!v}"; else echo "$v=UNSET"; fi
    done
    echo "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"
    echo "RUSTC_WRAPPER=$RUSTC_WRAPPER"
    echo "command=cargo build --release --locked -j4 -p tenferro-ops --example reduce_cpu_overhead_gate --example indexing_cpu_overhead_gate --example structural_cpu_overhead_gate --example softmax_cpu_overhead_gate --example norm_cpu_overhead_gate"
} >"$D/logs/build-$SIDE.meta.txt"

export CARGO_TARGET_DIR="$D/target-$SIDE"
echo "build start=$(date -u -Is) host=$(hostname) nproc=$(nproc) job=$SLURM_JOB_ID side=$SIDE rev=$REV target=$CARGO_TARGET_DIR"
cd "$src"
cargo build --release --locked -j4 -p tenferro-ops \
    --example reduce_cpu_overhead_gate \
    --example indexing_cpu_overhead_gate \
    --example structural_cpu_overhead_gate \
    --example softmax_cpu_overhead_gate \
    --example norm_cpu_overhead_gate

for s in $SUITES; do
    bin="$CARGO_TARGET_DIR/release/examples/${s}_cpu_overhead_gate"
    [[ -x "$bin" ]] || { echo "ERROR: missing $s binary" >&2; exit 1; }
    cp "$bin" "$D/bin/${s}_cpu_overhead_gate-$SIDE"
    chmod 0755 "$D/bin/${s}_cpu_overhead_gate-$SIDE"
    sha256sum "$D/bin/${s}_cpu_overhead_gate-$SIDE" | awk '{print $1}' >"$D/bin/${s}_cpu_overhead_gate-$SIDE.sha256"
    fsync_file "$D/bin/${s}_cpu_overhead_gate-$SIDE"
    fsync_file "$D/bin/${s}_cpu_overhead_gate-$SIDE.sha256"
done

if [[ "$SIDE" == before ]]; then
    changed="$(git -C "$src" status --porcelain | awk '{print $2}' | sort | tr '\n' ' ')"
    expected="crates/tenferro-ops/examples/indexing_cpu_overhead_gate.rs crates/tenferro-ops/examples/norm_cpu_overhead_gate.rs crates/tenferro-ops/examples/reduce_cpu_overhead_gate.rs crates/tenferro-ops/examples/softmax_cpu_overhead_gate.rs crates/tenferro-ops/examples/structural_cpu_overhead_gate.rs "
    [[ "$changed" == "$expected" ]] || { echo "ERROR: BEFORE tree changed during build: $changed" >&2; exit 2; }
else
    [[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: AFTER tree dirty after build" >&2; exit 2; }
fi

{
    echo "rustc=$(rustc -V | tr '\n' ';')"
    echo "cargo=$(cargo --version)"
    echo "revision=$REV"
    echo "side=$SIDE"
    for s in $SUITES; do
        echo "${s}_example_sha256=$(example_sha "$s")"
        echo "${s}_binary_sha256=$(cat "$D/bin/${s}_cpu_overhead_gate-$SIDE.sha256")"
    done
    echo "end_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} >>"$D/logs/build-$SIDE.meta.txt"
fsync_file "$D/logs/build-$SIDE.meta.txt"

# Free the large build tree; only the binaries and logs are needed after this.
rm -rf "$CARGO_TARGET_DIR"
echo "side=$SIDE revision=$REV"
for s in $SUITES; do echo "${SIDE}_${s}_binary_sha256=$(cat "$D/bin/${s}_cpu_overhead_gate-$SIDE.sha256")"; done
echo "BUILD_OK side=$SIDE done=$(date -u -Is)"
