#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --nice=11500
#SBATCH --job-name=A-p403.3-3500-linalg-released
#SBATCH --output=launches/logs/released.%j.log
cd "$SLURM_SUBMIT_DIR"
# Part 2 of owner item 2 (p403.3, tenferro-rs#3500): the released route,
# tenferro 0.19.1 from crates.io (eager concrete call Tensor::svd /
# Tensor::cholesky), alternating against the same bare tlinalg call as the
# one-route linalg gate. Same baseline build: release, baseline target
# features, same patched tlinalg/strided revisions as the AFTER binary.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
REL="$D/released"
MAIN_SHA=7d1c66842bc2a7328562ff12c8083ff389bbe6178246b2158d07ed86c4a0b280
LOCK_SHA=ca22814129e1b6de40c866effd785f71fd6358b0a9cd26554c025a92b4a596fd
N_LAUNCHES="${N_LAUNCHES:-10}"
OUT_ROOT="${OUT_ROOT:-$D/results/released-${SLURM_JOB_ID:-rehearsal}}"
if [[ "$OUT_ROOT" != /* ]]; then OUT_ROOT="$D/$OUT_ROOT"; fi

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

verify_evo2_host
verify_evo2_power_state

[[ -f "$REL/src/main.rs" ]] || { echo "ERROR: missing $REL/src/main.rs" >&2; exit 2; }
[[ -f "$REL/Cargo.lock" ]] || { echo "ERROR: missing $REL/Cargo.lock" >&2; exit 2; }
ACTUAL_MAIN_SHA=$(sha256sum "$REL/src/main.rs" | awk '{print $1}')
[[ "$ACTUAL_MAIN_SHA" == "$MAIN_SHA" ]] || { echo "ERROR: main.rs sha $ACTUAL_MAIN_SHA != $MAIN_SHA" >&2; exit 2; }
ACTUAL_LOCK_SHA=$(sha256sum "$REL/Cargo.lock" | awk '{print $1}')
[[ "$ACTUAL_LOCK_SHA" == "$LOCK_SHA" ]] || { echo "ERROR: Cargo.lock sha $ACTUAL_LOCK_SHA != $LOCK_SHA" >&2; exit 2; }
grep -q 'name = "tenferro-linalg"' "$REL/Cargo.lock" || { echo "ERROR: Cargo.lock lacks tenferro-linalg" >&2; exit 2; }

mkdir -p "$D/launches/logs"
: "${SLURM_JOB_ID:?must run inside a Slurm job}"
BUILD_START=$(date +%s)
(
    cd "$REL"
    cargo build --release --locked
) 2>&1 | tee "$D/launches/logs/released-build.${SLURM_JOB_ID}.log"
BUILD_END=$(date +%s)
BIN="$REL/target/release/released_linalg_gate"
[[ -x "$BIN" ]] || { echo "ERROR: missing built binary $BIN" >&2; exit 2; }
ACTUAL_BIN_SHA=$(sha256sum "$BIN" | awk '{print $1}')

mkdir -p "$OUT_ROOT"
ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
MEASURE_CPU=0
if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$MEASURE_CPU"; then
    MEASURE_CPU=$(expand_cpu_list "$ALLOC_CPUS" | head -n 1)
fi
OBS_CPU=$(expand_cpu_list "$ALLOC_CPUS" | awk -v m="$MEASURE_CPU" '$1 != m {print; exit}')
[[ -n "$OBS_CPU" ]] || OBS_CPU="$MEASURE_CPU"

RUSTC_STR=$(rustc -V | tr '\n' ';')
CARGO_STR=$(cargo --version)
read_freq() { if [[ -r "$1" ]]; then tr -d '[:space:]' <"$1"; else echo n/a; fi; }
GOV=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/scaling_governor")
BOOST=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/boost")
MAXFREQ=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/scaling_max_freq")

echo "job=${SLURM_JOB_ID:-rehearsal} host=$(hostname) start=$(date -u -Is) launches=$N_LAUNCHES out=$OUT_ROOT"
echo "released_route=tenferro-0.19.1-crates.io eager-concrete binary=$BIN binary_sha256=$ACTUAL_BIN_SHA main_sha256=$ACTUAL_MAIN_SHA lock_sha256=$ACTUAL_LOCK_SHA build_s=$(( BUILD_END - BUILD_START ))"
echo "alloc_cpus=$ALLOC_CPUS measured_cpu=$MEASURE_CPU observer_cpu=$OBS_CPU"
echo "governor=$GOV boost=$BOOST scaling_max_freq=$MAXFREQ"

START_EPOCH=$(date +%s)
for i in $(seq 1 "$N_LAUNCHES"); do
    OUT="$OUT_ROOT/launch-$i"
    mkdir -p "$OUT"
    {
        echo "revision=tenferro-0.19.1-crates.io"
        echo "side=released-0.19.1"
        echo "revision_role=released"
        echo "suite=linalg"
        echo "round=launch-$i"
        echo "cell=released-linalg-launch-$i"
        echo "example_rel=released/src/main.rs"
        echo "example_sha256=$MAIN_SHA"
        echo "job=${SLURM_JOB_ID:-rehearsal}"
        echo "partition=${SLURM_JOB_PARTITION:-rehearsal}"
        echo "host=$(hostname)"
        echo "nproc=$(nproc)"
        echo "nproc_all=$(nproc --all)"
        echo "alloc_cpus=$ALLOC_CPUS"
        echo "measured_cpu=$MEASURE_CPU"
        echo "observer_cpu=$OBS_CPU"
        echo "launch=$i"
        echo "start=$(date -u -Is)"
        echo "governor=$GOV"
        echo "boost=$BOOST"
        echo "scaling_max_freq=$MAXFREQ"
        echo "rustc=$RUSTC_STR"
        echo "cargo=$CARGO_STR"
        echo "binary_sha256=$ACTUAL_BIN_SHA"
    } >"$OUT/meta.txt"
    verify_evo2_power_state >>"$OUT/meta.txt"
    wait_for_idle_allocation "$HARNESS" "$MEASURE_CPU" | tee -a "$OUT/meta.txt"
    python3 -I "$D/run_cell.py" \
        --binary "$BIN" \
        --out "$OUT" \
        --measure-cpu "$MEASURE_CPU" \
        --observer-cpu "$OBS_CPU" \
        --revision "tenferro-0.19.1-crates.io" \
        --side "released-0.19.1" \
        --suite linalg \
        --round "launch-$i" \
        --job "${SLURM_JOB_ID:-rehearsal}" \
        --host "$(hostname)" \
        --nproc "$(nproc)" \
        --nproc-all "$(nproc --all)" \
        --governor "$GOV" \
        --boost "$BOOST" \
        --scaling-max-freq "$MAXFREQ" \
        --rustc "$RUSTC_STR" \
        --cargo "$CARGO_STR" \
        --example-sha256 "$MAIN_SHA"
    verify_evo2_power_state >>"$OUT/meta.txt"
    {
        echo "end=$(date -u -Is)"
        echo "rc=0"
    } >>"$OUT/meta.txt"
done

verify_evo2_power_state
echo "job=$SLURM_JOB_ID kind=released-launches rc=0 wall_s=$(( $(date +%s) - START_EPOCH )) binary_sha256=$ACTUAL_BIN_SHA" >>"$D/events.log"

python3 -I "$D/launches/summarize.py" "$OUT_ROOT"
