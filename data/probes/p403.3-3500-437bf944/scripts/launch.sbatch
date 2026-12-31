#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --nice=11000
#SBATCH --job-name=A-p403.3-3500-linalg-10launches
#SBATCH --output=launches/logs/launches.%j.log
cd "$SLURM_SUBMIT_DIR"
# Ten separate process launches of the AFTER linalg cpu_overhead_gate binary
# (tenferro-rs#3500 at 437bf9445ff8e20e4b43e5472e6d149142c85a69, p403.3).
# Each launch writes its own record dir launch-1 .. launch-10 under
# results/launches-<job>/; summarize.py reports median and range per row.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
AFTER_REV=437bf9445ff8e20e4b43e5472e6d149142c85a69
LINALG_REL=crates/tenferro-one-route-linalg/examples/cpu_overhead_gate.rs
LINALG_SHA=0f1293696296f431e4f09cb3997db7b3236dccbd4e44450c6eefad6764550de2
BIN="$D/bin/cpu_overhead_gate-linalg-after"
BIN_SHA=cd3caae03bf104045cc576e4c3dbc2041ad9bf5c1a149ef7cee8905bdfa64e41
REHEARSE="${REHEARSE:-0}"
N_LAUNCHES="${N_LAUNCHES:-10}"
OUT_ROOT="${OUT_ROOT:-$D/results/launches-${SLURM_JOB_ID:-rehearsal}}"
if [[ "$OUT_ROOT" != /* ]]; then OUT_ROOT="$D/$OUT_ROOT"; fi

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
if [[ -d /usr/lib/llvm-18/lib ]]; then export LIBCLANG_PATH=/usr/lib/llvm-18/lib; fi
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

if [[ "$REHEARSE" != 1 ]]; then
    [[ -d "$D/after" ]] || { echo "ERROR: missing $D/after" >&2; exit 2; }
    [[ "$(git -C "$D/after" rev-parse HEAD)" == "$AFTER_REV" ]] || { echo "ERROR: after tree not at $AFTER_REV" >&2; exit 2; }
    [[ -z "$(git -C "$D/after" status --porcelain)" ]] || { echo "ERROR: after tree is dirty" >&2; exit 2; }
fi
[[ -f "$D/after/$LINALG_REL" ]] || { echo "ERROR: missing example $D/after/$LINALG_REL" >&2; exit 2; }
ACTUAL_EXAMPLE_SHA=$(sha256sum "$D/after/$LINALG_REL" | awk '{print $1}')
[[ "$ACTUAL_EXAMPLE_SHA" == "$LINALG_SHA" ]] || { echo "ERROR: example sha $ACTUAL_EXAMPLE_SHA != $LINALG_SHA" >&2; exit 2; }
[[ -x "$BIN" ]] || { echo "ERROR: missing binary $BIN (do not rebuild here)" >&2; exit 2; }
ACTUAL_BIN_SHA=$(sha256sum "$BIN" | awk '{print $1}')
[[ "$ACTUAL_BIN_SHA" == "$BIN_SHA" ]] || { echo "ERROR: binary sha $ACTUAL_BIN_SHA != $BIN_SHA" >&2; exit 2; }

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

mkdir -p "$OUT_ROOT"
if [[ "$REHEARSE" != 1 ]]; then
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
    mkdir -p "$D/launches/logs"
fi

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
echo "after_rev=$AFTER_REV binary=$BIN binary_sha256=$ACTUAL_BIN_SHA example_sha256=$ACTUAL_EXAMPLE_SHA"
echo "alloc_cpus=$ALLOC_CPUS measured_cpu=$MEASURE_CPU observer_cpu=$OBS_CPU"
echo "rehearse=$REHEARSE governor=$GOV boost=$BOOST scaling_max_freq=$MAXFREQ"

START_EPOCH=$(date +%s)
for i in $(seq 1 "$N_LAUNCHES"); do
    OUT="$OUT_ROOT/launch-$i"
    mkdir -p "$OUT"
    {
        echo "revision=$AFTER_REV"
        echo "side=after"
        echo "revision_role=pr_head"
        echo "suite=linalg"
        echo "round=launch-$i"
        echo "cell=after-linalg-launch-$i"
        echo "example_rel=$LINALG_REL"
        echo "example_sha256=$LINALG_SHA"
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
    if [[ "$REHEARSE" != 1 ]]; then
        verify_evo2_power_state >>"$OUT/meta.txt"
        wait_for_idle_allocation "$HARNESS" "$MEASURE_CPU" | tee -a "$OUT/meta.txt"
    fi
    python3 -I "$D/run_cell.py" \
        --binary "$BIN" \
        --out "$OUT" \
        --measure-cpu "$MEASURE_CPU" \
        --observer-cpu "$OBS_CPU" \
        --revision "$AFTER_REV" \
        --side after \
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
        --example-sha256 "$LINALG_SHA"
    if [[ "$REHEARSE" != 1 ]]; then
        verify_evo2_power_state >>"$OUT/meta.txt"
    fi
    {
        echo "end=$(date -u -Is)"
        echo "rc=0"
    } >>"$OUT/meta.txt"
done

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_power_state
    echo "job=$SLURM_JOB_ID kind=launches rc=0 wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$D/events.log"
fi

python3 -I "$D/launches/summarize.py" "$OUT_ROOT"
