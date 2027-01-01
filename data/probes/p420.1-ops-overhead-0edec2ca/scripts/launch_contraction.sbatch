#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --nice=11000
#SBATCH --job-name=A-p420.1-contraction-launches
#SBATCH --output=logs/contraction.%j.log
cd "$SLURM_SUBMIT_DIR"
# Ten separate process launches per arm of the tenferro-ops contraction overhead
# gate binary (matmul case), alternating BEFORE (1b426e72) and AFTER (0edec2ca).
# Each launch writes results/contraction-launches-<job>/{before,after}/launch-1..N.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
BEFORE_REV=1b426e72cb051c60ce54fc140260c2ec1cdd2e23
AFTER_REV=0edec2cab3abc6dd0b389f2231221c32a8b64c69
SUITE=contraction
EXAMPLE_REL=crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
EXAMPLE_SHA=866c8c6c66a41751681dca4eadaefc206bbc73a966149734931d0f05a25ef843
BEFORE_BIN="$D/bin/contraction_cpu_overhead_gate-before"
AFTER_BIN="$D/bin/contraction_cpu_overhead_gate-after"
N_LAUNCHES="${N_LAUNCHES:-10}"
REHEARSE="${REHEARSE:-0}"
OUT_ROOT="${OUT_ROOT:-$D/results/${SUITE}-launches-${SLURM_JOB_ID:-rehearsal}}"
if [[ "$OUT_ROOT" != /* ]]; then OUT_ROOT="$D/$OUT_ROOT"; fi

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
    [[ -f "$src/$EXAMPLE_REL" ]] || { echo "ERROR: missing $side $EXAMPLE_REL" >&2; exit 2; }
    [[ "$(sha256sum "$src/$EXAMPLE_REL" | awk '{print $1}')" == "$EXAMPLE_SHA" ]] || { echo "ERROR: $side example sha mismatch" >&2; exit 2; }
done

for pair in "before:$BEFORE_BIN" "after:$AFTER_BIN"; do
    side="${pair%%:*}"
    bin="${pair#*:}"
    [[ -x "$bin" ]] || { echo "ERROR: missing $bin (build job must run first)" >&2; exit 2; }
    [[ -f "$bin.sha256" ]] || { echo "ERROR: missing $bin.sha256 (build job must run first)" >&2; exit 2; }
    actual_sha=$(sha256sum "$bin" | awk '{print $1}')
    expected_sha=$(cat "$bin.sha256")
    [[ "$actual_sha" == "$expected_sha" ]] || { echo "ERROR: $side binary sha $actual_sha != $expected_sha" >&2; exit 2; }
done
ACTUAL_BEFORE_SHA=$(sha256sum "$BEFORE_BIN" | awk '{print $1}')
ACTUAL_AFTER_SHA=$(sha256sum "$AFTER_BIN" | awk '{print $1}')

if [[ "$REHEARSE" != 1 ]]; then
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
fi
mkdir -p "$OUT_ROOT/before" "$OUT_ROOT/after" "$D/logs"

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
MEASURE_CPU=0
if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$MEASURE_CPU"; then
    MEASURE_CPU=$(expand_cpu_list "$ALLOC_CPUS" | head -n 1)
fi
# 1T profile on evo2: measured CPU 0, observer CPU in 8-15.
OBS_CPU=$(expand_cpu_list "$ALLOC_CPUS" | awk -v m="$MEASURE_CPU" '$1 >= 8 && $1 <= 15 && $1 != m {print; exit}')
if [[ -z "$OBS_CPU" ]]; then
    OBS_CPU=$(expand_cpu_list "$ALLOC_CPUS" | awk -v m="$MEASURE_CPU" '$1 != m {print; exit}')
fi
[[ -n "$OBS_CPU" ]] || OBS_CPU="$MEASURE_CPU"

RUSTC_STR=$(rustc -V | tr '\n' ';')
CARGO_STR=$(cargo --version)
read_freq() { if [[ -r "$1" ]]; then tr -d '[:space:]' <"$1"; else echo n/a; fi; }
GOV=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/scaling_governor")
BOOST=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/boost")
MAXFREQ=$(read_freq "/sys/devices/system/cpu/cpu$MEASURE_CPU/cpufreq/scaling_max_freq")

echo "job=${SLURM_JOB_ID:-rehearsal} suite=$SUITE host=$(hostname) start=$(date -u -Is) launches_per_arm=$N_LAUNCHES out=$OUT_ROOT"
echo "before_rev=$BEFORE_REV before_binary_sha256=$ACTUAL_BEFORE_SHA"
echo "after_rev=$AFTER_REV after_binary_sha256=$ACTUAL_AFTER_SHA example_sha256=$EXAMPLE_SHA"
echo "alloc_cpus=$ALLOC_CPUS measured_cpu=$MEASURE_CPU observer_cpu=$OBS_CPU"
echo "governor=$GOV boost=$BOOST scaling_max_freq=$MAXFREQ"

START_EPOCH=$(date +%s)
for i in $(seq 1 "$N_LAUNCHES"); do
    for side in before after; do
        if [[ "$side" == before ]]; then
            REV="$BEFORE_REV"; BIN="$BEFORE_BIN"; BIN_SHA="$ACTUAL_BEFORE_SHA"; ROLE="previous_head"
        else
            REV="$AFTER_REV"; BIN="$AFTER_BIN"; BIN_SHA="$ACTUAL_AFTER_SHA"; ROLE="pr_head"
        fi
        OUT="$OUT_ROOT/$side/launch-$i"
        mkdir -p "$OUT"
        {
            echo "revision=$REV"
            echo "side=$side"
            echo "revision_role=$ROLE"
            echo "suite=$SUITE"
            echo "round=launch-$i"
            echo "cell=$side-$SUITE-launch-$i"
            echo "example_rel=$EXAMPLE_REL"
            echo "example_sha256=$EXAMPLE_SHA"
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
            echo "binary_sha256=$BIN_SHA"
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
            --revision "$REV" \
            --side "$side" \
            --suite "$SUITE" \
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
            --example-sha256 "$EXAMPLE_SHA"
        if [[ "$REHEARSE" != 1 ]]; then
            verify_evo2_power_state >>"$OUT/meta.txt"
        fi
        {
            echo "end=$(date -u -Is)"
            echo "rc=0"
        } >>"$OUT/meta.txt"
    done
done

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_power_state
    echo "job=$SLURM_JOB_ID kind=$SUITE-launches before_sha256=$ACTUAL_BEFORE_SHA after_sha256=$ACTUAL_AFTER_SHA rc=0 wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$D/events.log"
fi

python3 -I "$D/summarize.py" "$OUT_ROOT/before"
python3 -I "$D/summarize.py" "$OUT_ROOT/after"
python3 -I "$D/summarize_arms.py" "$OUT_ROOT"
