#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --nice=11500
#SBATCH --job-name=A-p430.1-cell
#SBATCH --output=logs/cell.%j.log
cd "$SLURM_SUBMIT_DIR"
# One cell job: BEFORE and AFTER alternate ABBA in the same job for >=3 rounds.
#   usage: sbatch scripts/cell.sbatch <ops|contraction> [label] [rounds]
# Each launch records results/<suite>-<label>-<job>/<side>/launch-<seq>/.
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
SUITE="${1:?usage: cell.sbatch <ops|contraction> [label] [rounds]}"
LABEL="${2:-short}"
ROUNDS="${3:-3}"
REHEARSE="${REHEARSE:-0}"

BEFORE_REV=4611b2d66e55ca9e94ad090841f779bd44930402
AFTER_REV=1ea475cd3ca248c08965080c89bb9b59553df6fe
case "$SUITE" in
    ops)
        BEFORE_EXAMPLE_REL=crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs
        AFTER_EXAMPLE_REL=crates/tenferro-ops/examples/ops_cpu_overhead_gate.rs
        BEFORE_EXAMPLE_SHA=1ea3d9a5bfee57e0ab278d77d44a7d7c3db6ca966d8ebba0308951a72a61e7e3
        AFTER_EXAMPLE_SHA=0770a6e7a3af967bca71047a26a601e1abc3e8600b1640ede6488a6fc281e3c1
        BEFORE_BIN="$D/bin/ops_cpu_overhead_gate-before"
        AFTER_BIN="$D/bin/ops_cpu_overhead_gate-after"
        ;;
    contraction)
        BEFORE_EXAMPLE_REL=crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
        AFTER_EXAMPLE_REL=crates/tenferro-ops/examples/contraction_cpu_overhead_gate.rs
        BEFORE_EXAMPLE_SHA=564a4a4051c1948d7c9c06132521ca3f7a3c8023d66bb2eda2f9c37db0cae637
        AFTER_EXAMPLE_SHA=297b5524376c31a402db655f9bd1ad3892366d0930c8b64970a1fa5ebffdb86b
        BEFORE_BIN="$D/bin/contraction_cpu_overhead_gate-before"
        AFTER_BIN="$D/bin/contraction_cpu_overhead_gate-after"
        ;;
    *) echo "ERROR: unknown suite '$SUITE' (expected ops|contraction)" >&2; exit 2 ;;
esac

export PATH="$HOME/.cargo/bin:$PATH" RUSTUP_TOOLCHAIN=1.100.1 RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_host
    verify_evo2_power_state
fi

for pair in "before:$BEFORE_REV:$BEFORE_EXAMPLE_SHA" "after:$AFTER_REV:$AFTER_EXAMPLE_SHA"; do
    side="${pair%%:*}"
    rest="${pair#*:}"
    rev="${rest%%:*}"
    sha="${rest#*:}"
    src="$D/$side"
    rel_var="${side^^}_EXAMPLE_REL"
    rel="${!rel_var}"
    [[ -d "$src" ]] || { echo "ERROR: missing $src" >&2; exit 2; }
    [[ "$(git -C "$src" rev-parse HEAD)" == "$rev" ]] || { echo "ERROR: $side tree not at $rev" >&2; exit 2; }
    [[ -z "$(git -C "$src" status --porcelain)" ]] || { echo "ERROR: $side tree is dirty" >&2; exit 2; }
    [[ "$(sha256sum "$src/$rel" | awk '{print $1}')" == "$sha" ]] || { echo "ERROR: $side example sha mismatch" >&2; exit 2; }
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
    [[ -s "$D/results/path-counts-after.txt" ]] || { echo "ERROR: results/path-counts-after.txt missing (count before you time; build-after job must run first)" >&2; exit 2; }
    if ! grep -q 'Direct flat-slice hits' "$D/results/path-counts-after.txt"; then
        echo "ERROR: results/path-counts-after.txt has no path-count table" >&2; exit 2
    fi
fi

OUT_ROOT="${OUT_ROOT:-$D/results/${SUITE}-${LABEL}-${SLURM_JOB_ID:-rehearsal}}"
if [[ "$OUT_ROOT" != /* ]]; then OUT_ROOT="$D/$OUT_ROOT"; fi
mkdir -p "$OUT_ROOT/before" "$OUT_ROOT/after" "$D/logs"

if [[ "$REHEARSE" != 1 ]]; then
    trap 'rc=$?; echo "job=$SLURM_JOB_ID kind='"$SUITE"'-'"$LABEL"' rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT
fi

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
MEASURE_CPU=0
if ! expand_cpu_list "$ALLOC_CPUS" | grep -qx "$MEASURE_CPU"; then
    MEASURE_CPU=$(expand_cpu_list "$ALLOC_CPUS" | head -n 1)
fi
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

fsync_file() { sync -f "$1" 2>/dev/null || sync; }
fsync_dir() { sync -f "$1" 2>/dev/null || sync; }

echo "job=${SLURM_JOB_ID:-rehearsal} suite=$SUITE label=$LABEL rounds=$ROUNDS host=$(hostname) start=$(date -u -Is) out=$OUT_ROOT"
echo "before_rev=$BEFORE_REV before_binary_sha256=$ACTUAL_BEFORE_SHA"
echo "after_rev=$AFTER_REV after_binary_sha256=$ACTUAL_AFTER_SHA"
echo "alloc_cpus=$ALLOC_CPUS measured_cpu=$MEASURE_CPU observer_cpu=$OBS_CPU"
echo "governor=$GOV boost=$BOOST scaling_max_freq=$MAXFREQ"

START_EPOCH=$(date +%s)
sides=(before after after before)
seq=0
for r in $(seq 1 "$ROUNDS"); do
    for k in 0 1 2 3; do
        side="${sides[$k]}"
        seq=$((seq + 1))
        if [[ "$side" == before ]]; then
            REV="$BEFORE_REV"; BIN="$BEFORE_BIN"; BIN_SHA="$ACTUAL_BEFORE_SHA"; ROLE="previous_head"
            EXAMPLE_REL="$BEFORE_EXAMPLE_REL"; EXAMPLE_SHA="$BEFORE_EXAMPLE_SHA"
        else
            REV="$AFTER_REV"; BIN="$AFTER_BIN"; BIN_SHA="$ACTUAL_AFTER_SHA"; ROLE="pr_head"
            EXAMPLE_REL="$AFTER_EXAMPLE_REL"; EXAMPLE_SHA="$AFTER_EXAMPLE_SHA"
        fi
        OUT="$OUT_ROOT/$side/launch-$seq"
        mkdir -p "$OUT"
        {
            echo "revision=$REV"
            echo "side=$side"
            echo "revision_role=$ROLE"
            echo "suite=$SUITE"
            echo "cell_label=$LABEL"
            echo "round=round-$r"
            echo "order=ABBA-$((k + 1))"
            echo "launch=$seq"
            echo "cell=$side-$SUITE-$LABEL-launch-$seq"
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
        fsync_file "$OUT/meta.txt"
        python3 -I "$D/scripts/run_cell.py" \
            --binary "$BIN" \
            --out "$OUT" \
            --measure-cpu "$MEASURE_CPU" \
            --observer-cpu "$OBS_CPU" \
            --revision "$REV" \
            --side "$side" \
            --suite "$SUITE" \
            --round "round-$r" \
            --launch "$seq" \
            --order "ABBA-$((k + 1))" \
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
        fsync_file "$OUT/meta.txt"
        fsync_dir "$OUT"
    done
done

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_power_state
fi

python3 -I "$D/scripts/summarize.py" "$OUT_ROOT/before"
python3 -I "$D/scripts/summarize.py" "$OUT_ROOT/after"
python3 -I "$D/scripts/summarize_arms.py" "$OUT_ROOT"
echo "cell done suite=$SUITE label=$LABEL job=${SLURM_JOB_ID:-rehearsal} wall_s=$(( $(date +%s) - START_EPOCH )) end=$(date -u -Is)"
