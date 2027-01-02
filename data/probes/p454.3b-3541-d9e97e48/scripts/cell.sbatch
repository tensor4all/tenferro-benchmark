#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --nice=11500
#SBATCH --job-name=A-p454.3b-cell-1t
#SBATCH --output=logs/cell.%j.log
cd "$SLURM_SUBMIT_DIR"
# One cell job: all six gate harness suites (the seven target rows), BEFORE and
# AFTER alternating in the same job (5 rounds of before, after: A B A B A B A B A B
# = 5 launches per arm per cell, order AB-1/AB-2).
#   usage: sbatch scripts/cell.sbatch [rounds]
#   rehearsal (local worker host): REHEARSE=1 bash scripts/cell.sbatch 1
# BEFORE: e28b504c99660ccd70c4de75fd2aa16b11958847 with the six gate example
#         sources overlaid from AFTER.
# AFTER:  d9e97e48e63cd078edb5559aee73a21a3fd71940.
# 1T pins each binary with taskset -c 0. Plain env (six thread-limit vars unset).
set -euo pipefail

D="$SLURM_SUBMIT_DIR"
HARNESS="$D/harness"
ROUNDS="${1:-5}"
REHEARSE="${REHEARSE:-0}"
SUITES="reduce indexing structural softmax norm contraction"

BEFORE_REV=e28b504c99660ccd70c4de75fd2aa16b11958847
AFTER_REV=d9e97e48e63cd078edb5559aee73a21a3fd71940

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
    [[ "$(cat "$D/$side.rev")" == "$rev" ]] || { echo "ERROR: $side rev file mismatch" >&2; exit 2; }
    (cd "$src" && sha256sum --quiet -c "$D/$side.manifest") || { echo "ERROR: $side tree manifest mismatch" >&2; exit 2; }
    for s in $SUITES; do
        rel="crates/tenferro-ops/examples/${s}_cpu_overhead_gate.rs"
        want="$(example_sha "$s")"
        got="$(sha256sum "$src/$rel" | awk '{print $1}')"
        [[ "$got" == "$want" ]] || { echo "ERROR: $side $s example sha mismatch" >&2; exit 2; }
        bin="$D/bin/${s}_cpu_overhead_gate-$side"
        [[ -x "$bin" ]] || { echo "ERROR: missing $bin (build job must run first)" >&2; exit 2; }
        [[ -f "$bin.sha256" ]] || { echo "ERROR: missing $bin.sha256 (build job must run first)" >&2; exit 2; }
        actual_sha=$(sha256sum "$bin" | awk '{print $1}')
        expected_sha=$(cat "$bin.sha256")
        [[ "$actual_sha" == "$expected_sha" ]] || { echo "ERROR: $side $s binary sha $actual_sha != $expected_sha" >&2; exit 2; }
    done
done

if [[ "$REHEARSE" != 1 ]]; then
    : "${SLURM_JOB_ID:?must run inside a Slurm job}"
fi
JOB_LABEL="${SLURM_JOB_ID:-rehearsal}"
OUT_ROOT="$D/results/cells-t1-${JOB_LABEL}"
mkdir -p "$OUT_ROOT/before" "$OUT_ROOT/after" "$D/logs"

if [[ "$REHEARSE" != 1 ]]; then
    trap 'rc=$?; echo "job=$SLURM_JOB_ID kind=cell-t1 rc=$rc" >>"$D/events.log"; sync -f "$D/events.log" 2>/dev/null || true' EXIT
fi

ALLOC_CPUS=$(awk -F':[\t ]*' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
expand_cpu_list "$ALLOC_CPUS" >"$OUT_ROOT/allowed-cpus.txt"
if [[ "$REHEARSE" == 1 ]]; then
    PIN=$(head -n 1 "$OUT_ROOT/allowed-cpus.txt")
else
    PIN=0
fi
for c in $(expand_cpu_list "$PIN"); do
    if ! grep -qx "$c" "$OUT_ROOT/allowed-cpus.txt"; then
        echo "ERROR: requested pin CPU $c not in Cpus_allowed_list $ALLOC_CPUS" >&2
        exit 2
    fi
done
OBS_CPU=8
if ! grep -qx "$OBS_CPU" "$OUT_ROOT/allowed-cpus.txt" || [[ "$PIN" == *"$OBS_CPU"* ]]; then
    OBS_CPU=$(awk -v p="$PIN" 'BEGIN{split(p,a,"-")} {if (!($1 >= a[1] && $1 <= a[2])) {print $1; exit}}' "$OUT_ROOT/allowed-cpus.txt")
fi
[[ -n "$OBS_CPU" ]] || OBS_CPU=$(head -n 1 "$OUT_ROOT/allowed-cpus.txt")

RUSTC_STR=$(rustc -V | tr '\n' ';')
CARGO_STR=$(cargo --version)
read_freq() { if [[ -r "$1" ]]; then tr -d '[:space:]' <"$1"; else echo n/a; fi; }
GOV=$(read_freq "/sys/devices/system/cpu/cpu${PIN%%-*}/cpufreq/scaling_governor")
BOOST=$(read_freq "/sys/devices/system/cpu/cpu${PIN%%-*}/cpufreq/boost")
MAXFREQ=$(read_freq "/sys/devices/system/cpu/cpu${PIN%%-*}/cpufreq/scaling_max_freq")

fsync_file() { sync -f "$1" 2>/dev/null || sync; }
fsync_dir() { sync -f "$1" 2>/dev/null || sync; }

echo "job=$JOB_LABEL pin=$PIN rounds=$ROUNDS host=$(hostname) start=$(date -u -Is) out=$OUT_ROOT"
echo "alloc_cpus=$ALLOC_CPUS measured_cpus=$PIN observer_cpu=$OBS_CPU"
echo "governor=$GOV boost=$BOOST scaling_max_freq=$MAXFREQ"

START_EPOCH=$(date +%s)
seq=0
for r in $(seq 1 "$ROUNDS"); do
    for k in 0 1; do
        if (( k == 0 )); then
            side=before; REV="$BEFORE_REV"; ROLE="pr_base"
        else
            side=after; REV="$AFTER_REV"; ROLE="pr_head"
        fi
        seq=$((seq + 1))
        for suite in $SUITES; do
            BIN="$D/bin/${suite}_cpu_overhead_gate-$side"
            BIN_SHA=$(sha256sum "$BIN" | awk '{print $1}')
            EXAMPLE_SHA=$(example_sha "$suite")
            OUT="$OUT_ROOT/$side/launch-$seq-$suite"
            mkdir -p "$OUT"
            CMD="taskset -c $PIN $BIN"
            {
                echo "revision=$REV"
                echo "side=$side"
                echo "revision_role=$ROLE"
                echo "suite=$suite"
                echo "round=round-$r"
                echo "order=AB-$((k + 1))"
                echo "launch=$seq"
                echo "cell=$side-$suite-launch-$seq"
                echo "example_rel=crates/tenferro-ops/examples/${suite}_cpu_overhead_gate.rs"
                echo "example_sha256=$EXAMPLE_SHA"
                echo "job=$JOB_LABEL"
                echo "partition=${SLURM_JOB_PARTITION:-rehearsal}"
                echo "host=$(hostname)"
                echo "nproc=$(nproc)"
                echo "nproc_all=$(nproc --all)"
                echo "cpus_allowed_list=$ALLOC_CPUS"
                echo "measured_cpus=$PIN"
                echo "observer_cpu=$OBS_CPU"
                echo "pin=taskset -c $PIN"
                echo "command=$CMD"
                echo "start=$(date -u -Is)"
                echo "governor=$GOV"
                echo "boost=$BOOST"
                echo "scaling_max_freq=$MAXFREQ"
                echo "rustc=$RUSTC_STR"
                echo "cargo=$CARGO_STR"
                echo "binary_sha256=$BIN_SHA"
                for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS RAYON_NUM_THREADS NUMEXPR_NUM_THREADS; do
                    if [[ -n "${!v+x}" ]]; then echo "$v=SET=${!v}"; else echo "$v=UNSET"; fi
                done
            } >"$OUT/meta.txt"
            if [[ "$REHEARSE" != 1 ]]; then
                verify_evo2_power_state >>"$OUT/meta.txt"
                if ! BENCHMARK_MEASURED_CPUS="$PIN" BENCHMARK_IDLE_WINDOW_SECONDS=3 BENCHMARK_IDLE_MAX_BUSY=0.05 \
                    wait_for_idle_allocation "$HARNESS" "$PIN" >>"$OUT/meta.txt" 2>&1; then
                    echo "ERROR: idle gate failed for $side $suite launch $seq" >&2
                    exit 75
                fi
            else
                echo "rehearsal=1" >>"$OUT/meta.txt"
            fi
            fsync_file "$OUT/meta.txt"
            python3 -I "$D/scripts/run_cell.py" \
                --binary "$BIN" \
                --out "$OUT" \
                --suite "$suite" \
                --measure-cpus "$PIN" \
                --observer-cpu "$OBS_CPU" \
                --revision "$REV" \
                --side "$side" \
                --round "round-$r" \
                --launch "$seq" \
                --order "AB-$((k + 1))" \
                --job "$JOB_LABEL" \
                --host "$(hostname)" \
                --nproc "$(nproc)" \
                --nproc-all "$(nproc --all)" \
                --cpus-allowed-list "$ALLOC_CPUS" \
                --governor "$GOV" \
                --boost "$BOOST" \
                --scaling-max-freq "$MAXFREQ" \
                --rustc "$RUSTC_STR" \
                --cargo "$CARGO_STR" \
                --example-sha256 "$EXAMPLE_SHA" \
                --binary-sha256 "$BIN_SHA" \
                --command "$CMD"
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
done

if [[ "$REHEARSE" != 1 ]]; then
    verify_evo2_power_state
fi
echo "cell done job=$JOB_LABEL wall_s=$(( $(date +%s) - START_EPOCH )) end=$(date -u -Is)"
