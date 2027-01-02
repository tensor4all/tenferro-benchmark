#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --job-name=tenferro-perf3148
#
# One-cell perf attribution runner for tenferro-rs#3148 on evo2 (partition
# `perf`). One Slurm job runs one cell of the f32 [2,2] exp chain
# (`src/bin/perf_issue_case/latency_exp_chain.rs`):
#
#   compute_t1 compute_t8          forward_direct_vs_inference (concrete exp_read)
#   untracked_t1 untracked_t8      forward_eager_untracked (constant_from)
#   tracked_fwd_t1 tracked_fwd_t8  forward_eager_tracked (forward only, #3082 arm)
#   tracked_bwd_t1 tracked_bwd_t8  forward_backward_eager_tracked (#614 arm)
#
# Each cell builds `perf_issue_case` with frame pointers and debug info in the
# shared campaign target dir, measures the N=10/N=100 slope over 3 alternating
# rounds, runs `perf record -F 499 -g --call-graph dwarf` over the timed N=100
# loop, and writes the raw evidence under $EVO2_PERF_ROOT/cells/<cell>/.
# Power state (governor/boost/scaling_max_freq) is verified before and after
# every cell; `scaling_cur_freq` samples are recorded before, during and after
# the run and summarized with exact `scaling_min_freq` readings classified as
# idle (not failures), keeping the 2,850,000 kHz threshold for the record.
#
# Usage (on evo2):
#   scripts/evo2/perf_attribution.sbatch --list-cells
#   scripts/evo2/perf_attribution.sbatch --test        # dry run, no sbatch
#   sbatch --exclusive --chdir=<repo> \
#       --export=ALL,EVO2_PERF_ROOT=$HOME/work/p147-3148 \
#       scripts/evo2/perf_attribution.sbatch --cell compute_t1
#
# Environment:
#   EVO2_PERF_ROOT     campaign results root (default $HOME/work/p147-3148)
#   EVO2_REPO_DIR      benchmark checkout (default $SLURM_SUBMIT_DIR)
#   TENFERRO_REF       tenferro-rs revision (default: harness build pin)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="${EVO2_REPO_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../.." && pwd)}}"
WORK_ROOT="${BENCH_WORK_ROOT:-$HOME/work}"
WORK_ROOT="${WORK_ROOT/#\~\//$HOME/}"
WORK_ROOT="${WORK_ROOT/#\$HOME\//$HOME/}"
ROOT="${EVO2_PERF_ROOT:-$WORK_ROOT/p147-3148}"
CELL="${1:-}"
if [[ "${CELL}" == "--cell" ]]; then
    CELL="${2:-}"
elif [[ "${CELL}" == --cell=* ]]; then
    CELL="${CELL#*=}"
fi

cells_tsv() {
    cat <<'EOF'
compute_t1	compute	1	0
compute_t8	compute	8	0-7
untracked_t1	untracked	1	0
untracked_t8	untracked	8	0-7
tracked_fwd_t1	tracked_fwd	1	0
tracked_fwd_t8	tracked_fwd	8	0-7
tracked_bwd_t1	tracked_bwd	1	0
tracked_bwd_t8	tracked_bwd	8	0-7
EOF
}

arm_for() {
    case "$1" in
        compute) echo forward_direct_vs_inference ;;
        untracked) echo forward_eager_untracked ;;
        tracked_fwd) echo forward_eager_tracked ;;
        tracked_bwd) echo forward_backward_eager_tracked ;;
        *) echo "ERROR: bad arm $1" >&2; return 2 ;;
    esac
}

cell_row() {
    cells_tsv | awk -F'\t' -v cell="$1" '$1 == cell { print; found = 1; exit } END { if (!found) exit 1 }'
}

params_for_n() {
    printf '{"kind":"cpu_latency_exp_chain","arm":"%s","dtype":"f32","shape":[2,2],"input":[0.1,0.2,0.3,0.4],"n":%s}' "$1" "$2"
}

usage() {
    cat <<'EOF'
usage: scripts/evo2/perf_attribution.sbatch --list-cells | --test | --cell <cell>

  --list-cells   print the cell table (id, arm key, threads, pinned CPUs)
  --test         dry run outside Slurm: validate the checkout, host, power
                 state, required tools, cell table and parameter JSON without
                 building, timing or submitting anything
  --cell <cell>  run one cell inside a Slurm job on partition perf
EOF
}

if [[ "$CELL" == "--list-cells" ]]; then
    cells_tsv
    exit 0
fi
if [[ "$CELL" == "-h" || "$CELL" == "--help" ]]; then
    usage
    exit 0
fi

cd "$REPO"
# shellcheck source=scripts/tenferro_checkout.sh
source "$REPO/scripts/tenferro_checkout.sh"
export EVO2_SBATCH_SOURCE_ONLY=1
# shellcheck source=scripts/evo2/run.sbatch
source "$REPO/scripts/evo2/run.sbatch"

if [[ "$CELL" == "--test" ]]; then
    prepend_user_tool_bins
    for tool in cargo rustc perf python3 taskset git; do
        command -v "$tool" >/dev/null 2>&1 || { echo "ERROR: missing tool '$tool' on PATH ($PATH)" >&2; exit 2; }
    done
    verify_evo2_host
    verify_evo2_power_state
    PIN="${TENFERRO_REF:-$(tenferro_build_pin "$REPO")}"
    [[ "$PIN" =~ ^[0-9a-f]{40}$ ]] || { echo "ERROR: bad tenferro-rs pin '$PIN'" >&2; exit 2; }
    [[ -f src/bin/perf_issue_case/latency_exp_chain.rs ]] || { echo "ERROR: missing latency_exp_chain.rs" >&2; exit 2; }
    echo "test: pin=$PIN repo_head=$(git rev-parse HEAD) host=$(hostname) nproc_host=$(nproc)"
    while IFS=$'\t' read -r cell armkey threads cpus; do
        [[ -n "$cell" ]] || continue
        arm="$(arm_for "$armkey")"
        for n in 10 100; do
            params_for_n "$arm" "$n" | python3 -c 'import json,sys; json.load(sys.stdin)' \
                || { echo "ERROR: invalid params JSON for $cell n=$n" >&2; exit 2; }
        done
        printf 'test: cell=%s arm=%s threads=%s cpus=%s\n' "$cell" "$arm" "$threads" "$cpus"
    done < <(cells_tsv)
    echo "test: dry-run OK (nothing built, timed or submitted)"
    exit 0
fi

if [[ -z "$CELL" ]]; then
    echo "ERROR: pass --cell <cell>, --list-cells or --test" >&2
    exit 2
fi
if ! row="$(cell_row "$CELL")"; then
    echo "ERROR: unknown cell '$CELL' (known: $(cells_tsv | cut -f1 | paste -sd, -))" >&2
    exit 2
fi
IFS=$'\t' read -r CELL ARMKEY THREADS CPUS <<< "$row"
ARM="$(arm_for "$ARMKEY")"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: must run inside a Slurm job (use --test for the dry run)" >&2
    exit 2
fi
if [[ "${SLURM_JOB_PARTITION:-}" != "perf" ]]; then
    echo "ERROR: perf attribution cell must run on partition perf (got '${SLURM_JOB_PARTITION:-unknown}')" >&2
    exit 2
fi
if [[ "${BENCHMARK_ALLOW_BUSY_HOST:-0}" == "1" ]]; then
    echo "ERROR: BENCHMARK_ALLOW_BUSY_HOST=1 is forbidden" >&2
    exit 2
fi
assert_perf_allocation_time "${SLURM_JOB_PARTITION:-unknown}"

prepend_user_tool_bins
for tool in cargo rustc perf python3 taskset git; do
    command -v "$tool" >/dev/null 2>&1 || { echo "ERROR: missing tool '$tool' on PATH ($PATH)" >&2; exit 2; }
done

CPUS_ALLOWED="$(read_cpus_allowed_list)"
[[ -n "$CPUS_ALLOWED" ]] || { echo "ERROR: could not read Cpus_allowed_list" >&2; exit 2; }
mapfile -t CELL_CPUS < <(expand_cpu_list "$CPUS")

mkdir -p "$ROOT/run/logs" "$ROOT/cells" "$ROOT/target"
CELLDIR="$ROOT/cells/$CELL"
rm -rf "$CELLDIR"
mkdir -p "$CELLDIR"
export EVO2_PERF_ROOT="$ROOT"

echo "job=$SLURM_JOB_ID partition=${SLURM_JOB_PARTITION:-unknown} host=$(hostname) cell=$CELL arm=$ARM threads=$THREADS cpus=$CPUS start=$(date -u -Is)"
echo "allocation: cpus_per_task=${SLURM_CPUS_PER_TASK:-unknown} nproc=$(nproc) cpus_allowed=$CPUS_ALLOWED"
echo "repo: dir=$REPO head=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l) root=$ROOT"

verify_evo2_host | tee "$CELLDIR/host.txt"
verify_evo2_power_state | tee "$CELLDIR/power_before.txt"
wait_for_idle_allocation "$REPO" "$CPUS_ALLOWED"

PIN="${TENFERRO_REF:-$(tenferro_build_pin "$REPO")}"
[[ "$PIN" =~ ^[0-9a-f]{40}$ ]] || { echo "ERROR: bad tenferro-rs pin '$PIN'" >&2; exit 2; }
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
export RUSTC_WRAPPER=""
export CARGO_TARGET_DIR="$ROOT/target"
export RUSTFLAGS="-C force-frame-pointers=yes"
export CARGO_PROFILE_RELEASE_DEBUG=2
export CARGO_PROFILE_RELEASE_STRIP=false

echo "build: tenferro_ref=$PIN target=$CARGO_TARGET_DIR jobs=$CARGO_BUILD_JOBS rustflags=$RUSTFLAGS debug=2 start=$(date -u -Is)"
tb="$(date +%s)"
TENFERRO_UPDATE=1 TENFERRO_REF="$PIN" ./scripts/setup_extern_deps.sh
if [[ "$(git -C extern/tenferro-rs rev-parse HEAD)" != "$PIN" ]]; then
    echo "ERROR: extern/tenferro-rs HEAD does not match $PIN" >&2
    exit 2
fi
if [[ -n "$(git -C extern/tenferro-rs status --short)" ]]; then
    echo "ERROR: extern/tenferro-rs working tree is dirty" >&2
    exit 2
fi
if ! timeout 1200 cargo build --locked --offline --release --no-default-features --features native --bin perf_issue_case; then
    echo "build: locked offline build failed; resolving Cargo.lock offline for $PIN"
    if ! timeout 1200 cargo build --offline --release --no-default-features --features native --bin perf_issue_case; then
        echo "build: offline build failed; trying online build"
        timeout 1200 cargo build --release --no-default-features --features native --bin perf_issue_case
    fi
fi
BIN="$CARGO_TARGET_DIR/release/perf_issue_case"
[[ -x "$BIN" ]] || { echo "ERROR: missing binary $BIN" >&2; exit 1; }
echo "build: done wall=$(( $(date +%s) - tb ))s"
git diff > "$ROOT/repo.diff" || true
cp Cargo.lock "$ROOT/Cargo.lock.after"
git -C extern/tenferro-rs rev-parse HEAD > "$ROOT/tenferro-rs.head"

cat > "$CELLDIR/meta.txt" <<EOF
cell=$CELL
arm=$ARM
threads=$THREADS
cpus=$CPUS
tenferro_ref=$PIN
benchmark_repo_head=$(git rev-parse HEAD)
benchmark_repo_dirty=$(git status --porcelain | wc -l)
job_id=$SLURM_JOB_ID
partition=$SLURM_JOB_PARTITION
host=$(hostname)
nproc=$(nproc)
cpus_allowed=$CPUS_ALLOWED
rustc=$(rustc --version)
cargo=$(cargo --version)
perf=$(perf --version)
rustflags=$RUSTFLAGS
cargo_profile_release_debug=$CARGO_PROFILE_RELEASE_DEBUG
counting_allocator=global(CountingAllocator,System; counting off during timing)
started=$(date -u -Is)
EOF

MHZ="$CELLDIR/mhz_samples.tsv"
printf 'timestamp\tphase\tcpu\tkhz\n' > "$MHZ"
sample_mhz() {   # <phase>
    local phase="$1" cpu val ts
    ts="$(date -u +%s.%N)"
    for cpu in "${CELL_CPUS[@]}"; do
        val="$(tr -d '[:space:]' < "$EVO2_SYSFS_CPU/cpu$cpu/cpufreq/scaling_cur_freq" 2>/dev/null || echo NA)"
        printf '%s\t%s\t%s\t%s\n' "$ts" "$phase" "$cpu" "$val" >> "$MHZ"
    done
}
STOP_SAMPLER="$CELLDIR/.stop_sampler"
SAMPLER_PID=""
cleanup_sampler() {
    if [[ -n "$SAMPLER_PID" ]]; then
        touch "$STOP_SAMPLER" 2>/dev/null || true
        wait "$SAMPLER_PID" 2>/dev/null || true
        SAMPLER_PID=""
    fi
}
trap cleanup_sampler EXIT

sample_mhz before
for round in 0 1 2; do
    if (( round % 2 == 0 )); then ns="10 100"; else ns="100 10"; fi
    for n in $ns; do
        out="$CELLDIR/measure_n${n}_r${round}.json"
        echo "measure: cell=$CELL arm=$ARM threads=$THREADS n=$n round=$round start=$(date -u -Is)"
        taskset -c "$CPUS" env \
            OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" \
            OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
            RAYON_NUM_THREADS="$THREADS" TORCH_NUM_THREADS="$THREADS" \
            MKL_DYNAMIC=FALSE \
            "$BIN" --case "${ARM}_t${THREADS}_n${n}" \
            --params "$(params_for_n "$ARM" "$n")" \
            --threads "$THREADS" --warmups 5 --samples 9 --target-ns 10000000 \
            > "$out"
        sample_mhz "measure_n${n}_r${round}"
    done
done

PERF_PARAMS="$(params_for_n "$ARM" 100)"
echo "perf_record: cell=$CELL arm=$ARM threads=$THREADS cpus=$CPUS start=$(date -u -Is)"
rm -f "$STOP_SAMPLER"
(
    while [[ ! -f "$STOP_SAMPLER" ]]; do
        sample_mhz perf
        sleep 0.2
    done
) &
SAMPLER_PID=$!
taskset -c "$CPUS" perf record -F 499 -g --call-graph dwarf \
    -o "$CELLDIR/perf.data" -- \
    env OMP_NUM_THREADS="$THREADS" OMP_THREAD_LIMIT="$THREADS" \
        OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" \
        RAYON_NUM_THREADS="$THREADS" TORCH_NUM_THREADS="$THREADS" \
        MKL_DYNAMIC=FALSE \
    "$BIN" --case "${ARM}_t${THREADS}_perf" \
    --params "$PERF_PARAMS" \
    --threads "$THREADS" --warmups 2 --samples 5 --target-ns 3000000000 \
    > "$CELLDIR/perf_run.json" 2> "$CELLDIR/perf_record.stderr"
cleanup_sampler
rm -f "$STOP_SAMPLER"
sample_mhz perf_after

perf report --stdio -i "$CELLDIR/perf.data" -g none --no-children --sort symbol --show-nr-samples --percent-limit 0.01 \
    > "$CELLDIR/perf_symbols.txt" 2> "$CELLDIR/perf_symbols.err"
perf report --stdio -i "$CELLDIR/perf.data" -g none --no-children --full-source-path --sort srcline --show-nr-samples --percent-limit 0.01 \
    > "$CELLDIR/perf_srcline.txt" 2> "$CELLDIR/perf_srcline.err"
perf report --stdio -i "$CELLDIR/perf.data" -g none --no-children --full-source-path --sort symbol,srcline --show-nr-samples --percent-limit 0.01 \
    > "$CELLDIR/perf_symbol_srcline.txt" 2> "$CELLDIR/perf_symbol_srcline.err"
perf report --stdio -i "$CELLDIR/perf.data" -g none --no-children --sort pid --show-nr-samples --percent-limit 0 \
    > "$CELLDIR/perf_pid.txt" 2> "$CELLDIR/perf_pid.err"
awk '/^[[:space:]]*100\.00%/ { print $2; exit }' "$CELLDIR/perf_pid.txt" > "$CELLDIR/perf_samples.txt"

verify_evo2_power_state | tee "$CELLDIR/power_after.txt"

python3 - "$MHZ" "$EVO2_SYSFS_CPU/cpu${CELL_CPUS[0]}/cpufreq/scaling_min_freq" "$CELLDIR/mhz_summary.json" <<'PY'
import json, statistics, sys
path, min_path, out = sys.argv[1:4]
threshold_khz = 2850000
try:
    scaling_min = int(open(min_path).read().strip())
except OSError:
    scaling_min = None
rows = []
with open(path) as fh:
    next(fh, None)
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) != 4:
            continue
        ts, phase, cpu, val = parts
        try:
            rows.append({"timestamp": float(ts), "phase": phase, "cpu": int(cpu), "khz": int(val)})
        except ValueError:
            continue
all_vals = [r["khz"] for r in rows]
active = [r["khz"] for r in rows if scaling_min is None or r["khz"] != scaling_min]
excluded = len(all_vals) - len(active)
def stats(vals):
    if not vals:
        return None
    return {"samples": len(vals), "min": min(vals), "median": statistics.median(vals), "max": max(vals)}
status = "inconclusive" if not active else ("pass" if min(active) >= threshold_khz else "fail")
summary = {
    "scaling_min_khz": scaling_min,
    "threshold_khz": threshold_khz,
    "rule": "exact scaling_min_freq readings are idle inspection readings and are excluded; active samples are judged against threshold_khz (kept for the record)",
    "samples_total": len(all_vals),
    "excluded_idle_readings": excluded,
    "all_khz": stats(all_vals),
    "active_khz": stats(active),
    "status": status,
}
with open(out, "w") as fh:
    json.dump(summary, fh, indent=2)
    fh.write("\n")
print("mhz: scaling_min=%s threshold=%s total=%d excluded_idle=%d active=%s status=%s" % (
    scaling_min, threshold_khz, len(all_vals), excluded, stats(active), status))
PY

end="$(date -u -Is)"
echo "ended=$end" >> "$CELLDIR/meta.txt"
if [[ ! -f "$ROOT/manifest.tsv" ]]; then
    {
        printf 'benchmark_repo_head\t%s\n' "$(git rev-parse HEAD)"
        printf 'tenferro_ref\t%s\n' "$PIN"
    } > "$ROOT/manifest.tsv"
fi
printf 'cell\t%s\tjob\t%s\tarm\t%s\tthreads\t%s\tstate\tDONE\n' "$CELL" "$SLURM_JOB_ID" "$ARM" "$THREADS" >> "$ROOT/manifest.tsv"
printf 'done: job=%s cell=%s arm=%s threads=%s end=%s dir=%s\n' "$SLURM_JOB_ID" "$CELL" "$ARM" "$THREADS" "$end" "$CELLDIR"
