#!/usr/bin/env bash
# One cell of the dlinalg-rs eigensolver measurement (issue #14) on evo2.
# usage: job.sbatch [--dry-run] --cell NAME --n N --tile T --band B
#                   --grid RxC --threads T --repeats R --warmup W
#                   --stages s1,s2,... [--chunk C] [--distributed D]
#                   [--verify] [--skip-build]
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:30:00
set -euo pipefail

D="${DLINALG_CAMPAIGN_DIR:-$HOME/work/p296.1-dlinalg-eigensolver}"
REPO="${DLINALG_REPO_DIR:-$D/repo}"
DIR="data/perf/2026-12-26-dlinalg-eigensolver-evo2"
DLINALG_REV=73fc10b7f65937b48c4ef5fe9064e161f65ab0ba

DRY=0
SKIP_BUILD=0
VERIFY=0
CELL=""
N=""
TILE=""
BAND=""
GRID=""
THREADS=""
REPEATS=""
WARMUP=""
STAGES=""
CHUNK=""
DISTRIBUTED=""

while (( $# > 0 )); do
    case "$1" in
        --dry-run) DRY=1; shift ;;
        --skip-build) SKIP_BUILD=1; shift ;;
        --verify) VERIFY=1; shift ;;
        --cell) CELL=$2; shift 2 ;;
        --n) N=$2; shift 2 ;;
        --tile) TILE=$2; shift 2 ;;
        --band) BAND=$2; shift 2 ;;
        --grid) GRID=$2; shift 2 ;;
        --threads) THREADS=$2; shift 2 ;;
        --repeats) REPEATS=$2; shift 2 ;;
        --warmup) WARMUP=$2; shift 2 ;;
        --stages) STAGES=$2; shift 2 ;;
        --chunk) CHUNK=$2; shift 2 ;;
        --distributed) DISTRIBUTED=$2; shift 2 ;;
        -h|--help)
            sed -n '1,12p' "$0"
            exit 0
            ;;
        *) echo "ERROR: unknown argument $1" >&2; exit 2 ;;
    esac
done

for var in CELL N TILE BAND GRID THREADS REPEATS WARMUP STAGES; do
    [[ -n "${!var}" ]] || { echo "ERROR: missing --${var,,}" >&2; exit 2; }
done
[[ "$GRID" =~ ^([0-9]+)x([0-9]+)$ ]] || { echo "ERROR: --grid must be RxC" >&2; exit 2; }
GRID_ROWS=${BASH_REMATCH[1]}
GRID_COLS=${BASH_REMATCH[2]}
RANKS=$((GRID_ROWS * GRID_COLS))
TOTAL_CORES=$((RANKS * THREADS))
[[ "$N" =~ ^[0-9]+$ && "$TILE" =~ ^[0-9]+$ && "$BAND" =~ ^[0-9]+$ ]] || {
    echo "ERROR: n/tile/band must be integers" >&2; exit 2;
}
[[ "$THREADS" =~ ^[0-9]+$ && "$REPEATS" =~ ^[0-9]+$ && "$WARMUP" =~ ^[0-9]+$ ]] || {
    echo "ERROR: threads/repeats/warmup must be integers" >&2; exit 2;
}
(( TILE > 0 && BAND > 0 && TILE % BAND == 0 )) || {
    echo "ERROR: band must divide tile (tile=$TILE band=$BAND)" >&2; exit 2;
}
(( RANKS <= 16 && TOTAL_CORES <= 16 && THREADS >= 1 )) || {
    echo "ERROR: ranks=$RANKS threads=$THREADS exceeds 16 CPUs" >&2; exit 2;
}
if [[ -n "$CHUNK" ]]; then
    [[ "$CHUNK" =~ ^[0-9]+$ ]] && (( CHUNK >= BAND )) || {
        echo "ERROR: chunk must be an integer >= band" >&2; exit 2;
    }
fi
if [[ -n "$DISTRIBUTED" ]]; then
    [[ "$DISTRIBUTED" =~ ^[0-9]+$ ]] || { echo "ERROR: distributed must be integer" >&2; exit 2; }
fi
[[ -f "$REPO/probes/dlinalg-eigensolver/Cargo.toml" ]] || {
    echo "ERROR: probe checkout missing at $REPO" >&2; exit 2;
}
grep -q "rev = \"$DLINALG_REV\"" "$REPO/probes/dlinalg-eigensolver/Cargo.toml" || {
    echo "ERROR: probe Cargo.toml does not pin dlinalg rev $DLINALG_REV" >&2; exit 2;
}

export PATH="$HOME/.cargo/bin:$PATH" RUSTC_WRAPPER="" CARGO_BUILD_JOBS=16
export BINDGEN_EXTRA_CLANG_ARGS="-I$(gcc -print-file-name=include)"
export LIBCLANG_PATH=/usr/lib/llvm-18/lib
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

# Reuse the evo2 host, power-state and idle gates from the benchmark harness.
# shellcheck source=/dev/null
EVO2_SBATCH_SOURCE_ONLY=1 source "$REPO/scripts/evo2/run.sbatch"
source "$REPO/scripts/benchmark_host_idle.sh"
prepend_user_tool_bins

verify_evo2_host
verify_evo2_power_state

if (( DRY )); then
    echo "dry-run ok: cell=$CELL n=$N tile=$TILE band=$BAND grid=${GRID_ROWS}x${GRID_COLS} ranks=$RANKS threads=$THREADS total_cores=$TOTAL_CORES repeats=$REPEATS warmup=$WARMUP stages=$STAGES chunk=${CHUNK:-default} distributed=${DISTRIBUTED:-default} verify=$VERIFY"
    exit 0
fi

: "${SLURM_JOB_ID:?must run inside a Slurm job}"
cd "$REPO"

if (( ! SKIP_BUILD )); then
    echo "build: start=$(date -u -Is) repo_head=$(git rev-parse HEAD) dirty=$(git status --porcelain | wc -l)"
    timeout 1200 cargo build --release --locked \
        --manifest-path "$REPO/probes/dlinalg-eigensolver/Cargo.toml" \
        --target-dir "$D/target"
    echo "build: done=$(date -u -Is)"
fi
BIN="$D/target/release/dlinalg-eigensolver-probe"
[[ -x "$BIN" ]] || { echo "ERROR: probe binary missing: $BIN" >&2; exit 2; }
if ldd "$BIN" | grep -q 'not found'; then
    ldd "$BIN" >&2
    echo "ERROR: probe link preflight failed" >&2
    exit 2
fi

OUT="$D/results/${CELL}-${SLURM_JOB_ID}"
mkdir -p "$OUT"

# First TOTAL_CORES CPUs of this job's allocation are measured; the rest (if
# any) host the observer shell and mpirun.
ALLOC_CPUS=$(awk -F: '/^Cpus_allowed_list:/ {gsub(/^[ \t]+|[ \t]+$/, "", $2); print $2}' /proc/self/status)
mapfile -t CPU_SPLIT < <(python3 - "$ALLOC_CPUS" "$TOTAL_CORES" <<'PY'
import sys
def expand(s):
    out=[]
    for part in s.split(','):
        part=part.strip()
        if not part: continue
        if '-' in part:
            a,b=part.split('-',1); out.extend(range(int(a), int(b)+1))
        else: out.append(int(part))
    return out
def compress(xs):
    xs=sorted(xs); parts=[]; i=0
    while i<len(xs):
        a=xs[i]; b=a
        while i+1<len(xs) and xs[i+1]==b+1:
            i+=1; b=xs[i]
        parts.append(str(a) if a==b else f"{a}-{b}")
        i+=1
    return ','.join(parts)
cpus=expand(sys.argv[1]); k=int(sys.argv[2])
if len(cpus)<k:
    sys.exit(f"allocation has {len(cpus)} CPUs, need {k}")
measured=cpus[:k]; observer=cpus[k:]
print(compress(measured))
print(compress(observer) if observer else "shared")
PY
)
MEASURED_CPUS="${CPU_SPLIT[0]}"
OBSERVER_CPUS="${CPU_SPLIT[1]}"

if [[ "$OBSERVER_CPUS" != "shared" && -n "$OBSERVER_CPUS" ]]; then
    taskset -pc "$OBSERVER_CPUS" $$ >/dev/null
fi

# Idle gate on the measured CPUs (same protocol as the evo2 harness).
for attempt in 1 2 3; do
    if BENCHMARK_MEASURED_CPUS="$MEASURED_CPUS" \
        BENCHMARK_IDLE_WINDOW_SECONDS=3 \
        BENCHMARK_IDLE_MAX_BUSY=0.05 \
        BENCHMARK_PROC_STAT=/proc/stat \
        assert_benchmark_host_idle; then
        break
    fi
    if (( attempt == 3 )); then
        echo "ERROR: idle gate refused measured CPUs $MEASURED_CPUS" >&2
        exit 75
    fi
    sleep 10
done

REVISION_PROBE=$(git rev-parse HEAD)
RUSTC_VERSION=$(rustc -vV | tr '\n' ';')
CARGO_VERSION=$(cargo --version)
START_TIME=$(date -u -Is)
START_EPOCH=$(date +%s)

{
    echo "cell=$CELL"
    echo "job_id=$SLURM_JOB_ID"
    echo "partition=${SLURM_JOB_PARTITION:-unknown}"
    echo "host=$(hostname)"
    echo "hostname_short=$(hostname -s)"
    echo "nproc=$(nproc)"
    echo "nproc_all=$(nproc --all)"
    echo "alloc_cpus=$ALLOC_CPUS"
    echo "measured_cpus=$MEASURED_CPUS"
    echo "observer_cpus=$OBSERVER_CPUS"
    echo "revision_dlinalg=$DLINALG_REV"
    echo "revision_probe=$REVISION_PROBE"
    echo "repo_dirty=$(git status --porcelain | wc -l)"
    echo "n=$N"
    echo "tile=$TILE"
    echo "band=$BAND"
    echo "chunk=${CHUNK:-default}"
    echo "distributed=${DISTRIBUTED:-default}"
    echo "grid=${GRID_ROWS}x${GRID_COLS}"
    echo "ranks=$RANKS"
    echo "threads=$THREADS"
    echo "total_cores=$TOTAL_CORES"
    echo "repeats=$REPEATS"
    echo "warmup=$WARMUP"
    echo "stages=$STAGES"
    echo "verify=$VERIFY"
    echo "rustc=$RUSTC_VERSION"
    echo "cargo=$CARGO_VERSION"
    echo "binary_sha256=$(sha256sum "$BIN" | awk '{print $1}')"
    echo "start=$START_TIME"
} >"$OUT/meta.txt"

SAMPLER=""
on_exit() {
    local rc=$?
    [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null || true
    {
        echo "end=$(date -u -Is)"
        echo "wall_s=$(( $(date +%s) - START_EPOCH ))"
        echo "rc=$rc"
        echo "probe_rows=$(wc -l < "$OUT/rows.tsv" 2>/dev/null || echo 0)"
    } >>"$OUT/meta.txt"
    echo "job=$SLURM_JOB_ID cell=$CELL rc=$rc wall_s=$(( $(date +%s) - START_EPOCH ))" >>"$D/events.log"
}
trap on_exit EXIT

# Background frequency sampler for the cell-level record (the probe also
# samples; this covers the whole job including setup).
python3 - "$MEASURED_CPUS" "$OUT/mhz_samples.tsv" <<'PY' &
import sys, time
def expand(s):
    out=[]
    for part in s.split(','):
        part=part.strip()
        if not part: continue
        if '-' in part:
            a,b=part.split('-',1); out.extend(range(int(a), int(b)+1))
        else: out.append(int(part))
    return out
cpus=expand(sys.argv[1]); out=sys.argv[2]
end=time.time()+3600
with open(out,'w') as fh:
    fh.write("epoch_ms\tmhz_min\tmhz_median\tmhz_max\n")
    while time.time()<end:
        vals=[]
        for c in cpus:
            try:
                vals.append(int(open(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read().strip()))
            except Exception:
                pass
        if vals:
            vals.sort()
            med=vals[len(vals)//2] if len(vals)%2 else (vals[len(vals)//2-1]+vals[len(vals)//2])/2
            fh.write(f"{int(time.time()*1000)}\t{vals[0]/1000:.1f}\t{med/1000:.1f}\t{vals[-1]/1000:.1f}\n")
            fh.flush()
        time.sleep(0.2)
PY
SAMPLER=$!

EXTRA=()
[[ -n "$CHUNK" ]] && EXTRA+=(--chunk "$CHUNK")
[[ -n "$DISTRIBUTED" ]] && EXTRA+=(--distributed "$DISTRIBUTED")
[[ "$VERIFY" == "1" ]] && EXTRA+=(--verify)

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
# The probe pins each rank itself with taskset; --oversubscribe only
# bypasses OpenMPI's slot check (the allocation allows 16 CPUs, while
# nproc inside the job reports 12).
mpirun -n "$RANKS" --oversubscribe --bind-to none \
    "$BIN" \
    --cell "$CELL" \
    --revision-dlinalg "$DLINALG_REV" \
    --revision-probe "$REVISION_PROBE" \
    --host "$(hostname)" \
    --nproc-all "$(nproc --all)" \
    --measured-cpus "$MEASURED_CPUS" \
    --threads "$THREADS" \
    --grid-rows "$GRID_ROWS" \
    --grid-cols "$GRID_COLS" \
    --n "$N" \
    --tile "$TILE" \
    --band "$BAND" \
    --repeats "$REPEATS" \
    --warmup "$WARMUP" \
    --stages "$STAGES" \
    "${EXTRA[@]}" \
    --out "$OUT/rows.tsv" 2>"$OUT/probe.stderr"

kill "$SAMPLER" 2>/dev/null || true
wait "$SAMPLER" 2>/dev/null || true
SAMPLER=""

verify_evo2_power_state
[[ -s "$OUT/rows.tsv" ]] || { echo "ERROR: probe produced no rows" >&2; exit 1; }
# Check header + at least one row.
[[ "$(wc -l < "$OUT/rows.tsv")" -ge 2 ]] || { echo "ERROR: probe rows missing" >&2; exit 1; }
