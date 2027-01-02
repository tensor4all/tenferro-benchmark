#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH --mem=29000M
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

CELL=${1:?cell name required}
WTHREADS=${2:-}
W="$PWD"
REH=${TT157_REHEARSE:-0}
export PATH="$HOME/.cargo/bin:$PATH"
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS RAYON_NUM_THREADS MKL_NUM_THREADS \
    MKL_DOMAIN_NUM_THREADS MKL_INTERFACE_LAYER MKL_THREADING_LAYER MKL_DYNAMIC \
    BLIS_NUM_THREADS FLA_NUM_THREADS

mkdir -p cells logs
OUT="cells/$CELL.tsv"
LOG="logs/cell-$CELL.log"
: > "$OUT"

if [[ "$REH" == "1" ]]; then
    W_FULL=4; W_SPLIT=8; W_WIDE=8; LAUNCH_QR=2; ROUNDS=1
    QRFIRST_TRIALS=2; OPEN_SAMPLES=5; OPEN_WARMUP=2
else
    W_FULL=8; W_SPLIT=16; W_WIDE=16; LAUNCH_QR=50; ROUNDS=5
    QRFIRST_TRIALS=50; OPEN_SAMPLES=401; OPEN_WARMUP=20
fi

echo "=== p460.4 cell=$CELL job=${SLURM_JOB_ID:-manual} rehearse=$REH host=$(hostname) nproc=$(nproc) rounds=$ROUNDS start=$(date -Is) ===" | tee -a "$LOG"
taskset -pc $$ 2>&1 | tee -a "$LOG" || true

if [[ "$REH" != "1" ]]; then
    python3 scripts/power.py "cell-$CELL-before" | tee -a "$LOG"
fi

idle_gate() {
    local label=$1 attempt
    if [[ "$REH" == "1" ]]; then
        return 0
    fi
    for attempt in 1 2 3; do
        if python3 scripts/idle.py 3 0.05 > "logs/idle-$CELL-$label-$attempt.log" 2>&1; then
            cat "logs/idle-$CELL-$label-$attempt.log" >> "$LOG"
            return 0
        fi
        echo "idle gate failed label=$label attempt=$attempt/3" | tee -a "$LOG"
        cat "logs/idle-$CELL-$label-$attempt.log" >> "$LOG"
    done
    echo "ERROR: idle gate failed for label=$label" | tee -a "$LOG"
    return 1
}

run_arm_once() {
    local arm=$1 tag=$2
    shift 2
    local bin="bin/probe-$arm"
    local sha
    sha=$(sha256sum "$bin" | awk '{print $1}')
    echo "--- arm=$arm tag=$tag sha256=$sha cmd=$* start=$(date -Is) ---" | tee -a "$LOG"
    "$bin" --arm "$arm" --cell "$CELL" --sha "$sha" --tag "$tag" "$@" >> "$OUT"
    python3 scripts/fsync.py "$OUT"
    echo "--- arm=$arm tag=$tag done end=$(date -Is) ---" | tee -a "$LOG"
}

# ABBA: ROUNDS rounds of A B B A (A = base 858b2908, B = head 8d024f6d).
run_case() {
    local label=$1
    shift
    local r
    for r in $(seq 1 "$ROUNDS"); do
        idle_gate "$label-r$r"
        run_arm_once a "r${r}s1a" "$@"
        run_arm_once b "r${r}s2b" "$@"
        run_arm_once b "r${r}s3b" "$@"
        run_arm_once a "r${r}s4a" "$@"
    done
}

case "$CELL" in
    qr)
        for gap in 0 1 5 20; do
            run_case "qr-w${W_FULL}-gap${gap}" qr "$W_FULL" "$gap" "$LAUNCH_QR" full
            run_case "qr-w${W_SPLIT}-gap${gap}" qr "$W_SPLIT" "$gap" "$LAUNCH_QR" full
        done
        run_case "qrfirst-w${W_FULL}-gap20" qrfirst "$W_FULL" 20 "$QRFIRST_TRIALS"
        ;;
    gemm)
        for threads in 2 4 8; do
            for n in 64 128 256 512 1024 2048; do
                if [[ "$REH" == "1" ]]; then
                    launches=1
                else
                    case "$n" in
                        64|128) launches=201 ;;
                        256|512) launches=61 ;;
                        1024) launches=21 ;;
                        *) launches=9 ;;
                    esac
                fi
                run_case "gemm-t${threads}-n${n}" gemm "$threads" "$n" 0 "$launches"
            done
        done
        ;;
    narrow)
        for narrow in 2 4 8; do
            run_case "narrow-w${W_WIDE}-n${narrow}" narrow "$W_WIDE" "$narrow"
        done
        ;;
    dot)
        for threads in 1 2 4; do
            run_case "dot-t${threads}" dot "$threads"
        done
        ;;
    wakeup)
        wt=${WTHREADS:-$W_WIDE}
        for gap in 20 200; do
            run_case "open-t${wt}-gap${gap}" open "$wt" "$gap" "$OPEN_SAMPLES" "$OPEN_WARMUP"
        done
        ;;
    *)
        echo "ERROR: unknown cell $CELL" >&2
        exit 2
        ;;
esac

if [[ "$REH" != "1" ]]; then
    python3 scripts/power.py "cell-$CELL-after" | tee -a "$LOG"
fi
echo "=== p460.4 cell=$CELL done end=$(date -Is) ===" | tee -a "$LOG"
