#!/usr/bin/env bash
#SBATCH --job-name=p422-3517-timed
#SBATCH --partition=cpu
#SBATCH --nodelist=keyaki
# Note: partition cpu has MaxCPUsPerNode=60 (4 of 64 cores reserved by Slurm), so --exclusive is
# rejected with "allocation failure: Requested node configuration is not available".
# Requesting all 60 allowed CPUs and 240G/250G RAM reserves keyaki cleanly without sharing.
#SBATCH --cpus-per-task=60
#SBATCH --mem=240G
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

set -euo pipefail

export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
WORK_DIR="$HOME/work/p422.1-3517-keyaki"
export CARGO_TARGET_DIR="$WORK_DIR/target"
export CARGO_BUILD_JOBS=4
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export MALLOC_ARENA_MAX=4

mkdir -p "$WORK_DIR/results" "$WORK_DIR/locks" "$WORK_DIR/bin"

# Record host facts (no host settings modified).
HOST_FILE="$WORK_DIR/results/host_facts_timed_${SLURM_JOB_ID}.txt"
{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "slurm_job_id=${SLURM_JOB_ID}"
    echo "slurm_reservation_note=partition cpu sets MaxCPUsPerNode=60 on 64-core keyaki; sbatch --exclusive is rejected (allocation failure: Requested node configuration is not available), so -c 60 --mem=240G is used."
    echo "hostname=$(hostname)"
    echo "kernel=$(uname -a)"
    echo "rustc=$(rustc --version)"
    echo "cargo=$(cargo --version)"
    echo "kache=$(which kache || echo none)"
    echo "boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo unknown)"
    echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
    echo "thp_enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo unknown)"
    echo "thp_defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag 2>/dev/null || echo unknown)"
    echo "cpus_allowed_list=$(grep Cpus_allowed_list /proc/self/status | awk '{print $2}')"
    echo "mems_allowed_list=$(grep Mems_allowed_list /proc/self/status | awk '{print $2}')"
    echo "tenferro_rs_main_sha=$(git -C "$WORK_DIR/tenferro-rs-main" rev-parse HEAD)"
    echo "--- lscpu ---"
    LC_ALL=C lscpu
    echo "--- free -h ---"
    free -h
} > "$HOST_FILE"

rebuild_arm() {
    local arm_name="$1"
    local toml_src="$WORK_DIR/scripts/Cargo.${arm_name}.toml"
    local lock_src="$WORK_DIR/locks/Cargo.${arm_name}.lock"
    local crate_dir="$WORK_DIR/build_${arm_name}"
    mkdir -p "$crate_dir/src"
    cp "$toml_src" "$crate_dir/Cargo.toml"
    if [[ -f "$lock_src" ]]; then
        cp "$lock_src" "$crate_dir/Cargo.lock"
    fi
    cp "$WORK_DIR/scripts/probe_3517/src/main.rs" "$crate_dir/src/main.rs"
    echo "=== Incremental rebuild $arm_name at $(date -u +%H:%M:%SZ) ==="
    local t0 t1
    t0=$(date +%s)
    cargo build --release --locked --manifest-path "$crate_dir/Cargo.toml"
    t1=$(date +%s)
    echo "=== Built $arm_name in $((t1 - t0))s ==="
    cp "$crate_dir/Cargo.lock" "$WORK_DIR/locks/Cargo.${arm_name}.lock"
    cp "$CARGO_TARGET_DIR/release/probe_3517" "$WORK_DIR/bin/probe_3517_${arm_name}"
    sha256sum "$WORK_DIR/bin/probe_3517_${arm_name}" | awk -v name="$arm_name" '{print name "\t" $1}' >> "$WORK_DIR/results/timed_binaries_sha256.tsv"
}

: > "$WORK_DIR/results/timed_binaries_sha256.tsv"
rebuild_arm "v0191-tt076"
rebuild_arm "v0191-tt075"
rebuild_arm "main"

ROWS="$WORK_DIR/results/timed_rows.tsv"
VER="$WORK_DIR/results/timed_verify.tsv"
rm -f "$ROWS" "$VER"

echo "=== [1/7] v0191-tt076 main shape 500x2000x250000 (t=4,8,16,32,60 x 5 rep + t=1 x 3 rep) at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode sweep \
    --shapes 500x2000x250000 --threads 4,8,16,32,60 --arms a,b,c,d,e,f \
    --repeats 5 --verify-threads 4,60 \
    --out "$ROWS" --verify-out "$VER"

"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode sweep \
    --shapes 500x2000x250000 --threads 1 --arms a,b,c,d,e,f \
    --repeats 3 --verify-threads "" \
    --out "$ROWS" --verify-out "$VER"

echo "=== [2/7] v0191-tt076 control shapes (62500, 10741 short-final-panel, 4096 narrow, 2000^3 square) at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode sweep \
    --shapes 500x2000x62500 --threads 1 --arms a,b,c,d,e,f \
    --repeats 3 --verify-threads "" \
    --out "$ROWS" --verify-out "$VER"

"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode sweep \
    --shapes 500x2000x62500 --threads 4,8,16,32,60 --arms a,b,c,d,e,f \
    --repeats 5 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode sweep \
    --shapes 500x2000x10741,500x2000x4096,2000x2000x2000 --threads 1,4,8,16,32,60 --arms a,b,c,d,e,f \
    --repeats 5 --verify-threads 1,60 \
    --out "$ROWS" --verify-out "$VER"

echo "=== [3/7] v0191-tt076 first-touch control (b_touch=1t vs all) on 500x2000x250000 at t=60 at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode first_touch \
    --shapes 500x2000x250000 --threads 60 --arms b,c,e,f \
    --repeats 5 --verify-threads "" \
    --out "$ROWS" --verify-out "$VER"

echo "=== [4/7] v0191-tt076 BufferPool cap control (default 100 MiB vs 2 GiB) on 500x2000x250000 at t=60 at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode pool_cap_default \
    --shapes 500x2000x250000 --threads 60 --arms g,b,c \
    --repeats 5 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

TENFERRO_BUFFER_POOL_MAX_RETAINED_BYTES=2147483648 \
"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode pool_cap_2g \
    --shapes 500x2000x250000 --threads 60 --arms g,b,c \
    --repeats 5 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

echo "=== [5/7] v0191-tt076 strip-claim causal threshold check (k=64 vs k=65 on 500xKx250000 at t=60) at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode strip_claim \
    --shapes 500x64x250000,500x65x250000 --threads 60 --arms a,b,c,e,f \
    --repeats 3 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

echo "=== [6/7] v0191-tt075 (threadteam 0.7.5 control) at t=16,32,60 at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_v0191-tt075" \
    --version v0191-tt075 --mode sweep \
    --shapes 500x2000x250000 --threads 16,32,60 --arms a,b,c,e,f \
    --repeats 5 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

"$WORK_DIR/bin/probe_3517_v0191-tt075" \
    --version v0191-tt075 --mode sweep \
    --shapes 500x2000x4096,2000x2000x2000 --threads 16,32,60 --arms a,b,c \
    --repeats 5 --verify-threads "" \
    --out "$ROWS" --verify-out "$VER"

echo "=== [7/7] tenferro-rs main (colmat 0.37.2, threadteam 0.7.6) at $(date -u +%H:%M:%SZ) ==="
"$WORK_DIR/bin/probe_3517_main" \
    --version main --mode sweep \
    --shapes 500x2000x250000 --threads 4,16,32,60 --arms a,b,c,d,e,f \
    --repeats 5 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

"$WORK_DIR/bin/probe_3517_main" \
    --version main --mode sweep \
    --shapes 500x2000x62500,500x2000x10741,500x2000x4096,2000x2000x2000 --threads 60 --arms a,b,c,d,e,f \
    --repeats 5 --verify-threads 60 \
    --out "$ROWS" --verify-out "$VER"

echo "=== Timed run complete at $(date -u +%H:%M:%SZ) ==="
