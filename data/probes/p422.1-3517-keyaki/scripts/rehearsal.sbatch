#!/usr/bin/env bash
#SBATCH --job-name=p422-3517-reh
#SBATCH --partition=cpu
#SBATCH --nodelist=keyaki
# Note: partition cpu has MaxCPUsPerNode=60 (4 cores reserved by Slurm), so --exclusive is rejected.
# Requesting all 60 allowed CPUs and 240G/250G RAM reserves the node cleanly.
#SBATCH --cpus-per-task=60
#SBATCH --mem=240G
#SBATCH --time=00:15:00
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
HOST_FILE="$WORK_DIR/results/host_facts_rehearsal_${SLURM_JOB_ID}.txt"
{
    echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "slurm_job_id=${SLURM_JOB_ID}"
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

build_arm() {
    local arm_name="$1"
    local toml_src="$WORK_DIR/scripts/Cargo.${arm_name}.toml"
    local crate_dir="$WORK_DIR/build_${arm_name}"
    rm -rf "$crate_dir"
    mkdir -p "$crate_dir/src"
    cp "$toml_src" "$crate_dir/Cargo.toml"
    cp "$WORK_DIR/scripts/probe_3517/src/main.rs" "$crate_dir/src/main.rs"
    echo "=== Building $arm_name (CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS) at $(date -u +%H:%M:%SZ) ==="
    local t0
    t0=$(date +%s)
    cargo build --release --manifest-path "$crate_dir/Cargo.toml"
    local t1
    t1=$(date +%s)
    echo "=== Built $arm_name in $((t1 - t0))s ==="
    cp "$crate_dir/Cargo.lock" "$WORK_DIR/locks/Cargo.${arm_name}.lock"
    cp "$CARGO_TARGET_DIR/release/probe_3517" "$WORK_DIR/bin/probe_3517_${arm_name}"
    sha256sum "$WORK_DIR/bin/probe_3517_${arm_name}" | awk -v name="$arm_name" '{print name "\t" $1}' >> "$WORK_DIR/results/binaries_sha256.tsv"
}

: > "$WORK_DIR/results/binaries_sha256.tsv"
build_arm "v0191-tt076"
build_arm "v0191-tt075"
build_arm "main"

echo "=== Running small rehearsal (64x128x1024) through all 3 binaries at $(date -u +%H:%M:%SZ) ==="
REH_OUT="$WORK_DIR/results/rehearsal_rows.tsv"
REH_VER="$WORK_DIR/results/rehearsal_verify.tsv"
rm -f "$REH_OUT" "$REH_VER"

"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode rehearsal \
    --shapes 64x128x1024 --threads 1,8,16,32,60,64 --arms a,b,c,d \
    --repeats 2 --verify-threads 1,8,16,32,60,64 \
    --out "$REH_OUT" --verify-out "$REH_VER"

"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode first_touch \
    --shapes 64x128x1024 --threads 60 --arms b,c \
    --repeats 2 \
    --out "$REH_OUT" --verify-out "$REH_VER"

"$WORK_DIR/bin/probe_3517_v0191-tt075" \
    --version v0191-tt075 --mode rehearsal \
    --shapes 64x128x1024 --threads 1,8,16,32,60,64 --arms a,c \
    --repeats 2 --verify-threads 1,60 \
    --out "$REH_OUT" --verify-out "$REH_VER"

"$WORK_DIR/bin/probe_3517_main" \
    --version main --mode rehearsal \
    --shapes 64x128x1024 --threads 1,8,16,32,60,64 --arms a,b,c,d \
    --repeats 2 --verify-threads 1,60 \
    --out "$REH_OUT" --verify-out "$REH_VER"

echo "=== Running single-call timing probe on 500x2000x250000 (60t, 64t & 1t) at $(date -u +%H:%M:%SZ) ==="
PROBE_OUT="$WORK_DIR/results/probe_once_rows.tsv"
PROBE_VER="$WORK_DIR/results/probe_once_verify.tsv"
rm -f "$PROBE_OUT" "$PROBE_VER"

"$WORK_DIR/bin/probe_3517_v0191-tt076" \
    --version v0191-tt076 --mode probe_once \
    --shapes 500x2000x250000 --threads 60,64,1 --arms a,b,c,d \
    --repeats 1 --verify-threads 60 \
    --out "$PROBE_OUT" --verify-out "$PROBE_VER"

echo "=== Rehearsal complete at $(date -u +%H:%M:%SZ) ==="
