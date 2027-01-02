#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --exclusive
#SBATCH --mem=29000M
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

W="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
export RUSTC_WRAPPER=""
unset CARGO_ENCODED_RUSTFLAGS RUSTFLAGS
unset OPENBLAS_NUM_THREADS OMP_NUM_THREADS RAYON_NUM_THREADS MKL_NUM_THREADS \
    MKL_DOMAIN_NUM_THREADS MKL_INTERFACE_LAYER MKL_THREADING_LAYER MKL_DYNAMIC \
    BLIS_NUM_THREADS FLA_NUM_THREADS
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-$(nproc)}
export CARGO_TARGET_DIR="$W/target"

mkdir -p bin build logs cells
echo "p455.4 build job=${SLURM_JOB_ID:-manual} host=$(hostname) nproc=$(nproc) rustc=$(rustc --version) cargo=$(cargo --version)"
python3 scripts/power.py build-before | tee logs/power-build-before.log || true

check_rev() {
    local dir=$1 want=$2 got
    got=$(cat "$dir/REV")
    [[ "$got" == "$want" ]] || { echo "ERROR: $dir REV=$got want=$want" >&2; exit 2; }
}
check_rev src/threadteam-base 858b2908b04ce605d54574690e479a5a8747acb0
check_rev src/threadteam-head 35bdd4152968c7a70f5e408b31e03e0ff1bbe8cf

printf 'arm\trev\tsha256\tbinary\n' > build/binaries.tsv
for pair in a:base b:head; do
    arm=${pair%%:*}
    dir=${pair##*:}
    crate="$W/build-crate-$arm"
    if ! ( cd "$crate" && cargo build --release --offline ); then
        echo "offline build failed for $arm; retrying online"
        ( cd "$crate" && cargo build --release )
    fi
    cp "$CARGO_TARGET_DIR/release/tt157-probe" "$W/bin/probe-$arm"
    chmod +x "$W/bin/probe-$arm"
    sha=$(sha256sum "$W/bin/probe-$arm" | awk '{print $1}')
    rev=$(cat "$W/src/threadteam-$dir/REV")
    printf '%s\t%s\t%s\t%s\n' "$arm" "$rev" "$sha" "bin/probe-$arm" >> build/binaries.tsv
    echo "built arm=$arm rev=$rev sha256=$sha"
done

python3 scripts/power.py build-after | tee logs/power-build-after.log || true
python3 scripts/fsync.py build/binaries.tsv
echo "BUILD_OK job=${SLURM_JOB_ID:-manual} end=$(date -Is)"
