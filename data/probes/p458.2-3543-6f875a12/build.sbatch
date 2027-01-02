#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH --exclusive
#SBATCH -c 16
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$PWD/target"
export CARGO_BUILD_JOBS=4
export RUSTFLAGS='-C target-cpu=native'
mkdir -p bin
if [[ ! -d upstream/.git ]]; then
    git clone --filter=blob:none --no-checkout https://github.com/tensor4all/tenferro-rs.git upstream
fi
for pair in before:5f16a7ee9913f59de7d4c6b5062efa757d99ab3d after:6f875a12d665002e032d37874df69f89a21619d7; do
    arm=${pair%%:*}; rev=${pair#*:}
    if [[ ! -e $arm/.git ]]; then
        git -C upstream fetch origin "$rev"
        git -C upstream worktree add --detach "$PWD/$arm" "$rev"
    fi
    [[ $(git -C "$arm" rev-parse HEAD) == "$rev" ]]
    cp softmax_row.rs "$arm/crates/tenferro-ad/benches/softmax_row.rs"
    (
        cd "$arm"
        cargo metadata --locked --format-version 1 > "../bin/$arm.metadata.json"
        cargo bench --locked -p tenferro-ad --bench softmax_row --no-run --message-format=json > "../bin/$arm.build.jsonl"
    )
    exe=$(python3 -c 'import json,sys; print(next(x["executable"] for x in map(json.loads,sys.stdin) if x.get("executable") and x["target"]["name"] == "softmax_row"))' < "bin/$arm.build.jsonl")
    cp "$exe" "bin/$arm"
    sha256sum "bin/$arm"
done
