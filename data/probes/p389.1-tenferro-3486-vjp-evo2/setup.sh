#!/usr/bin/env bash
# Login-node preparation on evo2: clone the harness at HARNESS_REPO_SHA, clone
# tenferro-rs, create before/after worktrees, copy the softmax_row bench into
# both and fetch crates. No build, no run.
set -euo pipefail

BEFORE_SHA=3ad34cdb6f4fb9ea16d710a921764c43fc4bea87
AFTER_SHA=ce5ea26abbb0d127b87583c53e5b64799a55a2e3
SLOT_ROOT="${P389_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p389.1-3486}"
WORK_ROOT="${P389_WORK_ROOT:-/home/shinaoka/work/p389.1-tenferro3486}"
HARNESS_REPO_SHA="${HARNESS_REPO_SHA:?set HARNESS_REPO_SHA to the pushed harness commit}"
DIR="data/probes/p389.1-tenferro-3486-vjp-evo2"
BENCH=crates/tenferro-ad/benches/softmax_row.rs

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${P389_RUSTUP_TOOLCHAIN:-1.100.1}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

mkdir -p "$SLOT_ROOT/bin" "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ ! -d "$SLOT_ROOT/harness/.git" ]]; then
    git clone -q https://github.com/tensor4all/tenferro-benchmark.git "$SLOT_ROOT/harness"
fi
git -C "$SLOT_ROOT/harness" fetch -q origin bench/p389.1-tenferro3486-evo2
git -C "$SLOT_ROOT/harness" checkout -q --detach "$HARNESS_REPO_SHA"
[[ "$(git -C "$SLOT_ROOT/harness" rev-parse HEAD)" == "$HARNESS_REPO_SHA" ]]

HDIR="$SLOT_ROOT/harness/$DIR"
for f in job.sbatch guard.sh summarize.py analyze.py softmax_row.rs setup.sh submit.sh harvest.sh; do
    [[ -f "$HDIR/$f" ]] || { echo "ERROR: missing $HDIR/$f" >&2; exit 2; }
    cp "$HDIR/$f" "$WORK_ROOT/$f"
done
chmod +x "$WORK_ROOT/job.sbatch" "$WORK_ROOT/guard.sh" "$WORK_ROOT/setup.sh" "$WORK_ROOT/submit.sh" "$WORK_ROOT/harvest.sh"
printf '%s\n' "$HARNESS_REPO_SHA" > "$WORK_ROOT/harness_revision.txt"

if [[ ! -d "$SLOT_ROOT/tenferro-rs/.git" ]]; then
    git clone -q https://github.com/tensor4all/tenferro-rs.git "$SLOT_ROOT/tenferro-rs"
fi
git -C "$SLOT_ROOT/tenferro-rs" fetch -q origin main refs/pull/3486/head
mb="$(git -C "$SLOT_ROOT/tenferro-rs" merge-base "$AFTER_SHA" origin/main)"
[[ "$mb" == "$BEFORE_SHA" ]] || { echo "ERROR: merge-base is $mb, expected $BEFORE_SHA" >&2; exit 2; }
git -C "$SLOT_ROOT/tenferro-rs" merge-base --is-ancestor "$BEFORE_SHA" origin/main

for side in before after; do
    if [[ "$side" == before ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
    dir="$SLOT_ROOT/$side"
    if [[ ! -e "$dir/.git" ]]; then
        git -C "$SLOT_ROOT/tenferro-rs" worktree add -q "$dir" "$sha"
    else
        git -C "$dir" checkout -q --detach "$sha"
    fi
    actual="$(git -C "$dir" rev-parse HEAD)"
    [[ "$actual" == "$sha" ]] || { echo "ERROR: $side is $actual, expected $sha" >&2; exit 2; }
    cp "$WORK_ROOT/softmax_row.rs" "$dir/$BENCH"
    cmp "$WORK_ROOT/softmax_row.rs" "$dir/$BENCH"
    grep -q 'name = "softmax_row"' "$dir/crates/tenferro-ad/Cargo.toml"
    (cd "$dir" && cargo fetch -q)
    echo "ready $side $(git -C "$dir" rev-parse HEAD) strided_nn=$(awk '/^name = \"strided-nn\"$/{getline; print $3}' "$dir/Cargo.lock")"
done
echo "setup ok: before=$BEFORE_SHA after=$AFTER_SHA harness=$HARNESS_REPO_SHA"
