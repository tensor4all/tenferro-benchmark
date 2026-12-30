#!/usr/bin/env bash
# Login-node preparation on evo2: clone the harness at HARNESS_REPO_SHA, clone
# tenferro-rs, create before/after worktrees, copy the probe into both and
# fetch crates. No build, no run.
set -euo pipefail

BEFORE_SHA=7e677e6b8c1b11912cc45eac44556aa4511ee8eb
AFTER_SHA=9362b0f41ceb52994a54cf8800073cc5ccd973a9
SLOT_ROOT="${P395_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p395.1-tenferro3491}"
WORK_ROOT="${P395_WORK_ROOT:-/home/shinaoka/work/p395.1-tenferro3491}"
HARNESS_REPO_SHA="${HARNESS_REPO_SHA:?set HARNESS_REPO_SHA to the pushed harness commit}"
DIR="data/probes/2026-12-31-tenferro3491-evo2"

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${P395_RUSTUP_TOOLCHAIN:-1.100.1}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

mkdir -p "$SLOT_ROOT" "$SLOT_ROOT/bin" "$WORK_ROOT/logs" "$WORK_ROOT/results" "$WORK_ROOT/probe/src"

if [[ ! -d "$SLOT_ROOT/harness/.git" ]]; then
    git clone -q https://github.com/tensor4all/tenferro-benchmark.git "$SLOT_ROOT/harness"
fi
git -C "$SLOT_ROOT/harness" fetch -q origin bench/p395.1-tenferro3491-evo2
git -C "$SLOT_ROOT/harness" checkout -q --detach "$HARNESS_REPO_SHA"
[[ "$(git -C "$SLOT_ROOT/harness" rev-parse HEAD)" == "$HARNESS_REPO_SHA" ]]

HDIR="$SLOT_ROOT/harness/$DIR"
for f in job.sbatch guard.sh analyze.py cells.tsv setup.sh submit.sh harvest.sh; do
    [[ -f "$HDIR/$f" ]] || { echo "ERROR: missing $HDIR/$f" >&2; exit 2; }
    cp "$HDIR/$f" "$WORK_ROOT/$f"
done
cp "$HDIR/probe/src/main.rs" "$WORK_ROOT/probe/src/main.rs"
chmod +x "$WORK_ROOT/job.sbatch" "$WORK_ROOT/guard.sh" "$WORK_ROOT/submit.sh" "$WORK_ROOT/harvest.sh"
printf '%s\n' "$HARNESS_REPO_SHA" > "$WORK_ROOT/harness_revision.txt"

if [[ ! -d "$SLOT_ROOT/tenferro-rs/.git" ]]; then
    git clone -q https://github.com/tensor4all/tenferro-rs.git "$SLOT_ROOT/tenferro-rs"
fi
git -C "$SLOT_ROOT/tenferro-rs" fetch -q origin main refs/pull/3491/head
mb="$(git -C "$SLOT_ROOT/tenferro-rs" merge-base "$AFTER_SHA" origin/main)"
[[ "$mb" == "$BEFORE_SHA" ]] || { echo "ERROR: merge-base is $mb, expected $BEFORE_SHA" >&2; exit 2; }
git -C "$SLOT_ROOT/tenferro-rs" merge-base --is-ancestor "$BEFORE_SHA" origin/main

for side in before after; do
    if [[ "$side" == before ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
    dir="$SLOT_ROOT/$side"
    if [[ ! -e "$dir/.git" ]]; then
        git -C "$SLOT_ROOT/tenferro-rs" worktree add -q "../$side" "$sha"
    else
        git -C "$dir" checkout -q --detach "$sha"
    fi
    actual="$(git -C "$dir" rev-parse HEAD)"
    [[ "$actual" == "$sha" ]] || { echo "ERROR: $side is $actual, expected $sha" >&2; exit 2; }
    mkdir -p "$dir/crates/tenferro-linalg/examples"
    cp "$WORK_ROOT/probe/src/main.rs" "$dir/crates/tenferro-linalg/examples/qr_gauge_probe.rs"
    (cd "$dir" && cargo fetch -q)
    echo "ready $side $(git -C "$dir" rev-parse HEAD)"
done
echo "setup ok: before=$BEFORE_SHA after=$AFTER_SHA harness=$HARNESS_REPO_SHA"
