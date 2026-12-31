#!/usr/bin/env bash
# Login-node preparation on evo2: clone tensor4all-rs at the two revisions and
# fetch crates for the author's registered harness. No build, no run.
set -euo pipefail

BEFORE_SHA=c6fd85a96adb5de5d0881038f3a45944f0607d6b
AFTER_SHA=a6c6cc77a586590422f7ef9df20dd90df5ab2751
SLOT_ROOT="${P398_SLOT_ROOT:-/home/shinaoka/work/p398.3-tensor4all1971-slot}"
WORK_ROOT="${P398_WORK_ROOT:-/home/shinaoka/work/p398.3-tensor4all1971}"

export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN="${P398_RUSTUP_TOOLCHAIN:-1.99.1}"
unset RUSTFLAGS CARGO_ENCODED_RUSTFLAGS

mkdir -p "$SLOT_ROOT" "$SLOT_ROOT/bin" "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ ! -d "$SLOT_ROOT/tensor4all-rs/.git" ]]; then
    git clone -q --filter=blob:none https://github.com/tensor4all/tensor4all-rs.git "$SLOT_ROOT/tensor4all-rs"
fi
git -C "$SLOT_ROOT/tensor4all-rs" fetch -q origin "$BEFORE_SHA" "$AFTER_SHA"

for side in base cand; do
    if [[ "$side" == base ]]; then sha="$BEFORE_SHA"; else sha="$AFTER_SHA"; fi
    repo="$SLOT_ROOT/$side/repo"
    harness="$SLOT_ROOT/$side/harness"
    if [[ ! -e "$repo/.git" && ! -f "$repo/.git" ]]; then
        mkdir -p "$SLOT_ROOT/$side"
        git -C "$SLOT_ROOT/tensor4all-rs" worktree add -q "$repo" "$sha"
    else
        git -C "$repo" checkout -q --detach "$sha"
    fi
    actual="$(git -C "$repo" rev-parse HEAD)"
    [[ "$actual" == "$sha" ]] || { echo "ERROR: $side is $actual, expected $sha" >&2; exit 2; }
    mkdir -p "$harness/src"
    cp "$WORK_ROOT/probe/src/main.rs" "$WORK_ROOT/probe/src/reference.rs" "$harness/src/"
    cp "$WORK_ROOT/probe/harness-Cargo.toml" "$harness/Cargo.toml"
    cp "$WORK_ROOT/probe/harness-Cargo.lock" "$harness/Cargo.lock"
    (cd "$harness" && cargo fetch --locked -q)
    echo "ready $side $(git -C "$repo" rev-parse HEAD)"
done
echo "setup ok: before=$BEFORE_SHA after=$AFTER_SHA"
