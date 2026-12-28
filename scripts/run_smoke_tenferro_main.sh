#!/usr/bin/env bash
set -euo pipefail

# Run the minimal smoke benchmark against tenferro-rs main + tenferro-sci-rs
# main. tenferro-einsum and tenferro-fft moved to tenferro-sci-rs
# (tenferro-rs #3316), so point the two path dependencies there for this build
# and restore the pinned manifest/lock on exit.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MANIFEST="$PROJECT_DIR/Cargo.toml"
LOCKFILE="$PROJECT_DIR/Cargo.lock"
BACKUP_DIR="$(mktemp -d)"
cp "$MANIFEST" "$BACKUP_DIR/Cargo.toml"
cp "$LOCKFILE" "$BACKUP_DIR/Cargo.lock"
trap 'cp "$BACKUP_DIR/Cargo.toml" "$MANIFEST"; cp "$BACKUP_DIR/Cargo.lock" "$LOCKFILE"; rm -rf "$BACKUP_DIR"' EXIT

sed \
    -e 's#tenferro-einsum   = { path = "extern/tenferro-rs/crates/tenferro-einsum" }#tenferro-einsum   = { path = "extern/tenferro-sci-rs/crates/tenferro-einsum" }#' \
    -e 's#tenferro-fft      = { path = "extern/tenferro-rs/crates/tenferro-fft" }#tenferro-fft      = { path = "extern/tenferro-sci-rs/crates/tenferro-fft" }#' \
    "$MANIFEST" >"$BACKUP_DIR/Cargo.toml.patched"
grep -q 'extern/tenferro-sci-rs/crates/tenferro-einsum' "$BACKUP_DIR/Cargo.toml.patched"
grep -q 'extern/tenferro-sci-rs/crates/tenferro-fft' "$BACKUP_DIR/Cargo.toml.patched"
mv "$BACKUP_DIR/Cargo.toml.patched" "$MANIFEST"

"$SCRIPT_DIR/run_all_rust.sh" "$@"
