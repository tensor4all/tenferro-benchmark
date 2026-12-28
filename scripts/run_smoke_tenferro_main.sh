#!/usr/bin/env bash
set -euo pipefail

# Run the minimal smoke benchmark against tenferro-rs main + tenferro-sci-rs
# main. tenferro-einsum and tenferro-fft live in tenferro-sci-rs
# (tenferro-rs #3316), which Cargo.toml points at. A main checkout can move
# the dependency graph, so restore the pinned lockfile on exit.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
LOCKFILE="$PROJECT_DIR/Cargo.lock"
BACKUP_DIR="$(mktemp -d)"
cp "$LOCKFILE" "$BACKUP_DIR/Cargo.lock"
trap 'cp "$BACKUP_DIR/Cargo.lock" "$LOCKFILE"; rm -rf "$BACKUP_DIR"' EXIT

"$SCRIPT_DIR/run_all_rust.sh" "$@"
