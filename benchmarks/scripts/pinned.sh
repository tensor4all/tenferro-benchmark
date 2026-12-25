#!/usr/bin/env bash
# boundary-protocol: b1
# Pin the revision set the evo2 weekly campaign reads: every pins/*.rev file
# in this repository must exist and hold a non-empty revision. Fails loudly,
# naming the missing pin on one line, when a pin is absent or empty.
#
# Usage:
#   benchmarks/scripts/pinned.sh
#
# Exit 0 when every pin is present and non-empty; exit 1 otherwise.
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/../.." && pwd)
pins_dir="$repo_root/pins"

fail() {
    printf 'ERROR: pinned.sh: %s\n' "$1" >&2
    exit 1
}

[[ -d "$pins_dir" ]] || fail "missing pin directory pins/"

# The expected set is the tracked pins/*.rev files, so a deleted pin is still
# reported by name; without git metadata fall back to the files present.
expected=()
if command -v git >/dev/null 2>&1 \
        && git -C "$repo_root" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    while IFS= read -r rel; do
        [[ -n "$rel" ]] && expected+=("$rel")
    done < <(git -C "$repo_root" ls-files 'pins/*.rev')
else
    shopt -s nullglob
    for path in "$pins_dir"/*.rev; do
        expected+=("pins/${path##*/}")
    done
fi

((${#expected[@]} > 0)) || fail "no pins/*.rev files found"

for rel in "${expected[@]}"; do
    path="$repo_root/$rel"
    [[ -f "$path" ]] || fail "missing pin $rel"
    value=$(sed -e 's/#.*//' "$path" | tr -d '[:space:]')
    [[ -n "$value" ]] || fail "empty pin $rel"
done

printf 'pinned.sh: %d pin(s) present and non-empty\n' "${#expected[@]}"
