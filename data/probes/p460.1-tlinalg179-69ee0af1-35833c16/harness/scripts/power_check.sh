#!/usr/bin/env bash
set -euo pipefail
HARNESS="${HARNESS:-$(cd "$(dirname "$0")/.." && pwd)}"
EVO2_SBATCH_SOURCE_ONLY=1 source "$HARNESS/scripts/evo2/run.sbatch"
verify_evo2_host
verify_evo2_power_state
