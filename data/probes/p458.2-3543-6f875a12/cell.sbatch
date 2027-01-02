#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH --exclusive
#SBATCH -c 16
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
exec python3 cell.py "$@"
