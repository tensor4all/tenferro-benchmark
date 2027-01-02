#!/usr/bin/env bash
#SBATCH -p perf
#SBATCH --exclusive
#SBATCH -c 16
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python3 cell.py short 1 --dry
python3 cell.py large 1 --dry
wc -l rehearsal/{short,large}-t1.csv
[[ $(wc -l < rehearsal/short-t1.csv) -eq 22 ]]
[[ $(wc -l < rehearsal/large-t1.csv) -eq 19 ]]
