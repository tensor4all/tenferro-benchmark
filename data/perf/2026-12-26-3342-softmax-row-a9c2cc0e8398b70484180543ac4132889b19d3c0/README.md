# tenferro-rs#3342 softmax_row on evo2: stage A harness (before = `a9c2cc0e8`)

Stage A only. This directory carries the evo2 harness for the quiet x86 row of
`tenferro-rs#3342`; no measurement numbers are claimed here. Stage B (the same
cells at the tenferro-rs head carrying the strided-rs 0.19.3 pin) is a later
request.

- **Measured `before` revision (40-hex):**
  `a9c2cc0e8398b70484180543ac4132889b19d3c0` (contained in
  `tensor4all/tenferro-rs` `main`).
- **Benchmark:** `crates/tenferro-ad/benches/softmax_row.rs`, extended in place
  from the `a9c2cc0e8` arm with the `16x16` short-row case on both axes.
  `setup.sh` copies `softmax_row.rs` from this directory over the checkout's
  bench file (same bench path and `[[bench]]` entry, already present at
  `a9c2cc0e8`); the file is byte-identical on both sides of a comparison.
- **Cell matrix:** three forms (`log_softmax`, `masked_softmax`,
  `masked_log_softmax`), `f64`, 1 thread (`cpus=0`), shapes `1024x1024` on both
  axes, `16x16` on both axes, and the long-row control `262144x4` axis 0.
  One cell per form (3 Slurm jobs), 20 Criterion rows each (5 shape/axis cases
  x 4 paths: eager forward/backward, traced forward/forward+backward).
- **Host:** `EVO-X2` (`evo2`), Slurm `partition=perf`, `--exclusive`, 16 CPUs,
  boost off and governor `performance` verified by the harness
  `scripts/evo2/run.sbatch`. Every row records host, measured active-only MHz
  (not the cap) and `nproc`.
- **Results root on evo2:** `~/work/3342/` (harness checkout in
  `~/work/3342/harness`, `before` checkout in `~/work/3342/before`, raw cells
  under `~/work/3342/results/`). Nothing is written under the worker slot.

## Reproduction

On evo2, from a harness checkout at `~/work/3342/harness`:

```bash
bash data/perf/2026-12-26-3342-softmax-row-a9c2cc0e8398b70484180543ac4132889b19d3c0/setup.sh
bash data/perf/2026-12-26-3342-softmax-row-a9c2cc0e8398b70484180543ac4132889b19d3c0/submit.sh
```

`submit.sh` runs the `--dry-run` checks, records the `sbatch --test-only`
dry-run job id, submits the build job, then submits the three form cells one per
`sbatch --exclusive` job chained with `--dependency=afterany` (never `afterok`).
Each cell runs `summarize.py` to write `rows.{tsv,csv}` with the full 40-hex
revision, host, measured MHz and `nproc` on every row.
