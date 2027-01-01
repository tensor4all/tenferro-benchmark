# p442.3 — 424 T14 gate rows at 1ea475cd without the five repaired ops

Quiet-host evo2 measurement of the T14 CPU-overhead gate harness rows for
`tensor4all/tenferro-rs` at `1ea475cd3ca248c08965080c89bb9b59553df6fe` with the
six `strided-*` crates patched at `05e1942ea5cf83d552a81499f5bfec75841e7a39`.

## Source and host

- **tenferro-rs:** `1ea475cd3ca248c08965080c89bb9b59553df6fe` (branch
  `redesign/one-route`, clean checkout copied from the p430.3 work folder).
- **strided-rs patch:** `05e1942ea5cf83d552a81499f5bfec75841e7a39` for
  `strided-view`, `strided-perm`, `strided-basic`, `strided-nn`,
  `strided-fused`, `strided-kernel` (the six `[patch.crates-io]` entries in
  `Cargo.toml` at this commit).
- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395, 16 CPUs), Slurm partition `perf`,
  `--exclusive`.
- **Profile:** governor `performance`, boost `0`, `scaling_max_freq` `3000000`,
  verified on every online CPU before and after every launch and before/after
  each job.
- **Work folder on evo2:** `~/work/p442.3-t14-424-1ea475cd`.

## Suites

- **1T harnesses** (`taskset -c 0`): `fft`, `ops`.
- **Threaded harnesses** (`taskset -c 0-3`): `linalg`, `contraction`.
- **Left out** (the five ops repaired in core p1083.60): `structural`,
  `indexing`, `reduce`, `softmax`, `norm`.

## Protocol

- **Environment:** plain — the six thread-limit variables `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS` are unset in every launch.
- **Launches:** at least 5 separate launches of each suite (`LAUNCHES=5`);
  every row is the median over the launches, and the launch count and median
  are recorded in the table. There is a single revision and a single
  environment arm, so no second arm exists to alternate; within each harness
  launch the `ours`/`bare` blocks alternate AB/BA as built in.
- **Idle gate:** a 3 s idle gate (`BENCHMARK_MEASURED_CPUS=0` or `0-3`,
  `BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`) runs
  before every launch and refuses a busy host (exit 75).
- **MHz:** `scaling_cur_freq` of the measured CPU is sampled every 1 ms on an
  observer CPU outside the measured set; each row records its median and
  minimum MHz, and the table row is the median over launches of the per-launch
  row median (minimum over launches of the per-launch row minimum).
- **Per-launch meta:** each launch writes
  `results/meta/<suite>.launch-<n>.meta.txt` via the #750 `record_meta.py`
  (six thread-limit variables SET/UNSET, script variables, exact command line
  including the `taskset` prefix, `nproc`, `nproc --all`,
  `SLURM_CPUS_PER_TASK`, `SLURM_JOB_CPUS_PER_NODE`, `Cpus_allowed_list`, job
  id/name, pin and idle-gate fields, power check). `aggregate.py` writes
  `results/<suite>.log` (median SUMMARY rows with `launches=` and MHz fields)
  and `results/meta/<suite>.meta.txt`; `harvest.py` copies the meta into a
  header above every table.
- **Build:** same three cargo build steps as p430.3 (`tenferro-one-route-fft`,
  `tenferro-one-route-linalg`, `tenferro-ops` examples), `-j4`, with
  `CARGO_TARGET_DIR` inside the work folder. Binary sha256s are recorded in
  `logs/build.meta.txt` and `bin/<suite>_cpu_overhead_gate.sha256`.

## Jobs

Class B: `nice = 20000 + 100 × minutes of the time limit`. Job names are
prefixed `B-p442.3-`. Submitted from the work folder with `cd "$SLURM_SUBMIT_DIR"`.

| job id | name | suites | launches | pin | cpus | time limit | nice | dependency | state |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | --- | --- |
| 10905 | B-p442.3-t14-build | build | - | - | 4 | 00:30:00 | 23000 | - | PENDING |
| 10906 | B-p442.3-t14-short | fft ops | 5 | 0 | 1 | 00:10:00 | 21000 | afterok:10905 | PENDING |

The rest (cells `linalg` and `contraction`, 4 CPUs, pin `0-3`, 5 launches each,
10 min, nice 21000, `afterok` the build and contraction `afterany` linalg) is
submitted after the short job's log has been checked.

## Harvest command

From the `data/probes/p442.3-t14-424-1ea475cd` directory of
`tensor4all/tenferro-benchmark` after copying `results/`, sanitized `logs/` and
`jobs.tsv` from `~/work/p442.3-t14-424-1ea475cd`:

```
python3 scripts/harvest.py --results results --table table.md --readme README.md
cp README.md table.md
```

## Files

- `scripts/build.sh`, `scripts/cell.sh` — Slurm build and cell scripts.
- `scripts/benchmark_host_idle.sh`, `scripts/record_meta.py`,
  `scripts/harvest.py` — #750 harness scripts (harvest extended with launch
  count, MHz columns and gate-first ordering).
- `scripts/run_launch.py`, `scripts/aggregate.py`, `scripts/power_state.sh` —
  per-launch MHz/raw recorder, median-over-launches aggregator, fixed-profile
  checker.
- `jobs.tsv` — Slurm job records.
