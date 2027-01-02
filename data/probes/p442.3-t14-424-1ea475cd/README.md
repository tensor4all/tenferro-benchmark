# p442.3 — T14 gate rows at 1ea475cd without the five repaired ops

Quiet-host evo2 measurement of the T14 CPU-overhead gate harness rows for
`tensor4all/tenferro-rs` at `1ea475cd3ca248c08965080c89bb9b59553df6fe` with the
six `strided-*` crates patched at `05e1942ea5cf83d552a81499f5bfec75841e7a39`.

This file holds 108 unique SUMMARY rows across the four measured suites (fft 3,
ops 9, linalg 46, contraction 50). `scripts/run_launch.py` dedupes repeated
SUMMARY prints within each launch: `harness.log` emits 130 SUMMARY lines per
launch (fft 6, ops 18, linalg 46, contraction 60), leaving 540 unique per-launch
rows over 5 launches, which `aggregate.py` reduces to the 108 median-over-launch
rows below. The `424` in the directory name `p442.3-t14-424-1ea475cd` is the
p442.3/p430.3 plan/directory label, not a row count in this file.

## Gate outcomes

5 gate rows: 3 FAIL — linalg `svd n=2` 211.5 ns > 200, linalg `cholesky n=2`
71.8 ns > 60, contraction `shape=2x2 bare=plan` 106.69 ns > 60; 2 PASS — fft
`length 4` 50.59 ns ≤ 60, ops `neg_vs_strided length 4` 7.23 ns ≤ 60.

**2000.0 MHz note:** Rows with a 2000.0 MHz median or minimum are not to be
used for a gate until the clock question is settled. The 1 ms sampler is pinned
to observer CPU 4 but reads
`/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq`, and cpu0 is inside
`taskset -c 0-3`: 2000.0 MHz is cpu0's minimum cpufreq (2000000 kHz) while cpu0
was idle because the work ran on other allowed CPUs (1-3), not a 2.0 GHz
execution clock (the same single-threaded harness on `taskset -c 0` records
2970-2990 MHz, and p445.1's 4T job records 2000.0 MHz on cpu0 with unchanged
timings when its thread lands outside cpu0).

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
- **MHz:** `scaling_cur_freq` of cpu0 (the first CPU in the taskset set) is
  read every 1 ms by a sampler pinned on an observer CPU outside the measured
  set (cpu4 for `taskset -c 0-3`); each row records its median and minimum MHz,
  and the table row is the median over launches of the per-launch row median
  (minimum over launches of the per-launch row minimum). Rows with a 2000.0 MHz
  median or minimum (29/46 linalg medians and 17/50 contraction medians; mins
  30/46 and 18/50) are reported as recorded; see the 2000.0 MHz note above.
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

| job id | name | suites | launches | pin | cpus | time limit | nice | exit | state |
| --- | --- | --- | ---: | --- | ---: | --- | ---: | --- | --- |
| 10905 | B-p442.3-t14-build | build | - | - | 4 | 00:30:00 | 23000 | 1:0 | FAILED |
| 11112 | B-p442.3-t14-short | fft ops | 5 | 0 | 1 | 00:10:00 | 21000 | 0:0 | COMPLETED |
| 11113 | B-p442.3-t14-linalg | linalg | 5 | 0-3 | 4 | 00:10:00 | 21000 | 0:0 | COMPLETED |
| 11114 | B-p442.3-t14-contraction | contraction | 5 | 0-3 | 4 | 00:10:00 | 21000 | 0:0 | COMPLETED |

All three cargo builds in job 10905 finished and the four binaries plus their
sha256 files were written to `bin/`; the job then exited `1:0` at the final
`logs/build.meta.txt` append because the script was still in `tenferro-rs/`
(the relative log path did not exist there). `logs/build.meta.txt` therefore
holds the pre-build metadata and `logs/build.10905.log` has the full cargo
output but not the trailing binary-sha lines. Jobs 11112, 11113 and 11114 are
`COMPLETED` with exit `0:0` and end in `ALL_OK`; each suite has 5 launches
(`AGG_OK` rows: fft 3, ops 9, linalg 46 with 2 gate rows, contraction 50 with
1 gate row; 108 harvested SUMMARY rows in total).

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
- `results/` — per-launch `harness.log`, `raw.log`, `rows.tsv` and `freq.txt`
  under `results/launches/<suite>/launch-<n>/`, per-suite `summary.tsv`,
  aggregated `results/<suite>.log`, and `results/meta/`.
- `logs/` — Slurm build and cell logs (`build.10905.log`, `build.meta.txt`,
  `cell.11112.log`, `cell.11113.log`, `cell.11114.log`).
- `bin/<suite>_cpu_overhead_gate.sha256` — binary sha256 checksums for the four
  suites.
- `events.log` — event log.
- `table.md` — identical copy of this README (`cp README.md table.md`).

## fft (3 rows)

Run env: env_arm=plain; OMP_NUM_THREADS=UNSET; OPENBLAS_NUM_THREADS=UNSET; MKL_NUM_THREADS=UNSET; BLIS_NUM_THREADS=UNSET; RAYON_NUM_THREADS=UNSET; NUMEXPR_NUM_THREADS=UNSET; slurm_job_id=11112; slurm_job_name=B-p442.3-t14-short; slurm_cpus_per_task=1; slurm_job_cpus_per_node=16; nproc=16; nproc_all=16; cpus_allowed_list=0-15; pin=taskset -c 0; launches=5.

| length | launches | ours_ns | bare_ns | diff_ns | constant_ns | constant_diff_ns | mhz_median | mhz_min | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 5 | 72.52 | 21.52 | 50.59 | 19.79 | 52.79 | 2981.3 | 2970.4 | PASS |
| 64 | 5 | 144.06 | 97.56 | 46.67 | 96.26 | 47.23 | 2981.8 | 2968.3 | REPORT |
| 1024 | 5 | 2047.45 | 2040.95 | -8.45 | 1958.90 | 74.50 | 2983.6 | 2971.9 | REPORT |

## ops (9 rows)

Run env: env_arm=plain; OMP_NUM_THREADS=UNSET; OPENBLAS_NUM_THREADS=UNSET; MKL_NUM_THREADS=UNSET; BLIS_NUM_THREADS=UNSET; RAYON_NUM_THREADS=UNSET; NUMEXPR_NUM_THREADS=UNSET; slurm_job_id=11112; slurm_job_name=B-p442.3-t14-short; slurm_cpus_per_task=1; slurm_job_cpus_per_node=16; nproc=16; nproc_all=16; cpus_allowed_list=0-15; pin=taskset -c 0; launches=5.

| case | length | launches | ours_ns | bare_ns | diff_ns | mhz_median | mhz_min | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| neg_vs_strided | 4 | 5 | 71.67 | 64.12 | 7.23 | 2981.8 | 2964.6 | PASS |
| neg_vs_strided | 64 | 5 | 80.60 | 73.03 | 7.30 | 2978.9 | 2965.7 | REPORT |
| neg_vs_strided | 1024 | 5 | 235.89 | 150.80 | 84.20 | 2976.3 | 2967.4 | REPORT |
| neg_vs_loop | 1024 | 5 | 240.09 | 244.29 | -7.61 | 2975.6 | 2968.7 | REPORT |
| add_vs_loop | 1024 | 5 | 356.09 | 257.19 | 100.60 | 2981.5 | 2970.0 | REPORT |
| neg_vs_loop | 16384 | 5 | 2166.18 | 3246.15 | -1083.22 | 2978.4 | 2964.3 | REPORT |
| add_vs_loop | 16384 | 5 | 2841.43 | 3504.15 | -682.00 | 2971.3 | 2964.7 | REPORT |
| neg_vs_loop | 262144 | 5 | 57358.20 | 56591.20 | 923.00 | 2971.8 | 2955.0 | REPORT |
| add_vs_loop | 262144 | 5 | 84865.40 | 89009.30 | -3959.80 | 2966.0 | 2958.2 | REPORT |

## linalg (46 rows)

Run env: env_arm=plain; OMP_NUM_THREADS=UNSET; OPENBLAS_NUM_THREADS=UNSET; MKL_NUM_THREADS=UNSET; BLIS_NUM_THREADS=UNSET; RAYON_NUM_THREADS=UNSET; NUMEXPR_NUM_THREADS=UNSET; slurm_job_id=11113; slurm_job_name=B-p442.3-t14-linalg; slurm_cpus_per_task=4; slurm_job_cpus_per_node=16; nproc=16; nproc_all=16; cpus_allowed_list=0-15; pin=taskset -c 0-3; launches=5.

| op | n | dtype | threads | baseline | calls | launches | ours | bare | difference | control | mhz_median | mhz_min | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| svd | 2 | - | - | - | 771 | 5 | 1509.8 | 1298.1 | 211.5 | 1.0 | 2000.0 | 2000.0 | FAIL |
| cholesky | 2 | - | - | - | 4099 | 5 | 315.6 | 242.7 | 71.8 | 0.3 | 2000.0 | 2000.0 | FAIL |
| svd | 8 | - | - | - | 170 | 5 | 6122.5 | 5881.8 | 235.6 | 5.9 | 2000.0 | 2000.0 | REPORT |
| svd | 32 | - | - | - | 20 | 5 | 49825.2 | 49572.2 | 209.5 | 211.5 | 2000.0 | 2000.0 | REPORT |
| cholesky | 8 | - | - | - | 2366 | 5 | 500.6 | 422.1 | 76.5 | 0.5 | 2000.0 | 2000.0 | REPORT |
| cholesky | 32 | - | - | - | 469 | 5 | 2036.9 | 2127.2 | -91.2 | 6.7 | 2000.0 | 2000.0 | REPORT |
| eigh | 10 | f64 | 1 | seq | 177 | 5 | 5831.8 | 5594.0 | 217.1 | 4.5 | 2000.0 | 2000.0 | REPORT |
| eigh | 10 | c64 | 1 | seq | 116 | 5 | 8777.5 | 8610.9 | 165.1 | 7.4 | 2000.0 | 2000.0 | REPORT |
| eigh | 20 | f64 | 1 | seq | 54 | 5 | 18616.6 | 18443.4 | 179.2 | 20.6 | 2000.0 | 2000.0 | REPORT |
| eigh | 20 | c64 | 1 | seq | 32 | 5 | 30774.8 | 30560.5 | 160.9 | 29.6 | 2000.0 | 2000.0 | REPORT |
| eigh | 40 | f64 | 1 | seq | 22 | 5 | 45352.7 | 44898.4 | 269.1 | 49.1 | 2000.0 | 2000.0 | REPORT |
| eigh | 40 | c64 | 1 | seq | 9 | 5 | 101643.5 | 101417.4 | 170.4 | 92.7 | 2000.0 | 2000.0 | REPORT |
| eigh | 60 | f64 | 1 | seq | 9 | 5 | 104075.7 | 103928.9 | 216.5 | 363.8 | 2000.0 | 2000.0 | REPORT |
| eigh | 60 | c64 | 1 | seq | 5 | 5 | 212004.3 | 211381.4 | 398.0 | 195.1 | 2000.0 | 2000.0 | REPORT |
| eigh | 10 | f64 | 2 | team-kept | 173 | 5 | 5899.8 | 5649.8 | 248.0 | 6.9 | 2969.2 | 2961.6 | REPORT |
| eigh | 10 | c64 | 2 | team-kept | 115 | 5 | 8914.8 | 8668.9 | 243.3 | 5.6 | 2968.2 | 2957.6 | REPORT |
| eigh | 20 | f64 | 2 | team-kept | 53 | 5 | 18626.2 | 18324.0 | 260.5 | 19.3 | 2969.2 | 2965.0 | REPORT |
| eigh | 20 | c64 | 2 | team-kept | 32 | 5 | 30928.9 | 30597.6 | 309.5 | 30.2 | 2968.4 | 2965.3 | REPORT |
| eigh | 40 | f64 | 2 | team-kept | 22 | 5 | 45324.0 | 45019.0 | 247.3 | 49.3 | 2967.3 | 2964.7 | REPORT |
| eigh | 40 | c64 | 2 | team-kept | 9 | 5 | 101888.5 | 101636.8 | 387.7 | 84.9 | 2967.2 | 2964.5 | REPORT |
| eigh | 60 | f64 | 2 | team-kept | 9 | 5 | 102060.2 | 102074.0 | 376.0 | 306.7 | 2966.9 | 2963.9 | REPORT |
| eigh | 60 | c64 | 2 | team-kept | 5 | 5 | 211823.4 | 211802.3 | -10.2 | 157.9 | 2966.4 | 2962.0 | REPORT |
| eigh | 10 | f64 | 2 | token-per-call | 173 | 5 | 5965.2 | 5744.8 | 222.0 | 4.0 | 2000.0 | 2000.0 | REPORT |
| eigh | 10 | c64 | 2 | token-per-call | 114 | 5 | 8834.3 | 8737.6 | 132.3 | 5.0 | 2000.0 | 2000.0 | REPORT |
| eigh | 20 | f64 | 2 | token-per-call | 54 | 5 | 18666.0 | 18423.1 | 253.0 | 20.7 | 2000.0 | 2000.0 | REPORT |
| eigh | 20 | c64 | 2 | token-per-call | 32 | 5 | 31010.1 | 30723.9 | 296.9 | 23.4 | 2000.0 | 2000.0 | REPORT |
| eigh | 40 | f64 | 2 | token-per-call | 22 | 5 | 45161.5 | 44951.8 | 197.0 | 45.0 | 2000.0 | 2000.0 | REPORT |
| eigh | 40 | c64 | 2 | token-per-call | 9 | 5 | 102191.8 | 102140.1 | 393.3 | 93.3 | 2000.0 | 2000.0 | REPORT |
| eigh | 60 | f64 | 2 | token-per-call | 9 | 5 | 102575.7 | 102346.8 | 95.1 | 268.9 | 2000.0 | 2000.0 | REPORT |
| eigh | 60 | c64 | 2 | token-per-call | 5 | 5 | 212038.3 | 212314.4 | -123.0 | 166.0 | 2000.0 | 2000.0 | REPORT |
| eigh | 10 | f64 | 4 | team-kept | 172 | 5 | 6006.2 | 5704.0 | 297.9 | 5.1 | 2969.1 | 2959.9 | REPORT |
| eigh | 10 | c64 | 4 | team-kept | 114 | 5 | 8886.9 | 8686.0 | 188.4 | 5.1 | 2968.7 | 2966.0 | REPORT |
| eigh | 20 | f64 | 4 | team-kept | 53 | 5 | 18737.5 | 18470.6 | 245.5 | 17.0 | 2968.9 | 2960.9 | REPORT |
| eigh | 20 | c64 | 4 | team-kept | 32 | 5 | 30999.2 | 30649.7 | 207.3 | 26.5 | 2968.2 | 2964.9 | REPORT |
| eigh | 40 | f64 | 4 | team-kept | 22 | 5 | 45442.2 | 45036.8 | 245.9 | 43.4 | 2967.5 | 2963.3 | REPORT |
| eigh | 40 | c64 | 4 | team-kept | 9 | 5 | 102189.6 | 101791.3 | 138.8 | 92.3 | 2967.7 | 2963.2 | REPORT |
| eigh | 60 | f64 | 4 | team-kept | 9 | 5 | 102818.4 | 102264.6 | 26.8 | 357.7 | 2967.7 | 2962.3 | REPORT |
| eigh | 60 | c64 | 4 | team-kept | 5 | 5 | 212152.4 | 211699.4 | 413.0 | 139.0 | 2966.5 | 2961.4 | REPORT |
| eigh | 10 | f64 | 4 | token-per-call | 171 | 5 | 6028.0 | 5829.8 | 210.8 | 3.8 | 2968.5 | 2000.0 | REPORT |
| eigh | 10 | c64 | 4 | token-per-call | 113 | 5 | 8911.8 | 8776.1 | 122.9 | 6.8 | 2000.0 | 2000.0 | REPORT |
| eigh | 20 | f64 | 4 | token-per-call | 53 | 5 | 18709.4 | 18483.8 | 214.2 | 18.3 | 2000.0 | 2000.0 | REPORT |
| eigh | 20 | c64 | 4 | token-per-call | 32 | 5 | 31044.2 | 30894.7 | 140.8 | 31.1 | 2000.0 | 2000.0 | REPORT |
| eigh | 40 | f64 | 4 | token-per-call | 22 | 5 | 45351.3 | 45180.6 | 136.4 | 40.5 | 2000.0 | 2000.0 | REPORT |
| eigh | 40 | c64 | 4 | token-per-call | 9 | 5 | 101974.0 | 101962.3 | 212.2 | 79.5 | 2000.0 | 2000.0 | REPORT |
| eigh | 60 | f64 | 4 | token-per-call | 9 | 5 | 103439.6 | 103236.8 | 173.4 | 339.5 | 2000.0 | 2000.0 | REPORT |
| eigh | 60 | c64 | 4 | token-per-call | 5 | 5 | 212167.4 | 211845.4 | 360.1 | 144.0 | 2000.0 | 2000.0 | REPORT |

## contraction (50 rows)

Run env: env_arm=plain; OMP_NUM_THREADS=UNSET; OPENBLAS_NUM_THREADS=UNSET; MKL_NUM_THREADS=UNSET; BLIS_NUM_THREADS=UNSET; RAYON_NUM_THREADS=UNSET; NUMEXPR_NUM_THREADS=UNSET; slurm_job_id=11114; slurm_job_name=B-p442.3-t14-contraction; slurm_cpus_per_task=4; slurm_job_cpus_per_node=16; nproc=16; nproc_all=16; cpus_allowed_list=0-15; pin=taskset -c 0-3; launches=5.

| shape/case | dtype/bare | threads | baseline | reps | launches | ours_ns | bare_ns | diff_ns | mhz_median | mhz_min | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2x2 | plan | - | - | 2000 | 5 | 232.91 | 126.92 | 106.69 | 2959.8 | 2000.0 | FAIL |
| 2x2 | one_item | - | - | 2000 | 5 | 237.22 | 16.89 | 219.66 | 2000.0 | 2000.0 | REPORT |
| 4x4 | plan | - | - | 1000 | 5 | 243.70 | 142.84 | 100.83 | 2000.0 | 2000.0 | REPORT |
| 4x4 | one_item | - | - | 1000 | 5 | 252.00 | 23.02 | 228.94 | 2000.0 | 2000.0 | REPORT |
| 8x8 | plan | - | - | 500 | 5 | 414.45 | 267.63 | 150.54 | 2000.0 | 2000.0 | REPORT |
| 8x8 | one_item | - | - | 500 | 5 | 415.01 | 127.98 | 286.79 | 2000.0 | 2000.0 | REPORT |
| 16x16 | plan | - | - | 200 | 5 | 507.88 | 360.74 | 149.35 | 2000.0 | 2000.0 | REPORT |
| 16x16 | one_item | - | - | 200 | 5 | 509.79 | 208.59 | 299.44 | 2000.0 | 2000.0 | REPORT |
| alt_2x2_3x2 | plan | - | - | 1000 | 5 | 394.71 | 191.90 | 202.95 | 2000.0 | 2000.0 | REPORT |
| alt_2x2_3x2 | one_item | - | - | 1000 | 5 | 395.33 | 64.77 | 330.77 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 1 | seq | 100 | 5 | 1067.97 | 718.98 | 356.29 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 1 | seq | 96 | 5 | 1218.19 | 742.57 | 475.61 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 1 | seq | 128 | 5 | 1496.67 | 1113.56 | 394.91 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 1 | seq | 100 | 5 | 2450.62 | 2145.63 | 303.09 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 1 | seq | 96 | 5 | 2692.73 | 2326.07 | 377.49 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 1 | seq | 128 | 5 | 2998.19 | 2714.13 | 305.62 | 2000.0 | 2000.0 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 1 | seq | 100 | 5 | 3613.28 | 3040.40 | 577.89 | 2000.0 | 2000.0 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 1 | seq | 100 | 5 | 132410.96 | 131378.90 | 1047.86 | 2000.0 | 2000.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 2 | team-kept | 100 | 5 | 1161.96 | 813.57 | 348.89 | 2963.0 | 2959.6 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 2 | team-kept | 96 | 5 | 1282.88 | 869.66 | 407.49 | 2971.3 | 2955.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 2 | team-kept | 128 | 5 | 1552.69 | 1157.54 | 392.18 | 2969.3 | 2953.2 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 2 | team-kept | 100 | 5 | 5164.14 | 1670.44 | 3502.20 | 2967.7 | 2956.5 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 2 | team-kept | 96 | 5 | 5341.60 | 1707.76 | 3630.41 | 2969.5 | 2952.5 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 2 | team-kept | 128 | 5 | 5670.13 | 2111.89 | 3558.40 | 2967.0 | 2945.1 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 2 | team-kept | 100 | 5 | 7487.27 | 3666.49 | 3821.67 | 2963.8 | 2958.5 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 2 | team-kept | 100 | 5 | 106223.98 | 73682.39 | 32576.28 | 2969.9 | 2950.6 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 2 | token-per-call | 100 | 5 | 1163.07 | 5405.43 | -4236.97 | 2966.0 | 2961.3 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 2 | token-per-call | 96 | 5 | 1294.65 | 5481.59 | -4180.40 | 2963.8 | 2959.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 2 | token-per-call | 128 | 5 | 1542.77 | 5728.88 | -4178.30 | 2963.7 | 2958.1 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 2 | token-per-call | 100 | 5 | 5172.84 | 6332.00 | -1023.27 | 2962.2 | 2956.5 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 2 | token-per-call | 96 | 5 | 5357.96 | 6485.01 | -1009.34 | 2969.0 | 2956.1 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 2 | token-per-call | 128 | 5 | 5706.70 | 6802.91 | -1055.74 | 2971.1 | 2954.7 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 2 | token-per-call | 100 | 5 | 7438.47 | 8366.24 | -783.38 | 2964.2 | 2960.8 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 2 | token-per-call | 100 | 5 | 107679.33 | 80204.89 | 27665.33 | 2970.5 | 2951.1 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 4 | team-kept | 100 | 5 | 1174.17 | 812.17 | 358.28 | 2966.1 | 2956.4 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 4 | team-kept | 96 | 5 | 1300.79 | 866.32 | 432.18 | 2964.1 | 2954.2 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 4 | team-kept | 128 | 5 | 1547.61 | 1148.64 | 400.70 | 2971.4 | 2954.3 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 4 | team-kept | 100 | 5 | 5038.04 | 1445.56 | 3602.78 | 2966.4 | 2948.7 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 4 | team-kept | 96 | 5 | 5176.40 | 1494.85 | 3695.94 | 2963.1 | 2944.7 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 4 | team-kept | 128 | 5 | 5480.14 | 1845.02 | 3644.34 | 2964.7 | 2942.3 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 4 | team-kept | 100 | 5 | 8678.63 | 3885.88 | 4835.36 | 2968.3 | 2949.4 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 4 | team-kept | 100 | 5 | 66105.44 | 41477.01 | 24240.45 | 2968.1 | 2944.9 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 4 | token-per-call | 100 | 5 | 1178.36 | 6209.91 | -5001.03 | 2966.8 | 2950.9 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 4 | token-per-call | 96 | 5 | 1284.54 | 6307.93 | -5012.45 | 2965.6 | 2949.3 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 4 | token-per-call | 128 | 5 | 1552.06 | 6649.16 | -5051.88 | 2964.7 | 2950.2 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 4 | token-per-call | 100 | 5 | 5031.34 | 6927.68 | -1934.04 | 2965.0 | 2945.0 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 4 | token-per-call | 96 | 5 | 5186.71 | 7163.21 | -1990.25 | 2963.5 | 2942.8 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 4 | token-per-call | 128 | 5 | 5519.44 | 9016.83 | -3461.14 | 2965.5 | 2949.6 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 4 | token-per-call | 100 | 5 | 8530.23 | 12740.40 | -3998.28 | 2964.7 | 2944.2 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 4 | token-per-call | 100 | 5 | 66531.92 | 50082.93 | 16497.59 | 2969.6 | 2945.5 | REPORT |
