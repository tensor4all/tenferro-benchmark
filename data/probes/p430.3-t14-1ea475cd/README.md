# p430.3 — evo2 T14 gate harness staging for tenferro-rs at 1ea475cd

Quiet-host evo2 measurement of the T14 CPU-overhead gate harnesses for `tensor4all/tenferro-rs` at `1ea475cd3ca248c08965080c89bb9b59553df6fe` with the six `strided-*` crates patched at `05e1942ea5cf83d552a81499f5bfec75841e7a39`.

## Source and host

- **tenferro-rs:** `1ea475cd3ca248c08965080c89bb9b59553df6fe` (branch `redesign/one-route`, clean checkout).
- **strided-rs patch:** `05e1942ea5cf83d552a81499f5bfec75841e7a39` for `strided-view`, `strided-perm`, `strided-basic`, `strided-nn`, `strided-fused`, `strided-kernel`.
- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395, 32 threads), Slurm partition `perf`; jobs `10857` build (4 CPUs, 30 min, nice 13000), `10858` threaded (4 CPUs, 10 min, nice 11000), `10859` 1t (1 CPU, 10 min, nice 11000).
- **Job status:** all three COMPLETED, exit `0:0` (confirmed in `/var/log/slurm/jobcomp.log`).
- **MHz:** not recorded by these harness logs.

## Gate rule

Each harness reports the difference as the median of 30 paired per-call block differences (`ours − bare`). The upstream paired overhead-gate harness applies a gate limit of 60 ns to `fft` n=4, `ops` `neg_vs_strided` n=4, `structural` n=4, `indexing` n=4, `reduce` n=4, `softmax` n=4, `norm` n=4, `linalg` `cholesky` n=2, and `contraction` 2x2 `bare=plan`; the limit for `linalg` `svd` n=2 is 200 ns (`limit=Some(200.0)` in `results/linalg.log`). The A/A control is valid when the median absolute A/A paired difference is `<= max(5 ns, 10% of bare median)`; otherwise the row is INVALID (never PASS). `valid=true` on all 160 rows.

Rule from now on (owner's ruling 2027-01-01 23:45): each gate row is the median over at least 5 separate launches (not one launch); record the launch count and median in the table.

### Recorded gate outcome (owner's ruling 23:45)

- **`fft` n=4:** recorded as diff ~51 ns (ours ~72.7 ns, bare 21.5 ns) → **PASS** (limit 60 ns). Evidence: job 10861 (0edec2ca vs 1ea475cd, 6 ABBA launches per arm, `taskset -c 0`, same binaries), jobs 10862/10863 (5 launches per cell/arm: 51.19–51.50 ns in every arm, plain env and with the six thread-limit variables set to 1, pinned and unpinned). The value 103.47 ns from job 10859 is not reproduced by 10861/10862/10863 with the same binary (sha256 `842ab9183ea45686b716895cef43acbd136f55dd3e8fc0e7fa1d09b7df7a232a`); the cause is unknown. It is not attributed to "frequency" (the bare arm was the same, 21.5 ns, in both runs), nor to the env variables or the CPU allocation (p442.1 showed neither reproduces it). Records: tenferro-benchmark#749 (p430.1) and the p442.1 report.
- **`linalg` `cholesky` n=2:** recorded as 69–84 ns → **open row** (limit 60 ns). Evidence: 10861 68.80 (old) / 73.05 (new); 10862/10863 68.5–84.2 ns across arms. Records: tenferro-benchmark#749 (p430.1) and the p442.1 report.
- **Five other gated rows confirmed by the table:** `reduce` ~700 ns, `indexing` slice ~335 ns, `structural` reshape ~208 ns, `softmax` ~136 ns, `norm` ~140 ns; core repairs them in p1083.60 (tenferro-rs).
- **Unchanged:** `linalg` `svd` n=2 (diff ~212 ns, limit 200 ns) **FAIL**; `contraction` 2x2 `bare=plan` (diff 107.22 ns) **FAIL**; `ops` `neg_vs_strided` n=4 (6.87 ns) **PASS**.

Top-level summary of the 10 gated outcomes measured in jobs 10858/10859 (kept as the record of that run; raw data rows below are unaltered): **1 PASS, 9 FAIL**.

- **PASS:** `ops` `neg_vs_strided` n=4, diff 6.87 ns.
- **FAIL:** `fft` n=4 diff 103.47 ns (limit 60; recorded outcome above is ~51 ns PASS, see jobs 10861/10862/10863); `structural` n=4 diff 211.44 ns; `indexing` n=4 diff 340.45 ns; `reduce` n=4 diff 689.03 ns; `softmax` n=4 diff 148.23 ns; `norm` n=4 diff 136.93 ns; `linalg` `svd` n=2 1578.1 vs 1366.9 ns, diff ~212 ns (limit 200); `linalg` `cholesky` n=2 342.7 vs 247.4 ns, diff ~95.4 ns (limit 60; recorded outcome above is 69–84 ns open row, see jobs 10861/10862/10863); `contraction` 2x2 `bare=plan` 234.00 vs 126.48 ns, diff 107.22 ns.

## Limits

- All non-gate rows are **REPORT-only**.
- The `linalg` and `contraction` rows with `threads=1/2/4` are emitted in a single process launch (`taskset -c 0-3`, `scripts/run-threaded.sh`), not one job per thread count.
- The 1T harnesses ran pinned with `taskset -c 0`.
- Slurm jobs used `--exclusive` on partition `perf` with `afterok` chaining (`10857` build → `10858` threaded, `10859` 1t).
- MHz was not recorded by the harness logs.

## Protocol

The 424 T14 rows are run only after the owner releases them; the existing
p430.3 results are not re-run by this harness change.

- **Environment arm:** plain — the six thread-limit variables
  `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS` are left
  unset (no `=1` arm is used for these rows). The other arm used by p442.1 is
  the same six variables set to `1`.
- **CPU pins:** each 1T launch is pinned with `taskset -c 0`; the threaded
  linalg/contraction launch keeps its existing pin `taskset -c 0-3`.
- **Idle gate:** a 3 s idle gate (`BENCHMARK_MEASURED_CPUS=0` or `0-3`,
  `BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`) runs
  before every launch and refuses a busy host (exit 75).
- **Launches:** the existing T14 harness launch counts are unchanged; when the
  424-row run is repeated across arms, use at least 3 ABBA rounds / 6 launches
  per arm as in job 10861 / p442.1.
- **Recorded per launch:** every run script writes
  `results/meta/<suite>.meta.txt` (and `logs/build.meta.txt` for the build)
  via `scripts/record_meta.py`: the six thread-limit variables as
  `SET=<value>` or `UNSET`, every variable the script itself sets, the exact
  command line including the `taskset` prefix, `nproc`, `nproc --all`,
  `SLURM_CPUS_PER_TASK`, `SLURM_JOB_CPUS_PER_NODE`, `Cpus_allowed_list` of the
  launching shell, the Slurm job id/name, and the pin/idle-gate fields.
  `scripts/harvest.py` copies these into a header line above every table in
  `table.md` and `README.md` (env arm, cpus-per-task, nproc, Cpus_allowed_list).
- **CPU availability:** evo2's Slurm is `OverSubscribe=EXCLUSIVE`, so every job
  gets the whole node; the recorded `Cpus_allowed_list`, not
  `SLURM_CPUS_PER_TASK`, is what describes the CPU availability. `nproc` is
  recorded next to it for comparison.

## Slurm jobs

Run env: env_arm=plain (no thread-limit variables set by the build script); build job 10857 A-p430.3-t14-build, cpus_per_task=4; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc/Cpus_allowed_list not recorded in this pre-p442.2 run).

| job_id | name | state | exit | cpus | time_limit | nice | start (JST) | end (JST) | elapsed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10857 | A-p430.3-t14-build | COMPLETED | 0:0 | 4 | 00:30:00 | 13000 | 2027-01-01T21:52:18 | 2027-01-01T22:01:42 | 00:09:24 |
| 10858 | A-p430.3-t14-threaded | COMPLETED | 0:0 | 4 | 00:10:00 | 11000 | 2027-01-01T22:01:43 | 2027-01-01T22:01:56 | 00:00:13 |
| 10859 | A-p430.3-t14-1t | COMPLETED | 0:0 | 1 | 00:10:00 | 11000 | 2027-01-01T22:01:56 | 2027-01-01T22:01:57 | 00:00:01 |

Build wall time: **9m24s** (cargo: `tenferro-one-route-fft` 6m09s, `tenferro-one-route-linalg` 51.00s, `tenferro-ops` 2m22s). `build.log` ends with `BUILD_OK`; `run-1t.log` with `ALL_1T_OK`; `run-threaded.log` with `ALL_THREADED_OK`.

## SUMMARY row counts

Run env: env_arm=plain (six thread-limit variables not set by the scripts); 1t job 10859 A-p430.3-t14-1t (cpus_per_task=1, pin taskset -c 0); threaded job 10858 A-p430.3-t14-threaded (cpus_per_task=4, pin taskset -c 0-3); Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc/Cpus_allowed_list not recorded in this pre-p442.2 run).

| harness | rows |
| --- | --- |
| fft | 6 |
| ops | 18 |
| structural | 6 |
| indexing | 6 |
| reduce | 6 |
| softmax | 6 |
| norm | 6 |
| linalg | 46 |
| contraction | 60 |

Total **160** SUMMARY rows (1t: 54; threaded: 106). Note: the 1t harness logs print each length/case twice; `contraction.log` begins with 20 shape rows (10 cases twice) before its 40 matmul/dot_general rows.

## fft (6 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| length | ours_ns | bare_ns | diff_ns | constant_ns | constant_diff_ns | gate |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 124.96 | 21.48 | 103.47 | 19.76 | 105.20 | FAIL |
| 64 | 184.33 | 97.43 | 87.13 | 96.50 | 88.13 | REPORT |
| 1024 | 2068.95 | 2038.45 | 28.05 | 1953.45 | 116.45 | REPORT |
| 4 | 124.96 | 21.48 | 103.47 | 19.76 | 105.20 | FAIL |
| 64 | 184.33 | 97.43 | 87.13 | 96.50 | 88.13 | REPORT |
| 1024 | 2068.95 | 2038.45 | 28.05 | 1953.45 | 116.45 | REPORT |

## ops (18 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| case | length | ours_ns | bare_ns | diff_ns | gate |
| --- | --- | --- | --- | --- | --- |
| neg_vs_strided | 4 | 71.01 | 64.12 | 6.87 | PASS |
| neg_vs_strided | 64 | 78.76 | 72.03 | 6.80 | REPORT |
| neg_vs_strided | 1024 | 239.69 | 148.29 | 91.11 | REPORT |
| neg_vs_loop | 1024 | 238.89 | 244.79 | -3.90 | REPORT |
| add_vs_loop | 1024 | 346.19 | 259.59 | 87.50 | REPORT |
| neg_vs_loop | 16384 | 2158.68 | 3232.40 | -1073.22 | REPORT |
| add_vs_loop | 16384 | 2793.68 | 3486.15 | -693.70 | REPORT |
| neg_vs_loop | 262144 | 56441.30 | 56031.20 | 133.10 | REPORT |
| add_vs_loop | 262144 | 83963.30 | 87770.30 | -3811.80 | REPORT |
| neg_vs_strided | 4 | 71.01 | 64.12 | 6.87 | PASS |
| neg_vs_strided | 64 | 78.76 | 72.03 | 6.80 | REPORT |
| neg_vs_strided | 1024 | 239.69 | 148.29 | 91.11 | REPORT |
| neg_vs_loop | 1024 | 238.89 | 244.79 | -3.90 | REPORT |
| add_vs_loop | 1024 | 346.19 | 259.59 | 87.50 | REPORT |
| neg_vs_loop | 16384 | 2158.68 | 3232.40 | -1073.22 | REPORT |
| add_vs_loop | 16384 | 2793.68 | 3486.15 | -693.70 | REPORT |
| neg_vs_loop | 262144 | 56441.30 | 56031.20 | 133.10 | REPORT |
| add_vs_loop | 262144 | 83963.30 | 87770.30 | -3811.80 | REPORT |

## structural (6 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| length | ours_ns | bare_ns | diff_ns | ours_alloc | bare_alloc | gate |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 315.87 | 104.33 | 211.44 | 0.00 | 1.00 | FAIL |
| 64 | 344.36 | 113.80 | 230.36 | 0.00 | 1.00 | REPORT |
| 1024 | 392.50 | 196.50 | 196.50 | 0.00 | 1.00 | REPORT |
| 4 | 315.87 | 104.33 | 211.44 | 0.00 | 1.00 | FAIL |
| 64 | 344.36 | 113.80 | 230.36 | 0.00 | 1.00 | REPORT |
| 1024 | 392.50 | 196.50 | 196.50 | 0.00 | 1.00 | REPORT |

## indexing (6 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| length | ours_ns | bare_ns | diff_ns | ours_alloc | bare_alloc | gate |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 442.03 | 102.21 | 340.45 | 2.00 | 1.00 | FAIL |
| 64 | 455.12 | 106.73 | 348.59 | 2.00 | 1.00 | REPORT |
| 1024 | 666.50 | 323.50 | 342.55 | 2.00 | 1.00 | REPORT |
| 4 | 442.03 | 102.21 | 340.45 | 2.00 | 1.00 | FAIL |
| 64 | 455.12 | 106.73 | 348.59 | 2.00 | 1.00 | REPORT |
| 1024 | 666.50 | 323.50 | 342.55 | 2.00 | 1.00 | REPORT |

## reduce (6 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| length | ours_ns | bare_ns | diff_ns | ours_alloc | bare_alloc | gate |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 815.84 | 127.06 | 689.03 | 1.00 | 1.00 | FAIL |
| 64 | 823.98 | 136.00 | 687.55 | 1.00 | 1.00 | REPORT |
| 1024 | 870.95 | 190.00 | 681.45 | 1.00 | 1.00 | REPORT |
| 4 | 815.84 | 127.06 | 689.03 | 1.00 | 1.00 | FAIL |
| 64 | 823.98 | 136.00 | 687.55 | 1.00 | 1.00 | REPORT |
| 1024 | 870.95 | 190.00 | 681.45 | 1.00 | 1.00 | REPORT |

## softmax (6 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| length | ours_ns | bare_ns | diff_ns | ours_alloc | bare_alloc | gate |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 261.32 | 112.75 | 148.23 | 1.00 | 1.00 | FAIL |
| 64 | 309.52 | 167.33 | 142.19 | 1.00 | 1.00 | REPORT |
| 1024 | 1201.45 | 1115.00 | 86.05 | 1.00 | 1.00 | REPORT |
| 4 | 261.32 | 112.75 | 148.23 | 1.00 | 1.00 | FAIL |
| 64 | 309.52 | 167.33 | 142.19 | 1.00 | 1.00 | REPORT |
| 1024 | 1201.45 | 1115.00 | 86.05 | 1.00 | 1.00 | REPORT |

## norm (6 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10859 A-p430.3-t14-1t; cpus_per_task=1; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0.

| length | ours_ns | bare_ns | diff_ns | ours_alloc | bare_alloc | gate |
| --- | --- | --- | --- | --- | --- | --- |
| 4 | 222.59 | 85.51 | 136.93 | 1.00 | 1.00 | FAIL |
| 64 | 353.29 | 168.96 | 183.96 | 1.00 | 1.00 | REPORT |
| 1024 | 1788.45 | 1283.95 | 504.95 | 1.00 | 1.00 | REPORT |
| 4 | 222.59 | 85.51 | 136.93 | 1.00 | 1.00 | FAIL |
| 64 | 353.29 | 168.96 | 183.96 | 1.00 | 1.00 | REPORT |
| 1024 | 1788.45 | 1283.95 | 504.95 | 1.00 | 1.00 | REPORT |

## linalg (46 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10858 A-p430.3-t14-threaded; cpus_per_task=4; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0-3.

| op | n | dtype | threads | baseline | calls | ours | bare | difference | control | verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| svd | 2 | - | - | - | 736 | 1578.1 | 1366.9 | 212.2 | 0.7 | FAIL |
| svd | 8 | - | - | - | 168 | 6124.2 | 5920.6 | 223.6 | 3.5 | REPORT |
| svd | 32 | - | - | - | 20 | 49574.7 | 49274.9 | 328.8 | 203.5 | REPORT |
| cholesky | 2 | - | - | - | 4026 | 342.7 | 247.4 | 95.4 | 0.4 | FAIL |
| cholesky | 8 | - | - | - | 2402 | 520.1 | 415.5 | 104.8 | 0.7 | REPORT |
| cholesky | 32 | - | - | - | 463 | 2079.2 | 2166.6 | -90.3 | 4.8 | REPORT |
| eigh | 10 | f64 | 1 | seq | 179 | 5829.1 | 5550.1 | 281.0 | 3.9 | REPORT |
| eigh | 10 | c64 | 1 | seq | 115 | 8776.1 | 8620.8 | 153.3 | 11.4 | REPORT |
| eigh | 20 | f64 | 1 | seq | 54 | 18748.0 | 18456.1 | 299.5 | 15.4 | REPORT |
| eigh | 20 | c64 | 1 | seq | 32 | 30540.6 | 30493.0 | 61.7 | 22.8 | REPORT |
| eigh | 40 | f64 | 1 | seq | 22 | 45077.5 | 44785.4 | 298.0 | 43.6 | REPORT |
| eigh | 40 | c64 | 1 | seq | 9 | 101563.4 | 101107.4 | 460.5 | 77.1 | REPORT |
| eigh | 60 | f64 | 1 | seq | 9 | 106273.9 | 105898.3 | 435.6 | 418.2 | REPORT |
| eigh | 60 | c64 | 1 | seq | 5 | 210994.4 | 210549.4 | 409.0 | 131.0 | REPORT |
| eigh | 10 | f64 | 2 | team-kept | 175 | 5853.2 | 5596.9 | 257.7 | 3.3 | REPORT |
| eigh | 10 | c64 | 2 | team-kept | 115 | 8887.3 | 8629.0 | 255.9 | 4.2 | REPORT |
| eigh | 20 | f64 | 2 | team-kept | 53 | 18581.9 | 18353.2 | 236.4 | 15.5 | REPORT |
| eigh | 20 | c64 | 2 | team-kept | 32 | 30670.0 | 30490.8 | 178.1 | 25.9 | REPORT |
| eigh | 40 | f64 | 2 | team-kept | 22 | 44904.5 | 44760.6 | 143.6 | 23.6 | REPORT |
| eigh | 40 | c64 | 2 | team-kept | 9 | 101191.3 | 101259.1 | -64.5 | 81.6 | REPORT |
| eigh | 60 | f64 | 2 | team-kept | 10 | 102046.8 | 101717.3 | 317.5 | 324.5 | REPORT |
| eigh | 60 | c64 | 2 | team-kept | 5 | 209721.5 | 209675.4 | 24.0 | 129.0 | REPORT |
| eigh | 10 | f64 | 2 | token-per-call | 174 | 5931.1 | 5696.1 | 234.8 | 5.0 | REPORT |
| eigh | 10 | c64 | 2 | token-per-call | 115 | 8835.7 | 8679.4 | 157.8 | 7.5 | REPORT |
| eigh | 20 | f64 | 2 | token-per-call | 54 | 18683.9 | 18422.6 | 265.4 | 17.1 | REPORT |
| eigh | 20 | c64 | 2 | token-per-call | 32 | 30780.8 | 30548.3 | 240.0 | 37.8 | REPORT |
| eigh | 40 | f64 | 2 | token-per-call | 22 | 45034.5 | 44965.0 | 57.3 | 46.4 | REPORT |
| eigh | 40 | c64 | 2 | token-per-call | 9 | 101235.7 | 100929.1 | 335.0 | 111.1 | REPORT |
| eigh | 60 | f64 | 2 | token-per-call | 9 | 106921.1 | 106498.3 | 369.4 | 371.7 | REPORT |
| eigh | 60 | c64 | 2 | token-per-call | 5 | 210531.4 | 210353.4 | 143.0 | 196.0 | REPORT |
| eigh | 10 | f64 | 4 | team-kept | 174 | 6011.9 | 5697.1 | 310.4 | 2.9 | REPORT |
| eigh | 10 | c64 | 4 | team-kept | 115 | 8859.4 | 8636.6 | 222.3 | 5.6 | REPORT |
| eigh | 20 | f64 | 4 | team-kept | 53 | 18639.9 | 18396.1 | 227.8 | 21.0 | REPORT |
| eigh | 20 | c64 | 4 | team-kept | 32 | 30743.6 | 30679.0 | 58.9 | 37.3 | REPORT |
| eigh | 40 | f64 | 4 | team-kept | 22 | 45266.1 | 45007.5 | 247.3 | 33.6 | REPORT |
| eigh | 40 | c64 | 4 | team-kept | 9 | 101523.4 | 101152.4 | 410.1 | 71.6 | REPORT |
| eigh | 60 | f64 | 4 | team-kept | 9 | 106036.1 | 106037.8 | -126.1 | 353.8 | REPORT |
| eigh | 60 | c64 | 4 | team-kept | 5 | 210088.4 | 211543.3 | -1355.0 | 155.9 | REPORT |
| eigh | 10 | f64 | 4 | token-per-call | 172 | 5940.3 | 5696.7 | 243.9 | 3.5 | REPORT |
| eigh | 10 | c64 | 4 | token-per-call | 114 | 8882.6 | 8747.4 | 139.7 | 7.4 | REPORT |
| eigh | 20 | f64 | 4 | token-per-call | 53 | 18668.4 | 18478.8 | 201.0 | 20.4 | REPORT |
| eigh | 20 | c64 | 4 | token-per-call | 32 | 30876.5 | 30723.2 | 142.6 | 18.0 | REPORT |
| eigh | 40 | f64 | 4 | token-per-call | 22 | 45011.8 | 44901.1 | 130.7 | 35.7 | REPORT |
| eigh | 40 | c64 | 4 | token-per-call | 9 | 101329.6 | 101285.1 | 48.8 | 96.0 | REPORT |
| eigh | 60 | f64 | 4 | token-per-call | 9 | 103902.8 | 103814.4 | 372.2 | 402.8 | REPORT |
| eigh | 60 | c64 | 4 | token-per-call | 5 | 210730.4 | 210452.4 | 295.0 | 151.0 | REPORT |

## contraction (60 rows)

Run env: env_arm=plain (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, BLIS_NUM_THREADS, RAYON_NUM_THREADS, NUMEXPR_NUM_THREADS: not set by the script; this pre-p442.2 run did not record SET/UNSET); job=10858 A-p430.3-t14-threaded; cpus_per_task=4; Slurm OverSubscribe=EXCLUSIVE gives the whole-node cpuset (nproc and Cpus_allowed_list were not recorded in this pre-p442.2 run); pin=taskset -c 0-3.

| shape/case | dtype/bare | threads | baseline | reps | ours_ns | bare_ns | diff_ns | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2x2 | plan | - | - | 2000 | 234.00 | 126.48 | 107.22 | FAIL |
| 2x2 | one_item | - | - | 2000 | 234.88 | 16.80 | 218.07 | REPORT |
| 4x4 | plan | - | - | 1000 | 249.28 | 142.01 | 106.81 | REPORT |
| 4x4 | one_item | - | - | 1000 | 254.07 | 22.88 | 231.18 | REPORT |
| 8x8 | plan | - | - | 500 | 416.79 | 267.77 | 148.58 | REPORT |
| 8x8 | one_item | - | - | 500 | 414.17 | 127.02 | 286.91 | REPORT |
| 16x16 | plan | - | - | 200 | 501.99 | 359.54 | 145.45 | REPORT |
| 16x16 | one_item | - | - | 200 | 510.49 | 207.90 | 302.09 | REPORT |
| alt_2x2_3x2 | plan | - | - | 1000 | 393.17 | 193.85 | 199.71 | REPORT |
| alt_2x2_3x2 | one_item | - | - | 1000 | 393.31 | 64.62 | 328.51 | REPORT |
| 2x2 | plan | - | - | 2000 | 234.00 | 126.48 | 107.22 | FAIL |
| 2x2 | one_item | - | - | 2000 | 234.88 | 16.80 | 218.07 | REPORT |
| 4x4 | plan | - | - | 1000 | 249.28 | 142.01 | 106.81 | REPORT |
| 4x4 | one_item | - | - | 1000 | 254.07 | 22.88 | 231.18 | REPORT |
| 8x8 | plan | - | - | 500 | 416.79 | 267.77 | 148.58 | REPORT |
| 8x8 | one_item | - | - | 500 | 414.17 | 127.02 | 286.91 | REPORT |
| 16x16 | plan | - | - | 200 | 501.99 | 359.54 | 145.45 | REPORT |
| 16x16 | one_item | - | - | 200 | 510.49 | 207.90 | 302.09 | REPORT |
| alt_2x2_3x2 | plan | - | - | 1000 | 393.17 | 193.85 | 199.71 | REPORT |
| alt_2x2_3x2 | one_item | - | - | 1000 | 393.31 | 64.62 | 328.51 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 1 | seq | 100 | 1059.97 | 711.58 | 349.18 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 1 | seq | 96 | 1214.24 | 754.25 | 460.50 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 1 | seq | 128 | 1520.19 | 1095.44 | 419.84 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 1 | seq | 100 | 2437.73 | 2132.43 | 306.88 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 1 | seq | 96 | 2609.71 | 2240.66 | 371.85 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 1 | seq | 128 | 2946.94 | 2635.23 | 311.72 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 1 | seq | 100 | 3597.69 | 3024.20 | 576.39 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 1 | seq | 100 | 131045.19 | 130869.70 | 155.69 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 2 | team-kept | 100 | 1126.67 | 799.37 | 329.58 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 2 | team-kept | 96 | 1271.62 | 855.18 | 417.27 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 2 | team-kept | 128 | 1519.55 | 1143.95 | 376.23 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 2 | team-kept | 100 | 5113.54 | 1629.65 | 3483.89 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 2 | team-kept | 96 | 5274.31 | 1687.66 | 3586.86 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 2 | team-kept | 128 | 5711.93 | 2158.99 | 3546.22 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 2 | team-kept | 100 | 7465.87 | 3642.29 | 3821.78 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 2 | team-kept | 100 | 106979.55 | 72664.62 | 34279.72 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 2 | token-per-call | 100 | 1145.77 | 5339.33 | -4190.36 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 2 | token-per-call | 96 | 1295.79 | 5422.32 | -4096.96 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 2 | token-per-call | 128 | 1596.75 | 5739.20 | -4121.35 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 2 | token-per-call | 100 | 5120.44 | 6249.31 | -986.76 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 2 | token-per-call | 96 | 5328.38 | 6415.62 | -1016.10 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 2 | token-per-call | 128 | 5632.40 | 6722.76 | -1016.30 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 2 | token-per-call | 100 | 7405.67 | 8325.74 | -898.67 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 2 | token-per-call | 100 | 107482.63 | 79763.50 | 27838.62 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 4 | team-kept | 100 | 1197.06 | 828.18 | 367.78 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 4 | team-kept | 96 | 1317.88 | 861.44 | 461.96 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 4 | team-kept | 128 | 1570.73 | 1160.12 | 422.95 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 4 | team-kept | 100 | 5003.25 | 1444.95 | 3557.19 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 4 | team-kept | 96 | 5134.11 | 1506.52 | 3630.41 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 4 | team-kept | 128 | 5453.42 | 1906.20 | 3546.45 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 4 | team-kept | 100 | 8355.63 | 3839.58 | 4510.15 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 4 | team-kept | 100 | 64040.89 | 41495.29 | 22561.69 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | f64 | 4 | token-per-call | 100 | 1170.46 | 6124.11 | -4954.65 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | f64 | 4 | token-per-call | 96 | 1302.56 | 6432.93 | -4999.64 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | f64 | 4 | token-per-call | 128 | 1622.84 | 6621.59 | -4953.35 | REPORT |
| matmul m=400 k=12 n=4 shapes=1 | c64 | 4 | token-per-call | 100 | 4951.84 | 6855.29 | -1888.55 | REPORT |
| matmul m=400 k=12 n=4 shapes=8 | c64 | 4 | token-per-call | 96 | 5151.50 | 7005.41 | -1821.10 | REPORT |
| matmul m=400 k=12 n=4 shapes=64 | c64 | 4 | token-per-call | 128 | 5450.61 | 8466.22 | -3009.91 | REPORT |
| dot_general A^H B A=400x12 B=400x4 | c64 | 4 | token-per-call | 100 | 8502.24 | 12719.10 | -4133.17 | REPORT |
| dot_general A^H B A=400x60 B=400x60 | c64 | 4 | token-per-call | 100 | 66072.83 | 49798.04 | 16441.59 | REPORT |

## Files

- `results/*.log` — raw harness logs (SUMMARY + RAW lines).
- `logs/build.log`, `logs/run-1t.log`, `logs/run-threaded.log` — sanitized Slurm stdout (`~/work/...` paths).
- `scripts/build.sh`, `scripts/run-1t.sh`, `scripts/run-threaded.sh` — Slurm scripts.
- `scripts/record_meta.py`, `scripts/harvest.py`, `scripts/benchmark_host_idle.sh` — per-launch meta recorder, table harvester, and 3 s idle gate.
- `results/meta/*.meta.txt`, `logs/build.meta.txt` — per-launch meta records (written by future runs).
- `jobs.tsv`, `events.log` — Slurm accounting / status records.
- `table.md` — exact copy of this `README.md`.
