# `73fc10b7f65937b48c4ef5fe9064e161f65ab0ba`: dlinalg-rs eigensolver measurement on EVO-X2 (p296.1, dlinalg-rs#14)

- **Measured `dlinalg-rs` revision (40-hex):** `73fc10b7f65937b48c4ef5fe9064e161f65ab0ba` (`dlinalg-rs` `main` `715aa87b` is 1 commit ahead, a `#[cfg(test)]` test-only commit).
- **Probe / harness revisions (40-hex):** `65b8868a232d29545d55e1edb6e2ad79edaff9d6` for pilot job `4164`, and `6a6f1d403870ea1b09a3736f9e8991c144603cd5` for grid jobs `4189`–`4222`. `probes/dlinalg-eigensolver/` and its `Cargo.lock` are identical between the two commits, and all 35 cells ran the exact same release binary (`binary_sha256=aee235840a4868a65c959f9bc793b76a19aba4eadd832334120e989a02011dfd`, `repo_dirty=0`).
- **Host and isolation:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395 w/ Radeon 8060S, 16 physical cores, SMT off, `nproc_all=16`, `alloc_cpus=0-15`, `nproc=12` inside the allocation), Slurm `partition=perf`, `--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive`.
- **Power state & clocks:** `boost=0` (per-cpu, 16 CPUs; `whole_host=0`), `scaling_max_freq=3000000` (3000 MHz cap, 16 CPUs), `governor=performance` (16 CPUs) verified before and after every job (`verify_evo2_host`, `verify_evo2_power_state`) plus the idle gate on measured CPUs. Across the 34 grid cells (`4189`–`4222`): `mhz_max` `2932.4`–`2996.9` MHz, `mhz_median` `2483.8`–`2986.3` MHz, `mhz_min` `2120.1`–`2972.0` MHz; pilot (`4164`): `2245.1 / 2594.9 / 2944.6` MHz (min / median / max).
- **Toolchain:** `rustc 1.100.0 (0ef1bc386 2026-11-09)` (LLVM 23.1.5), `cargo 1.100.0 (3acc79c0c 2026-11-05)`.
- **Jobs and counts:** **35 measured cells** (`4164` pilot + `4189`–`4222` 34-cell grid), **35/35** `rc=0`, **693 data rows total** (`22` pilot + `671` grid: 27 cells × 11 stages × 2 repeats = `594` rows at `n=256`/`512`, plus 7 cells × 11 stages × 1 repeat = `77` rows at `n=1024`), **693/693** `ok=1` and `info=0`, **189/189** full-solver rows (`standard_full`, `generalized_full`, `generalized_factorized_full`) `verify=pass` (504/504 individual-stage rows `verify=n/a`).

Quiet-host measurement of the `dlinalg-rs` Hermitian eigensolver (standard and
generalized) and its individual stages, recorded for `tensor4all/dlinalg-rs#14`.

## Committed artifacts

Copied from `~/work/p296.1-dlinalg-eigensolver/` on `EVO-X2`:

- `jobs.tsv` — Slurm submission manifest for pilot `4164` and grid jobs `4189`–`4222` (35 jobs).
- `events.log` — per-job exit code (`rc=0` for all 35 jobs) and probe wall-time log.
- `logs/<cell>.<job_id>.log` — Slurm job logs for all 35 jobs (including pre- and post-run host/power-state checks).
- `results/<cell>-<job_id>/` — per-cell `meta.txt`, `rows.tsv`, `rows.csv`, `mhz_samples.tsv`, and `probe.stderr` for all 35 cells (`pilot-4164` and the 34 grid cells `4189`–`4222`).
- `cells.tsv`, `job.sbatch`, `submit.sh` — grid definition and Slurm submission/runner scripts.

## Time limit derivation

The pilot job `4164` had wall time **64 s** (57.92 s cold release build + about
1 s probe). 64 s + 10 % = 70.4 s, rounded up to the next minute = **00:02:00**.
Every grid cell uses `--time=00:02:00`. Later cells reuse the target directory
built by the first job, so their probe wall time (`1`–`7` s) is far below the
limit; a cell that nevertheless reaches the limit is recorded as cut, not
silently repeated.

## Chaining and submission

Each cell is dry-run first, then submitted as its own `sbatch --exclusive` job.
The 34 grid cells (`4189`–`4222`) are chained in one submission with
`--dependency=afterany:<previous job>` (never `afterok`), so a refused or
failed cell does not stop the rest.

## Pilot (accepted; not repeated)

Job `4164`, cell `pilot`: `n=256`, `tile=64`, `band=64`, grid `1x1`,
`threads=4`, `repeats=2`, `warmup=1`, all 11 stages, `verify=pass` on
`standard_full`, `generalized_full` and `generalized_factorized_full`, 22 data
rows (23 lines including header). The measured MHz dipped to `2245.1` MHz over
the ~1 s probe (median `2594.9` MHz, max `2944.6` MHz); noted here and not
rerun. This cell is the `n=256`, 1 rank × 4 threads point of the strong-scaling
row set.

## Grid (34 cells + pilot = 35 measured cells)

All grid cells run the 11 stages (`reduction_to_band`,
`band_to_tridiagonal`, `tridiagonal_eigen`, `bt_band_to_tridiag`,
`bt_reduction_to_band`, `standard_full`, `cholesky`, `gen_to_std`,
`solve_lower_adjoint`, `generalized_full`,
`generalized_factorized_full`) with verification enabled. `tile=64`, `band=64`
and default bulge blocks unless stated otherwise.

### Strong scaling (`scale-n{256,512,1024}-r{...}`)

- Matrix orders `n=256`, `512`, `1024`.
- Process grids / threads per rank: `1x1` with 1, 4, 8 and 16 threads (one
  rank), `2x2` with 1 and 4 threads per rank (4 ranks, 4 and 16 cores), and
  `4x4` with 1 thread per rank (16 ranks, 16 cores). The `n=256`, `1x1`, 4
  threads point is pilot job `4164`.
- `n=256` and `n=512`: `warmup=1`, `repeats=2`. `n=1024`: `warmup=1`,
  `repeats=1` to stay well inside the 2-minute cell limit.

### Tile size and band width (`tile-n512-t{T}-b{B}`)

At `n=512`, `1x1`, 4 threads, `warmup=1`, `repeats=2`:
`(tile, band)` = `(32,32)`, `(64,32)`, `(128,32)`, `(128,64)`, `(128,128)`,
`(256,128)`, `(256,256)`. Baseline `(64,64)` is `scale-n512-r1t4`.

### Bulge-chasing block width (`bulge-n512-...`)

At `n=512`, `tile=64`, `band=64`, `warmup=1`, `repeats=2`:

- `1x1`, 4 threads: `chunk` = 64, 128, 512. Baseline default chunk is 256
  (`scale-n512-r1t4`).
- `2x2`, 4 threads per rank: `(chunk, distributed)` = `(128,128)`,
  `(64,128)`, `(64,64)`, `(256,256)`. Baseline default distributed is 8192
  (`scale-n512-r4t4`), which keeps all chunks on rank 0 at this order.

## Completed cells (jobs `4164`, `4189`–`4222`)

Median `wall_ms` across repeats is shown for the three full-solver stages
(exact single-repeat values at `n=1024`). All 35 cells exited `rc=0`, all 693
data rows have `ok=1` and `info=0`, and all 189 full-solver rows have
`verify=pass`.

| job | cell | n | tile/band | grid | threads | repeats | rows | wall_s | rc | MHz min / med / max | standard_full (ms) | generalized_full (ms) | gen_factorized (ms) |
| ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 4164 | `pilot` | 256 | 64/64 | 1x1 | 4 | 2 | 22 | 1 | 0 | 2245.1 / 2594.9 / 2944.6 | 26.753 | 27.523 | 27.266 |
| 4189 | `scale-n256-r1t1` | 256 | 64/64 | 1x1 | 1 | 2 | 22 | 2 | 0 | 2971.8 / 2978.0 / 2980.3 | 29.498 | 30.892 | 30.605 |
| 4190 | `scale-n256-r1t8` | 256 | 64/64 | 1x1 | 8 | 2 | 22 | 1 | 0 | 2120.1 / 2526.2 / 2932.4 | 27.245 | 28.851 | 28.564 |
| 4191 | `scale-n256-r1t16` | 256 | 64/64 | 1x1 | 16 | 2 | 22 | 1 | 0 | 2311.1 / 2986.3 / 2986.9 | 35.381 | 40.281 | 38.888 |
| 4192 | `scale-n256-r4t1` | 256 | 64/64 | 2x2 | 1 | 2 | 22 | 1 | 0 | 2245.6 / 2601.8 / 2958.0 | 28.810 | 29.584 | 29.575 |
| 4193 | `scale-n256-r4t4` | 256 | 64/64 | 2x2 | 4 | 2 | 22 | 1 | 0 | 2605.7 / 2858.6 / 2987.1 | 41.713 | 30.662 | 30.440 |
| 4194 | `scale-n256-r16t1` | 256 | 64/64 | 4x4 | 1 | 2 | 22 | 2 | 0 | 2970.2 / 2980.3 / 2986.0 | 50.497 | 61.891 | 37.697 |
| 4195 | `scale-n512-r1t1` | 512 | 64/64 | 1x1 | 1 | 2 | 22 | 3 | 0 | 2972.0 / 2979.6 / 2982.5 | 142.097 | 151.907 | 150.500 |
| 4196 | `scale-n512-r1t4` | 512 | 64/64 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2245.0 / 2970.7 / 2983.6 | 124.501 | 128.498 | 127.631 |
| 4197 | `scale-n512-r1t8` | 512 | 64/64 | 1x1 | 8 | 2 | 22 | 3 | 0 | 2122.5 / 2976.5 / 2986.4 | 124.346 | 130.227 | 129.220 |
| 4198 | `scale-n512-r1t16` | 512 | 64/64 | 1x1 | 16 | 2 | 22 | 3 | 0 | 2246.5 / 2965.9 / 2985.6 | 160.893 | 183.543 | 179.604 |
| 4199 | `scale-n512-r4t1` | 512 | 64/64 | 2x2 | 1 | 2 | 22 | 3 | 0 | 2244.4 / 2963.2 / 2971.6 | 130.370 | 134.904 | 133.933 |
| 4200 | `scale-n512-r4t4` | 512 | 64/64 | 2x2 | 4 | 2 | 22 | 3 | 0 | 2421.0 / 2667.9 / 2984.5 | 127.003 | 131.147 | 130.118 |
| 4201 | `scale-n512-r16t1` | 512 | 64/64 | 4x4 | 1 | 2 | 22 | 3 | 0 | 2769.6 / 2964.9 / 2985.0 | 128.981 | 132.767 | 132.053 |
| 4202 | `scale-n1024-r1t1` | 1024 | 64/64 | 1x1 | 1 | 1 | 11 | 7 | 0 | 2966.4 / 2979.6 / 2982.8 | 678.522 | 736.063 | 726.564 |
| 4203 | `scale-n1024-r1t4` | 1024 | 64/64 | 1x1 | 4 | 1 | 11 | 5 | 0 | 2243.0 / 2968.5 / 2988.2 | 439.175 | 463.069 | 457.981 |
| 4204 | `scale-n1024-r1t8` | 1024 | 64/64 | 1x1 | 8 | 1 | 11 | 5 | 0 | 2123.1 / 2960.6 / 2996.9 | 437.807 | 474.929 | 467.341 |
| 4205 | `scale-n1024-r1t16` | 1024 | 64/64 | 1x1 | 16 | 1 | 11 | 7 | 0 | 2247.3 / 2964.7 / 2991.5 | 610.978 | 734.754 | 706.414 |
| 4206 | `scale-n1024-r4t1` | 1024 | 64/64 | 2x2 | 1 | 1 | 11 | 6 | 0 | 2244.3 / 2965.3 / 2979.6 | 580.064 | 602.596 | 599.692 |
| 4207 | `scale-n1024-r4t4` | 1024 | 64/64 | 2x2 | 4 | 1 | 11 | 5 | 0 | 2421.1 / 2483.8 / 2982.0 | 438.552 | 452.734 | 448.283 |
| 4208 | `scale-n1024-r16t1` | 1024 | 64/64 | 4x4 | 1 | 1 | 11 | 6 | 0 | 2955.6 / 2967.7 / 2989.8 | 537.893 | 550.175 | 548.421 |
| 4209 | `tile-n512-t32-b32` | 512 | 32/32 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2243.9 / 2966.4 / 2969.2 | 114.100 | 133.631 | 130.695 |
| 4210 | `tile-n512-t64-b32` | 512 | 64/32 | 1x1 | 4 | 2 | 22 | 2 | 0 | 2244.8 / 2967.3 / 2981.2 | 123.852 | 127.627 | 126.622 |
| 4211 | `tile-n512-t128-b32` | 512 | 128/32 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2244.3 / 2967.2 / 2986.3 | 178.945 | 182.998 | 181.326 |
| 4212 | `tile-n512-t128-b64` | 512 | 128/64 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2246.7 / 2967.7 / 2984.0 | 179.684 | 182.811 | 182.043 |
| 4213 | `tile-n512-t128-b128` | 512 | 128/128 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2244.7 / 2967.4 / 2983.9 | 179.175 | 183.222 | 182.178 |
| 4214 | `tile-n512-t256-b128` | 512 | 256/128 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2245.3 / 2967.6 / 2974.3 | 180.296 | 187.473 | 186.269 |
| 4215 | `tile-n512-t256-b256` | 512 | 256/256 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2246.4 / 2968.5 / 2979.5 | 180.590 | 187.643 | 186.567 |
| 4216 | `bulge-n512-c64` | 512 | 64/64 | 1x1 | 4 | 2 | 22 | 2 | 0 | 2246.6 / 2969.3 / 2988.2 | 123.825 | 127.710 | 127.169 |
| 4217 | `bulge-n512-c128` | 512 | 64/64 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2245.2 / 2966.1 / 2982.9 | 124.427 | 127.895 | 127.767 |
| 4218 | `bulge-n512-c512` | 512 | 64/64 | 1x1 | 4 | 2 | 22 | 3 | 0 | 2241.8 / 2966.5 / 2982.7 | 123.889 | 128.579 | 127.620 |
| 4219 | `bulge-n512-r4t4-c128-d128` | 512 | 64/64 | 2x2 | 4 | 2 | 22 | 3 | 0 | 2422.7 / 2550.4 / 2986.1 | 126.876 | 130.221 | 129.498 |
| 4220 | `bulge-n512-r4t4-c64-d128` | 512 | 64/64 | 2x2 | 4 | 2 | 22 | 3 | 0 | 2421.3 / 2825.9 / 2991.4 | 126.844 | 130.867 | 129.742 |
| 4221 | `bulge-n512-r4t4-c64-d64` | 512 | 64/64 | 2x2 | 4 | 2 | 22 | 3 | 0 | 2427.7 / 2680.8 / 2988.4 | 126.451 | 136.942 | 129.956 |
| 4222 | `bulge-n512-r4t4-c256-d256` | 512 | 64/64 | 2x2 | 4 | 2 | 22 | 3 | 0 | 2422.6 / 2791.2 / 2985.5 | 127.526 | 130.853 | 130.243 |

## Scope not covered by this probe

The current probe is `f64` only (it asserts `dtype == "f64"`), so `f32`, `c32`
and `c64` rows from issue #14 are not in this record. External reference
libraries (ScaLAPACK, ELPA, DLA-Future) are not run. The dedicated-coordinator
versus shared-coordinator comparison has no probe switch (`multi_rank` is set
automatically for grids larger than `1x1`). Copy, queue-lock and idle-worker
times are not timed directly; rows carry the exposed task/expansion/comm/gang/
participant/peak-outer counts, `team_refused`, `overlapped_steps`,
`concurrent_steps`, and `cpu_ms_sum` beside `wall_ms`.
