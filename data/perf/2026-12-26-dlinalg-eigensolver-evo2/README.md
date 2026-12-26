# dlinalg-rs eigensolver measurement on EVO-X2 (p296.1, dlinalg-rs#14)

Quiet-host measurement of the dlinalg-rs Hermitian eigensolver (standard and
generalized) and its individual stages, recorded for tensor4all/dlinalg-rs#14.

## Revisions

- `revision_dlinalg=73fc10b7f65937b48c4ef5fe9064e161f65ab0ba`
- `revision_probe=65b8868a232d29545d55e1edb6e2ad79edaff9d6` for the pilot cell
  (job 4164). The probe source and `Cargo.lock` are unchanged in the later
  record/grid commits, so every grid row also records the same probe source;
  each row carries the exact `revision_probe` of the commit that ran it.

## Host and isolation

- Host: `EVO-X2` (AMD Ryzen AI MAX+ 395, 16 physical cores, SMT off).
- Slurm partition `perf`, `--nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M
  --exclusive`, one cell per `sbatch --exclusive` job.
- Host/power checks (`scripts/evo2/run.sbatch`, `verify_evo2_host`,
  `verify_evo2_power_state`: boost off, performance governor, 3000 MHz cap) and
  the idle gate on the measured CPUs run inside every job before timing.
- `nproc=12` while `nproc --all=16` inside the 16-CPU allocation
  (`alloc_cpus=0-15`); every row records `host`, `nproc_all=16`,
  `measured_cpus`, and `mhz_min`/`mhz_median`/`mhz_max` per row.
- Results and raw logs stay under `~/work/p296.1-dlinalg-eigensolver/` on
  EVO-X2; the committed `results/<cell>-<job_id>/` directories are copies of
  each cell's `meta.txt`, `rows.tsv` and `rows.csv`.

## Time limit derivation

The pilot job 4164 had wall time **64 s** (57.92 s cold release build + about
1 s probe). 64 s + 10 % = 70.4 s, rounded up to the next minute = **00:02:00**.
Every grid cell uses `--time=00:02:00`. Later cells reuse the target directory
built by the first job, so their probe wall time is far below the limit; a cell
that nevertheless reaches the limit is recorded as cut, not silently repeated.

## Chaining and submission

Each cell is dry-run first, then submitted as its own `sbatch --exclusive` job.
The 34 grid cells are chained in one submission with
`--dependency=afterany:<previous job>` (never `afterok`), so a refused or
failed cell does not stop the rest.

## Pilot (accepted; not repeated)

Job `4164`, cell `pilot`: `n=256`, `tile=64`, `band=64`, grid `1x1`,
`threads=4`, `repeats=2`, `warmup=1`, all 11 stages, `verify=pass` on
`standard_full`, `generalized_full` and `generalized_factorized_full`, 23 data
rows. The measured MHz dipped to 2245.1 MHz over the ~1 s probe (median
2594.9 MHz, max 2944.6 MHz); noted here and not rerun. This cell is the
`n=256`, 1 rank x 4 threads point of the strong-scaling row set.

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
  threads point is pilot job 4164.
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

## Scope not covered by this probe

The current probe is `f64` only (it asserts `dtype == "f64"`), so `f32`, `c32`
and `c64` rows from issue #14 are not in this record. External reference
libraries (ScaLAPACK, ELPA, DLA-Future) are not run. The dedicated-coordinator
versus shared-coordinator comparison has no probe switch (`multi_rank` is set
automatically for grids larger than `1x1`). Copy, queue-lock and idle-worker
times are not timed directly; rows carry the exposed task/expansion/comm/gang/
participant/peak-outer counts, `team_refused`, `overlapped_steps`,
`concurrent_steps`, and `cpu_ms_sum` beside `wall_ms`.
