# p460.1 — tlinalg-rs#179 before/after rows (4T and 8T, evo2)

Six-row `cpu/public_api` probe for `tensor4all/tlinalg-rs#179` at 4 and 8
threads on `EVO-X2` (evo2): three frozen `1024x1024` `f64` rows (`lu`, `det`,
`slogdet`), one frozen batched triangular solve, and two added guards
(`batched_lu`, `batched_qr` at `1024x2x2`). Three ABBA rounds per cell give six
launches per side per row (12 rows, 144 raw launch rows total).

## Revisions (full 40-hex)

- **BEFORE (`tlinalg-rs` main):** `69ee0af189227e166d4b3cd72615d53b2ad32e18`
- **AFTER (`tlinalg-rs#179` head):** `35833c16f57775bd9e72321900488d13c0ff7de3`
- **tenferro-rs pin:** `e28b504c99660ccd70c4de75fd2aa16b11958847`
- **tenferro-sci-rs pin:** `50d51c00bcb2fad2f39cae63442c1686976bd556`
- **Harness:** `tensor4all/tenferro-benchmark` `5801b6a7` (`Cargo.toml`,
  `Cargo.lock` and `src/bin/benchmark_cpu_public_api.rs` unchanged from the
  p455.3 staging `7b7a6c66`).
- Resolved dependencies: `colmat 0.37.2`, `strided-view 0.19.7`,
  `threadteam 0.7.6`, `tcontract-exec 0.18.1`, `tlinalg 0.17.2` (path patch).
  `Cargo.lock` sha256 is identical in both arms:
  `e56a5f7f58e92fa8f01052b4002d9842923e8bf1e4d1d85a53637567783a6991`.
- Binary sha256: before
  `50bf58ac3a58b287edaddecf93c954532aff1f7ba7e539b41d21c2886b79a189`, after
  `6d30ac63f30ef605479799088b63771813b635830e7b5302184360fde8951ab1`.

Build provenance is in `logs/provenance.txt` (`rustc 1.100.1 (20ddd0171
2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, build command `cargo
build --release --locked -j4 --no-default-features --features native --bin
benchmark_cpu_public_api`).

## Host, jobs and protocol

- **Host:** `EVO-X2` (evo2; AMD Ryzen AI MAX+ 395 w/ Radeon 8060S), Slurm
  allocation `nproc=16` / `nproc_all=16`, `cpus_allowed_list=0-15`, partition
  `perf`, `--exclusive`, 16 CPUs, 29000M.
- **Jobs:** `11536` (`A-p460.1-tlinalg179-t4`, 4T, 3 ABBA rounds = 12 launches,
  42 s) and `11537` (`A-p460.1-tlinalg179-t8`, 8T, `afterany:11536`, 12
  launches, 41 s), both `00:30:00` limit, nice `13000`. Both jobs exited `rc=0`
  (`events.log`) and logged `CELL_JOB_OK`; Slurm accounting is disabled on evo2,
  so `jobs.tsv` keeps the submission record and the outcome comes from
  `events.log` and the cell logs.
- **Pins / observers:** 4T pinned to `0-3` with observer CPU `4`; 8T pinned to
  `0-7` with observer CPU `8`.
- **Ordering:** 3 ABBA rounds (`before, after, after, before`) per cell, 6
  launches per side per row; 24 `rows-t*.tsv` files, 144 raw rows, 12 summary
  rows, 0 missing, 0 non-`ok`, all timings finite.
- **Power / frequency:** `boost=0`, `governor=performance`,
  `scaling_max_freq=3000000` on all 16 CPUs before and after each job. Summary
  MHz medians: 4T `2980.6` (before) / `2976.0` (after), 8T `2992.8` / `2983.8`;
  raw `mhz_median` ranges 4T `2980.3-2981.3` / `2974.6-2977.1`, 8T
  `2989.6-2995.8` / `2981.2-2986.7`. 126 of 144 raw rows record a `mhz_min` of
  `2000.0` (1 ms sampler reading the `cpu0` idle floor, as documented in
  p442.3/p455.3).
- **Harvest command:** `python3 scripts/harvest.py --results results --rows
  scripts/rows.csv --out-prefix harvested-11536-11537 --launches-per-side 6`.

## Cell result

Before/after medians over 6 launches per arm (`before` = `69ee0af1`, `after` =
`35833c16`):

| threads | case | dtype | shape | before ms | after ms | ratio (after/before) | delta % | before ok | after ok | before MHz | after MHz |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | `lu` | `f64` | `1024x1024` | 6.715 | 4.875 | 0.725936 | -27.406 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| 4 | `det` | `f64` | `1024x1024` | 6.740 | 4.908 | 0.728303 | -27.170 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| 4 | `slogdet` | `f64` | `1024x1024` | 6.718 | 4.882 | 0.726684 | -27.332 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| 4 | `batched_triangular_solve` | `f64` | `1024x2x2,rhs=1` | 0.039928 | 0.036189 | 0.906345 | -9.365 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| 4 | `batched_lu` | `f64` | `1024x2x2` | 0.113497 | 0.112571 | 0.991846 | -0.815 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| 4 | `batched_qr` | `f64` | `1024x2x2` | 0.238923 | 0.232783 | 0.974303 | -2.570 | 6/6 | 6/6 | 2980.6 | 2976.0 |
| 8 | `lu` | `f64` | `1024x1024` | 5.617 | 3.788 | 0.674442 | -32.556 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| 8 | `det` | `f64` | `1024x1024` | 5.654 | 3.858 | 0.682265 | -31.774 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| 8 | `slogdet` | `f64` | `1024x1024` | 5.637 | 3.814 | 0.676569 | -32.343 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| 8 | `batched_triangular_solve` | `f64` | `1024x2x2,rhs=1` | 0.040084 | 0.036359 | 0.907081 | -9.292 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| 8 | `batched_lu` | `f64` | `1024x2x2` | 0.112102 | 0.112847 | 1.006641 | +0.664 | 6/6 | 6/6 | 2992.8 | 2983.8 |
| 8 | `batched_qr` | `f64` | `1024x2x2` | 0.238598 | 0.238633 | 1.000147 | +0.015 | 6/6 | 6/6 | 2992.8 | 2983.8 |

Per-row launch ranges are in `harvested-11536-11537-summary.tsv`. The two
added guards (`batched_lu`, `batched_qr`) have no frozen baseline in
`scripts/rows.csv`; their ratios are computed from the measured before/after
medians and stay in `0.974-1.007`.

## Files

- `harvested-11536-11537-rows.tsv` — 144 raw launch rows from 24
  `rows-t*.tsv` files.
- `harvested-11536-11537-summary.tsv` — 12 paired summary rows (medians,
  min/max, launch counts, MHz).
- `harvested-11536-11537-table.md` — full Markdown table.
- `logs/cell-t4.11536.log`, `logs/cell-t8.11537.log` — sanitized Slurm cell
  logs (`$WORKDIR` in place of the evo2 home path), plus
  `logs/provenance.txt`.
- `jobs.tsv`, `events.log` — submission record and completion events.
- `scripts/`, `harness/`, `bin/{before,after}/*.sha256` — cell scripts, idle
  gate/power harness and binary checksums used by jobs 11536/11537.
