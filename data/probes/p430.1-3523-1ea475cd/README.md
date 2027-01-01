# p430.1 — evo2 tenferro-ops CPU overhead gate for tenferro-rs PR #3523

Quiet-host evo2 measurement of the tenferro-ops CPU-overhead gate rows for
`tensor4all/tenferro-rs` at PR #3523 head `1ea475cd` (AFTER) against base
`4611b2d6` (BEFORE). Three ABBA rounds per suite (6 launches per arm), BEFORE
and AFTER alternating in the same Slurm job.

- **BEFORE (previous_head / base):** `4611b2d66e55ca9e94ad090841f779bd44930402`.
- **AFTER (pr_head):** `1ea475cd3ca248c08965080c89bb9b59553df6fe`.
- **Same-production-code note:** `1ea475cd` is a merge of `7b46d3b6` and
  `4611b2d6`; REST compare `7b46d3b6...1ea475cd` shows no change under
  `crates/tenferro-ops/src`, `crates/tenferro-ops/tests`,
  `crates/tenferro-ops/Cargo.toml`, or `scripts/ci/twin-paths-allowlist.toml`.
  The probe binaries were built from `4611b2d6` (BEFORE) and `1ea475cd`
  (AFTER), as recorded by `scripts/build.sbatch` and `rows.tsv`.
- **Binaries / example sources:** see `build-provenance.tsv` and
  `logs/build-before.10824.log` / `logs/build-after.10825.log`. Toolchain:
  `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`.
  All four timed binaries were built in jobs 10824 (BEFORE) and 10825 (AFTER).
- **Host:** `EVO-X2` (AMD RYZEN AI MAX+ 395 w/ Radeon 8060S), Slurm partition
  `perf`, `--exclusive`, 16 CPUs (`0-15`), 29000M, `nproc` 16, `nproc_all` 16,
  measured CPU 0, observer CPU 8. Every launch `meta.txt` records governor
  `performance`, boost `0`, `scaling_max_freq` `3000000` (3.0 GHz cap).
- **Frequency check:** 24/24 launch records have `rc=0` and `idle_gate: cpus=0
  idle`. Across all 618 harvested rows, `mhz_median` spans 2968.8–2987.1 MHz
  (median 2982.0 MHz) and `mhz_min` spans 2953.0–2985.2 MHz; no row has
  `mhz_median` below 2900 MHz or `mhz_min` below 2500 MHz.
- **Slurm jobs:** all COMPLETED, exit 0:0 in `jobcomp.log`; see `jobs.tsv` and
  `events.log`. Wall-clock times are JST:
  - 10824 `A-p430.1-build-before`, Nice 13000, TimeLimit 00:30:00,
    19:46:26–19:48:44, runtime 00:02:18.
  - 10825 `A-p430.1-build-after`, Nice 13000, TimeLimit 00:30:00,
    19:48:44–19:53:33, runtime 00:04:49.
  - 10826 `A-p430.1-ops-short`, Nice 11500, TimeLimit 00:15:00,
    19:53:33–19:54:13, runtime 00:00:40, `afterok:10824:10825`.
  - 10827 `A-p430.1-contraction-short`, Nice 11500, TimeLimit 00:15:00,
    19:54:15–19:57:56, runtime 00:03:41,
    `afterok:10824:10825,afterany:10826`.

## Gate rule (verbatim from probe README / scripts)

From `scripts/harvest.py` and the harvest table header:

> Gate rows: ops neg n=4 (limit 60 ns), contraction matmul 2x2 bare=plan (limit 60 ns).
> Diff = median of 30 paired block differences (ours - bare); A/A control valid when
> <= max(5 ns, 10% of bare median); INVALID is never PASS.
> slow_gt1/slow_gt3 compare AFTER vs BEFORE on the row's primary metric
> (diff_median_ns for gate rows, ours_median_ns otherwise).

The harness example headers state the same rule: one process, one thread,
release build, baseline target features; 30 balanced blocks per case, order
alternating inside each block; reported difference is the median of the 30
paired per-call differences; A/A control valid when median absolute A/A paired
difference <= `max(5 ns, 10% of the bare median)`, otherwise `INVALID` (never
`PASS`); gate at `neg` n = 4 and at contraction n = 2 (`2x2`, `bare=plan`):
`median(ours - bare) <= 60 ns`. Other rows are report-only.

## Gate results

- **ops `neg n=4` (gate, limit 60 ns): BEFORE FAIL 6/6 → AFTER PASS 6/6.**
  Primary metric is `diff_median_ns`: BEFORE median **184.88 ns**
  (169.88–196.07), AFTER median **8.64 ns** (7.29–16.29), ratio **0.047**
  (-95.3%). A/A valid in all 12 launches.
- **contraction `matmul 2x2 bare=plan` (gate, limit 60 ns): BEFORE FAIL 6/6 →
  AFTER FAIL 6/6.** Primary metric is `diff_median_ns`: BEFORE median
  **386.82 ns** (385.82–395.65), AFTER median **101.31 ns** (97.69–114.49),
  ratio **0.262** (-73.8%). AFTER remains above the 60 ns limit in every
  launch (A/A valid in all 12 launches).
- `slow_gt1` / `slow_gt3` are `no` for every row with both arms (primary metric
  AFTER vs BEFORE did not rise above +1% or +3%).
- One report-only row is `INVALID`: `ops add_vs_loop n=262144`, AFTER launch-2
  (`aa_median_abs_ns` 12225.60 > `aa_limit_ns` 8797.63). All other 617 rows are
  `valid=true`; 24/24 launch records exited 0.

## ops rows (primary metric: diff for gate row, ours otherwise)

| suite | row | role | BEFORE med ns (min–max) | AFTER med ns (min–max) | ratio A/B | delta | gate BEFORE -> AFTER |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| ops | neg n=4 | gate | 184.88 (169.88–196.07) | 8.64 (7.29–16.29) | 0.047 | -95.3% | FAIL=6 -> PASS=6 |
| ops | neg n=64 | report | 273.88 (258.36–284.42) | 80.58 (79.86–87.23) | 0.294 | -70.6% | REPORT=6 -> REPORT=6 |
| ops | neg n=1024 | report | 710.48 (704.45–728.50) | 236.89 (233.49–242.69) | 0.333 | -66.7% | REPORT=6 -> REPORT=6 |
| ops | neg_vs_loop n=1024 | report | — | 233.84 (231.79–240.29) | — | — | — -> REPORT=6 |
| ops | neg_vs_loop n=16384 | report | — | 2148.70 (2137.18–2169.93) | — | — | — -> REPORT=6 |
| ops | neg_vs_loop n=262144 | report | — | 56122.75 (55993.30–56503.20) | — | — | — -> REPORT=6 |
| ops | add_vs_loop n=1024 | report | — | 353.19 (343.69–362.39) | — | — | — -> REPORT=6 |
| ops | add_vs_loop n=16384 | report | — | 2757.05 (2737.68–2828.90) | — | — | — -> REPORT=6 |
| ops | add_vs_loop n=262144 | report | — | 81045.45 (73687.70–84457.30) | — | — | — -> INVALID=1/REPORT=5 |

## Limits of the BEFORE/AFTER comparison

- The BEFORE example (`4611b2d6`) emits only `ops neg` at n=4/64/1024 and the gate
  `matmul 2x2 bare=plan` (plus the 40 T14 rows); it has NO `add` n=4..1024 timing
  rows.
- `neg_vs_loop`/`add_vs_loop` at n=1024/16384/262144 and the non-gate MatMul
  shapes / `bare=one_item` rows are AFTER-only.
- `add` n=4/64 appear only in `results/path-counts-after.txt` (non-timed).
- The arm summary for `ops add_vs_loop n=262144` AFTER includes the INVALID
  launch-2 in its 6-launch median/range (5 valid launches alone: median 84154.30,
  range 77184.60–84457.30), as `harvest.py` aggregates all 6 launches.

## contraction MatMul shape rows (primary metric: diff for gate row, ours otherwise)

| suite | row | role | BEFORE med ns (min–max) | AFTER med ns (min–max) | ratio A/B | delta | gate BEFORE -> AFTER |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| contraction | matmul 2x2 bare=plan | gate | 386.82 (385.82–395.65) | 101.31 (97.69–114.49) | 0.262 | -73.8% | FAIL=6 -> FAIL=6 |
| contraction | matmul 2x2 bare=one_item | report | — | 223.60 (218.57–232.89) | — | — | — -> REPORT=6 |
| contraction | matmul 4x4 bare=plan | report | — | 249.66 (245.77–260.55) | — | — | — -> REPORT=6 |
| contraction | matmul 4x4 bare=one_item | report | — | 254.09 (249.57–263.35) | — | — | — -> REPORT=6 |
| contraction | matmul 8x8 bare=plan | report | — | 417.02 (412.91–420.09) | — | — | — -> REPORT=6 |
| contraction | matmul 8x8 bare=one_item | report | — | 414.94 (410.83–416.67) | — | — | — -> REPORT=6 |
| contraction | matmul 16x16 bare=plan | report | — | 513.18 (510.38–515.28) | — | — | — -> REPORT=6 |
| contraction | matmul 16x16 bare=one_item | report | — | 510.03 (508.13–515.78) | — | — | — -> REPORT=6 |
| contraction | matmul alt_2x2_3x2 bare=plan | report | — | 376.83 (371.52–384.35) | — | — | — -> REPORT=6 |
| contraction | matmul alt_2x2_3x2 bare=one_item | report | — | 379.91 (373.26–385.47) | — | — | — -> REPORT=6 |

## T14 report-only rows (1/2/4 threads; primary metric: ours_median_ns)

The merged-in #3526 T14 rows (`matmul 400x12x4` and `DotGeneral A^H B`,
`dtype=f64/c64`, shapes 1/8/64, `baseline=seq/team-kept/token-per-call`) are
report-only; there is no 8T row. All 40 rows have 6 BEFORE and 6 AFTER
launches, all A/A valid. Medians of launch medians (ns, BEFORE -> AFTER,
ratio A/B): f64 `matmul 400x12x4` rows move down by 20.7–29.6%
(ratio 0.704–0.793); c64 rows move down by 1.8–14.7% (ratio 0.853–0.982);
`dot_general A^H B` rows span -3.1% to +0.4% (ratio 0.969–1.004). Full per-row
values:

| suite | row | role | BEFORE med ns (min–max) | AFTER med ns (min–max) | ratio A/B | delta | gate BEFORE -> AFTER |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=1 baseline=seq | report | 2689.67 (2678.12–2719.21) | 2425.67 (2413.52–2441.63) | 0.902 | -9.8% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=2 baseline=team-kept | report | 9567.45 (9555.20–9595.80) | 9374.31 (9352.31–10374.17) | 0.980 | -2.0% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=2 baseline=token-per-call | report | 9599.75 (9575.20–9616.94) | 9378.91 (9354.10–9420.21) | 0.977 | -2.3% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=4 baseline=team-kept | report | 13223.67 (13193.58–13252.58) | 12984.90 (12968.29–13082.59) | 0.982 | -1.8% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=1 threads=4 baseline=token-per-call | report | 13344.38 (13301.28–13367.99) | 13105.29 (13084.79–13205.48) | 0.982 | -1.8% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=1 baseline=seq | report | 3395.83 (3382.47–3455.05) | 2958.93 (2946.55–3025.61) | 0.871 | -12.9% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=2 baseline=team-kept | report | 10235.89 (10204.30–10629.59) | 9834.65 (9787.59–11168.55) | 0.961 | -3.9% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=2 baseline=token-per-call | report | 10263.85 (10245.22–10307.26) | 9827.23 (9791.11–10132.73) | 0.957 | -4.3% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=4 baseline=team-kept | report | 13888.63 (13848.66–14129.88) | 13411.45 (13381.91–13564.81) | 0.966 | -3.4% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=64 threads=4 baseline=token-per-call | report | 13972.22 (13946.33–14038.62) | 13530.35 (13487.31–13656.68) | 0.968 | -3.2% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=1 baseline=seq | report | 3118.76 (3078.34–3158.14) | 2659.96 (2614.95–2685.12) | 0.853 | -14.7% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=2 baseline=team-kept | report | 10089.22 (10046.66–10156.35) | 9731.31 (9632.30–10715.70) | 0.965 | -3.5% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=2 baseline=token-per-call | report | 10084.19 (10055.21–10197.59) | 9697.10 (9648.24–9753.03) | 0.962 | -3.8% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=4 baseline=team-kept | report | 13727.48 (13671.45–13778.53) | 13283.76 (13216.67–13371.66) | 0.968 | -3.2% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=c64 shapes=8 threads=4 baseline=token-per-call | report | 13856.76 (13817.48–13901.55) | 13382.50 (13353.44–13520.30) | 0.966 | -3.4% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=1 baseline=seq | report | 1393.76 (1382.45–1428.45) | 1064.62 (1050.27–1111.37) | 0.764 | -23.6% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=2 baseline=team-kept | report | 1453.25 (1446.46–1466.86) | 1152.47 (1138.38–1275.26) | 0.793 | -20.7% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=2 baseline=token-per-call | report | 1439.70 (1423.16–1447.67) | 1137.87 (1123.36–1155.96) | 0.790 | -21.0% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=4 baseline=team-kept | report | 1498.20 (1475.65–1517.05) | 1175.92 (1159.66–1222.36) | 0.785 | -21.5% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=1 threads=4 baseline=token-per-call | report | 1490.11 (1484.15–1507.85) | 1168.42 (1162.66–1226.06) | 0.784 | -21.6% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=1 baseline=seq | report | 1964.74 (1951.43–1996.58) | 1469.77 (1452.46–1485.66) | 0.748 | -25.2% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=2 baseline=team-kept | report | 2014.90 (2007.36–2089.78) | 1530.26 (1505.36–1726.20) | 0.759 | -24.1% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=2 baseline=token-per-call | report | 2013.78 (2003.30–2020.72) | 1526.99 (1506.51–1546.12) | 0.758 | -24.2% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=4 baseline=team-kept | report | 2064.66 (2034.50–2129.70) | 1543.12 (1516.59–1573.86) | 0.747 | -25.3% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=64 threads=4 baseline=token-per-call | report | 2050.88 (2044.41–2120.88) | 1540.93 (1527.45–1584.01) | 0.751 | -24.9% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=1 baseline=seq | report | 1698.53 (1692.76–1743.18) | 1195.22 (1188.08–1239.24) | 0.704 | -29.6% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=2 baseline=team-kept | report | 1762.24 (1745.78–1796.72) | 1256.37 (1245.38–1470.89) | 0.713 | -28.7% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=2 baseline=token-per-call | report | 1759.68 (1743.27–1780.04) | 1255.85 (1238.60–1270.91) | 0.714 | -28.6% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=4 baseline=team-kept | report | 1802.14 (1772.65–1886.82) | 1289.28 (1272.67–1323.29) | 0.715 | -28.5% | REPORT=6 -> REPORT=6 |
| contraction | matmul m=400 k=12 n=4 dtype=f64 shapes=8 threads=4 baseline=token-per-call | report | 1789.08 (1764.42–1872.96) | 1282.78 (1268.92–1322.15) | 0.717 | -28.3% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=1 baseline=seq | report | 3695.84 (3669.18–3714.39) | 3581.94 (3561.59–3599.39) | 0.969 | -3.1% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=2 baseline=team-kept | report | 10729.22 (10699.56–10766.47) | 10631.27 (10612.77–11742.23) | 0.991 | -0.9% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=2 baseline=token-per-call | report | 10708.41 (10695.67–10841.17) | 10618.47 (10613.26–10627.07) | 0.992 | -0.8% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=4 baseline=team-kept | report | 14180.81 (14159.65–14262.95) | 14093.21 (14074.66–14129.96) | 0.994 | -0.6% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x12 B=400x4 dtype=c64 threads=4 baseline=token-per-call | report | 14299.01 (14265.35–14310.35) | 14203.70 (14182.35–14243.16) | 0.993 | -0.7% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=1 baseline=seq | report | 132427.16 (132273.50–132978.10) | 131885.23 (131016.48–132260.24) | 0.996 | -0.4% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=2 baseline=team-kept | report | 205709.37 (205018.92–207383.17) | 206497.68 (205123.34–208930.42) | 1.004 | 0.4% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=2 baseline=token-per-call | report | 205686.68 (204377.87–207018.38) | 206490.10 (205851.12–209000.22) | 1.004 | 0.4% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=4 baseline=team-kept | report | 247416.24 (247002.69–248111.08) | 247770.54 (247523.40–248863.13) | 1.001 | 0.1% | REPORT=6 -> REPORT=6 |
| contraction | dot_general A^H B A=400x60 B=400x60 dtype=c64 threads=4 baseline=token-per-call | report | 247204.94 (246502.25–247784.19) | 247807.46 (247657.88–248650.47) | 1.002 | 0.2% | REPORT=6 -> REPORT=6 |

## Files

- `rows.tsv` / `rows.csv`: all 618 harvested rows with full recorder columns.
- `summary-arms.tsv`: per-arm medians/ranges and PASS/FAIL/INVALID counts.
- `table.md`: harvest table (all rows); `table.csv` / `table.tsv` are the same
  table in CSV/TSV.
- `results/ops-short-10826/` and `results/contraction-short-10827/`: per-launch
  records under `before/` and `after/` (`launch-1..12`, each with `meta.txt`,
  `freq.txt`, `raw.log`, `rows.tsv`, `rows.csv`) plus `summary.tsv`,
  `launches-diff.tsv`, and `summary-arms.tsv`. `results/path-counts-after.txt`
  is the non-timed AFTER path-count output from job 10825.
- `logs/`: sanitized Slurm job logs (work-directory prefix replaced by
  `~/work/...`); `jobs.tsv` is the final job table and `events.log` has the
  completion lines. `build-provenance.tsv` records revisions, example hashes,
  binary hashes and build jobs. Scripts are in `scripts/` and the harness
  helpers under `harness/scripts/` (e.g. `harness/scripts/benchmark_host_idle.sh`,
  `harness/scripts/evo2/run.sbatch`). No binaries are included.
