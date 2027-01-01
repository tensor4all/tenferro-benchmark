# p445.1 vs 1ea475cd — tenferro-rs#3539 at 681245b3 against the T14 gate head 1ea475cd

Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3539 head
`681245b31c50cc5761f05fabbcbd94d9e6035ff0` (AFTER) against the T14 gate head
`1ea475cd3ca248c08965080c89bb9b59553df6fe` (BEFORE), covering the five repaired
stage-2 ops (Reduce, Slice, Reshape, Softmax, Norm). Requested by the owner's
2027-01-02 item 2.

## Revisions and overlay

- **BEFORE (T14 gate head):** `1ea475cd3ca248c08965080c89bb9b59553df6fe`
  (production code entirely this commit), with the five expanded gate example
  sources overlaid from `681245b31c50cc5761f05fabbcbd94d9e6035ff0` so the
  harness is identical in both arms (same approach as p445.1's BEFORE):
  `crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm}_cpu_overhead_gate.rs`.
  The BEFORE tree is a `git archive` of `1ea475cd...` from the evo2 tenferro-rs
  checkout with those five files copied from the AFTER tree; its SHA-256
  manifest and the five example hashes are verified by every build/cell job.
- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0`
  (tenferro-rs#3539 head; same tree as p445.1's AFTER).
- **Overlay ids:** example sources from `681245b31c50cc5761f05fabbcbd94d9e6035ff0`
  (identical to `a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0`, the harness revision
  of the PR body's local table).

Example SHA-256 (identical both arms):
- reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
- indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
- structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
- softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
- norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`

## Binaries and harnesses

Release build, default features, baseline target features, built with
`rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,
`-j4`, 4 CPUs, 30 min, nice 16000 (`logs/build-before.meta.txt`,
`logs/build-after.meta.txt`; SHA-256 verified before every launch):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `c14f722ac7f37fa67ba6b8186813aa20a834bb002f684877ca51bdcbd2f59708` | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` |
| indexing | `29058115b18ecdaabac60f672ecc42139612d0d35d14028caa773d0dd9224876` | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` |
| structural | `aac6adc0ddce7fcf582b0ff4c7ba39ca8e70c1000c12ec5889590ddc2bcc1eb3` | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` |
| softmax | `483585288d50cf9ecd1bf48a8d22324ec3454708203dc71b3b84c264a2625328` | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` |
| norm | `b58fdc4837543e5a4afcc3479367d5ebfbb29b257201e84f5928c1fb8eac4a75` | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` |

## Host and profile

- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`,
  `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15,
  observer CPU 8.
- **Fixed profile:** governor `performance`, boost `0`,
  `scaling_max_freq=3000000` (3.0 GHz cap), verified before/after every launch.
- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table
  columns give median/p5/p95 of the row windows.
  - 1T: medians 2972.5–2987.2 MHz (BEFORE), 2972.7–2986.8 MHz (AFTER);
    p5 min 2965.2 (BEFORE) / 2967.1 (AFTER); p95 max 2988.5 / 2988.9.
  - 4T: medians 2000.0–2980.7 MHz (BEFORE), 2000.0–2988.9 MHz (AFTER);
    142/165 BEFORE and 149/165 AFTER rows have a 2000.0 MHz median (minimum
    cpufreq); p95 max 2984.8 / 2988.9. 4T is secondary.

## Cells (33 per launch)

The p445.1 33-cell list restricted to the five lengths 4, 64, 1024, 16384,
262144, keeping the strided/masked cells at n=64:

- Reduce: `sum` n=4, 64, 1024, 16384, 262144; `sum_keepdims` n=4, 1024;
  `sum_strided` n=64 (stride 2).
- Slice: `slice_step2` n=4, 64, 1024, 16384, 262144; `slice_strided_in` n=64.
- Reshape: `reshape` n=4, 64, 1024, 16384, 262144; `reshape_strided_in` n=64.
- Softmax: `softmax` n=4, 64, 1024, 16384, 262144; `softmax_strided_in` n=64;
  `softmax_masked` n=64.
- Norm: `layer_norm` n=4, 64, 1024, 16384, 262144; `layer_norm_strided_in` n=64.

Gate rows: n=4 of the five main cases (limit 60 ns); the other 28 rows are
report-only.

## Protocol

- **Launches:** 5 launches per arm per cell, 5 rounds of (before, after)
  alternating (`A B A B A B A B A B`, order `AB-1`/`AB-2`, 10 launches per
  suite, 5 per arm), all five suites in every launch (660 raw rows: 2 jobs ×
  2 arms × 5 launches × 33 cells).
- **Pins:** 1T `taskset -c 0` (job `10897`); 4T `taskset -c 0-3` (job `10898`,
  `afterany:10897`). The five gate harnesses are single-threaded by design (one
  process, one thread), so the 4T job differs only in the allowed CPU set.
- **Plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Builds:** two Slurm jobs on evo2 (`-j4`, 4 CPUs, 30 min, nice 16000,
  `CARGO_TARGET_DIR` inside the work folder, rustc 1.100.1).
- **Slurm jobs (all COMPLETED, exit `0:0`, from `jobcomp.log`):**

| job | name | dependency | state | exit | wall |
| --- | --- | --- | --- | --- | --- |
| 10893 | `A-p445.1-vs1ea-build-before` | - | COMPLETED | 0:0 | 00:07:34 (05:09:45–05:17:19) |
| 10895 | `A-p445.1-vs1ea-build-after` | - | COMPLETED | 0:0 | 00:07:38 (05:17:20–05:24:58) |
| 10897 | `A-p445.1-vs1ea-cell-1t` | `afterok:10893:10895` | COMPLETED | 0:0 | 00:02:56 (05:24:58–05:27:54) |
| 10898 | `A-p445.1-vs1ea-cell-4t` | `afterok:10893:10895,afterany:10897` | COMPLETED | 0:0 | 00:02:55 (05:27:55–05:30:50) |

  Builds: 4 CPUs, 30 min, nice 16000. Cells: 15 min, nice 14500. Logs in
  `logs/` (`build-before.10893.log`, `build-after.10895.log`,
  `cell-1t.10897.log`, `cell-4t.10898.log`, plus `*.meta.txt`); raw results in
  `results/cells-t1-10897/` and `results/cells-t4-10898/`.
- **Work folder:** `~/work/p445.1-3539-vs-1ea475cd` on evo2. Scripts start with
  `cd "$SLURM_SUBMIT_DIR"` and were submitted from the work folder; results and
  logs copied into this probe directory.

## Gate rows and merge rule

- **Gate rows (n=4, 60 ns limit):** all five gate rows are 0 PASS / 5 FAIL / 0
  INVALID in both arms, both thread counts; all rows `valid=true` (AFTER median diffs
  80.28–100.18 ns 1T and 81.30–97.73 ns 4T, all > 60 ns; same FAIL as p445.1,
  with the path overhead sharply reduced).
- **Rule:** no cell more than 3 % slower (AFTER/BEFORE `ours_median_ns`, i.e.
  `ours_delta_pct`) for either thread count; cells over 1 % are listed first and
  cells over 3 % would be a FAIL.
- **1T (job 10897):** 0 cells over 3 %; 0 cells in 1–3 %. No cell has a positive
  `ours_delta_pct`: the least negative (worst) is Softmax `softmax` n=262144
  -0.14 %, then Norm `layer_norm` n=262144 -0.17 % and Softmax `softmax` n=16384
  -0.53 %.
- **4T (job 10898):** 0 cells over 3 %; 0 cells in 1–3 %. No cell has a positive
  `ours_delta_pct`: the least negative (worst) is Softmax `softmax` n=262144
  -0.16 %, then Norm `layer_norm` n=262144 -0.36 % and Norm `layer_norm` n=16384
  -0.93 %.
- **Diff-delta note:** `diff_delta_pct` compares AFTER/BEFORE `diff_median_ns`
  (`ours - bare`) and is noisy for small diffs. The table flags >3 % on:
  1T Norm `layer_norm` n=1024 +151.48 %, n=16384 +102.49 %, n=262144 +100.32 %
  (BEFORE bare median was 1605.05 / 25695.95 / 410826.10 ns vs AFTER
  1286.76 / 20214.35 / 322910.90 ns while ours moved only -5.47 / -0.92 /
  -0.17 %), plus 1T Softmax `softmax` n=262144 +1.65 % (1–3 %); 4T Norm
  `layer_norm` n=1024 +152.41 %, n=16384 +102.44 %, n=262144 +100.21 %, Softmax
  `softmax` n=16384 +22.69 %, n=262144 +53.44 %. These are diff-delta flags due
  to the BEFORE bare baseline, not `ours_delta_pct` regressions; no cell exceeds
  3 % on `ours_delta_pct`.

## Harvest

From the probe directory once results are copied into `results/`:

```sh
python3 scripts/harvest.py .
```

Reads `results/cells-t<1|4>-<job>/{before,after}/launch-*-<suite>/rows.tsv` and
writes `rows.tsv`, `rows.csv`, `summary-arms.tsv`, `table.tsv`, `table.csv`,
`table.md` (README.md and table.md are identical). 660 raw rows harvested: 2
cell jobs × 2 arms × 5 launches × 33 cells = 66 unique cells × 5 launches × 2
arms.

## Status

Builds 10893/10895 and cell jobs 10897/10898 COMPLETED exit `0:0`; harvested
(660 rows from 66 cells). Outcome: no cell above 1 % (and none above 3 %) on
`ours_delta_pct` at either thread count; worst cells are Softmax `softmax`
n=262144 (-0.14 % 1T, -0.16 % 4T). Gate rows remain 0/5/0 FAIL both arms.

## t1 cell job

| suite | op | case | n | role | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | slow_gt1_ours | slow_gt3_ours | slow_gt1_diff | slow_gt3_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| softmax | Softmax | softmax | 262144 | report | 391378.00 | 390811.33 | -0.14 | 392298.00 | 392894.33 | -2223.67 | -2187.00 | 1.65 | 0/0/0 | 0/0/0 | 2980.1/2974.3/2984.0 | 2976.9/2974.0/2984.0 | no | no | yes | no |
| norm | Norm | layer_norm | 262144 | report | 323574.90 | 323009.90 | -0.17 | 410826.10 | 322910.90 | -86950.30 | 282.00 | 100.32 | 0/0/0 | 0/0/0 | 2983.4/2973.1/2986.9 | 2978.9/2973.4/2985.8 | no | no | yes | yes |
| softmax | Softmax | softmax | 16384 | report | 23289.30 | 23165.20 | -0.53 | 23418.30 | 23336.30 | -140.90 | -199.00 | -41.23 | 0/0/0 | 0/0/0 | 2978.0/2974.1/2984.0 | 2977.7/2973.2/2983.1 | no | no | no | no |
| indexing | Slice | slice_step2 | 262144 | report | 46174.60 | 45850.60 | -0.70 | 45678.60 | 45686.60 | 504.90 | 194.00 | -61.58 | 0/0/0 | 0/0/0 | 2977.8/2965.2/2980.8 | 2977.4/2967.1/2979.9 | no | no | no | no |
| norm | Norm | layer_norm | 16384 | report | 20534.85 | 20346.88 | -0.92 | 25695.95 | 20214.35 | -5116.60 | 127.22 | 102.49 | 0/0/0 | 0/0/0 | 2979.8/2976.8/2986.8 | 2978.1/2975.9/2986.0 | no | no | yes | yes |
| indexing | Slice | slice_strided_in | 64 | report | 451.49 | 437.99 | -2.99 | 103.86 | 102.80 | 347.49 | 335.32 | -3.50 | 0/0/0 | 0/0/0 | 2986.6/2977.7/2988.5 | 2986.0/2979.4/2988.9 | no | no | no | no |
| reduce | Reduce | sum | 262144 | report | 27295.10 | 26423.10 | -3.19 | 27024.10 | 26636.20 | 418.90 | -319.00 | -176.15 | 0/0/0 | 0/0/0 | 2979.3/2970.7/2982.5 | 2979.4/2970.5/2981.8 | no | no | no | no |
| structural | Reshape | reshape | 16384 | report | 2200.68 | 2118.93 | -3.71 | 2085.45 | 2077.45 | 116.00 | 44.48 | -61.66 | 0/0/0 | 0/0/0 | 2977.6/2975.5/2984.3 | 2977.3/2974.5/2985.6 | no | no | no | no |
| norm | Norm | layer_norm | 1024 | report | 1447.16 | 1368.06 | -5.47 | 1605.05 | 1286.76 | -158.90 | 81.80 | 151.48 | 0/0/0 | 0/0/0 | 2979.8/2977.8/2986.0 | 2978.7/2976.1/2986.2 | no | no | yes | yes |
| norm | Norm | layer_norm_strided_in | 64 | report | 810.18 | 765.61 | -5.50 | 183.59 | 167.23 | 622.01 | 597.18 | -3.99 | 0/0/0 | 0/0/0 | 2984.8/2979.2/2986.7 | 2985.0/2978.2/2986.8 | no | no | no | no |
| softmax | Softmax | softmax | 1024 | report | 1221.96 | 1145.16 | -6.28 | 1102.36 | 1099.98 | 128.60 | 39.80 | -69.05 | 0/0/0 | 0/0/0 | 2977.4/2976.4/2982.7 | 2978.9/2974.8/2983.6 | no | no | no | no |
| indexing | Slice | slice_step2 | 16384 | report | 3235.65 | 2997.40 | -7.36 | 2896.15 | 2896.65 | 343.50 | 104.50 | -69.58 | 0/0/0 | 0/0/0 | 2981.4/2975.2/2985.6 | 2979.7/2976.8/2984.7 | no | no | no | no |
| structural | Reshape | reshape | 262144 | report | 53059.40 | 49125.50 | -7.41 | 52574.40 | 51652.40 | 1986.90 | -1073.90 | -154.05 | 0/0/0 | 0/0/0 | 2980.1/2971.6/2981.9 | 2979.1/2970.6/2982.9 | no | no | no | no |
| structural | Reshape | reshape_strided_in | 64 | report | 551.25 | 496.35 | -9.96 | 296.86 | 299.92 | 254.53 | 196.32 | -22.87 | 0/0/0 | 0/0/0 | 2983.3/2977.4/2986.5 | 2982.0/2975.9/2986.4 | no | no | no | no |
| reduce | Reduce | sum_strided | 64 | report | 1025.50 | 917.60 | -10.52 | 147.06 | 149.26 | 877.40 | 769.34 | -12.32 | 0/0/0 | 0/0/0 | 2984.2/2978.4/2986.9 | 2983.5/2976.8/2986.5 | no | no | no | no |
| softmax | Softmax | softmax_strided_in | 64 | report | 845.11 | 739.81 | -12.46 | 170.09 | 164.99 | 674.98 | 574.48 | -14.89 | 0/0/0 | 0/0/0 | 2983.0/2975.2/2986.0 | 2979.3/2977.1/2985.9 | no | no | no | no |
| softmax | Softmax | softmax_masked | 64 | report | 420.82 | 343.09 | -18.47 | 178.93 | 174.23 | 241.76 | 168.56 | -30.28 | 0/0/0 | 0/0/0 | 2980.1/2975.3/2984.0 | 2980.1/2976.3/2983.9 | no | no | no | no |
| norm | Norm | layer_norm | 64 | report | 326.52 | 252.99 | -22.52 | 181.26 | 158.69 | 145.26 | 93.80 | -35.43 | 0/0/0 | 0/0/0 | 2979.5/2975.3/2985.7 | 2977.9/2974.3/2984.5 | no | no | no | no |
| softmax | Softmax | softmax | 64 | report | 321.36 | 245.86 | -23.49 | 170.33 | 166.60 | 151.59 | 79.43 | -47.60 | 0/0/0 | 0/0/0 | 2978.2/2976.0/2983.5 | 2979.1/2975.0/2984.3 | no | no | no | no |
| norm | Norm | layer_norm | 4 | gate | 221.06 | 165.89 | -24.96 | 82.49 | 81.29 | 139.37 | 84.21 | -39.58 | 0/5/0 | 0/5/0 | 2975.7/2965.3/2986.4 | 2975.8/2973.4/2985.2 | no | no | no | no |
| structural | Reshape | reshape | 1024 | report | 324.69 | 239.10 | -26.36 | 188.40 | 190.10 | 136.50 | 49.89 | -63.45 | 0/0/0 | 0/0/0 | 2983.1/2977.0/2985.3 | 2976.0/2975.0/2983.8 | no | no | no | no |
| softmax | Softmax | softmax | 4 | gate | 269.30 | 197.86 | -26.53 | 120.25 | 115.40 | 146.12 | 82.84 | -43.31 | 0/5/0 | 0/5/0 | 2976.2/2974.1/2985.9 | 2977.1/2974.0/2983.9 | no | no | no | no |
| structural | Reshape | reshape | 64 | report | 284.02 | 197.73 | -30.38 | 113.03 | 113.30 | 170.13 | 85.03 | -50.02 | 0/0/0 | 0/0/0 | 2982.5/2976.6/2984.3 | 2977.4/2973.3/2984.3 | no | no | no | no |
| structural | Reshape | reshape | 4 | gate | 269.94 | 185.63 | -31.23 | 105.30 | 105.11 | 164.67 | 80.28 | -51.25 | 0/5/0 | 0/5/0 | 2980.1/2976.0/2984.8 | 2977.3/2975.0/2987.5 | no | no | no | no |
| indexing | Slice | slice_step2 | 1024 | report | 650.08 | 402.69 | -38.06 | 310.49 | 308.99 | 339.29 | 94.88 | -72.04 | 0/0/0 | 0/0/0 | 2981.1/2976.6/2985.6 | 2980.4/2976.1/2986.4 | no | no | no | no |
| reduce | Reduce | sum | 16384 | report | 1956.45 | 1179.45 | -39.71 | 1038.97 | 1036.72 | 914.20 | 149.48 | -83.65 | 0/0/0 | 0/0/0 | 2981.1/2973.9/2983.7 | 2974.4/2973.0/2982.3 | no | no | no | no |
| indexing | Slice | slice_step2 | 4 | gate | 432.18 | 196.99 | -54.42 | 96.37 | 96.46 | 335.64 | 100.18 | -70.15 | 0/5/0 | 0/5/0 | 2978.3/2974.5/2985.2 | 2977.5/2974.9/2982.6 | no | no | no | no |
| indexing | Slice | slice_step2 | 64 | report | 452.62 | 204.79 | -54.75 | 103.83 | 102.96 | 348.59 | 98.96 | -71.61 | 0/0/0 | 0/0/0 | 2978.6/2973.8/2983.4 | 2977.3/2974.7/2982.1 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 1024 | report | 1046.37 | 252.59 | -75.86 | 186.50 | 187.19 | 858.58 | 66.59 | -92.24 | 0/0/0 | 0/0/0 | 2982.6/2976.3/2985.4 | 2977.0/2975.0/2983.7 | no | no | no | no |
| reduce | Reduce | sum | 1024 | report | 1038.87 | 243.99 | -76.51 | 186.49 | 186.29 | 852.68 | 58.10 | -93.19 | 0/0/0 | 0/0/0 | 2982.5/2975.1/2985.6 | 2977.9/2974.6/2983.0 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 4 | report | 1001.26 | 219.74 | -78.05 | 123.71 | 126.04 | 876.39 | 93.08 | -89.38 | 0/0/0 | 0/0/0 | 2981.8/2975.4/2985.5 | 2976.0/2974.4/2983.0 | no | no | no | no |
| reduce | Reduce | sum | 64 | report | 991.84 | 217.29 | -78.09 | 132.60 | 135.23 | 859.14 | 81.96 | -90.46 | 0/0/0 | 0/0/0 | 2981.4/2975.8/2985.6 | 2976.5/2973.9/2982.2 | no | no | no | no |
| reduce | Reduce | sum | 4 | gate | 994.24 | 210.64 | -78.81 | 123.59 | 126.08 | 870.00 | 82.48 | -90.52 | 0/5/0 | 0/5/0 | 2979.3/2975.7/2986.9 | 2978.4/2974.3/2984.7 | no | no | no | no |

## t4 cell job

| suite | op | case | n | role | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | slow_gt1_ours | slow_gt3_ours | slow_gt1_diff | slow_gt3_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| softmax | Softmax | softmax | 262144 | report | 390814.33 | 390171.00 | -0.16 | 393657.67 | 392504.33 | -2963.00 | -1379.67 | 53.44 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2982.9 | 2000.0/2000.0/2967.1 | no | no | yes | yes |
| norm | Norm | layer_norm | 262144 | report | 324188.80 | 323008.90 | -0.36 | 411093.10 | 323059.90 | -86691.40 | 181.90 | 100.21 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2972.3 | no | no | yes | yes |
| norm | Norm | layer_norm | 16384 | report | 20528.35 | 20337.62 | -0.93 | 25686.70 | 20206.62 | -5136.83 | 125.28 | 102.44 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2964.6 | no | no | yes | yes |
| indexing | Slice | slice_strided_in | 64 | report | 453.69 | 448.75 | -1.09 | 104.66 | 102.40 | 345.59 | 346.15 | 0.16 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 262144 | report | 46667.50 | 46143.60 | -1.12 | 45934.60 | 45852.60 | 916.90 | 340.00 | -62.92 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| softmax | Softmax | softmax | 16384 | report | 23338.30 | 23065.30 | -1.17 | 23539.30 | 23319.20 | -212.00 | -163.90 | 22.69 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2971.9 | 2000.0/2000.0/2000.0 | no | no | yes | yes |
| structural | Reshape | reshape | 262144 | report | 56623.20 | 55841.20 | -1.38 | 54974.30 | 54287.30 | 1671.90 | 113.10 | -93.24 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2968.4 | no | no | no | no |
| reduce | Reduce | sum | 262144 | report | 28064.20 | 27287.20 | -2.77 | 27205.10 | 27100.10 | 922.90 | 64.10 | -93.05 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| structural | Reshape | reshape | 16384 | report | 2209.68 | 2101.95 | -4.88 | 2074.45 | 2081.93 | 122.75 | 19.25 | -84.32 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2958.5 | 2000.0/2000.0/2983.3 | no | no | no | no |
| norm | Norm | layer_norm_strided_in | 64 | report | 811.04 | 766.38 | -5.51 | 181.83 | 166.13 | 627.82 | 599.45 | -4.52 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| norm | Norm | layer_norm | 1024 | report | 1443.46 | 1360.26 | -5.76 | 1599.55 | 1277.56 | -158.00 | 82.80 | 152.41 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2956.0 | 2000.0/2000.0/2000.0 | no | no | yes | yes |
| softmax | Softmax | softmax | 1024 | report | 1216.56 | 1137.36 | -6.51 | 1086.76 | 1091.16 | 129.42 | 44.80 | -65.38 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2980.7 | 2000.0/2000.0/2000.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 16384 | report | 3242.40 | 2986.90 | -7.88 | 2893.15 | 2890.40 | 337.97 | 91.78 | -72.84 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum_strided | 64 | report | 1019.87 | 915.50 | -10.23 | 149.50 | 150.09 | 871.77 | 758.07 | -13.04 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| structural | Reshape | reshape_strided_in | 64 | report | 554.68 | 492.28 | -11.25 | 300.69 | 303.36 | 254.39 | 194.30 | -23.62 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2968.4 | no | no | no | no |
| softmax | Softmax | softmax_strided_in | 64 | report | 841.27 | 740.18 | -12.02 | 166.26 | 164.73 | 675.38 | 574.12 | -14.99 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| softmax | Softmax | softmax_masked | 64 | report | 416.19 | 342.76 | -17.64 | 177.70 | 174.43 | 238.29 | 168.66 | -29.22 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| norm | Norm | layer_norm | 64 | report | 323.76 | 252.19 | -22.11 | 180.69 | 160.30 | 141.73 | 92.67 | -34.62 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2976.5 | 2000.0/2000.0/2000.0 | no | no | no | no |
| softmax | Softmax | softmax | 64 | report | 322.29 | 246.66 | -23.47 | 166.66 | 166.80 | 154.96 | 79.87 | -48.46 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2984.8 | 2000.0/2000.0/2967.0 | no | no | no | no |
| softmax | Softmax | softmax | 4 | gate | 261.52 | 199.65 | -23.66 | 120.23 | 115.96 | 141.68 | 82.37 | -41.86 | 0/5/0 | 0/5/0 | 2000.0/2000.0/2984.8 | 2947.1/2000.0/2982.5 | no | no | no | no |
| norm | Norm | layer_norm | 4 | gate | 221.83 | 165.00 | -25.62 | 81.85 | 81.49 | 140.07 | 82.68 | -40.97 | 0/5/0 | 0/5/0 | 2955.8/2000.0/2980.5 | 2000.0/2000.0/2983.5 | no | no | no | no |
| structural | Reshape | reshape | 1024 | report | 334.89 | 238.70 | -28.72 | 194.00 | 189.79 | 142.30 | 50.79 | -64.31 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2958.5 | 2000.0/2000.0/2983.3 | no | no | no | no |
| structural | Reshape | reshape | 64 | report | 293.72 | 197.16 | -32.87 | 120.86 | 113.23 | 176.33 | 83.73 | -52.52 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2957.6 | 2000.0/2000.0/2983.3 | no | no | no | no |
| structural | Reshape | reshape | 4 | gate | 279.39 | 186.46 | -33.26 | 111.98 | 105.30 | 168.86 | 81.30 | -51.85 | 0/5/0 | 0/5/0 | 2953.8/2000.0/2981.7 | 2000.0/2000.0/2983.3 | no | no | no | no |
| reduce | Reduce | sum | 16384 | report | 1930.45 | 1179.97 | -38.88 | 1026.72 | 1031.47 | 903.95 | 156.48 | -82.69 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2969.2 | 2000.0/2000.0/2000.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 1024 | report | 651.58 | 394.38 | -39.47 | 312.89 | 303.29 | 332.59 | 92.80 | -72.10 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2877.6 | no | no | no | no |
| indexing | Slice | slice_step2 | 4 | gate | 430.11 | 192.85 | -55.16 | 96.18 | 96.58 | 330.51 | 97.73 | -70.43 | 0/5/0 | 0/5/0 | 2000.0/2000.0/2977.1 | 2975.1/2000.0/2988.3 | no | no | no | no |
| indexing | Slice | slice_step2 | 64 | report | 451.42 | 197.93 | -56.15 | 104.46 | 102.63 | 344.16 | 96.10 | -72.08 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2975.1 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 1024 | report | 1041.67 | 251.69 | -75.84 | 190.99 | 187.79 | 852.58 | 64.11 | -92.48 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2969.2 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum | 1024 | report | 1019.77 | 244.49 | -76.02 | 191.79 | 188.10 | 830.38 | 55.70 | -93.29 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2969.2 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum | 64 | report | 983.77 | 217.76 | -77.86 | 134.66 | 135.56 | 848.94 | 81.40 | -90.41 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2969.2 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 4 | report | 1001.95 | 219.90 | -78.05 | 126.83 | 126.68 | 873.49 | 92.92 | -89.36 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum | 4 | gate | 991.39 | 210.73 | -78.74 | 126.26 | 126.79 | 862.66 | 83.66 | -90.30 | 0/5/0 | 0/5/0 | 2000.0/2000.0/2979.5 | 2000.0/2000.0/2988.9 | no | no | no | no |

