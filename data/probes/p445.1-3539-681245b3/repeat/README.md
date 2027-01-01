# p445.1 repeat — 15 ABBA rounds for the Reshape `reshape` n=262144 cell

Repeat of the single 1–3 % cell from p445.1 (`Reshape` `reshape` n=262144) with
more rounds, per the owner's rule that a cell over 1 % is repeated before the
table is final. Same probe binaries and trees as p445.1 (work folder
`~/work/p445.1-3539-681245b3` on evo2).

## Revisions and binaries

- **BEFORE (pr_base):** `555aa459d1314bff57befeae1ac8eb0e66e7bb52` with the five
  expanded gate example sources overlaid from
  `681245b31c50cc5761f05fabbcbd94d9e6035ff0` (same as p445.1 BEFORE).
- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0`.
- **Binaries:** unchanged from p445.1, jobs 10877/10878 (sha256 verified before
  every launch):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `62c09b0e31182bb6e1721ea009891be8ba3d3cd233409e09e8f0d6aa260527da` | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` |
| indexing | `36b0aeef597cdaf9126359fd8d3f562b5ffdd8d6aac039770fb04e7bdb63ab8e` | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` |
| structural | `c6b652fc4bc2552f2e98f344a9a6365fe133798f2747568eea65f7f3fefee017` | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` |
| softmax | `4156bdbb99f06ea4e63550fde394ff92516f4871efef98ef83072313a9569393` | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` |
| norm | `f8d09e28ee34e7b257b4583c71f91b0e3b0d62df6176f811ddfbaf4051570f1e` | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` |

Example SHA-256 (identical both arms): reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`,
indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`,
structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`,
softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`,
norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`.

## Host and profile

- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`,
  `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15,
  observer CPU 8.
- **Fixed profile:** governor `performance`, boost `0`,
  `scaling_max_freq=3000000` (3.0 GHz cap), verified before/after every launch.
- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table
  columns give median/p5/p95 of the row windows.
  - 1T: medians 2972.2–2983.0 MHz (BEFORE), 2970.3–2984.0 MHz (AFTER);
    p5 min 2964.4 (BEFORE) / 2957.3 (AFTER); p95 max 2986.0 / 2986.1.
  - 4T: medians 2000.0–2991.5 MHz (BEFORE), 2000.0–2990.5 MHz (AFTER);
    896/990 BEFORE and 815/990 AFTER rows have a 2000.0 MHz median (minimum
    cpufreq); p95 max 2993.1 / 2991.8. 4T is secondary.

## Protocol

- **Rounds:** 15 ABBA rounds per thread count = 60 launches per thread count,
  30 launches per arm (all five suites in every launch, 33 cells; 990 rows per
  arm per thread).
- **Pins:** 1T `taskset -c 0` (job `10894`), 4T `taskset -c 0-3` (job `10896`,
  `afterany:10894`).
- **Host / profile:** `EVO-X2`, partition `perf`, `--exclusive`, fixed profile
  (governor `performance`, boost `0`, `scaling_max_freq=3000000`), verified
  before/after every launch; 1 ms `scaling_cur_freq` sampler on observer CPU 8.
- **Plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`,
  `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Slurm jobs (all COMPLETED, exit `0:0`, from `jobcomp.log`):**

| job | name | dependency | state | exit | wall |
| --- | --- | --- | --- | --- | --- |
| 10894 | `A-p445.1-repeat-1t` | - | COMPLETED | 0:0 | 00:17:25 (02:34:39–02:52:04) |
| 10896 | `A-p445.1-repeat-4t` | `afterany:10894` | COMPLETED | 0:0 | 00:17:27 (04:52:18–05:09:45) |

  Both 20 min limit, nice 15000, submitted from the work folder on evo2; scripts
  under `repeat/scripts/`. Logs: `../logs/repeat-1t.10894.log`,
  `../logs/repeat-4t.10896.log`; raw results:
  `../results/repeat-t1-10894/`, `../results/repeat-t4-10896/`.
- **Results:** `~/work/p445.1-3539-681245b3/results/repeat-t<1|4>-<job>/` on
  evo2, copied into this probe's `results/`.

## Gate rule and outcome

- **Rule:** no cell more than 3 % slower (AFTER/BEFORE `ours_median_ns`, i.e.
  `ours_delta_pct`) for either thread count; cells over 1 % are listed first and
  cells over 3 % would be a FAIL.
- **Gate rows (n=4, 60 ns limit):** all five gate rows are 0 PASS / 30 FAIL / 0
  INVALID in both arms, both thread counts; all rows `valid=true`.
- **1T (job 10894):** 0 cells over 3 %; 1 cell in 1–3 % — Reshape `reshape`
  n=262144, +1.50 % (50926.40 -> 51690.90 ns). All other 32 cells are negative
  (least negative: Norm `layer_norm` n=262144 -0.05 %).
- **4T (job 10896):** 0 cells over 3 %; 0 cells in 1–3 %. Reshape `reshape`
  n=262144 is -4.00 % (55493.30 -> 53275.80 ns); worst other cell is Norm
  `layer_norm` n=262144 +0.05 %.
- **Diff-delta note:** `diff_delta_pct` compares AFTER/BEFORE `diff_median_ns`
  (`ours - bare`) and is noisy for small diffs; the table flags 1T Reshape
  `reshape` n=262144 +134.45 % (diff -796.95 -> 274.55 ns on ~52 us bare),
  Softmax `softmax` n=16384 +64.38 %, n=262144 +39.03 %, and 4T Softmax
  `softmax` n=16384 +39.48 %, n=262144 +32.26 %, Norm `layer_norm` n=262144
  +154.77 % (diff 165.05 -> 420.50 ns on ~322 us bare). These are diff-delta
  flags, not `ours_delta_pct` regressions; no cell exceeds 3 % on `ours_delta_pct`.

## Harvest

From the probe root (`~/work/p445.1-3539-681245b3` on evo2, or this probe
directory once the results are copied into `results/`):

```sh
python3 repeat/scripts/harvest_repeat.py .
```

Reads `results/repeat-t<1|4>-*/{before,after}/launch-*-<suite>/rows.tsv` and
writes `repeat/rows.tsv`, `repeat/rows.csv`, `repeat/summary-arms.tsv`,
`repeat/table.tsv`, `repeat/table.csv`, `repeat/table.md` (README.md and
table.md are identical). 3960 raw rows harvested: 2 jobs × 2 arms × 30 launches
× 33 cells = 66 unique cells × 30 launches × 2 arms.

## Status

Both repeat jobs COMPLETED exit `0:0`; harvested (3960 rows from 66 cells).
Outcome: Reshape `reshape` n=262144 remains 1T +1.50 % (1–3 %, not >3 %) and
4T -4.00 %; no cell above 3 % in either thread count.

## t1 repeat cell job

| suite | op | case | n | role | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | slow_gt1_ours | slow_gt3_ours | slow_gt1_diff | slow_gt3_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| structural | Reshape | reshape | 262144 | report | 50926.40 | 51690.90 | 1.50 | 52151.40 | 51823.35 | -796.95 | 274.55 | 134.45 | 0/0/0 | 0/0/0 | 2974.8/2969.4/2977.8 | 2974.9/2971.2/2978.1 | yes | no | yes | yes |
| norm | Norm | layer_norm | 262144 | report | 323590.30 | 323422.85 | -0.05 | 323151.20 | 323015.15 | 447.00 | 366.00 | -18.12 | 0/0/0 | 0/0/0 | 2976.5/2973.3/2980.8 | 2976.6/2973.0/2980.3 | no | no | no | no |
| softmax | Softmax | softmax | 262144 | report | 390981.17 | 390279.50 | -0.18 | 393316.00 | 392297.67 | -2006.50 | -1223.34 | 39.03 | 0/0/0 | 0/0/0 | 2976.1/2972.7/2979.9 | 2976.7/2973.2/2980.3 | no | no | yes | yes |
| norm | Norm | layer_norm | 16384 | report | 20432.22 | 20352.97 | -0.39 | 20215.12 | 20217.64 | 215.61 | 140.01 | -35.06 | 0/0/0 | 0/0/0 | 2977.9/2975.0/2981.3 | 2978.5/2974.4/2981.6 | no | no | no | no |
| indexing | Slice | slice_step2 | 262144 | report | 46205.05 | 45981.05 | -0.48 | 45629.10 | 45727.10 | 547.45 | 335.40 | -38.73 | 0/0/0 | 0/0/0 | 2974.1/2964.4/2977.6 | 2973.9/2964.5/2977.9 | no | no | no | no |
| softmax | Softmax | softmax | 16384 | report | 23271.20 | 23142.30 | -0.55 | 23568.25 | 23334.30 | -276.40 | -98.45 | 64.38 | 0/0/0 | 0/0/0 | 2976.1/2973.3/2979.3 | 2976.6/2973.6/2980.4 | no | no | yes | yes |
| reduce | Reduce | sum | 262144 | report | 27532.60 | 26452.20 | -3.92 | 26956.70 | 26898.65 | 638.00 | -283.50 | -144.44 | 0/0/0 | 0/0/0 | 2974.2/2967.6/2978.6 | 2974.4/2970.3/2977.6 | no | no | no | no |
| norm | Norm | layer_norm | 1024 | report | 1425.26 | 1368.91 | -3.95 | 1283.96 | 1281.46 | 141.49 | 86.59 | -38.80 | 0/0/0 | 0/0/0 | 2978.8/2975.7/2982.3 | 2979.1/2976.1/2981.8 | no | no | no | no |
| norm | Norm | layer_norm_strided_in | 64 | report | 810.42 | 773.89 | -4.51 | 168.55 | 166.36 | 641.75 | 606.33 | -5.52 | 0/0/0 | 0/0/0 | 2979.8/2969.4/2982.7 | 2979.4/2975.9/2982.5 | no | no | no | no |
| structural | Reshape | reshape | 16384 | report | 2225.56 | 2113.81 | -5.02 | 2085.80 | 2083.06 | 140.88 | 31.24 | -77.83 | 0/0/0 | 0/0/0 | 2978.0/2975.4/2980.9 | 2977.9/2974.9/2981.6 | no | no | no | no |
| indexing | Slice | slice_strided_in | 64 | report | 453.00 | 428.42 | -5.43 | 103.40 | 102.85 | 349.36 | 324.04 | -7.25 | 0/0/0 | 0/0/0 | 2981.3/2974.5/2985.1 | 2981.9/2973.6/2985.8 | no | no | no | no |
| softmax | Softmax | softmax | 1024 | report | 1222.06 | 1143.46 | -6.43 | 1097.67 | 1101.57 | 125.29 | 44.60 | -64.40 | 0/0/0 | 0/0/0 | 2977.1/2973.8/2979.3 | 2977.4/2974.5/2980.4 | no | no | no | no |
| softmax | Softmax | softmax_strided_in | 64 | report | 796.73 | 743.12 | -6.73 | 168.14 | 164.72 | 627.78 | 577.32 | -8.04 | 0/0/0 | 0/0/0 | 2978.8/2975.3/2983.4 | 2978.8/2975.2/2982.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 16384 | report | 3246.89 | 2991.15 | -7.88 | 2901.40 | 2898.28 | 345.00 | 92.75 | -73.12 | 0/0/0 | 0/0/0 | 2978.6/2975.4/2981.8 | 2978.7/2975.3/2981.6 | no | no | no | no |
| reduce | Reduce | sum_strided | 64 | report | 987.31 | 903.61 | -8.48 | 148.88 | 149.44 | 836.56 | 753.45 | -9.93 | 0/0/0 | 0/0/0 | 2979.2/2973.7/2982.4 | 2978.9/2975.0/2982.8 | no | no | no | no |
| structural | Reshape | reshape_strided_in | 64 | report | 558.60 | 500.10 | -10.47 | 300.92 | 299.76 | 256.78 | 197.31 | -23.16 | 0/0/0 | 0/0/0 | 2978.3/2974.8/2982.2 | 2978.9/2975.2/2982.3 | no | no | no | no |
| norm | Norm | layer_norm | 64 | report | 308.29 | 255.66 | -17.07 | 167.86 | 160.78 | 139.03 | 93.13 | -33.01 | 0/0/0 | 0/0/0 | 2978.2/2973.9/2981.5 | 2978.9/2973.0/2980.8 | no | no | no | no |
| softmax | Softmax | softmax_masked | 64 | report | 449.54 | 347.23 | -22.76 | 177.94 | 174.25 | 269.98 | 172.66 | -36.05 | 0/0/0 | 0/0/0 | 2977.6/2975.0/2981.7 | 2977.8/2974.9/2980.8 | no | no | no | no |
| softmax | Softmax | softmax | 64 | report | 330.59 | 246.08 | -25.56 | 169.05 | 166.32 | 162.38 | 79.96 | -50.76 | 0/0/0 | 0/0/0 | 2977.1/2972.6/2980.2 | 2977.9/2974.4/2980.8 | no | no | no | no |
| norm | Norm | layer_norm | 4 | gate | 223.45 | 165.32 | -26.01 | 81.91 | 84.93 | 141.62 | 79.98 | -43.52 | 0/30/0 | 0/30/0 | 2976.0/2971.7/2984.1 | 2976.6/2972.5/2982.9 | no | no | no | no |
| softmax | Softmax | softmax | 4 | gate | 286.13 | 199.86 | -30.15 | 119.72 | 115.01 | 165.37 | 84.41 | -48.96 | 0/30/0 | 0/30/0 | 2975.9/2972.6/2984.0 | 2976.6/2957.3/2984.1 | no | no | no | no |
| structural | Reshape | reshape | 1024 | report | 357.24 | 240.89 | -32.57 | 189.29 | 189.64 | 165.70 | 51.91 | -68.67 | 0/0/0 | 0/0/0 | 2978.4/2975.4/2980.2 | 2978.4/2974.9/2981.6 | no | no | no | no |
| structural | Reshape | reshape | 64 | report | 317.25 | 199.28 | -37.19 | 113.20 | 113.78 | 202.46 | 85.05 | -57.99 | 0/0/0 | 0/0/0 | 2978.0/2975.5/2980.9 | 2978.0/2974.0/2981.8 | no | no | no | no |
| structural | Reshape | reshape | 4 | gate | 304.10 | 186.40 | -38.70 | 105.31 | 106.12 | 195.99 | 80.32 | -59.02 | 0/30/0 | 0/30/0 | 2978.0/2974.7/2986.0 | 2978.1/2973.4/2986.1 | no | no | no | no |
| reduce | Reduce | sum | 16384 | report | 1937.18 | 1184.70 | -38.84 | 1054.10 | 1033.60 | 880.09 | 150.51 | -82.90 | 0/0/0 | 0/0/0 | 2976.3/2972.9/2979.9 | 2975.6/2972.6/2980.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 1024 | report | 653.08 | 395.09 | -39.50 | 312.09 | 310.84 | 342.38 | 86.05 | -74.87 | 0/0/0 | 0/0/0 | 2979.5/2975.9/2982.4 | 2980.6/2975.7/2983.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 4 | gate | 436.94 | 192.89 | -55.85 | 96.38 | 95.78 | 341.19 | 97.66 | -71.38 | 0/30/0 | 0/30/0 | 2977.2/2972.6/2984.0 | 2977.4/2973.7/2983.8 | no | no | no | no |
| indexing | Slice | slice_step2 | 64 | report | 454.74 | 198.78 | -56.29 | 103.34 | 102.73 | 350.49 | 95.93 | -72.63 | 0/0/0 | 0/0/0 | 2977.4/2974.4/2980.6 | 2977.1/2974.8/2980.7 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 1024 | report | 1018.32 | 253.04 | -75.15 | 187.94 | 186.29 | 828.42 | 65.64 | -92.08 | 0/0/0 | 0/0/0 | 2977.4/2974.9/2980.5 | 2977.4/2975.1/2980.5 | no | no | no | no |
| reduce | Reduce | sum | 1024 | report | 1006.82 | 245.09 | -75.66 | 187.95 | 186.39 | 816.28 | 58.20 | -92.87 | 0/0/0 | 0/0/0 | 2977.6/2974.6/2981.3 | 2977.1/2974.0/2979.8 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 4 | report | 970.87 | 219.65 | -77.38 | 126.28 | 125.98 | 843.18 | 93.76 | -88.88 | 0/0/0 | 0/0/0 | 2977.2/2973.8/2981.1 | 2976.5/2973.4/2979.5 | no | no | no | no |
| reduce | Reduce | sum | 64 | report | 961.36 | 217.43 | -77.38 | 134.85 | 135.44 | 827.09 | 82.64 | -90.01 | 0/0/0 | 0/0/0 | 2977.4/2974.0/2980.6 | 2976.6/2973.7/2980.5 | no | no | no | no |
| reduce | Reduce | sum | 4 | gate | 959.61 | 210.19 | -78.10 | 126.23 | 125.84 | 832.07 | 84.77 | -89.81 | 0/30/0 | 0/30/0 | 2978.0/2974.6/2983.4 | 2977.3/2974.1/2985.0 | no | no | no | no |

## t4 repeat cell job

| suite | op | case | n | role | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | slow_gt1_ours | slow_gt3_ours | slow_gt1_diff | slow_gt3_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| norm | Norm | layer_norm | 262144 | report | 322708.45 | 322873.40 | 0.05 | 322398.95 | 322519.00 | 165.05 | 420.50 | 154.77 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2990.4 | 2000.0/2000.0/2976.4 | no | no | yes | yes |
| softmax | Softmax | softmax | 262144 | report | 390146.33 | 389917.83 | -0.06 | 392731.00 | 391817.67 | -2438.34 | -1651.83 | 32.26 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2974.0 | 2000.0/2000.0/2980.8 | no | no | yes | yes |
| norm | Norm | layer_norm | 16384 | report | 20393.72 | 20312.99 | -0.40 | 20178.12 | 20185.74 | 211.72 | 134.88 | -36.29 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2983.0 | 2000.0/2000.0/2978.1 | no | no | no | no |
| softmax | Softmax | softmax | 16384 | report | 23216.30 | 23058.30 | -0.68 | 23473.25 | 23254.75 | -239.50 | -144.95 | 39.48 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2962.2 | 2000.0/2000.0/2963.8 | no | no | yes | yes |
| indexing | Slice | slice_step2 | 262144 | report | 46517.60 | 46186.10 | -0.71 | 45947.60 | 45776.55 | 705.60 | 412.90 | -41.48 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2984.7 | 2000.0/2000.0/2986.5 | no | no | no | no |
| reduce | Reduce | sum | 262144 | report | 28348.10 | 27255.15 | -3.86 | 27546.70 | 27248.65 | 779.95 | -5.00 | -100.64 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2982.3 | 2000.0/2000.0/2000.0 | no | no | no | no |
| structural | Reshape | reshape | 262144 | report | 55493.30 | 53275.80 | -4.00 | 54507.35 | 53282.35 | 732.50 | -81.05 | -111.06 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2981.8 | 2000.0/2000.0/2986.2 | no | no | no | no |
| norm | Norm | layer_norm | 1024 | report | 1422.71 | 1365.15 | -4.05 | 1280.36 | 1278.91 | 142.19 | 84.85 | -40.33 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2991.5 | 2000.0/2000.0/2978.1 | no | no | no | no |
| structural | Reshape | reshape | 16384 | report | 2211.18 | 2101.68 | -4.95 | 2075.45 | 2075.06 | 139.35 | 28.39 | -79.63 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2981.4 | 2000.0/2000.0/2978.2 | no | no | no | no |
| indexing | Slice | slice_strided_in | 64 | report | 452.03 | 428.04 | -5.31 | 103.11 | 103.80 | 348.09 | 323.64 | -7.02 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2970.3 | no | no | no | no |
| norm | Norm | layer_norm_strided_in | 64 | report | 810.84 | 761.50 | -6.09 | 168.13 | 166.53 | 640.41 | 593.95 | -7.25 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| softmax | Softmax | softmax_strided_in | 64 | report | 795.59 | 745.69 | -6.27 | 167.85 | 164.47 | 627.43 | 580.87 | -7.42 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2969.6 | 2000.0/2000.0/2976.9 | no | no | no | no |
| softmax | Softmax | softmax | 1024 | report | 1215.26 | 1135.27 | -6.58 | 1095.16 | 1093.58 | 121.99 | 45.21 | -62.94 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2973.6 | 2000.0/2000.0/2973.4 | no | no | no | no |
| structural | Reshape | reshape_strided_in | 64 | report | 546.35 | 506.32 | -7.33 | 300.31 | 301.14 | 248.18 | 202.26 | -18.50 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 | no | no | no | no |
| indexing | Slice | slice_step2 | 16384 | report | 3236.90 | 2985.53 | -7.77 | 2894.40 | 2893.40 | 343.10 | 94.61 | -72.42 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2984.7 | 2000.0/2000.0/2986.5 | no | no | no | no |
| reduce | Reduce | sum_strided | 64 | report | 1000.35 | 900.42 | -9.99 | 147.88 | 149.03 | 852.06 | 744.58 | -12.61 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2977.1 | no | no | no | no |
| norm | Norm | layer_norm | 64 | report | 311.30 | 257.96 | -17.13 | 167.34 | 162.12 | 143.78 | 94.38 | -34.36 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2991.5 | 2955.3/2000.0/2982.8 | no | no | no | no |
| softmax | Softmax | softmax_masked | 64 | report | 446.86 | 351.52 | -21.34 | 177.44 | 174.53 | 269.57 | 176.81 | -34.41 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2977.3 | no | no | no | no |
| softmax | Softmax | softmax | 64 | report | 328.52 | 245.99 | -25.12 | 168.16 | 166.50 | 159.75 | 79.85 | -50.02 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2973.6 | 2000.0/2000.0/2973.4 | no | no | no | no |
| norm | Norm | layer_norm | 4 | gate | 226.66 | 167.34 | -26.17 | 84.75 | 81.75 | 142.33 | 85.10 | -40.21 | 0/30/0 | 0/30/0 | 2000.0/2000.0/2991.3 | 2959.1/2000.0/2987.7 | no | no | no | no |
| softmax | Softmax | softmax | 4 | gate | 282.96 | 199.71 | -29.42 | 119.19 | 112.06 | 163.47 | 88.34 | -45.96 | 0/30/0 | 0/30/0 | 2959.9/2000.0/2988.8 | 2000.0/2000.0/2991.8 | no | no | no | no |
| structural | Reshape | reshape | 1024 | report | 355.04 | 239.59 | -32.52 | 189.24 | 188.59 | 163.69 | 51.00 | -68.84 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2981.4 | 2000.0/2000.0/2983.1 | no | no | no | no |
| structural | Reshape | reshape | 64 | report | 316.95 | 197.90 | -37.56 | 113.66 | 112.93 | 200.97 | 84.80 | -57.80 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2981.4 | 2000.0/2000.0/2983.1 | no | no | no | no |
| reduce | Reduce | sum | 16384 | report | 1919.93 | 1176.46 | -38.72 | 1046.71 | 1032.97 | 878.70 | 144.12 | -83.60 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2982.3 | 2000.0/2000.0/2000.0 | no | no | no | no |
| structural | Reshape | reshape | 4 | gate | 304.59 | 186.63 | -38.73 | 105.38 | 105.22 | 197.34 | 81.09 | -58.91 | 0/30/0 | 0/30/0 | 2247.9/2000.0/2991.8 | 2000.0/2000.0/2984.6 | no | no | no | no |
| indexing | Slice | slice_step2 | 1024 | report | 652.23 | 393.69 | -39.64 | 310.44 | 308.09 | 339.89 | 86.20 | -74.64 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2970.0 | 2000.0/2000.0/2984.3 | no | no | no | no |
| indexing | Slice | slice_step2 | 4 | gate | 435.27 | 197.35 | -54.66 | 96.38 | 96.59 | 336.92 | 99.61 | -70.44 | 0/30/0 | 0/30/0 | 2000.0/2000.0/2993.1 | 2958.2/2000.0/2989.2 | no | no | no | no |
| indexing | Slice | slice_step2 | 64 | report | 452.20 | 203.76 | -54.94 | 103.28 | 103.97 | 347.86 | 98.53 | -71.68 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2970.0 | 2000.0/2000.0/2984.3 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 1024 | report | 1016.57 | 253.34 | -75.08 | 184.95 | 186.84 | 830.76 | 67.14 | -91.92 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2982.3 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum | 1024 | report | 1010.27 | 245.74 | -75.68 | 184.89 | 186.79 | 824.78 | 59.20 | -92.82 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2970.5 | 2000.0/2000.0/2000.0 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 4 | report | 972.60 | 220.80 | -77.30 | 124.86 | 126.41 | 846.73 | 92.95 | -89.02 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2989.2 | 2000.0/2000.0/2987.9 | no | no | no | no |
| reduce | Reduce | sum | 64 | report | 963.17 | 218.38 | -77.33 | 134.50 | 135.61 | 828.47 | 82.09 | -90.09 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2970.5 | 2000.0/2000.0/2977.9 | no | no | no | no |
| reduce | Reduce | sum | 4 | gate | 963.17 | 210.50 | -78.15 | 124.84 | 126.41 | 837.42 | 84.64 | -89.89 | 0/30/0 | 0/30/0 | 2000.0/2000.0/2989.4 | 2959.8/2000.0/2990.5 | no | no | no | no |

