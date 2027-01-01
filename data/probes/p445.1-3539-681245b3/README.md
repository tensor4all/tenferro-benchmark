# p445.1 — evo2 before/after rows for tenferro-rs#3539 (T14b, five stage-2 ops)

Quiet-host evo2 before/after timing rows for `tensor4all/tenferro-rs` PR #3539
(branch `redesign/one-route`, T14b: Reduce, Slice, Reshape, Softmax, Norm CPU
dispatch overhead), requested by the owner's merge condition.

## Revisions

- **BEFORE (pr_base):** `555aa459d1314bff57befeae1ac8eb0e66e7bb52` — production code is entirely this base
  commit; the five expanded gate harness examples are overlaid from
  `681245b31c50cc5761f05fabbcbd94d9e6035ff0` (identical to
  `a0ddf738609b832a1e0f0ad58bfdaf7691fd14e0`, the harness revision of the PR
  body's local table), because the base tree still has the pre-expansion
  harnesses without the 16384/262144/strided/masked cells. The before/after
  trees are `git archive <rev>` extractions (BEFORE with the five example files
  overlaid); each job verifies a SHA-256 manifest of its tree plus the five
  example hashes.
- **AFTER (pr_head):** `681245b31c50cc5761f05fabbcbd94d9e6035ff0` — PR head.

## Binaries and harnesses

Example SHA-256 (identical BEFORE/AFTER, overlaid for BEFORE):
- reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
- indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
- structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
- softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
- norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`

Binary SHA-256 (release build, default features, baseline target features):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `62c09b0e31182bb6e1721ea009891be8ba3d3cd233409e09e8f0d6aa260527da` | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` |
| indexing | `36b0aeef597cdaf9126359fd8d3f562b5ffdd8d6aac039770fb04e7bdb63ab8e` | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` |
| structural | `c6b652fc4bc2552f2e98f344a9a6365fe133798f2747568eea65f7f3fefee017` | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` |
| softmax | `4156bdbb99f06ea4e63550fde394ff92516f4871efef98ef83072313a9569393` | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` |
| norm | `f8d09e28ee34e7b257b4583c71f91b0e3b0d62df6176f811ddfbaf4051570f1e` | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` |

Built in jobs 10877 (BEFORE) / 10878 (AFTER) with `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`; `-j4`, 4 CPUs, 30 min, nice 13000. `logs/build-before.10872.log` and `logs/build-after.10873.log` are failed early attempts before the trees were git archives (no Slurm job entry); 10877/10878 succeeded.

## Host and profile

- **Host:** `EVO-X2` (AMD Ryzen AI MAX+ 395), Slurm partition `perf`, `--exclusive`,
  `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15, observer CPU 8.
- **Fixed profile:** governor `performance`, boost `0`, `scaling_max_freq=3000000`
  (3.0 GHz cap), verified before/after every launch.
- **MHz per row:** 1 ms `scaling_cur_freq` sampler on the observer CPU; table columns
  give median/p5/p95 of the row windows. 1T medians 2972.7–2984.4 MHz (p5 min
  2964.4, p95 max 2989.0). 4T sampled 2000.0 MHz (minimum cpufreq) on many rows
  (24/33 AFTER and 31/33 BEFORE rows have a 2000.0 MHz median); 4T wall times match
  1T within ~1% and 4T is secondary.

## Protocol

- **Jobs:** build-before `10877` (4 CPUs, 30 min, nice 13000, `-j4`), build-after
  `10878` (same); cell 1T `10879` (`afterok:10877:10878`, 15 min, nice 11500,
  pin `taskset -c 0`); cell 4T `10880` (`afterok:10877:10878,afterany:10879`,
  15 min, nice 11500, pin `taskset -c 0-3`). All COMPLETED, exit `0:0`
  (`jobcomp.log`; `events.log`). Work folder on evo2: `~/work/p445.1-3539-681245b3`.
- **Pins:** 1T `taskset -c 0` (job 10879), 4T `taskset -c 0-3` (job 10880). The five
  gate harnesses are single-threaded by design (one process, one thread), so the 4T
  job differs only in the allowed CPU set; 4T is secondary.
- **Plain environment:** `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS` all UNSET (recorded
  per launch).
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **ABBA:** 3 rounds = 6 launches per arm per suite per cell (`before/after/after/before`
  repeated 3 times); all five suites in each cell job.
- **Per row:** median of 30 paired per-call block differences (`ours - bare`); A/A
  control `<= max(5 ns, 10% of bare median)`; INVALID is never PASS. Every launch
  records host, nproc, Cpus_allowed_list, env SET/UNSET, exact command, binary
  sha256 and Slurm job id; every row records MHz median/p5/p95.

## Cells (33 per launch)

- Reduce: `sum` n=4, 64, 1024, 16384, 262144; `sum_keepdims` n=4, 1024;
  `sum_strided` n=64 (stride 2).
- Slice: `slice_step2` n=4, 64, 1024, 16384, 262144; `slice_strided_in` n=64.
- Reshape: `reshape` n=4, 64, 1024, 16384, 262144; `reshape_strided_in` n=64.
- Softmax: `softmax` n=4, 64, 1024, 16384, 262144; `softmax_strided_in` n=64;
  `softmax_masked` n=64.
- Norm: `layer_norm` n=4, 64, 1024, 16384, 262144; `layer_norm_strided_in` n=64.

33 cells total (8 Reduce + 6 Slice + 6 Reshape + 7 Softmax + 6 Norm). Gate rows:
n=4 of the five main cases (Reduce `sum`, Slice `slice_step2`, Reshape `reshape`,
Softmax `softmax`, Norm `layer_norm`), absolute limit 60 ns; the other 28 rows are
report-only.

## Gate rows and merge rule

- **Gate rows (n=4, 60 ns limit):** all five are FAIL in 6/6 launches for both
  BEFORE and AFTER (0 PASS / 6 FAIL / 0 INVALID per arm), all `valid=true`.
  - Norm `layer_norm` n=4 (t1): diff 139.43 -> 79.85 ns (ours 222.34 -> 164.77 ns), gate 0/6/0 -> 0/6/0.
  - Softmax `softmax` n=4 (t1): diff 162.73 -> 84.73 ns (ours 284.99 -> 199.34 ns), gate 0/6/0 -> 0/6/0.
  - Reshape `reshape` n=4 (t1): diff 197.68 -> 79.80 ns (ours 305.19 -> 188.28 ns), gate 0/6/0 -> 0/6/0.
  - Slice `slice_step2` n=4 (t1): diff 341.72 -> 93.28 ns (ours 437.47 -> 191.12 ns), gate 0/6/0 -> 0/6/0.
  - Reduce `sum` n=4 (t1): diff 831.75 -> 88.50 ns (ours 956.13 -> 212.18 ns), gate 0/6/0 -> 0/6/0.
  - Norm `layer_norm` n=4 (t4): diff 144.80 -> 83.62 ns (ours 227.21 -> 168.12 ns), gate 0/6/0 -> 0/6/0.
  - Softmax `softmax` n=4 (t4): diff 167.44 -> 83.70 ns (ours 286.27 -> 199.84 ns), gate 0/6/0 -> 0/6/0.
  - Reshape `reshape` n=4 (t4): diff 196.60 -> 81.13 ns (ours 303.88 -> 187.30 ns), gate 0/6/0 -> 0/6/0.
  - Slice `slice_step2` n=4 (t4): diff 339.62 -> 97.54 ns (ours 435.57 -> 192.43 ns), gate 0/6/0 -> 0/6/0.
  - Reduce `sum` n=4 (t4): diff 829.44 -> 83.38 ns (ours 956.91 -> 209.87 ns), gate 0/6/0 -> 0/6/0.
- **Rule:** no path more than 3 % slower (AFTER/BEFORE) for the merge; a cell
  over 1 % is repeated with more rounds; a cell over 3 % stays a FAIL.
- **Outcome:** 0 cells over 3 %; 1 cell over 1 % and under 3 % — Reshape
  `reshape` n=262144, 1T +1.58 %, 4T +1.18 % (flagged for the follow-up repeat;
  see `repeat/README.md`). All other cells are under 1 %.
- **Follow-up repeat (jobs 10894/10896, 15 ABBA rounds):** Reshape `reshape`
  n=262144 is 1T +1.50 % (50926.40 -> 51690.90 ns) and 4T -4.00 %
  (55493.30 -> 53275.80 ns); still no cell over 3 %, and no new cell over 1 %.
  Both jobs COMPLETED exit `0:0` (wall 00:17:25 / 00:17:27).

## Path-count verification note (PR body)

At `681245b31`, `cargo run --locked -p tenferro-ops --features path-counters
--example ops_path_counts` passes all path-count and PlanCache assertions for the
measured shapes and controls: the measured Reduce and Slice rows take the cached
plan (e.g. `sum n=4`: 220/220 cached, 0 fallback; `slice_step2 n=4`: 220/220
cached, 0 fallback), the measured Reshape, Softmax and Norm rows take the direct
path (e.g. `reshape n=4`: 200/200 direct, 0 fallback; `softmax n=4`: 200/200
direct; `layer_norm n=4`: 200/200 direct), and the negative controls take the
fallback (strided n=64 for all five ops, `softmax n=64 (masked)`, `norm n=64
(affine)`: 0 direct/cached, 100 fallback). The PR body's path-count section
records the per-shape call counts.

## Summary

- Worst cell ratio (AFTER/BEFORE ours): Reshape `reshape` n=262144 at t1: 1.58 % in the 6-launch cell jobs, 1.50 % in the 15-round repeat.
- Cells over 3 %: 0 (0 rows). Cells 1–3 %: 1 (Reshape reshape n=262144: t1 1.58 % cell / 1.50 % repeat; t4 1.18 % cell, -4.00 % repeat).
- Gate rows: 5 rows × 2 arms × 2 thread jobs × 6 launches = 120/120 FAIL (0 PASS, 0 INVALID); all FAIL both BEFORE and AFTER. The repeat repeats this with 30 launches per arm per thread (0 PASS / 30 FAIL / 0 INVALID on every gate row).

## Harvest and tables

`python3 scripts/harvest.py .` from this directory regenerates `rows.tsv`,
`rows.csv`, `summary-arms.tsv`, `table.tsv`, `table.csv`, `table.md` and this
`README.md` (README.md and table.md are identical). 792 raw rows harvested: 2 cell
jobs × 2 arms × 6 launches × 33 cells = 66 unique cells × 6 launches × 2 arms.

Primary metric: `ours_delta_pct` = AFTER/BEFORE `ours_median_ns` (raw path time).
`diff_delta_pct` compares AFTER/BEFORE `diff_median_ns` (`ours - bare`) and is
noisy for small diffs; gate PASS/FAIL is on the n=4 60 ns limit. Rows are ordered
with cells over 3 % first, then 1–3 %, then under 1 % (descending ratio within
each bucket).

## t1 cell job (job 10879, taskset -c 0)

| suite | op | case | n | role | slow_bucket | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| structural | Reshape | reshape | 262144 | report | 1-3% | 51174.40 | 51982.80 | 1.58 | 52700.35 | 51790.40 | 928.95 | 756.95 | -18.52 | 0/0/0 | 0/0/0 | 2976.5/2970.4/2981.4 | 2975.1/2971.0/2983.0 |  |
| norm | Norm | layer_norm | 262144 | report | <1% | 323216.90 | 323324.90 | 0.03 | 322757.90 | 322839.40 | 551.05 | 533.95 | -3.10 | 0/0/0 | 0/0/0 | 2978.6/2973.6/2983.1 | 2976.2/2973.4/2983.0 |  |
| softmax | Softmax | softmax | 262144 | report | <1% | 390559.33 | 390386.00 | -0.04 | 393169.50 | 392272.83 | -2413.16 | -1263.34 | 47.65 | 0/0/0 | 0/0/0 | 2976.9/2972.9/2983.8 | 2976.4/2974.4/2983.1 |  |
| norm | Norm | layer_norm | 16384 | report | <1% | 20428.49 | 20352.75 | -0.37 | 20218.74 | 20214.75 | 224.16 | 135.36 | -39.61 | 0/0/0 | 0/0/0 | 2977.8/2974.8/2984.0 | 2978.2/2975.6/2985.1 |  |
| indexing | Slice | slice_step2 | 262144 | report | <1% | 46240.05 | 45985.05 | -0.55 | 45761.50 | 45680.05 | 494.95 | 346.55 | -29.98 | 0/0/0 | 0/0/0 | 2975.6/2965.5/2982.3 | 2972.7/2964.4/2978.4 |  |
| softmax | Softmax | softmax | 16384 | report | <1% | 23284.25 | 23157.25 | -0.55 | 23522.25 | 23310.25 | -248.90 | -94.00 | 62.23 | 0/0/0 | 0/0/0 | 2976.8/2973.9/2983.1 | 2976.8/2974.3/2983.5 |  |
| reduce | Reduce | sum | 262144 | report | <1% | 27502.60 | 26441.15 | -3.86 | 26872.10 | 26799.65 | 590.95 | -150.45 | -125.46 | 0/0/0 | 0/0/0 | 2976.6/2969.8/2981.4 | 2976.3/2970.2/2982.9 |  |
| norm | Norm | layer_norm | 1024 | report | <1% | 1423.51 | 1363.81 | -4.19 | 1283.51 | 1282.36 | 139.65 | 81.80 | -41.42 | 0/0/0 | 0/0/0 | 2978.7/2976.2/2985.3 | 2979.1/2976.8/2985.2 |  |
| norm | Norm | layer_norm_strided_in | 64 | report | <1% | 807.29 | 771.64 | -4.42 | 168.01 | 166.23 | 638.91 | 605.01 | -5.31 | 0/0/0 | 0/0/0 | 2981.7/2978.0/2987.1 | 2979.8/2976.2/2984.9 |  |
| structural | Reshape | reshape | 16384 | report | <1% | 2230.68 | 2123.68 | -4.80 | 2082.19 | 2080.82 | 150.00 | 38.13 | -74.58 | 0/0/0 | 0/0/0 | 2976.6/2974.7/2983.7 | 2977.6/2976.1/2985.8 |  |
| softmax | Softmax | softmax | 1024 | report | <1% | 1216.77 | 1142.46 | -6.11 | 1100.67 | 1099.47 | 119.29 | 45.79 | -61.61 | 0/0/0 | 0/0/0 | 2977.4/2975.1/2984.0 | 2977.5/2976.1/2983.5 |  |
| reduce | Reduce | sum_strided | 64 | report | <1% | 983.54 | 920.00 | -6.46 | 147.57 | 147.13 | 836.71 | 771.44 | -7.80 | 0/0/0 | 0/0/0 | 2981.1/2976.1/2986.5 | 2980.3/2976.3/2986.0 |  |
| indexing | Slice | slice_strided_in | 64 | report | <1% | 454.46 | 424.69 | -6.55 | 103.38 | 105.45 | 351.31 | 318.69 | -9.29 | 0/0/0 | 0/0/0 | 2984.4/2979.8/2989.0 | 2982.7/2973.0/2984.9 |  |
| softmax | Softmax | softmax_strided_in | 64 | report | <1% | 800.01 | 742.31 | -7.21 | 169.68 | 164.63 | 629.88 | 575.80 | -8.59 | 0/0/0 | 0/0/0 | 2979.4/2976.6/2986.7 | 2979.2/2976.7/2985.4 |  |
| indexing | Slice | slice_step2 | 16384 | report | <1% | 3241.15 | 2989.04 | -7.78 | 2907.16 | 2903.16 | 334.72 | 85.34 | -74.50 | 0/0/0 | 0/0/0 | 2980.6/2975.7/2985.4 | 2977.6/2974.3/2984.2 |  |
| structural | Reshape | reshape_strided_in | 64 | report | <1% | 563.42 | 488.97 | -13.21 | 302.01 | 297.99 | 260.34 | 190.62 | -26.78 | 0/0/0 | 0/0/0 | 2980.7/2975.8/2984.7 | 2979.6/2976.3/2986.6 |  |
| norm | Norm | layer_norm | 64 | report | <1% | 310.74 | 259.43 | -16.51 | 167.63 | 163.36 | 143.05 | 96.13 | -32.80 | 0/0/0 | 0/0/0 | 2977.9/2975.0/2984.7 | 2979.6/2974.9/2985.2 |  |
| softmax | Softmax | softmax_masked | 64 | report | <1% | 450.02 | 348.07 | -22.65 | 177.81 | 174.25 | 271.25 | 172.69 | -36.34 | 0/0/0 | 0/0/0 | 2979.2/2975.9/2984.5 | 2978.9/2976.3/2984.1 |  |
| softmax | Softmax | softmax | 64 | report | <1% | 328.54 | 246.22 | -25.06 | 170.58 | 167.16 | 156.94 | 79.64 | -49.25 | 0/0/0 | 0/0/0 | 2977.2/2974.8/2983.7 | 2977.4/2975.5/2983.5 |  |
| norm | Norm | layer_norm | 4 | gate | <1% | 222.34 | 164.77 | -25.89 | 82.65 | 84.37 | 139.43 | 79.85 | -42.73 | 0/6/0 | 0/6/0 | 2976.4/2973.7/2983.1 | 2976.4/2964.5/2987.9 |  |
| softmax | Softmax | softmax | 4 | gate | <1% | 284.99 | 199.34 | -30.05 | 120.45 | 114.74 | 162.73 | 84.73 | -47.93 | 0/6/0 | 0/6/0 | 2976.0/2973.4/2983.6 | 2976.8/2973.5/2986.4 |  |
| structural | Reshape | reshape | 1024 | report | <1% | 357.34 | 240.64 | -32.66 | 188.79 | 188.20 | 167.54 | 50.00 | -70.16 | 0/0/0 | 0/0/0 | 2978.3/2975.8/2984.3 | 2977.6/2975.9/2985.6 |  |
| structural | Reshape | reshape | 64 | report | <1% | 318.39 | 201.36 | -36.76 | 112.91 | 113.51 | 203.46 | 84.41 | -58.51 | 0/0/0 | 0/0/0 | 2977.7/2973.7/2984.4 | 2977.6/2976.4/2984.7 |  |
| structural | Reshape | reshape | 4 | gate | <1% | 305.19 | 188.28 | -38.31 | 105.24 | 106.52 | 197.68 | 79.80 | -59.63 | 0/6/0 | 0/6/0 | 2977.6/2974.1/2985.0 | 2977.2/2975.9/2988.0 |  |
| reduce | Reduce | sum | 16384 | report | <1% | 1946.45 | 1186.20 | -39.06 | 1046.33 | 1036.09 | 890.98 | 144.98 | -83.73 | 0/0/0 | 0/0/0 | 2977.1/2973.9/2983.9 | 2976.0/2973.3/2982.2 |  |
| indexing | Slice | slice_step2 | 1024 | report | <1% | 654.78 | 396.38 | -39.46 | 311.84 | 315.54 | 343.04 | 75.00 | -78.14 | 0/0/0 | 0/0/0 | 2980.9/2976.7/2986.2 | 2980.1/2973.8/2984.9 |  |
| indexing | Slice | slice_step2 | 4 | gate | <1% | 437.47 | 191.12 | -56.31 | 96.66 | 99.23 | 341.72 | 93.28 | -72.70 | 0/6/0 | 0/6/0 | 2978.5/2974.6/2988.2 | 2976.7/2971.1/2985.9 |  |
| indexing | Slice | slice_step2 | 64 | report | <1% | 454.03 | 198.34 | -56.32 | 103.09 | 105.43 | 351.36 | 93.34 | -73.43 | 0/0/0 | 0/0/0 | 2980.6/2975.3/2985.0 | 2978.0/2973.6/2981.1 |  |
| reduce | Reduce | sum_keepdims | 1024 | report | <1% | 1019.97 | 254.14 | -75.08 | 186.59 | 185.54 | 835.22 | 68.10 | -91.85 | 0/0/0 | 0/0/0 | 2977.7/2976.1/2985.3 | 2977.8/2974.5/2982.2 |  |
| reduce | Reduce | sum | 1024 | report | <1% | 1001.27 | 246.99 | -75.33 | 186.09 | 186.14 | 817.18 | 60.44 | -92.60 | 0/0/0 | 0/0/0 | 2979.3/2975.9/2984.8 | 2977.6/2973.6/2982.1 |  |
| reduce | Reduce | sum_keepdims | 4 | report | <1% | 969.54 | 221.78 | -77.13 | 124.60 | 124.20 | 846.00 | 97.80 | -88.44 | 0/0/0 | 0/0/0 | 2979.1/2975.1/2983.5 | 2975.9/2974.0/2983.0 |  |
| reduce | Reduce | sum | 64 | report | <1% | 959.88 | 218.94 | -77.19 | 132.71 | 134.71 | 829.42 | 85.15 | -89.73 | 0/0/0 | 0/0/0 | 2979.6/2975.8/2983.8 | 2976.9/2974.1/2981.9 |  |
| reduce | Reduce | sum | 4 | gate | <1% | 956.13 | 212.18 | -77.81 | 124.73 | 123.72 | 831.75 | 88.50 | -89.36 | 0/6/0 | 0/6/0 | 2978.4/2975.9/2983.6 | 2976.5/2973.5/2988.9 |  |

## t4 cell job (job 10880, taskset -c 0-3, secondary)

| suite | op | case | n | role | slow_bucket | before_ours_med_ns | after_ours_med_ns | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | note |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| structural | Reshape | reshape | 262144 | report | 1-3% | 56008.20 | 56669.20 | 1.18 | 54915.80 | 55082.80 | 1399.05 | 1316.95 | -5.87 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| norm | Norm | layer_norm | 262144 | report | <1% | 323582.90 | 323653.50 | 0.02 | 323452.40 | 323323.90 | 192.05 | 117.50 | -38.82 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2962.3 | 2000.0/2000.0/2977.0 |  |
| softmax | Softmax | softmax | 262144 | report | <1% | 391479.50 | 391204.50 | -0.07 | 393347.67 | 393499.33 | -2043.33 | -2166.50 | -6.03 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2960.8 |  |
| norm | Norm | layer_norm | 16384 | report | <1% | 20449.85 | 20378.61 | -0.35 | 20215.37 | 20247.62 | 241.74 | 140.39 | -41.93 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2967.8 |  |
| softmax | Softmax | softmax | 16384 | report | <1% | 23266.75 | 23175.75 | -0.39 | 23566.80 | 23362.30 | -173.95 | -127.95 | 26.44 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| indexing | Slice | slice_step2 | 262144 | report | <1% | 46718.55 | 46311.55 | -0.87 | 45944.60 | 45990.55 | 709.00 | 384.00 | -45.84 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2977.3 | 2000.0/2000.0/2979.8 |  |
| reduce | Reduce | sum | 262144 | report | <1% | 28413.60 | 27328.20 | -3.82 | 27608.15 | 27425.60 | 979.00 | -192.05 | -119.62 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| norm | Norm | layer_norm_strided_in | 64 | report | <1% | 807.87 | 775.48 | -4.01 | 168.84 | 166.62 | 637.72 | 608.56 | -4.57 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2965.8 |  |
| structural | Reshape | reshape | 16384 | report | <1% | 2215.94 | 2114.05 | -4.60 | 2072.18 | 2082.55 | 143.88 | 26.62 | -81.50 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2963.7 |  |
| norm | Norm | layer_norm | 1024 | report | <1% | 1433.50 | 1363.06 | -4.91 | 1283.26 | 1279.76 | 150.94 | 85.69 | -43.23 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2953.6 | 2000.0/2000.0/2967.8 |  |
| indexing | Slice | slice_strided_in | 64 | report | <1% | 450.57 | 425.49 | -5.57 | 103.06 | 102.69 | 347.36 | 320.86 | -7.63 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2965.6 | 2000.0/2000.0/2000.0 |  |
| softmax | Softmax | softmax | 1024 | report | <1% | 1219.26 | 1140.97 | -6.42 | 1103.16 | 1093.27 | 119.10 | 50.52 | -57.58 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2964.1 |  |
| softmax | Softmax | softmax_strided_in | 64 | report | <1% | 796.08 | 742.21 | -6.77 | 168.16 | 165.07 | 629.18 | 576.05 | -8.44 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| indexing | Slice | slice_step2 | 16384 | report | <1% | 3244.40 | 2997.40 | -7.61 | 2892.65 | 2901.54 | 349.11 | 99.34 | -71.54 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2968.6 | 2480.6/2000.0/2973.4 |  |
| reduce | Reduce | sum_strided | 64 | report | <1% | 990.26 | 911.00 | -8.00 | 148.93 | 149.63 | 839.11 | 761.42 | -9.26 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2965.9 | 2000.0/2000.0/2000.0 |  |
| structural | Reshape | reshape_strided_in | 64 | report | <1% | 568.50 | 507.25 | -10.77 | 302.38 | 302.73 | 263.88 | 203.49 | -22.89 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2438.0 | 2000.0/2000.0/2000.0 |  |
| norm | Norm | layer_norm | 64 | report | <1% | 318.29 | 261.66 | -17.79 | 168.79 | 165.62 | 146.55 | 95.80 | -34.63 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2966.1 | 2000.0/2000.0/2967.6 |  |
| softmax | Softmax | softmax_masked | 64 | report | <1% | 448.92 | 347.57 | -22.58 | 177.43 | 174.72 | 270.50 | 172.04 | -36.40 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2959.7 |  |
| softmax | Softmax | softmax | 64 | report | <1% | 329.39 | 246.71 | -25.10 | 168.59 | 166.69 | 160.60 | 79.66 | -50.40 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2947.6 | 2472.3/2000.0/2964.1 |  |
| norm | Norm | layer_norm | 4 | gate | <1% | 227.21 | 168.12 | -26.01 | 82.43 | 84.89 | 144.80 | 83.62 | -42.25 | 0/6/0 | 0/6/0 | 2956.4/2000.0/2980.7 | 2000.0/2000.0/2972.3 |  |
| softmax | Softmax | softmax | 4 | gate | <1% | 286.27 | 199.84 | -30.19 | 119.00 | 115.82 | 167.44 | 83.70 | -50.01 | 0/6/0 | 0/6/0 | 2000.0/2000.0/2980.6 | 2952.1/2000.0/2981.3 |  |
| structural | Reshape | reshape | 1024 | report | <1% | 355.09 | 241.05 | -32.12 | 189.44 | 188.69 | 167.54 | 52.49 | -68.67 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2963.7 |  |
| structural | Reshape | reshape | 64 | report | <1% | 318.31 | 198.23 | -37.72 | 114.91 | 113.18 | 203.33 | 84.93 | -58.23 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2773.5 | 2478.6/2000.0/2971.2 |  |
| structural | Reshape | reshape | 4 | gate | <1% | 303.88 | 187.30 | -38.36 | 107.60 | 105.80 | 196.60 | 81.13 | -58.73 | 0/6/0 | 0/6/0 | 2000.0/2000.0/2972.6 | 2951.7/2000.0/2982.2 |  |
| reduce | Reduce | sum | 16384 | report | <1% | 1921.70 | 1181.60 | -38.51 | 1058.71 | 1043.46 | 869.73 | 141.24 | -83.76 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| indexing | Slice | slice_step2 | 1024 | report | <1% | 652.63 | 399.38 | -38.80 | 310.84 | 307.84 | 340.39 | 90.55 | -73.40 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2975.3 | 2479.9/2000.0/2973.4 |  |
| indexing | Slice | slice_step2 | 64 | report | <1% | 450.13 | 201.06 | -55.33 | 103.19 | 102.63 | 346.70 | 96.21 | -72.25 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2964.2 | 2474.2/2000.0/2973.4 |  |
| indexing | Slice | slice_step2 | 4 | gate | <1% | 435.57 | 192.43 | -55.82 | 95.55 | 95.25 | 339.62 | 97.54 | -71.28 | 0/6/0 | 0/6/0 | 2944.3/2000.0/2980.0 | 2473.0/2000.0/2973.4 |  |
| reduce | Reduce | sum_keepdims | 1024 | report | <1% | 1020.62 | 253.99 | -75.11 | 187.00 | 187.25 | 833.52 | 68.31 | -91.80 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| reduce | Reduce | sum | 1024 | report | <1% | 1004.77 | 245.30 | -75.59 | 186.64 | 187.30 | 818.77 | 59.59 | -92.72 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| reduce | Reduce | sum | 64 | report | <1% | 957.14 | 217.78 | -77.25 | 134.56 | 140.86 | 821.72 | 79.80 | -90.29 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2000.0 | 2000.0/2000.0/2000.0 |  |
| reduce | Reduce | sum_keepdims | 4 | report | <1% | 972.59 | 219.83 | -77.40 | 125.94 | 126.99 | 847.66 | 93.03 | -89.03 | 0/0/0 | 0/0/0 | 2000.0/2000.0/2970.5 | 2000.0/2000.0/2967.8 |  |
| reduce | Reduce | sum | 4 | gate | <1% | 956.91 | 209.87 | -78.07 | 126.00 | 126.80 | 829.44 | 83.38 | -89.95 | 0/6/0 | 0/6/0 | 2000.0/2000.0/2981.3 | 2474.4/2000.0/2975.3 |  |

