# p454.3 — evo2 before/after rows for tenferro-rs#3541 (seven small ops)

Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3541 head
`a8374462f3d2f3b5fc23e2e92a05c4bfcf06fa2d` (AFTER) against PR #3541 base
`e28b504c99660ccd70c4de75fd2aa16b11958847` (BEFORE; squash of #3539), covering the seven small-op
rows of the seven-row CPU overhead table. Requested by the owner's 2027-01-02
item 2; submitted before the 424 rows.

## Revisions and overlay

- **BEFORE (pr_base):** `e28b504c99660ccd70c4de75fd2aa16b11958847` with the six gate example
  sources overlaid from AFTER so the harness is identical in both arms
  (`crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm,contraction}_cpu_overhead_gate.rs`).
- **AFTER (pr_head):** `a8374462f3d2f3b5fc23e2e92a05c4bfcf06fa2d` (tenferro-rs#3541 head).
- **Example SHA-256 (identical both arms):**
  - reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
  - indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
  - structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
  - softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
  - norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`
  - contraction `6e2cfe151ad5d7fda6ad8f433aefcdaa4c53470e35b3ff7b5bf58087811cc52e`

## Binaries

Release build, default features, baseline target features, built with
`rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`,
`-j4`, 4 CPUs, 30 min, nice 23000 (`logs/build.meta.txt`; SHA-256 verified
before every launch):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` | `16225dee9c68fc1dc4dfccc2466f8575396c1179ba4a8442f0ded2516ea3d2e4` |
| indexing | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` | `9c9e9d2bb5426f45809493b5eb1526b7d62f33f09ec1a7bfb5465aa421c16b8f` |
| structural | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` | `9de5d5652ecc0f511f8511f8a1ffbbf088040b1a80a81a4008a2e2fe8abc0fb1` |
| softmax | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` | `5e31f0929faa864a6e92c78009bad21122de955d3c26e8a84fef47a5595b88be` |
| norm | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` | `6e96d71bd003835546707cfe59752998cebb0fa87e9dc403dd971ee2667cc7f9` |
| contraction | `b80bc959744b2a807ecc39ca912b9ac4c57ff987b9d0361cd5d2dde355e05071` | `df0b790a75578fc9376b3fddc8941163700337017a24cd15373b32297a7aaecb` |

## Host and profile

- **Host:** evo2 (`EVO-X2`, AMD Ryzen AI MAX+ 395), Slurm partition `perf`,
  `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15,
  measured pin `taskset -c 0`, observer CPU 8. Every row records `nproc=16`
  in `meta.txt`; the table carries it in `nproc`.
- **Fixed power profile:** governor `performance`, boost `0`,
  `scaling_max_freq=3000000` (3.0 GHz cap), verified before/after every launch.
- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table
  columns give median/p5/p95 of the row windows. Row medians range
  2978.8–2982.2 MHz (BEFORE) and 2979.2–2982.0 MHz (AFTER); p5 minima
  2960.3 / 2959.6 MHz; p95 maxima 2988.1 / 2987.6 MHz.

## Cells (7 rows per launch)

- Reduce: `sum` n=4 (gate, 60 ns limit), `sum_keepdims` n=4 (report).
- Slice: `slice_step2` n=4 (gate).
- Reshape: `reshape` n=4 (gate).
- Softmax: `softmax` n=4 (gate).
- Norm: `layer_norm` n=4 (gate).
- MatMul: `matmul 2x2 bare=plan` (gate).

All six suites run in every launch. Five launches per arm per cell: 70
harvested rows (7 cells × 5 launches × 2 arms).

## Protocol

- **Class B Slurm jobs on evo2 (both COMPLETED, exit `0:0`, from `jobcomp.log`):**

| job id | name | role | cpus | time limit | nice | state | exit | wall |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| 11140 | `B-p454.3-build` | build both revisions | 4 | 00:30:00 | 23000 | COMPLETED | 0:0 | 00:15:53 (10:45:44–11:01:37) |
| 11141 | `B-p454.3-cell-1t` | cells, 5 rounds | 16 | 00:10:00 | 21000 | COMPLETED | 0:0 | 00:06:01 (11:01:37–11:07:38) |

  Job 11141 depended on `afterok:11140`. Logs in `logs/`
  (`build.11140.log`, `build.meta.txt`, `cell-1t.11141.log`, `test-only.log`);
  raw results in `results/cells-t1-11141/`; scripts in `scripts/`.
- **Launches (ABBA pairing):** 5 launches per arm per cell; BEFORE and AFTER
  are paired in the same job, alternating in 5 rounds (`A B A B A B A B A B`,
  meta `order=AB-1` for BEFORE and `AB-2` for AFTER; A=BEFORE, B=AFTER).
- **Pin:** 1T `taskset -c 0`; **plain environment:** the six thread-limit
  variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
  `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`,
  `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Work folder:** `~/work/p454.3-3541-a8374462` on evo2. Scripts start with
  `cd "$SLURM_SUBMIT_DIR"` and were submitted from the work folder; results and
  logs copied into this probe directory.

## Outcome

- Build 11140 succeeded (both revisions, 12 binaries, SHA-256 verified) and
  cell job 11141 completed all 6 suites × 5 rounds × 2 arms (70 rows harvested
  from 7 cells).
- Gate rows (n=4, 60 ns limit): all 6 gate rows are 0 PASS / 5 FAIL / 0
  INVALID in both arms; all rows `valid=true`.
- On `ours_delta_pct` (AFTER vs BEFORE `ours_median_ns`): 2 cells are more
  than 3 % slower — Softmax `softmax` n=4 +24.55 % (ratio 1.246) and MatMul
  `matmul 2x2 bare=plan` +4.00 % (ratio 1.040); Reshape `reshape` n=4 is
  +1.87 % (ratio 1.019). The other four rows improve: Reduce `sum` -5.21 %
  (ratio 0.948), Reduce `sum_keepdims` -6.40 % (ratio 0.936), Slice
  `slice_step2` -12.68 % (ratio 0.873), Norm `layer_norm` -11.64 % (ratio
  0.884).
- `diff_delta_pct` (AFTER vs BEFORE `diff_median_ns` = ours - bare) flags
  >3 % on Reshape +3.97 %, Softmax +53.99 %, MatMul +13.64 %; the four
  improving rows are -13.11 %, -12.41 %, -25.75 % and -23.72 %.

## Per-op summary (BEFORE → AFTER, ratio, ABBA)

| op | row | n | role | BEFORE ns | AFTER ns | ratio (AFTER/BEFORE) | delta % | ABBA (launches/arm) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| Reduce | sum | 4 | gate | 210.75 | 199.77 | 0.948 | -5.21 | 5 / 5 |
| Reduce | sum_keepdims | 4 | report | 220.98 | 206.83 | 0.936 | -6.40 | 5 / 5 |
| Slice | slice_step2 | 4 | gate | 193.59 | 169.04 | 0.873 | -12.68 | 5 / 5 |
| Reshape | reshape | 4 | gate | 185.15 | 188.61 | 1.019 | 1.87 | 5 / 5 |
| Softmax | softmax | 4 | gate | 200.59 | 249.84 | 1.246 | 24.55 | 5 / 5 |
| Norm | layer_norm | 4 | gate | 167.99 | 148.44 | 0.884 | -11.64 | 5 / 5 |
| MatMul | matmul |  | gate | 230.30 | 239.51 | 1.040 | 4.00 | 5 / 5 |

## Full table (all harvested columns)

| suite | op | case | n | role | nproc | before_ours_med_ns | after_ours_med_ns | ratio_after_over_before | ours_delta_pct | before_bare_med_ns | after_bare_med_ns | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | slow_gt1_ours | slow_gt3_ours | slow_gt1_diff | slow_gt3_diff |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reduce | Reduce | sum | 4 | gate | 16 | 210.75 | 199.77 | 0.948 | -5.21 | 126.36 | 125.67 | 84.79 | 73.67 | -13.11 | 0/5/0 | 0/5/0 | 2981.0/2966.6/2986.0 | 2980.5/2960.8/2985.6 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 4 | report | 16 | 220.98 | 206.83 | 0.936 | -6.40 | 126.42 | 126.17 | 92.47 | 80.99 | -12.41 | 0/0/0 | 0/0/0 | 2979.5/2966.9/2982.7 | 2979.8/2959.6/2982.4 | no | no | no | no |
| indexing | Slice | slice_step2 | 4 | gate | 16 | 193.59 | 169.04 | 0.873 | -12.68 | 97.09 | 96.63 | 95.38 | 70.82 | -25.75 | 0/5/0 | 0/5/0 | 2980.4/2967.4/2982.8 | 2980.2/2966.3/2986.9 | no | no | no | no |
| structural | Reshape | reshape | 4 | gate | 16 | 185.15 | 188.61 | 1.019 | 1.87 | 106.72 | 105.14 | 79.15 | 82.29 | 3.97 | 0/5/0 | 0/5/0 | 2980.8/2968.3/2987.4 | 2981.3/2968.9/2987.6 | yes | no | yes | yes |
| softmax | Softmax | softmax | 4 | gate | 16 | 200.59 | 249.84 | 1.246 | 24.55 | 115.16 | 119.52 | 85.19 | 131.18 | 53.99 | 0/5/0 | 0/5/0 | 2978.8/2961.0/2983.4 | 2979.2/2972.8/2985.9 | yes | yes | yes | yes |
| norm | Norm | layer_norm | 4 | gate | 16 | 167.99 | 148.44 | 0.884 | -11.64 | 84.29 | 84.47 | 83.67 | 63.82 | -23.72 | 0/5/0 | 0/5/0 | 2979.7/2962.2/2985.6 | 2979.8/2973.1/2984.9 | no | no | no | no |
| contraction | MatMul | matmul |  | gate | 16 | 230.30 | 239.51 | 1.040 | 4.00 | 120.47 | 119.07 | 105.51 | 119.90 | 13.64 | 0/5/0 | 0/5/0 | 2982.2/2960.3/2988.1 | 2982.0/2975.5/2986.7 | yes | yes | yes | yes |

