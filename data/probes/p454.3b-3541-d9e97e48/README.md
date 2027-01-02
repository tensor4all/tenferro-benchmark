# p454.3b — evo2 before/after rows for tenferro-rs#3541 at d9e97e48 (seven small ops)

Quiet-host evo2 comparison of `tensor4all/tenferro-rs` PR #3541 new head `d9e97e48e63cd078edb5559aee73a21a3fd71940` (AFTER) against PR #3541 base `e28b504c99660ccd70c4de75fd2aa16b11958847` (BEFORE; squash of #3539), covering the seven small-op rows of the seven-row CPU overhead table, 1 thread (`taskset -c 0`), 5 launches per arm alternating AB in the same cell job.

Follow-up to p454.3 (tenferro-benchmark#754, a8374462 vs e28b504c). The table reports two quantities for every row: **the whole call** as #754 reported it (`ours/bare` on the gate row) and **the call minus the kernel**.

## Two columns: whole call and call minus kernel

- **Whole call:** `ours_median_ns/bare_median_ns` from the gate row (`matmul 2x2 bare=plan` for MatMul 2x2; `softmax softmax n=4` etc. for the ops), median across the 5 launches per arm.
- **Call minus kernel:**
  - Five op suites (Reduce, Slice, Reshape, Softmax, Norm): the harness prints no separate kernel-only row for these suites; its `bare` arm calls the bare plan/kernel on the same input. We therefore report the harness-printed `diff_median_ns` (median of the 30 paired per-block `ours - bare` differences), exactly what the harness gives; no subtraction is invented.
  - MatMul 2x2: the harness prints a kernel-only row `matmul 2x2 bare=one_item` (fixed-size SmallGemm kernel) alongside the gate row `matmul 2x2 bare=plan`. Call minus kernel is `ours_median_ns` (gate row, `bare=plan`) minus `bare_median_ns` (`bare=one_item` kernel-only row), paired within the same launch and then medianed across the 5 launches. The harness's own `diff_median_ns` on the gate row (`ours - bare_plan`) is kept as a separate column in the full table.

## Revisions and overlay

- **BEFORE (pr_base):** `e28b504c99660ccd70c4de75fd2aa16b11958847` with the six gate example sources overlaid from AFTER so the harness is identical in both arms (`crates/tenferro-ops/examples/{reduce,indexing,structural,softmax,norm,contraction}_cpu_overhead_gate.rs`).
- **AFTER (pr_head):** `d9e97e48e63cd078edb5559aee73a21a3fd71940` (tenferro-rs#3541 new head).
- **Example SHA-256 (identical both arms):**
  - reduce `df1b365ef8ac491a4b4b5ed1518b9c2aa3468ff93dfc0172cac2621ba6d7d2a7`
  - indexing `d413967562cda9d0365bdd79105201ae31f2e86e70ff7c80bb424bb3daf8e57e`
  - structural `75714def477a7e7eeb8d48cd80bc1a9767a8589935f508fe1a492e04fe131459`
  - softmax `e73c6048236fd012547c141a91104858edea5102e4d4fc4c5e7bc569c2a77c4a`
  - norm `d9b8ffa10ba40ab8b4f769ec7567c75f15d81b76358934a086517d6f0b9c8e03`
  - contraction `297b5524376c31a402db655f9bd1ad3892366d0930c8b64970a1fa5ebffdb86b`

## Binaries

Release build, default features, baseline target features, built with `rustc 1.100.1 (20ddd0171 2026-11-25);`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`, `-j4`, 4 CPUs, 30 min, nice 13000 (`logs/build.meta.txt`; SHA-256 verified before every launch):

| suite | BEFORE binary sha256 | AFTER binary sha256 |
| --- | --- | --- |
| reduce | `18e26be0cd8a60d97a744e55f59cb6a0bdacaf0c682e6b976976f0e986b4572d` | `13b1351d74e605e7765e07c34e03faba3a7c6d969f08765529eee8b77dac96fe` |
| indexing | `d47261c9daf31f3a85e6ba8ff34b365f48bc5cd73c40c468e068202f22f2f1ef` | `8a2d7c4a0d2d48cfc5ebc8944fc44d42130670edc5106a298527d98424c11f3c` |
| structural | `9ee1c0740e03056f3549d98163cb872c02b57694c0e673292b32ab329d0eb5d3` | `43e29a6e8c75f8bdac8e6e4d7de1737a45b13383e10b87109079331ad490d29b` |
| softmax | `ae2e985990267bcb6392472a61a442f04d0a3a6b3762a0c47a88cd28c4756732` | `e86728924f6c5511df6678907dfe59263c3410fc6fb8639bc66138b3a9475f2f` |
| norm | `2ea7e5d36bbc7a34f2d89a095a0dfe49964893ad2fa0fcaa72196e4fa1f97642` | `c3f00056608cfaf49845f10334f4b6748f048d6c0747cb68edcc0a9b80c1f28f` |
| contraction | `c61e6b4781e43ac7933222caf1f934ee397db7c11df309e49d51d47d0a69f6b2` | `3194bf15e46e1e015c6700093c9106caa28f4345a1dddc84fd5a186c8af0aec3` |

## Host and profile

- **Host:** evo2 (`EVO-X2`, AMD Ryzen AI MAX+ 395), Slurm partition `perf`, `--exclusive`, `nproc` 16, `nproc_all` 16, `Cpus_allowed_list` 0-15, measured pin `taskset -c 0`, observer CPU 8. Every row records `nproc=16` in `meta.txt`; the table carries it in `nproc`.
- **Fixed power profile:** governor `performance`, boost `0`, `scaling_max_freq=3000000`, verified before/after every launch.
- **MHz per row:** 1 ms `scaling_cur_freq` sampler on observer CPU 8; table columns give median/p5/p95 of the row windows. Row medians range 2973.5–2983.6 MHz (BEFORE) and 2973.0–2983.5 MHz (AFTER); p5 minima 2972.0 / 2971.6 MHz; p95 maxima 2986.3 / 2987.3 MHz.

## Cells (7 rows per launch)

- Reduce: `sum` n=4 (gate, 60 ns limit), `sum_keepdims` n=4 (report).
- Slice: `slice_step2` n=4 (gate).
- Reshape: `reshape` n=4 (gate).
- Softmax: `softmax` n=4 (gate).
- Norm: `layer_norm` n=4 (gate).
- MatMul: `matmul 2x2 bare=plan` (gate).

All six suites run in every launch. Five launches per arm per cell: 70 harvested rows (7 cells × 5 launches × 2 arms).

## Protocol

- **Class A Slurm jobs on evo2:**

| kind | cell | job id | dependency | time limit | nice | state | exit | runtime |
| --- | --- | --- | --- | --- | ---: | --- | --- | --- |
| build | before+after | 11187 | - | 00:30:00 | 13000 | COMPLETED | 0:0 | 00:15:52 |
| cell | 1t | 11188 | afterok:11187 | 00:15:00 | 11500 | COMPLETED | 0:0 | 00:06:01 |

  Logs in `logs/` (`build.<id>.log`, `build.meta.txt`, `cell-1t.<id>.log`, `test-only.log`); raw results in `results/cells-t1-<cell id>/`; scripts in `scripts/`.
- **Launches (AB pairing):** 5 launches per arm per cell; BEFORE and AFTER are paired in the same job, alternating in 5 rounds (`A B A B A B A B A B`, meta `order=AB-1` for BEFORE and `AB-2` for AFTER; A=BEFORE, B=AFTER).
- **Pin:** 1T `taskset -c 0`; **plain environment:** the six thread-limit variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `BLIS_NUM_THREADS`, `RAYON_NUM_THREADS`, `NUMEXPR_NUM_THREADS`) unset.
- **Idle gate:** 3 s (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`) before every launch.
- **Work folder:** `~/work/p454.3b-3541-d9e97e48` on evo2. Scripts start with `cd "$SLURM_SUBMIT_DIR"` and were submitted from the work folder; results and logs copied into this probe directory.

## Outcome

- Harvested 70 rows from 7 cells (5 launches per arm per cell).
- Gate rows (60 ns limit): Reduce sum 0/5/0→3/2/0, Slice slice_step2 0/5/0→0/5/0, Reshape reshape 0/5/0→0/5/0, Softmax softmax 0/5/0→0/5/0, Norm layer_norm 0/5/0→0/5/0, MatMul matmul 0/5/0→0/5/0 (BEFORE→AFTER PASS/FAIL/INVALID).
- **Focus — Softmax and MatMul 2x2 (the regressed rows):**
  - Softmax softmax: whole call BEFORE 198.76/116.25 ns → AFTER 196.28/114.68 ns (-1.25 %, ratio 0.988); call minus kernel BEFORE 83.37 ns → AFTER 82.79 ns (-0.70 %, ratio 0.993).
  - MatMul matmul: whole call BEFORE 232.80/118.86 ns → AFTER 231.97/118.72 ns (-0.36 %, ratio 0.996); call minus kernel BEFORE 215.97 ns → AFTER 215.15 ns (-0.38 %, ratio 0.996).
- Whole-call delta (`whole_delta_pct`, AFTER vs BEFORE `ours_median_ns`): Reduce sum -12.00 %; Reduce sum_keepdims -12.15 %; Slice slice_step2 -7.95 %; Reshape reshape -2.46 %; Softmax softmax -1.25 %; Norm layer_norm -10.62 %; MatMul matmul -0.36 %.
- Call-minus-kernel delta: Reduce sum -30.72 %; Reduce sum_keepdims -27.96 %; Slice slice_step2 -12.02 %; Reshape reshape -7.03 %; Softmax softmax -0.70 %; Norm layer_norm -20.47 %; MatMul matmul -0.38 %.

## Per-op summary (BEFORE → AFTER, two columns)

| op | row | n | role | whole call BEFORE ours/bare ns | whole call AFTER ours/bare ns | whole ratio | whole delta % | call-minus-kernel BEFORE ns | call-minus-kernel AFTER ns | cmk ratio | cmk delta % |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reduce | sum | 4 | gate | 210.72/126.38 | 185.44/126.05 | 0.880 | -12.00 | 86.58 | 59.98 | 0.693 | -30.72 |
| Reduce | sum_keepdims | 4 | report | 219.92/125.90 | 193.20/126.22 | 0.879 | -12.15 | 94.00 | 67.72 | 0.720 | -27.96 |
| Slice | slice_step2 | 4 | gate | 197.91/99.49 | 182.17/98.39 | 0.920 | -7.95 | 95.62 | 84.13 | 0.880 | -12.02 |
| Reshape | reshape | 4 | gate | 186.11/105.14 | 181.53/106.30 | 0.975 | -2.46 | 81.09 | 75.39 | 0.930 | -7.03 |
| Softmax | softmax | 4 | gate | 198.76/116.25 | 196.28/114.68 | 0.988 | -1.25 | 83.37 | 82.79 | 0.993 | -0.70 |
| Norm | layer_norm | 4 | gate | 168.35/81.24 | 150.47/81.79 | 0.894 | -10.62 | 87.00 | 69.19 | 0.795 | -20.47 |
| MatMul | matmul |  | gate | 232.80/118.86 | 231.97/118.72 | 0.996 | -0.36 | 215.97 | 215.15 | 0.996 | -0.38 |

## Full table (all harvested columns)

| suite | op | case | n | role | nproc | before_whole_ours_bare_ns | after_whole_ours_bare_ns | ratio_after_over_before | whole_delta_pct | before_call_minus_kernel_ns | after_call_minus_kernel_ns | call_minus_kernel_ratio | call_minus_kernel_delta_pct | before_diff_med_ns | after_diff_med_ns | diff_delta_pct | before_PASS_FAIL_INVALID | after_PASS_FAIL_INVALID | mhz_before_med_p5_p95 | mhz_after_med_p5_p95 | slow_gt1_whole | slow_gt3_whole | slow_gt1_call_minus_kernel | slow_gt3_call_minus_kernel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| reduce | Reduce | sum | 4 | gate | 16 | 210.72/126.38 | 185.44/126.05 | 0.880 | -12.00 | 86.58 | 59.98 | 0.693 | -30.72 | 86.58 | 59.98 | -30.72 | 0/5/0 | 3/2/0 | 2976.8/2973.8/2984.5 | 2977.1/2974.3/2985.1 | no | no | no | no |
| reduce | Reduce | sum_keepdims | 4 | report | 16 | 219.92/125.90 | 193.20/126.22 | 0.879 | -12.15 | 94.00 | 67.72 | 0.720 | -27.96 | 94.00 | 67.72 | -27.96 | 0/0/0 | 0/0/0 | 2974.9/2972.9/2982.8 | 2976.7/2974.3/2982.5 | no | no | no | no |
| indexing | Slice | slice_step2 | 4 | gate | 16 | 197.91/99.49 | 182.17/98.39 | 0.920 | -7.95 | 95.62 | 84.13 | 0.880 | -12.02 | 95.62 | 84.13 | -12.02 | 0/5/0 | 0/5/0 | 2975.9/2973.3/2983.3 | 2977.2/2975.4/2982.5 | no | no | no | no |
| structural | Reshape | reshape | 4 | gate | 16 | 186.11/105.14 | 181.53/106.30 | 0.975 | -2.46 | 81.09 | 75.39 | 0.930 | -7.03 | 81.09 | 75.39 | -7.03 | 0/5/0 | 0/5/0 | 2978.5/2975.2/2984.8 | 2977.7/2975.0/2985.9 | no | no | no | no |
| softmax | Softmax | softmax | 4 | gate | 16 | 198.76/116.25 | 196.28/114.68 | 0.988 | -1.25 | 83.37 | 82.79 | 0.993 | -0.70 | 83.37 | 82.79 | -0.70 | 0/5/0 | 0/5/0 | 2976.0/2972.4/2983.9 | 2974.8/2971.6/2982.5 | no | no | no | no |
| norm | Norm | layer_norm | 4 | gate | 16 | 168.35/81.24 | 150.47/81.79 | 0.894 | -10.62 | 87.00 | 69.19 | 0.795 | -20.47 | 87.00 | 69.19 | -20.47 | 0/5/0 | 0/5/0 | 2977.4/2972.0/2986.3 | 2975.4/2971.6/2981.9 | no | no | no | no |
| contraction | MatMul | matmul |  | gate | 16 | 232.80/118.86 | 231.97/118.72 | 0.996 | -0.36 | 215.97 | 215.15 | 0.996 | -0.38 | 113.24 | 111.89 | -1.19 | 0/5/0 | 0/5/0 | 2978.4/2974.8/2985.2 | 2977.7/2974.2/2987.3 | no | no | no | no |

