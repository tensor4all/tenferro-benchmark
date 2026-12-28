# `83a7384251d3dccba3f863c2c63f8d038e4fce92`: tenferro-rs#3342 softmax_row on evo2 vs `1419c5f5d4814ffb932091fefecb38587fd69167`

- **Measured `after` revision (40-hex):** `83a7384251d3dccba3f863c2c63f8d038e4fce92` (head of the open `tensor4all/tenferro-rs#3342` branch `perf/3138-m2-softmax-f64-masked-log`).
- **Branch / main:** the `after` branch does not contain current `main` (`99666418ed3522d8b4369101ccf3826fdb006a39`); `main` is 9 commits ahead of the merge base `1419c5f5d4814ffb932091fefecb38587fd69167` and the branch carries 2 commits (`02228b05`, `83a73842`), none of the 9 `main` commits touch softmax.
- **Measured `before` revision (40-hex):** `1419c5f5d4814ffb932091fefecb38587fd69167` (contained in `tensor4all/tenferro-rs` `main`, the PR base and merge base).
- **Harness revision (40-hex):** `6776ee489e22d1a440b7cc7aeb17f74fefdb10bb` (the evo2 harness checkout; the stage B scripts are added in this directory).
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 / AVX-512), `nproc=16`, `nproc --all=16` (16 logical CPUs, SMT off), Slurm `partition=perf` (`--exclusive`, `afterany` chain, each cell job `<= 30 min`), `boost=0` (per-cpu, 16 CPUs; `whole_host=0`), `scaling_max_freq=3000000`, `governor=performance`, `rustc 1.100.1 (20ddd0171 2026-11-25)` (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM 23.1.5), `cargo 1.100.1 (3acc79c0c 2026-11-05)`.
- **Benchmark:** `crates/tenferro-ad/benches/softmax_row.rs` (`bench_sha256=3b289690c962ca7d778ee1827c96b6e8311a4e62583d9d323cc3d76b78c48a2e`), verified byte-for-byte identical (`cmp`) between `before` and `after` checkouts. `Cargo.lock` is also identical on both sides (`cargo_lock_sha256=ca8e708fb46bc8224962292fb16c4d229600df65d5674cf5a32e609fb1b8ff94`; both carry strided-* 0.19.3 from `#3430`).
- **Cells:** three forms (`log_softmax`, `masked_softmax`, `masked_log_softmax`), `f64`, 1 thread (`cpus=0`), shapes `1024x1024` on both axes, `16x16` on both axes, and the long-row control `262144x4` axis 0. One cell per form/side (6 Slurm jobs), 20 Criterion rows each (5 shape/axis cases x 4 paths: `eager_forward`, `traced_forward`, `eager_backward`, `traced_forward_backward`), 60 paired cases.
- **Raw Criterion output:** retained under `~/work/p305.1-3342-stageB/` on `evo2`; only the per-cell summaries, metadata, and aggregated tables below are committed.

## Summary

On evo2 at 1T, `83a73842` is a broad slowdown on short rows relative to `1419c5f5`:

- **60 paired cases:** geomean `after / before` **1.2201**, median **1.1142**, min `0.9763`, max `2.7059`; **34/60 cases exceed `1.05`**, 51/60 exceed `1.00`, 9/60 are faster.
- **Long-row control (`262144x4` axis 0):** unchanged, geomean `0.9992`, max `1.0101`, **0/12 cases exceed `1.05`**.
- **Backward-only path (`eager_backward`):** unchanged, geomean `1.0023`, max `1.0295`, **0/15 cases exceed `1.05`**; the PR changes only the forward route.
- **Forward and forward+backward paths regress:** `eager_forward` geomean `1.3648` (12/15 `> 1.05`), `traced_forward` `1.3346` (11/15), `traced_forward_backward` `1.2138` (11/15).
- **Worst cases are masked forms at `1024x1024`:** `masked_log_softmax/f64/1024x1024/axis0/traced_forward` **2.7059×** (`1,285,937.1` → `3,479,672.7 ns`), `masked_log_softmax/f64/1024x1024/axis0/eager_forward` **2.5954×**, `masked_softmax/f64/1024x1024/axis0/eager_forward` **2.5715×**, `masked_softmax/f64/1024x1024/axis0/traced_forward` **2.4949×**.
- **All three forms slow at short rows**, including `log_softmax`: `1024x1024` geomean `1.1775` (max `1.4139`), `16x16` geomean `1.1305` (max `1.4087`).
- The PR body predicted the x86 slowdown could be larger than the Apple M5 Max development numbers (up to `1.28×` at 1T) because the old kernels there run inside a `pulp` runtime dispatch (AVX2 / AVX-512) while the `strided_nn::row` loops outside `exp` have none (`tensor4all/strided-rs#607`). These evo2 numbers confirm that: the observed slowdown is up to **2.71×** on x86. No acceptance gate is stated in this request; the numbers are reported for the `#3342` merge decision.

### By form, shape and path

| group | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` | 20 | 1.1196 | 1.0602 | 0.9763 | 1.4139 | 11 |
| `masked_softmax` | 20 | 1.2781 | 1.1212 | 0.9859 | 2.5715 | 12 |
| `masked_log_softmax` | 20 | 1.2692 | 1.0871 | 0.9785 | 2.7059 | 11 |
| **all** | **60** | **1.2201** | **1.1142** | **0.9763** | **2.7059** | **34** |

| shape | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1024x1024` | 24 | 1.4604 | 1.3872 | 0.9924 | 2.7059 | 18 |
| `16x16` | 24 | 1.1264 | 1.1142 | 0.9785 | 1.4580 | 16 |
| `262144x4` | 12 | 0.9992 | 1.0026 | 0.9763 | 1.0101 | 0 |

| path | cases | geomean | median | min | max | `> 1.05` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eager_forward` | 15 | 1.3648 | 1.2098 | 1.0006 | 2.5954 | 12 |
| `traced_forward` | 15 | 1.3346 | 1.1834 | 0.9915 | 2.7059 | 11 |
| `eager_backward` | 15 | 1.0023 | 1.0035 | 0.9785 | 1.0295 | 0 |
| `traced_forward_backward` | 15 | 1.2138 | 1.1299 | 0.9763 | 1.9499 | 11 |

| form | shape | cases | geomean | min | max | `> 1.05` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `log_softmax` | `1024x1024` | 8 | 1.1775 | 0.9924 | 1.4139 | 6 |
| `log_softmax` | `16x16` | 8 | 1.1305 | 1.0004 | 1.4087 | 5 |
| `log_softmax` | `262144x4` | 4 | 0.9929 | 0.9763 | 1.0035 | 0 |
| `masked_softmax` | `1024x1024` | 8 | 1.6548 | 0.9949 | 2.5715 | 6 |
| `masked_softmax` | `16x16` | 8 | 1.1123 | 0.9859 | 1.2098 | 6 |
| `masked_softmax` | `262144x4` | 4 | 1.0069 | 1.0021 | 1.0101 | 0 |
| `masked_log_softmax` | `1024x1024` | 8 | 1.5984 | 1.0049 | 2.7059 | 6 |
| `masked_log_softmax` | `16x16` | 8 | 1.1366 | 0.9785 | 1.4580 | 5 |
| `masked_log_softmax` | `262144x4` | 4 | 0.9978 | 0.9883 | 1.0093 | 0 |

### Cases `> 1.05` (34 of 60, ordered by ratio)

`revision_after` = `83a7384251d3dccba3f863c2c63f8d038e4fce92`, `revision_before` = `1419c5f5d4814ffb932091fefecb38587fd69167`, threads = 1, host = EVO-X2, nproc = 16.

| `case` | before med (IQR) ns | after med (IQR) ns | MHz (before/after) | after / before | jobs (after/before) |
| --- | ---: | ---: | ---: | ---: | --- |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward` | 1,285,937.1 (716.5) | 3,479,672.7 (2,526.0) | 2978.4 / 2975.3 | **2.7059** | 8610 / 8609 |
| `masked_log_softmax/f64/1024x1024/axis0/eager_forward` | 1,340,585.9 (1,056.6) | 3,479,297.7 (4,522.9) | 2978.9 / 2974.6 | **2.5954** | 8610 / 8609 |
| `masked_softmax/f64/1024x1024/axis0/eager_forward` | 1,331,862.9 (933.4) | 3,424,941.4 (4,374.3) | 2978.4 / 2981.9 | **2.5715** | 8608 / 8607 |
| `masked_softmax/f64/1024x1024/axis0/traced_forward` | 1,374,875.4 (856.5) | 3,430,155.3 (4,643.7) | 2978.9 / 2982.6 | **2.4949** | 8608 / 8607 |
| `masked_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4,025,244.3 (14,321.6) | 7,849,009.6 (6,658.9) | 2978.8 / 2981.9 | **1.9499** | 8608 / 8607 |
| `masked_log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 4,681,299.2 (36,904.5) | 8,819,486.2 (9,487.7) | 2978.3 / 2976.2 | **1.8840** | 8610 / 8609 |
| `masked_softmax/f64/1024x1024/axis1/traced_forward` | 1,440,425.5 (988.9) | 2,569,356.5 (515.5) | 2978.5 / 2979.2 | **1.7837** | 8608 / 8607 |
| `masked_softmax/f64/1024x1024/axis1/eager_forward` | 1,465,167.8 (823.5) | 2,557,313.2 (1,603.1) | 2976.7 / 2980.0 | **1.7454** | 8608 / 8607 |
| `masked_log_softmax/f64/1024x1024/axis1/traced_forward` | 1,638,091.2 (41,563.1) | 2,569,540.2 (917.3) | 2979.4 / 2976.6 | **1.5686** | 8610 / 8609 |
| `masked_log_softmax/f64/1024x1024/axis1/eager_forward` | 1,657,191.3 (6,343.6) | 2,560,653.4 (1,385.5) | 2978.6 / 2976.8 | **1.5452** | 8610 / 8609 |
| `masked_log_softmax/f64/16x16/axis0/eager_forward` | 2,257.1 (0.8) | 3,290.9 (4.5) | 2975.7 / 2975.4 | **1.4580** | 8610 / 8609 |
| `masked_softmax/f64/1024x1024/axis1/traced_forward_backward` | 4,695,404.5 (8,487.0) | 6,753,639.0 (41,744.3) | 2981.1 / 2979.8 | **1.4384** | 8608 / 8607 |
| `log_softmax/f64/1024x1024/axis0/eager_forward` | 1,173,506.3 (447.5) | 1,659,260.3 (4,224.0) | 2964.1 / 2980.9 | **1.4139** | 8606 / 8605 |
| `log_softmax/f64/16x16/axis0/eager_forward` | 1,914.1 (9.8) | 2,696.3 (0.8) | 2979.8 / 2980.7 | **1.4087** | 8606 / 8605 |
| `log_softmax/f64/1024x1024/axis0/traced_forward` | 1,221,701.5 (1,072.1) | 1,661,972.1 (1,060.4) | 2964.5 / 2980.7 | **1.3604** | 8606 / 8605 |
| `log_softmax/f64/16x16/axis0/traced_forward` | 2,461.0 (1.0) | 3,266.7 (1.4) | 2979.1 / 2980.4 | **1.3274** | 8606 / 8605 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward` | 3,256.6 (2.5) | 4,259.9 (7.3) | 2975.3 / 2975.7 | **1.3081** | 8610 / 8609 |
| `masked_log_softmax/f64/1024x1024/axis1/traced_forward_backward` | 5,795,551.3 (19,425.3) | 7,442,009.3 (4,507.3) | 2980.0 / 2978.5 | **1.2841** | 8610 / 8609 |
| `log_softmax/f64/1024x1024/axis0/traced_forward_backward` | 3,934,330.4 (7,079.9) | 4,827,372.6 (3,277.8) | 2963.9 / 2979.9 | **1.2270** | 8606 / 8605 |
| `log_softmax/f64/16x16/axis0/traced_forward_backward` | 6,460.0 (6.5) | 7,916.7 (2.6) | 2980.0 / 2980.6 | **1.2255** | 8606 / 8605 |
| `masked_log_softmax/f64/16x16/axis0/traced_forward_backward` | 8,133.2 (12.5) | 9,886.4 (18.4) | 2974.3 / 2975.1 | **1.2156** | 8610 / 8609 |
| `masked_softmax/f64/16x16/axis1/eager_forward` | 2,064.7 (1.6) | 2,497.8 (110.5) | 2977.9 / 2975.5 | **1.2098** | 8608 / 8607 |
| `masked_softmax/f64/16x16/axis0/eager_forward` | 2,152.6 (5.9) | 2,567.9 (4.2) | 2979.4 / 2980.2 | **1.1929** | 8608 / 8607 |
| `log_softmax/f64/1024x1024/axis1/traced_forward` | 1,583,842.7 (16,249.9) | 1,874,311.3 (848.9) | 2972.8 / 2979.2 | **1.1834** | 8606 / 8605 |
| `log_softmax/f64/1024x1024/axis1/eager_forward` | 1,589,719.7 (15,639.3) | 1,857,551.1 (444.9) | 2965.5 / 2979.2 | **1.1685** | 8606 / 8605 |
| `masked_softmax/f64/16x16/axis1/traced_forward` | 3,056.7 (1.8) | 3,526.3 (1.8) | 2979.9 / 2973.0 | **1.1536** | 8608 / 8607 |
| `log_softmax/f64/1024x1024/axis1/traced_forward_backward` | 5,051,618.5 (63,084.8) | 5,707,598.8 (4,611.1) | 2968.0 / 2980.0 | **1.1299** | 8606 / 8605 |
| `masked_softmax/f64/16x16/axis0/traced_forward` | 3,173.3 (0.9) | 3,565.0 (7.4) | 2979.9 / 2980.6 | **1.1234** | 8608 / 8607 |
| `masked_softmax/f64/16x16/axis1/traced_forward_backward` | 7,418.2 (12.5) | 8,302.0 (30.3) | 2974.3 / 2972.5 | **1.1191** | 8608 / 8607 |
| `masked_log_softmax/f64/16x16/axis1/eager_forward` | 2,295.9 (1.8) | 2,560.7 (1.0) | 2974.4 / 2974.4 | **1.1153** | 8610 / 8609 |
| `masked_softmax/f64/16x16/axis0/traced_forward_backward` | 7,402.0 (6.9) | 8,239.5 (32.6) | 2978.8 / 2974.7 | **1.1131** | 8608 / 8607 |
| `log_softmax/f64/16x16/axis1/traced_forward` | 2,455.6 (4.1) | 2,605.7 (0.9) | 2977.4 / 2980.2 | **1.0611** | 8606 / 8605 |
| `log_softmax/f64/16x16/axis1/eager_forward` | 1,912.1 (1.6) | 2,025.4 (1.2) | 2977.7 / 2979.6 | **1.0593** | 8606 / 8605 |
| `masked_log_softmax/f64/16x16/axis1/traced_forward_backward` | 8,275.4 (9.2) | 8,761.8 (11.4) | 2973.4 / 2974.7 | **1.0588** | 8610 / 8609 |

## Slurm Jobs & Frequency Gate

All 7 Slurm jobs ran on `EVO-X2` (`partition=perf`, `--exclusive`, `nproc=16`, `nproc --all=16`, SMT off, boost off, governor `performance`, `afterany` dependency chain) and completed with `ExitCode=0:0` and `0` rows below `2850.0 MHz`.

| revision (40-hex) | job | cell | state | start → end (JST) | wall_s | host | nproc (`--all`) | active MHz min / med / max | rows `< 2850 MHz` |
| --- | ---: | --- | --- | --- | ---: | --- | --- | --- | ---: |
| `83a7384251d3dccba3f863c2c63f8d038e4fce92` + `1419c5f5d4814ffb932091fefecb38587fd69167` | 8604 | `build` (both sides) | COMPLETED `0:0` | 02:26:04 → 02:30:29 | 265 | EVO-X2 | 16 (16) | n/a | n/a |
| `1419c5f5d4814ffb932091fefecb38587fd69167` | 8605 | `before-log` (`log_softmax`) | COMPLETED `0:0` | 02:30:30 → 02:35:08 | 274 | EVO-X2 | 16 (16) | 2963.6 / 2977.6 / 2980.0 | 0 / 20 |
| `83a7384251d3dccba3f863c2c63f8d038e4fce92` | 8606 | `after-log` (`log_softmax`) | COMPLETED `0:0` | 02:35:08 → 02:39:48 | 275 | EVO-X2 | 16 (16) | 2978.4 / 2979.8 / 2980.9 | 0 / 20 |
| `1419c5f5d4814ffb932091fefecb38587fd69167` | 8607 | `before-masked` (`masked_softmax`) | COMPLETED `0:0` | 02:39:48 → 02:44:28 | 276 | EVO-X2 | 16 (16) | 2973.2 / 2978.8 / 2981.1 | 0 / 20 |
| `83a7384251d3dccba3f863c2c63f8d038e4fce92` | 8608 | `after-masked` (`masked_softmax`) | COMPLETED `0:0` | 02:44:29 → 02:49:06 | 273 | EVO-X2 | 16 (16) | 2972.5 / 2978.0 / 2982.6 | 0 / 20 |
| `1419c5f5d4814ffb932091fefecb38587fd69167` | 8609 | `before-masked-log` (`masked_log_softmax`) | COMPLETED `0:0` | 02:49:06 → 02:53:41 | 270 | EVO-X2 | 16 (16) | 2972.5 / 2975.2 / 2980.0 | 0 / 20 |
| `83a7384251d3dccba3f863c2c63f8d038e4fce92` | 8610 | `after-masked-log` (`masked_log_softmax`) | COMPLETED `0:0` | 02:53:41 → 02:58:15 | 270 | EVO-X2 | 16 (16) | 2971.5 / 2974.9 / 2978.5 | 0 / 20 |

### Provenance scope

Frequency measurement notes: `summarize.py` samples active-only MHz on `cpu0` during Criterion's `[Collecting, Analyzing]` window; the job table's active MHz min / med / max are the min / median / max of the per-row `mhz_median` values. The observed per-row `mhz_min` floor is `2955.6 MHz` (`before-log`, job 8605). Every cell passed the harness idle gate on `cpus=0` (`attempt 1/3, window=3s, max_busy=0.05`). `loadavg_start` was `7.37 9.88 8.80` at the start of `before-log` immediately after the 16-job build job ended, then `1.00` or below at the start of the other five cells; each cell waited for its idle gate before timing.

Uncommitted `evo2` Slurm logs (`~/work/p305.1-3342-stageB/logs/`), `jobs.tsv`, `events.log`, and `scontrol show job` provide the build job (`8604`) wall time, Slurm `COMPLETED` / `0:0` states, Slurm start/end JST timestamps, and toolchain details (`LLVM version: 23.1.5`, `cargo 1.100.1 (3acc79c0c 2026-11-05)`).

Committed `results/<cell>/meta.txt` and `results/<cell>/rows.{tsv,csv}` record each measurement cell's job id, full 40-hex revisions, harness revision, thread count, CPU mask, partition, host, `nproc`, power state before/after, idle gate, rustc version/commit hash, benchmark-level wall time, and active-only measured MHz during Criterion's `[Collecting, Analyzing]` window.

## Files & Reproduction

- `comparison.{tsv,csv}`: all 60 paired after/before rows.
- `rows.{tsv,csv}`: all 120 per-cell Criterion rows (60 per side).
- `results/<cell>/{meta.txt,rows.tsv,rows.csv}`: per-cell job metadata and Criterion summaries for jobs `8605`–`8610`.
- `job.sbatch`, `submit.sh`, `setup.sh`, `softmax_row.rs`, `summarize.py`, `analyze.py`: the stage B harness scripts.

Reproduced from the committed `results/*/rows.tsv` via:

```bash
python3 -I data/perf/2026-12-28-3342-softmax-row-stageB-1419c5f5-83a73842/analyze.py \
  data/perf/2026-12-28-3342-softmax-row-stageB-1419c5f5-83a73842
```
