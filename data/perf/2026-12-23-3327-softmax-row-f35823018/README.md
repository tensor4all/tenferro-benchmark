# tenferro-rs#3327: softmax_row at `f35823018ac1c3216434e7cdf57587285fe3a0e8` vs `main` (evo2)

- **Measured fix revision (40-hex):** `f35823018ac1c3216434e7cdf57587285fe3a0e8` (`tenferro-rs#3327`, branch `feat/3138-pr1-softmax-row-complete`; merged to `main` as `5f30e043ffccab8db89254729f713dab52f088d6` at `2026-12-23T06:29:09Z`). Supersedes the initial PR head `19b5c21e7e45f9c5d55deb9330d3c020e16283dd` (reported on tenferro-rs#3327; not committed here; jobs 1418–1421) and only the fix build in job 1551 and fix jobs 1552/1554 for intermediate head `7e5851f6c9765feb0757efc3105e57c2723f4d8a` (reported on tenferro-rs#3327; not committed here).
- **Baseline `main` revision (40-hex):** `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` (reusing baseline jobs `1553` [1T] and `1555` [8T]).
- **Harness revisions (40-hex):** `f72fe8d23e79e09b948e17b1693c219abd94229d` (jobs 1556–1558) and `c55c2056b25d43978f6ffd4baa3ae4d8587d76ce` (baseline jobs 1553/1555; `scripts/evo2/run.sbatch` verified byte-for-byte identical via `cmp`).
- **Host / environment:** `EVO-X2` (`evo2`, AMD Ryzen AI MAX+ 395, Zen 5 / AVX-512), `nproc=16`, `nproc --all=16` (16 logical CPUs, SMT off), Slurm `partition=perf` (`--exclusive`), `boost=0` (per-cpu, 16 CPUs; whole_host=0), `scaling_max_freq=3000000`, `governor=performance`, `rustc 1.100.1 (20ddd0171 2026-11-25)` (`commit-hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM 23.1.5), `cargo 1.100.1 (3acc79c0c 2026-11-05)`.
- **Benchmark:** `crates/tenferro-ad/benches/softmax_row.rs` — 4 forms × 2 dtypes × 3 shape/axis × 4 paths = 96 criterion cases per thread count (192 comparison rows across 1T and 8T), verified byte-for-byte identical (`cmp`) between fix and baseline checkouts.
- **Raw Criterion output:** retained on evo2; only the summaries and run metadata listed below are committed.

## Verdict (strict per-case `fix/main <= 1.05` gate)

- **1T (job 1557 vs 1553): FAIL** — 2 of 96 cases exceed `1.05` (max `1.0930`), both unmasked `softmax/f64/1024x1024/axis0` forward. Geomean `fix/main = 0.4895` (94/96 faster than `main`; all 48 masked cases `<= 0.7725`).
- **8T (job 1558 vs 1555): FAIL** — 2 of 96 cases exceed `1.05` (max `1.1058`), both unmasked `log_softmax/f32/1024x1024/axis1` forward. Geomean `fix/main = 0.3024` (94/96 faster than `main`; all 48 masked cases `<= 0.7555`).

All four `> 1.05` cases have tight IQRs (`< 0.25%`) and matched clocks (`2962–2981 MHz`), so these +7.6% to +10.6% unmasked forward regressions are real. The original masked regression (`masked_softmax/f32/1024x1024/axis1/traced_forward`, `2.318×` at `19b5c21e7e45f9c5d55deb9330d3c020e16283dd`, reported on tenferro-rs#3327; not committed here) is resolved (`0.6468×` at 1T, `0.7555×` at 8T).

## Slurm Jobs & Frequency Gate

All jobs ran on `EVO-X2` (`partition=perf`, `--exclusive`, `nproc=16`, `nproc --all=16`, SMT off, boost off, governor `performance`) and completed with `ExitCode=0:0` and `0` rows below `2850.0 MHz`.

| revision (40-hex) | job | cell | state | start → end (JST) | wall_s | host | nproc (`--all`) | measured MHz min / med / max | rows `< 2850 MHz` |
| --- | ---: | --- | --- | --- | ---: | --- | --- | --- | ---: |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | 1556 | build (`fix`) | COMPLETED `0:0` | 14:39:09 → 14:41:18 | 129 | EVO-X2 | 16 (16) | n/a | n/a |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | 1557 | `fix`, 1T (`cpus=0`) | COMPLETED `0:0` | 14:41:18 → 15:03:25 | 1322 | EVO-X2 | 16 (16) | 2962.5 / 2977.8 / 2981.2 | 0 / 96 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | 1558 | `fix`, 8T (`cpus=0-7`) | COMPLETED `0:0` | 15:03:25 → 15:19:31 | 961 | EVO-X2 | 16 (16) | 2959.0 / 2966.2 / 2977.7 | 0 / 96 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1553 | `main`, 1T (`cpus=0`) | COMPLETED `0:0` | 12:56:39 → 13:18:24 | 1302 | EVO-X2 | 16 (16) | 2969.4 / 2976.6 / 2981.1 | 0 / 96 |
| `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1555 | `main`, 8T (`cpus=0-7`) | COMPLETED `0:0` | 13:34:27 → 13:50:51 | 981 | EVO-X2 | 16 (16) | 2960.6 / 2966.8 / 2979.9 | 0 / 96 |

### Provenance scope

The uncommitted evo2 Slurm/build logs are the source for build job 1556 (including its wall time), the `COMPLETED` states, `0:0` exit codes and Slurm start/end timestamps for jobs 1553, 1555, 1556, 1557 and 1558, and the `--exclusive` allocation and toolchain details `LLVM 23.1.5` and `cargo 1.100.1 (3acc79c0c 2026-11-05)`.

The committed `results/*/meta.txt` files record the four measurement jobs' IDs, revisions, harness revisions, thread counts, CPU masks, partition, host, CPU counts, power settings and benchmark-level start/end timestamps and wall times. The fix cells also record the rustc version and commit hash. Measured frequencies and counts below the frequency gate come from the committed `results/*/rows.tsv`.

## Summary (fix / main of per-case median_ns)

| revision_fix (40-hex) | revision_main (40-hex) | threads | jobs (fix/main) | host | nproc | fix MHz (med) | main MHz (med) | cases | geomean | median | min | max | `> 1.05` | verdict |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | 1557 / 1553 | EVO-X2 | 16 | 2977.8 | 2976.6 | 96 | 0.4895 | 0.5412 | 0.0672 | 1.0930 | 2 | FAIL |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | 1558 / 1555 | EVO-X2 | 16 | 2966.2 | 2966.8 | 96 | 0.3024 | 0.3591 | 0.0198 | 1.1058 | 2 | FAIL |

### Cases exceeding `1.05` (all cases `> 1.00`)

| revision_fix (40-hex) | revision_main (40-hex) | threads | case | host | nproc | fix_job / main_job | fix MHz / main MHz | main median (IQR) ns | fix median (IQR) ns | fix / main |
| --- | --- | ---: | --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis0/traced_forward` | EVO-X2 | 16 | 1557 / 1553 | 2981.2 / 2977.3 | 1689352.2 (926.5) | 1846433.1 (870.6) | 1.0930 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f64/1024x1024/axis0/eager_forward` | EVO-X2 | 16 | 1557 / 1553 | 2981.1 / 2977.5 | 1711116.3 (1872.6) | 1841032.3 (427.1) | 1.0759 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | `log_softmax/f32/1024x1024/axis1/traced_forward` | EVO-X2 | 16 | 1558 / 1555 | 2972.7 / 2963.2 | 294852.7 (266.2) | 326058.1 (596.3) | 1.1058 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | `log_softmax/f32/1024x1024/axis1/eager_forward` | EVO-X2 | 16 | 1558 / 1555 | 2962.4 / 2964.1 | 298197.9 (221.7) | 320779.8 (693.2) | 1.0757 |

### Breakdown by form and path (geomean `fix / main`, 24 cases per cell)

| revision_fix (40-hex) | revision_main (40-hex) | group | 1T geomean (min – max) | 8T geomean (min – max) |
| --- | --- | --- | --- | --- |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `softmax` | 0.4320 (0.0672 – 1.0930) | 0.2580 (0.0198 – 0.8450) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `log_softmax` | 0.5773 (0.2816 – 0.9005) | 0.3870 (0.0769 – 1.1058) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `masked_softmax` | 0.4244 (0.1196 – 0.7431) | 0.2530 (0.0336 – 0.7555) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `masked_log_softmax` | 0.5427 (0.3435 – 0.7725) | 0.3307 (0.1038 – 0.7428) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `eager_forward` | 0.6150 (0.4328 – 1.0759) | 0.4920 (0.2341 – 1.0757) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `traced_forward` | 0.7093 (0.5196 – 1.0930) | 0.5562 (0.3352 – 1.1058) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `eager_backward` | 0.2457 (0.0672 – 0.5259) | 0.0985 (0.0198 – 0.2630) |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | `traced_forward_backward` | 0.5357 (0.3141 – 0.7616) | 0.3100 (0.1367 – 0.8007) |

### Key PR #3327 watchlist (`f32/1024x1024/axis1/traced_forward`)

| revision_fix (40-hex) | revision_main (40-hex) | threads | case | host | nproc | jobs | main median (IQR) ns | fix median (IQR) ns | fix / main |
| --- | --- | ---: | --- | --- | ---: | --- | ---: | ---: | ---: |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `softmax/f32/1024x1024/axis1/traced_forward` | EVO-X2 | 16 | 1557 / 1553 | 664881.0 (915.4) | 642919.6 (590.5) | 0.9670 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 1 | `masked_softmax/f32/1024x1024/axis1/traced_forward` | EVO-X2 | 16 | 1557 / 1553 | 947791.6 (384.6) | 613031.7 (337.9) | 0.6468 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | `softmax/f32/1024x1024/axis1/traced_forward` | EVO-X2 | 16 | 1558 / 1555 | 293365.4 (263.1) | 188845.0 (475.4) | 0.6437 |
| `f35823018ac1c3216434e7cdf57587285fe3a0e8` | `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` | 8 | `masked_softmax/f32/1024x1024/axis1/traced_forward` | EVO-X2 | 16 | 1558 / 1555 | 422829.0 (667.8) | 319467.3 (944.5) | 0.7555 |

## Files

- `comparison.tsv`, `comparison.csv`: all 192 paired rows (96 × 1T + 96 × 8T) generated by `compare.py`, with full 40-hex `revision_fix` and `revision_main`, `host`, `nproc`, measured `mhz_median`, `median_ns`, `iqr_ns`, `job`, and `fix_over_main` on every row.
- `results/fix-t1-1557/{rows.tsv,rows.csv,meta.txt}` and `results/fix-t8-1558/{rows.tsv,rows.csv,meta.txt}`: per-case summaries and job metadata from the fix runs on evo2.
- `results/main-t1-1553/{rows.tsv,meta.txt}` and `results/main-t8-1555/{rows.tsv,meta.txt}`: per-case summaries and job metadata from the baseline runs on evo2.

Reproduced via the following command from the repository root:

```bash
python3 -I data/perf/2026-12-23-3327-softmax-row-f35823018/compare.py data/perf/2026-12-23-3327-softmax-row-f35823018 data/perf/2026-12-23-3327-softmax-row-f35823018
```
