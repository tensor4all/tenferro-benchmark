# tenferro-rs#3327: softmax_row at `f35823018ac1c3216434e7cdf57587285fe3a0e8` vs `main` (evo2)

Status 2026-12-23 14:37 JST: jobs submitted on `evo2` (`partition=perf`, `PriorityTier=10`), **no rows yet**.

- fix: `f35823018ac1c3216434e7cdf57587285fe3a0e8` (`feat/3138-pr1-softmax-row-complete`, read-only detached checkout)
- main baseline: `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` (reusing jobs 1553 [1T] and 1555 [8T] from `~/work/tenferro-3327-p209.1/results/`)
- bench: `crates/tenferro-ad/benches/softmax_row.rs` — 4 forms x 2 dtypes x 3 shape/axis x 4 paths = 96 criterion cases per thread count (192 rows across 1T and 8T), verified byte-for-byte identical (`cmp`) to `~/work/tenferro-3327-p209.1/main/crates/tenferro-ad/benches/softmax_row.rs`.
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`, commit-hash `20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM 23.1.5, `cargo 1.100.1 (3acc79c0c 2026-11-05)` (verified identical to jobs 1551/1553/1555).
- harness on evo2: `f72fe8d23e79e09b948e17b1693c219abd94229d` (`scripts/evo2/run.sbatch` verified byte-for-byte identical via `cmp` to harness `c55c2056b25d43978f6ffd4baa3ae4d8587d76ce` used for jobs 1553/1555).
- work directory on evo2: `~/work/tenferro-3327-p209.1-f35823018/`

| job | cell | partition | depends on |
| --- | --- | --- | --- |
| 1556 | build (`f35823018ac1c3216434e7cdf57587285fe3a0e8`) | `perf` | |
| 1557 | fix, 1T (96 cases) | `perf` | `afterok:1556` |
| 1558 | fix, 8T (96 cases) | `perf` | `afterok:1556` |

`job.sbatch --dry-run` passed for `build`, `cell fix 1`, and `cell fix 8` (`boost=0`, `scaling_max_freq=3000000`, `governor=performance`, `rustc_hash=20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`).

## Collecting

After jobs 1556–1558 finish:
- Raw per-cell CSVs and TSVs live in `~/work/tenferro-3327-p209.1-f35823018/results/fix-t{1,8}-{1557,1558}/{rows.csv,rows.tsv,meta.txt}` on `evo2`.
- Baseline main TSVs live in `~/work/tenferro-3327-p209.1/results/main-t{1,8}-{1553,1555}/{rows.tsv,meta.txt}` on `evo2`.
- Run `python3 -I ~/work/tenferro-3327-p209.1-f35823018/harness/data/perf/2026-12-23-3327-softmax-row-f35823018/compare.py ~/work/tenferro-3327-p209.1-f35823018 ~/work/tenferro-3327-p209.1` on `evo2`.
