# tenferro-rs#3327: softmax_row at `f35823018ac1c3216434e7cdf57587285fe3a0e8` vs `main` (evo2)

- fix: `f35823018ac1c3216434e7cdf57587285fe3a0e8` (`feat/3138-pr1-softmax-row-complete`, read-only detached checkout)
- main baseline: `84c6c3f9b27df9f04fc7b173631d27d0ede8eca4` (reusing jobs 1553 [1T] and 1555 [8T] from `~/work/tenferro-3327-p209.1/results/`)
- bench: `crates/tenferro-ad/benches/softmax_row.rs` — 4 forms x 2 dtypes x 3 shape/axis x 4 paths = 96 criterion cases per thread count (192 rows across 1T and 8T), matching jobs 1553 and 1555 byte-for-byte.
- rustc: `rustc 1.100.1 (20ddd0171 2026-11-25)`, commit-hash `20ddd01716a87c0fcf06ae4752d85a4abc15bcdf`, LLVM 23.1.5 (identical to jobs 1551/1553/1555).
- harness gates (`scripts/evo2/run.sbatch`): byte-for-byte identical to harness `c55c2056b25d43978f6ffd4baa3ae4d8587d76ce` used for jobs 1553 and 1555.
- work directory on evo2: `~/work/tenferro-3327-p209.1-f35823018/`
