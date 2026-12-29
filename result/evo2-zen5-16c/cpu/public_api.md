# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/public_api/20261229_234704/run.yaml`
- Timestamp: `2026-12-29T14:47:04.579019+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 4 8`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/evo2-zen5-16c/cpu/public_api/20261229_234704`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

## CPU Information

- Model: `AMD RYZEN AI MAX+ 395 w/ Radeon 8060S`
- Vendor: `AuthenticAMD`
- Logical CPUs: `16`
- Sockets: `1`
- Cores per socket: `16`
- Threads per core: `1`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-44-generic-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-7; 8-15`
- CPU boost: `disabled`
- Container: `none`

## Thread Environments

### Threads: 4

- OMP_NUM_THREADS: `4`
- OMP_THREAD_LIMIT: `4`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `4`
- OPENBLAS_NUM_THREADS: `4`
- GOTO_NUM_THREADS: `4`
- MKL_NUM_THREADS: `4`
- VECLIB_MAXIMUM_THREADS: `4`
- VECLIB_NUM_THREADS: `4`
- NUMEXPR_NUM_THREADS: `4`
- BLIS_NUM_THREADS: `4`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=4`
- JULIA_NUM_THREADS: `4`

### Threads: 8

- OMP_NUM_THREADS: `8`
- OMP_THREAD_LIMIT: `8`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `8`
- OPENBLAS_NUM_THREADS: `8`
- GOTO_NUM_THREADS: `8`
- MKL_NUM_THREADS: `8`
- VECLIB_MAXIMUM_THREADS: `8`
- VECLIB_NUM_THREADS: `8`
- NUMEXPR_NUM_THREADS: `8`
- BLIS_NUM_THREADS: `8`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=true --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=8`
- JULIA_NUM_THREADS: `8`

## Timing Discipline

- Input fixture tensors are created during warmup and outside the measured region for tenferro-rs, PyTorch, and JAX.
- The tenferro-rs direct column measures immediate public operations (normally concrete `Tensor + CpuBackend`; `lstsq`/`svd_full` use `EagerTensor` because no concrete spelling exists). It is not labeled as the `EagerTensor` call layer.
- tenferro-rs trace graphs are constructed and compiled outside the measured region; each compiled graph is reused for every warmup and timed run.
- JAX functions are compiled with `jax.jit` during warmup, outside the measured region; timed calls include dispatch through `jax.block_until_ready`.
- Allocation-returning API rows create their output tensor inside each timed call.
- `cpu/output_reuse` rows allocate the destination during warmup and reuse it; tenferro-rs `*_into` is compared with PyTorch `out=`/`copy_`.
- Trace mode is `unsupported` for caller-output rows because compiled tenferro-rs graphs own their output tensors; JAX is shown as missing because it has no equivalent mutable `out=` API.
- PyTorch view-producing indexing operations are cloned inside the timed region to match tenferro-rs owned, materialized outputs.
- `reshape` compares materialized outputs: PyTorch clones its reshape view inside timing to match tenferro-rs' output-sized write; JAX has value semantics and no public strided-view contract.
- `cpu/view_metadata` separately compares concrete tenferro-rs, PyTorch, and Julia (`julia-base`) view creation without an output-sized copy; trace mode is unsupported and JAX is missing because neither exposes the same concrete strided-view contract.
- Julia `cpu/view_metadata` rows are `reshape`/`transpose`/`@view` lazy wrappers with no output-sized copy; `broadcast_in_dim_view` has no natural Base spelling and stays missing for Julia.
- Julia `cpu/output_reuse` rows use broadcast-into (`.=`), `mul!`, and `copyto!` with destinations allocated during warmup and reused, the same reuse discipline as the tenferro-rs `_into`/PyTorch `out=` rows above.
- Rust, PyTorch, and JAX fixtures contain identical logical values. Python/JAX reconstruct the Rust column-major fixture in each framework's native layout before timing.
- Compact Householder QR and RRQR use explicit fixture/session setup; QR extraction and reconstruction/orthogonality checks are untimed. RRQR retains Q, R, permutation and numerical rank; JAX's three-output pivoted QR and PyTorch's unpivoted QR are not equivalent and are unsupported. Compact trace state and caller-output trace solve are unsupported.
- The gap cases use explicit setup and numerical validation outside sampling. Axis-wise sum-of-squares and PyTorch/Julia masked log-softmax compositions are excluded from direct operation comparisons.
- PyTorch complex conjugation uses `torch.conj_physical` to match tenferro-rs physical output rather than the lazy conjugate view from `torch.conj`.
- `dot_general_with_conj` instead uses PyTorch's lazy conjugate view so conjugation can be handled by the contraction, matching tenferro-rs' conjugation flags; trace is unsupported because there is no equivalent public traced API. Julia's `dot_general_with_conj` row materializes the conjugate before the GEMM instead, since Julia has no lazy conj-without-transpose spelling that BLAS can fuse.
- `pad` has no natural Base spelling and stays missing for Julia.
- `dynamic_update_slice` reports trace mode as `unsupported` because tenferro-rs does not currently expose a corresponding `TracedTensor` API.
- `full_piv_lu` and `full_piv_lu_solve` are excluded because PyTorch has no direct public full-pivot equivalent; substituting `torch.linalg.solve` would compare different algorithms.
- `cpu/linalg_batched` rows use a batch of 1024 matrices with one rhs column. `batched_lu_factor` times the packed LU factorization alone. `batched_lu_solve` reuses LU factors prepared during warmup, outside the measured region, and times only the solve (tenferro-rs `LinalgBackend::lu_solve_prepared`, PyTorch `torch.linalg.lu_solve`, JAX `jax.scipy.linalg.lu_solve`, Julia `LAPACK.getrs!`). `batched_triangular_solve` times a lower-triangular solve.
- Trace mode is `unsupported` for `batched_lu_factor` and `batched_lu_solve` because `LinalgOp` is not public, so a trace cannot hold a bare LU factor or prepared solve. The traced solve (LU factor plus prepared solve) and its backward are measured by the `cpu/cpu_ops` `batched_solve` and `grad_sum_batched_solve_backward` rows.
- Julia has no batched LAPACK entry point, so the Julia `cpu/linalg_batched` rows loop the per-matrix LAPACK call over the batch axis and allocate their outputs inside the timed call.
- The tenferro-rs runner builds its direct `CpuBackend`, the trace runtime, and the eager runtime with exactly `--num-threads` workers, and it fails at startup when a thread environment variable disagrees with that count or when the backend execution scope reports a different Rayon thread count.
- `svd_full` remains in the table even when the selected tenferro-rs provider reports it as unsupported.
- Julia is column-major, like tenferro-rs, so the `julia-base`/`strided-jl` columns need no PyTorch/JAX-style layout reconstruction to keep the same logical fixture values.
- Julia warmup runs move JIT compilation outside the measured region, the same way PyTorch/JAX warmups do.
- Julia factorization rows materialize their factors inside the timed call (`cholesky` returns the factor matrix, `lu` returns P/L/U, `qr` returns Q/R). A Julia `Factorization` keeps its factors packed in LAPACK's working storage, so timing the compact object would compare strictly less work than the tenferro-rs and PyTorch columns, which return separate materialized tensors.
- Julia dense linalg rows run through Julia's own BLAS/LAPACK (libblastrampoline, by default OpenBLAS), recorded as `julia.blas_provider` in the run metadata. When that differs from the provider tenferro-rs and PyTorch link against (Accelerate on macOS), those rows partly compare BLAS implementations rather than framework overhead; read them together with the recorded providers.
- The Julia `lstsq` row uses `qr(a) \ rhs` rather than `a \ rhs`: the bare backslash runs a column-pivoted, rank-revealing QR (the LAPACK `gelsy` algorithm), while the PyTorch row selects the `gels` driver, so the unpivoted spelling is the like-for-like comparison.
- `julia-base` uses the natural Base/LinearAlgebra spelling and `strided-jl` the natural Strided.jl (`@strided`) spelling; each is populated only for rows where that spelling naturally applies (reductions and dense linalg have no natural Strided.jl spelling, so `strided-jl` covers elementwise/chain/transpose rows, the elementwise `cpu/output_reuse` `_into` rows, and the elementwise `cpu/complex` rows conj/mul/div/exp/log).
- Strided.jl (https://github.com/Jutho/Strided.jl) is prior art for tenferro-rs' strided-rs kernel layer; the `strided-jl` column credits that lineage directly in the report.

## Threads: 4 8

- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261229_234704/cpu_public_api_t4_20261229_234704.csv`
- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261229_234704/cpu_public_api_t8_20261229_234704.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.791 ± 0.002 | - | 0.793 ± 0.004 | - | 1.439 ± 0.010 | 1.159 ± 0.064 | 1.266 ± 0.087 | - |
| cpu/complex | `cholesky` | - | c64 | 8 | `448x448` | 0.671 ± 0.004 | - | 0.648 ± 0.003 | - | 0.779 ± 0.005 | 1.452 ± 0.063 | 0.948 ± 0.070 | - |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 17.440 ± 0.319 | - | 17.071 ± 0.133 | - | 16.629 ± 0.481 | 16.766 ± 0.286 | 64.388 ± 0.838 | 33.080 ± 0.325 |
| cpu/complex | `conj` | - | c64 | 8 | `16777216` | 11.471 ± 0.127 | - | 11.362 ± 0.102 | - | 11.586 ± 0.442 | 17.725 ± 0.367 | 66.015 ± 0.526 | 23.417 ± 1.276 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 17.097 ± 0.296 | - | 16.885 ± 0.291 | - | 15.671 ± 0.161 | 15.151 ± 0.262 | 74.948 ± 0.821 | 27.602 ± 2.251 |
| cpu/complex | `div` | - | c64 | 8 | `8388608` | 9.413 ± 0.209 | - | 9.323 ± 0.083 | - | 9.629 ± 0.136 | 15.318 ± 0.225 | 75.357 ± 0.676 | 17.479 ± 1.702 |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 6.264 ± 0.008 | - | 6.252 ± 0.030 | - | 17.701 ± 0.038 | 16.321 ± 0.132 | 8.320 ± 0.641 | - |
| cpu/complex | `dot_general` | - | c64 | 8 | `640x640` | 3.186 ± 0.016 | - | 3.197 ± 0.011 | - | 6.688 ± 0.027 | 8.742 ± 0.140 | 4.766 ± 0.747 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 6.262 ± 0.021 | - | unsupported | - | 17.851 ± 0.035 | 16.733 ± 0.488 | 7.978 ± 0.399 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 8 | `640x640` | 3.199 ± 0.032 | - | unsupported | - | 6.802 ± 0.018 | 8.957 ± 0.219 | 4.317 ± 0.386 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 5.403 ± 0.043 | - | 5.387 ± 0.017 | - | 8.948 ± 0.018 | 10.854 ± 0.036 | 10.926 ± 0.012 | - |
| cpu/complex | `eig` | - | c64 | 8 | `112x112` | 5.377 ± 0.021 | - | 5.421 ± 0.013 | - | 8.647 ± 0.024 | 10.892 ± 0.013 | 10.978 ± 0.029 | - |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 17.662 ± 0.034 | - | 17.688 ± 0.021 | - | 22.992 ± 0.382 | 17.946 ± 0.127 | 55.636 ± 2.842 | 18.783 ± 1.783 |
| cpu/complex | `exp` | - | c64 | 8 | `4194304` | 8.873 ± 0.030 | - | 8.833 ± 0.007 | - | 11.459 ± 0.137 | 18.669 ± 0.245 | 55.497 ± 2.283 | 11.386 ± 1.115 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 22.662 ± 0.028 | - | 22.651 ± 0.024 | - | 29.906 ± 0.102 | 33.487 ± 0.094 | 99.215 ± 0.332 | 30.548 ± 1.755 |
| cpu/complex | `log` | - | c64 | 8 | `4194304` | 11.330 ± 0.039 | - | 11.259 ± 0.017 | - | 15.055 ± 0.245 | 17.508 ± 0.477 | 99.499 ± 0.535 | 17.012 ± 1.646 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 10.774 ± 0.165 | - | 10.573 ± 0.071 | - | 10.940 ± 0.175 | 11.067 ± 0.238 | 34.904 ± 0.126 | 18.545 ± 2.564 |
| cpu/complex | `mul` | - | c64 | 8 | `8388608` | 8.162 ± 0.088 | - | 7.992 ± 0.035 | - | 7.995 ± 0.034 | 11.229 ± 0.199 | 35.178 ± 0.162 | 13.301 ± 2.233 |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.510 ± 0.011 | - | 3.986 ± 0.005 | - | 4.315 ± 0.033 | 1.877 ± 0.294 | 4.248 ± 0.007 | - |
| cpu/complex | `norm_fro` | - | c64 | 8 | `2048x1536` | 0.480 ± 0.014 | - | 2.071 ± 0.011 | - | 2.104 ± 0.007 | 1.783 ± 0.447 | 4.253 ± 0.004 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.427 ± 0.008 | - | 1.427 ± 0.013 | - | 3.738 ± 0.011 | 4.223 ± 0.041 | 4.721 ± 0.093 | - |
| cpu/complex | `qr` | - | c64 | 8 | `256x256` | 1.241 ± 0.004 | - | 1.234 ± 0.008 | - | 2.950 ± 0.062 | 4.440 ± 0.588 | 4.352 ± 0.069 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.167 ± 0.002 | - | 1.110 ± 0.005 | - | 1.818 ± 0.008 | 1.678 ± 0.062 | 1.547 ± 0.020 | - |
| cpu/complex | `solve` | - | c64 | 8 | `384x384,rhs=8` | 0.979 ± 0.005 | - | 0.894 ± 0.004 | - | 1.313 ± 0.018 | 1.967 ± 0.059 | 1.183 ± 0.021 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.617 ± 0.012 | - | 3.623 ± 0.023 | - | 3.268 ± 0.020 | 3.356 ± 0.059 | 3.197 ± 0.207 | - |
| cpu/complex | `svd` | - | c64 | 8 | `160x160` | 3.603 ± 0.027 | - | 3.611 ± 0.015 | - | 2.658 ± 0.027 | 3.754 ± 1.183 | 3.304 ± 0.037 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 6.243 ± 0.016 | - | 6.280 ± 0.017 | - | 17.730 ± 0.036 | 16.483 ± 0.949 | 7.523 ± 0.047 | - |
| cpu/complex | `tensordot` | - | c64 | 8 | `640x640` | 3.193 ± 0.012 | - | 3.200 ± 0.027 | - | 6.710 ± 0.014 | 8.294 ± 0.116 | 3.921 ± 0.013 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 6.287 ± 0.010 | - | unsupported | - | 19.195 ± 0.023 | 12.866 ± 0.075 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 8 | `1024x1024` | 3.185 ± 0.016 | - | unsupported | - | 11.749 ± 0.040 | 6.967 ± 0.459 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 17.022 ± 0.138 | - | 16.650 ± 0.123 | - | 16.094 ± 0.139 | 18.735 ± 0.405 | 67.536 ± 2.246 | 38.097 ± 0.628 |
| cpu/elementwise_reduction | `abs` | - | f64 | 8 | `33554432` | 11.280 ± 0.101 | - | 11.249 ± 0.053 | - | 11.713 ± 0.253 | 18.509 ± 0.361 | 70.485 ± 2.795 | 26.008 ± 0.277 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 20.751 ± 0.423 | - | 21.217 ± 1.088 | - | 20.650 ± 0.130 | 22.358 ± 0.558 | 69.220 ± 0.410 | 45.263 ± 2.895 |
| cpu/elementwise_reduction | `add` | - | f64 | 8 | `33554432` | 15.985 ± 0.058 | - | 15.866 ± 0.085 | - | 16.282 ± 0.265 | 22.377 ± 0.229 | 70.684 ± 0.747 | 30.020 ± 2.218 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 3.903 ± 0.071 | - | 3.154 ± 0.030 | - | 13.718 ± 0.543 | 10.387 ± 0.238 | 55.456 ± 4.047 | 15.317 ± 5.068 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 8 | `4194304` | 3.297 ± 0.017 | - | 1.830 ± 0.073 | - | 8.779 ± 0.369 | 10.154 ± 0.150 | 55.580 ± 3.758 | 7.882 ± 4.245 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 4.175 ± 0.019 | - | 4.180 ± 0.015 | - | 6.692 ± 0.066 | 7.241 ± 0.219 | 17.105 ± 4.980 | 9.927 ± 7.376 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 8 | `8388608` | 4.371 ± 0.079 | - | 4.326 ± 0.067 | - | 5.252 ± 0.145 | 7.100 ± 0.152 | 17.413 ± 4.855 | 7.329 ± 5.194 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 9.348 ± 0.096 | - | 9.343 ± 0.113 | - | 11.583 ± 0.164 | 11.703 ± 0.091 | 15.396 ± 0.070 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 8 | `33554432` | 9.455 ± 0.124 | - | 9.461 ± 0.122 | - | 10.211 ± 0.130 | 11.704 ± 0.135 | 15.362 ± 0.052 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.026 ± 0.008 | - | 3.034 ± 0.009 | - | 10.355 ± 0.366 | 26.166 ± 0.092 | 52.270 ± 4.141 | 13.719 ± 9.215 |
| cpu/elementwise_reduction | `cos` | - | f64 | 8 | `8388608` | 1.818 ± 0.016 | - | 1.809 ± 0.200 | - | 6.430 ± 0.259 | 26.072 ± 0.155 | 52.213 ± 4.028 | 8.793 ± 6.853 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 20.486 ± 0.449 | - | 20.365 ± 0.773 | - | 20.127 ± 0.208 | 22.112 ± 0.336 | 74.919 ± 1.818 | 43.412 ± 1.232 |
| cpu/elementwise_reduction | `div` | - | f64 | 8 | `33554432` | 15.889 ± 0.087 | - | 15.875 ± 0.092 | - | 16.128 ± 0.185 | 22.077 ± 0.378 | 77.086 ± 2.341 | 30.360 ± 0.405 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 1.871 ± 0.051 | - | 1.882 ± 0.380 | - | 7.488 ± 0.285 | 5.961 ± 0.287 | 40.616 ± 6.512 | 11.782 ± 7.289 |
| cpu/elementwise_reduction | `exp` | - | f64 | 8 | `8388608` | 1.806 ± 0.020 | - | 1.894 ± 0.056 | - | 4.754 ± 0.226 | 5.741 ± 0.293 | 40.318 ± 6.233 | 6.597 ± 7.605 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.272 ± 0.010 | - | 2.273 ± 0.008 | - | 4.022 ± 0.330 | 3.694 ± 0.234 | 24.797 ± 4.155 | 7.814 ± 5.548 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 8 | `4194304` | 1.150 ± 0.015 | - | 1.140 ± 0.009 | - | 1.975 ± 0.077 | 3.815 ± 0.104 | 24.724 ± 4.072 | 3.777 ± 3.327 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 2.986 ± 0.006 | - | 2.996 ± 0.011 | - | 10.310 ± 0.081 | 11.434 ± 0.088 | 50.644 ± 5.924 | 15.028 ± 8.107 |
| cpu/elementwise_reduction | `log` | - | f64 | 8 | `8388608` | 1.813 ± 0.446 | - | 1.825 ± 0.450 | - | 5.352 ± 0.128 | 12.170 ± 0.248 | 50.904 ± 6.082 | 11.035 ± 6.657 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 1.577 ± 0.007 | - | 1.587 ± 0.009 | - | 3.998 ± 0.180 | 6.494 ± 0.407 | 29.678 ± 4.135 | 8.373 ± 4.677 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 8 | `4194304` | 0.845 ± 0.103 | - | 0.835 ± 0.085 | - | 2.026 ± 0.186 | 6.141 ± 0.116 | 29.826 ± 4.177 | 4.271 ± 0.364 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 4 | `1024x64` | 0.097 ± 0.001 (superseded) | 0.111 ± 0.001 (superseded) | unsupported | - | unsupported | 0.103 ± 0.005 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 8 | `1024x64` | 0.093 ± 0.001 (superseded) | 0.110 ± 0.001 (superseded) | unsupported | - | unsupported | 0.148 ± 0.003 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.040 ± 0.000 | 0.041 ± 0.011 | unsupported | - | unsupported | 0.150 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 8 | `1024x64` | 0.036 ± 0.000 | 0.038 ± 0.000 | unsupported | - | unsupported | 0.217 ± 0.025 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.041 ± 0.002 | 0.039 ± 0.021 | unsupported | - | unsupported | 0.130 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 8 | `1024x64` | 0.036 ± 0.004 | 0.035 ± 0.000 | unsupported | - | unsupported | 0.201 ± 0.061 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 20.942 ± 0.153 | - | 20.953 ± 0.739 | - | 20.486 ± 0.102 | 22.471 ± 0.558 | 75.010 ± 2.164 | 43.723 ± 1.967 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 8 | `33554432` | 15.991 ± 0.127 | - | 15.930 ± 0.058 | - | 16.200 ± 0.176 | 22.308 ± 0.231 | 78.829 ± 2.288 | 30.307 ± 0.593 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 20.835 ± 0.264 | - | 20.737 ± 0.161 | - | 20.486 ± 0.150 | 22.352 ± 0.177 | 78.431 ± 1.498 | 43.372 ± 1.699 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 8 | `33554432` | 15.958 ± 0.085 | - | 15.966 ± 0.072 | - | 16.226 ± 0.205 | 22.294 ± 0.217 | 79.473 ± 1.575 | 30.014 ± 0.895 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 20.660 ± 1.294 | - | 20.414 ± 0.302 | - | 20.330 ± 0.164 | 22.339 ± 0.276 | 75.174 ± 1.746 | 43.705 ± 1.647 |
| cpu/elementwise_reduction | `mul` | - | f64 | 8 | `33554432` | 15.970 ± 0.068 | - | 15.885 ± 0.076 | - | 16.234 ± 0.164 | 22.299 ± 0.228 | 76.410 ± 1.492 | 30.587 ± 1.166 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 16.725 ± 0.870 | - | 16.382 ± 0.095 | - | 16.099 ± 0.098 | 20.982 ± 2.342 | 67.826 ± 2.531 | 37.780 ± 0.240 |
| cpu/elementwise_reduction | `neg` | - | f64 | 8 | `33554432` | 11.334 ± 0.070 | - | 11.268 ± 0.075 | - | 11.745 ± 0.213 | 18.569 ± 0.297 | 67.532 ± 2.068 | 26.236 ± 0.338 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 12.357 ± 0.022 | - | 12.376 ± 0.012 | - | 7.692 ± 0.219 | 15.069 ± 0.319 | 125.066 ± 5.010 | 22.348 ± 5.887 |
| cpu/elementwise_reduction | `pow` | - | f64 | 8 | `4194304` | 6.247 ± 0.051 | - | 6.197 ± 0.013 | - | 4.136 ± 0.134 | 14.833 ± 0.101 | 125.107 ± 5.121 | 11.335 ± 0.440 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.037 ± 0.120 | - | 6.045 ± 0.131 | - | 4.220 ± 0.013 | 16.952 ± 0.034 | 12.571 ± 0.040 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 8 | `8192x4096` | 4.751 ± 0.008 | - | 4.767 ± 0.006 | - | 4.105 ± 0.027 | 16.987 ± 0.052 | 12.614 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 4 | `2048x2048` | 0.504 ± 0.014 (superseded) | - | 0.507 ± 0.027 (superseded) | - | 8.231 ± 0.059 (superseded) | 0.462 ± 0.021 (superseded) | 1.124 ± 0.131 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 8 | `2048x2048` | 0.253 ± 0.003 (superseded) | - | 0.259 ± 0.012 (superseded) | - | 5.639 ± 0.029 (superseded) | 0.452 ± 0.063 (superseded) | 1.214 ± 0.067 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 4 | `2048x2048` | 0.460 ± 0.009 (superseded) | - | 0.471 ± 0.007 (superseded) | - | 0.787 ± 0.012 (superseded) | 1.171 ± 0.040 (superseded) | 0.622 ± 0.036 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 8 | `2048x2048` | 0.332 ± 0.003 (superseded) | - | 0.273 ± 0.005 (superseded) | - | 0.397 ± 0.008 (superseded) | 1.180 ± 0.037 (superseded) | 0.594 ± 0.020 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.291 ± 0.007 | - | 0.299 ± 0.012 | - | 0.200 ± 0.016 | 1.191 ± 0.045 | 1.143 ± 0.133 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.151 ± 0.003 | - | 0.152 ± 0.002 | - | 0.105 ± 0.005 | 1.209 ± 0.025 | 1.179 ± 0.139 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.420 ± 0.007 | - | 0.420 ± 0.006 | - | 0.622 ± 0.169 | 0.509 ± 0.048 | 0.602 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.260 ± 0.007 | - | 0.274 ± 0.006 | - | 0.398 ± 0.009 | 0.454 ± 0.013 | 0.594 ± 0.031 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 5.996 ± 0.191 | - | 5.989 ± 0.403 | - | 4.215 ± 0.005 | 16.988 ± 0.062 | 12.653 ± 0.037 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 8 | `8192x4096` | 4.748 ± 0.004 | - | 4.762 ± 0.009 | - | 4.113 ± 0.020 | 16.983 ± 0.042 | 12.600 ± 0.020 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 4 | `2048x2048` | 0.483 ± 0.024 (superseded) | - | 0.522 ± 0.066 (superseded) | - | 8.177 ± 0.144 (superseded) | 0.485 ± 0.056 (superseded) | 1.109 ± 0.084 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 8 | `2048x2048` | 0.237 ± 0.004 (superseded) | - | 0.240 ± 0.006 (superseded) | - | 6.321 ± 0.025 (superseded) | 0.531 ± 0.030 (superseded) | 1.121 ± 0.127 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 4 | `4096x4096` | 2.525 ± 0.039 (superseded) | - | 2.583 ± 0.022 (superseded) | - | 2.915 ± 0.014 (superseded) | 4.541 ± 0.103 (superseded) | 4.537 ± 0.079 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 8 | `4096x4096` | 2.091 ± 0.011 (superseded) | - | 2.134 ± 0.026 (superseded) | - | 1.941 ± 0.016 (superseded) | 4.549 ± 0.093 (superseded) | 4.500 ± 0.042 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.290 ± 0.005 | - | 0.299 ± 0.015 | - | 0.195 ± 0.011 | 1.200 ± 0.025 | 1.137 ± 0.116 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.149 ± 0.005 | - | 0.152 ± 0.006 | - | 0.106 ± 0.003 | 1.196 ± 0.036 | 1.113 ± 0.248 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.422 ± 0.009 | - | 0.444 ± 0.008 | - | 0.624 ± 0.007 | 0.500 ± 0.062 | 0.580 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.257 ± 0.006 | - | 0.252 ± 0.004 | - | 0.417 ± 0.004 | 0.456 ± 0.024 | 0.622 ± 0.014 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 4.945 ± 0.013 | - | 5.688 ± 0.051 | - | 4.130 ± 0.019 | 8.394 ± 0.064 | 6.529 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 8 | `8192x4096` | 4.678 ± 0.007 | - | 4.692 ± 0.005 | - | 4.190 ± 0.023 | 8.542 ± 0.049 | 6.985 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 4 | `2048x2048` | 0.178 ± 0.008 (superseded) | - | 0.170 ± 0.005 (superseded) | - | 0.684 ± 0.025 (superseded) | 0.428 ± 0.045 (superseded) | 0.590 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 8 | `2048x2048` | 0.094 ± 0.005 (superseded) | - | 0.099 ± 0.004 (superseded) | - | 0.570 ± 0.005 (superseded) | 0.442 ± 0.074 (superseded) | 0.611 ± 0.045 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 4 | `2048x2048` | 0.413 ± 0.006 (superseded) | - | 0.415 ± 0.006 (superseded) | - | 0.168 ± 0.008 (superseded) | 0.368 ± 0.064 (superseded) | 0.569 ± 0.063 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 8 | `2048x2048` | 0.239 ± 0.004 (superseded) | - | 0.240 ± 0.004 (superseded) | - | 0.096 ± 0.009 (superseded) | 0.367 ± 0.050 (superseded) | 0.591 ± 0.030 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.182 ± 0.018 | - | 0.179 ± 0.006 | - | 0.178 ± 0.009 | 0.355 ± 0.040 | 0.610 ± 0.034 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.096 ± 0.004 | - | 0.098 ± 0.003 | - | 0.093 ± 0.003 | 0.374 ± 0.055 | 0.577 ± 0.009 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.409 ± 0.008 | - | 0.436 ± 0.006 | - | 0.655 ± 0.020 | 0.474 ± 0.024 | 0.583 ± 0.020 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.241 ± 0.005 | - | 0.247 ± 0.004 | - | 0.564 ± 0.014 | 0.449 ± 0.085 | 0.581 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 4.932 ± 0.012 | - | 4.946 ± 0.010 | - | 4.196 ± 0.019 | 5.998 ± 0.153 | 7.172 ± 0.273 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 8 | `8192x4096` | 4.673 ± 0.003 | - | 4.687 ± 0.006 | - | 4.253 ± 0.037 | 6.007 ± 0.161 | 6.938 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 4 | `2048x2048` | 0.181 ± 0.007 (superseded) | - | 0.174 ± 0.015 (superseded) | - | 0.647 ± 0.010 (superseded) | 0.454 ± 0.054 (superseded) | 0.656 ± 0.072 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 8 | `2048x2048` | 0.089 ± 0.005 (superseded) | - | 0.098 ± 0.004 (superseded) | - | 0.431 ± 0.006 (superseded) | 0.426 ± 0.059 (superseded) | 0.573 ± 0.028 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 4 | `2048x2048` | 0.410 ± 0.008 (superseded) | - | 0.413 ± 0.006 (superseded) | - | 0.181 ± 0.014 (superseded) | 0.329 ± 0.032 (superseded) | 0.577 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 8 | `2048x2048` | 0.240 ± 0.003 (superseded) | - | 0.246 ± 0.004 (superseded) | - | 0.093 ± 0.003 (superseded) | 0.304 ± 0.045 (superseded) | 0.591 ± 0.048 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.156 ± 0.007 | - | 0.179 ± 0.012 | - | 0.163 ± 0.016 | 0.327 ± 0.037 | 0.581 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.093 ± 0.001 | - | 0.101 ± 0.003 | - | 0.088 ± 0.002 | 0.306 ± 0.041 | 0.581 ± 0.040 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 4 | `2048x2048` | 0.172 ± 0.002 (superseded) | 0.166 ± 0.002 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 8 | `2048x2048` | 0.088 ± 0.001 (superseded) | 0.085 ± 0.004 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.158 ± 0.002 | 0.189 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.086 ± 0.003 | 0.085 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.383 ± 0.001 | 0.396 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.240 ± 0.004 | 0.245 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.389 ± 0.009 | - | 0.403 ± 0.005 | - | 0.642 ± 0.005 | 0.474 ± 0.045 | 0.582 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.229 ± 0.006 | - | 0.248 ± 0.005 | - | 0.460 ± 0.005 | 0.430 ± 0.104 | 0.571 ± 0.033 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 10.674 ± 1.190 | - | 8.921 ± 0.169 | - | 10.542 ± 0.174 | 13.295 ± 0.324 | 46.999 ± 4.006 | 14.686 ± 7.943 |
| cpu/elementwise_reduction | `rem` | - | f64 | 8 | `8388608` | 4.648 ± 0.078 | - | 4.538 ± 0.058 | - | 6.389 ± 0.456 | 14.163 ± 0.230 | 47.840 ± 3.840 | 7.839 ± 6.512 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 17.411 ± 0.176 | - | 17.412 ± 0.137 | - | 21.969 ± 0.312 | 35.281 ± 0.619 | 183.336 ± 0.392 | 57.502 ± 1.690 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 8 | `33554432` | 11.135 ± 0.095 | - | 11.178 ± 0.080 | - | 12.455 ± 0.277 | 34.325 ± 0.337 | 183.852 ± 0.378 | 36.786 ± 0.860 |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 21.820 ± 0.245 | - | 21.699 ± 0.229 | - | 24.392 ± 0.211 | 23.529 ± 0.655 | 75.984 ± 1.460 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 8 | `33554432` | 17.572 ± 0.147 | - | 17.423 ± 0.057 | - | 17.373 ± 0.126 | 24.794 ± 0.316 | 76.603 ± 2.215 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 17.317 ± 0.205 | - | 17.223 ± 0.190 | - | 18.015 ± 0.137 | 19.174 ± 0.464 | 70.570 ± 2.161 | 38.598 ± 0.836 |
| cpu/elementwise_reduction | `sign` | - | f64 | 8 | `33554432` | 11.478 ± 0.063 | - | 11.417 ± 0.106 | - | 12.234 ± 0.119 | 18.822 ± 0.271 | 66.977 ± 1.700 | 26.391 ± 0.473 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.263 ± 0.007 | - | 2.278 ± 0.135 | - | 10.543 ± 0.806 | 26.058 ± 0.090 | 50.548 ± 3.970 | 18.377 ± 7.507 |
| cpu/elementwise_reduction | `sin` | - | f64 | 8 | `8388608` | 1.807 ± 0.015 | - | 1.812 ± 0.210 | - | 6.673 ± 0.239 | 25.893 ± 0.157 | 50.132 ± 4.155 | 11.086 ± 5.479 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 16.578 ± 0.061 | - | 16.325 ± 0.082 | - | 32.401 ± 0.296 | 19.276 ± 0.434 | 138.606 ± 0.355 | 48.037 ± 0.172 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 8 | `33554432` | 11.152 ± 0.133 | - | 11.156 ± 0.107 | - | 17.004 ± 0.326 | 17.733 ± 0.661 | 139.012 ± 0.672 | 31.947 ± 2.051 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 20.847 ± 0.660 | - | 20.578 ± 0.538 | - | 20.710 ± 0.110 | 22.448 ± 0.251 | 73.966 ± 1.139 | 43.566 ± 1.716 |
| cpu/elementwise_reduction | `sub` | - | f64 | 8 | `33554432` | 15.942 ± 0.097 | - | 15.850 ± 0.029 | - | 16.212 ± 0.140 | 22.399 ± 0.350 | 72.347 ± 0.868 | 31.414 ± 0.919 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 5.435 ± 0.009 | - | 5.438 ± 0.010 | - | 14.706 ± 0.625 | 5.676 ± 0.268 | 54.998 ± 6.427 | 16.194 ± 7.144 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 8 | `8388608` | 2.728 ± 0.014 | - | 2.743 ± 0.014 | - | 8.812 ± 0.104 | 5.483 ± 0.123 | 55.055 ± 6.005 | 8.298 ± 8.078 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 21.776 ± 0.185 | 21.375 ± 0.093 | unsupported | - | 24.764 ± 0.213 | 24.374 ± 0.673 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 8 | `33554432` | 17.387 ± 0.037 | 17.469 ± 0.123 | unsupported | - | 17.281 ± 0.111 | 24.106 ± 0.725 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.161 ± 0.004 | - | 0.166 ± 0.006 | - | 0.154 ± 0.006 | 0.630 ± 0.134 | 3.393 ± 1.624 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 8 | `1048576+1048576` | 0.094 ± 0.008 | - | 0.102 ± 0.007 | - | 0.080 ± 0.003 | 0.625 ± 0.133 | 3.515 ± 1.687 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.164 ± 0.008 | - | 0.163 ± 0.004 | - | 0.144 ± 0.003 | 0.180 ± 0.041 | 0.885 ± 0.211 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 8 | `4194304 -> 2097152` | 0.092 ± 0.008 | - | 0.095 ± 0.003 | - | 0.076 ± 0.004 | 0.145 ± 0.040 | 3.494 ± 1.756 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.297 ± 0.009 | - | unsupported | - | 0.274 ± 0.027 | 0.670 ± 0.042 | 4.042 ± 1.417 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 8 | `2097152` | 0.212 ± 0.031 | - | unsupported | - | 0.173 ± 0.033 | 0.515 ± 0.046 | 3.194 ± 2.624 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.126 ± 0.002 | - | 0.129 ± 0.004 | - | 0.143 ± 0.008 | 0.085 ± 0.057 | 0.674 ± 0.166 | - |
| cpu/indexing_layout | `gather` | - | f64 | 8 | `262144` | 0.069 ± 0.001 | - | 0.069 ± 0.001 | - | 0.074 ± 0.001 | 0.101 ± 0.047 | 0.648 ± 0.364 | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.162 ± 0.008 | - | 0.163 ± 0.007 | - | 0.233 ± 0.008 | 0.244 ± 0.030 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 8 | `2097152` | 0.082 ± 0.002 | - | 0.085 ± 0.004 | - | 0.117 ± 0.008 | 0.260 ± 0.027 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.154 ± 0.006 | - | 0.151 ± 0.008 | - | 0.153 ± 0.007 | 0.162 ± 0.052 | 1.211 ± 3.774 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 8 | `2097152` | 0.089 ± 0.010 | - | 0.097 ± 0.009 | - | 0.076 ± 0.006 | 0.166 ± 0.041 | 2.594 ± 3.663 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.662 ± 0.004 | - | 0.664 ± 0.004 | - | 0.250 ± 0.001 | 0.290 ± 0.094 | 0.348 ± 0.520 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 8 | `262144` | 0.669 ± 0.003 | - | 0.671 ± 0.003 | - | 0.264 ± 0.004 | 0.290 ± 0.096 | 0.288 ± 0.012 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.505 ± 0.019 | - | 0.001 ± 0.000 | - | 0.419 ± 0.029 | 0.747 ± 0.181 | 5.258 ± 2.423 | - |
| cpu/indexing_layout | `slice` | - | f64 | 8 | `4194304 -> 2096128` | 0.380 ± 0.034 | - | 0.001 ± 0.000 | - | 0.338 ± 0.019 | 0.292 ± 0.056 | 5.342 ± 2.534 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.088 ± 0.000 | - | 0.087 ± 0.001 | - | 0.035 ± 0.000 | 0.082 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.140 ± 0.001 | - | 0.142 ± 0.000 | - | 0.054 ± 0.000 | 0.117 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.073 ± 0.000 | - | 0.080 ± 0.000 | - | 0.173 ± 0.001 | 0.268 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.036 ± 0.000 | - | 0.039 ± 0.000 | - | 0.108 ± 0.002 | 0.088 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.072 ± 0.000 | - | 0.072 ± 0.000 | - | 0.790 ± 0.005 | 0.294 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.027 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x2x2` | 0.087 ± 0.001 | - | 0.088 ± 0.001 | - | 0.032 ± 0.000 | 0.091 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x4x4` | 0.141 ± 0.001 | - | 0.142 ± 0.000 | - | 0.050 ± 0.000 | 0.127 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x8x8` | 0.041 ± 0.000 | - | 0.043 ± 0.000 | - | 0.164 ± 0.001 | 0.279 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x128x128` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.098 ± 0.001 | 0.126 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x32x32` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x128x128` | 0.040 ± 0.000 | - | 0.041 ± 0.000 | - | 0.729 ± 0.002 | 0.342 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x32x32` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.026 ± 0.000 | 0.034 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.127 ± 0.001 | - | 0.129 ± 0.000 | - | 0.600 ± 0.006 | 0.760 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.505 ± 0.002 | - | 0.508 ± 0.003 | - | 2.009 ± 0.003 | 2.451 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.527 ± 0.004 | - | 1.532 ± 0.004 | - | 6.134 ± 0.004 | 4.968 ± 1.616 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 0.978 ± 0.012 | - | 0.984 ± 0.018 | - | 1.284 ± 0.016 | 2.191 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.068 ± 0.006 | - | 0.069 ± 0.001 | - | 0.103 ± 0.001 | 0.172 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.043 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.052 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 1.950 ± 0.002 | - | 1.928 ± 0.004 | - | 9.989 ± 0.014 | 9.616 ± 0.235 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.139 ± 0.001 | - | 0.141 ± 0.001 | - | 0.789 ± 0.002 | 0.387 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.049 ± 0.000 | - | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.090 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x2x2` | 0.067 ± 0.000 | - | 0.069 ± 0.000 | - | 0.575 ± 0.006 | 0.810 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x4x4` | 0.258 ± 0.002 | - | 0.259 ± 0.003 | - | 2.004 ± 0.001 | 2.547 ± 1.126 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x8x8` | 0.778 ± 0.002 | - | 0.772 ± 0.002 | - | 6.124 ± 0.006 | 7.758 ± 1.990 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x128x128` | 0.965 ± 0.013 | - | 0.977 ± 0.023 | - | 1.073 ± 0.007 | 2.538 ± 0.261 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x32x32` | 0.067 ± 0.002 | - | 0.069 ± 0.000 | - | 0.104 ± 0.001 | 0.122 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x8x8` | 0.008 ± 0.004 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.043 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.065 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x128x128` | 0.997 ± 0.008 | - | 0.996 ± 0.009 | - | 8.274 ± 0.020 | 6.959 ± 0.408 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x32x32` | 0.075 ± 0.000 | - | 0.074 ± 0.001 | - | 0.799 ± 0.003 | 0.561 ± 0.591 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x8x8` | 0.049 ± 0.001 | - | 0.051 ± 0.000 | - | 0.052 ± 0.000 | 0.088 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.423 ± 0.006 | - | 0.425 ± 0.004 | - | 0.335 ± 0.004 | 0.285 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.460 ± 0.002 | - | 0.459 ± 0.003 | - | 1.728 ± 0.015 | 1.207 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.344 ± 0.005 | - | 1.346 ± 0.006 | - | 5.236 ± 0.008 | 3.198 ± 0.996 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.607 ± 0.017 | - | 0.611 ± 0.006 | - | 0.732 ± 0.031 | 1.201 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.063 ± 0.003 | - | 0.062 ± 0.001 | - | 0.073 ± 0.004 | 0.091 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 1.224 ± 0.008 | - | 1.222 ± 0.008 | - | 5.616 ± 0.008 | 5.315 ± 0.192 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.124 ± 0.001 | - | 0.124 ± 0.002 | - | 0.549 ± 0.003 | 0.314 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | 0.045 ± 0.000 | - | 0.045 ± 0.000 | 0.067 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x2x2` | 0.433 ± 0.003 | - | 0.436 ± 0.003 | - | 0.333 ± 0.004 | 0.317 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x4x4` | 0.232 ± 0.001 | - | 0.235 ± 0.002 | - | 1.725 ± 0.002 | 1.241 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x8x8` | 0.679 ± 0.002 | - | 0.681 ± 0.002 | - | 5.236 ± 0.004 | 3.799 ± 0.616 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x128x128` | 0.600 ± 0.014 | - | 0.618 ± 0.016 | - | 0.707 ± 0.007 | 1.199 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x32x32` | 0.061 ± 0.002 | - | 0.062 ± 0.001 | - | 0.074 ± 0.001 | 0.090 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x128x128` | 0.648 ± 0.009 | - | 0.648 ± 0.006 | - | 5.414 ± 0.024 | 3.848 ± 0.159 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x32x32` | 0.066 ± 0.001 | - | 0.068 ± 0.001 | - | 0.561 ± 0.002 | 0.296 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x8x8` | 0.043 ± 0.000 | - | 0.045 ± 0.000 | - | 0.045 ± 0.000 | 0.066 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.337 ± 0.001 | - | 0.343 ± 0.002 | - | 0.177 ± 0.001 | 0.288 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.328 ± 0.003 | - | 0.329 ± 0.002 | - | 0.882 ± 0.003 | 1.140 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.896 ± 0.001 | - | 0.903 ± 0.003 | - | 2.766 ± 0.002 | 2.419 ± 0.949 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.512 ± 0.015 | - | 0.511 ± 0.005 | - | 0.496 ± 0.004 | 1.277 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.039 ± 0.001 | - | 0.040 ± 0.000 | - | 0.035 ± 0.000 | 0.105 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.034 ± 0.005 | - | 1.035 ± 0.004 | - | 3.816 ± 0.008 | 5.033 ± 1.666 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.079 ± 0.001 | - | 0.080 ± 0.000 | - | 0.228 ± 0.000 | 0.332 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.028 ± 0.000 | 0.066 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x2x2` | 0.347 ± 0.004 | - | 0.349 ± 0.002 | - | 0.176 ± 0.001 | 0.291 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x4x4` | 0.167 ± 0.001 | - | 0.169 ± 0.002 | - | 0.888 ± 0.001 | 1.287 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x8x8` | 0.450 ± 0.003 | - | 0.451 ± 0.003 | - | 2.776 ± 0.003 | 3.270 ± 0.608 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x128x128` | 0.505 ± 0.002 | - | 0.506 ± 0.005 | - | 0.521 ± 0.004 | 1.188 ± 0.828 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x32x32` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.087 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x128x128` | 0.520 ± 0.004 | - | 0.526 ± 0.004 | - | 4.014 ± 0.007 | 3.595 ± 0.585 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x32x32` | 0.042 ± 0.000 | - | 0.044 ± 0.000 | - | 0.228 ± 0.002 | 0.312 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.027 ± 0.000 | 0.067 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.118 ± 0.001 | - | 0.121 ± 0.001 | - | 0.074 ± 0.001 | 0.094 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.209 ± 0.003 | - | 0.211 ± 0.003 | - | 0.109 ± 0.001 | 0.167 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.160 ± 0.001 | - | 0.169 ± 0.002 | - | 0.180 ± 0.003 | 0.402 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.105 ± 0.001 | - | 0.109 ± 0.001 | - | 0.137 ± 0.004 | 0.160 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.213 ± 0.002 | - | 0.211 ± 0.002 | - | 0.296 ± 0.002 | 0.528 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.033 ± 0.000 | 0.079 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x2x2` | 0.118 ± 0.007 | - | 0.119 ± 0.000 | - | 0.064 ± 0.001 | 0.121 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x4x4` | 0.223 ± 0.002 | - | 0.208 ± 0.001 | - | 0.098 ± 0.000 | 0.187 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x8x8` | 0.087 ± 0.001 | - | 0.090 ± 0.001 | - | 0.147 ± 0.001 | 0.419 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x128x128` | 0.106 ± 0.002 | - | 0.108 ± 0.002 | - | 0.135 ± 0.001 | 0.163 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x32x32` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x64x24` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x128x128` | 0.115 ± 0.003 | - | 0.115 ± 0.001 | - | 0.208 ± 0.002 | 0.394 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x32x32` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.028 ± 0.000 | 0.135 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.028 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.241 ± 0.006 | - | 0.237 ± 0.001 | - | 0.137 ± 0.000 | 0.241 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.156 ± 0.002 | - | 0.148 ± 0.001 | - | 0.414 ± 0.002 | 0.693 ± 0.160 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.360 ± 0.003 | - | 0.352 ± 0.003 | - | 1.092 ± 0.004 | 0.803 ± 0.207 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.199 ± 0.002 | - | 0.206 ± 0.010 | - | 0.320 ± 0.005 | 0.554 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.017 ± 0.001 | - | 0.018 ± 0.001 | - | 0.021 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.012 ± 0.001 | - | 0.014 ± 0.000 | - | 0.025 ± 0.000 | 0.025 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.437 ± 0.003 | - | 0.431 ± 0.004 | - | 2.377 ± 0.007 | 3.878 ± 0.396 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.035 ± 0.002 | - | 0.035 ± 0.001 | - | 0.137 ± 0.000 | 0.136 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x2x2` | 0.235 ± 0.002 | - | 0.264 ± 0.001 | - | 0.135 ± 0.001 | 0.242 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x4x4` | 0.079 ± 0.001 | - | 0.084 ± 0.001 | - | 0.407 ± 0.002 | 0.666 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x8x8` | 0.183 ± 0.001 | - | 0.180 ± 0.001 | - | 1.078 ± 0.005 | 0.642 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x128x128` | 0.209 ± 0.006 | - | 0.207 ± 0.002 | - | 0.287 ± 0.006 | 1.254 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x32x32` | 0.017 ± 0.001 | - | 0.018 ± 0.001 | - | 0.024 ± 0.001 | 0.035 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.027 ± 0.000 | 0.033 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x128x128` | 0.231 ± 0.002 | - | 0.231 ± 0.003 | - | 2.102 ± 0.007 | 5.778 ± 0.601 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x32x32` | 0.021 ± 0.001 | - | 0.023 ± 0.001 | - | 0.141 ± 0.000 | 0.146 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.162 ± 0.000 | - | 0.125 ± 0.001 | - | 0.056 ± 0.001 | 0.257 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.066 ± 0.000 | - | 0.080 ± 0.001 | - | 0.077 ± 0.001 | 0.358 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.159 ± 0.001 | - | 0.180 ± 0.003 | - | 0.221 ± 0.002 | 0.903 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.069 ± 0.002 | - | 0.067 ± 0.001 | - | 0.118 ± 0.001 | 0.145 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.001 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.145 ± 0.001 | - | 0.155 ± 0.002 | - | 0.265 ± 0.001 | 0.665 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.016 ± 0.000 | - | 0.020 ± 0.000 | - | 0.033 ± 0.000 | 0.122 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.162 ± 0.001 | - | 0.126 ± 0.001 | - | 0.052 ± 0.000 | 0.268 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.037 ± 0.000 | - | 0.050 ± 0.001 | - | 0.072 ± 0.000 | 0.361 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.088 ± 0.001 | - | 0.102 ± 0.005 | - | 0.197 ± 0.001 | 0.805 ± 0.270 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x128x128,rhs=1` | 0.072 ± 0.001 | - | 0.066 ± 0.002 | - | 0.117 ± 0.001 | 0.135 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x128x128,rhs=1` | 0.082 ± 0.001 | - | 0.105 ± 0.002 | - | 0.184 ± 0.001 | 0.501 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x32x32,rhs=1` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.028 ± 0.000 | 0.095 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.315 ± 0.002 | - | 0.314 ± 0.002 | - | 1.284 ± 0.004 | 1.743 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.865 ± 0.001 | - | 0.868 ± 0.004 | - | 4.654 ± 0.003 | 1.576 ± 0.133 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.459 ± 0.007 | - | 2.469 ± 0.007 | - | 14.529 ± 0.015 | 7.284 ± 0.478 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.319 ± 0.031 | - | 2.340 ± 0.049 | - | 3.018 ± 0.012 | 3.347 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.125 ± 0.007 | - | 0.129 ± 0.001 | - | 0.199 ± 0.002 | 0.206 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.099 ± 0.002 | - | 0.101 ± 0.001 | - | 0.172 ± 0.002 | 0.185 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.049 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.043 ± 0.000 | - | 0.064 ± 0.000 | 0.064 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 4.672 ± 0.018 | - | 4.681 ± 0.018 | - | 23.823 ± 0.028 | 16.055 ± 0.917 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.253 ± 0.003 | - | 0.254 ± 0.001 | - | 1.533 ± 0.002 | 0.463 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.077 ± 0.000 | - | 0.080 ± 0.000 | - | 0.120 ± 0.001 | 0.137 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x2x2` | 0.152 ± 0.001 | - | 0.155 ± 0.001 | - | 1.280 ± 0.011 | 1.765 ± 0.167 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x4x4` | 0.435 ± 0.003 | - | 0.436 ± 0.003 | - | 4.594 ± 0.005 | 1.578 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x8x8` | 1.240 ± 0.005 | - | 1.243 ± 0.005 | - | 14.558 ± 0.042 | 3.873 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x128x128` | 2.335 ± 0.045 | - | 2.303 ± 0.004 | - | 2.706 ± 0.011 | 3.773 ± 0.203 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x32x32` | 0.124 ± 0.003 | - | 0.126 ± 0.001 | - | 0.201 ± 0.002 | 0.180 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x64x24` | 0.096 ± 0.002 | - | 0.099 ± 0.001 | - | 0.171 ± 0.001 | 0.192 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x8x8` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.048 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.023 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x8x8` | 0.039 ± 0.000 | - | 0.042 ± 0.000 | - | 0.064 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x128x128` | 2.374 ± 0.021 | - | 2.369 ± 0.018 | - | 21.387 ± 0.039 | 12.370 ± 0.429 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x2x2` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x32x32` | 0.132 ± 0.002 | - | 0.134 ± 0.001 | - | 1.550 ± 0.003 | 0.385 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x4x4` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x8x8` | 0.077 ± 0.001 | - | 0.079 ± 0.000 | - | 0.119 ± 0.000 | 0.119 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.945 ± 0.013 | - | 0.950 ± 0.017 | - | 0.898 ± 0.010 | 1.092 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.685 ± 0.003 | - | 0.686 ± 0.004 | - | 3.897 ± 0.004 | 1.173 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 1.985 ± 0.004 | - | 1.990 ± 0.010 | - | 12.755 ± 0.007 | 5.647 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.357 ± 0.022 | - | 1.367 ± 0.014 | - | 1.816 ± 0.016 | 1.971 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.097 ± 0.002 | - | 0.099 ± 0.002 | - | 0.140 ± 0.002 | 0.155 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.072 ± 0.003 | - | 0.074 ± 0.001 | - | 0.107 ± 0.001 | 0.147 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 2.727 ± 0.010 | - | 2.728 ± 0.018 | - | 14.127 ± 0.022 | 9.026 ± 0.251 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.195 ± 0.002 | - | 0.197 ± 0.002 | - | 1.066 ± 0.002 | 0.353 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.063 ± 0.000 | - | 0.065 ± 0.000 | - | 0.100 ± 0.000 | 0.098 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x2x2` | 0.935 ± 0.002 | - | 0.938 ± 0.002 | - | 0.892 ± 0.003 | 1.091 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x4x4` | 0.344 ± 0.002 | - | 0.346 ± 0.003 | - | 3.888 ± 0.016 | 1.241 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x8x8` | 0.994 ± 0.004 | - | 0.998 ± 0.006 | - | 12.740 ± 0.014 | 3.334 ± 1.443 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x128x128` | 1.369 ± 0.047 | - | 1.363 ± 0.028 | - | 1.757 ± 0.011 | 1.971 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x32x32` | 0.097 ± 0.003 | - | 0.099 ± 0.001 | - | 0.140 ± 0.002 | 0.137 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x64x24` | 0.072 ± 0.002 | - | 0.074 ± 0.001 | - | 0.106 ± 0.001 | 0.135 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x8x8` | 0.032 ± 0.000 | - | 0.035 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x128x128` | 1.405 ± 0.014 | - | 1.405 ± 0.010 | - | 13.688 ± 0.033 | 8.491 ± 2.276 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x32x32` | 0.102 ± 0.001 | - | 0.105 ± 0.002 | - | 1.081 ± 0.002 | 0.245 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x4x4` | 0.023 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x8x8` | 0.063 ± 0.000 | - | 0.065 ± 0.000 | - | 0.100 ± 0.000 | 0.099 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.495 ± 0.005 | - | unsupported | - | 0.258 ± 0.002 | 0.564 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.475 ± 0.003 | - | unsupported | - | 1.703 ± 0.006 | 0.843 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.309 ± 0.003 | - | unsupported | - | 4.576 ± 0.004 | 2.981 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.055 ± 0.016 | - | unsupported | - | 0.960 ± 0.007 | 1.033 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.051 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.057 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.156 ± 0.005 | - | unsupported | - | 7.512 ± 0.010 | 4.553 ± 1.715 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.104 ± 0.001 | - | unsupported | - | 0.360 ± 0.002 | 0.135 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | unsupported | - | 0.041 ± 0.000 | 0.050 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x2x2` | 0.496 ± 0.008 | - | unsupported | - | 0.261 ± 0.003 | 0.575 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x4x4` | 0.239 ± 0.001 | - | unsupported | - | 1.726 ± 0.003 | 0.779 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x8x8` | 0.658 ± 0.003 | - | unsupported | - | 4.599 ± 0.008 | 0.957 ± 0.681 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x128x128` | 1.047 ± 0.007 | - | unsupported | - | 0.963 ± 0.015 | 1.053 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x32x32` | 0.051 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x64x24` | 0.037 ± 0.002 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x128x128` | 1.076 ± 0.004 | - | unsupported | - | 7.471 ± 0.015 | 6.069 ± 1.046 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x32x32` | 0.055 ± 0.001 | - | unsupported | - | 0.359 ± 0.002 | 0.121 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x8x8` | 0.042 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.341 ± 0.007 | - | unsupported | - | 0.249 ± 0.004 | 1.130 ± 0.207 | 1.714 ± 0.450 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.101 ± 0.000 | - | unsupported | - | 0.029 ± 0.002 | 0.103 ± 0.025 | 0.079 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.164 ± 0.000 | - | unsupported | - | 0.039 ± 0.001 | 0.159 ± 0.024 | 0.147 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.131 ± 0.007 | - | unsupported | - | 0.071 ± 0.001 | 0.654 ± 0.037 | 0.503 ± 0.053 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.202 ± 0.003 | - | unsupported | - | 0.127 ± 0.001 | 1.197 ± 0.106 | 1.420 ± 0.366 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.100 ± 0.001 | - | unsupported | - | 0.025 ± 0.001 | 0.098 ± 0.021 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.162 ± 0.003 | - | unsupported | - | 0.035 ± 0.001 | 0.166 ± 0.021 | 0.148 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.076 ± 0.005 | - | unsupported | - | 0.051 ± 0.001 | 0.399 ± 0.112 | 0.508 ± 0.151 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.173 ± 0.001 | - | unsupported | - | 0.338 ± 0.002 | 0.614 ± 0.061 | 0.316 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.047 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.186 ± 0.025 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.056 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.207 ± 0.025 | 0.080 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.074 ± 0.000 | - | unsupported | - | 0.151 ± 0.001 | 0.337 ± 0.014 | 0.149 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.119 ± 0.002 | - | unsupported | - | 0.329 ± 0.002 | 0.694 ± 0.013 | 0.320 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.047 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.183 ± 0.034 | 0.051 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.057 ± 0.001 | - | unsupported | - | 0.039 ± 0.000 | 0.218 ± 0.024 | 0.082 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.053 ± 0.001 | - | unsupported | - | 0.148 ± 0.000 | 0.337 ± 0.024 | 0.151 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.078 ± 0.000 | - | 0.081 ± 0.001 | - | 0.174 ± 0.005 | 0.390 ± 0.132 | 0.186 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | - | 0.056 ± 0.002 | 0.076 ± 0.001 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.044 ± 0.000 | - | 0.046 ± 0.000 | - | 0.068 ± 0.001 | 0.095 ± 0.002 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.036 ± 0.000 | - | 0.038 ± 0.000 | - | 0.103 ± 0.001 | 0.192 ± 0.029 | 0.095 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.042 ± 0.000 | - | 0.044 ± 0.000 | - | 0.173 ± 0.003 | 0.367 ± 0.035 | 0.190 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | - | 0.055 ± 0.000 | 0.077 ± 0.000 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.044 ± 0.000 | - | 0.046 ± 0.000 | - | 0.068 ± 0.001 | 0.096 ± 0.001 | 0.055 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.101 ± 0.001 | 0.176 ± 0.033 | 0.095 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 7.190 ± 0.023 | - | 6.779 ± 0.014 | - | 18.885 ± 0.156 | 20.461 ± 2.989 | 21.788 ± 2.654 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 8 | `1536x1536` | 4.607 ± 0.014 | - | 4.782 ± 0.022 | - | 9.258 ± 0.062 | 20.694 ± 4.258 | 20.004 ± 4.600 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 6.186 ± 0.032 | - | 3.699 ± 0.009 | - | 5.993 ± 0.016 | 6.270 ± 0.069 | 5.712 ± 0.480 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 8 | `1024x1024` | 5.019 ± 0.022 | - | 2.520 ± 0.013 | - | 3.518 ± 0.024 | 6.822 ± 2.088 | 4.732 ± 0.420 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 5.523 ± 0.014 | - | 5.544 ± 0.008 | - | 6.377 ± 0.017 | 6.457 ± 0.009 | 6.263 ± 0.116 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 8 | `160x160` | 5.501 ± 0.005 | - | 5.520 ± 0.018 | - | 6.309 ± 0.015 | 6.502 ± 0.050 | 6.324 ± 0.047 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.024 ± 0.008 | - | 7.027 ± 0.004 | - | 7.233 ± 0.007 | 8.132 ± 0.012 | 7.903 ± 0.024 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 8 | `192x192` | 7.108 ± 0.035 | - | 7.162 ± 0.010 | - | 7.093 ± 0.020 | 8.201 ± 0.034 | 7.976 ± 0.020 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 7.478 ± 0.016 | - | 7.490 ± 0.011 | - | 9.011 ± 0.009 | 22.171 ± 0.040 | 7.932 ± 0.030 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 8 | `512x512` | 7.233 ± 0.021 | - | 7.171 ± 0.013 | - | 7.627 ± 0.012 | 22.606 ± 0.353 | 7.934 ± 0.061 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.156 ± 0.001 | 0.160 ± 0.001 | unsupported | - | 0.325 ± 0.003 | 0.698 ± 0.032 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.637 ± 0.003 | 1.647 ± 0.004 | unsupported | - | 3.085 ± 0.016 | 4.580 ± 0.013 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `256x128` | 0.152 ± 0.001 | 0.156 ± 0.001 | unsupported | - | 0.249 ± 0.042 | 1.122 ± 0.021 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `768x384` | 1.408 ± 0.004 | 1.427 ± 0.002 | unsupported | - | 1.774 ± 0.007 | 6.174 ± 1.943 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 5.922 ± 0.013 | - | 5.826 ± 0.016 | - | 10.860 ± 0.024 | 8.910 ± 0.078 | 7.158 ± 0.141 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 8 | `768x768` | 3.898 ± 0.017 | - | 3.878 ± 0.012 | - | 5.720 ± 0.022 | 6.165 ± 0.425 | 4.727 ± 0.035 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 2.834 ± 0.012 | 2.800 ± 0.006 | - | 3.419 ± 0.017 | 31.140 ± 0.428 | 3.178 ± 0.057 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 8 | `768x384,rhs=16` | - | 2.336 ± 0.014 | 2.330 ± 0.014 | - | 2.003 ± 0.005 | 30.630 ± 1.227 | 3.100 ± 0.053 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 6.089 ± 0.023 | - | 6.174 ± 0.037 | - | 11.623 ± 0.088 | 11.617 ± 0.171 | 12.788 ± 4.422 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 8 | `1024x1024` | 5.077 ± 0.033 | - | 5.210 ± 0.078 | - | 5.926 ± 0.997 | 10.657 ± 2.068 | 8.090 ± 5.786 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.166 ± 0.007 | - | 0.159 ± 0.019 | - | 0.881 ± 0.028 | 1.798 ± 0.403 | 2.825 ± 0.004 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 8 | `2048x2048` | 0.093 ± 0.006 | - | 0.096 ± 0.017 | - | 0.866 ± 0.016 | 4.852 ± 0.260 | 2.831 ± 0.002 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 8.961 ± 0.082 | - | 8.948 ± 0.025 | - | 11.639 ± 0.042 | 11.856 ± 0.138 | 12.547 ± 0.305 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 8 | `512x256` | 8.670 ± 0.080 | - | 8.892 ± 0.049 | - | 9.720 ± 0.044 | 12.798 ± 4.692 | 12.132 ± 0.831 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 8.981 ± 0.039 | - | 8.940 ± 0.021 | - | 11.643 ± 0.038 | 11.837 ± 0.125 | 12.511 ± 0.220 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 8 | `512x256` | 8.719 ± 0.067 | - | 8.884 ± 0.036 | - | 9.732 ± 0.049 | 12.988 ± 2.844 | 12.291 ± 0.430 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.475 ± 0.002 | 0.475 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 4.604 ± 0.081 | 4.566 ± 0.009 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `256x128` | 0.474 ± 0.004 | 0.479 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `768x384` | 3.431 ± 0.022 | 3.456 ± 0.020 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.472 ± 0.001 | 0.472 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 4.503 ± 0.038 | 4.496 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `256x128` | 0.472 ± 0.004 | 0.474 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `768x384` | 3.414 ± 0.017 | 3.459 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 6.202 ± 0.022 | - | 3.692 ± 0.007 | - | 5.996 ± 0.012 | 6.263 ± 0.041 | 5.779 ± 0.410 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 8 | `1024x1024` | 5.104 ± 0.013 | - | 2.499 ± 0.008 | - | 3.512 ± 0.007 | 5.433 ± 0.177 | 3.746 ± 0.760 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 12.359 ± 0.086 | 12.244 ± 0.023 | - | 22.462 ± 0.024 | 30.784 ± 0.129 | 31.663 ± 2.031 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 8 | `768x384` | - | 9.949 ± 0.033 | 9.952 ± 0.015 | - | 19.553 ± 0.059 | 30.374 ± 1.327 | 30.206 ± 1.303 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 6.220 ± 0.027 | - | 6.198 ± 0.261 | - | 10.346 ± 0.126 | 42.950 ± 2.112 | 8.574 ± 0.178 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 8 | `4096x4096,rhs=64` | 5.527 ± 0.113 | - | 5.552 ± 0.102 | - | 8.464 ± 0.020 | 42.144 ± 8.028 | 8.189 ± 0.386 | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 1 | 0.036 ± 0.001 | 0.065 ± 0.006 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.248 ± 0.002 | 0.251 ± 0.003 | 0.249 ± 0.003 | 1 | 0.488 ± 0.003 | 0.173 ± 0.108 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.000 | 1 | 0.022 ± 0.000 | 0.060 ± 0.007 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `4096x256` | 0.128 ± 0.001 | 0.130 ± 0.002 | 0.129 ± 0.001 | 1 | 0.264 ± 0.005 | 0.248 ± 0.135 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | 1 | 0.031 ± 0.009 | 0.054 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.117 ± 0.001 | 0.121 ± 0.001 | 0.120 ± 0.001 | 1 | 0.215 ± 0.009 | 0.508 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 1 | 0.030 ± 0.013 | 0.042 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `4096x256` | 0.062 ± 0.002 | 0.064 ± 0.001 | 0.063 ± 0.003 | 1 | 0.132 ± 0.013 | 0.297 ± 0.033 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.029 ± 0.000 | 0.030 ± 0.000 | 0.030 ± 0.000 | 1 | 0.039 ± 0.001 | 0.058 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.415 ± 0.001 | 0.420 ± 0.002 | 0.417 ± 0.003 | 1 | 0.556 ± 0.005 | 0.393 ± 0.056 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 1 | 0.024 ± 0.001 | 0.060 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `4096x256` | 0.209 ± 0.001 | 0.213 ± 0.001 | 0.212 ± 0.002 | 1 | 0.303 ± 0.011 | 0.355 ± 0.013 | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `1024x64` | 0.050 ± 0.000 (superseded) | 0.063 ± 0.001 (superseded) | unsupported | - | 0.037 ± 0.001 (superseded) | 0.084 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `4096x256` | 0.213 ± 0.006 (superseded) | 0.230 ± 0.005 (superseded) | unsupported | - | 0.224 ± 0.004 (superseded) | 0.404 ± 0.016 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `1024x64` | 0.051 ± 0.001 (superseded) | 0.063 ± 0.000 (superseded) | unsupported | - | 0.023 ± 0.001 (superseded) | 0.083 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `4096x256` | 0.199 ± 0.005 (superseded) | 0.212 ± 0.004 (superseded) | unsupported | - | 0.192 ± 0.010 (superseded) | 0.550 ± 0.141 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.019 ± 0.000 | 1 | 0.036 ± 0.001 | 0.083 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.101 ± 0.001 | 0.106 ± 0.001 | 0.100 ± 0.002 | 1 | 0.348 ± 0.009 | 0.395 ± 0.014 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.019 ± 0.000 | 1 | 0.024 ± 0.001 | 0.081 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.063 ± 0.002 | 0.060 ± 0.002 | 0.059 ± 0.002 | 1 | 0.122 ± 0.002 | 0.423 ± 0.037 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.021 ± 0.000 | 0.018 ± 0.000 | 1 | 0.080 ± 0.001 | 0.067 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.151 ± 0.003 | 0.147 ± 0.001 | 0.172 ± 0.031 | 1 | 1.006 ± 0.020 | 0.348 ± 0.011 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.022 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 1 | 0.069 ± 0.001 | 0.065 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.113 ± 0.002 | 0.112 ± 0.002 | 0.114 ± 0.001 | 1 | 0.819 ± 0.033 | 0.361 ± 0.045 | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `1024x64` | 0.060 ± 0.002 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.021 ± 0.000 (superseded) | 0.151 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.005 (superseded) | 0.278 ± 0.001 (superseded) | unsupported | - | 0.139 ± 0.003 (superseded) | 0.675 ± 0.019 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `1024x64` | 0.060 ± 0.001 (superseded) | 0.069 ± 0.001 (superseded) | unsupported | - | 0.018 ± 0.001 (superseded) | 0.147 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `4096x256` | 0.238 ± 0.008 (superseded) | 0.242 ± 0.010 (superseded) | unsupported | - | 0.155 ± 0.021 (superseded) | 0.855 ± 0.037 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.031 ± 0.000 | 0.032 ± 0.000 | 0.033 ± 0.000 | 1 | 0.021 ± 0.000 | 0.148 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.149 ± 0.001 | 0.153 ± 0.001 | 0.151 ± 0.001 | 1 | 0.256 ± 0.008 | 0.675 ± 0.011 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.001 | 0.049 ± 0.000 | 1 | 0.018 ± 0.001 | 0.147 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.107 ± 0.001 | 0.110 ± 0.001 | 0.109 ± 0.003 | 1 | 0.072 ± 0.002 | 0.678 ± 0.020 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.026 ± 0.000 | 0.029 ± 0.000 | 1 | 0.046 ± 0.001 | 0.085 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.232 ± 0.002 | 0.229 ± 0.003 | 0.231 ± 0.002 | 1 | 0.342 ± 0.005 | 0.460 ± 0.031 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.030 ± 0.001 | 0.030 ± 0.000 | 0.032 ± 0.000 | 1 | 0.043 ± 0.000 | 0.082 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.150 ± 0.002 | 0.149 ± 0.002 | 0.148 ± 0.002 | 1 | 0.105 ± 0.002 | 0.460 ± 0.015 | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.086 ± 0.001 (superseded) | unsupported | - | unsupported | 0.166 ± 0.004 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `4096x256` | 0.353 ± 0.005 (superseded) | 0.371 ± 0.012 (superseded) | unsupported | - | unsupported | 0.849 ± 0.033 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.087 ± 0.001 (superseded) | unsupported | - | unsupported | 0.168 ± 0.062 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `4096x256` | 0.329 ± 0.010 (superseded) | 0.340 ± 0.011 (superseded) | unsupported | - | unsupported | 0.888 ± 0.228 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.036 ± 0.001 | 0.037 ± 0.000 | 1 | unsupported | 0.166 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.177 ± 0.001 | 0.180 ± 0.001 | 0.180 ± 0.001 | 1 | unsupported | 0.856 ± 0.037 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.047 ± 0.001 | 0.048 ± 0.001 | 0.049 ± 0.000 | 1 | unsupported | 0.166 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.120 ± 0.002 | 0.121 ± 0.003 | 0.122 ± 0.003 | 1 | unsupported | 0.876 ± 0.072 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.025 ± 0.000 | 0.024 ± 0.000 | 0.027 ± 0.000 | 1 | unsupported | 0.100 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.212 ± 0.004 | 0.212 ± 0.002 | 0.216 ± 0.002 | 1 | unsupported | 0.622 ± 0.022 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.032 ± 0.000 | 1 | unsupported | 0.104 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.145 ± 0.002 | 0.147 ± 0.002 | 0.148 ± 0.003 | 1 | unsupported | 0.608 ± 0.028 | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.001 (superseded) | unsupported | - | 0.007 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `4096x256` | 0.033 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.019 ± 0.000 (superseded) | 0.076 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.000 (superseded) | unsupported | - | 0.006 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `4096x256` | 0.023 ± 0.001 (superseded) | 0.026 ± 0.000 (superseded) | unsupported | - | 0.012 ± 0.000 (superseded) | 0.078 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.007 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.023 ± 0.001 | 0.027 ± 0.001 | 0.025 ± 0.000 | 3 | 0.019 ± 0.001 | 0.077 ± 0.006 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 3 | 0.012 ± 0.000 | 0.079 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.007 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.034 ± 0.000 | 0.030 ± 0.001 | 0.034 ± 0.000 | 3 | 0.072 ± 0.001 | 0.054 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.006 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.024 ± 0.001 | 0.027 ± 0.000 | 0.027 ± 0.000 | 3 | 0.059 ± 0.000 | 0.053 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.072 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `4096x256` | 0.111 ± 0.003 (superseded) | 0.121 ± 0.003 (superseded) | unsupported | - | 0.105 ± 0.001 (superseded) | 0.384 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `1024x64` | 0.026 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.075 ± 0.006 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `4096x256` | 0.103 ± 0.003 (superseded) | 0.110 ± 0.002 (superseded) | unsupported | - | 0.146 ± 0.010 (superseded) | 0.494 ± 0.048 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.001 | 0.013 ± 0.000 | 1 | 0.040 ± 0.001 | 0.073 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.061 ± 0.003 | 0.062 ± 0.003 | 0.061 ± 0.001 | 1 | 0.226 ± 0.008 | 0.384 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.000 | 1 | 0.041 ± 0.002 | 0.071 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.039 ± 0.001 | 0.037 ± 0.002 | 0.038 ± 0.003 | 1 | 0.059 ± 0.002 | 0.397 ± 0.026 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.019 ± 0.001 | 0.013 ± 0.002 | 0.019 ± 0.002 | 1 | 0.089 ± 0.000 | 0.064 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.104 ± 0.002 | 0.102 ± 0.001 | 0.095 ± 0.001 | 1 | 1.201 ± 0.006 | 0.351 ± 0.018 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.018 ± 0.001 | 0.012 ± 0.001 | 0.019 ± 0.002 | 1 | 0.090 ± 0.001 | 0.066 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.083 ± 0.004 | 0.109 ± 0.016 | 0.090 ± 0.010 | 1 | 0.844 ± 0.003 | 0.375 ± 0.019 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.027 ± 0.001 | 0.074 ± 0.005 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.083 ± 0.001 | 0.087 ± 0.002 | 0.086 ± 0.001 | 1 | 0.205 ± 0.006 | 0.289 ± 0.014 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `1024x64` | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 1 | 0.027 ± 0.001 | 0.053 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `4096x256` | 0.045 ± 0.002 | 0.047 ± 0.002 | 0.046 ± 0.002 | 1 | 0.121 ± 0.007 | 0.292 ± 0.016 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 1 | 0.027 ± 0.001 | 0.056 ± 0.026 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.087 ± 0.001 | 0.091 ± 0.001 | 0.090 ± 0.001 | 1 | 0.209 ± 0.006 | 0.300 ± 0.010 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.028 ± 0.001 | 0.057 ± 0.025 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `4096x256` | 0.047 ± 0.002 | 0.049 ± 0.001 | 0.048 ± 0.002 | 1 | 0.128 ± 0.008 | 0.310 ± 0.010 | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.025 ± 0.001 (superseded) | 0.145 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.003 (superseded) | 0.276 ± 0.004 (superseded) | unsupported | - | 0.171 ± 0.003 (superseded) | 0.666 ± 0.025 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.071 ± 0.000 (superseded) | unsupported | - | 0.017 ± 0.000 (superseded) | 0.144 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `4096x256` | 0.239 ± 0.015 (superseded) | 0.247 ± 0.011 (superseded) | unsupported | - | 0.089 ± 0.002 (superseded) | 0.860 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.029 ± 0.000 | 0.030 ± 0.000 | 0.030 ± 0.000 | 1 | 0.024 ± 0.001 | 0.143 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.131 ± 0.003 | 0.133 ± 0.001 | 0.133 ± 0.002 | 1 | 0.169 ± 0.004 | 0.676 ± 0.012 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.046 ± 0.001 | 0.046 ± 0.000 | 0.046 ± 0.000 | 1 | 0.017 ± 0.001 | 0.145 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.095 ± 0.003 | 0.096 ± 0.004 | 0.098 ± 0.004 | 1 | 0.087 ± 0.002 | 0.704 ± 0.026 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.023 ± 0.000 | 0.022 ± 0.000 | 0.023 ± 0.000 | 1 | 0.055 ± 0.000 | 0.081 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.184 ± 0.004 | 0.187 ± 0.002 | 0.188 ± 0.004 | 1 | 0.842 ± 0.004 | 0.431 ± 0.016 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.020 ± 0.000 | 1 | 0.071 ± 0.001 | 0.079 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.120 ± 0.003 | 0.123 ± 0.002 | 0.123 ± 0.002 | 1 | 0.480 ± 0.002 | 0.435 ± 0.020 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.000 | 1 | 0.065 ± 0.001 | 0.126 ± 0.007 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.367 ± 0.003 | 0.370 ± 0.003 | 0.367 ± 0.004 | 1 | 0.504 ± 0.005 | 0.905 ± 0.016 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `1024x64` | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.000 | 1 | 0.065 ± 0.001 | 0.125 ± 0.027 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `4096x256` | 0.186 ± 0.001 | 0.188 ± 0.001 | 0.186 ± 0.002 | 1 | 0.274 ± 0.006 | 0.941 ± 0.038 | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `1024x64` | 0.240 ± 0.003 (superseded) | 0.565 ± 0.010 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.041 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `4096x256` | 3.178 ± 0.027 (superseded) | 8.718 ± 0.122 (superseded) | unsupported | - | 1.089 ± 0.017 (superseded) | 0.311 ± 0.021 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `1024x64` | 0.244 ± 0.003 (superseded) | 0.561 ± 0.003 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.055 ± 0.007 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `4096x256` | 2.475 ± 0.017 (superseded) | 8.023 ± 0.031 (superseded) | unsupported | - | 0.637 ± 0.016 (superseded) | 0.320 ± 0.036 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.256 ± 0.002 | 0.273 ± 0.001 | 0.274 ± 0.002 | 43 | 0.122 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 3.508 ± 0.020 | 3.643 ± 0.302 | 3.594 ± 0.067 | 49 | 1.214 ± 0.018 | 0.310 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.246 ± 0.003 | 0.263 ± 0.005 | 0.265 ± 0.003 | 43 | 0.117 ± 0.002 | 0.043 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 2.382 ± 0.018 | 2.572 ± 0.168 | 2.479 ± 0.026 | 49 | 0.634 ± 0.022 | 0.310 ± 0.025 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.244 ± 0.002 | 0.265 ± 0.002 | 0.266 ± 0.006 | 43 | 0.180 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 3.285 ± 0.019 | 3.602 ± 0.254 | 3.560 ± 0.059 | 49 | 1.382 ± 0.004 | 0.532 ± 0.014 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.246 ± 0.001 | 0.269 ± 0.001 | 0.266 ± 0.003 | 43 | 0.182 ± 0.001 | 0.056 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 2.524 ± 0.019 | 2.694 ± 0.119 | 2.634 ± 0.021 | 49 | 0.890 ± 0.006 | 0.533 ± 0.012 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 13.393 ± 0.036 | - | unsupported | - | 13.220 ± 0.020 | - | 21.978 ± 0.026 | 21.715 ± 0.103 |
| cpu/output_reuse | `add_into` | - | f64 | 8 | `33554432` | 13.478 ± 0.017 | - | unsupported | - | 13.164 ± 0.028 | - | 21.979 ± 0.038 | 13.319 ± 3.386 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 9.211 ± 0.036 | - | unsupported | - | 8.823 ± 0.020 | - | 14.273 ± 0.152 | 8.841 ± 0.051 |
| cpu/output_reuse | `conj_into` | - | c64 | 8 | `16777216` | 9.279 ± 0.006 | - | unsupported | - | 8.929 ± 0.096 | - | 14.328 ± 0.022 | 8.616 ± 0.020 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 8.881 ± 0.031 | - | unsupported | - | 8.823 ± 0.094 | - | 10.659 ± 0.063 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 8 | `33554432` | 9.043 ± 0.065 | - | unsupported | - | 8.913 ± 0.030 | - | 10.705 ± 0.025 | - |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 13.295 ± 0.020 | - | unsupported | - | 13.172 ± 0.024 | - | 22.008 ± 0.023 | 22.456 ± 0.069 |
| cpu/output_reuse | `div_into` | - | f64 | 8 | `33554432` | 13.304 ± 0.015 | - | unsupported | - | 13.094 ± 0.007 | - | 22.016 ± 0.027 | 15.390 ± 1.130 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 6.234 ± 0.010 | - | unsupported | - | 19.157 ± 0.048 | - | 7.239 ± 0.010 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 8 | `1024x1024` | 3.160 ± 0.007 | - | unsupported | - | 11.744 ± 0.039 | - | 4.067 ± 0.226 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 6.257 ± 0.008 | - | unsupported | - | 19.074 ± 0.018 | - | 7.200 ± 0.014 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 8 | `1024x1024` | 3.178 ± 0.009 | - | unsupported | - | 11.686 ± 0.035 | - | 3.662 ± 0.013 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 13.321 ± 0.015 | - | unsupported | - | 13.178 ± 0.014 | - | 21.865 ± 0.022 | 22.224 ± 0.044 |
| cpu/output_reuse | `mul_into` | - | f64 | 8 | `33554432` | 13.444 ± 0.037 | - | unsupported | - | 13.118 ± 0.007 | - | 21.972 ± 0.025 | 15.380 ± 0.225 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 8.939 ± 0.120 | - | unsupported | - | 8.863 ± 0.115 | - | 14.301 ± 0.208 | 16.729 ± 0.054 |
| cpu/output_reuse | `neg_into` | - | f64 | 8 | `33554432` | 9.001 ± 0.027 | - | unsupported | - | 8.889 ± 0.030 | - | 14.372 ± 0.158 | 10.290 ± 0.031 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.264 ± 0.001 | unsupported | unsupported | - | 0.309 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.237 ± 0.002 | unsupported | unsupported | - | 3.535 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `256x256,rhs=16` | 0.250 ± 0.001 | unsupported | unsupported | - | 0.299 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `768x768,rhs=16` | 1.771 ± 0.002 | unsupported | unsupported | - | 2.062 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 13.321 ± 0.027 | - | unsupported | - | 13.224 ± 0.018 | - | 21.974 ± 0.027 | 22.210 ± 0.043 |
| cpu/output_reuse | `sub_into` | - | f64 | 8 | `33554432` | 13.443 ± 0.024 | - | unsupported | - | 13.136 ± 0.007 | - | 21.859 ± 0.017 | 15.411 ± 0.524 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 19.142 ± 0.118 | - | 0.001 ± 0.000 | - | 13.972 ± 0.095 | 14.911 ± 0.252 | 61.590 ± 0.153 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 8 | `8192x1 -> 8192x4096` | 10.010 ± 0.076 | - | 0.001 ± 0.000 | - | 7.893 ± 0.064 | 14.105 ± 0.186 | 61.666 ± 0.106 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 10.668 ± 0.292 | - | 10.242 ± 0.242 | - | 10.353 ± 0.136 | 12.154 ± 0.312 | 34.010 ± 0.250 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 8 | `33554432` | 8.208 ± 0.065 | - | 8.085 ± 0.074 | - | 8.096 ± 0.060 | 11.560 ± 0.082 | 33.350 ± 0.312 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 28.253 ± 0.353 | - | 28.320 ± 0.597 | - | 27.648 ± 0.106 | 29.570 ± 0.176 | 121.042 ± 0.326 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 8 | `8192 -> 8192x8192` | 15.155 ± 0.092 | - | 15.192 ± 0.117 | - | 15.277 ± 0.396 | 28.014 ± 0.216 | 121.107 ± 0.203 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 8.263 ± 0.079 | - | 8.137 ± 0.130 | - | 11.464 ± 0.336 | 10.703 ± 0.268 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 8 | `8388608x2x2 -> 8388608x2` | 5.729 ± 0.126 | - | 5.737 ± 0.145 | - | 8.474 ± 0.176 | 10.286 ± 0.384 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 17.032 ± 0.504 | - | 0.001 ± 0.000 | - | 16.391 ± 0.109 | 21.458 ± 0.330 | 75.961 ± 0.199 | - |
| cpu/structural_shape | `reshape` | - | f64 | 8 | `33554432 -> 8192x4096` | 11.433 ± 0.073 | - | 0.001 ± 0.000 | - | 11.391 ± 0.186 | 13.284 ± 0.402 | 76.127 ± 0.244 | - |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 16.772 ± 0.299 | - | 0.001 ± 0.000 | - | 41.150 ± 0.166 | 19.002 ± 1.753 | 266.267 ± 0.278 | 34.281 ± 0.783 |
| cpu/structural_shape | `transpose` | - | f64 | 8 | `4096x4096` | 9.169 ± 0.089 | - | 0.001 ± 0.000 | - | 39.966 ± 0.115 | 18.173 ± 1.271 | 229.372 ± 0.573 | 21.985 ± 1.144 |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 8.516 ± 0.136 | - | 8.608 ± 0.070 | - | 11.159 ± 0.194 | 10.007 ± 0.132 | 40.562 ± 0.503 | - |
| cpu/structural_shape | `tril` | - | f64 | 8 | `4096x4096` | 4.748 ± 0.105 | - | 4.896 ± 0.067 | - | 6.002 ± 0.139 | 9.664 ± 0.176 | 40.484 ± 0.681 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 8.565 ± 0.121 | - | 8.424 ± 0.239 | - | 9.766 ± 0.140 | 10.109 ± 0.289 | 41.019 ± 0.739 | - |
| cpu/structural_shape | `triu` | - | f64 | 8 | `4096x4096` | 4.708 ± 0.309 | - | 4.826 ± 0.149 | - | 4.907 ± 0.067 | 9.471 ± 0.133 | 40.581 ± 0.260 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 8 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 8 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 8 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 8 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `cpu/elementwise_reduction/masked_log_softmax_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_log_softmax_contiguous_axis`, `masked_log_softmax_strided_axis`.
- `cpu/elementwise_reduction/reduce_max_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis`, `reduce_max_strided_axis`.
- `cpu/elementwise_reduction/reduce_max_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis`, `reduce_max_strided_axis`.
- `cpu/elementwise_reduction/reduce_min_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis`, `reduce_min_strided_axis`.
- `cpu/elementwise_reduction/reduce_min_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis`, `reduce_min_strided_axis`.
- `cpu/elementwise_reduction/reduce_prod_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis`, `reduce_prod_strided_axis`.
- `cpu/elementwise_reduction/reduce_prod_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis`, `reduce_prod_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis`, `reduce_sum_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis`, `reduce_sum_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_squares_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_squares_contiguous_axis`, `reduce_sum_squares_strided_axis`.
- `cpu/neural_public_api/layer_norm` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `layer_norm_contiguous_axis`, `layer_norm_strided_axis`.
- `cpu/neural_public_api/log_softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `log_softmax_contiguous_axis`, `log_softmax_strided_axis`.
- `cpu/neural_public_api/masked_softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_softmax_contiguous_axis`, `masked_softmax_strided_axis`.
- `cpu/neural_public_api/reduce_mean` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_mean_contiguous_axis`, `reduce_mean_strided_axis`.
- `cpu/neural_public_api/rms_norm` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `rms_norm_contiguous_axis`, `rms_norm_strided_axis`.
- `cpu/neural_public_api/softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `softmax_contiguous_axis`, `softmax_strided_axis`.
- `cpu/neural_public_api/take_along_axis` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `take_along_axis_contiguous_axis`, `take_along_axis_strided_axis`.

## Trace launch counts

Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.

| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.404685 | 150292.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.644280 | 40267.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.656310 | 41019.38 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 3.477611 | 217350.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.578791 | 36174.44 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.605631 | 37851.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.087184 | 130449.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.648610 | 40538.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.616261 | 38516.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 3.213549 | 200846.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.577882 | 36117.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.555943 | 34746.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 2.528861 | 158053.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 3.031385 | 189461.56 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 1.375487 | 85967.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 1.357397 | 84837.31 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.135878 | 383492.38 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.335312 | 395957.00 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 3.846849 | 240428.06 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 3.915657 | 244728.56 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 11.174830 | 698426.88 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.204707 | 325294.19 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.491243 | 155702.69 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.563420 | 160213.75 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 73.284033 | 4580252.06 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 49.356705 | 3084794.06 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 26.191740 | 1636983.75 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 26.354756 | 1647172.25 |
| householder_qr | f64 | `256x128` | 8 | JAX Python (XLA CPU) (ms) | 16 | 17.953387 | 1122086.69 |
| householder_qr | f64 | `256x128` | 8 | PyTorch Python (ms) | 16 | 3.991845 | 249490.31 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 2.426584 | 151661.50 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 2.488922 | 155557.62 |
| householder_qr | f64 | `768x384` | 8 | JAX Python (XLA CPU) (ms) | 16 | 98.789645 | 6174352.81 |
| householder_qr | f64 | `768x384` | 8 | PyTorch Python (ms) | 16 | 28.382251 | 1773890.69 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 22.533493 | 1408343.31 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 22.835745 | 1427234.06 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.597862 | 474866.38 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.599952 | 474997.00 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 73.658294 | 4603643.38 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 73.054144 | 4565884.00 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 7.577183 | 473573.94 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 7.656450 | 478528.12 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 54.897829 | 3431114.31 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 55.297746 | 3456109.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.550684 | 471917.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.553054 | 472065.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 72.055155 | 4503447.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 71.939318 | 4496207.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 7.559953 | 472497.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 7.583552 | 473972.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 54.630787 | 3414424.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 55.339705 | 3458731.56 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.162279 | 65035.61 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.297708 | 35901.69 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.320749 | 20636.70 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.330738 | 20792.78 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.382647 | 21603.86 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.381237 | 172654.62 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.907398 | 488424.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.980238 | 247529.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.010437 | 251304.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.990808 | 248851.00 |
| erf | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.811771 | 59558.92 |
| erf | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.431015 | 22359.61 |
| erf | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.881103 | 13767.23 |
| erf | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.893082 | 13954.41 |
| erf | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.938781 | 14668.45 |
| erf | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 1.987818 | 248477.25 |
| erf | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.108054 | 263506.75 |
| erf | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.026268 | 128283.50 |
| erf | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.039098 | 129887.25 |
| erf | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.033108 | 129138.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.439722 | 53745.66 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.969468 | 30772.94 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.697368 | 10896.38 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.705098 | 11017.16 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.756876 | 11826.19 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.063273 | 507909.12 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.716386 | 214548.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.935401 | 116925.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.970330 | 121291.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.958230 | 119778.75 |
| gelu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.683195 | 41924.92 |
| gelu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.948809 | 30450.14 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.483035 | 7547.42 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.493365 | 7708.83 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.543973 | 8499.58 |
| gelu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.375655 | 296956.88 |
| gelu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.058837 | 132354.62 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.497984 | 62248.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.510744 | 63843.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.503304 | 62913.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.701074 | 57829.28 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.507782 | 39184.09 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.886231 | 29472.36 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.895591 | 29618.61 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.945469 | 30397.95 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.140092 | 392511.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.447201 | 555900.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.319606 | 414950.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.362045 | 420255.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.332346 | 416543.25 |
| gelu_tanh | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.842139 | 60033.42 |
| gelu_tanh | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.553921 | 24280.02 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.072276 | 16754.31 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.081936 | 16905.25 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.137824 | 17778.50 |
| gelu_tanh | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.837661 | 354707.62 |
| gelu_tanh | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.421104 | 302638.00 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.674318 | 209289.75 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.702297 | 212787.12 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.692197 | 211524.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.315693 | 83057.70 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.277479 | 35585.61 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.195082 | 18673.16 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.202603 | 18790.67 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.218621 | 19040.95 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.159261 | 394907.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.784942 | 348117.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.807565 | 100945.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.850504 | 106313.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.803225 | 100403.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.211476 | 81429.31 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.517013 | 23703.33 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.197283 | 18707.55 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.202102 | 18782.84 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.231591 | 19243.61 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.387823 | 423477.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.975149 | 121893.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.502744 | 62843.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.482775 | 60346.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.473185 | 59148.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.281975 | 66905.86 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.135940 | 80249.06 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.390247 | 21722.61 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.368507 | 21382.92 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.142034 | 17844.28 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.785543 | 348192.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.049137 | 1006142.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.207872 | 150984.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.174384 | 146798.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.379617 | 172452.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.165559 | 65086.86 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.425231 | 69144.23 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.378806 | 21543.84 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.368337 | 21380.27 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.401936 | 21905.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.885260 | 360657.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.549725 | 818715.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.900542 | 112567.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.897092 | 112136.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.908201 | 113525.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.457284 | 147770.06 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.346918 | 21045.59 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.012986 | 31452.91 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.031846 | 31747.59 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.086564 | 32602.56 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.397091 | 674636.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.050465 | 256308.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.189263 | 148657.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.222181 | 152772.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.210362 | 151295.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.424874 | 147263.66 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.162264 | 18160.38 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.016156 | 47127.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 3.059704 | 47807.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.106352 | 48536.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.422650 | 677831.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.572712 | 71589.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.855073 | 106884.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.876442 | 109555.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.873433 | 109179.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.414170 | 84596.41 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.945498 | 46023.41 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.794913 | 28045.52 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.684097 | 26314.02 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.843393 | 28803.02 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.677865 | 459733.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.735274 | 341909.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.855941 | 231992.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.830603 | 228825.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.849792 | 231224.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.255714 | 82120.53 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 2.767013 | 43234.58 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.937539 | 30274.05 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.891170 | 29549.53 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 2.073445 | 32397.58 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.683344 | 460418.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.837034 | 104629.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.199823 | 149977.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.190953 | 148869.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.180723 | 147590.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.640587 | 166259.17 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.275759 | 35558.73 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.287858 | 35747.78 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.367236 | 36988.06 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.844815 | 855601.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.419886 | 177485.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.438605 | 179825.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.441055 | 180131.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 10.596697 | 165573.39 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.030605 | 47353.20 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 3.077993 | 48093.64 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.145921 | 49155.02 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.007259 | 875907.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.956340 | 119542.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.966800 | 120850.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.974320 | 121790.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.430118 | 100470.59 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.605989 | 25093.58 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.517672 | 23713.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.714246 | 26785.09 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.975604 | 621950.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.694637 | 211829.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.699117 | 212389.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.725666 | 215708.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 6.626742 | 103542.84 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.876551 | 29321.11 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.602700 | 25042.19 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 2.072045 | 32375.70 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.866667 | 608333.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.158554 | 144819.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.174813 | 146851.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.182203 | 147775.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.411956 | 22061.81 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.417836 | 6528.69 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.616340 | 9630.31 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.654909 | 10232.95 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.733127 | 11455.11 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.616611 | 77076.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.153165 | 19145.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.187994 | 23499.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.219024 | 27378.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.200473 | 25059.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.430405 | 22350.08 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.392128 | 6127.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.628590 | 9821.72 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.659359 | 10302.48 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.724737 | 11324.02 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.630860 | 78857.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.092997 | 11624.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.138765 | 17345.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.138856 | 17357.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.147786 | 18473.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.001898 | 15654.66 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.473096 | 7392.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.619221 | 9675.33 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.642490 | 10038.91 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.704348 | 11005.44 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.432756 | 54094.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.573042 | 71630.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.273691 | 34211.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.240522 | 30065.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.273782 | 34222.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.005639 | 15713.11 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.402438 | 6288.09 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.619310 | 9676.72 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.653560 | 10211.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.724007 | 11312.61 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.422257 | 52782.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.471505 | 58938.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.191054 | 23881.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.213383 | 26672.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.213643 | 26705.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.667634 | 72931.78 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.559830 | 39997.34 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.764246 | 11941.34 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.769175 | 12018.36 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.812654 | 12697.72 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.074404 | 384300.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.810233 | 226279.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.488295 | 61036.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.499295 | 62411.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.491395 | 61424.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.546367 | 71036.98 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 2.653447 | 41460.11 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.779366 | 12177.59 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.785265 | 12269.77 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.823914 | 12873.66 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.176230 | 397028.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.468906 | 58613.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.313800 | 39225.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.299010 | 37376.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.302291 | 37786.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.104562 | 64133.78 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.724161 | 89440.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.201303 | 18770.36 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.832854 | 13013.34 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.188533 | 18570.83 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.804732 | 350591.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.608649 | 1201081.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.834094 | 104261.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.817995 | 102249.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.760577 | 95072.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.196488 | 65570.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 5.728150 | 89502.34 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.155104 | 18048.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.783525 | 12242.58 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.245741 | 19464.70 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.996706 | 374588.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.750739 | 843842.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.665109 | 83138.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.871093 | 108886.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.718498 | 89812.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.725262 | 73832.22 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.724926 | 26951.97 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.559642 | 8744.41 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.570392 | 8912.38 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.625771 | 9777.67 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.314778 | 289347.25 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.642319 | 205289.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.665299 | 83162.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.695998 | 86999.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.689788 | 86223.50 |
| sigmoid | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.409313 | 53270.52 |
| sigmoid | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.758165 | 27471.33 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.410438 | 6413.09 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.423506 | 6617.28 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.472265 | 7379.14 |
| sigmoid | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.334326 | 291790.75 |
| sigmoid | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.971400 | 121425.00 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.359939 | 44992.38 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.375318 | 46914.75 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.368168 | 46021.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.573468 | 55835.44 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.754545 | 27414.77 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.575402 | 8990.66 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.618450 | 9663.28 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.635990 | 9937.34 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.396325 | 299540.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.674768 | 209346.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.697388 | 87173.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.728907 | 91113.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.721088 | 90136.00 |
| silu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.649165 | 57018.20 |
| silu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.810843 | 28294.42 |
| silu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.419077 | 6548.08 |
| silu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.463915 | 7248.67 |
| silu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.500714 | 7823.66 |
| silu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.476462 | 309557.75 |
| silu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.027748 | 128468.50 |
| silu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.375798 | 46974.75 |
| silu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.388118 | 48514.75 |
| silu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.384658 | 48082.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.141824 | 142841.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.515372 | 23677.69 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.879411 | 29365.80 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.895381 | 29615.33 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.943759 | 30371.23 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.409901 | 676237.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.352087 | 169010.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.044387 | 130548.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.063517 | 132939.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.067797 | 133474.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.269499 | 144835.92 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.102496 | 17226.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 2.946118 | 46033.09 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 2.946338 | 46036.53 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 2.913239 | 45519.36 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.630873 | 703859.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.696589 | 87073.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.761676 | 95209.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.771466 | 96433.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.780136 | 97517.00 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.199147 | 81236.67 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.492741 | 54574.08 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.443314 | 22551.78 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.425425 | 22272.27 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.491764 | 23308.81 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.446932 | 430866.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.739188 | 842398.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.472984 | 184123.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.493513 | 186689.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.502743 | 187842.88 |
| softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.042511 | 78789.23 |
| softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.536948 | 70889.81 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.272070 | 19876.09 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.261530 | 19711.41 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.305619 | 20400.30 |
| softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.477841 | 434730.12 |
| softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 3.840620 | 480077.50 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.962560 | 120320.00 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.985190 | 123148.75 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.983809 | 122976.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.086117 | 126345.58 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.167950 | 65124.22 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.696037 | 26500.58 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.701796 | 26590.56 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.747565 | 27305.70 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.243093 | 905386.62 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.034684 | 504335.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.938118 | 367264.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.959057 | 369882.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.939428 | 367428.50 |
| softplus | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 8.027568 | 125430.75 |
| softplus | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.178020 | 65281.56 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.979279 | 15301.23 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.984259 | 15379.05 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.037278 | 16207.47 |
| softplus | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.527194 | 940899.25 |
| softplus | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.195291 | 274411.38 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.484304 | 185538.00 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.501043 | 187630.38 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.491724 | 186465.50 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.639857 | 41247.77 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.808685 | 122010.70 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 16.359148 | 255611.69 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.497983 | 273405.98 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 17.518452 | 273725.81 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.481543 | 310192.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.709486 | 1213685.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 28.060832 | 3507604.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 29.144198 | 3643024.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 28.752480 | 3594060.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.759354 | 43114.91 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 7.504115 | 117251.80 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.726237 | 245722.45 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.837442 | 263085.03 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 16.978268 | 265285.44 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.483061 | 310382.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 5.069511 | 633688.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 19.056003 | 2382000.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 20.573895 | 2571736.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 19.835738 | 2479467.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.324906 | 51951.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.541469 | 180335.45 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.610722 | 243917.53 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.982439 | 265350.61 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 17.032397 | 266131.20 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.254247 | 531780.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.052344 | 1381543.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.281198 | 3285149.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 28.814489 | 3601811.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 28.482759 | 3560344.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.571027 | 55797.30 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 11.633596 | 181774.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.740577 | 245946.52 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 17.193131 | 268642.67 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 17.015057 | 265860.27 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.262705 | 532838.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 7.123187 | 890398.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 20.191898 | 2523987.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 21.550755 | 2693844.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 21.070850 | 2633856.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.939495 | 308718.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.217888 | 263618.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.554310 | 3534644.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 35.798129 | 2237383.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | PyTorch Python (ms) | 16 | 4.781330 | 298833.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 4.002834 | 250177.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | PyTorch Python (ms) | 16 | 32.998846 | 2062427.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 28.337251 | 1771078.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.019650 | 1228.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001780 | 111.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.019909 | 1244.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.001890 | 118.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018339 | 1146.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007920 | 495.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.018450 | 1153.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.007339 | 458.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.018749 | 1171.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006300 | 393.75 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | PyTorch Python (ms) | 16 | 0.018559 | 1159.94 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | tenferro-rs direct API (ms) | 16 | 0.006010 | 375.62 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017460 | 1091.25 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003390 | 211.88 |
| transpose_view | f64 | `4096x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 8 | PyTorch Python (ms) | 16 | 0.017630 | 1101.88 |
| transpose_view | f64 | `4096x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.003300 | 206.25 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.2x faster than the slowest successful cell (`julia-base`, 55.456 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 17.6x faster than the slowest successful cell (`julia-base`, 55.456 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`julia-base`, 55.580 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 30.4x faster than the slowest successful cell (`julia-base`, 55.580 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`julia-base`, 52.270 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`julia-base`, 52.270 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.7x faster than the slowest successful cell (`julia-base`, 52.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 28.9x faster than the slowest successful cell (`julia-base`, 52.213 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.7x faster than the slowest successful cell (`julia-base`, 40.616 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 21.6x faster than the slowest successful cell (`julia-base`, 40.616 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 22.3x faster than the slowest successful cell (`julia-base`, 40.318 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 21.3x faster than the slowest successful cell (`julia-base`, 40.318 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 24.797 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`julia-base`, 24.797 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 12.5x faster than the slowest successful cell (`julia-base`, 24.724 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 21.5x faster than the slowest successful cell (`julia-base`, 24.724 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`julia-base`, 24.724 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 50.644 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`julia-base`, 50.644 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.1x faster than the slowest successful cell (`julia-base`, 50.904 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.9x faster than the slowest successful cell (`julia-base`, 50.904 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 18.8x faster than the slowest successful cell (`julia-base`, 29.678 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`julia-base`, 29.678 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 14.7x faster than the slowest successful cell (`julia-base`, 29.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 35.3x faster than the slowest successful cell (`julia-base`, 29.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 35.7x faster than the slowest successful cell (`julia-base`, 29.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 125.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 125.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 125.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 30.2x faster than the slowest successful cell (`julia-base`, 125.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `strided-jl` is 11.0x faster than the slowest successful cell (`julia-base`, 125.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 20.0x faster than the slowest successful cell (`julia-base`, 125.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`julia-base`, 125.107 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 11.5x faster than the slowest successful cell (`jax-cpu`, 1.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 11.3x faster than the slowest successful cell (`jax-cpu`, 1.196 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 47.840 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 47.840 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 183.336 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 183.336 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`julia-base`, 183.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`julia-base`, 183.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`julia-base`, 183.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 22.3x faster than the slowest successful cell (`julia-base`, 50.548 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 22.2x faster than the slowest successful cell (`julia-base`, 50.548 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 27.7x faster than the slowest successful cell (`julia-base`, 50.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.7x faster than the slowest successful cell (`julia-base`, 50.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`julia-base`, 139.012 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`julia-base`, 139.012 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 54.998 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 54.998 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `jax-cpu` is 10.0x faster than the slowest successful cell (`julia-base`, 55.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 55.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`julia-base`, 55.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.0x faster than the slowest successful cell (`julia-base`, 3.393 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.0x faster than the slowest successful cell (`julia-base`, 3.393 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 20.4x faster than the slowest successful cell (`julia-base`, 3.393 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `pytorch-cpu` is 43.9x faster than the slowest successful cell (`julia-base`, 3.515 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-direct` is 37.2x faster than the slowest successful cell (`julia-base`, 3.515 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-trace` is 34.5x faster than the slowest successful cell (`julia-base`, 3.515 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `jax-cpu` is 24.1x faster than the slowest successful cell (`julia-base`, 3.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `pytorch-cpu` is 45.9x faster than the slowest successful cell (`julia-base`, 3.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-direct` is 38.0x faster than the slowest successful cell (`julia-base`, 3.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-trace` is 36.9x faster than the slowest successful cell (`julia-base`, 3.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 14.7x faster than the slowest successful cell (`julia-base`, 4.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`julia-base`, 4.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 18.4x faster than the slowest successful cell (`julia-base`, 3.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`julia-base`, 3.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `jax-cpu` is 15.6x faster than the slowest successful cell (`julia-base`, 2.594 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 33.9x faster than the slowest successful cell (`julia-base`, 2.594 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 29.1x faster than the slowest successful cell (`julia-base`, 2.594 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-trace` is 26.9x faster than the slowest successful cell (`julia-base`, 2.594 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.6x faster than the slowest successful cell (`julia-base`, 5.258 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 5.258 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4111.0x faster than the slowest successful cell (`julia-base`, 5.258 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `jax-cpu` is 18.3x faster than the slowest successful cell (`julia-base`, 5.342 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `pytorch-cpu` is 15.8x faster than the slowest successful cell (`julia-base`, 5.342 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 5.342 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-trace` is 4206.2x faster than the slowest successful cell (`julia-base`, 5.342 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.790 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.790 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 18.3x faster than the slowest successful cell (`pytorch-cpu`, 0.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`pytorch-cpu`, 0.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.810 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.810 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`jax-cpu`, 7.758 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.799 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 0.799 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 25.0x faster than the slowest successful cell (`jax-cpu`, 5.778 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 25.0x faster than the slowest successful cell (`jax-cpu`, 5.778 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`jax-cpu`, 1.765 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`jax-cpu`, 1.765 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 4.594 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 4.594 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 14.558 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 14.558 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 1.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 1.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 3.888 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 3.888 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 12.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 12.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 1.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x16x16,rhs=1`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`julia-base`, 1.420 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-eager` is 11.0x faster than the slowest successful cell (`jax-cpu`, 31.140 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`jax-cpu`, 31.140 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `pytorch-cpu` is 15.3x faster than the slowest successful cell (`jax-cpu`, 30.630 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-eager` is 13.1x faster than the slowest successful cell (`jax-cpu`, 30.630 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`jax-cpu`, 30.630 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 2.825 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.7x faster than the slowest successful cell (`julia-base`, 2.825 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 52.4x faster than the slowest successful cell (`jax-cpu`, 4.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 50.3x faster than the slowest successful cell (`jax-cpu`, 4.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.397 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 1.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 1.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 1.201 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.7x faster than the slowest successful cell (`tenferro-eager`, 3.643 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 50073.5x faster than the slowest successful cell (`julia-base`, 61.590 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 49730.9x faster than the slowest successful cell (`julia-base`, 61.666 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 59811.7x faster than the slowest successful cell (`julia-base`, 75.961 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 59012.9x faster than the slowest successful cell (`julia-base`, 76.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `jax-cpu` is 14.0x faster than the slowest successful cell (`julia-base`, 266.267 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`julia-base`, 266.267 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 225649.6x faster than the slowest successful cell (`julia-base`, 266.267 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `jax-cpu` is 12.6x faster than the slowest successful cell (`julia-base`, 229.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `strided-jl` is 10.4x faster than the slowest successful cell (`julia-base`, 229.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-direct` is 25.0x faster than the slowest successful cell (`julia-base`, 229.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-trace` is 199453.5x faster than the slowest successful cell (`julia-base`, 229.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 104.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=8, shape=`33554432 -> 8192x4096`): `julia-base` is 164.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 146.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=8, shape=`4194304 -> 2096128`): `julia-base` is 193.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 181.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=8, shape=`4096x4096`): `julia-base` is 183.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13111.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 32.8x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13204.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.021 ms, so the cell is 16.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 218240.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 545.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 216480.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 270.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 211366.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 528.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 208089.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 260.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 113743.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 284.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 116711.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 145.9x faster than the bound.
