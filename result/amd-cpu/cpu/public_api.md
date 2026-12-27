# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261227_185657/run.yaml`
- Timestamp: `2026-12-27T18:56:57.736296+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261227_185657`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `AMD EPYC 7763 64-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1024-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

## Thread Environments

### Threads: 1

- OMP_NUM_THREADS: `1`
- OMP_THREAD_LIMIT: `1`
- OMP_DYNAMIC: `FALSE`
- RAYON_NUM_THREADS: `1`
- OPENBLAS_NUM_THREADS: `1`
- GOTO_NUM_THREADS: `1`
- MKL_NUM_THREADS: `1`
- VECLIB_MAXIMUM_THREADS: `1`
- VECLIB_NUM_THREADS: `1`
- NUMEXPR_NUM_THREADS: `1`
- BLIS_NUM_THREADS: `1`
- XLA_FLAGS: `--xla_cpu_multi_thread_eigen=false --xla_cpu_experimental_ynn_fusion_type= intra_op_parallelism_threads=1`
- JULIA_NUM_THREADS: `1`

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

## Threads: 1 4

- CSV: `data/results/amd-cpu/cpu/public_api/20261227_185657/cpu_public_api_t1_20261227_185657.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261227_185657/cpu_public_api_t4_20261227_185657.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 3.695 ± 0.053 | - | 3.658 ± 0.033 | - | 4.545 ± 0.091 | 4.207 ± 1.723 | 4.381 ± 2.336 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 2.348 ± 0.024 | - | 2.257 ± 0.016 | - | 2.300 ± 0.039 | 3.214 ± 0.122 | 3.623 ± 0.316 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 123.625 ± 2.765 | - | 121.845 ± 3.693 | - | 120.722 ± 2.900 | 126.866 ± 1.514 | 138.190 ± 4.203 | 141.092 ± 4.916 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 40.975 ± 0.360 | - | 41.237 ± 0.152 | - | 40.505 ± 1.338 | 65.292 ± 2.542 | 141.961 ± 1.652 | 60.768 ± 0.617 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 105.774 ± 1.202 | - | 110.466 ± 2.280 | - | 92.548 ± 1.858 | 92.860 ± 1.922 | 132.382 ± 5.111 | 138.080 ± 2.752 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 42.898 ± 1.948 | - | 42.447 ± 0.856 | - | 31.223 ± 0.346 | 48.140 ± 0.914 | 130.662 ± 7.380 | 64.268 ± 2.256 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 47.124 ± 0.482 | - | 47.013 ± 0.009 | - | 42.520 ± 0.238 | 67.482 ± 0.150 | 46.538 ± 0.246 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 23.336 ± 0.130 | - | 23.526 ± 0.089 | - | 29.136 ± 0.930 | 29.781 ± 0.520 | 23.342 ± 0.427 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 46.975 ± 0.216 | - | unsupported | - | 42.919 ± 0.421 | 68.150 ± 0.174 | 47.142 ± 4.416 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 23.581 ± 0.287 | - | unsupported | - | 29.299 ± 0.554 | 30.899 ± 1.526 | 26.907 ± 4.525 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.455 ± 0.194 | - | 7.425 ± 0.078 | - | 11.583 ± 0.128 | 11.907 ± 0.058 | 11.985 ± 0.354 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 10.105 ± 0.318 | - | 10.073 ± 0.030 | - | 14.041 ± 0.047 | 17.471 ± 0.135 | 17.544 ± 0.040 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 71.599 ± 0.490 | - | 70.303 ± 0.141 | - | 108.354 ± 1.196 | 104.460 ± 1.966 | 86.492 ± 12.654 | 82.915 ± 1.066 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 30.959 ± 0.657 | - | 31.374 ± 0.527 | - | 42.997 ± 0.468 | 52.183 ± 0.663 | 88.592 ± 6.548 | 38.150 ± 1.508 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 118.528 ± 0.297 | - | 116.691 ± 0.720 | - | 154.767 ± 1.102 | 176.024 ± 1.448 | 150.187 ± 0.806 | 155.804 ± 8.918 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 49.548 ± 0.401 | - | 50.317 ± 2.601 | - | 63.588 ± 2.652 | 72.585 ± 0.802 | 228.133 ± 5.619 | 63.717 ± 8.523 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 71.422 ± 1.416 | - | 69.874 ± 1.526 | - | 68.255 ± 1.508 | 72.596 ± 1.128 | 76.890 ± 0.582 | 77.502 ± 1.577 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 25.500 ± 1.389 | - | 24.303 ± 1.142 | - | 23.227 ± 0.289 | 36.231 ± 0.758 | 75.424 ± 0.426 | 34.530 ± 1.690 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 2.380 ± 0.075 | - | 20.859 ± 0.195 | - | 24.155 ± 0.106 | 16.230 ± 0.452 | 4.227 ± 0.034 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.848 ± 0.038 | - | 9.138 ± 0.132 | - | 11.333 ± 0.052 | 2.689 ± 0.466 | 4.094 ± 0.042 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 7.399 ± 0.037 | - | 7.484 ± 0.037 | - | 9.444 ± 0.089 | 7.546 ± 0.054 | 9.254 ± 0.288 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 4.362 ± 0.020 | - | 4.413 ± 0.040 | - | 6.019 ± 0.020 | 6.930 ± 0.062 | 7.464 ± 0.185 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 4.585 ± 0.080 | - | 4.504 ± 0.056 | - | 5.455 ± 0.051 | 5.227 ± 0.253 | 4.820 ± 0.085 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 3.127 ± 0.053 | - | 2.992 ± 0.030 | - | 3.657 ± 0.049 | 4.857 ± 1.500 | 4.261 ± 0.363 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 6.358 ± 0.114 | - | 6.336 ± 0.116 | - | 7.691 ± 0.138 | 5.389 ± 0.015 | 5.479 ± 0.239 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 6.284 ± 0.050 | - | 6.257 ± 0.027 | - | 5.770 ± 0.041 | 5.976 ± 0.051 | 6.250 ± 0.060 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 47.081 ± 0.524 | - | 47.055 ± 0.220 | - | 42.843 ± 0.390 | 67.856 ± 0.220 | 44.183 ± 0.270 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 23.234 ± 0.777 | - | 23.516 ± 0.059 | - | 29.215 ± 0.444 | 29.629 ± 0.842 | 22.102 ± 0.101 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 48.934 ± 0.472 | - | unsupported | - | 50.617 ± 0.666 | 61.116 ± 1.466 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 22.970 ± 0.133 | - | unsupported | - | 25.333 ± 0.138 | 34.957 ± 0.471 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 121.073 ± 1.889 | - | 121.697 ± 4.663 | - | 121.176 ± 1.446 | 126.164 ± 2.538 | 136.002 ± 33.428 | 151.903 ± 0.726 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 40.093 ± 0.476 | - | 40.255 ± 0.791 | - | 40.256 ± 0.436 | 63.828 ± 1.216 | 138.630 ± 4.782 | 66.032 ± 3.996 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 131.922 ± 4.236 | - | 131.383 ± 4.174 | - | 132.686 ± 2.480 | 139.191 ± 2.551 | 146.732 ± 9.824 | 166.005 ± 3.978 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 44.991 ± 1.426 | - | 44.159 ± 0.502 | - | 44.817 ± 0.920 | 71.154 ± 0.868 | 148.133 ± 4.707 | 70.062 ± 1.774 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 27.930 ± 0.362 | - | 51.781 ± 0.173 | - | 74.919 ± 1.503 | 50.864 ± 0.170 | 80.092 ± 8.351 | 85.460 ± 10.267 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 12.947 ± 0.315 | - | 21.915 ± 0.088 | - | 31.800 ± 1.602 | 26.319 ± 0.161 | 81.488 ± 9.116 | 33.382 ± 8.951 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 9.843 ± 0.390 | - | 9.907 ± 0.131 | - | 34.477 ± 0.813 | 38.605 ± 1.582 | 35.329 ± 8.995 | 41.241 ± 8.080 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.464 ± 0.105 | - | 7.023 ± 0.287 | - | 12.579 ± 0.280 | 20.116 ± 0.223 | 35.368 ± 9.440 | 14.215 ± 14.586 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 22.102 ± 0.499 | - | 21.666 ± 0.333 | - | 42.671 ± 0.477 | 43.468 ± 1.712 | 22.906 ± 0.507 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 14.774 ± 0.766 | - | 13.637 ± 0.224 | - | 19.069 ± 0.611 | 23.360 ± 0.448 | 22.810 ± 4.851 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 28.319 ± 0.049 | - | 28.408 ± 0.059 | - | 55.085 ± 0.938 | 108.250 ± 0.662 | 67.470 ± 9.407 | 70.631 ± 7.598 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 11.895 ± 0.235 | - | 11.897 ± 0.033 | - | 22.362 ± 0.167 | 54.637 ± 0.296 | 66.340 ± 13.747 | 28.929 ± 14.387 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 132.056 ± 2.921 | - | 130.591 ± 4.025 | - | 132.424 ± 3.315 | 138.514 ± 1.612 | 147.916 ± 41.130 | 160.525 ± 0.979 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 43.902 ± 0.318 | - | 43.781 ± 3.955 | - | 43.926 ± 1.023 | 74.286 ± 0.707 | 149.819 ± 11.769 | 70.978 ± 1.566 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 20.455 ± 0.021 | - | 20.789 ± 0.080 | - | 44.167 ± 0.591 | 41.139 ± 0.225 | 62.453 ± 12.791 | 67.136 ± 11.863 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 8.438 ± 0.220 | - | 8.661 ± 0.033 | - | 16.795 ± 0.230 | 21.063 ± 0.163 | 62.367 ± 13.735 | 27.254 ± 16.272 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 20.658 ± 0.110 | - | 20.407 ± 0.041 | - | 31.854 ± 0.384 | 28.082 ± 0.297 | 38.553 ± 8.256 | 41.045 ± 10.176 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 8.113 ± 0.028 | - | 8.095 ± 0.037 | - | 11.734 ± 0.284 | 14.365 ± 0.064 | 38.580 ± 9.456 | 16.027 ± 9.109 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 25.647 ± 0.109 | - | 25.231 ± 0.090 | - | 50.517 ± 0.399 | 65.375 ± 0.398 | 83.326 ± 12.111 | 89.220 ± 11.836 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 10.477 ± 0.030 | - | 10.534 ± 0.521 | - | 19.521 ± 0.218 | 33.683 ± 0.415 | 83.318 ± 12.424 | 37.030 ± 16.808 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 13.849 ± 0.032 | - | 13.905 ± 0.034 | - | 32.530 ± 0.452 | 37.434 ± 0.301 | 46.234 ± 8.827 | 49.760 ± 9.977 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 6.204 ± 0.536 | - | 5.915 ± 0.041 | - | 11.941 ± 0.074 | 18.995 ± 0.310 | 46.807 ± 9.900 | 20.638 ± 9.028 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.351 ± 0.030 | 0.355 ± 0.004 | unsupported | - | unsupported | 0.493 ± 0.010 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.171 ± 0.001 | 0.172 ± 0.001 | unsupported | - | unsupported | 0.364 ± 0.031 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.311 ± 0.003 | 0.312 ± 0.002 | unsupported | - | unsupported | 0.515 ± 0.003 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.168 ± 0.010 | 0.173 ± 0.010 | unsupported | - | unsupported | 0.360 ± 0.003 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 134.385 ± 2.369 | - | 135.394 ± 2.639 | - | 129.393 ± 1.321 | 139.367 ± 0.914 | 151.634 ± 2.275 | 166.378 ± 1.779 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 45.036 ± 0.500 | - | 43.959 ± 0.388 | - | 44.692 ± 1.777 | 70.833 ± 1.341 | 151.744 ± 2.518 | 70.613 ± 2.724 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 134.476 ± 4.048 | - | 132.649 ± 3.921 | - | 129.620 ± 1.726 | 139.359 ± 1.223 | 154.345 ± 5.991 | 165.406 ± 7.311 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 44.551 ± 0.474 | - | 44.404 ± 1.019 | - | 44.321 ± 1.128 | 70.942 ± 0.863 | 154.178 ± 1.166 | 69.862 ± 1.308 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 132.104 ± 3.505 | - | 133.023 ± 6.522 | - | 131.072 ± 2.841 | 138.030 ± 0.836 | 146.434 ± 15.920 | 164.522 ± 0.647 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 44.897 ± 0.830 | - | 44.113 ± 0.689 | - | 45.436 ± 1.151 | 70.739 ± 0.883 | 148.474 ± 7.666 | 68.446 ± 1.777 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 118.413 ± 3.903 | - | 121.946 ± 2.157 | - | 120.676 ± 1.897 | 126.318 ± 3.335 | 137.070 ± 39.226 | 151.046 ± 0.581 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 40.577 ± 1.390 | - | 40.269 ± 0.349 | - | 40.996 ± 1.421 | 63.785 ± 4.036 | 140.543 ± 29.804 | 64.439 ± 0.341 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 58.163 ± 0.635 | - | 58.439 ± 0.091 | - | 63.009 ± 0.562 | 74.348 ± 0.244 | 125.573 ± 0.507 | 121.598 ± 15.724 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 24.181 ± 8.445 | - | 23.746 ± 0.090 | - | 22.206 ± 0.629 | 37.404 ± 0.593 | 125.395 ± 10.520 | 49.675 ± 20.274 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 16.564 ± 0.459 | - | 16.430 ± 0.467 | - | 11.731 ± 0.274 | 26.069 ± 1.196 | 13.041 ± 0.324 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.612 ± 0.156 | - | 6.520 ± 0.201 | - | 6.875 ± 4.187 | 13.742 ± 0.188 | 12.564 ± 0.164 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.902 ± 0.078 | - | 2.097 ± 0.081 | - | 1.120 ± 0.213 | 2.662 ± 0.436 | 1.260 ± 0.292 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.793 ± 0.007 | - | 0.800 ± 0.026 | - | 0.582 ± 0.058 | 1.674 ± 0.077 | 1.444 ± 0.103 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.539 ± 0.046 | - | 2.562 ± 0.030 | - | 2.386 ± 0.032 | 2.452 ± 0.021 | 1.427 ± 0.125 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.333 ± 0.049 | - | 1.390 ± 0.090 | - | 0.990 ± 0.025 | 1.386 ± 0.048 | 1.551 ± 0.173 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 16.073 ± 0.273 | - | 16.126 ± 0.182 | - | 12.048 ± 0.157 | 25.645 ± 0.140 | 13.140 ± 0.307 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.674 ± 0.174 | - | 6.773 ± 0.287 | - | 6.256 ± 0.282 | 13.423 ± 0.270 | 12.783 ± 0.148 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.928 ± 0.133 | - | 2.154 ± 0.069 | - | 1.251 ± 0.065 | 2.802 ± 0.280 | 1.237 ± 0.093 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.796 ± 0.017 | - | 0.782 ± 0.023 | - | 0.549 ± 0.169 | 1.635 ± 0.138 | 1.373 ± 0.152 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.520 ± 0.109 | - | 2.487 ± 0.069 | - | 2.401 ± 0.053 | 2.448 ± 0.054 | 1.369 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.299 ± 0.045 | - | 1.283 ± 0.017 | - | 1.005 ± 0.032 | 1.379 ± 0.032 | 1.552 ± 0.076 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 10.927 ± 0.088 | - | 10.791 ± 0.108 | - | 10.691 ± 0.291 | 19.633 ± 0.347 | 11.051 ± 0.083 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.395 ± 0.437 | - | 6.179 ± 0.151 | - | 6.348 ± 0.219 | 10.474 ± 0.197 | 10.712 ± 0.250 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.115 ± 0.039 | - | 1.072 ± 0.118 | - | 0.874 ± 0.062 | 3.147 ± 0.252 | 0.895 ± 0.109 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.422 ± 0.032 | - | 0.386 ± 0.061 | - | 0.416 ± 0.073 | 1.672 ± 0.188 | 1.181 ± 0.221 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.272 ± 0.127 | - | 1.305 ± 0.119 | - | 2.030 ± 0.095 | 2.015 ± 0.029 | 1.231 ± 0.108 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.571 ± 0.055 | - | 0.683 ± 0.050 | - | 0.911 ± 0.044 | 1.162 ± 0.022 | 1.245 ± 0.074 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 11.187 ± 0.146 | - | 11.245 ± 0.180 | - | 10.995 ± 0.276 | 19.792 ± 0.153 | 10.902 ± 0.132 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.143 ± 0.239 | - | 6.553 ± 0.203 | - | 6.267 ± 0.193 | 10.834 ± 0.188 | 10.828 ± 0.222 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.056 ± 0.094 | - | 1.112 ± 0.169 | - | 0.901 ± 0.120 | 3.156 ± 0.375 | 1.041 ± 0.102 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.455 ± 0.059 | - | 0.431 ± 0.050 | - | 0.437 ± 0.092 | 1.678 ± 0.190 | 1.168 ± 0.155 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.295 ± 0.114 | 1.273 ± 0.037 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.405 ± 0.024 | 0.412 ± 0.105 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.352 ± 0.030 | 1.353 ± 0.076 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.670 ± 0.044 | 0.590 ± 0.008 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.313 ± 0.046 | - | 1.165 ± 0.195 | - | 2.060 ± 0.080 | 2.012 ± 0.016 | 1.049 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.618 ± 0.066 | - | 0.573 ± 0.095 | - | 0.917 ± 0.021 | 1.157 ± 0.037 | 1.188 ± 0.052 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 41.891 ± 1.885 | - | 37.663 ± 0.190 | - | 54.762 ± 0.407 | 71.968 ± 1.310 | 69.154 ± 13.970 | 79.691 ± 6.347 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 17.876 ± 0.083 | - | 17.959 ± 0.056 | - | 20.670 ± 0.364 | 38.390 ± 0.848 | 70.550 ± 11.233 | 32.923 ± 10.825 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 142.181 ± 2.101 | - | 142.937 ± 4.387 | - | 144.079 ± 1.534 | 248.399 ± 0.965 | 262.905 ± 0.514 | 264.449 ± 31.313 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 45.864 ± 0.321 | - | 45.784 ± 0.846 | - | 47.644 ± 14.656 | 125.344 ± 2.441 | 265.923 ± 24.235 | 141.024 ± 35.045 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 137.605 ± 4.140 | - | 136.535 ± 4.649 | - | 141.053 ± 2.345 | 154.520 ± 1.262 | 151.252 ± 2.468 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 47.120 ± 0.596 | - | 46.175 ± 0.321 | - | 52.028 ± 0.866 | 80.501 ± 3.459 | 152.881 ± 3.028 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 126.545 ± 4.913 | - | 123.215 ± 5.418 | - | 123.783 ± 2.734 | 136.490 ± 1.612 | 141.516 ± 14.324 | 145.859 ± 1.439 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 40.657 ± 0.691 | - | 40.120 ± 0.302 | - | 41.011 ± 0.758 | 64.602 ± 0.627 | 142.573 ± 9.886 | 63.971 ± 0.265 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 24.415 ± 0.067 | - | 24.488 ± 0.068 | - | 56.739 ± 0.977 | 107.747 ± 0.598 | 65.854 ± 13.086 | 68.859 ± 8.761 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 10.204 ± 0.032 | - | 10.209 ± 0.045 | - | 22.800 ± 0.285 | 54.577 ± 0.235 | 71.638 ± 9.284 | 38.965 ± 10.342 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 130.782 ± 0.790 | - | 129.096 ± 1.391 | - | 184.752 ± 1.913 | 136.608 ± 1.968 | 214.770 ± 1.279 | 219.539 ± 3.962 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 44.856 ± 0.575 | - | 44.310 ± 0.862 | - | 69.340 ± 1.283 | 68.363 ± 0.483 | 213.289 ± 3.104 | 95.426 ± 3.010 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 129.204 ± 4.681 | - | 130.941 ± 0.488 | - | 133.603 ± 3.018 | 137.830 ± 1.680 | 146.784 ± 4.825 | 165.876 ± 3.493 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 44.934 ± 0.878 | - | 44.431 ± 0.900 | - | 45.012 ± 1.424 | 70.799 ± 0.827 | 152.435 ± 45.529 | 69.238 ± 5.999 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 51.133 ± 0.100 | - | 52.023 ± 0.176 | - | 74.691 ± 1.032 | 39.372 ± 0.609 | 78.742 ± 13.664 | 87.353 ± 12.513 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 20.435 ± 0.099 | - | 20.528 ± 0.429 | - | 28.691 ± 0.170 | 20.341 ± 0.600 | 78.691 ± 13.472 | 45.758 ± 16.424 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 134.890 ± 3.698 | 134.921 ± 5.425 | unsupported | - | 142.054 ± 3.102 | 154.898 ± 1.738 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 46.307 ± 0.739 | 46.025 ± 1.329 | unsupported | - | 52.135 ± 0.405 | 79.725 ± 0.522 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.770 ± 0.056 | - | 0.892 ± 0.091 | - | 0.773 ± 0.036 | 0.957 ± 0.163 | 7.592 ± 3.807 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.429 ± 0.054 | - | 0.466 ± 0.193 | - | 0.341 ± 0.033 | 0.860 ± 0.066 | 7.619 ± 3.715 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.084 ± 0.124 | - | 0.895 ± 0.075 | - | 0.883 ± 0.100 | 0.942 ± 0.470 | 1.446 ± 1.210 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.431 ± 0.181 | - | 0.571 ± 0.179 | - | 0.360 ± 0.015 | 0.561 ± 0.289 | 7.831 ± 3.921 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.247 ± 0.098 | - | unsupported | - | 1.333 ± 0.105 | 1.393 ± 0.227 | 8.103 ± 2.811 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.783 ± 0.099 | - | unsupported | - | 0.664 ± 0.105 | 0.952 ± 0.089 | 6.801 ± 4.041 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.397 ± 0.034 | - | 0.385 ± 0.011 | - | 0.703 ± 0.042 | 0.443 ± 0.031 | 1.225 ± 0.117 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.413 ± 0.038 | - | 0.372 ± 0.073 | - | 0.349 ± 0.017 | 0.374 ± 0.027 | 1.257 ± 0.085 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.842 ± 0.117 | - | 0.786 ± 0.103 | - | 1.147 ± 0.138 | 1.049 ± 0.079 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.523 ± 0.159 | - | 0.546 ± 0.193 | - | 0.483 ± 0.025 | 1.055 ± 0.032 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.839 ± 0.073 | - | 0.869 ± 0.092 | - | 0.769 ± 0.035 | 0.866 ± 0.118 | 1.547 ± 11.113 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.439 ± 0.136 | - | 0.529 ± 0.069 | - | 0.313 ± 0.110 | 0.510 ± 0.043 | 8.449 ± 8.035 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.778 ± 0.020 | - | 0.816 ± 0.011 | - | 0.492 ± 0.039 | 0.505 ± 0.065 | 1.562 ± 0.211 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 1.075 ± 0.015 | - | 1.129 ± 0.021 | - | 0.626 ± 0.013 | 0.501 ± 0.019 | 1.326 ± 0.037 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.747 ± 0.064 | - | 0.001 ± 0.000 | - | 1.737 ± 0.080 | 1.600 ± 0.113 | 9.429 ± 1.394 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.753 ± 0.099 | - | 0.002 ± 0.000 | - | 0.847 ± 0.256 | 0.897 ± 0.037 | 8.997 ± 4.578 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.079 ± 0.000 | - | 0.081 ± 0.000 | - | 0.076 ± 0.005 | 0.094 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.135 ± 0.001 | - | 0.137 ± 0.001 | - | 0.125 ± 0.001 | 0.150 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.254 ± 0.001 | - | 0.264 ± 0.011 | - | 0.278 ± 0.010 | 0.316 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.044 ± 0.000 | - | 0.047 ± 0.002 | - | 0.147 ± 0.001 | 0.118 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.002 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.028 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.360 ± 0.008 | - | 0.382 ± 0.010 | - | 1.154 ± 0.004 | 0.681 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.018 ± 0.000 | - | 0.040 ± 0.001 | 0.070 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.028 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.081 ± 0.002 | - | 0.128 ± 0.001 | - | 0.085 ± 0.002 | 0.107 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.136 ± 0.002 | - | 0.200 ± 0.002 | - | 0.123 ± 0.001 | 0.169 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.256 ± 0.012 | - | 0.401 ± 0.012 | - | 0.339 ± 0.011 | 0.366 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.057 ± 0.002 | - | 0.093 ± 0.004 | - | 0.177 ± 0.002 | 0.120 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.010 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.002 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.241 ± 0.033 | - | 0.208 ± 0.016 | - | 1.368 ± 0.024 | 1.994 ± 1.275 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.034 ± 0.003 | - | 0.059 ± 0.001 | 0.057 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | - | 0.010 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.558 ± 0.014 | - | 0.560 ± 0.013 | - | 0.716 ± 0.015 | 0.899 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.990 ± 0.012 | - | 2.001 ± 0.021 | - | 2.154 ± 0.051 | 2.707 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 6.389 ± 0.024 | - | 6.473 ± 0.068 | - | 6.493 ± 0.015 | 8.881 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 2.374 ± 0.018 | - | 2.371 ± 0.013 | - | 3.240 ± 0.035 | 2.666 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.089 ± 0.002 | - | 0.092 ± 0.002 | - | 0.121 ± 0.003 | 0.159 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.030 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.008 ± 0.001 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | - | 0.029 ± 0.001 | 0.086 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.002 | - | 0.035 ± 0.001 | 0.077 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 19.048 ± 0.108 | - | 19.023 ± 0.105 | - | 25.783 ± 0.177 | 20.489 ± 0.097 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.713 ± 0.015 | - | 0.721 ± 0.010 | - | 0.871 ± 0.012 | 0.971 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.026 ± 0.001 | 0.043 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.053 ± 0.002 | - | 0.060 ± 0.001 | 0.112 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.556 ± 0.004 | - | 0.918 ± 0.004 | - | 0.723 ± 0.427 | 0.927 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.837 ± 0.002 | - | 0.848 ± 0.013 | - | 2.133 ± 0.055 | 2.750 ± 0.284 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.458 ± 0.373 | - | 2.472 ± 0.022 | - | 9.336 ± 0.060 | 5.724 ± 0.140 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 2.386 ± 0.010 | - | 2.391 ± 0.029 | - | 2.280 ± 0.031 | 3.548 ± 0.220 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.090 ± 0.006 | - | 0.132 ± 0.001 | - | 0.179 ± 0.006 | 0.176 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.005 ± 0.003 | - | 0.010 ± 0.005 | - | 0.011 ± 0.001 | 0.032 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.010 ± 0.005 | - | 0.016 ± 0.000 | - | 0.017 ± 0.003 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.017 ± 0.008 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.009 ± 0.007 | - | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.021 ± 0.002 | - | 0.032 ± 0.003 | - | 0.029 ± 0.001 | 0.089 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.002 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.009 | - | 0.018 ± 0.001 | - | 0.018 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | 0.041 ± 0.003 | - | 0.036 ± 0.002 | 0.079 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 8.259 ± 0.030 | - | 8.358 ± 0.095 | - | 17.775 ± 0.191 | 38.567 ± 4.851 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.013 ± 0.001 | - | 0.013 ± 0.000 | - | 0.022 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.293 ± 0.016 | - | 0.301 ± 0.019 | - | 1.241 ± 0.020 | 1.382 ± 0.773 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.030 ± 0.003 | - | 0.026 ± 0.001 | 0.057 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.079 ± 0.002 | - | 0.060 ± 0.001 | 0.111 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.494 ± 0.017 | - | 0.502 ± 0.007 | - | 0.511 ± 0.012 | 0.445 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 2.159 ± 0.469 | - | 1.817 ± 0.004 | - | 1.948 ± 0.008 | 1.951 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 5.894 ± 0.050 | - | 5.880 ± 0.032 | - | 5.722 ± 0.008 | 6.475 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.641 ± 0.009 | - | 1.713 ± 0.033 | - | 1.333 ± 0.019 | 1.496 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.082 ± 0.001 | - | 0.083 ± 0.008 | - | 0.088 ± 0.004 | 0.163 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.031 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.026 ± 0.001 | 0.043 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.022 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.012 | - | 0.031 ± 0.000 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 13.216 ± 0.029 | - | 13.125 ± 0.041 | - | 10.523 ± 0.051 | 11.334 ± 0.152 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.655 ± 0.011 | - | 0.656 ± 0.010 | - | 0.628 ± 0.014 | 0.738 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.045 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.047 ± 0.000 | - | 0.049 ± 0.001 | - | 0.053 ± 0.002 | 0.092 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.507 ± 0.028 | - | 0.818 ± 0.010 | - | 0.793 ± 0.087 | 0.447 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.811 ± 0.006 | - | 1.820 ± 0.022 | - | 1.933 ± 0.005 | 1.293 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.159 ± 0.014 | - | 2.173 ± 0.066 | - | 8.503 ± 0.033 | 3.643 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.648 ± 0.013 | - | 1.738 ± 0.040 | - | 1.194 ± 0.028 | 1.806 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | - | 0.012 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.082 ± 0.005 | - | 0.117 ± 0.004 | - | 0.136 ± 0.006 | 0.151 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.001 | 0.027 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | - | 0.015 ± 0.001 | 0.030 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | - | 0.014 ± 0.001 | 0.031 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.030 ± 0.000 | - | 0.026 ± 0.002 | 0.050 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.016 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.017 ± 0.000 | - | 0.017 ± 0.001 | 0.029 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.037 ± 0.002 | - | 0.031 ± 0.001 | 0.067 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 5.577 ± 0.036 | - | 5.386 ± 0.023 | - | 9.113 ± 0.079 | 14.189 ± 0.611 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.004 | - | 0.012 ± 0.001 | - | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.249 ± 0.014 | - | 0.255 ± 0.015 | - | 0.927 ± 0.001 | 0.465 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.027 ± 0.001 | - | 0.023 ± 0.000 | 0.038 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.047 ± 0.000 | - | 0.070 ± 0.003 | - | 0.053 ± 0.003 | 0.109 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.389 ± 0.023 | - | 0.381 ± 0.009 | - | 0.237 ± 0.012 | 0.439 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.304 ± 0.010 | - | 1.309 ± 0.015 | - | 0.944 ± 0.003 | 1.991 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.744 ± 0.015 | - | 3.749 ± 0.007 | - | 2.889 ± 0.039 | 6.477 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.614 ± 0.009 | - | 0.622 ± 0.011 | - | 0.554 ± 0.024 | 1.488 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.004 | - | 0.010 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.043 ± 0.001 | - | 0.045 ± 0.000 | - | 0.041 ± 0.001 | 0.157 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.003 | 0.034 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.001 | - | 0.022 ± 0.001 | 0.041 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.876 ± 0.057 | - | 4.879 ± 0.027 | - | 4.279 ± 0.017 | 11.120 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.003 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.329 ± 0.009 | - | 0.334 ± 0.009 | - | 0.256 ± 0.029 | 0.775 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.011 ± 0.001 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.032 ± 0.001 | 0.111 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.379 ± 0.017 | - | 0.652 ± 0.009 | - | 0.397 ± 0.013 | 0.446 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 1.311 ± 0.006 | - | 1.331 ± 0.623 | - | 0.943 ± 0.004 | 1.287 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.354 ± 0.029 | - | 1.357 ± 0.009 | - | 3.759 ± 0.699 | 3.645 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.616 ± 0.010 | - | 0.834 ± 0.002 | - | 0.705 ± 0.076 | 1.755 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.005 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.044 ± 0.000 | - | 0.063 ± 0.002 | - | 0.058 ± 0.021 | 0.132 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.016 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.001 | - | 0.013 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.001 | - | 0.018 ± 0.004 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.020 ± 0.000 | - | 0.019 ± 0.001 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | - | 0.016 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.004 | - | 0.021 ± 0.003 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.017 ± 0.010 | - | 0.025 ± 0.000 | - | 0.022 ± 0.005 | 0.050 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.777 ± 0.612 | - | 1.771 ± 0.004 | - | 5.211 ± 0.075 | 13.746 ± 1.875 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | - | 0.017 ± 0.003 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.129 ± 0.008 | - | 0.133 ± 0.002 | - | 0.353 ± 0.048 | 0.454 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.020 ± 0.000 | - | 0.024 ± 0.003 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.044 ± 0.002 | - | 0.032 ± 0.001 | 0.090 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.131 ± 0.004 | - | 0.132 ± 0.001 | - | 0.190 ± 0.003 | 0.120 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.281 ± 0.009 | - | 0.278 ± 0.010 | - | 0.255 ± 0.010 | 0.211 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.731 ± 0.013 | - | 0.733 ± 0.009 | - | 0.550 ± 0.046 | 0.593 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.127 ± 0.000 | - | 0.129 ± 0.004 | - | 0.178 ± 0.016 | 0.204 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.025 ± 0.001 | 0.093 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.019 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.029 ± 0.001 | 0.060 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.003 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | - | 0.016 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.979 ± 0.012 | - | 1.007 ± 0.020 | - | 1.326 ± 0.038 | 1.255 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.019 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.063 ± 0.001 | - | 0.066 ± 0.000 | - | 0.087 ± 0.001 | 0.124 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.000 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.020 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.132 ± 0.001 | - | 0.243 ± 0.015 | - | 0.171 ± 0.003 | 0.124 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.281 ± 0.019 | - | 0.476 ± 0.013 | - | 0.233 ± 0.018 | 0.214 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.336 ± 0.014 | - | 0.343 ± 0.021 | - | 0.380 ± 0.017 | 0.636 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.205 ± 0.033 | - | 0.212 ± 0.016 | - | 0.224 ± 0.022 | 0.218 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.023 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.020 ± 0.001 | - | 0.039 ± 0.001 | 0.054 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.024 ± 0.007 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.013 ± 0.000 | - | 0.023 ± 0.001 | - | 0.043 ± 0.006 | 0.059 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.026 ± 0.003 | 0.021 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.026 ± 0.002 | 0.020 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.027 ± 0.002 | 0.020 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.029 ± 0.004 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.026 ± 0.000 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.026 ± 0.006 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.005 | - | 0.011 ± 0.001 | - | 0.029 ± 0.004 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.507 ± 0.016 | - | 0.505 ± 0.012 | - | 0.706 ± 0.023 | 1.035 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.027 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.064 ± 0.002 | - | 0.108 ± 0.002 | - | 0.078 ± 0.001 | 0.196 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.029 ± 0.000 | 0.018 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | - | 0.031 ± 0.001 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.291 ± 0.008 | - | 0.285 ± 0.007 | - | 0.226 ± 0.011 | 0.322 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.672 ± 0.041 | - | 0.664 ± 0.033 | - | 0.526 ± 0.012 | 0.897 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.701 ± 0.014 | - | 1.669 ± 0.015 | - | 1.345 ± 0.020 | 2.363 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.366 ± 0.011 | - | 0.377 ± 0.010 | - | 0.591 ± 0.014 | 0.627 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.021 ± 0.000 | - | 0.022 ± 0.001 | - | 0.027 ± 0.001 | 0.096 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.021 ± 0.001 | - | 0.023 ± 0.000 | - | 0.029 ± 0.001 | 0.087 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.022 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.029 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.035 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.917 ± 0.024 | - | 2.953 ± 0.031 | - | 4.470 ± 0.019 | 4.740 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.149 ± 0.001 | - | 0.150 ± 0.001 | - | 0.177 ± 0.003 | 0.211 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.001 | - | 0.009 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.016 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.283 ± 0.021 | - | 0.457 ± 0.012 | - | 0.331 ± 0.013 | 0.325 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.646 ± 0.010 | - | 1.007 ± 0.005 | - | 0.761 ± 0.013 | 0.869 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.685 ± 0.022 | - | 0.690 ± 0.030 | - | 2.022 ± 0.007 | 1.367 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.375 ± 0.016 | - | 0.589 ± 0.014 | - | 0.514 ± 0.011 | 1.050 ± 1.098 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | - | 0.010 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.022 ± 0.000 | - | 0.034 ± 0.002 | - | 0.044 ± 0.001 | 0.065 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | - | 0.011 ± 0.000 | 0.022 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.022 ± 0.000 | - | 0.037 ± 0.003 | - | 0.047 ± 0.001 | 0.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.002 | - | 0.009 ± 0.001 | - | 0.013 ± 0.004 | 0.030 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.012 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.005 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.037 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | - | 0.013 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.009 ± 0.002 | - | 0.015 ± 0.000 | - | 0.018 ± 0.000 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.446 ± 0.017 | - | 1.433 ± 0.006 | - | 3.781 ± 0.021 | 7.891 ± 1.257 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.076 ± 0.001 | - | 0.083 ± 0.000 | - | 0.293 ± 0.013 | 0.202 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.013 ± 0.001 | - | 0.015 ± 0.000 | 0.035 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.015 ± 0.000 | - | 0.025 ± 0.001 | - | 0.026 ± 0.000 | 0.038 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.183 ± 0.019 | - | 0.138 ± 0.003 | - | 0.099 ± 0.001 | 0.292 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.319 ± 0.012 | - | 0.257 ± 0.012 | - | 0.141 ± 0.001 | 0.362 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.782 ± 0.003 | - | 0.706 ± 0.004 | - | 0.405 ± 0.013 | 0.802 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.092 ± 0.001 | - | 0.090 ± 0.000 | - | 0.147 ± 0.005 | 0.189 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.030 ± 0.001 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.018 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.020 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.002 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.020 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.703 ± 0.016 | - | 0.719 ± 0.013 | - | 1.017 ± 0.020 | 1.001 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.023 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.049 ± 0.001 | - | 0.070 ± 0.001 | - | 0.082 ± 0.003 | 0.125 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.000 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.021 ± 0.001 | 0.027 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.184 ± 0.022 | - | 0.248 ± 0.014 | - | 0.132 ± 0.004 | 0.277 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.324 ± 0.009 | - | 0.435 ± 0.019 | - | 0.173 ± 0.003 | 0.384 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.381 ± 0.013 | - | 0.331 ± 0.014 | - | 0.379 ± 0.010 | 0.842 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.140 ± 0.002 | - | 0.142 ± 0.009 | - | 0.207 ± 0.016 | 0.185 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.027 ± 0.004 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.014 ± 0.000 | - | 0.016 ± 0.001 | - | 0.044 ± 0.004 | 0.053 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | - | 0.027 ± 0.004 | 0.015 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.003 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.026 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.027 ± 0.003 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | - | 0.030 ± 0.002 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | - | 0.027 ± 0.002 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.006 | - | 0.009 ± 0.000 | - | 0.027 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | - | 0.030 ± 0.003 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.353 ± 0.043 | - | 0.380 ± 0.017 | - | 0.581 ± 0.011 | 0.759 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.029 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.116 ± 0.002 | - | 0.073 ± 0.001 | 0.157 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | - | 0.030 ± 0.004 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | - | 0.034 ± 0.003 | 0.031 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 1.214 ± 0.004 | - | 1.224 ± 0.009 | - | 1.567 ± 0.020 | 2.059 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.591 ± 0.017 | - | 3.586 ± 0.004 | - | 5.171 ± 0.008 | 5.105 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.762 ± 0.015 | - | 10.851 ± 0.077 | - | 15.995 ± 0.045 | 14.768 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 4.147 ± 0.037 | - | 4.110 ± 0.041 | - | 5.554 ± 0.020 | 4.162 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.160 ± 0.003 | - | 0.164 ± 0.003 | - | 0.232 ± 0.016 | 0.236 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.002 | 0.032 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.128 ± 0.005 | - | 0.132 ± 0.002 | - | 0.215 ± 0.027 | 0.224 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.002 | - | 0.031 ± 0.001 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.029 ± 0.001 | 0.043 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.033 ± 0.001 | - | 0.035 ± 0.000 | - | 0.063 ± 0.002 | 0.072 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.001 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.035 ± 0.010 | 0.048 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.043 ± 0.002 | - | 0.045 ± 0.000 | - | 0.078 ± 0.001 | 0.088 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 33.261 ± 0.584 | - | 33.144 ± 0.263 | - | 44.315 ± 0.165 | 33.294 ± 0.430 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.025 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.240 ± 0.011 | - | 1.259 ± 0.015 | - | 1.638 ± 0.014 | 1.526 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.056 ± 0.001 | 0.086 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.084 ± 0.000 | - | 0.086 ± 0.000 | - | 0.141 ± 0.004 | 0.197 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 1.194 ± 0.012 | - | 1.203 ± 0.789 | - | 1.511 ± 0.012 | 2.027 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.477 ± 0.011 | - | 1.495 ± 0.053 | - | 5.101 ± 0.029 | 2.759 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 4.202 ± 0.009 | - | 4.225 ± 0.012 | - | 18.618 ± 0.043 | 7.574 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 4.159 ± 0.019 | - | 4.172 ± 0.072 | - | 4.728 ± 0.084 | 5.170 ± 16.087 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.002 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.165 ± 0.014 | - | 0.243 ± 0.016 | - | 0.332 ± 0.012 | 0.262 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.132 ± 0.007 | - | 0.195 ± 0.013 | - | 0.289 ± 0.014 | 0.241 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.023 ± 0.001 | - | 0.031 ± 0.002 | 0.048 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | - | 0.026 ± 0.005 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.023 ± 0.003 | - | 0.030 ± 0.002 | 0.043 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.034 ± 0.000 | - | 0.052 ± 0.002 | - | 0.064 ± 0.002 | 0.074 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.015 ± 0.000 | - | 0.026 ± 0.004 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.028 ± 0.001 | - | 0.035 ± 0.001 | 0.048 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.044 ± 0.000 | - | 0.069 ± 0.002 | - | 0.079 ± 0.004 | 0.091 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 15.730 ± 0.213 | - | 15.608 ± 0.043 | - | 36.917 ± 0.218 | 68.125 ± 35.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.022 ± 0.001 | - | 0.038 ± 0.004 | 0.041 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.547 ± 0.018 | - | 0.553 ± 0.017 | - | 2.339 ± 0.035 | 0.784 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.052 ± 0.002 | - | 0.055 ± 0.004 | 0.086 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.085 ± 0.002 | - | 0.129 ± 0.001 | - | 0.142 ± 0.006 | 0.163 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.960 ± 0.003 | - | 0.961 ± 0.007 | - | 1.094 ± 0.001 | 1.345 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.923 ± 0.012 | - | 2.944 ± 0.027 | - | 4.344 ± 0.011 | 4.077 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 9.219 ± 0.030 | - | 9.253 ± 0.038 | - | 13.907 ± 0.041 | 12.229 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 2.191 ± 0.016 | - | 2.263 ± 0.254 | - | 2.458 ± 0.015 | 2.388 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.126 ± 0.001 | - | 0.127 ± 0.002 | - | 0.167 ± 0.021 | 0.222 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.038 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.088 ± 0.020 | - | 0.088 ± 0.008 | - | 0.134 ± 0.007 | 0.194 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.029 ± 0.002 | 0.041 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.027 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | - | 0.052 ± 0.001 | 0.062 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.016 ± 0.001 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.030 ± 0.014 | 0.054 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.037 ± 0.001 | - | 0.039 ± 0.000 | - | 0.065 ± 0.001 | 0.075 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 17.576 ± 0.168 | - | 17.856 ± 0.097 | - | 19.442 ± 0.193 | 18.645 ± 0.086 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.020 ± 0.001 | 0.043 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.992 ± 0.007 | - | 1.023 ± 0.007 | - | 1.168 ± 0.008 | 1.138 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.048 ± 0.001 | 0.058 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.073 ± 0.000 | - | 0.075 ± 0.000 | - | 0.117 ± 0.001 | 0.173 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.963 ± 0.007 | - | 1.114 ± 0.674 | - | 1.052 ± 0.028 | 1.314 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.910 ± 0.201 | - | 2.933 ± 0.025 | - | 4.308 ± 0.009 | 2.128 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 3.519 ± 0.015 | - | 3.536 ± 0.014 | - | 16.719 ± 0.078 | 6.295 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 2.209 ± 0.027 | - | 2.221 ± 0.024 | - | 2.790 ± 0.004 | 3.110 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.017 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.126 ± 0.009 | - | 0.184 ± 0.002 | - | 0.251 ± 0.016 | 0.185 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.087 ± 0.007 | - | 0.133 ± 0.003 | - | 0.198 ± 0.014 | 0.169 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.020 ± 0.001 | - | 0.027 ± 0.001 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.001 | - | 0.022 ± 0.004 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.020 ± 0.001 | - | 0.027 ± 0.001 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.029 ± 0.003 | - | 0.044 ± 0.003 | - | 0.052 ± 0.003 | 0.063 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | - | 0.024 ± 0.004 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.025 ± 0.000 | - | 0.031 ± 0.002 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.038 ± 0.003 | - | 0.058 ± 0.002 | - | 0.065 ± 0.001 | 0.072 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 8.171 ± 0.288 | - | 8.178 ± 0.056 | - | 21.843 ± 1.359 | 25.247 ± 1.350 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.019 ± 0.001 | - | 0.030 ± 0.003 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.390 ± 0.013 | - | 0.411 ± 1.329 | - | 1.746 ± 0.013 | 0.580 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.026 ± 0.000 | - | 0.042 ± 0.003 | - | 0.047 ± 0.001 | 0.057 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.073 ± 0.000 | - | 0.110 ± 0.004 | - | 0.118 ± 0.004 | 0.138 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.552 ± 0.011 | - | unsupported | - | 0.356 ± 0.016 | 0.744 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.912 ± 0.009 | - | unsupported | - | 1.935 ± 0.002 | 2.696 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 5.314 ± 0.020 | - | unsupported | - | 5.305 ± 0.011 | 6.802 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.113 ± 0.009 | - | unsupported | - | 1.136 ± 0.010 | 1.101 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.009 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.053 ± 0.001 | - | unsupported | - | 0.064 ± 0.002 | 0.080 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.012 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.038 ± 0.000 | - | unsupported | - | 0.056 ± 0.007 | 0.073 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.017 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.027 ± 0.001 | 0.038 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.032 ± 0.001 | 0.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 8.934 ± 0.022 | - | unsupported | - | 8.958 ± 0.085 | 8.465 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.403 ± 0.009 | - | unsupported | - | 0.423 ± 0.012 | 0.479 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | - | 0.052 ± 0.003 | 0.072 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.555 ± 0.017 | - | unsupported | - | 0.584 ± 0.009 | 0.745 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 1.910 ± 0.007 | - | unsupported | - | 1.927 ± 0.005 | 1.418 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.991 ± 0.005 | - | unsupported | - | 7.679 ± 0.010 | 3.524 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.352 ± 0.419 | - | unsupported | - | 1.453 ± 0.020 | 1.455 ± 0.070 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.014 ± 0.001 | 0.018 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.075 ± 0.003 | - | unsupported | - | 0.073 ± 0.029 | 0.104 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.017 ± 0.005 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.055 ± 0.003 | - | unsupported | - | 0.077 ± 0.002 | 0.091 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.016 ± 0.002 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.016 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.023 ± 0.002 | 0.024 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.027 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.026 ± 0.004 | 0.035 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | - | 0.032 ± 0.002 | 0.047 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 3.524 ± 0.016 | - | unsupported | - | 11.275 ± 0.041 | 13.315 ± 3.958 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.018 ± 0.002 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.166 ± 0.013 | - | unsupported | - | 0.430 ± 0.015 | 0.312 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | - | 0.052 ± 0.001 | 0.071 ± 0.008 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.470 ± 0.018 | - | unsupported | - | 0.964 ± 0.016 | 3.557 ± 0.094 | 2.604 ± 0.124 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.112 ± 0.001 | - | unsupported | - | 0.061 ± 0.002 | 0.129 ± 0.005 | 0.094 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.200 ± 0.001 | - | unsupported | - | 0.084 ± 0.001 | 0.182 ± 0.008 | 0.175 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.513 ± 0.019 | - | unsupported | - | 0.242 ± 0.013 | 0.520 ± 0.027 | 0.695 ± 0.024 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.678 ± 0.014 | - | unsupported | - | 0.493 ± 0.013 | 1.072 ± 0.043 | 2.515 ± 0.833 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.198 ± 0.002 | - | unsupported | - | 0.062 ± 0.004 | 0.111 ± 0.007 | 0.093 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.319 ± 0.012 | - | unsupported | - | 0.079 ± 0.003 | 0.185 ± 0.012 | 0.172 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.232 ± 0.014 | - | unsupported | - | 0.157 ± 0.003 | 0.516 ± 0.032 | 0.676 ± 0.023 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.579 ± 0.021 | - | unsupported | - | 0.377 ± 0.011 | 0.810 ± 0.030 | 0.411 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.054 ± 0.001 | - | unsupported | - | 0.045 ± 0.001 | 0.212 ± 0.012 | 0.066 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.068 ± 0.000 | - | unsupported | - | 0.061 ± 0.004 | 0.248 ± 0.028 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.211 ± 0.017 | - | unsupported | - | 0.166 ± 0.002 | 0.397 ± 0.024 | 0.200 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.329 ± 0.019 | - | unsupported | - | 0.558 ± 0.011 | 0.838 ± 0.067 | 0.406 ± 0.024 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.094 ± 0.003 | - | unsupported | - | 0.074 ± 0.002 | 0.196 ± 0.012 | 0.066 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.116 ± 0.001 | - | unsupported | - | 0.101 ± 0.004 | 0.230 ± 0.015 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.353 ± 0.011 | - | unsupported | - | 0.226 ± 0.012 | 0.373 ± 0.024 | 0.200 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.317 ± 0.118 | - | 0.303 ± 0.022 | - | 0.196 ± 0.012 | 0.395 ± 0.059 | 0.296 ± 0.052 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.040 ± 0.000 | - | 0.041 ± 0.001 | - | 0.073 ± 0.001 | 0.094 ± 0.027 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.046 ± 0.000 | - | 0.049 ± 0.000 | - | 0.088 ± 0.001 | 0.107 ± 0.012 | 0.077 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.127 ± 0.006 | - | 0.126 ± 0.001 | - | 0.122 ± 0.001 | 0.172 ± 0.009 | 0.131 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.140 ± 0.002 | - | 0.142 ± 0.001 | - | 0.258 ± 0.010 | 0.483 ± 0.084 | 0.255 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.069 ± 0.002 | - | 0.073 ± 0.002 | - | 0.124 ± 0.004 | 0.080 ± 0.002 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.086 ± 0.002 | - | 0.143 ± 0.004 | 0.105 ± 0.003 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.127 ± 0.007 | - | 0.205 ± 0.013 | - | 0.178 ± 0.003 | 0.193 ± 0.006 | 0.132 ± 0.002 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 40.576 ± 0.776 | - | 45.474 ± 0.556 | - | 60.526 ± 0.693 | 60.144 ± 0.245 | 50.561 ± 3.980 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 23.853 ± 0.344 | - | 23.944 ± 0.267 | - | 24.814 ± 0.135 | 51.400 ± 0.539 | 41.237 ± 6.481 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 22.088 ± 0.123 | - | 20.470 ± 0.365 | - | 25.212 ± 0.130 | 21.905 ± 0.210 | 20.949 ± 0.501 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 16.777 ± 0.193 | - | 11.302 ± 0.129 | - | 11.223 ± 0.081 | 14.283 ± 2.786 | 12.931 ± 5.126 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.898 ± 0.019 | - | 6.907 ± 0.060 | - | 7.936 ± 0.035 | 7.897 ± 0.022 | 8.232 ± 0.061 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 9.541 ± 0.456 | - | 9.606 ± 0.103 | - | 10.621 ± 0.660 | 11.757 ± 0.119 | 11.679 ± 0.126 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 8.266 ± 0.024 | - | 8.264 ± 0.007 | - | 8.811 ± 0.352 | 9.542 ± 0.075 | 9.271 ± 0.085 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 11.963 ± 0.090 | - | 11.943 ± 0.038 | - | 11.863 ± 0.073 | 14.313 ± 0.073 | 13.825 ± 0.364 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 14.866 ± 0.134 | - | 15.250 ± 0.468 | - | 19.109 ± 0.085 | 38.489 ± 0.456 | 14.489 ± 0.340 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 15.414 ± 0.115 | - | 15.241 ± 0.080 | - | 15.225 ± 0.511 | 33.392 ± 0.918 | 12.409 ± 0.445 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.328 ± 0.002 | 0.323 ± 0.003 | unsupported | - | 0.613 ± 0.001 | 0.723 ± 0.071 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 6.274 ± 0.059 | 6.367 ± 0.200 | unsupported | - | 8.722 ± 0.101 | 9.741 ± 0.216 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.345 ± 0.003 | 0.348 ± 0.004 | unsupported | - | 0.517 ± 0.011 | 1.278 ± 0.194 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 4.059 ± 0.674 | 4.057 ± 0.024 | unsupported | - | 5.657 ± 0.142 | 14.031 ± 30.824 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 32.024 ± 0.664 | - | 31.697 ± 0.440 | - | 43.191 ± 0.354 | 31.753 ± 0.235 | 27.846 ± 2.278 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 18.210 ± 0.868 | - | 17.466 ± 0.411 | - | 21.781 ± 0.221 | 20.560 ± 0.726 | 16.832 ± 1.406 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 15.558 ± 0.025 | 15.314 ± 0.057 | - | 9.085 ± 0.026 | 56.397 ± 0.604 | 9.639 ± 0.072 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 10.265 ± 0.084 | 10.101 ± 0.116 | - | 6.465 ± 0.263 | 54.591 ± 3.388 | 9.453 ± 0.067 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 21.995 ± 0.506 | - | 22.245 ± 0.573 | - | 34.097 ± 0.832 | 32.304 ± 0.205 | 30.980 ± 16.070 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 16.613 ± 0.104 | - | 16.445 ± 0.173 | - | 16.964 ± 0.438 | 24.742 ± 0.244 | 24.488 ± 20.521 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.377 ± 0.133 | - | 1.170 ± 0.171 | - | 1.309 ± 0.114 | 20.367 ± 0.448 | 2.697 ± 0.040 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.425 ± 0.031 | - | 0.402 ± 0.070 | - | 1.394 ± 0.092 | 12.684 ± 0.859 | 2.730 ± 0.009 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 15.974 ± 0.382 | - | 16.551 ± 0.246 | - | 20.537 ± 0.136 | 20.021 ± 0.140 | 21.279 ± 1.233 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 18.360 ± 3.149 | - | 18.443 ± 0.176 | - | 16.450 ± 0.112 | 20.838 ± 0.562 | 19.751 ± 2.085 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 16.074 ± 0.327 | - | 16.728 ± 0.456 | - | 20.624 ± 0.281 | 19.883 ± 0.068 | 19.401 ± 0.268 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 18.825 ± 0.256 | - | 18.586 ± 0.060 | - | 16.664 ± 0.463 | 21.409 ± 0.507 | 19.569 ± 0.256 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 1.084 ± 0.011 | 1.120 ± 0.018 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 22.926 ± 0.752 | 21.028 ± 0.031 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.991 ± 0.006 | 0.998 ± 0.012 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 13.725 ± 0.734 | 15.395 ± 44.619 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 1.081 ± 0.005 | 1.120 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 21.882 ± 0.227 | 22.299 ± 0.287 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.998 ± 0.003 | 0.975 ± 0.005 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 13.736 ± 0.636 | 14.139 ± 0.821 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 22.153 ± 0.538 | - | 19.128 ± 0.271 | - | 25.310 ± 0.310 | 22.228 ± 0.452 | 20.926 ± 0.280 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 16.570 ± 0.069 | - | 11.195 ± 0.132 | - | 11.218 ± 0.122 | 14.166 ± 0.179 | 12.729 ± 1.626 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 53.987 ± 0.663 | 53.979 ± 1.653 | - | 60.899 ± 0.479 | 62.929 ± 0.446 | 64.351 ± 3.139 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 53.277 ± 0.466 | 53.270 ± 0.669 | - | 38.700 ± 0.526 | 52.167 ± 2.638 | 53.845 ± 7.831 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 35.104 ± 0.478 | - | 35.578 ± 0.578 | - | 30.195 ± 0.315 | 129.728 ± 3.650 | 29.917 ± 0.561 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 18.429 ± 0.339 | - | 18.836 ± 0.432 | - | 25.367 ± 2.955 | 116.623 ± 22.098 | 18.653 ± 0.328 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.139 ± 0.000 | 0.140 ± 0.002 | 0.140 ± 0.002 | 1 | 0.155 ± 0.031 | 0.037 ± 0.006 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 2.211 ± 0.007 | 2.220 ± 0.010 | 2.221 ± 0.007 | 1 | 2.440 ± 0.046 | 1.237 ± 0.013 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.081 ± 0.006 | 0.083 ± 0.001 | 1 | 0.077 ± 0.003 | 0.082 ± 0.032 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.908 ± 0.140 | 0.905 ± 0.003 | 0.916 ± 0.004 | 1 | 1.012 ± 0.017 | 0.265 ± 0.179 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.078 ± 0.001 | 0.079 ± 0.001 | 0.080 ± 0.001 | 1 | 0.134 ± 0.006 | 0.232 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.240 ± 0.002 | 1.258 ± 0.003 | 1.252 ± 0.005 | 1 | 1.779 ± 0.006 | 2.653 ± 0.083 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.000 | 0.050 ± 0.000 | 1 | 0.088 ± 0.005 | 0.162 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.574 ± 0.004 | 0.572 ± 0.004 | 0.581 ± 0.001 | 1 | 0.718 ± 0.009 | 1.099 ± 0.054 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.197 ± 0.001 | 0.197 ± 0.001 | 0.197 ± 0.005 | 1 | 0.282 ± 0.002 | 0.186 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 3.138 ± 0.018 | 3.135 ± 0.025 | 3.134 ± 0.005 | 1 | 4.432 ± 0.010 | 1.817 ± 0.025 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.086 ± 0.000 | 0.086 ± 0.000 | 0.089 ± 0.000 | 1 | 0.107 ± 0.008 | 0.140 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 1.189 ± 0.004 | 1.187 ± 0.002 | 1.202 ± 0.021 | 1 | 1.529 ± 0.010 | 0.961 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.043 ± 0.001 | 0.043 ± 0.000 | 0.129 ± 0.003 | 11 | 0.159 ± 0.003 | 0.183 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.473 ± 0.004 | 0.479 ± 0.005 | 0.736 ± 0.060 | 11 | 1.768 ± 0.015 | 1.903 ± 0.067 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.047 ± 0.000 | 0.197 ± 0.005 | 11 | 0.068 ± 0.001 | 0.182 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.184 ± 0.004 | 0.180 ± 0.004 | 0.661 ± 0.023 | 11 | 0.370 ± 0.001 | 1.149 ± 0.061 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.032 ± 0.003 | 0.031 ± 0.002 | 0.066 ± 0.002 | 11 | 0.209 ± 0.001 | 0.184 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.577 ± 0.016 | 0.607 ± 0.040 | 0.699 ± 0.050 | 11 | 2.554 ± 0.053 | 1.988 ± 0.047 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.048 ± 0.007 | 0.046 ± 0.004 | 0.154 ± 0.004 | 11 | 0.160 ± 0.001 | 0.180 ± 0.020 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.323 ± 0.012 | 0.325 ± 0.010 | 0.467 ± 0.041 | 11 | 1.613 ± 0.022 | 1.194 ± 0.040 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.114 ± 0.000 | 0.115 ± 0.002 | 0.195 ± 0.001 | 10 | 0.132 ± 0.001 | 0.245 ± 0.014 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.356 ± 0.007 | 1.355 ± 0.009 | 1.602 ± 0.059 | 10 | 2.031 ± 0.034 | 2.264 ± 0.022 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.068 ± 0.001 | 0.069 ± 0.019 | 0.253 ± 0.004 | 10 | 0.063 ± 0.001 | 0.211 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.635 ± 0.001 | 0.635 ± 0.002 | 0.995 ± 0.096 | 10 | 0.501 ± 0.008 | 1.395 ± 0.029 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.087 ± 0.001 | 0.086 ± 0.001 | 0.135 ± 0.003 | 10 | 0.136 ± 0.007 | 0.213 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.433 ± 0.013 | 1.433 ± 0.007 | 1.694 ± 0.043 | 10 | 2.292 ± 0.020 | 2.306 ± 0.010 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.066 ± 0.004 | 0.065 ± 0.002 | 0.214 ± 0.006 | 10 | 0.127 ± 0.018 | 0.198 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.724 ± 0.017 | 0.733 ± 0.012 | 1.017 ± 0.040 | 10 | 0.759 ± 0.032 | 1.367 ± 0.012 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.203 ± 0.001 | 0.202 ± 0.001 | 0.237 ± 0.002 | 13 | unsupported | 0.266 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.899 ± 0.008 | 2.902 ± 0.013 | 2.065 ± 0.076 | 13 | unsupported | 3.251 ± 0.050 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.112 ± 0.001 | 0.113 ± 0.001 | 0.316 ± 0.006 | 13 | unsupported | 0.244 ± 0.010 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.429 ± 0.013 | 1.426 ± 0.014 | 1.495 ± 0.081 | 13 | unsupported | 1.887 ± 0.052 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.182 ± 0.002 | 0.182 ± 0.001 | 0.174 ± 0.007 | 13 | unsupported | 0.248 ± 0.024 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.921 ± 0.019 | 2.921 ± 0.005 | 2.176 ± 0.073 | 13 | unsupported | 3.267 ± 0.041 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.115 ± 0.003 | 0.116 ± 0.022 | 0.288 ± 0.010 | 13 | unsupported | 0.223 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.524 ± 0.004 | 1.537 ± 0.051 | 1.393 ± 0.086 | 13 | unsupported | 1.929 ± 0.117 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.017 ± 0.000 | 0.018 ± 0.000 | 0.018 ± 0.003 | 3 | 0.013 ± 0.000 | 0.051 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.111 ± 0.002 | 0.104 ± 0.008 | 0.093 ± 0.003 | 3 | 0.102 ± 0.006 | 0.221 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.031 ± 0.000 | 0.033 ± 0.003 | 0.035 ± 0.002 | 3 | 0.015 ± 0.000 | 0.050 ± 0.010 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.120 ± 0.009 | 0.108 ± 0.005 | 0.110 ± 0.007 | 3 | 0.094 ± 0.052 | 0.214 ± 0.008 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.003 | 3 | 0.015 ± 0.001 | 0.055 ± 0.013 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.104 ± 0.005 | 0.093 ± 0.001 | 0.106 ± 0.007 | 3 | 0.156 ± 0.021 | 0.280 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.030 ± 0.017 | 0.030 ± 0.001 | 3 | 0.016 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.095 ± 0.013 | 0.092 ± 0.028 | 0.091 ± 0.005 | 3 | 0.205 ± 0.005 | 0.275 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.026 ± 0.000 | 0.026 ± 0.000 | 0.066 ± 0.001 | 7 | 0.104 ± 0.004 | 0.190 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.292 ± 0.002 | 0.299 ± 0.014 | 0.401 ± 0.017 | 7 | 1.379 ± 0.019 | 1.716 ± 0.053 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.034 ± 0.000 | 0.034 ± 0.001 | 0.105 ± 0.001 | 7 | 0.095 ± 0.004 | 0.160 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.129 ± 0.021 | 0.123 ± 0.017 | 0.377 ± 0.024 | 7 | 0.298 ± 0.043 | 1.100 ± 0.094 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.019 ± 0.006 | 0.020 ± 0.003 | 0.036 ± 0.001 | 7 | 0.162 ± 0.004 | 0.187 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.412 ± 0.045 | 0.411 ± 0.030 | 0.354 ± 0.038 | 7 | 2.225 ± 0.064 | 1.672 ± 0.035 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.040 ± 0.007 | 0.038 ± 0.005 | 0.081 ± 0.002 | 7 | 0.222 ± 0.003 | 0.150 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.210 ± 0.009 | 0.204 ± 0.038 | 0.255 ± 0.046 | 7 | 1.909 ± 0.125 | 1.115 ± 0.101 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.054 ± 0.001 | 0.055 ± 0.001 | 0.055 ± 0.001 | 1 | 0.117 ± 0.001 | 0.197 ± 0.022 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.854 ± 0.003 | 0.878 ± 0.008 | 0.873 ± 0.007 | 1 | 1.796 ± 0.017 | 1.761 ± 0.064 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.036 ± 0.001 | 0.037 ± 0.001 | 0.039 ± 0.029 | 1 | 0.083 ± 0.002 | 0.147 ± 0.006 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.399 ± 0.001 | 0.400 ± 0.002 | 0.408 ± 0.003 | 1 | 0.683 ± 0.011 | 1.020 ± 0.303 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.056 ± 0.000 | 0.056 ± 0.000 | 0.057 ± 0.001 | 1 | 0.120 ± 0.003 | 0.196 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.884 ± 0.001 | 0.904 ± 0.007 | 0.906 ± 0.008 | 1 | 1.842 ± 0.021 | 1.770 ± 0.013 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.038 ± 0.000 | 0.038 ± 0.000 | 0.041 ± 0.001 | 1 | 0.087 ± 0.003 | 0.137 ± 0.015 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.415 ± 0.001 | 0.415 ± 0.045 | 0.423 ± 0.007 | 1 | 0.742 ± 0.237 | 0.955 ± 0.043 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.062 ± 0.001 | 0.062 ± 0.001 | 0.201 ± 0.002 | 9 | 0.139 ± 0.003 | 0.216 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.921 ± 0.001 | 0.913 ± 0.006 | 1.665 ± 0.060 | 9 | 1.232 ± 0.006 | 2.174 ± 0.083 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.045 ± 0.001 | 0.045 ± 0.000 | 0.247 ± 0.006 | 9 | 0.062 ± 0.001 | 0.205 ± 0.009 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.454 ± 0.003 | 0.438 ± 0.004 | 1.076 ± 0.032 | 9 | 0.585 ± 0.516 | 1.316 ± 0.052 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.066 ± 0.001 | 0.065 ± 0.001 | 0.137 ± 0.005 | 9 | 0.214 ± 0.002 | 0.213 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.144 ± 0.012 | 1.143 ± 0.019 | 1.718 ± 0.050 | 9 | 3.413 ± 0.067 | 2.227 ± 0.045 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.052 ± 0.001 | 0.052 ± 0.002 | 0.212 ± 0.002 | 9 | 0.140 ± 0.001 | 0.190 ± 0.000 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.577 ± 0.006 | 0.568 ± 0.022 | 1.030 ± 0.037 | 9 | 1.561 ± 0.036 | 1.305 ± 0.016 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.195 ± 0.000 | 0.192 ± 0.001 | 0.193 ± 0.001 | 1 | 0.274 ± 0.001 | 0.313 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 3.118 ± 0.010 | 3.057 ± 0.011 | 3.054 ± 0.009 | 1 | 4.301 ± 0.016 | 3.989 ± 0.020 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.085 ± 0.000 | 0.086 ± 0.008 | 0.088 ± 0.001 | 1 | 0.169 ± 0.003 | 0.230 ± 0.023 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 1.173 ± 0.010 | 1.173 ± 0.027 | 1.225 ± 0.516 | 1 | 1.527 ± 0.037 | 2.050 ± 0.038 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.740 ± 0.025 | 0.750 ± 0.004 | 0.735 ± 0.005 | 43 | 0.265 ± 0.002 | 0.243 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 12.229 ± 0.112 | 12.518 ± 0.743 | 12.634 ± 0.231 | 49 | 5.681 ± 0.160 | 2.295 ± 0.044 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.907 ± 0.016 | 0.936 ± 0.129 | 0.887 ± 0.010 | 43 | 0.186 ± 0.002 | 0.150 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 7.606 ± 0.651 | 7.578 ± 0.626 | 7.707 ± 0.598 | 49 | 2.301 ± 0.060 | 1.234 ± 0.037 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.745 ± 0.003 | 0.762 ± 0.011 | 0.748 ± 0.008 | 43 | 0.434 ± 0.002 | 0.356 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 18.032 ± 0.073 | 18.866 ± 0.282 | 18.519 ± 0.387 | 49 | 8.947 ± 0.077 | 3.342 ± 0.031 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.893 ± 0.024 | 0.900 ± 0.039 | 0.888 ± 0.080 | 43 | 0.294 ± 0.003 | 0.212 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 8.886 ± 0.319 | 9.712 ± 1.423 | 9.396 ± 0.698 | 49 | 3.415 ± 0.179 | 1.924 ± 0.025 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 27.285 ± 0.787 | - | unsupported | - | 26.353 ± 0.348 | - | 32.034 ± 0.479 | 37.966 ± 0.352 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 21.326 ± 0.696 | - | unsupported | - | 21.007 ± 2.669 | - | 30.452 ± 0.319 | 22.034 ± 1.091 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 20.514 ± 0.384 | - | unsupported | - | 25.271 ± 0.878 | - | 18.971 ± 0.341 | 20.959 ± 0.643 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 15.110 ± 0.453 | - | unsupported | - | 15.237 ± 0.576 | - | 19.115 ± 0.390 | 14.744 ± 0.374 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 13.472 ± 0.191 | - | unsupported | - | 21.622 ± 0.369 | - | 13.833 ± 0.190 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 15.086 ± 0.634 | - | unsupported | - | 15.456 ± 0.320 | - | 13.193 ± 0.105 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 26.850 ± 1.885 | - | unsupported | - | 26.529 ± 0.195 | - | 31.424 ± 0.478 | 37.434 ± 0.220 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 21.030 ± 0.504 | - | unsupported | - | 21.344 ± 1.289 | - | 30.549 ± 0.647 | 21.347 ± 0.665 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 48.443 ± 0.356 | - | unsupported | - | 50.561 ± 0.868 | - | 48.537 ± 0.243 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 23.038 ± 0.166 | - | unsupported | - | 25.481 ± 2.312 | - | 23.638 ± 0.198 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 48.924 ± 0.927 | - | unsupported | - | 50.159 ± 0.330 | - | 48.140 ± 0.557 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 23.087 ± 0.185 | - | unsupported | - | 24.957 ± 0.333 | - | 23.357 ± 0.147 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 27.836 ± 2.041 | - | unsupported | - | 27.416 ± 0.410 | - | 31.703 ± 0.284 | 38.822 ± 0.630 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 21.204 ± 0.610 | - | unsupported | - | 21.504 ± 0.541 | - | 30.101 ± 0.179 | 21.045 ± 0.459 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 21.927 ± 0.541 | - | unsupported | - | 21.600 ± 0.146 | - | 25.792 ± 0.485 | 27.880 ± 0.267 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 14.828 ± 0.310 | - | unsupported | - | 14.966 ± 0.554 | - | 23.550 ± 0.162 | 14.909 ± 0.639 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.538 ± 0.003 | unsupported | unsupported | - | 0.898 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 9.055 ± 0.058 | unsupported | unsupported | - | 12.997 ± 0.205 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.553 ± 0.007 | unsupported | unsupported | - | 0.574 ± 0.012 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 5.940 ± 0.049 | unsupported | unsupported | - | 6.745 ± 0.072 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 27.824 ± 1.904 | - | unsupported | - | 26.649 ± 0.384 | - | 32.298 ± 0.774 | 38.340 ± 0.594 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 21.022 ± 0.131 | - | unsupported | - | 21.256 ± 0.809 | - | 30.392 ± 0.561 | 21.618 ± 2.021 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 113.819 ± 0.484 | - | 0.001 ± 0.000 | - | 107.930 ± 4.237 | 107.764 ± 0.851 | 132.412 ± 4.673 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 43.758 ± 0.606 | - | 0.002 ± 0.000 | - | 35.764 ± 1.049 | 56.217 ± 0.383 | 130.925 ± 6.338 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 66.916 ± 0.372 | - | 68.051 ± 2.249 | - | 67.665 ± 1.025 | 68.908 ± 0.577 | 77.307 ± 1.474 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 23.070 ± 0.610 | - | 22.524 ± 0.108 | - | 22.954 ± 0.333 | 35.456 ± 1.264 | 79.133 ± 1.868 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 219.447 ± 3.092 | - | 219.636 ± 0.656 | - | 216.597 ± 4.580 | 218.256 ± 1.997 | 250.266 ± 6.291 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 122.612 ± 49.892 | - | 74.262 ± 1.837 | - | 114.799 ± 7.048 | 110.347 ± 1.983 | 249.202 ± 6.147 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 61.281 ± 0.307 | - | 60.969 ± 1.741 | - | 71.459 ± 2.361 | 68.970 ± 0.703 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.508 ± 0.333 | - | 41.011 ± 2.703 | - | 24.284 ± 1.051 | 35.677 ± 1.425 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 136.733 ± 3.863 | - | 0.001 ± 0.000 | - | 124.314 ± 1.711 | 119.079 ± 1.717 | 153.651 ± 10.938 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 41.345 ± 0.223 | - | 0.002 ± 0.000 | - | 40.208 ± 0.820 | 50.171 ± 1.845 | 154.798 ± 16.800 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 86.932 ± 0.842 | - | 0.001 ± 0.000 | - | 77.401 ± 0.891 | 83.466 ± 0.739 | 212.211 ± 8.376 | 127.862 ± 4.241 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 30.664 ± 1.188 | - | 0.002 ± 0.000 | - | 77.957 ± 0.466 | 43.470 ± 0.851 | 214.768 ± 2.035 | 52.821 ± 1.555 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 59.937 ± 1.051 | - | 59.698 ± 0.379 | - | 64.620 ± 0.816 | 64.880 ± 0.440 | 81.302 ± 0.775 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 21.001 ± 0.254 | - | 21.136 ± 0.622 | - | 40.703 ± 6.279 | 33.294 ± 1.223 | 80.390 ± 1.826 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 59.260 ± 0.950 | - | 59.479 ± 0.399 | - | 63.753 ± 0.691 | 64.432 ± 0.931 | 82.030 ± 2.895 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 20.278 ± 0.168 | - | 20.322 ± 0.343 | - | 23.598 ± 17.315 | 32.739 ± 1.554 | 81.074 ± 0.710 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Trace launch counts

Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.

| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.894636 | 493414.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.617177 | 351073.56 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.674104 | 354631.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.820537 | 363783.56 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.732763 | 170797.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.755756 | 172234.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.243267 | 515204.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.982081 | 311380.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.998081 | 312380.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.766605 | 360412.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.684003 | 167750.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.766797 | 172924.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 20.724452 | 1295278.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 20.373065 | 1273316.56 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.481655 | 405103.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.597160 | 412322.50 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 21.629123 | 1351820.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 21.654009 | 1353375.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 10.713297 | 669581.06 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.439518 | 589969.88 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.575391 | 723461.94 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.806831 | 612926.94 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.249785 | 328111.56 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.168282 | 323017.62 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 155.861488 | 9741343.00 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 139.554937 | 8722183.56 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 100.390863 | 6274428.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 101.872652 | 6367040.75 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 20.440561 | 1277535.06 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.265163 | 516572.69 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.520602 | 345037.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 5.563742 | 347733.88 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 224.503679 | 14031479.94 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 90.515208 | 5657200.50 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 64.941146 | 4058821.62 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 64.910027 | 4056876.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.337232 | 1083577.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.914632 | 1119664.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 366.814172 | 22925885.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 336.442953 | 21027684.56 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 15.856937 | 991058.56 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.961913 | 997619.56 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 219.599667 | 13724979.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 246.321534 | 15395095.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.298630 | 1081164.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.922857 | 1120178.56 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 350.117227 | 21882326.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 356.787168 | 22299198.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 15.975208 | 998450.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.599886 | 974992.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 219.777717 | 13736107.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 226.219621 | 14138726.31 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.366843 | 36981.92 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.911011 | 154859.55 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.870454 | 138600.84 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.960161 | 140002.52 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.966974 | 140108.97 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.898649 | 1237331.12 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.521959 | 2440244.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.688485 | 2211060.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.758706 | 2219838.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.765029 | 2220628.62 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.244466 | 81944.78 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.919616 | 76869.00 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.157944 | 80592.88 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.166440 | 80725.62 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.324145 | 83189.77 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.123585 | 265448.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.094245 | 1011780.63 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.263780 | 907972.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.241999 | 905249.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.331436 | 916429.50 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.877781 | 232465.33 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.602414 | 134412.72 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.003304 | 78176.62 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.072413 | 79256.45 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.113410 | 79897.03 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.222109 | 2652763.62 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.230145 | 1778768.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.922473 | 1240309.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.061483 | 1257685.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.014155 | 1251769.38 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.380792 | 162199.88 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.654478 | 88351.22 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.014095 | 47095.23 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.042509 | 47539.20 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.177802 | 49653.16 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.795412 | 1099426.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.746575 | 718321.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.588074 | 573509.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.577143 | 572142.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.645330 | 580666.25 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.883927 | 185686.36 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.065045 | 282266.33 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.586591 | 196665.48 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.635884 | 197435.69 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.623300 | 197239.06 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.537137 | 1817142.12 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.454628 | 4431828.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.100725 | 3137590.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.076930 | 3134616.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 25.075938 | 3134492.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.985427 | 140397.30 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.874657 | 107416.52 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.483523 | 85680.05 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.512076 | 86126.19 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.694036 | 88969.31 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.691731 | 961466.38 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.229146 | 1528643.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.515672 | 1189459.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.499823 | 1187477.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.616101 | 1202012.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.725230 | 183206.72 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.202435 | 159413.05 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.779618 | 43431.53 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.783094 | 43485.84 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.282477 | 129413.70 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.227527 | 1903440.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.143192 | 1767899.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.783192 | 472899.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.831413 | 478926.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.887477 | 735934.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.665851 | 182278.92 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.344022 | 67875.34 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.996663 | 46822.86 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.012934 | 47077.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 12.638221 | 197472.20 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.195152 | 1149394.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.962349 | 370293.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.471593 | 183949.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.442178 | 180272.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.288975 | 661121.88 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.748564 | 183571.31 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.369336 | 208895.88 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.062036 | 32219.31 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.981425 | 30959.77 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.252622 | 66447.22 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.904733 | 1988091.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.430974 | 2553871.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.613886 | 576735.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.855407 | 606925.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.589209 | 698651.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.551347 | 180489.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.212639 | 159572.48 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.062176 | 47846.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.942963 | 45983.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.851400 | 153928.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.552972 | 1194121.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.905681 | 1613210.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.584666 | 323083.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.597901 | 324737.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.735168 | 466896.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.672446 | 244881.97 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.445551 | 131961.73 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.308123 | 114189.42 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.328421 | 114506.58 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.469242 | 194831.91 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.112188 | 2264023.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.245832 | 2030729.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.848766 | 1356095.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.837184 | 1354648.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.814711 | 1601838.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.478545 | 210602.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.032158 | 63002.47 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.336778 | 67762.16 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.400478 | 68757.47 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 16.204550 | 253196.09 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.159235 | 1394904.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.009958 | 501244.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.079784 | 634973.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.082489 | 635311.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.961574 | 995196.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.636703 | 213073.48 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.720725 | 136261.33 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.574091 | 87095.17 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.527274 | 86363.66 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.664980 | 135390.31 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.451202 | 2306400.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.339545 | 2292443.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.465859 | 1433232.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.460279 | 1432534.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.552761 | 1694095.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.689081 | 198266.89 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.156129 | 127439.52 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.240989 | 66265.45 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.158365 | 64974.45 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 13.685609 | 213837.64 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.934394 | 1366799.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.073787 | 759223.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.792416 | 724052.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.865373 | 733171.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.137163 | 1017145.37 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.033690 | 266151.41 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.972473 | 202694.89 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.956443 | 202444.42 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 15.159221 | 236862.83 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.009857 | 3251232.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.192567 | 2899070.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.212965 | 2901620.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 16.523937 | 2065492.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.644199 | 244440.61 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.197829 | 112466.08 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.208288 | 112629.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 20.225618 | 316025.28 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.094683 | 1886835.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 11.435314 | 1429414.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 11.405728 | 1425716.00 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.962730 | 1495341.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.880525 | 248133.20 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.670970 | 182358.91 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.649780 | 182027.81 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.137392 | 174021.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.138177 | 3267272.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.371091 | 2921386.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.370183 | 2921272.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.408426 | 2176053.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.290771 | 223293.30 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.384928 | 115389.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.396419 | 115569.05 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 18.404702 | 287573.47 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.429139 | 1928642.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 12.194995 | 1524374.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.292077 | 1536509.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.142426 | 1392803.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.284818 | 51325.28 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.852163 | 13315.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.083435 | 16928.67 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.124252 | 17566.44 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.163105 | 18173.52 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.766793 | 220849.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.818243 | 102280.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.887530 | 110941.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.828780 | 103597.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.741195 | 92649.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.225161 | 50393.14 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.943752 | 14746.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.986784 | 31043.50 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.110896 | 32982.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.250278 | 35160.59 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.713994 | 214249.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.752808 | 94101.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.958243 | 119780.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.861241 | 107655.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.877081 | 109635.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.529084 | 55141.94 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.942232 | 14722.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.719325 | 11239.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.786410 | 12287.66 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.812689 | 12698.27 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.239856 | 279982.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.245404 | 155675.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.835643 | 104455.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.742168 | 92771.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.850861 | 106357.62 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.367029 | 36984.83 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.015967 | 15874.48 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.771532 | 27680.19 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.927955 | 30124.30 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.914119 | 29908.11 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.201897 | 275237.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.641189 | 205148.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.756005 | 94500.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.735766 | 91970.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.725177 | 90647.12 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.180050 | 190313.28 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.628934 | 103577.09 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.691653 | 26432.08 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.660785 | 25949.77 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.192139 | 65502.17 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.728506 | 1716063.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.035668 | 1379458.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.333393 | 291674.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.391041 | 298880.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.206806 | 400850.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.255658 | 160244.66 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.067676 | 94807.44 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.201968 | 34405.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.196927 | 34326.98 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.708423 | 104819.11 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.797585 | 1099698.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.382329 | 297791.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.035467 | 129433.37 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.986305 | 123288.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.019238 | 377404.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.962413 | 186912.70 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.338069 | 161532.33 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.218759 | 19043.11 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.249246 | 19519.47 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.301203 | 35956.30 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.378902 | 1672362.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.801587 | 2225198.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.296233 | 412029.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.284099 | 410512.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.834399 | 354299.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.595705 | 149932.89 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.194191 | 221784.23 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.545589 | 39774.83 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.447807 | 38246.98 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.164496 | 80695.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.923615 | 1115451.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.275587 | 1909448.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.677759 | 209719.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.632224 | 204028.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.040237 | 255029.62 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.603030 | 196922.34 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.461420 | 116584.69 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.440924 | 53764.44 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.493732 | 54589.56 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.536201 | 55253.14 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.088258 | 1761032.25 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.367071 | 1795883.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.835702 | 854462.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.026669 | 878333.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.986243 | 873280.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.431996 | 147374.94 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.308763 | 82949.42 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.312173 | 36127.70 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.372385 | 37068.52 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.504773 | 39137.08 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.161843 | 1020230.37 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.465991 | 683248.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.190068 | 398758.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.197081 | 399635.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.267774 | 408471.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.556965 | 196202.58 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.704485 | 120382.58 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.580234 | 55941.16 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.579261 | 55925.95 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.653891 | 57092.05 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.157678 | 1769709.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.736072 | 1842009.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.070401 | 883800.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.232774 | 904096.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.250477 | 906309.62 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.754630 | 136791.09 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.548260 | 86691.56 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.401190 | 37518.59 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.435213 | 38050.20 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.600723 | 40636.30 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.643140 | 955392.50 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.937743 | 742217.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.318579 | 414822.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.321434 | 415179.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.380164 | 422520.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.843208 | 216300.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.886465 | 138851.02 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.986593 | 62290.52 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.959413 | 61865.83 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.860083 | 200938.80 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.390519 | 2173814.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.857030 | 1232128.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.370011 | 921251.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.307344 | 913418.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.323373 | 1665421.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.151204 | 205487.56 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.943003 | 61609.42 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.902598 | 45353.09 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.907737 | 45433.39 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.818848 | 247169.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.527072 | 1315884.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.683517 | 585439.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.630332 | 453791.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.500600 | 437575.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.608335 | 1076041.88 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.601444 | 212522.56 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.700946 | 214077.28 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.237703 | 66214.11 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.176308 | 65254.81 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.749277 | 136707.45 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.812608 | 2226576.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 27.303611 | 3412951.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.154527 | 1144315.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.140261 | 1142532.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.741705 | 1717713.12 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.185221 | 190394.08 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.957615 | 139962.73 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.335878 | 52123.09 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.334725 | 52105.08 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 13.544625 | 211634.77 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.436153 | 1304519.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.487970 | 1560996.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.613161 | 576645.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.544551 | 568068.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.243452 | 1030431.50 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.031461 | 312991.58 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.556094 | 274313.97 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.508466 | 195444.78 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.316497 | 192445.27 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.356622 | 193072.22 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 31.913710 | 3989213.75 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.405076 | 4300634.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 24.943290 | 3117911.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.459926 | 3057490.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.434669 | 3054333.62 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.731523 | 230180.05 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.829040 | 169203.75 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.423371 | 84740.17 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.518478 | 86226.22 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.663620 | 88494.06 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.402494 | 2050311.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.218837 | 1527354.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.387463 | 1173432.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.385740 | 1173217.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.802218 | 1225277.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.526323 | 242598.80 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.991869 | 265497.95 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.366148 | 740096.06 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 47.999872 | 749998.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 47.008800 | 734512.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.361133 | 2295141.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.447848 | 5680981.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 97.834599 | 12229324.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 100.140280 | 12517535.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 101.071521 | 12633940.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.623508 | 150367.31 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.889842 | 185778.78 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 58.071070 | 907360.47 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 59.932161 | 936440.02 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 56.776810 | 887137.66 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.868712 | 1233589.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.406002 | 2300750.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 60.847077 | 7605884.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 60.625823 | 7578227.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 61.656562 | 7707070.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 22.785638 | 356025.59 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 27.755173 | 433674.58 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.682290 | 745035.78 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 48.797835 | 762466.17 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 47.863958 | 747874.34 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.734431 | 3341803.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 71.575390 | 8946923.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 144.258844 | 18032355.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 150.924305 | 18865538.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 148.152673 | 18519084.12 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.583771 | 212246.42 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 18.841811 | 294403.30 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 57.131355 | 892677.42 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 57.597357 | 899958.70 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 56.851030 | 888297.34 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.389805 | 1923725.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 27.322785 | 3415348.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 71.088831 | 8886103.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 77.696747 | 9712093.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 75.165972 | 9395746.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.372104 | 898256.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.610477 | 538154.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 207.949324 | 12996832.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 144.880721 | 9055045.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.176745 | 573546.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 8.850027 | 553126.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 107.925076 | 6745317.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 95.043748 | 5940234.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.024215 | 1513.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002605 | 162.81 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023824 | 1489.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002515 | 157.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000230 | 14.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022332 | 1395.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007394 | 462.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000140 | 8.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.022242 | 1390.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007904 | 494.00 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.023003 | 1437.69 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006763 | 422.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.023203 | 1450.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.007033 | 439.56 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000101 | 6.31 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.021480 | 1342.50 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003437 | 214.81 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020508 | 1281.75 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003457 | 216.06 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 24.155 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 11.333 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.3x faster than the slowest successful cell (`julia-base`, 7.619 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 17.7x faster than the slowest successful cell (`julia-base`, 7.619 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`julia-base`, 7.619 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 14.0x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 21.7x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 18.2x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 6.801 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 16.6x faster than the slowest successful cell (`julia-base`, 8.449 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 27.0x faster than the slowest successful cell (`julia-base`, 8.449 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`julia-base`, 8.449 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`julia-base`, 8.449 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6405.3x faster than the slowest successful cell (`julia-base`, 9.429 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.0x faster than the slowest successful cell (`julia-base`, 8.997 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 8.997 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`julia-base`, 8.997 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3956.7x faster than the slowest successful cell (`julia-base`, 8.997 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.015 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x8x8`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.015 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 15.6x faster than the slowest successful cell (`jax-cpu`, 20.367 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`jax-cpu`, 20.367 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`jax-cpu`, 20.367 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 29.8x faster than the slowest successful cell (`jax-cpu`, 12.684 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 31.6x faster than the slowest successful cell (`jax-cpu`, 12.684 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 91761.6x faster than the slowest successful cell (`julia-base`, 132.412 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 58869.0x faster than the slowest successful cell (`julia-base`, 130.925 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 106554.0x faster than the slowest successful cell (`julia-base`, 153.651 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 69572.1x faster than the slowest successful cell (`julia-base`, 154.798 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 164123.0x faster than the slowest successful cell (`julia-base`, 212.211 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 110534.4x faster than the slowest successful cell (`julia-base`, 214.768 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 99.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 154.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 179.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 120.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 223.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 183.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11392.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 113.9x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 7374.2 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 18.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 186026.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1860.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 120699.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 301.7x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 186155.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1861.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 120645.1 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 301.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 103803.3 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1038.0x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 69077.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 172.7x faster than the bound.
