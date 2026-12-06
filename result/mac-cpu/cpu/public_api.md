# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/mac-cpu/cpu/public_api/20261206_182755/run.yaml`
- Timestamp: `2026-12-06T18:27:55.416075+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/mac-cpu/cpu/public_api/20261206_182755`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.2-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- CSV: `data/results/mac-cpu/cpu/public_api/20261206_182755/cpu_public_api_t1_20261206_182755.csv`
- CSV: `data/results/mac-cpu/cpu/public_api/20261206_182755/cpu_public_api_t4_20261206_182755.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 5.283 ± 0.463 | - | 5.347 ± 0.344 | 4.179 ± 0.470 | 1.648 ± 0.083 | 9.415 ± 2.438 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 4.428 ± 0.698 | - | 4.521 ± 1.111 | 3.692 ± 0.114 | 1.387 ± 0.067 | 94.276 ± 8.193 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 13.052 ± 3.589 | - | 16.933 ± 8.830 | 12.461 ± 1.500 | 10.999 ± 1.139 | 15.759 ± 5.314 | 27.517 ± 6.165 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 13.240 ± 1.043 | - | 13.603 ± 0.671 | 10.674 ± 0.575 | 18.212 ± 4.744 | 10.032 ± 1.151 | 16.222 ± 5.496 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 60.258 ± 32.128 | - | 49.716 ± 13.141 | 26.617 ± 11.446 | 44.991 ± 20.722 | 64.571 ± 2.084 | 67.287 ± 24.841 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 25.973 ± 1.744 | - | 27.738 ± 4.310 | 9.066 ± 0.123 | 35.126 ± 5.033 | 47.855 ± 1.835 | 21.250 ± 4.711 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 68.381 ± 1.643 | - | 81.201 ± 15.737 | 13.613 ± 4.715 | 68.266 ± 15.339 | 72.995 ± 15.700 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 40.638 ± 4.580 | - | 42.251 ± 9.061 | 10.109 ± 1.038 | 24.988 ± 3.812 | 74.846 ± 16.756 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 83.748 ± 20.589 | - | unsupported | 12.035 ± 0.972 | 59.986 ± 3.415 | 69.238 ± 8.340 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 41.845 ± 6.633 | - | unsupported | 11.549 ± 1.598 | 28.298 ± 6.928 | 88.599 ± 27.306 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.038 ± 0.319 | - | 7.529 ± 0.801 | 12.291 ± 2.320 | 20.813 ± 0.621 | 14.274 ± 3.440 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 13.329 ± 2.611 | - | 12.459 ± 1.020 | 10.795 ± 0.117 | 22.014 ± 3.792 | 486.704 ± 34.778 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 35.452 ± 2.866 | - | 35.444 ± 1.575 | 43.758 ± 7.429 | 69.853 ± 4.997 | 64.822 ± 8.822 | 56.713 ± 27.106 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 21.318 ± 3.976 | - | 20.674 ± 3.129 | 13.061 ± 0.484 | 26.203 ± 11.787 | 50.285 ± 3.564 | 19.527 ± 1.488 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 52.898 ± 7.716 | - | 49.141 ± 6.451 | 53.691 ± 10.624 | 127.174 ± 21.600 | 127.071 ± 65.179 | 93.923 ± 137.111 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 31.863 ± 4.440 | - | 36.073 ± 9.984 | 22.348 ± 6.866 | 42.560 ± 14.992 | 75.603 ± 6.876 | 50.922 ± 7.527 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 18.789 ± 4.835 | - | 25.741 ± 12.088 | 12.643 ± 2.995 | 17.813 ± 7.988 | 18.114 ± 3.684 | 12.080 ± 20.356 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 10.209 ± 1.370 | - | 10.681 ± 1.733 | 8.344 ± 0.539 | 12.903 ± 1.775 | 10.798 ± 2.298 | 9.813 ± 0.535 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.512 ± 0.168 | - | 7.454 ± 0.432 | 6.696 ± 0.622 | 5.435 ± 0.932 | 10.293 ± 0.182 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.073 ± 0.042 | - | 8.254 ± 0.684 | 3.155 ± 0.745 | 3.261 ± 0.377 | 10.058 ± 0.957 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 9.607 ± 0.543 | - | 9.305 ± 0.526 | 7.518 ± 0.261 | 6.936 ± 0.057 | 12.835 ± 5.579 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 8.382 ± 1.012 | - | 8.172 ± 0.841 | 7.434 ± 0.435 | 7.267 ± 0.513 | 198.161 ± 41.804 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 5.958 ± 0.791 | - | 6.542 ± 0.273 | 5.475 ± 0.704 | 2.711 ± 0.171 | 11.996 ± 3.803 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 6.640 ± 1.084 | - | 5.885 ± 0.644 | 5.641 ± 0.428 | 2.648 ± 2.626 | 155.362 ± 21.737 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 8.042 ± 0.620 | - | 8.059 ± 0.335 | 7.561 ± 0.482 | 7.888 ± 0.186 | 10.787 ± 3.640 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 9.955 ± 1.144 | - | 9.696 ± 0.498 | 7.581 ± 0.487 | 6.978 ± 0.250 | 639.586 ± 42.048 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 80.837 ± 15.670 | - | 71.010 ± 14.124 | 12.066 ± 0.422 | 66.936 ± 16.649 | 75.296 ± 6.259 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 31.432 ± 1.448 | - | 33.648 ± 7.631 | 11.272 ± 0.908 | 22.822 ± 8.861 | 42.919 ± 7.219 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 75.430 ± 8.360 | - | unsupported | 10.484 ± 1.237 | 55.419 ± 5.425 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 29.273 ± 7.115 | - | unsupported | 11.478 ± 0.726 | 30.584 ± 3.121 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 15.478 ± 3.541 | - | 15.882 ± 2.061 | 12.458 ± 2.871 | 18.830 ± 13.316 | 16.194 ± 2.579 | 26.275 ± 22.942 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 14.726 ± 0.730 | - | 15.507 ± 3.009 | 19.678 ± 4.612 | 11.142 ± 0.750 | 19.359 ± 21.212 | 15.934 ± 4.099 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 39.267 ± 6.022 | - | 29.220 ± 5.987 | 19.866 ± 2.196 | 27.764 ± 2.049 | 25.437 ± 4.888 | 38.647 ± 132.327 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 26.819 ± 2.520 | - | 21.532 ± 4.317 | 20.634 ± 2.708 | 24.295 ± 0.990 | 29.815 ± 8.521 | 22.794 ± 5.867 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 30.868 ± 26.295 | - | 66.936 ± 13.104 | 44.823 ± 1.033 | 32.781 ± 4.890 | 80.250 ± 13.235 | 79.568 ± 21.741 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 26.084 ± 8.622 | - | 42.985 ± 10.395 | 26.078 ± 7.187 | 24.366 ± 4.166 | 54.217 ± 3.246 | 28.562 ± 7.779 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 7.029 ± 1.075 | - | 9.355 ± 2.016 | 8.699 ± 5.510 | 10.292 ± 1.014 | 8.017 ± 1.796 | 9.987 ± 1.795 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.305 ± 2.873 | - | 9.119 ± 2.583 | 7.433 ± 1.227 | 10.211 ± 1.444 | 7.024 ± 1.832 | 7.272 ± 0.915 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 23.837 ± 4.161 | - | 18.387 ± 5.706 | 18.117 ± 12.123 | 16.359 ± 3.246 | 20.410 ± 2.905 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 14.333 ± 1.563 | - | 13.739 ± 0.842 | 23.093 ± 1.637 | 12.945 ± 0.935 | 18.377 ± 3.028 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 61.105 ± 24.067 | - | 51.942 ± 23.579 | 37.956 ± 8.218 | 28.539 ± 1.313 | 37.170 ± 9.365 | 46.176 ± 11.139 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 20.003 ± 4.285 | - | 18.836 ± 5.380 | 20.105 ± 4.344 | 25.855 ± 10.824 | 43.906 ± 8.049 | 26.206 ± 6.356 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 27.968 ± 11.438 | - | 24.285 ± 1.760 | 20.039 ± 3.365 | 26.710 ± 2.046 | 19.316 ± 1.893 | 22.094 ± 32.056 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 22.214 ± 1.559 | - | 28.987 ± 15.764 | 28.948 ± 5.252 | 23.439 ± 0.270 | 33.683 ± 12.713 | 27.752 ± 13.873 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 25.546 ± 9.751 | - | 17.438 ± 0.290 | 31.788 ± 5.997 | 19.252 ± 3.278 | 38.718 ± 1.247 | 54.215 ± 19.444 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 14.710 ± 3.605 | - | 12.942 ± 2.727 | 16.813 ± 3.506 | 19.762 ± 7.094 | 41.637 ± 8.482 | 18.416 ± 4.534 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 36.722 ± 10.131 | - | 28.043 ± 5.560 | 29.851 ± 3.809 | 22.756 ± 6.442 | 31.345 ± 12.020 | 44.474 ± 29.146 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 17.059 ± 8.129 | - | 22.806 ± 2.382 | 17.704 ± 6.165 | 13.395 ± 2.290 | 27.915 ± 1.682 | 13.462 ± 4.789 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 55.408 ± 16.742 | - | 40.548 ± 12.373 | 54.799 ± 13.485 | 27.397 ± 1.591 | 62.595 ± 31.353 | 57.555 ± 17.490 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 19.493 ± 3.472 | - | 20.584 ± 4.083 | 22.901 ± 2.855 | 22.772 ± 6.041 | 45.037 ± 5.087 | 23.022 ± 3.350 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 17.793 ± 3.199 | - | 15.721 ± 3.808 | 23.183 ± 2.452 | 24.013 ± 20.367 | 27.748 ± 8.674 | 40.184 ± 9.158 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 14.465 ± 4.819 | - | 16.780 ± 5.151 | 15.148 ± 2.712 | 15.240 ± 3.096 | 25.934 ± 3.702 | 11.325 ± 4.028 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.307 ± 0.030 | 0.338 ± 0.099 | unsupported | unsupported | 0.321 ± 0.031 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.346 ± 0.094 | 0.432 ± 0.156 | unsupported | unsupported | 0.469 ± 0.212 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 35.698 ± 17.456 | - | 27.931 ± 10.289 | 18.001 ± 2.374 | 28.640 ± 3.995 | 23.108 ± 2.846 | 27.142 ± 19.845 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 21.038 ± 2.572 | - | 22.342 ± 4.046 | 25.187 ± 3.919 | 21.938 ± 0.856 | 28.382 ± 15.298 | 29.377 ± 5.008 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 25.872 ± 10.680 | - | 30.566 ± 14.033 | 21.174 ± 3.784 | 30.049 ± 6.249 | 22.340 ± 5.972 | 24.692 ± 7.702 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 21.562 ± 2.068 | - | 20.241 ± 1.320 | 26.742 ± 2.171 | 23.467 ± 0.615 | 30.908 ± 6.954 | 23.687 ± 3.489 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 39.667 ± 12.550 | - | 29.919 ± 5.316 | 18.563 ± 0.560 | 27.741 ± 2.335 | 22.049 ± 3.770 | 22.634 ± 15.993 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 21.931 ± 5.512 | - | 19.996 ± 1.564 | 22.292 ± 2.654 | 23.803 ± 0.579 | 23.255 ± 10.015 | 29.489 ± 9.640 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 14.713 ± 1.179 | - | 14.571 ± 1.165 | 13.496 ± 2.521 | 18.777 ± 5.416 | 14.867 ± 2.268 | 17.476 ± 14.374 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 15.093 ± 2.502 | - | 12.909 ± 2.015 | 15.969 ± 1.613 | 11.023 ± 0.340 | 30.412 ± 31.299 | 21.824 ± 8.447 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 39.543 ± 7.870 | - | 40.861 ± 6.515 | 74.773 ± 14.033 | 54.589 ± 9.219 | 115.205 ± 8.178 | 112.713 ± 37.208 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.797 ± 4.778 | - | 26.418 ± 3.512 | 37.864 ± 6.388 | 27.488 ± 5.843 | 114.695 ± 15.430 | 41.858 ± 4.863 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 8.019 ± 1.095 | - | 8.232 ± 0.787 | 13.890 ± 4.977 | 25.899 ± 8.521 | 9.749 ± 4.712 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 8.020 ± 0.808 | - | 8.327 ± 3.612 | 6.904 ± 0.248 | 16.790 ± 2.290 | 7.332 ± 2.003 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.100 ± 0.189 | - | 1.214 ± 0.208 | 17.706 ± 2.439 | 2.813 ± 0.247 | 0.878 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.837 ± 0.228 | - | 1.263 ± 0.717 | 13.846 ± 3.543 | 2.298 ± 0.811 | 0.877 ± 0.064 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 0.953 ± 0.044 | - | 1.014 ± 0.725 | 1.844 ± 0.345 | 1.333 ± 0.239 | 0.983 ± 0.111 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 2.726 ± 1.046 | - | 2.982 ± 0.797 | 1.092 ± 0.138 | 1.384 ± 0.766 | 0.896 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 8.642 ± 0.100 | - | 9.476 ± 0.733 | 13.600 ± 0.712 | 24.616 ± 3.328 | 10.941 ± 4.613 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 7.805 ± 1.027 | - | 7.961 ± 1.210 | 8.080 ± 2.273 | 17.413 ± 3.854 | 7.710 ± 1.782 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.037 ± 0.318 | - | 1.163 ± 0.316 | 15.723 ± 2.299 | 2.860 ± 0.456 | 0.879 ± 0.834 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.933 ± 0.381 | - | 0.972 ± 0.095 | 14.822 ± 1.732 | 3.291 ± 1.377 | 0.979 ± 0.037 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 6.496 ± 3.639 | - | 4.064 ± 3.795 | 8.051 ± 0.352 | 5.210 ± 1.730 | 4.491 ± 2.750 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 8.399 ± 1.969 | - | 8.456 ± 2.183 | 4.084 ± 0.267 | 5.529 ± 1.252 | 3.608 ± 0.213 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 11.395 ± 4.984 | - | 13.989 ± 6.234 | 8.499 ± 4.085 | 44.137 ± 3.026 | 11.604 ± 8.934 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 9.739 ± 8.360 | - | 7.258 ± 2.140 | 6.542 ± 1.011 | 27.496 ± 3.723 | 7.966 ± 1.682 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.401 ± 0.295 | - | 1.084 ± 0.179 | 4.125 ± 0.247 | 3.839 ± 0.744 | 1.075 ± 0.599 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.904 ± 0.494 | - | 1.143 ± 0.280 | 5.673 ± 1.221 | 2.274 ± 1.931 | 0.781 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.176 ± 1.021 | - | 0.944 ± 0.127 | 0.701 ± 0.062 | 1.649 ± 0.400 | 0.921 ± 0.087 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 2.388 ± 1.001 | - | 2.150 ± 1.436 | 2.397 ± 1.439 | 1.353 ± 0.884 | 0.788 ± 0.093 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 13.061 ± 3.078 | - | 9.063 ± 1.488 | 7.037 ± 1.830 | 40.955 ± 8.205 | 9.198 ± 6.231 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 13.039 ± 5.908 | - | 8.972 ± 1.894 | 6.652 ± 0.867 | 20.052 ± 3.093 | 7.804 ± 1.894 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.956 ± 0.216 | - | 0.887 ± 0.095 | 4.615 ± 0.381 | 3.119 ± 1.630 | 1.533 ± 1.026 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 1.252 ± 0.293 | - | 0.966 ± 0.111 | 3.201 ± 0.173 | 3.673 ± 1.360 | 0.769 ± 0.017 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.090 ± 1.431 | - | 1.045 ± 1.046 | 0.707 ± 0.234 | 1.566 ± 0.612 | 1.300 ± 1.539 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 2.673 ± 1.148 | - | 2.463 ± 1.353 | 0.962 ± 0.075 | 1.814 ± 0.200 | 1.078 ± 0.164 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.250 ± 0.264 | 1.010 ± 0.265 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 1.068 ± 0.070 | 1.172 ± 0.110 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 51.524 ± 13.458 | - | 35.029 ± 6.851 | 37.128 ± 5.781 | 42.583 ± 2.589 | 34.230 ± 24.883 | 41.129 ± 50.591 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 20.347 ± 4.868 | - | 16.206 ± 2.204 | 34.123 ± 3.406 | 27.918 ± 6.640 | 68.242 ± 78.743 | 19.399 ± 7.430 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 35.322 ± 8.118 | - | 53.688 ± 16.789 | 22.514 ± 2.898 | 42.016 ± 3.732 | 49.084 ± 7.623 | 50.203 ± 6.154 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 15.029 ± 1.685 | - | 13.950 ± 3.839 | 14.589 ± 1.017 | 22.241 ± 2.277 | 51.153 ± 3.405 | 20.764 ± 3.599 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 37.101 ± 3.372 | - | 39.964 ± 6.102 | 35.077 ± 19.277 | 29.585 ± 1.666 | 30.191 ± 3.684 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 26.226 ± 0.680 | - | 27.765 ± 1.399 | 25.781 ± 4.228 | 24.286 ± 0.507 | 33.835 ± 3.300 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 14.562 ± 1.784 | - | 16.307 ± 4.695 | 12.044 ± 1.650 | 16.504 ± 3.814 | 22.438 ± 8.218 | 32.589 ± 45.416 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 15.147 ± 3.401 | - | 15.343 ± 0.886 | 14.634 ± 3.393 | 10.766 ± 0.856 | 22.242 ± 7.798 | 14.296 ± 0.487 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 29.368 ± 6.529 | - | 43.476 ± 5.317 | 31.572 ± 0.952 | 28.244 ± 2.288 | 41.420 ± 17.062 | 39.364 ± 9.037 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 17.816 ± 3.935 | - | 14.611 ± 0.621 | 18.833 ± 5.185 | 23.698 ± 2.978 | 32.625 ± 5.659 | 15.615 ± 1.238 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 17.331 ± 8.395 | - | 35.892 ± 13.615 | 14.565 ± 1.019 | 23.068 ± 8.685 | 58.097 ± 134.158 | 35.382 ± 13.752 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 13.052 ± 1.098 | - | 13.333 ± 1.442 | 13.902 ± 0.971 | 13.641 ± 1.493 | 34.573 ± 4.378 | 16.788 ± 12.143 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 33.477 ± 6.646 | - | 31.832 ± 21.487 | 18.049 ± 0.692 | 26.453 ± 1.692 | 23.384 ± 3.144 | 26.794 ± 4.221 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 21.490 ± 1.818 | - | 21.315 ± 2.113 | 23.909 ± 6.081 | 23.642 ± 1.800 | 24.273 ± 27.879 | 22.123 ± 2.866 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 81.749 ± 16.330 | - | 72.809 ± 8.158 | 88.216 ± 9.408 | 13.746 ± 2.586 | 47.709 ± 4.596 | 55.847 ± 9.341 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 42.619 ± 3.958 | - | 42.082 ± 7.787 | 40.622 ± 6.288 | 11.432 ± 4.406 | 52.096 ± 8.302 | 25.024 ± 8.166 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 37.291 ± 14.872 | 49.042 ± 8.200 | unsupported | 31.110 ± 6.109 | 31.084 ± 4.907 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 27.616 ± 1.205 | 28.558 ± 1.562 | unsupported | 24.809 ± 3.098 | 26.589 ± 2.620 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.732 ± 0.230 | - | 0.871 ± 0.073 | 0.691 ± 0.050 | 0.788 ± 0.066 | 1.297 ± 1.578 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 1.037 ± 0.170 | - | 1.144 ± 0.844 | 1.006 ± 2.060 | 1.826 ± 0.276 | 0.898 ± 0.312 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.859 ± 0.168 | - | 0.966 ± 0.542 | 0.692 ± 0.087 | 0.906 ± 0.043 | 1.303 ± 1.002 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.814 ± 0.631 | - | 0.817 ± 0.791 | 0.980 ± 0.283 | 1.338 ± 1.476 | 0.946 ± 0.156 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.527 ± 0.959 | - | unsupported | 1.147 ± 0.121 | 1.405 ± 0.243 | 1.475 ± 13.482 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 1.256 ± 0.090 | - | unsupported | 1.497 ± 0.258 | 1.702 ± 0.323 | 1.595 ± 4.619 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.550 ± 0.242 | - | 1.774 ± 1.306 | 0.314 ± 0.015 | 1.203 ± 1.486 | 1.240 ± 1.855 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.723 ± 0.359 | - | 1.080 ± 0.462 | 0.363 ± 0.098 | 0.568 ± 0.599 | 1.448 ± 1.516 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.534 ± 0.190 | - | 0.807 ± 0.052 | 1.025 ± 0.091 | 1.039 ± 0.130 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.854 ± 0.390 | - | 0.846 ± 0.138 | 1.518 ± 0.316 | 1.734 ± 0.336 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 1.154 ± 0.436 | - | 1.165 ± 0.621 | 0.714 ± 0.161 | 0.831 ± 0.102 | 2.349 ± 7.037 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 1.058 ± 0.656 | - | 0.850 ± 0.192 | 0.938 ± 0.293 | 1.610 ± 0.213 | 1.287 ± 3.252 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.663 ± 0.040 | - | 2.524 ± 2.205 | 0.521 ± 0.109 | 0.780 ± 0.527 | 1.181 ± 4.614 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.056 ± 1.416 | - | 1.265 ± 1.175 | 1.006 ± 0.427 | 0.582 ± 0.167 | 1.375 ± 0.398 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.745 ± 0.257 | - | 0.001 ± 0.000 | 1.195 ± 0.051 | 1.662 ± 0.521 | 1.717 ± 14.313 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 1.953 ± 0.707 | - | 0.002 ± 0.000 | 1.587 ± 0.099 | 1.412 ± 0.877 | 1.608 ± 0.445 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.048 ± 0.000 | - | 0.049 ± 0.000 | 0.128 ± 0.007 | 0.100 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.098 ± 0.000 | - | 0.101 ± 0.002 | 0.178 ± 0.001 | 0.149 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.218 ± 0.022 | - | 0.220 ± 0.004 | 0.295 ± 0.015 | 0.233 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.049 ± 0.000 | - | 0.050 ± 0.000 | 0.039 ± 0.003 | 0.093 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.050 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.004 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.043 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.383 ± 0.041 | - | 0.415 ± 0.044 | 0.249 ± 0.010 | 0.889 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.018 ± 0.002 | 0.064 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.067 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.048 ± 0.000 | - | 0.049 ± 0.006 | 0.255 ± 0.072 | 0.124 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.099 ± 0.011 | - | 0.100 ± 0.001 | 0.312 ± 0.060 | 0.208 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.222 ± 0.006 | - | 0.221 ± 0.007 | 0.421 ± 0.060 | 0.273 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.049 ± 0.000 | - | 0.051 ± 0.008 | 0.179 ± 0.123 | 0.080 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.001 | 0.055 ± 0.038 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.078 ± 0.031 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.084 ± 0.024 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.068 ± 0.065 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.082 ± 0.025 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.085 ± 0.093 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.095 ± 0.054 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.088 ± 0.048 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.082 ± 0.036 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.070 ± 0.054 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.229 ± 0.015 | - | 0.241 ± 0.029 | 0.406 ± 0.101 | 0.228 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.096 ± 0.026 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.018 ± 0.002 | - | 0.019 ± 0.000 | 0.103 ± 0.057 | 0.070 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.069 ± 0.068 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.086 ± 0.029 | 0.011 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.312 ± 0.005 | - | 0.312 ± 0.004 | 0.552 ± 0.077 | 1.218 ± 0.194 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.507 ± 0.102 | - | 1.491 ± 0.029 | 2.633 ± 0.562 | 2.315 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 4.875 ± 0.879 | - | 5.162 ± 0.121 | 8.918 ± 1.344 | 7.331 ± 0.860 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.605 ± 0.349 | - | 3.517 ± 2.585 | 3.720 ± 0.662 | 4.254 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.010 ± 0.014 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.087 ± 0.011 | - | 0.087 ± 0.006 | 0.102 ± 0.034 | 0.174 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.002 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.007 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.013 ± 0.009 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.003 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.046 ± 0.005 | 0.088 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.018 ± 0.010 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.057 ± 0.051 | 0.079 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 34.990 ± 8.513 | - | 27.506 ± 5.161 | 30.134 ± 3.936 | 40.045 ± 5.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.018 ± 0.006 | 0.052 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.713 ± 0.488 | - | 0.689 ± 0.052 | 0.825 ± 0.091 | 0.903 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.019 ± 0.005 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.039 ± 0.003 | - | 0.040 ± 0.000 | 0.085 ± 0.007 | 0.100 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.378 ± 0.006 | - | 0.381 ± 0.005 | 0.581 ± 0.174 | 1.053 ± 0.134 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.929 ± 0.224 | - | 0.932 ± 0.088 | 2.108 ± 0.233 | 1.167 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.772 ± 0.319 | - | 2.791 ± 0.273 | 9.149 ± 2.271 | 5.332 ± 2.873 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.633 ± 0.113 | - | 2.633 ± 0.109 | 4.219 ± 0.960 | 4.784 ± 1.351 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.024 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.084 ± 0.001 | - | 0.086 ± 0.001 | 0.106 ± 0.004 | 0.164 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.001 | 0.006 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.008 ± 0.002 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.022 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.011 ± 0.021 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | 0.011 ± 0.003 | 0.017 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.020 ± 0.003 | - | 0.020 ± 0.004 | 0.028 ± 0.034 | 0.088 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.016 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.003 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.023 ± 0.002 | - | 0.021 ± 0.005 | 0.029 ± 0.003 | 0.119 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 9.639 ± 0.532 | - | 9.310 ± 0.369 | 38.501 ± 12.523 | 23.258 ± 8.427 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.002 | 0.043 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.381 ± 0.038 | - | 0.377 ± 0.001 | 1.077 ± 1.142 | 0.516 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.016 ± 0.001 | - | 0.017 ± 0.002 | 0.018 ± 0.005 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.040 ± 0.009 | - | 0.052 ± 0.052 | 0.063 ± 0.095 | 0.117 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.322 ± 0.153 | - | 0.308 ± 0.024 | 0.270 ± 0.014 | 0.637 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.312 ± 0.167 | - | 1.680 ± 0.375 | 1.337 ± 0.060 | 1.963 ± 0.283 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.057 ± 1.049 | - | 4.347 ± 0.508 | 5.747 ± 0.532 | 5.465 ± 0.183 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.576 ± 0.057 | - | 1.511 ± 0.145 | 1.060 ± 0.056 | 1.063 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.080 ± 0.005 | - | 0.081 ± 0.004 | 0.076 ± 0.018 | 0.103 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.003 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.023 ± 0.005 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 17.524 ± 9.269 | - | 12.104 ± 0.385 | 8.358 ± 0.224 | 10.389 ± 2.092 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.633 ± 0.021 | - | 0.551 ± 0.020 | 0.536 ± 0.030 | 0.635 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.003 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.034 ± 0.000 | - | 0.035 ± 0.000 | 0.047 ± 0.007 | 0.079 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.301 ± 0.027 | - | 0.296 ± 0.015 | 0.345 ± 0.054 | 0.696 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.338 ± 0.139 | - | 1.536 ± 0.143 | 1.652 ± 0.801 | 1.221 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.608 ± 0.382 | - | 2.554 ± 0.154 | 6.407 ± 0.376 | 3.532 ± 1.244 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.812 ± 0.159 | - | 1.849 ± 0.187 | 1.082 ± 0.093 | 1.134 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.081 ± 0.017 | - | 0.088 ± 0.015 | 0.075 ± 0.006 | 0.126 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.005 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.005 ± 0.001 | - | 0.007 ± 0.002 | 0.008 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.014 ± 0.003 | - | 0.015 ± 0.000 | 0.019 ± 0.004 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.007 ± 0.001 | - | 0.008 ± 0.002 | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.018 ± 0.004 | - | 0.023 ± 0.004 | 0.024 ± 0.003 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 6.870 ± 0.802 | - | 7.270 ± 0.670 | 9.470 ± 0.934 | 4.724 ± 0.291 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.394 ± 0.071 | - | 0.386 ± 0.129 | 0.542 ± 0.029 | 0.444 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.012 ± 0.003 | - | 0.012 ± 0.000 | 0.015 ± 0.004 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.040 ± 0.004 | - | 0.044 ± 0.001 | 0.051 ± 0.076 | 0.116 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.228 ± 0.002 | - | 0.240 ± 0.011 | 0.188 ± 0.039 | 1.478 ± 0.828 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.434 ± 0.467 | - | 2.376 ± 0.626 | 0.815 ± 0.102 | 1.874 ± 0.752 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.349 ± 2.977 | - | 4.769 ± 1.334 | 2.643 ± 0.300 | 10.549 ± 4.263 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.841 ± 0.072 | - | 0.857 ± 0.047 | 0.550 ± 0.053 | 1.248 ± 0.175 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.002 ± 0.001 | 0.008 ± 0.019 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.048 ± 0.004 | - | 0.048 ± 0.006 | 0.042 ± 0.078 | 0.126 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.002 | 0.007 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.002 | 0.009 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.024 ± 0.004 | - | 0.027 ± 0.001 | 0.014 ± 0.002 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.030 ± 0.000 | - | 0.034 ± 0.000 | 0.015 ± 0.003 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 6.400 ± 0.422 | - | 7.334 ± 2.466 | 4.496 ± 0.252 | 10.351 ± 3.134 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.008 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.461 ± 0.137 | - | 0.413 ± 0.020 | 0.227 ± 0.045 | 0.640 ± 0.243 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.011 ± 0.002 | - | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.058 ± 0.000 | - | 0.062 ± 0.001 | 0.026 ± 0.005 | 0.090 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.282 ± 0.054 | - | 0.261 ± 0.035 | 0.353 ± 0.247 | 0.650 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.217 ± 0.053 | - | 1.183 ± 0.020 | 1.633 ± 0.605 | 1.079 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 2.017 ± 0.071 | - | 2.016 ± 0.150 | 3.808 ± 2.012 | 3.054 ± 0.399 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.751 ± 0.010 | - | 0.777 ± 0.042 | 0.512 ± 0.054 | 1.109 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.001 | 0.014 ± 0.016 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.047 ± 0.001 | - | 0.048 ± 0.006 | 0.065 ± 0.002 | 0.116 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.033 ± 0.031 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.020 ± 0.013 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.012 ± 0.011 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.044 ± 0.018 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.013 ± 0.003 | - | 0.013 ± 0.000 | 0.046 ± 0.018 | 0.028 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.019 ± 0.019 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.012 ± 0.001 | - | 0.006 ± 0.001 | 0.048 ± 0.061 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.016 ± 0.004 | - | 0.017 ± 0.004 | 0.040 ± 0.004 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 3.140 ± 0.200 | - | 3.541 ± 0.432 | 6.378 ± 2.239 | 4.668 ± 0.519 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.021 ± 0.015 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.239 ± 0.026 | - | 0.226 ± 0.008 | 0.364 ± 0.168 | 0.342 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.010 ± 0.005 | - | 0.013 ± 0.002 | 0.029 ± 0.069 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.035 ± 0.005 | 0.041 ± 0.030 | 0.154 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.070 ± 0.001 | - | 0.077 ± 0.009 | 0.216 ± 0.023 | 0.182 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.171 ± 0.013 | - | 0.172 ± 0.001 | 0.314 ± 0.023 | 0.271 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.474 ± 0.015 | - | 0.465 ± 0.006 | 0.624 ± 0.062 | 0.559 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.130 ± 0.011 | - | 0.144 ± 0.007 | 0.073 ± 0.008 | 0.427 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.003 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.051 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.007 ± 0.004 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.011 ± 0.003 | - | 0.012 ± 0.003 | 0.013 ± 0.001 | 0.054 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.010 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.002 | - | 0.005 ± 0.003 | 0.009 ± 0.002 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.001 | - | 0.004 ± 0.001 | 0.011 ± 0.002 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.135 ± 0.608 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.001 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.376 ± 0.431 | - | 1.776 ± 0.935 | 0.537 ± 0.044 | 0.725 ± 0.248 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.054 ± 0.008 | - | 0.057 ± 0.009 | 0.040 ± 0.008 | 0.099 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | 0.052 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.003 | 0.079 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.072 ± 0.099 | - | 0.077 ± 0.009 | 0.239 ± 0.035 | 0.203 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.372 ± 0.195 | - | 0.185 ± 0.041 | 0.290 ± 0.038 | 0.594 ± 0.233 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.551 ± 0.172 | - | 0.617 ± 0.291 | 0.520 ± 0.193 | 0.696 ± 0.686 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.278 ± 0.171 | - | 0.184 ± 0.037 | 0.137 ± 0.015 | 0.129 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.076 ± 0.044 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.080 ± 0.031 | 0.056 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.056 ± 0.017 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.003 | - | 0.014 ± 0.003 | 0.070 ± 0.012 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | 0.067 ± 0.065 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.071 ± 0.038 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.069 ± 0.015 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.065 ± 0.012 | 0.063 ± 0.117 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.068 ± 0.041 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.064 ± 0.009 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.018 | 0.068 ± 0.021 | 0.069 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.666 ± 0.337 | - | 0.763 ± 0.123 | 0.676 ± 0.210 | 1.195 ± 0.494 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.010 ± 0.000 | 0.087 ± 0.032 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.058 ± 0.008 | - | 0.055 ± 0.002 | 0.131 ± 0.042 | 0.220 ± 0.273 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.009 ± 0.005 | - | 0.011 ± 0.000 | 0.074 ± 0.016 | 0.071 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.002 | 0.091 ± 0.004 | 0.103 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.164 ± 0.017 | - | 0.171 ± 0.014 | 0.353 ± 0.027 | 0.429 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.360 ± 0.010 | - | 0.362 ± 0.020 | 0.604 ± 0.040 | 0.791 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.014 ± 0.080 | - | 1.025 ± 0.092 | 1.397 ± 0.076 | 1.470 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.431 ± 0.028 | - | 0.395 ± 0.000 | 0.349 ± 0.018 | 0.532 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.020 ± 0.010 | - | 0.021 ± 0.000 | 0.015 ± 0.003 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.022 ± 0.001 | - | 0.024 ± 0.001 | 0.017 ± 0.000 | 0.061 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.006 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.006 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 4.317 ± 0.987 | - | 5.379 ± 4.459 | 2.766 ± 0.078 | 5.654 ± 3.197 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.151 ± 0.022 | - | 0.163 ± 0.021 | 0.095 ± 0.011 | 0.179 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.002 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.149 ± 0.006 | - | 0.150 ± 0.000 | 0.421 ± 0.075 | 0.400 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.356 ± 0.008 | - | 0.382 ± 0.020 | 0.865 ± 0.046 | 0.709 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.542 ± 0.043 | - | 0.557 ± 0.023 | 1.808 ± 0.130 | 0.807 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.411 ± 0.058 | - | 0.484 ± 0.004 | 0.564 ± 0.147 | 0.415 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.062 ± 0.067 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.023 ± 0.004 | - | 0.021 ± 0.000 | 0.073 ± 0.048 | 0.050 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.059 ± 0.036 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.023 ± 0.009 | - | 0.024 ± 0.000 | 0.048 ± 0.054 | 0.088 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.063 ± 0.050 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.032 ± 0.025 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.083 ± 0.037 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.033 ± 0.007 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.034 ± 0.032 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.035 ± 0.041 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.001 | 0.034 ± 0.002 | 0.016 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 2.032 ± 0.596 | - | 1.944 ± 0.624 | 3.321 ± 0.253 | 2.437 ± 0.648 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.001 | 0.029 ± 0.053 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.163 ± 0.024 | - | 0.150 ± 0.001 | 0.178 ± 0.097 | 0.215 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.032 ± 0.005 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.011 ± 0.002 | - | 0.010 ± 0.003 | 0.041 ± 0.013 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.102 ± 0.018 | - | 0.075 ± 0.004 | 0.147 ± 0.018 | 0.241 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.170 ± 0.053 | - | 0.148 ± 0.016 | 0.215 ± 0.005 | 0.328 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.414 ± 0.004 | - | 0.356 ± 0.011 | 0.425 ± 0.029 | 0.517 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.085 ± 0.001 | - | 0.088 ± 0.001 | 0.061 ± 0.002 | 0.143 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.011 ± 0.010 | 0.012 ± 0.002 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.001 | - | 0.008 ± 0.002 | 0.013 ± 0.000 | 0.058 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | 0.010 ± 0.002 | 0.011 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.005 | 0.011 ± 0.002 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.003 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.648 ± 0.023 | - | 0.676 ± 0.005 | 0.404 ± 0.010 | 0.803 ± 0.712 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.034 ± 0.003 | - | 0.039 ± 0.001 | 0.039 ± 0.008 | 0.093 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.001 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.144 ± 0.047 | - | 0.133 ± 0.023 | 0.126 ± 0.007 | 0.246 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.166 ± 0.022 | - | 0.139 ± 0.011 | 0.403 ± 0.274 | 0.302 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.243 ± 0.030 | - | 0.271 ± 0.042 | 0.450 ± 0.034 | 0.534 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.124 ± 0.017 | - | 0.143 ± 0.065 | 0.067 ± 0.002 | 0.114 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.014 ± 0.014 | 0.011 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.001 | - | 0.009 ± 0.002 | 0.016 ± 0.001 | 0.071 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.012 ± 0.005 | - | 0.009 ± 0.017 | 0.010 ± 0.003 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.002 | 0.011 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.003 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | 0.013 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.002 | 0.013 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.416 ± 0.027 | - | 0.473 ± 0.117 | 0.568 ± 0.111 | 0.520 ± 0.124 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.002 | 0.084 ± 0.035 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.042 ± 0.001 | - | 0.040 ± 0.007 | 0.131 ± 0.091 | 0.163 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.002 | 0.043 ± 0.011 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.053 ± 0.083 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.758 ± 0.044 | - | 0.694 ± 0.041 | 1.314 ± 0.043 | 4.230 ± 0.207 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.893 ± 0.218 | - | 2.593 ± 0.223 | 4.784 ± 0.152 | 7.841 ± 0.987 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 9.116 ± 0.037 | - | 8.805 ± 0.265 | 16.182 ± 2.754 | 23.984 ± 6.952 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.538 ± 0.060 | - | 4.645 ± 0.072 | 4.632 ± 0.312 | 6.374 ± 0.776 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.009 ± 0.002 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.144 ± 0.003 | - | 0.145 ± 0.001 | 0.191 ± 0.009 | 0.584 ± 0.298 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.005 ± 0.001 | - | 0.005 ± 0.001 | 0.011 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.128 ± 0.016 | - | 0.136 ± 0.007 | 0.202 ± 0.012 | 0.388 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.023 ± 0.002 | 0.031 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.003 | 0.026 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.022 ± 0.016 | - | 0.010 ± 0.002 | 0.019 ± 0.001 | 0.038 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.027 ± 0.004 | - | 0.027 ± 0.000 | 0.051 ± 0.015 | 0.073 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.012 ± 0.003 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.014 ± 0.003 | - | 0.013 ± 0.003 | 0.023 ± 0.005 | 0.046 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.036 ± 0.000 | - | 0.035 ± 0.000 | 0.066 ± 0.006 | 0.098 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 38.478 ± 2.092 | - | 39.465 ± 2.473 | 38.651 ± 1.615 | 53.107 ± 7.643 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.002 | 0.020 ± 0.001 | 0.044 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.119 ± 0.034 | - | 1.111 ± 0.017 | 1.453 ± 0.033 | 2.088 ± 0.232 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.026 ± 0.005 | - | 0.028 ± 0.005 | 0.040 ± 0.008 | 0.069 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.070 ± 0.000 | - | 0.068 ± 0.000 | 0.130 ± 0.011 | 0.262 ± 0.228 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.017 ± 0.128 | - | 0.863 ± 0.072 | 1.449 ± 0.128 | 3.060 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 2.131 ± 0.548 | - | 2.100 ± 1.125 | 4.889 ± 0.608 | 2.553 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 7.241 ± 2.480 | - | 7.099 ± 0.842 | 18.904 ± 1.549 | 9.469 ± 0.603 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 7.788 ± 4.548 | - | 6.194 ± 1.428 | 6.246 ± 1.731 | 5.392 ± 0.391 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.159 ± 0.007 | - | 0.262 ± 0.238 | 0.205 ± 0.007 | 0.270 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.006 ± 0.001 | - | 0.006 ± 0.002 | 0.011 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.130 ± 0.021 | - | 0.141 ± 0.020 | 0.155 ± 0.002 | 0.249 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.013 ± 0.002 | - | 0.014 ± 0.001 | 0.025 ± 0.005 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | 0.024 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.012 ± 0.003 | - | 0.011 ± 0.001 | 0.019 ± 0.000 | 0.038 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.030 ± 0.027 | - | 0.068 ± 0.003 | 0.097 ± 0.117 | 0.062 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.006 ± 0.002 | - | 0.007 ± 0.002 | 0.013 ± 0.003 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.016 ± 0.003 | - | 0.013 ± 0.000 | 0.023 ± 0.003 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.047 ± 0.060 | - | 0.040 ± 0.012 | 0.075 ± 0.008 | 0.080 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 22.204 ± 15.346 | - | 28.276 ± 5.387 | 51.245 ± 21.220 | 22.437 ± 1.510 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.010 ± 0.002 | 0.019 ± 0.001 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 1.068 ± 0.668 | - | 1.125 ± 0.935 | 1.522 ± 0.345 | 0.907 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.060 ± 0.021 | - | 0.028 ± 0.006 | 0.045 ± 0.011 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.082 ± 0.007 | - | 0.077 ± 0.007 | 0.146 ± 0.007 | 0.229 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.526 ± 0.013 | - | 0.883 ± 0.437 | 0.768 ± 0.074 | 2.823 ± 0.529 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.868 ± 0.969 | - | 2.289 ± 0.065 | 3.089 ± 0.182 | 5.618 ± 1.652 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.744 ± 4.538 | - | 9.039 ± 1.821 | 12.872 ± 0.726 | 21.092 ± 11.358 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 5.534 ± 2.236 | - | 2.534 ± 1.565 | 1.711 ± 0.126 | 2.060 ± 0.132 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.001 | - | 0.011 ± 0.001 | 0.008 ± 0.001 | 0.035 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.115 ± 0.026 | - | 0.117 ± 0.007 | 0.127 ± 0.005 | 0.310 ± 0.092 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.001 | - | 0.006 ± 0.001 | 0.010 ± 0.001 | 0.023 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.075 ± 0.002 | - | 0.077 ± 0.005 | 0.108 ± 0.012 | 0.145 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.010 ± 0.001 | - | 0.009 ± 0.000 | 0.021 ± 0.001 | 0.035 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.008 ± 0.004 | - | 0.004 ± 0.005 | 0.010 ± 0.001 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.008 ± 0.001 | - | 0.015 ± 0.086 | 0.014 ± 0.003 | 0.027 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.027 ± 0.004 | - | 0.023 ± 0.000 | 0.042 ± 0.004 | 0.053 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.009 ± 0.001 | - | 0.006 ± 0.001 | 0.010 ± 0.002 | 0.025 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.034 ± 0.031 | - | 0.014 ± 0.003 | 0.021 ± 0.004 | 0.037 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | 0.029 ± 0.000 | 0.051 ± 0.006 | 0.505 ± 0.689 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 21.545 ± 9.493 | - | 15.975 ± 1.619 | 13.616 ± 0.868 | 18.376 ± 2.816 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.007 ± 0.001 | - | 0.007 ± 0.000 | 0.011 ± 0.003 | 0.034 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.655 ± 1.287 | - | 0.889 ± 0.086 | 0.985 ± 0.066 | 1.450 ± 0.173 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.019 ± 0.004 | - | 0.021 ± 0.005 | 0.033 ± 0.022 | 0.058 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.128 ± 0.082 | - | 0.132 ± 0.067 | 0.094 ± 0.018 | 0.178 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.571 ± 0.025 | - | 0.575 ± 0.075 | 1.020 ± 0.738 | 2.396 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 2.968 ± 0.647 | - | 2.754 ± 0.411 | 4.828 ± 0.567 | 2.428 ± 0.824 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 6.085 ± 1.781 | - | 6.928 ± 1.623 | 16.499 ± 4.518 | 7.368 ± 0.785 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.850 ± 1.054 | - | 2.564 ± 2.029 | 2.923 ± 1.481 | 1.680 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.007 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.285 ± 0.069 | - | 0.274 ± 0.043 | 0.137 ± 0.007 | 0.257 ± 0.243 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.028 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.138 ± 0.143 | - | 0.092 ± 0.016 | 0.121 ± 0.011 | 0.161 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.011 ± 0.003 | - | 0.010 ± 0.000 | 0.016 ± 0.004 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.009 ± 0.002 | 0.019 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.010 ± 0.002 | - | 0.010 ± 0.002 | 0.043 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.023 ± 0.005 | - | 0.028 ± 0.006 | 0.035 ± 0.007 | 0.071 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.026 ± 0.089 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.013 ± 0.002 | - | 0.014 ± 0.005 | 0.051 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.031 ± 0.005 | - | 0.031 ± 0.003 | 0.178 ± 0.055 | 0.061 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 10.089 ± 3.348 | - | 12.006 ± 2.721 | 18.557 ± 8.533 | 6.670 ± 0.319 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.007 ± 0.001 | - | 0.008 ± 0.001 | 0.032 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 1.128 ± 0.131 | - | 0.888 ± 0.674 | 1.046 ± 0.716 | 0.680 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.020 ± 0.025 | - | 0.021 ± 0.005 | 0.082 ± 0.016 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.067 ± 0.013 | - | 0.072 ± 0.065 | 0.282 ± 0.234 | 0.295 ± 0.176 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.336 ± 0.010 | - | unsupported | 0.268 ± 0.052 | 1.845 ± 0.248 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.587 ± 0.058 | - | unsupported | 1.582 ± 0.113 | 3.876 ± 1.381 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 4.438 ± 0.219 | - | unsupported | 4.857 ± 0.129 | 7.133 ± 0.162 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.221 ± 0.062 | - | unsupported | 0.923 ± 0.092 | 0.840 ± 0.166 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.007 ± 0.008 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.053 ± 0.008 | - | unsupported | 0.060 ± 0.005 | 0.069 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.008 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.038 ± 0.007 | - | unsupported | 0.041 ± 0.009 | 0.048 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.005 ± 0.001 | - | unsupported | 0.011 ± 0.002 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | unsupported | 0.017 ± 0.003 | 0.027 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.019 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.021 ± 0.004 | - | unsupported | 0.021 ± 0.004 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 10.022 ± 1.701 | - | unsupported | 7.241 ± 1.271 | 7.993 ± 1.990 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.010 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.371 ± 0.024 | - | unsupported | 0.458 ± 0.170 | 0.492 ± 0.480 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.039 ± 0.004 | - | unsupported | 0.035 ± 0.006 | 0.058 ± 0.070 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.335 ± 0.080 | - | unsupported | 0.216 ± 0.018 | 1.515 ± 0.179 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.745 ± 0.242 | - | unsupported | 1.384 ± 0.026 | 1.199 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 2.530 ± 0.213 | - | unsupported | 3.928 ± 0.064 | 2.800 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.946 ± 0.629 | - | unsupported | 0.762 ± 0.006 | 0.824 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.004 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.047 ± 0.009 | - | unsupported | 0.042 ± 0.001 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.090 ± 0.002 | - | unsupported | 0.035 ± 0.004 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.006 ± 0.001 | - | unsupported | 0.009 ± 0.000 | 0.036 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.013 ± 0.002 | - | unsupported | 0.016 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.012 | - | unsupported | 0.010 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.018 ± 0.002 | - | unsupported | 0.020 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 8.383 ± 1.962 | - | unsupported | 6.322 ± 0.599 | 3.539 ± 0.111 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.236 ± 0.066 | - | unsupported | 0.295 ± 0.017 | 0.256 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.013 ± 0.007 | - | unsupported | 0.015 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.034 ± 0.002 | - | unsupported | 0.034 ± 0.000 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 0.725 ± 0.009 | - | unsupported | 0.975 ± 0.063 | 1.238 ± 0.122 | 5.061 ± 2.601 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.063 ± 0.011 | - | unsupported | 0.100 ± 0.021 | 0.192 ± 0.070 | 0.079 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.107 ± 0.020 | - | unsupported | 0.172 ± 0.016 | 0.288 ± 0.040 | 0.174 ± 0.044 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.237 ± 0.036 | - | unsupported | 0.375 ± 0.060 | 0.484 ± 0.056 | 0.846 ± 0.022 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.734 ± 0.117 | - | unsupported | 0.858 ± 0.247 | 0.789 ± 0.112 | 3.626 ± 1.765 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.055 ± 0.001 | - | unsupported | 0.178 ± 0.056 | 0.223 ± 0.019 | 0.079 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.108 ± 0.019 | - | unsupported | 0.334 ± 0.524 | 0.324 ± 0.308 | 0.219 ± 0.099 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.308 ± 0.045 | - | unsupported | 0.357 ± 0.071 | 0.546 ± 0.076 | 0.537 ± 0.235 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.451 ± 0.043 | - | unsupported | 0.200 ± 0.021 | 0.469 ± 0.018 | 0.603 ± 0.122 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | unsupported | 0.043 ± 0.001 | 0.084 ± 0.006 | 0.075 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.042 ± 0.000 | - | unsupported | 0.058 ± 0.010 | 0.194 ± 0.114 | 0.107 ± 0.037 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.126 ± 0.001 | - | unsupported | 0.081 ± 0.001 | 0.173 ± 0.019 | 0.290 ± 0.128 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.461 ± 0.103 | - | unsupported | 0.222 ± 0.056 | 0.723 ± 0.302 | 0.451 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.040 ± 0.012 | - | unsupported | 0.051 ± 0.010 | 0.171 ± 0.091 | 0.059 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.049 ± 0.003 | - | unsupported | 0.052 ± 0.009 | 0.130 ± 0.013 | 0.072 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.152 ± 0.025 | - | unsupported | 0.100 ± 0.060 | 0.282 ± 0.062 | 0.206 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.195 ± 0.015 | - | 0.213 ± 0.065 | 0.105 ± 0.018 | 0.188 ± 0.012 | 0.289 ± 0.045 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.001 | 0.039 ± 0.024 | 0.030 ± 0.005 | 0.033 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | 0.034 ± 0.017 | 0.035 ± 0.007 | 0.051 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.062 ± 0.001 | - | 0.063 ± 0.004 | 0.060 ± 0.029 | 0.068 ± 0.002 | 0.113 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.234 ± 0.011 | - | 0.198 ± 0.001 | 0.097 ± 0.017 | 0.317 ± 0.120 | 0.244 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.071 ± 0.010 | - | 0.028 ± 0.009 | 0.030 ± 0.020 | 0.030 ± 0.002 | 0.036 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.031 ± 0.004 | - | 0.032 ± 0.005 | 0.032 ± 0.030 | 0.046 ± 0.005 | 0.045 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.076 ± 0.004 | - | 0.077 ± 0.008 | 0.043 ± 0.043 | 0.155 ± 0.195 | 0.102 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 49.264 ± 5.059 | - | 58.163 ± 9.888 | 24.729 ± 2.984 | 17.268 ± 0.914 | 65.428 ± 7.399 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 40.359 ± 7.423 | - | 34.423 ± 1.817 | 17.784 ± 1.923 | 34.581 ± 10.634 | 369.138 ± 38.535 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 29.757 ± 2.661 | - | 30.388 ± 9.420 | 9.246 ± 3.176 | 9.187 ± 0.788 | 34.653 ± 18.388 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 28.449 ± 5.183 | - | 23.371 ± 6.942 | 7.385 ± 0.723 | 18.739 ± 3.927 | 225.097 ± 59.379 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 8.195 ± 1.577 | - | 9.572 ± 3.173 | 7.111 ± 0.161 | 10.732 ± 2.014 | 11.426 ± 5.503 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 12.770 ± 2.793 | - | 14.601 ± 6.062 | 7.026 ± 0.131 | 13.889 ± 8.297 | 313.972 ± 16.311 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 9.407 ± 0.429 | - | 9.953 ± 0.989 | 8.125 ± 0.547 | 7.981 ± 0.574 | 10.671 ± 5.050 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 19.584 ± 3.100 | - | 13.247 ± 1.389 | 8.224 ± 0.244 | 11.213 ± 3.955 | 267.262 ± 14.214 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 24.668 ± 4.362 | - | 23.509 ± 3.165 | 21.705 ± 0.715 | 37.974 ± 6.162 | 16.473 ± 0.613 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 23.208 ± 4.358 | - | 27.128 ± 3.579 | 21.602 ± 0.238 | 44.663 ± 15.766 | 641.542 ± 657.956 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.397 ± 0.070 | 0.385 ± 0.042 | unsupported | 0.320 ± 0.029 | 0.361 ± 0.026 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 9.161 ± 3.542 | 9.046 ± 0.644 | unsupported | 3.877 ± 1.300 | 4.350 ± 0.404 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.873 ± 0.079 | 0.900 ± 0.178 | unsupported | 0.334 ± 0.031 | 0.575 ± 0.294 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 10.842 ± 3.098 | 9.814 ± 2.298 | unsupported | 4.684 ± 0.287 | 8.000 ± 1.786 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 44.550 ± 1.958 | - | 42.055 ± 3.392 | 9.423 ± 0.821 | 9.944 ± 0.932 | 42.177 ± 7.651 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 45.146 ± 7.783 | - | 44.231 ± 16.942 | 9.418 ± 0.665 | 11.551 ± 1.452 | 372.616 ± 445.254 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 30.946 ± 7.557 | 23.644 ± 6.144 | 5.911 ± 0.474 | 51.241 ± 9.822 | 11.852 ± 7.044 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 21.905 ± 5.604 | 21.530 ± 3.475 | 5.378 ± 0.212 | 46.758 ± 9.929 | 144.425 ± 26.368 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 28.383 ± 3.703 | - | 33.828 ± 5.428 | 19.011 ± 14.962 | 14.877 ± 1.590 | 34.739 ± 13.966 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 30.757 ± 3.711 | - | 27.778 ± 3.711 | 10.694 ± 1.163 | 18.312 ± 3.052 | 264.029 ± 47.053 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.030 ± 0.113 | - | 0.976 ± 0.056 | 2.482 ± 0.305 | 6.949 ± 0.865 | 7.168 ± 0.585 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 1.004 ± 0.328 | - | 0.990 ± 0.183 | 2.139 ± 0.067 | 7.233 ± 0.974 | 8.852 ± 2.908 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 19.210 ± 0.617 | - | 18.650 ± 0.508 | 12.837 ± 4.906 | 14.258 ± 0.874 | 24.601 ± 5.549 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 30.286 ± 11.561 | - | 29.368 ± 3.581 | 11.279 ± 0.604 | 15.852 ± 2.094 | 1013.948 ± 505.835 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 19.402 ± 1.273 | - | 18.843 ± 3.173 | 17.035 ± 2.567 | 12.406 ± 0.711 | 25.850 ± 3.182 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 26.395 ± 9.342 | - | 28.479 ± 11.376 | 11.353 ± 0.423 | 17.317 ± 5.865 | 1295.521 ± 688.659 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.446 ± 0.161 | 1.290 ± 0.242 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 35.825 ± 2.574 | 37.772 ± 10.888 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.286 ± 0.202 | 1.649 ± 0.619 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 27.773 ± 1.517 | 31.939 ± 8.228 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.241 ± 0.159 | 1.282 ± 0.285 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 30.239 ± 5.631 | 29.629 ± 3.942 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.771 ± 0.454 | 1.845 ± 0.969 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 23.155 ± 5.695 | 22.632 ± 5.421 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 30.539 ± 1.775 | - | 26.445 ± 1.679 | 7.941 ± 2.773 | 9.757 ± 2.315 | 31.927 ± 5.479 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 26.034 ± 6.751 | - | 23.214 ± 2.807 | 7.522 ± 0.487 | 10.483 ± 5.288 | 226.798 ± 27.740 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 92.646 ± 13.082 | 67.374 ± 15.325 | 37.220 ± 4.503 | 41.539 ± 1.874 | 89.936 ± 23.385 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 86.224 ± 8.009 | 89.950 ± 20.031 | 34.815 ± 2.223 | 50.668 ± 4.045 | 1837.266 ± 472.119 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 50.960 ± 11.633 | - | 48.999 ± 12.471 | 18.388 ± 3.283 | 84.303 ± 2.987 | 44.131 ± 2.680 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 30.571 ± 5.644 | - | 32.305 ± 2.760 | 13.614 ± 0.929 | 69.717 ± 51.503 | 26.129 ± 5.892 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.187 ± 0.014 | 0.194 ± 0.210 | unsupported | 0.062 ± 0.019 | 0.045 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 3.359 ± 1.112 | 3.275 ± 1.014 | unsupported | 0.903 ± 0.074 | 0.776 ± 0.400 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.316 ± 0.118 | 0.266 ± 0.100 | unsupported | 0.119 ± 0.006 | 0.035 ± 0.012 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 2.142 ± 0.356 | 2.212 ± 0.378 | unsupported | 0.842 ± 0.190 | 0.807 ± 0.416 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.084 ± 0.003 | 0.085 ± 0.008 | unsupported | 0.104 ± 0.126 | 0.228 ± 0.026 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.333 ± 0.038 | 1.344 ± 0.026 | unsupported | 1.547 ± 0.099 | 3.173 ± 0.536 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.125 ± 0.009 | 0.082 ± 0.036 | unsupported | 0.169 ± 0.025 | 0.155 ± 0.031 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 1.164 ± 0.308 | 1.096 ± 0.100 | unsupported | 1.207 ± 0.091 | 2.486 ± 0.686 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.275 ± 0.019 | 0.276 ± 0.022 | unsupported | 0.318 ± 0.023 | 0.109 ± 0.010 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 4.564 ± 0.127 | 4.632 ± 1.123 | unsupported | 5.630 ± 0.464 | 1.234 ± 0.874 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.332 ± 0.139 | 0.271 ± 0.029 | unsupported | 0.321 ± 0.091 | 0.117 ± 0.152 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 3.329 ± 0.418 | 3.706 ± 0.665 | unsupported | 3.276 ± 0.128 | 1.205 ± 0.658 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.052 ± 0.005 | 0.064 ± 0.006 | unsupported | 0.052 ± 0.003 | 0.118 ± 0.036 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.589 ± 0.036 | 0.839 ± 0.194 | unsupported | 0.694 ± 0.038 | 1.044 ± 0.278 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.060 ± 0.008 | 0.069 ± 0.004 | unsupported | 0.111 ± 0.009 | 0.213 ± 0.037 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 1.367 ± 0.217 | 1.639 ± 0.371 | unsupported | 0.454 ± 0.036 | 0.946 ± 0.720 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.104 ± 0.009 | 0.120 ± 0.017 | unsupported | 0.105 ± 0.027 | 0.145 ± 0.015 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 2.151 ± 0.983 | 1.169 ± 0.015 | unsupported | 2.082 ± 0.486 | 1.649 ± 0.558 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.121 ± 0.012 | 0.131 ± 0.007 | unsupported | 0.162 ± 0.006 | 0.264 ± 0.028 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 2.494 ± 0.656 | 2.186 ± 0.072 | unsupported | 1.322 ± 0.290 | 1.992 ± 0.461 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.117 ± 0.031 | 0.117 ± 0.009 | unsupported | unsupported | 0.172 ± 0.038 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.603 ± 0.164 | 1.536 ± 0.424 | unsupported | unsupported | 2.378 ± 0.541 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.127 ± 0.006 | 0.143 ± 0.013 | unsupported | unsupported | 0.316 ± 0.170 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 2.509 ± 0.124 | 2.654 ± 1.612 | unsupported | unsupported | 1.242 ± 2.262 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.012 ± 0.001 | 0.015 ± 0.001 | unsupported | 0.008 ± 0.002 | 0.063 ± 0.006 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.117 ± 0.009 | 0.120 ± 0.011 | unsupported | 0.065 ± 0.009 | 0.309 ± 0.162 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.018 ± 0.003 | 0.016 ± 0.009 | unsupported | 0.072 ± 0.007 | 0.106 ± 0.055 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.265 ± 0.088 | 0.266 ± 0.039 | unsupported | 0.185 ± 0.032 | 0.456 ± 0.244 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.028 ± 0.004 | 0.035 ± 0.000 | unsupported | 0.032 ± 0.003 | 0.098 ± 0.017 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.418 ± 0.054 | 0.374 ± 0.030 | unsupported | 0.384 ± 0.078 | 0.872 ± 0.081 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.028 ± 0.002 | 0.038 ± 0.002 | unsupported | 0.187 ± 0.027 | 0.209 ± 0.027 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.764 ± 0.153 | 0.835 ± 0.177 | unsupported | 0.720 ± 0.193 | 0.991 ± 0.602 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.055 ± 0.003 | 0.061 ± 0.007 | unsupported | 0.091 ± 0.010 | 0.131 ± 0.038 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.916 ± 0.174 | 1.114 ± 0.653 | unsupported | 1.338 ± 0.299 | 1.072 ± 0.059 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.066 ± 0.021 | 0.085 ± 0.013 | unsupported | 0.146 ± 0.030 | 0.159 ± 0.021 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.691 ± 0.099 | 0.803 ± 0.211 | unsupported | 1.088 ± 0.197 | 0.934 ± 0.553 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.056 ± 0.004 | 0.054 ± 0.005 | unsupported | 0.090 ± 0.011 | 0.157 ± 0.017 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 1.160 ± 0.354 | 0.939 ± 0.225 | unsupported | 1.440 ± 0.132 | 1.174 ± 0.434 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.079 ± 0.008 | 0.095 ± 0.021 | unsupported | 0.149 ± 0.033 | 0.096 ± 0.037 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 1.432 ± 0.326 | 0.721 ± 0.118 | unsupported | 1.081 ± 0.318 | 0.489 ± 0.072 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.094 ± 0.002 | 0.108 ± 0.032 | unsupported | 0.114 ± 0.030 | 0.148 ± 0.011 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.335 ± 0.325 | 1.420 ± 0.067 | unsupported | 2.500 ± 1.687 | 1.608 ± 0.299 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.114 ± 0.004 | 0.129 ± 0.006 | unsupported | 0.159 ± 0.008 | 0.252 ± 0.057 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 2.136 ± 0.177 | 2.230 ± 0.745 | unsupported | 1.263 ± 0.127 | 0.870 ± 0.479 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.237 ± 0.007 | 0.235 ± 0.008 | unsupported | 0.308 ± 0.019 | 0.377 ± 0.035 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 3.934 ± 1.229 | 3.733 ± 0.308 | unsupported | 5.257 ± 0.616 | 5.370 ± 0.854 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.278 ± 0.056 | 0.279 ± 0.043 | unsupported | 0.300 ± 0.021 | 0.240 ± 0.071 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 3.018 ± 0.451 | 2.948 ± 0.184 | unsupported | 3.568 ± 0.651 | 2.382 ± 0.712 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.567 ± 0.089 | 0.670 ± 0.131 | unsupported | 0.157 ± 0.192 | 0.120 ± 0.022 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 9.469 ± 2.201 | 16.729 ± 4.538 | unsupported | 3.279 ± 0.704 | 1.883 ± 0.566 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.871 ± 0.254 | 0.932 ± 0.150 | unsupported | 0.255 ± 0.035 | 0.203 ± 0.073 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 10.495 ± 0.756 | 11.978 ± 0.428 | unsupported | 1.805 ± 0.187 | 0.851 ± 0.412 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 23.611 ± 6.193 | - | unsupported | 22.464 ± 24.505 | - | 22.958 ± 3.848 | 25.540 ± 5.489 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 21.242 ± 1.287 | - | unsupported | 24.368 ± 1.287 | - | 19.513 ± 4.153 | 18.224 ± 3.778 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 19.311 ± 5.884 | - | unsupported | 12.523 ± 2.049 | - | 19.223 ± 1.627 | 18.809 ± 3.087 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 15.951 ± 4.593 | - | unsupported | 18.640 ± 5.704 | - | 18.996 ± 8.724 | 11.949 ± 0.859 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 20.815 ± 2.405 | - | unsupported | 11.277 ± 1.107 | - | 16.183 ± 2.968 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 12.545 ± 0.910 | - | unsupported | 15.958 ± 2.062 | - | 10.867 ± 1.394 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 30.548 ± 4.999 | - | unsupported | 19.880 ± 1.996 | - | 24.268 ± 2.219 | 26.963 ± 5.290 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 22.895 ± 9.134 | - | unsupported | 21.202 ± 1.493 | - | 23.962 ± 10.496 | 33.258 ± 2.521 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 70.975 ± 7.302 | - | unsupported | 12.027 ± 1.888 | - | 77.601 ± 8.214 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 30.456 ± 5.825 | - | unsupported | 17.473 ± 9.405 | - | 36.911 ± 8.672 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 55.383 ± 1.993 | - | unsupported | 14.037 ± 3.511 | - | 64.183 ± 5.392 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 32.120 ± 4.861 | - | unsupported | 13.815 ± 1.130 | - | 35.299 ± 17.699 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 28.524 ± 6.204 | - | unsupported | 26.074 ± 4.425 | - | 25.233 ± 3.320 | 28.753 ± 5.115 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 21.556 ± 3.215 | - | unsupported | 21.884 ± 3.173 | - | 14.493 ± 7.547 | 21.638 ± 8.831 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 17.899 ± 8.585 | - | unsupported | 13.457 ± 0.960 | - | 16.166 ± 1.503 | 20.890 ± 4.571 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 19.600 ± 5.216 | - | unsupported | 14.004 ± 1.861 | - | 18.126 ± 3.238 | 17.880 ± 3.824 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.545 ± 0.049 | unsupported | unsupported | 0.314 ± 0.043 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 11.680 ± 0.891 | unsupported | unsupported | 3.513 ± 0.841 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 1.211 ± 0.277 | unsupported | unsupported | 0.421 ± 0.062 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 12.642 ± 1.574 | unsupported | unsupported | 4.012 ± 1.003 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 24.152 ± 7.181 | - | unsupported | 33.530 ± 14.989 | - | 26.758 ± 5.920 | 28.363 ± 2.772 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 21.238 ± 1.641 | - | unsupported | 24.502 ± 4.321 | - | 18.745 ± 7.673 | 15.007 ± 0.913 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 9.264 ± 0.452 | - | 0.001 ± 0.000 | 5.517 ± 1.574 | 6.156 ± 0.619 | 20.663 ± 3.960 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 12.681 ± 1.967 | - | 0.003 ± 0.000 | 6.531 ± 1.740 | 7.068 ± 1.439 | 14.781 ± 1.536 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 10.537 ± 0.535 | - | 12.437 ± 2.770 | 9.679 ± 2.135 | 11.065 ± 2.437 | 13.658 ± 4.611 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 11.585 ± 2.097 | - | 11.403 ± 1.078 | 10.589 ± 2.410 | 12.350 ± 3.019 | 9.834 ± 0.738 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 14.958 ± 2.557 | - | 14.408 ± 1.092 | 12.174 ± 1.668 | 17.030 ± 2.023 | 15.873 ± 2.694 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 16.225 ± 4.915 | - | 15.541 ± 2.327 | 14.871 ± 4.817 | 15.860 ± 1.607 | 13.153 ± 4.900 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 7.889 ± 0.871 | - | 6.747 ± 0.620 | 10.133 ± 0.760 | 11.011 ± 0.541 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 7.518 ± 1.265 | - | 8.014 ± 1.390 | 11.434 ± 0.696 | 10.451 ± 0.909 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 12.888 ± 1.265 | - | 0.001 ± 0.000 | 12.758 ± 0.856 | 13.413 ± 1.828 | 18.104 ± 4.188 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 13.527 ± 3.285 | - | 0.002 ± 0.003 | 15.888 ± 4.320 | 12.287 ± 0.644 | 16.358 ± 10.510 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 42.326 ± 11.855 | - | 0.002 ± 0.000 | 43.184 ± 0.769 | 56.679 ± 9.062 | 219.343 ± 43.017 | 47.157 ± 41.334 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 24.314 ± 2.975 | - | 0.002 ± 0.000 | 47.033 ± 1.222 | 38.530 ± 4.885 | 199.921 ± 56.291 | 25.840 ± 9.070 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 10.153 ± 0.566 | - | 9.805 ± 0.722 | 8.134 ± 0.227 | 5.868 ± 0.346 | 14.270 ± 5.881 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 8.775 ± 2.389 | - | 7.501 ± 2.033 | 8.058 ± 1.764 | 8.686 ± 2.060 | 9.343 ± 1.026 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 9.258 ± 2.808 | - | 9.510 ± 0.729 | 9.112 ± 0.530 | 5.436 ± 0.080 | 12.385 ± 5.271 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 9.059 ± 3.284 | - | 10.863 ± 2.901 | 7.386 ± 0.785 | 8.058 ± 0.864 | 9.213 ± 0.627 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.004 ± 0.002 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.003 ± 0.013 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.134416 | 320901.00 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.913375 | 307085.94 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.411875 | 338242.19 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 7.502333 | 468895.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.542250 | 346390.62 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 6.913750 | 432109.38 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.999000 | 1249937.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 16.160375 | 1010023.44 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 17.088208 | 1068013.00 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 18.744125 | 1171507.81 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.776125 | 361007.81 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 5.121166 | 320072.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 6.359792 | 397487.00 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 6.153500 | 384593.75 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 69.596875 | 4349804.69 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 62.038250 | 3877390.62 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 146.580875 | 9161304.69 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 144.731375 | 9045710.94 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 9.206708 | 575419.25 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.343792 | 333987.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.972917 | 873307.31 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 14.396750 | 899796.88 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 128.001833 | 8000114.56 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 74.938584 | 4683661.50 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 173.469458 | 10841841.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 157.022667 | 9813916.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 23.143375 | 1446460.94 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 20.645625 | 1290351.56 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 573.198958 | 35824934.88 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 604.346125 | 37771632.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 20.577959 | 1286122.44 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 26.388875 | 1649304.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 444.366708 | 27772919.25 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 511.024916 | 31939057.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 19.857167 | 1241072.94 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 20.506167 | 1281635.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 483.826458 | 30239153.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 474.070916 | 29629432.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 28.336916 | 1771057.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 29.515917 | 1844744.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 370.477250 | 23154828.12 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 362.116792 | 22632299.50 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.849791 | 44527.98 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.945083 | 61641.92 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.994250 | 187410.16 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.437583 | 194337.23 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.206875 | 775859.38 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.226833 | 903354.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 26.873500 | 3359187.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 26.196500 | 3274562.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.252916 | 35201.81 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.637625 | 119337.89 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 20.231416 | 316115.88 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.020083 | 265938.80 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.456125 | 807015.62 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.735834 | 841979.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 17.136417 | 2142052.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 17.696667 | 2212083.38 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.560625 | 227509.77 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.669625 | 104212.89 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.380125 | 84064.45 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.469666 | 85463.53 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.381416 | 3172677.00 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.377167 | 1547145.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.667542 | 1333442.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.752625 | 1344078.12 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.901750 | 154714.84 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.799083 | 168735.67 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.991000 | 124859.38 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.224833 | 81638.02 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 19.891625 | 2486453.12 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.656667 | 1207083.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.309625 | 1163703.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.764375 | 1095546.88 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.976208 | 109003.25 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 20.320625 | 317509.77 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 17.609917 | 275154.95 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 17.633959 | 275530.61 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.871042 | 1233880.25 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 45.041459 | 5630182.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 36.513667 | 4564208.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 37.053375 | 4631671.88 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.517500 | 117460.94 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 20.561667 | 321276.05 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 21.268625 | 332322.27 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.312084 | 270501.31 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.638917 | 1204864.62 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 26.208625 | 3276078.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.633292 | 3329161.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 29.644166 | 3705520.75 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.541667 | 117838.55 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.302709 | 51604.83 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.350500 | 52351.56 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.097459 | 64022.80 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.350625 | 1043828.13 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.554291 | 694286.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.710167 | 588770.88 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.708292 | 838536.50 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.636834 | 213075.53 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.121209 | 111268.89 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.816167 | 59627.61 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.399166 | 68736.97 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.571584 | 946448.00 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.628667 | 453583.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.938167 | 1367270.88 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 13.113666 | 1639208.25 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.309583 | 145462.23 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.708417 | 104819.02 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.674875 | 104294.92 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.698708 | 120292.31 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.195750 | 1649468.75 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.658333 | 2082291.62 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.210625 | 2151328.12 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.355125 | 1169390.62 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 16.921125 | 264392.58 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.376791 | 162137.36 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.746667 | 121041.67 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.388209 | 131065.77 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.933292 | 1991661.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.578416 | 1322302.00 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 19.952708 | 2494088.50 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 17.484417 | 2185552.12 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.018459 | 172163.42 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.502167 | 117221.36 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.456375 | 116505.86 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.024208 | 2378026.00 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 12.825375 | 1603171.88 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.284750 | 1535593.75 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 20.216875 | 315888.67 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.113333 | 126770.83 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.126958 | 142608.72 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.937250 | 1242156.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 20.070167 | 2508770.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 21.228416 | 2653552.00 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.063000 | 63484.37 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.543084 | 8485.69 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.795500 | 12429.69 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.961417 | 15022.14 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.471167 | 308895.88 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.518458 | 64807.25 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.937125 | 117140.62 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.958291 | 119786.38 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.777750 | 105902.34 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.612042 | 72063.16 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.128916 | 17639.31 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.047375 | 16365.23 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.647042 | 455880.25 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.476417 | 184552.12 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.117167 | 264645.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.131084 | 266385.50 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.302333 | 98473.95 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.037292 | 31832.69 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.762959 | 27546.23 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.237084 | 34954.44 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.976292 | 872036.50 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.073166 | 384145.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.343125 | 417890.62 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.993833 | 374229.12 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.398584 | 209352.88 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.968208 | 187003.25 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.817250 | 28394.53 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.429542 | 37961.59 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.927958 | 990994.75 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.760167 | 720020.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.115166 | 764395.75 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.678583 | 834822.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.392417 | 131131.52 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.852583 | 91446.61 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.504208 | 54753.25 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.900459 | 60944.67 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.574208 | 1071776.00 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.702875 | 1337859.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.325166 | 915645.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.910250 | 1113781.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.152625 | 158634.77 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.358167 | 146221.36 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.239458 | 66241.53 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.444208 | 85065.75 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.474625 | 934328.12 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.705667 | 1088208.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.529666 | 691208.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.420500 | 802562.50 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.047792 | 156996.75 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.763583 | 90055.98 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.572208 | 55815.75 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.432833 | 53638.02 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.389708 | 1173713.50 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.518334 | 1439791.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.280291 | 1160036.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.514500 | 939312.50 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.123458 | 95679.03 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.536125 | 149001.95 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.040167 | 78752.61 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.059084 | 94673.19 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.913667 | 489208.38 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.648333 | 1081041.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 11.454875 | 1431859.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.764709 | 720588.62 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.494583 | 148352.86 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.317875 | 114341.80 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.989667 | 93588.55 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.893958 | 107718.09 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.867000 | 1608375.00 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.001042 | 2500130.25 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.681292 | 1335161.50 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.360667 | 1420083.38 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 16.104833 | 251638.02 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.164292 | 158817.06 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.289417 | 113897.14 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.255292 | 128988.94 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.956917 | 869614.62 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.101292 | 1262661.50 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 17.084667 | 2135583.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 17.841125 | 2230140.62 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 24.106042 | 376656.91 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.688167 | 307627.61 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 15.180417 | 237194.02 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 15.037792 | 234965.50 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 42.958250 | 5369781.25 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 42.053875 | 5256734.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 31.471209 | 3933901.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 29.861875 | 3732734.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.361333 | 240020.83 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 19.181292 | 299707.69 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 17.784958 | 277889.97 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.867375 | 279177.73 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 19.056000 | 2382000.00 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 28.544000 | 3568000.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 24.141708 | 3017713.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 23.585708 | 2948213.50 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.709292 | 120457.69 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.044459 | 156944.67 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 36.271875 | 566748.05 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 42.859584 | 669681.00 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.067791 | 1883473.88 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 26.230750 | 3278843.75 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 75.752916 | 9469114.50 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 133.833709 | 16729213.62 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.986000 | 202906.25 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 16.300875 | 254701.17 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 55.755333 | 871177.08 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 59.633000 | 931765.62 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.809750 | 851218.75 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.438792 | 1804849.00 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 83.957042 | 10494630.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 95.823333 | 11977916.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 5.029042 | 314315.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.723125 | 545195.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 56.203334 | 3512708.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 186.875916 | 11679744.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 6.735750 | 420984.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 19.374500 | 1210906.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 64.195042 | 4012190.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 202.274959 | 12642184.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013375 | 835.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001666 | 104.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.015917 | 994.81 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001625 | 101.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013000 | 812.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.056417 | 3526.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.012000 | 750.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.052166 | 3260.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.011208 | 700.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005875 | 367.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000167 | 10.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.010250 | 640.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.004250 | 265.62 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.011916 | 744.75 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004083 | 255.19 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.013375 | 835.94 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003583 | 223.94 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `jax-cpu` is 68.0x faster than the slowest successful cell (`julia-base`, 94.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `pytorch-cpu` is 25.5x faster than the slowest successful cell (`julia-base`, 94.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-direct` is 21.3x faster than the slowest successful cell (`julia-base`, 94.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`julia-base`, 94.276 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `jax-cpu` is 22.1x faster than the slowest successful cell (`julia-base`, 486.704 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `pytorch-cpu` is 45.1x faster than the slowest successful cell (`julia-base`, 486.704 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-direct` is 36.5x faster than the slowest successful cell (`julia-base`, 486.704 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-trace` is 39.1x faster than the slowest successful cell (`julia-base`, 486.704 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `jax-cpu` is 27.3x faster than the slowest successful cell (`julia-base`, 198.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `pytorch-cpu` is 26.7x faster than the slowest successful cell (`julia-base`, 198.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-direct` is 23.6x faster than the slowest successful cell (`julia-base`, 198.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-trace` is 24.2x faster than the slowest successful cell (`julia-base`, 198.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `jax-cpu` is 58.7x faster than the slowest successful cell (`julia-base`, 155.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `pytorch-cpu` is 27.5x faster than the slowest successful cell (`julia-base`, 155.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-direct` is 23.4x faster than the slowest successful cell (`julia-base`, 155.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-trace` is 26.4x faster than the slowest successful cell (`julia-base`, 155.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `jax-cpu` is 91.7x faster than the slowest successful cell (`julia-base`, 639.586 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `pytorch-cpu` is 84.4x faster than the slowest successful cell (`julia-base`, 639.586 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-direct` is 64.3x faster than the slowest successful cell (`julia-base`, 639.586 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-trace` is 66.0x faster than the slowest successful cell (`julia-base`, 639.586 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 17.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`pytorch-cpu`, 17.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 14.6x faster than the slowest successful cell (`pytorch-cpu`, 17.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 13.846 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 13.846 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 13.846 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 17.9x faster than the slowest successful cell (`pytorch-cpu`, 15.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 15.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`pytorch-cpu`, 15.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 14.822 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 14.822 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 14.822 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 1443.6x faster than the slowest successful cell (`tenferro-direct`, 1.745 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 1302.2x faster than the slowest successful cell (`tenferro-direct`, 1.953 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 16.8x faster than the slowest successful cell (`jax-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 26.6x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 17.2x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x4x4`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 11.1x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 27.2x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 19.1x faster than the slowest successful cell (`jax-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 47.0x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 20.6x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-trace` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 64.9x faster than the slowest successful cell (`pytorch-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 33.0x faster than the slowest successful cell (`pytorch-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 60.1x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 25.0x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 78.9x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 31.3x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 73.0x faster than the slowest successful cell (`pytorch-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 31.5x faster than the slowest successful cell (`pytorch-cpu`, 0.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `jax-cpu` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 49.5x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 29.2x faster than the slowest successful cell (`pytorch-cpu`, 0.095 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `jax-cpu` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 81.1x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 33.5x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 63.4x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 28.9x faster than the slowest successful cell (`pytorch-cpu`, 0.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 41.0x faster than the slowest successful cell (`pytorch-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 20.0x faster than the slowest successful cell (`pytorch-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `jax-cpu` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 79.0x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 32.7x faster than the slowest successful cell (`pytorch-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 41.2x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 27.1x faster than the slowest successful cell (`pytorch-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 19.0x faster than the slowest successful cell (`pytorch-cpu`, 0.086 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`8x2x2`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`8x2x2`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=4, shape=`1x2x2`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 15.7x faster than the slowest successful cell (`jax-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x2x2`): `pytorch-cpu` is 15.9x faster than the slowest successful cell (`jax-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 66.0x faster than the slowest successful cell (`jax-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x2x2`): `tenferro-trace` is 46.2x faster than the slowest successful cell (`jax-cpu`, 0.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 14.8x faster than the slowest successful cell (`jax-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 39.6x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 26.8x faster than the slowest successful cell (`pytorch-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`pytorch-cpu`, 0.067 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 30.9x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 23.4x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 20.4x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 14.9x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 20.8x faster than the slowest successful cell (`pytorch-cpu`, 0.068 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 19.1x faster than the slowest successful cell (`jax-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 35.4x faster than the slowest successful cell (`pytorch-cpu`, 0.087 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 19.0x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`jax-cpu`, 0.103 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 41.6x faster than the slowest successful cell (`pytorch-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 19.9x faster than the slowest successful cell (`pytorch-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 31.7x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 22.6x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 26.4x faster than the slowest successful cell (`pytorch-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 34.8x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 20.4x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 17.1x faster than the slowest successful cell (`pytorch-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.035 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x32x32,rhs=1`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x32x32,rhs=1`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-direct` is 38.1x faster than the slowest successful cell (`pytorch-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 0.084 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x4x4,rhs=1`): `tenferro-direct` is 16.7x faster than the slowest successful cell (`pytorch-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x8x8,rhs=1`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 0.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 22.1x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=1, shape=`1x2x2`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.035 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`jax-cpu`, 0.505 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`jax-cpu`, 0.505 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.012 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 20.6x faster than the slowest successful cell (`jax-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `jax-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 369.138 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `pytorch-cpu` is 20.8x faster than the slowest successful cell (`julia-base`, 369.138 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`julia-base`, 369.138 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 12.0x faster than the slowest successful cell (`julia-base`, 225.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 30.5x faster than the slowest successful cell (`julia-base`, 225.097 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `jax-cpu` is 22.6x faster than the slowest successful cell (`julia-base`, 313.972 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `pytorch-cpu` is 44.7x faster than the slowest successful cell (`julia-base`, 313.972 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-direct` is 24.6x faster than the slowest successful cell (`julia-base`, 313.972 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-trace` is 21.5x faster than the slowest successful cell (`julia-base`, 313.972 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `jax-cpu` is 23.8x faster than the slowest successful cell (`julia-base`, 267.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `pytorch-cpu` is 32.5x faster than the slowest successful cell (`julia-base`, 267.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`julia-base`, 267.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`julia-base`, 267.262 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `jax-cpu` is 14.4x faster than the slowest successful cell (`julia-base`, 641.542 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `pytorch-cpu` is 29.7x faster than the slowest successful cell (`julia-base`, 641.542 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-direct` is 27.6x faster than the slowest successful cell (`julia-base`, 641.542 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-trace` is 23.6x faster than the slowest successful cell (`julia-base`, 641.542 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `jax-cpu` is 32.3x faster than the slowest successful cell (`julia-base`, 372.616 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `pytorch-cpu` is 39.6x faster than the slowest successful cell (`julia-base`, 372.616 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 26.9x faster than the slowest successful cell (`julia-base`, 144.425 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 14.4x faster than the slowest successful cell (`julia-base`, 264.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 24.7x faster than the slowest successful cell (`julia-base`, 264.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `jax-cpu` is 64.0x faster than the slowest successful cell (`julia-base`, 1013.948 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 89.9x faster than the slowest successful cell (`julia-base`, 1013.948 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 33.5x faster than the slowest successful cell (`julia-base`, 1013.948 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 34.5x faster than the slowest successful cell (`julia-base`, 1013.948 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `jax-cpu` is 74.8x faster than the slowest successful cell (`julia-base`, 1295.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 114.1x faster than the slowest successful cell (`julia-base`, 1295.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 49.1x faster than the slowest successful cell (`julia-base`, 1295.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 45.5x faster than the slowest successful cell (`julia-base`, 1295.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 21.6x faster than the slowest successful cell (`julia-base`, 226.798 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 30.2x faster than the slowest successful cell (`julia-base`, 226.798 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `jax-cpu` is 36.3x faster than the slowest successful cell (`julia-base`, 1837.266 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `pytorch-cpu` is 52.8x faster than the slowest successful cell (`julia-base`, 1837.266 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-eager` is 21.3x faster than the slowest successful cell (`julia-base`, 1837.266 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-trace` is 20.4x faster than the slowest successful cell (`julia-base`, 1837.266 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 14.1x faster than the slowest successful cell (`tenferro-eager`, 11.978 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 15993.0x faster than the slowest successful cell (`julia-base`, 20.663 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 4667.1x faster than the slowest successful cell (`julia-base`, 14.781 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 14483.2x faster than the slowest successful cell (`julia-base`, 18.104 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 7698.0x faster than the slowest successful cell (`julia-base`, 16.358 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 146228.8x faster than the slowest successful cell (`julia-base`, 219.343 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 126212.8x faster than the slowest successful cell (`julia-base`, 199.921 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 705.2x faster than the slowest successful cell (`tenferro-direct`, 0.004 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 652.0x faster than the slowest successful cell (`tenferro-direct`, 0.003 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 87.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 64.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 149.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 167.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13870.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 138.7x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11179.3 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 27.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 207767.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2077.7x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 84760.2 GB/s at 0.003 ms. The conservative physical lower bound is 0.671 ms, so the cell is 211.9x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 214748.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2147.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 126322.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 315.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 89478.5 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 894.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 84733.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 211.8x faster than the bound.
