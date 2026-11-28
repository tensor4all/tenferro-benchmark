# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/mac-cpu/cpu/public_api/20261128_182916/run.yaml`
- Timestamp: `2026-11-28T18:29:16.761068+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/mac-cpu/cpu/public_api/20261128_182916`.

- tenferro-rs commit: `1ba9f33521691170c763dfce9b6c9bb56ca523c2`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 128 KiB, L1d 64 KiB, L2 4 MiB, 3 CPUs/L2)`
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

- CSV: `data/results/mac-cpu/cpu/public_api/20261128_182916/cpu_public_api_t1_20261128_182916.csv`
- CSV: `data/results/mac-cpu/cpu/public_api/20261128_182916/cpu_public_api_t4_20261128_182916.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 4.857 ± 1.861 | - | 4.941 ± 3.009 | 4.443 ± 0.861 | 2.437 ± 0.316 | 6.730 ± 0.376 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.902 ± 0.120 | - | 2.868 ± 0.060 | 8.692 ± 6.080 | 2.622 ± 2.152 | 72.403 ± 25.137 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 13.002 ± 3.129 | - | 13.657 ± 2.531 | 17.225 ± 5.939 | 18.714 ± 4.122 | 17.751 ± 6.031 | 12.152 ± 5.044 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 10.215 ± 0.620 | - | 10.622 ± 0.217 | 17.616 ± 2.823 | 12.758 ± 3.200 | 15.235 ± 3.127 | 10.920 ± 5.701 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 78.697 ± 17.192 | - | 73.014 ± 9.960 | 21.771 ± 0.564 | 50.905 ± 5.316 | 66.330 ± 7.833 | 61.868 ± 7.893 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 16.849 ± 5.333 | - | 22.880 ± 3.587 | 12.872 ± 2.910 | 26.257 ± 7.230 | 49.710 ± 28.565 | 28.597 ± 5.836 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 71.781 ± 12.221 | - | 82.859 ± 8.355 | 13.580 ± 1.211 | 52.167 ± 3.294 | 65.281 ± 11.884 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 25.704 ± 0.773 | - | 26.139 ± 1.401 | 34.045 ± 19.743 | 25.962 ± 6.285 | 45.228 ± 14.185 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 68.685 ± 8.060 | - | unsupported | 12.771 ± 1.323 | 62.633 ± 13.819 | 73.765 ± 17.838 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 25.301 ± 0.698 | - | unsupported | 21.028 ± 10.589 | 26.565 ± 5.514 | 76.405 ± 39.916 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 11.643 ± 5.428 | - | 7.478 ± 1.409 | 12.875 ± 0.143 | 26.515 ± 3.125 | 11.456 ± 5.211 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 8.462 ± 0.602 | - | 8.463 ± 0.103 | 18.941 ± 10.900 | 22.101 ± 3.686 | 541.052 ± 496.312 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 45.235 ± 5.744 | - | 43.671 ± 8.861 | 39.390 ± 4.372 | 55.130 ± 3.049 | 55.192 ± 6.698 | 63.197 ± 38.708 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 13.295 ± 0.631 | - | 13.894 ± 0.441 | 22.280 ± 7.856 | 30.981 ± 10.615 | 50.701 ± 17.149 | 28.218 ± 11.672 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 54.180 ± 4.967 | - | 49.573 ± 6.015 | 52.774 ± 1.295 | 137.541 ± 26.341 | 74.699 ± 10.003 | 81.131 ± 8.552 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 20.278 ± 8.059 | - | 19.585 ± 1.889 | 43.860 ± 13.285 | 47.400 ± 13.560 | 84.047 ± 17.704 | 49.703 ± 23.224 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 12.300 ± 1.735 | - | 13.862 ± 4.527 | 10.169 ± 0.165 | 14.503 ± 2.684 | 9.380 ± 0.612 | 13.344 ± 5.851 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 8.639 ± 0.567 | - | 8.943 ± 0.803 | 12.799 ± 3.380 | 9.612 ± 0.689 | 11.089 ± 0.903 | 15.036 ± 2.632 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.052 ± 1.566 | - | 9.723 ± 4.514 | 6.769 ± 0.199 | 5.651 ± 0.400 | 9.057 ± 1.133 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.159 ± 0.036 | - | 3.881 ± 0.078 | 5.389 ± 1.989 | 5.597 ± 0.665 | 9.676 ± 2.502 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 9.307 ± 1.004 | - | 9.440 ± 5.154 | 8.565 ± 0.433 | 9.504 ± 3.120 | 9.333 ± 7.928 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 5.907 ± 0.138 | - | 6.012 ± 0.244 | 11.773 ± 2.532 | 7.483 ± 2.503 | 174.182 ± 39.461 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 6.027 ± 2.755 | - | 8.078 ± 3.179 | 5.732 ± 0.420 | 2.557 ± 0.230 | 6.660 ± 0.293 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 4.272 ± 0.107 | - | 4.312 ± 0.079 | 12.155 ± 6.905 | 3.358 ± 0.912 | 147.341 ± 16.988 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 8.128 ± 4.022 | - | 8.623 ± 1.774 | 8.447 ± 2.134 | 8.332 ± 1.840 | 7.749 ± 2.872 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 8.828 ± 0.316 | - | 8.835 ± 0.459 | 11.432 ± 3.962 | 6.982 ± 0.163 | 595.126 ± 50.150 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 70.662 ± 4.416 | - | 67.490 ± 1.826 | 12.986 ± 1.414 | 62.290 ± 14.183 | 64.183 ± 4.134 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 25.043 ± 0.341 | - | 26.312 ± 2.321 | 16.859 ± 8.363 | 23.311 ± 4.112 | 63.857 ± 15.536 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 97.301 ± 32.162 | - | unsupported | 11.090 ± 0.541 | 53.415 ± 6.898 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 24.509 ± 6.976 | - | unsupported | 15.180 ± 2.878 | 23.096 ± 1.801 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 12.855 ± 2.533 | - | 11.994 ± 2.912 | 14.024 ± 4.716 | 14.286 ± 2.320 | 11.378 ± 1.583 | 17.712 ± 23.130 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 12.546 ± 2.819 | - | 13.283 ± 1.208 | 14.573 ± 1.674 | 20.771 ± 6.569 | 13.437 ± 4.933 | 13.016 ± 1.152 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 21.557 ± 3.526 | - | 23.762 ± 1.794 | 24.744 ± 8.308 | 30.853 ± 6.513 | 204.059 ± 595.810 | 80.141 ± 229.623 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 21.760 ± 2.243 | - | 24.792 ± 6.351 | 21.710 ± 2.332 | 30.531 ± 3.054 | 28.472 ± 17.708 | 19.374 ± 4.167 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 27.957 ± 1.078 | - | 46.634 ± 11.865 | 45.038 ± 6.141 | 30.525 ± 4.536 | 55.945 ± 10.989 | 78.288 ± 31.244 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 14.895 ± 2.790 | - | 17.060 ± 5.155 | 25.869 ± 2.292 | 23.912 ± 2.061 | 55.513 ± 4.871 | 32.060 ± 15.348 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 6.799 ± 3.203 | - | 5.734 ± 0.377 | 8.172 ± 3.716 | 16.625 ± 7.298 | 5.516 ± 1.070 | 7.173 ± 1.548 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.762 ± 2.653 | - | 9.448 ± 1.266 | 7.799 ± 0.610 | 8.652 ± 0.400 | 7.488 ± 2.088 | 7.056 ± 1.363 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 13.909 ± 0.775 | - | 13.802 ± 1.134 | 23.813 ± 7.476 | 19.326 ± 1.906 | 21.489 ± 4.061 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 12.363 ± 2.288 | - | 11.492 ± 1.524 | 17.174 ± 1.015 | 17.785 ± 5.843 | 19.507 ± 4.514 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 31.774 ± 3.275 | - | 32.916 ± 8.647 | 42.634 ± 7.589 | 33.238 ± 1.110 | 37.598 ± 1.313 | 39.456 ± 5.547 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 11.987 ± 1.569 | - | 11.845 ± 0.650 | 21.395 ± 8.517 | 28.872 ± 4.751 | 36.476 ± 2.872 | 13.641 ± 2.974 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 21.913 ± 6.627 | - | 21.624 ± 5.088 | 21.347 ± 5.332 | 35.641 ± 10.084 | 22.192 ± 1.565 | 23.449 ± 59.346 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 22.694 ± 3.468 | - | 22.839 ± 1.919 | 22.198 ± 2.496 | 29.721 ± 4.705 | 21.900 ± 3.716 | 19.290 ± 2.064 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 17.583 ± 1.050 | - | 16.985 ± 0.577 | 33.987 ± 5.072 | 26.887 ± 4.959 | 34.140 ± 5.722 | 33.757 ± 0.660 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 15.772 ± 4.327 | - | 8.516 ± 0.123 | 16.236 ± 3.008 | 14.465 ± 7.692 | 52.183 ± 12.011 | 20.703 ± 3.386 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 26.469 ± 3.645 | - | 26.394 ± 2.007 | 31.819 ± 8.489 | 17.387 ± 2.146 | 26.166 ± 1.477 | 26.510 ± 0.853 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 10.490 ± 1.258 | - | 13.009 ± 0.328 | 18.272 ± 1.278 | 16.138 ± 10.965 | 30.167 ± 8.488 | 18.151 ± 16.711 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 35.183 ± 10.094 | - | 30.685 ± 6.822 | 49.611 ± 14.463 | 55.601 ± 17.908 | 41.635 ± 0.615 | 43.423 ± 2.039 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 14.004 ± 5.888 | - | 13.276 ± 3.394 | 25.671 ± 5.677 | 22.971 ± 3.401 | 46.902 ± 3.717 | 19.119 ± 3.681 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 15.389 ± 1.392 | - | 17.846 ± 2.444 | 23.412 ± 9.481 | 18.946 ± 0.881 | 22.612 ± 0.287 | 25.092 ± 1.215 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 7.542 ± 1.664 | - | 7.858 ± 4.343 | 14.238 ± 6.075 | 15.651 ± 3.860 | 24.628 ± 3.773 | 16.998 ± 2.828 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.442 ± 0.207 | 0.379 ± 0.222 | unsupported | unsupported | 1.314 ± 0.183 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.328 ± 0.057 | 0.360 ± 0.071 | unsupported | unsupported | 0.229 ± 0.064 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 25.311 ± 3.263 | - | 24.991 ± 7.214 | 22.708 ± 4.714 | 30.448 ± 2.717 | 22.709 ± 5.950 | 26.636 ± 25.838 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 20.630 ± 1.252 | - | 16.029 ± 2.720 | 21.738 ± 3.855 | 32.193 ± 12.488 | 17.975 ± 3.731 | 20.832 ± 1.220 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 22.299 ± 1.141 | - | 20.469 ± 1.869 | 22.992 ± 3.465 | 31.192 ± 3.311 | 20.356 ± 5.784 | 22.063 ± 8.469 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 15.981 ± 0.646 | - | 15.459 ± 0.343 | 22.645 ± 1.147 | 30.962 ± 5.576 | 23.884 ± 4.570 | 18.499 ± 5.058 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 22.123 ± 4.786 | - | 21.900 ± 7.588 | 18.266 ± 0.964 | 28.729 ± 3.502 | 29.058 ± 19.577 | 25.852 ± 8.917 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 23.496 ± 2.817 | - | 22.261 ± 1.608 | 22.090 ± 0.934 | 30.758 ± 1.763 | 25.208 ± 7.892 | 23.070 ± 4.058 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 12.525 ± 1.922 | - | 12.867 ± 2.221 | 13.836 ± 1.865 | 17.586 ± 5.812 | 14.659 ± 5.883 | 22.584 ± 26.671 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 14.213 ± 2.919 | - | 12.598 ± 2.305 | 14.738 ± 2.315 | 16.737 ± 3.008 | 14.686 ± 24.511 | 14.736 ± 8.257 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 38.147 ± 4.890 | - | 37.037 ± 2.873 | 93.289 ± 10.571 | 44.787 ± 5.184 | 88.167 ± 32.092 | 96.641 ± 18.739 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 14.525 ± 5.145 | - | 12.996 ± 0.421 | 49.706 ± 18.203 | 28.591 ± 4.172 | 82.335 ± 35.517 | 50.086 ± 19.489 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 7.593 ± 0.602 | - | 7.651 ± 0.985 | 12.611 ± 1.476 | 23.258 ± 1.145 | 6.346 ± 1.961 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 6.782 ± 0.455 | - | 8.198 ± 1.438 | 7.751 ± 0.616 | 18.121 ± 1.354 | 8.118 ± 0.929 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.140 ± 0.034 | - | 0.922 ± 0.050 | 18.607 ± 2.182 | 2.769 ± 0.329 | 1.975 ± 1.498 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 1.178 ± 0.336 | - | 1.148 ± 0.249 | 15.226 ± 4.479 | 1.723 ± 0.223 | 0.829 ± 0.097 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.237 ± 0.653 | - | 1.132 ± 0.147 | 2.068 ± 0.977 | 1.439 ± 0.692 | 1.030 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 2.219 ± 0.892 | - | 2.418 ± 1.377 | 1.559 ± 0.795 | 1.280 ± 0.231 | 0.824 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 7.406 ± 1.038 | - | 7.772 ± 3.138 | 14.995 ± 2.960 | 24.816 ± 2.166 | 5.993 ± 0.353 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 8.129 ± 2.160 | - | 7.268 ± 3.266 | 7.764 ± 2.149 | 18.163 ± 3.613 | 8.246 ± 1.530 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.658 ± 0.559 | - | 1.052 ± 0.229 | 20.864 ± 11.635 | 5.085 ± 1.848 | 0.919 ± 0.140 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.960 ± 0.218 | - | 1.146 ± 0.193 | 13.437 ± 3.648 | 2.306 ± 0.910 | 1.623 ± 0.490 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 3.730 ± 0.505 | - | 4.571 ± 0.679 | 6.972 ± 1.811 | 7.275 ± 3.995 | 3.677 ± 0.718 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 7.842 ± 0.623 | - | 10.852 ± 1.971 | 4.420 ± 1.124 | 4.327 ± 0.727 | 4.431 ± 0.326 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 7.009 ± 0.566 | - | 7.989 ± 0.701 | 7.756 ± 3.699 | 46.354 ± 4.484 | 6.095 ± 0.293 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 6.074 ± 0.726 | - | 6.753 ± 0.289 | 8.105 ± 0.711 | 27.654 ± 5.569 | 6.476 ± 0.313 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.005 ± 0.279 | - | 0.999 ± 0.091 | 4.515 ± 0.689 | 4.402 ± 2.695 | 0.847 ± 0.213 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.960 ± 0.440 | - | 1.091 ± 0.223 | 3.041 ± 2.423 | 2.235 ± 0.594 | 0.716 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.125 ± 0.145 | - | 0.903 ± 0.160 | 0.968 ± 0.025 | 2.092 ± 2.484 | 0.972 ± 0.082 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 4.651 ± 1.523 | - | 2.337 ± 0.556 | 0.871 ± 0.202 | 1.245 ± 0.382 | 0.808 ± 0.140 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 6.994 ± 1.428 | - | 7.991 ± 1.525 | 7.128 ± 1.022 | 36.584 ± 10.225 | 6.612 ± 0.640 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.441 ± 2.347 | - | 6.302 ± 1.119 | 7.010 ± 0.715 | 20.997 ± 3.391 | 7.143 ± 0.853 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.857 ± 0.063 | - | 1.018 ± 0.168 | 4.590 ± 1.994 | 5.165 ± 1.165 | 0.956 ± 0.319 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 1.051 ± 0.167 | - | 1.172 ± 0.161 | 3.255 ± 0.223 | 2.270 ± 0.357 | 0.726 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.027 ± 0.424 | - | 1.917 ± 1.668 | 0.805 ± 0.084 | 2.375 ± 2.960 | 0.767 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 3.145 ± 0.713 | - | 2.425 ± 0.240 | 0.982 ± 0.077 | 1.134 ± 0.127 | 0.988 ± 0.119 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.302 ± 0.289 | 1.314 ± 0.314 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 1.044 ± 0.351 | 1.047 ± 0.201 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 28.650 ± 2.351 | - | 28.239 ± 1.433 | 42.433 ± 9.044 | 54.174 ± 3.925 | 87.844 ± 13.680 | 31.339 ± 1.771 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 18.528 ± 5.711 | - | 19.530 ± 7.827 | 19.864 ± 3.475 | 30.692 ± 3.400 | 79.322 ± 17.518 | 14.215 ± 1.260 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 25.259 ± 10.165 | - | 22.413 ± 3.737 | 20.823 ± 5.725 | 47.321 ± 2.514 | 50.548 ± 13.239 | 42.723 ± 4.983 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 14.227 ± 0.938 | - | 14.827 ± 3.722 | 14.125 ± 0.764 | 25.991 ± 4.271 | 50.540 ± 7.417 | 33.457 ± 36.078 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 29.653 ± 4.090 | - | 30.507 ± 11.315 | 35.551 ± 3.223 | 33.320 ± 6.182 | 42.461 ± 14.032 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 21.938 ± 1.913 | - | 21.346 ± 2.042 | 24.076 ± 1.137 | 29.498 ± 6.785 | 39.150 ± 41.472 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 13.904 ± 0.983 | - | 13.780 ± 4.129 | 19.415 ± 10.997 | 15.150 ± 0.645 | 11.487 ± 2.339 | 25.687 ± 10.745 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 14.551 ± 1.662 | - | 13.380 ± 0.686 | 13.546 ± 1.155 | 18.890 ± 8.661 | 12.768 ± 2.468 | 12.902 ± 1.787 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 25.423 ± 4.610 | - | 26.730 ± 2.742 | 37.344 ± 10.530 | 30.703 ± 4.640 | 29.487 ± 2.744 | 32.186 ± 0.762 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.385 ± 3.181 | - | 11.900 ± 0.247 | 16.290 ± 3.323 | 24.732 ± 3.180 | 29.939 ± 2.205 | 15.434 ± 1.416 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 18.837 ± 7.033 | - | 20.974 ± 10.937 | 15.034 ± 2.393 | 23.652 ± 1.110 | 54.812 ± 76.241 | 35.467 ± 5.174 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 10.795 ± 0.422 | - | 10.058 ± 1.697 | 13.456 ± 0.750 | 18.751 ± 2.606 | 34.280 ± 2.434 | 24.990 ± 14.794 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 19.055 ± 2.303 | - | 18.671 ± 2.486 | 21.198 ± 6.907 | 29.085 ± 2.286 | 29.111 ± 23.257 | 43.749 ± 43.521 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 24.952 ± 5.758 | - | 21.383 ± 5.893 | 21.621 ± 2.209 | 30.847 ± 4.177 | 23.527 ± 33.992 | 16.345 ± 0.867 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 82.945 ± 8.426 | - | 71.565 ± 7.461 | 90.827 ± 17.215 | 15.151 ± 1.073 | 44.199 ± 14.301 | 52.293 ± 4.699 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 25.642 ± 13.469 | - | 34.593 ± 3.418 | 37.433 ± 3.840 | 11.741 ± 6.314 | 48.350 ± 9.895 | 27.761 ± 2.542 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 40.010 ± 22.027 | 34.268 ± 6.691 | unsupported | 37.647 ± 8.250 | 39.591 ± 14.627 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 26.389 ± 2.293 | 25.159 ± 3.048 | unsupported | 20.785 ± 3.913 | 31.866 ± 5.873 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.885 ± 0.065 | - | 0.855 ± 1.101 | 0.850 ± 0.652 | 0.808 ± 0.103 | 1.020 ± 0.278 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 1.025 ± 0.148 | - | 1.013 ± 0.099 | 1.096 ± 0.605 | 0.642 ± 0.082 | 0.891 ± 0.258 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.856 ± 0.078 | - | 0.876 ± 0.092 | 2.192 ± 1.522 | 0.867 ± 0.237 | 0.963 ± 0.267 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.849 ± 0.152 | - | 0.749 ± 0.082 | 0.902 ± 0.520 | 0.645 ± 0.115 | 0.948 ± 0.713 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.188 ± 0.081 | - | unsupported | 1.375 ± 1.518 | 1.358 ± 0.113 | 1.422 ± 4.749 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 1.190 ± 0.080 | - | unsupported | 2.211 ± 0.762 | 0.991 ± 0.115 | 1.369 ± 4.105 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.371 ± 0.021 | - | 0.532 ± 0.054 | 0.340 ± 0.146 | 0.361 ± 0.124 | 1.414 ± 2.880 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.337 ± 0.465 | - | 0.364 ± 0.060 | 0.396 ± 1.888 | 0.393 ± 0.140 | 1.109 ± 0.350 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.799 ± 0.064 | - | 0.804 ± 0.032 | 1.833 ± 2.132 | 1.001 ± 0.330 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.797 ± 0.085 | - | 0.721 ± 0.160 | 1.541 ± 0.581 | 0.752 ± 0.157 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.840 ± 0.137 | - | 0.918 ± 0.252 | 1.933 ± 0.555 | 0.892 ± 0.161 | 1.933 ± 11.558 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.856 ± 0.074 | - | 1.013 ± 0.172 | 1.455 ± 0.476 | 0.757 ± 0.100 | 1.783 ± 8.583 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.811 ± 1.394 | - | 0.736 ± 0.218 | 0.410 ± 0.038 | 0.470 ± 0.081 | 1.965 ± 2.975 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.714 ± 0.036 | - | 1.075 ± 0.381 | 0.681 ± 0.074 | 0.528 ± 0.106 | 0.353 ± 0.018 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.789 ± 0.766 | - | 0.002 ± 0.000 | 1.614 ± 0.225 | 1.407 ± 0.471 | 1.573 ± 11.615 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 1.548 ± 0.437 | - | 0.002 ± 0.000 | 1.871 ± 2.224 | 1.441 ± 0.100 | 2.861 ± 1.924 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.049 ± 0.005 | - | 0.050 ± 0.002 | 0.135 ± 0.008 | 0.096 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.144 ± 0.129 | - | 0.102 ± 0.003 | 0.186 ± 0.003 | 0.142 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.289 ± 0.148 | - | 0.277 ± 0.183 | 0.294 ± 0.012 | 0.228 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.060 ± 0.003 | - | 0.058 ± 0.009 | 0.050 ± 0.003 | 0.092 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.004 ± 0.001 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.060 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.005 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.044 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.476 ± 0.236 | - | 0.422 ± 0.034 | 0.271 ± 0.039 | 0.289 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.018 ± 0.004 | - | 0.056 ± 0.021 | 0.018 ± 0.002 | 0.072 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.071 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.048 ± 0.000 | - | 0.049 ± 0.000 | 0.302 ± 0.125 | 0.104 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.099 ± 0.000 | - | 0.101 ± 0.001 | 0.292 ± 0.067 | 0.139 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.220 ± 0.002 | - | 0.221 ± 0.003 | 0.424 ± 0.047 | 0.260 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.049 ± 0.002 | - | 0.050 ± 0.002 | 0.139 ± 0.057 | 0.055 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.059 ± 0.042 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.004 ± 0.001 | 0.038 ± 0.054 | 0.009 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.042 ± 0.047 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.060 ± 0.040 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.078 ± 0.027 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.079 ± 0.066 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.100 ± 0.088 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.001 | 0.105 ± 0.062 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.042 ± 0.029 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.055 ± 0.047 | 0.046 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.225 ± 0.002 | - | 0.230 ± 0.003 | 0.415 ± 0.069 | 0.607 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.073 ± 0.028 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.023 ± 0.006 | - | 0.020 ± 0.000 | 0.150 ± 0.068 | 0.097 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.110 ± 0.072 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.051 ± 0.050 | 0.046 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.388 ± 0.153 | - | 0.346 ± 0.022 | 0.517 ± 0.051 | 1.673 ± 0.970 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.888 ± 0.532 | - | 1.718 ± 0.227 | 1.942 ± 0.066 | 3.093 ± 0.353 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.277 ± 0.815 | - | 5.946 ± 1.845 | 7.306 ± 1.106 | 8.350 ± 3.254 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 3.642 ± 1.026 | - | 3.685 ± 0.636 | 3.669 ± 0.119 | 5.129 ± 2.468 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.001 | 0.015 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.210 ± 0.002 | - | 0.195 ± 0.130 | 0.098 ± 0.007 | 0.187 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.551 ± 1.563 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.007 ± 0.001 | - | 0.008 ± 0.002 | 0.010 ± 0.002 | 0.042 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.018 ± 0.045 | 0.027 ± 0.005 | 0.086 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.008 ± 0.011 | - | 0.010 ± 0.002 | 0.012 ± 0.003 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.020 ± 0.003 | - | 0.024 ± 0.005 | 0.035 ± 0.004 | 0.069 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 24.842 ± 2.621 | - | 25.862 ± 4.632 | 27.118 ± 2.287 | 43.877 ± 7.285 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.002 | 0.019 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.709 ± 0.150 | - | 0.696 ± 0.217 | 0.728 ± 0.024 | 1.002 ± 0.154 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.013 ± 0.003 | - | 0.015 ± 0.004 | 0.022 ± 0.002 | 0.082 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.038 ± 0.000 | - | 0.042 ± 0.009 | 0.060 ± 0.009 | 0.102 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.304 ± 0.004 | - | 0.313 ± 0.049 | 0.596 ± 0.287 | 0.820 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.746 ± 0.004 | - | 0.758 ± 0.031 | 2.111 ± 0.170 | 1.184 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.422 ± 0.057 | - | 2.449 ± 0.428 | 8.129 ± 0.831 | 4.840 ± 1.210 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.764 ± 0.046 | - | 2.912 ± 0.147 | 4.541 ± 0.718 | 3.890 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.090 ± 0.006 | - | 0.089 ± 0.029 | 0.093 ± 0.127 | 0.257 ± 0.150 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.007 ± 0.006 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.007 ± 0.001 | - | 0.008 ± 0.002 | 0.011 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.001 | - | 0.008 ± 0.001 | 0.020 ± 0.031 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.015 ± 0.002 | - | 0.016 ± 0.000 | 0.024 ± 0.005 | 0.116 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.007 ± 0.002 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.009 ± 0.001 | - | 0.009 ± 0.002 | 0.020 ± 0.013 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.020 ± 0.003 | - | 0.021 ± 0.000 | 0.030 ± 0.004 | 0.103 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 9.478 ± 3.323 | - | 11.405 ± 4.186 | 34.800 ± 4.444 | 19.210 ± 5.830 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.468 ± 0.058 | - | 0.484 ± 0.072 | 1.006 ± 0.354 | 0.926 ± 0.178 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.014 ± 0.003 | - | 0.014 ± 0.000 | 0.032 ± 0.008 | 0.033 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.038 ± 0.006 | - | 0.040 ± 0.001 | 0.059 ± 0.010 | 0.167 ± 0.132 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.302 ± 0.014 | - | 0.329 ± 0.085 | 0.244 ± 0.032 | 0.772 ± 0.308 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.449 ± 0.360 | - | 1.609 ± 0.521 | 1.821 ± 0.640 | 2.066 ± 0.466 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.697 ± 0.929 | - | 6.555 ± 1.893 | 5.743 ± 0.760 | 7.504 ± 1.456 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.915 ± 0.884 | - | 1.783 ± 1.367 | 1.114 ± 0.109 | 1.462 ± 0.221 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.067 ± 0.010 | - | 0.162 ± 0.120 | 0.070 ± 0.002 | 0.132 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.022 ± 0.078 | 0.010 ± 0.003 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.005 ± 0.001 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.029 ± 0.001 | - | 0.015 ± 0.029 | 0.024 ± 0.002 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.007 ± 0.001 | - | 0.020 ± 0.031 | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.017 ± 0.003 | - | 0.018 ± 0.001 | 0.024 ± 0.005 | 0.033 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 14.078 ± 1.917 | - | 18.401 ± 5.088 | 8.772 ± 1.062 | 9.270 ± 0.804 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.018 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 1.221 ± 0.169 | - | 0.838 ± 0.316 | 0.677 ± 0.101 | 0.759 ± 0.142 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.012 ± 0.003 | - | 0.015 ± 0.001 | 0.014 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.035 ± 0.008 | - | 0.035 ± 0.001 | 0.049 ± 0.005 | 0.085 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.278 ± 0.002 | - | 0.282 ± 0.005 | 0.281 ± 0.255 | 0.620 ± 0.151 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.186 ± 0.014 | - | 1.209 ± 0.092 | 1.592 ± 0.960 | 1.083 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.033 ± 0.005 | - | 2.042 ± 0.011 | 5.600 ± 1.028 | 3.330 ± 0.550 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.362 ± 0.015 | - | 1.356 ± 0.013 | 1.176 ± 0.142 | 1.111 ± 0.067 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.009 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.071 ± 0.011 | - | 0.060 ± 0.000 | 0.104 ± 0.195 | 0.125 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.006 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.006 ± 0.001 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.011 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.002 | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.014 ± 0.004 | - | 0.014 ± 0.000 | 0.019 ± 0.001 | 0.057 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.007 ± 0.005 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.006 ± 0.001 | - | 0.008 ± 0.002 | 0.012 ± 0.002 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.016 ± 0.004 | - | 0.018 ± 0.000 | 0.024 ± 0.001 | 0.037 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 4.907 ± 0.040 | - | 5.794 ± 0.072 | 9.788 ± 0.404 | 4.562 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.008 ± 0.005 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.270 ± 0.001 | - | 0.272 ± 0.002 | 0.590 ± 0.214 | 0.388 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.012 ± 0.003 | - | 0.012 ± 0.003 | 0.014 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | 0.042 ± 0.001 | 0.215 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.219 ± 0.010 | - | 0.229 ± 0.047 | 0.137 ± 0.017 | 0.550 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.347 ± 0.527 | - | 1.208 ± 0.046 | 0.812 ± 0.063 | 2.015 ± 0.151 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.689 ± 0.982 | - | 4.914 ± 2.593 | 2.566 ± 0.129 | 6.725 ± 0.563 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.827 ± 0.094 | - | 0.894 ± 0.085 | 0.461 ± 0.027 | 1.220 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.006 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.047 ± 0.007 | - | 0.048 ± 0.013 | 0.030 ± 0.001 | 0.117 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.020 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.003 | 0.071 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | 0.016 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.003 | 0.018 ± 0.001 | 0.061 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 8.507 ± 1.215 | - | 8.972 ± 2.449 | 4.461 ± 1.467 | 9.221 ± 0.620 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.440 ± 0.097 | - | 0.435 ± 0.008 | 0.198 ± 0.034 | 0.660 ± 0.253 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.003 | 0.012 ± 0.003 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | 0.032 ± 0.002 | 0.023 ± 0.000 | 0.165 ± 0.138 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.219 ± 0.041 | - | 0.227 ± 0.028 | 0.172 ± 0.148 | 0.750 ± 0.312 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.245 ± 0.098 | - | 1.234 ± 0.076 | 0.910 ± 0.145 | 1.360 ± 0.301 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 2.115 ± 0.054 | - | 2.122 ± 0.083 | 3.321 ± 0.967 | 3.585 ± 0.739 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.802 ± 0.029 | - | 0.820 ± 0.021 | 0.534 ± 0.018 | 1.394 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.022 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.050 ± 0.005 | - | 0.048 ± 0.010 | 0.032 ± 0.005 | 0.161 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.011 ± 0.011 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.013 ± 0.003 | - | 0.013 ± 0.001 | 0.012 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.002 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.018 ± 0.004 | - | 0.017 ± 0.000 | 0.015 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 3.368 ± 0.587 | - | 3.330 ± 0.056 | 5.121 ± 1.111 | 5.661 ± 0.962 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.223 ± 0.005 | - | 0.230 ± 0.015 | 0.204 ± 0.003 | 0.423 ± 0.111 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.010 ± 0.002 | - | 0.013 ± 0.003 | 0.011 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.030 ± 0.001 | - | 0.032 ± 0.000 | 0.024 ± 0.003 | 0.104 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.245 ± 0.055 | - | 0.075 ± 0.009 | 0.502 ± 0.339 | 0.158 ± 0.183 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.185 ± 0.282 | - | 0.183 ± 0.243 | 0.269 ± 0.163 | 0.263 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.465 ± 0.033 | - | 0.468 ± 0.048 | 0.524 ± 0.011 | 0.422 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.215 ± 0.098 | - | 0.377 ± 0.149 | 0.069 ± 0.001 | 0.159 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.021 ± 0.013 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.009 ± 0.002 | - | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.089 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.012 ± 0.008 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | 0.175 ± 0.136 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.008 ± 0.025 | - | 0.009 ± 0.003 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.023 ± 0.001 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.017 ± 0.011 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.006 ± 0.001 | 0.009 ± 0.000 | 0.048 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.024 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.013 ± 0.009 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.010 ± 0.001 | - | 0.013 ± 0.001 | 0.009 ± 0.000 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.139 ± 0.134 | - | 2.041 ± 1.598 | 0.515 ± 0.394 | 0.599 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.025 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.129 ± 0.087 | - | 0.056 ± 0.001 | 0.039 ± 0.002 | 0.213 ± 0.111 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.004 ± 0.002 | - | 0.005 ± 0.000 | 0.016 ± 0.011 | 0.096 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.014 ± 0.001 | - | 0.017 ± 0.000 | 0.011 ± 0.000 | 0.121 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.073 ± 0.001 | - | 0.074 ± 0.004 | 0.300 ± 0.012 | 0.213 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.167 ± 0.005 | - | 0.168 ± 0.002 | 0.424 ± 0.059 | 0.223 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.442 ± 0.021 | - | 0.436 ± 0.014 | 0.805 ± 0.178 | 0.689 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.166 ± 0.009 | - | 0.168 ± 0.012 | 0.205 ± 0.049 | 0.148 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.106 ± 0.042 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.002 | - | 0.010 ± 0.000 | 0.076 ± 0.050 | 0.086 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.089 ± 0.024 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.011 ± 0.001 | - | 0.012 ± 0.000 | 0.113 ± 0.083 | 0.096 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.110 ± 0.065 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.083 ± 0.065 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.105 ± 0.034 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.123 ± 0.034 | 0.078 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | 0.093 ± 0.030 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.094 ± 0.059 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.088 ± 0.030 | 0.056 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.549 ± 0.013 | - | 0.558 ± 0.019 | 0.777 ± 0.097 | 0.510 ± 0.173 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.140 ± 0.018 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.055 ± 0.002 | - | 0.055 ± 0.000 | 0.227 ± 0.041 | 0.232 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.096 ± 0.056 | 0.111 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.005 ± 0.001 | - | 0.007 ± 0.002 | 0.160 ± 0.028 | 0.052 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.160 ± 0.022 | - | 0.198 ± 0.031 | 0.252 ± 0.026 | 0.505 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.433 ± 0.364 | - | 1.033 ± 0.281 | 0.540 ± 0.031 | 0.693 ± 0.255 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.220 ± 0.574 | - | 1.154 ± 0.304 | 1.267 ± 0.052 | 2.827 ± 2.269 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.466 ± 0.114 | - | 0.591 ± 0.145 | 0.393 ± 0.023 | 0.508 ± 0.165 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.024 ± 0.003 | - | 0.024 ± 0.004 | 0.014 ± 0.001 | 0.118 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.001 | 0.003 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.021 ± 0.001 | - | 0.072 ± 0.004 | 0.017 ± 0.000 | 0.060 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.003 ± 0.002 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | 0.004 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.005 ± 0.002 | - | 0.007 ± 0.002 | 0.006 ± 0.000 | 0.018 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.007 ± 0.003 | - | 0.007 ± 0.002 | 0.008 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 4.212 ± 2.642 | - | 4.018 ± 0.613 | 2.848 ± 0.616 | 3.883 ± 3.934 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.010 ± 0.024 | 0.005 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.165 ± 0.018 | - | 0.160 ± 0.014 | 0.107 ± 0.026 | 0.245 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.004 ± 0.001 | - | 0.006 ± 0.001 | 0.007 ± 0.000 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.013 ± 0.004 | - | 0.013 ± 0.002 | 0.012 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.143 ± 0.000 | - | 0.144 ± 0.000 | 0.566 ± 0.197 | 0.673 ± 0.383 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.342 ± 0.001 | - | 0.343 ± 0.005 | 0.888 ± 0.377 | 0.928 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.510 ± 0.002 | - | 0.514 ± 0.007 | 1.926 ± 0.475 | 1.138 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.382 ± 0.001 | - | 0.382 ± 0.001 | 0.478 ± 0.142 | 0.414 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.044 ± 0.049 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.096 ± 0.048 | 0.102 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.052 ± 0.053 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | 0.033 ± 0.095 | 0.079 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.065 ± 0.027 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | 0.065 ± 0.039 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.038 ± 0.047 | 0.040 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.002 | 0.119 ± 0.108 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.050 ± 0.062 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.028 ± 0.037 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.002 | 0.102 ± 0.065 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.605 ± 0.020 | - | 1.613 ± 0.072 | 3.865 ± 0.782 | 1.590 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.049 ± 0.041 | 0.015 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.144 ± 0.001 | - | 0.145 ± 0.005 | 0.215 ± 0.087 | 0.157 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.044 ± 0.068 | 0.017 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.011 ± 0.002 | - | 0.010 ± 0.003 | 0.047 ± 0.094 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.282 ± 0.010 | - | 0.080 ± 0.010 | 0.110 ± 0.011 | 0.205 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.202 ± 0.074 | - | 0.160 ± 0.073 | 0.182 ± 0.016 | 0.278 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.408 ± 0.123 | - | 0.997 ± 0.646 | 0.464 ± 0.074 | 0.510 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.086 ± 0.005 | - | 0.099 ± 0.021 | 0.068 ± 0.006 | 0.150 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.015 | 0.012 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.054 ± 0.021 | 0.062 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.003 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.017 ± 0.013 | 0.011 ± 0.003 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.001 | 0.011 ± 0.003 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.003 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.016 ± 0.013 | 0.011 ± 0.000 | 0.013 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.008 ± 0.005 | - | 0.006 ± 0.001 | 0.012 ± 0.006 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.677 ± 0.146 | - | 0.719 ± 0.027 | 0.409 ± 0.013 | 0.767 ± 0.220 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.006 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.035 ± 0.001 | - | 0.110 ± 0.001 | 0.038 ± 0.004 | 0.111 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.003 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.007 ± 0.026 | - | 0.022 ± 0.040 | 0.014 ± 0.006 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.097 ± 0.001 | - | 0.073 ± 0.004 | 0.278 ± 0.152 | 0.325 ± 0.237 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.145 ± 0.005 | - | 0.133 ± 0.001 | 0.393 ± 0.277 | 0.269 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.209 ± 0.005 | - | 0.247 ± 0.030 | 0.460 ± 0.133 | 0.471 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.127 ± 0.007 | - | 0.125 ± 0.007 | 0.070 ± 0.010 | 0.146 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.012 ± 0.008 | 0.053 ± 0.041 | 0.037 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.055 ± 0.016 | 0.071 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.029 ± 0.001 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.026 ± 0.005 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.029 ± 0.000 | 0.011 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.002 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.031 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.002 | 0.012 ± 0.003 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.463 ± 0.051 | - | 0.438 ± 0.022 | 0.623 ± 0.137 | 0.487 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.002 ± 0.001 | - | 0.005 ± 0.000 | 0.059 ± 0.037 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.034 ± 0.004 | - | 0.040 ± 0.000 | 0.084 ± 0.039 | 0.145 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.001 | - | 0.007 ± 0.002 | 0.065 ± 0.043 | 0.015 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.004 ± 0.001 | - | 0.007 ± 0.002 | 0.048 ± 0.103 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.860 ± 0.045 | - | 0.695 ± 0.042 | 1.224 ± 0.057 | 3.702 ± 0.708 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.958 ± 0.221 | - | 3.719 ± 2.319 | 4.957 ± 1.073 | 7.739 ± 1.446 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 10.342 ± 1.437 | - | 14.616 ± 2.404 | 15.382 ± 2.045 | 33.853 ± 15.956 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 8.641 ± 5.265 | - | 8.431 ± 5.504 | 4.881 ± 0.479 | 8.845 ± 1.630 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.024 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.154 ± 0.019 | - | 0.153 ± 0.021 | 0.186 ± 0.016 | 0.485 ± 0.405 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.005 ± 0.001 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.143 ± 0.009 | - | 0.129 ± 0.010 | 0.171 ± 0.002 | 0.409 ± 0.134 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.012 ± 0.003 | - | 0.011 ± 0.002 | 0.021 ± 0.005 | 0.030 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.029 ± 0.001 | 0.026 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.003 | 0.018 ± 0.000 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.028 ± 0.007 | - | 0.027 ± 0.000 | 0.050 ± 0.006 | 0.066 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.032 ± 0.001 | 0.030 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.012 ± 0.003 | - | 0.013 ± 0.001 | 0.022 ± 0.000 | 0.046 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.036 ± 0.004 | - | 0.036 ± 0.027 | 0.072 ± 0.010 | 0.083 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 69.748 ± 48.559 | - | 59.591 ± 29.551 | 39.167 ± 4.223 | 61.902 ± 8.047 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.044 ± 0.001 | 0.039 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.470 ± 1.677 | - | 1.482 ± 1.479 | 1.453 ± 0.178 | 3.049 ± 2.564 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.023 ± 0.000 | - | 0.023 ± 0.000 | 0.039 ± 0.007 | 0.060 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.074 ± 0.009 | - | 0.076 ± 0.009 | 0.122 ± 0.017 | 0.232 ± 0.258 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.786 ± 0.042 | - | 0.748 ± 0.034 | 1.380 ± 0.496 | 4.488 ± 2.847 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.447 ± 0.063 | - | 1.405 ± 0.075 | 5.523 ± 0.706 | 5.192 ± 0.625 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.502 ± 0.148 | - | 4.521 ± 0.263 | 21.033 ± 4.408 | 12.898 ± 3.797 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.539 ± 0.055 | - | 4.592 ± 0.103 | 5.554 ± 3.042 | 5.828 ± 1.813 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.143 ± 0.003 | - | 0.145 ± 0.001 | 0.191 ± 0.081 | 0.346 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.058 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.125 ± 0.001 | - | 0.126 ± 0.001 | 0.182 ± 0.037 | 0.297 ± 0.184 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.026 ± 0.019 | 0.032 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.005 ± 0.001 | - | 0.006 ± 0.002 | 0.010 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.012 ± 0.002 | - | 0.012 ± 0.003 | 0.020 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.027 ± 0.001 | - | 0.028 ± 0.000 | 0.059 ± 0.022 | 0.069 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.001 | 0.013 ± 0.003 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.013 ± 0.003 | - | 0.013 ± 0.003 | 0.023 ± 0.005 | 0.039 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.036 ± 0.000 | - | 0.036 ± 0.000 | 0.071 ± 0.016 | 0.090 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 16.616 ± 1.316 | - | 17.023 ± 2.595 | 45.352 ± 5.697 | 29.425 ± 2.292 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.009 ± 0.001 | - | 0.010 ± 0.002 | 0.016 ± 0.002 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.589 ± 0.008 | - | 0.597 ± 0.047 | 2.664 ± 0.736 | 1.374 ± 0.315 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.026 ± 0.006 | - | 0.024 ± 0.005 | 0.041 ± 0.004 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.070 ± 0.000 | - | 0.072 ± 0.009 | 0.130 ± 0.173 | 0.232 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.542 ± 0.020 | - | 0.538 ± 0.022 | 0.593 ± 0.016 | 3.593 ± 1.105 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.985 ± 0.526 | - | 2.767 ± 0.497 | 2.930 ± 0.334 | 4.675 ± 0.546 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 9.198 ± 1.551 | - | 9.914 ± 1.167 | 11.362 ± 1.517 | 14.515 ± 2.724 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.832 ± 1.882 | - | 3.376 ± 1.608 | 1.672 ± 0.280 | 2.225 ± 0.299 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | 0.006 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.125 ± 0.009 | - | 0.122 ± 0.019 | 0.126 ± 0.014 | 0.216 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.075 ± 0.011 | - | 0.076 ± 0.000 | 0.242 ± 0.199 | 0.154 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.010 ± 0.002 | - | 0.010 ± 0.002 | 0.016 ± 0.001 | 0.073 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.008 ± 0.000 | 0.023 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.010 ± 0.002 | - | 0.011 ± 0.002 | 0.014 ± 0.000 | 0.026 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.022 ± 0.004 | - | 0.023 ± 0.003 | 0.037 ± 0.014 | 0.098 ± 0.155 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.027 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.001 | 0.017 ± 0.001 | 0.030 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.028 ± 0.000 | - | 0.035 ± 0.064 | 0.044 ± 0.001 | 0.157 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 20.859 ± 4.143 | - | 19.286 ± 6.967 | 12.012 ± 0.417 | 13.996 ± 2.166 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.032 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.945 ± 0.212 | - | 0.929 ± 0.104 | 1.078 ± 0.182 | 1.329 ± 0.467 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.022 ± 0.002 | - | 0.024 ± 0.015 | 0.027 ± 0.000 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.062 ± 0.013 | - | 0.065 ± 0.008 | 0.087 ± 0.007 | 0.151 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.521 ± 0.052 | - | 0.544 ± 0.079 | 0.717 ± 0.090 | 2.457 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 2.329 ± 0.296 | - | 2.411 ± 0.463 | 3.151 ± 0.199 | 3.070 ± 0.461 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 4.270 ± 0.293 | - | 4.142 ± 0.199 | 13.685 ± 4.560 | 6.329 ± 0.455 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.090 ± 0.123 | - | 2.038 ± 0.106 | 1.617 ± 0.123 | 1.623 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.119 ± 0.008 | - | 0.115 ± 0.004 | 0.312 ± 0.031 | 0.208 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.018 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.075 ± 0.005 | - | 0.080 ± 0.007 | 0.111 ± 0.078 | 0.133 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.008 ± 0.002 | - | 0.012 ± 0.002 | 0.018 ± 0.004 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.008 ± 0.002 | - | 0.009 ± 0.000 | 0.014 ± 0.003 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.022 ± 0.004 | - | 0.023 ± 0.004 | 0.036 ± 0.001 | 0.053 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.023 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.013 ± 0.001 | - | 0.014 ± 0.003 | 0.017 ± 0.000 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.034 ± 0.004 | - | 0.030 ± 0.001 | 0.047 ± 0.000 | 0.056 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.298 ± 0.476 | - | 8.224 ± 0.373 | 14.892 ± 4.185 | 6.666 ± 0.222 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.006 ± 0.001 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.484 ± 0.034 | - | 0.471 ± 0.049 | 1.358 ± 2.089 | 0.867 ± 0.148 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.022 ± 0.004 | - | 0.020 ± 0.004 | 0.027 ± 0.002 | 0.125 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.056 ± 0.001 | - | 0.066 ± 0.007 | 0.089 ± 0.010 | 0.168 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.317 ± 0.022 | - | unsupported | 0.236 ± 0.012 | 1.765 ± 0.562 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.566 ± 0.165 | - | unsupported | 1.541 ± 0.314 | 3.960 ± 1.409 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 6.716 ± 2.686 | - | unsupported | 4.432 ± 0.601 | 7.296 ± 2.646 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.364 ± 0.101 | - | unsupported | 0.808 ± 0.044 | 1.004 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.004 ± 0.001 | - | unsupported | 0.005 ± 0.000 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.050 ± 0.011 | - | unsupported | 0.042 ± 0.002 | 0.052 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | 0.086 ± 0.003 | 0.052 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.046 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.025 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.027 ± 0.001 | - | unsupported | 0.016 ± 0.000 | 0.041 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.013 ± 0.002 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.024 ± 0.077 | - | unsupported | 0.020 ± 0.000 | 0.032 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 13.972 ± 6.093 | - | unsupported | 7.788 ± 6.217 | 8.228 ± 0.743 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.022 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.581 ± 0.420 | - | unsupported | 0.307 ± 0.014 | 0.526 ± 0.445 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.016 ± 0.004 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.040 ± 0.005 | - | unsupported | 0.034 ± 0.000 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.310 ± 0.003 | - | unsupported | 0.240 ± 0.028 | 2.400 ± 2.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.483 ± 0.031 | - | unsupported | 1.563 ± 0.068 | 2.193 ± 1.343 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 2.164 ± 0.027 | - | unsupported | 4.644 ± 0.343 | 3.309 ± 1.092 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.174 ± 0.031 | - | unsupported | 0.818 ± 0.092 | 0.786 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.005 ± 0.004 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.046 ± 0.001 | - | unsupported | 0.050 ± 0.006 | 0.049 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.037 ± 0.000 | - | unsupported | 0.047 ± 0.034 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.004 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.025 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.013 ± 0.003 | - | unsupported | 0.016 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.071 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.063 ± 0.987 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | unsupported | 0.020 ± 0.000 | 0.037 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 4.812 ± 0.029 | - | unsupported | 9.141 ± 1.639 | 4.070 ± 1.313 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.002 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.207 ± 0.006 | - | unsupported | 0.335 ± 0.060 | 0.206 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | 0.019 ± 0.002 | 0.032 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.033 ± 0.000 | - | unsupported | 0.035 ± 0.005 | 0.062 ± 0.013 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 0.889 ± 0.157 | - | unsupported | 0.884 ± 0.057 | 1.246 ± 0.089 | 3.285 ± 0.811 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.077 ± 0.097 | - | unsupported | 0.075 ± 0.022 | 0.330 ± 0.141 | 0.102 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.117 ± 0.028 | - | unsupported | 0.146 ± 0.019 | 0.273 ± 0.348 | 0.204 ± 0.098 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.329 ± 0.145 | - | unsupported | 0.286 ± 0.022 | 0.752 ± 0.530 | 0.663 ± 0.038 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.425 ± 0.002 | - | unsupported | 0.821 ± 0.201 | 1.102 ± 0.386 | 6.106 ± 4.880 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.055 ± 0.000 | - | unsupported | 0.202 ± 0.046 | 0.138 ± 0.028 | 0.093 ± 0.132 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.096 ± 0.001 | - | unsupported | 0.348 ± 0.202 | 0.210 ± 0.019 | 0.223 ± 0.053 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.208 ± 0.026 | - | unsupported | 0.464 ± 0.115 | 0.293 ± 0.117 | 0.897 ± 0.134 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.474 ± 0.030 | - | unsupported | 0.208 ± 0.027 | 0.755 ± 0.576 | 0.469 ± 0.113 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.040 ± 0.008 | - | unsupported | 0.045 ± 0.007 | 0.097 ± 0.033 | 0.059 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.046 ± 0.009 | - | unsupported | 0.050 ± 0.000 | 0.105 ± 0.024 | 0.087 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.149 ± 0.012 | - | unsupported | 0.081 ± 0.001 | 0.187 ± 0.026 | 0.246 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.282 ± 0.003 | - | unsupported | 0.485 ± 0.039 | 0.473 ± 0.034 | 0.618 ± 0.348 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | unsupported | 0.049 ± 0.006 | 0.083 ± 0.034 | 0.113 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.041 ± 0.000 | - | unsupported | 0.062 ± 0.085 | 0.096 ± 0.014 | 0.175 ± 0.071 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.124 ± 0.002 | - | unsupported | 0.267 ± 0.196 | 0.212 ± 0.036 | 0.259 ± 0.101 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.197 ± 0.011 | - | 0.336 ± 0.371 | 0.111 ± 0.024 | 0.191 ± 0.009 | 0.239 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.067 ± 0.008 | - | 0.030 ± 0.014 | 0.025 ± 0.012 | 0.026 ± 0.003 | 0.028 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.035 ± 0.003 | - | 0.036 ± 0.011 | 0.034 ± 0.020 | 0.031 ± 0.002 | 0.045 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.070 ± 0.009 | - | 0.064 ± 0.001 | 0.047 ± 0.015 | 0.194 ± 0.128 | 0.133 ± 0.015 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.194 ± 0.002 | - | 0.199 ± 0.004 | 0.272 ± 0.056 | 0.232 ± 0.006 | 0.264 ± 0.103 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.007 | 0.025 ± 0.007 | 0.026 ± 0.002 | 0.040 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.141 ± 0.112 | 0.030 ± 0.001 | 0.050 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.062 ± 0.002 | - | 0.064 ± 0.001 | 0.054 ± 0.013 | 0.071 ± 0.001 | 0.110 ± 0.008 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 45.623 ± 14.319 | - | 54.788 ± 2.843 | 34.175 ± 10.385 | 20.594 ± 2.974 | 43.605 ± 13.234 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 25.455 ± 1.983 | - | 25.437 ± 4.828 | 21.821 ± 2.846 | 15.876 ± 3.189 | 390.184 ± 476.256 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 35.712 ± 9.775 | - | 24.294 ± 7.762 | 7.907 ± 0.474 | 8.737 ± 3.755 | 20.991 ± 2.904 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 22.234 ± 2.795 | - | 14.702 ± 0.451 | 9.321 ± 5.139 | 7.944 ± 1.998 | 237.843 ± 15.725 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.778 ± 3.716 | - | 11.678 ± 5.193 | 7.424 ± 1.999 | 9.549 ± 1.261 | 6.844 ± 0.148 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 7.751 ± 0.616 | - | 7.802 ± 0.370 | 8.803 ± 1.730 | 8.643 ± 0.248 | 332.197 ± 180.990 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 9.189 ± 2.570 | - | 8.847 ± 1.343 | 7.864 ± 0.227 | 7.253 ± 1.990 | 9.592 ± 1.173 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 9.994 ± 0.787 | - | 11.290 ± 1.151 | 8.478 ± 7.096 | 7.673 ± 0.623 | 261.366 ± 31.823 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 22.970 ± 1.504 | - | 23.400 ± 3.570 | 22.251 ± 3.430 | 35.435 ± 3.399 | 14.772 ± 1.543 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 20.267 ± 0.312 | - | 19.376 ± 0.202 | 24.975 ± 3.341 | 30.301 ± 3.526 | 644.074 ± 62.724 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.375 ± 0.136 | 0.444 ± 0.169 | unsupported | 0.461 ± 0.241 | 0.535 ± 0.195 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 9.993 ± 2.676 | 9.252 ± 3.104 | unsupported | 4.950 ± 1.657 | 7.782 ± 0.748 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.425 ± 0.162 | 0.387 ± 0.060 | unsupported | 0.376 ± 0.045 | 0.574 ± 0.195 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 5.698 ± 0.527 | 5.173 ± 0.641 | unsupported | 4.673 ± 0.212 | 5.502 ± 0.831 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 50.046 ± 5.353 | - | 44.110 ± 2.742 | 9.703 ± 0.710 | 9.961 ± 0.229 | 36.028 ± 5.006 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 30.420 ± 3.676 | - | 19.758 ± 0.464 | 12.790 ± 5.820 | 15.364 ± 6.380 | 385.770 ± 36.132 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 29.345 ± 3.267 | 26.363 ± 9.301 | 5.933 ± 0.952 | 35.361 ± 5.627 | 8.975 ± 0.351 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 11.224 ± 0.784 | 11.859 ± 0.328 | 6.817 ± 1.751 | 31.617 ± 10.961 | 149.116 ± 38.959 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 30.918 ± 3.852 | - | 31.333 ± 8.513 | 12.905 ± 0.232 | 12.977 ± 0.266 | 21.699 ± 2.159 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 16.383 ± 0.693 | - | 16.253 ± 0.712 | 16.559 ± 4.049 | 9.746 ± 1.100 | 269.300 ± 48.815 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.150 ± 1.179 | - | 0.923 ± 0.118 | 2.510 ± 0.107 | 7.158 ± 0.342 | 6.614 ± 0.706 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.665 ± 0.014 | - | 0.754 ± 0.038 | 2.698 ± 1.583 | 3.961 ± 0.664 | 6.677 ± 1.095 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 23.784 ± 2.589 | - | 23.365 ± 5.769 | 14.234 ± 3.683 | 14.753 ± 7.868 | 24.859 ± 6.485 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 16.631 ± 2.406 | - | 16.488 ± 0.201 | 17.162 ± 6.870 | 12.405 ± 0.584 | 947.353 ± 118.088 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 23.155 ± 2.285 | - | 21.805 ± 4.389 | 11.053 ± 2.872 | 13.588 ± 2.126 | 18.670 ± 0.648 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 16.459 ± 0.321 | - | 16.239 ± 2.159 | 15.090 ± 0.947 | 12.603 ± 0.276 | 1010.123 ± 144.276 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.264 ± 0.058 | 1.148 ± 0.234 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 33.467 ± 2.918 | 33.765 ± 2.692 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.033 ± 0.116 | 1.051 ± 0.149 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 19.777 ± 3.881 | 22.748 ± 13.285 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.127 ± 0.050 | 1.157 ± 0.033 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 35.173 ± 10.588 | 36.090 ± 5.654 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.026 ± 0.004 | 1.153 ± 0.134 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 22.619 ± 3.768 | 19.494 ± 3.986 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 29.938 ± 10.744 | - | 24.060 ± 1.683 | 7.899 ± 4.472 | 11.042 ± 3.272 | 19.463 ± 0.625 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 24.274 ± 8.570 | - | 18.906 ± 5.529 | 9.620 ± 7.414 | 7.783 ± 0.206 | 328.401 ± 243.056 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 100.851 ± 36.919 | 83.996 ± 12.789 | 39.436 ± 3.589 | 43.816 ± 4.118 | 82.208 ± 4.817 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 58.418 ± 4.629 | 61.011 ± 3.723 | 55.959 ± 7.807 | 35.001 ± 2.802 | 1986.284 ± 1156.883 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 48.981 ± 13.422 | - | 46.205 ± 3.606 | 22.952 ± 15.618 | 72.065 ± 7.812 | 39.511 ± 10.627 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 24.957 ± 2.105 | - | 22.160 ± 2.213 | 27.679 ± 5.568 | 67.044 ± 3.964 | 28.911 ± 12.845 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.202 ± 0.123 | 0.194 ± 0.051 | unsupported | 0.061 ± 0.044 | 0.042 ± 0.041 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 3.035 ± 0.324 | 2.992 ± 0.170 | unsupported | 0.972 ± 0.337 | 1.279 ± 1.597 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.202 ± 0.009 | 0.252 ± 0.085 | unsupported | 0.129 ± 0.050 | 0.077 ± 0.042 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 2.960 ± 1.252 | 1.510 ± 1.977 | unsupported | 0.856 ± 0.160 | 0.307 ± 0.032 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.082 ± 0.001 | 0.084 ± 0.011 | unsupported | 0.087 ± 0.002 | 0.265 ± 0.077 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.450 ± 0.175 | 1.506 ± 0.368 | unsupported | 1.382 ± 0.244 | 4.501 ± 1.722 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.125 ± 0.107 | 0.128 ± 0.006 | unsupported | 0.149 ± 0.041 | 0.134 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.994 ± 0.300 | 0.765 ± 0.060 | unsupported | 1.507 ± 0.302 | 1.270 ± 0.060 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.279 ± 0.022 | 0.276 ± 0.020 | unsupported | 0.351 ± 0.075 | 0.139 ± 0.051 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 5.465 ± 0.818 | 5.375 ± 0.342 | unsupported | 4.770 ± 0.116 | 2.001 ± 0.838 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.286 ± 0.023 | 0.290 ± 0.024 | unsupported | 0.380 ± 0.086 | 0.162 ± 0.038 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 2.396 ± 0.166 | 2.193 ± 0.220 | unsupported | 4.185 ± 0.403 | 0.523 ± 0.033 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.052 ± 0.003 | 0.085 ± 0.036 | unsupported | 0.047 ± 0.040 | 0.129 ± 0.100 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.752 ± 0.145 | 0.895 ± 0.238 | unsupported | 0.668 ± 0.134 | 0.792 ± 0.101 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.061 ± 0.002 | 0.080 ± 0.013 | unsupported | 0.117 ± 0.046 | 0.184 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.888 ± 0.071 | 0.902 ± 0.077 | unsupported | 0.628 ± 0.050 | 0.562 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.095 ± 0.002 | 0.112 ± 0.014 | unsupported | 0.129 ± 0.041 | 0.187 ± 0.022 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.844 ± 0.493 | 1.779 ± 0.150 | unsupported | 1.506 ± 0.151 | 2.815 ± 1.200 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.110 ± 0.006 | 0.129 ± 0.015 | unsupported | 0.156 ± 0.015 | 0.233 ± 0.012 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.267 ± 0.231 | 1.295 ± 0.204 | unsupported | 1.862 ± 0.599 | 0.792 ± 0.111 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.134 ± 0.007 | 0.165 ± 0.058 | unsupported | unsupported | 0.232 ± 0.114 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 2.570 ± 0.117 | 2.355 ± 0.246 | unsupported | unsupported | 3.056 ± 0.600 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.156 ± 0.017 | 0.177 ± 0.012 | unsupported | unsupported | 0.271 ± 0.025 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.531 ± 0.087 | 1.552 ± 0.105 | unsupported | unsupported | 1.125 ± 0.065 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.021 ± 0.017 | 0.015 ± 0.001 | unsupported | 0.009 ± 0.003 | 0.065 ± 0.019 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.115 ± 0.015 | 0.131 ± 0.050 | unsupported | 0.058 ± 0.007 | 0.388 ± 0.281 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.015 ± 0.001 | 0.020 ± 0.003 | unsupported | 0.064 ± 0.029 | 0.083 ± 0.017 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.093 ± 0.004 | 0.093 ± 0.004 | unsupported | 0.234 ± 0.108 | 0.162 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.031 ± 0.001 | 0.038 ± 0.003 | unsupported | 0.028 ± 0.006 | 0.131 ± 0.045 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.415 ± 0.054 | 0.403 ± 0.042 | unsupported | 0.352 ± 0.025 | 1.311 ± 0.220 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.036 ± 0.007 | 0.041 ± 0.005 | unsupported | 0.160 ± 0.039 | 0.086 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.472 ± 0.068 | 0.468 ± 0.010 | unsupported | 0.708 ± 0.177 | 0.477 ± 0.046 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.054 ± 0.002 | 0.053 ± 0.003 | unsupported | 0.087 ± 0.008 | 0.111 ± 0.019 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.878 ± 0.392 | 0.959 ± 0.079 | unsupported | 1.289 ± 0.052 | 2.369 ± 1.405 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.102 ± 0.024 | 0.088 ± 0.021 | unsupported | 0.176 ± 0.043 | 0.084 ± 0.003 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.449 ± 0.018 | 0.686 ± 0.342 | unsupported | 1.367 ± 0.270 | 0.463 ± 0.022 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.053 ± 0.001 | 0.054 ± 0.010 | unsupported | 0.091 ± 0.001 | 0.108 ± 0.033 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.987 ± 0.088 | 0.904 ± 0.030 | unsupported | 1.307 ± 0.063 | 1.673 ± 0.714 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.077 ± 0.031 | 0.082 ± 0.014 | unsupported | 0.172 ± 0.025 | 0.138 ± 0.039 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.813 ± 0.181 | 0.949 ± 0.396 | unsupported | 1.180 ± 0.343 | 0.489 ± 0.025 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.093 ± 0.005 | 0.103 ± 0.025 | unsupported | 0.116 ± 0.031 | 0.174 ± 0.066 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.650 ± 0.203 | 1.646 ± 1.058 | unsupported | 1.717 ± 0.045 | 3.198 ± 1.796 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.124 ± 0.005 | 0.131 ± 0.017 | unsupported | 0.158 ± 0.007 | 0.234 ± 0.009 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.114 ± 0.101 | 1.148 ± 0.037 | unsupported | 1.980 ± 0.373 | 0.799 ± 0.069 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.247 ± 0.019 | 0.236 ± 0.038 | unsupported | 0.320 ± 0.045 | 0.447 ± 0.098 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 4.540 ± 1.453 | 4.786 ± 0.580 | unsupported | 4.932 ± 0.561 | 8.782 ± 1.685 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.300 ± 0.015 | 0.387 ± 0.135 | unsupported | 0.444 ± 0.136 | 0.362 ± 0.116 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 3.301 ± 0.689 | 3.875 ± 1.375 | unsupported | 3.828 ± 1.036 | 2.180 ± 0.030 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.685 ± 0.276 | 0.954 ± 0.153 | unsupported | 0.150 ± 0.035 | 0.168 ± 0.086 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 13.596 ± 1.526 | 15.078 ± 3.399 | unsupported | 2.448 ± 0.113 | 2.499 ± 0.810 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 1.045 ± 0.346 | 1.385 ± 0.342 | unsupported | 0.269 ± 0.020 | 0.088 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 6.869 ± 0.248 | 8.065 ± 0.232 | unsupported | 2.283 ± 0.648 | 0.705 ± 0.052 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 22.816 ± 3.712 | - | unsupported | 25.494 ± 5.892 | - | 18.816 ± 1.981 | 19.037 ± 1.172 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 18.418 ± 4.275 | - | unsupported | 22.151 ± 1.004 | - | 20.179 ± 4.075 | 20.162 ± 1.693 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 15.247 ± 3.053 | - | unsupported | 12.641 ± 0.984 | - | 11.057 ± 0.764 | 12.838 ± 1.420 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 13.583 ± 0.890 | - | unsupported | 14.021 ± 2.745 | - | 16.884 ± 4.326 | 13.773 ± 0.983 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 12.606 ± 2.962 | - | unsupported | 12.045 ± 0.483 | - | 11.228 ± 1.075 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 13.384 ± 1.761 | - | unsupported | 14.326 ± 1.440 | - | 11.993 ± 3.568 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 27.463 ± 10.272 | - | unsupported | 20.482 ± 1.998 | - | 18.272 ± 0.509 | 18.611 ± 2.189 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 20.617 ± 3.441 | - | unsupported | 21.922 ± 3.861 | - | 19.580 ± 2.533 | 23.771 ± 6.436 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 58.899 ± 3.637 | - | unsupported | 12.967 ± 2.660 | - | 50.152 ± 0.743 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 28.410 ± 6.930 | - | unsupported | 14.693 ± 10.063 | - | 32.933 ± 7.574 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 51.815 ± 6.679 | - | unsupported | 12.043 ± 1.235 | - | 52.594 ± 8.877 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 21.447 ± 3.052 | - | unsupported | 19.783 ± 3.234 | - | 44.547 ± 16.042 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 21.014 ± 4.183 | - | unsupported | 23.831 ± 2.341 | - | 18.055 ± 2.172 | 18.969 ± 1.040 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 19.848 ± 1.099 | - | unsupported | 21.858 ± 2.371 | - | 19.700 ± 1.629 | 20.351 ± 3.263 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 12.421 ± 3.983 | - | unsupported | 14.888 ± 1.860 | - | 9.836 ± 0.097 | 11.451 ± 0.323 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 13.023 ± 0.291 | - | unsupported | 16.122 ± 2.923 | - | 13.815 ± 1.294 | 11.908 ± 1.428 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.527 ± 0.271 | unsupported | unsupported | 0.326 ± 0.120 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 12.501 ± 2.983 | unsupported | unsupported | 3.905 ± 1.087 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.913 ± 0.067 | unsupported | unsupported | 0.439 ± 0.135 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 10.259 ± 5.529 | unsupported | unsupported | 4.457 ± 1.318 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 23.046 ± 4.412 | - | unsupported | 29.033 ± 14.020 | - | 18.201 ± 1.304 | 19.240 ± 1.354 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 18.452 ± 2.253 | - | unsupported | 21.513 ± 1.241 | - | 24.072 ± 3.915 | 23.027 ± 2.644 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 7.906 ± 0.410 | - | 0.001 ± 0.000 | 6.578 ± 0.577 | 5.849 ± 0.706 | 18.174 ± 2.702 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 9.916 ± 3.475 | - | 0.001 ± 0.000 | 9.867 ± 3.711 | 5.770 ± 1.032 | 15.656 ± 3.161 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 9.636 ± 0.886 | - | 10.990 ± 2.058 | 10.234 ± 2.400 | 11.556 ± 1.169 | 15.394 ± 4.283 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 10.559 ± 0.629 | - | 9.918 ± 1.068 | 12.289 ± 0.329 | 10.202 ± 0.625 | 10.433 ± 2.186 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 11.648 ± 0.623 | - | 11.837 ± 1.567 | 14.078 ± 1.641 | 22.621 ± 6.699 | 25.820 ± 13.349 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 12.499 ± 1.817 | - | 12.400 ± 1.180 | 13.309 ± 1.544 | 12.912 ± 4.270 | 12.475 ± 1.958 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 7.233 ± 0.496 | - | 6.757 ± 0.657 | 13.406 ± 2.333 | 9.928 ± 1.454 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 5.486 ± 0.078 | - | 5.961 ± 0.515 | 12.944 ± 1.292 | 10.632 ± 1.747 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 11.609 ± 1.299 | - | 0.001 ± 0.000 | 14.377 ± 1.005 | 15.342 ± 3.047 | 14.128 ± 4.200 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 13.928 ± 2.685 | - | 0.004 ± 0.001 | 15.378 ± 2.285 | 11.434 ± 1.195 | 17.495 ± 6.643 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 39.212 ± 4.225 | - | 0.004 ± 0.015 | 50.215 ± 5.043 | 60.270 ± 5.949 | 219.826 ± 27.010 | 39.862 ± 19.658 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 17.193 ± 4.209 | - | 0.001 ± 0.009 | 75.026 ± 9.533 | 44.887 ± 13.121 | 233.287 ± 89.771 | 20.716 ± 3.436 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 7.960 ± 0.619 | - | 7.804 ± 0.616 | 10.020 ± 1.557 | 8.370 ± 1.844 | 12.212 ± 31.027 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 6.046 ± 0.479 | - | 6.619 ± 0.988 | 9.042 ± 2.927 | 6.024 ± 0.588 | 13.462 ± 2.168 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 8.588 ± 0.398 | - | 9.161 ± 0.451 | 9.503 ± 2.062 | 6.750 ± 1.641 | 10.630 ± 3.963 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 5.679 ± 0.401 | - | 6.460 ± 1.270 | 8.327 ± 3.212 | 6.001 ± 1.082 | 11.483 ± 2.384 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.003 ± 0.005 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.002 ± 0.001 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 21.017917 | 1313619.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 7.077833 | 442364.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 6.061708 | 378856.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.667875 | 229242.19 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.251875 | 328242.19 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 5.766250 | 360390.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 20.832750 | 1302046.88 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 21.027625 | 1314226.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 16.698292 | 1043643.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 16.748500 | 1046781.25 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.559125 | 534945.31 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 7.381917 | 461369.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.998708 | 374919.25 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 7.109792 | 444362.00 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 124.512209 | 7782013.06 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 79.201208 | 4950075.50 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 159.892791 | 9993299.44 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 148.032708 | 9252044.25 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 9.187208 | 574200.50 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.012667 | 375791.69 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 6.800250 | 425015.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.185375 | 386585.94 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 88.032458 | 5502028.62 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 74.770250 | 4673140.62 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 91.174750 | 5698421.88 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 82.767541 | 5172971.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 20.228584 | 1264286.50 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 18.365709 | 1147856.81 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 535.478250 | 33467390.62 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 540.242667 | 33765166.69 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 16.531167 | 1033197.94 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 16.819083 | 1051192.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 316.438458 | 19777403.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 363.960250 | 22747515.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 18.029125 | 1126820.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 18.512250 | 1157015.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 562.764125 | 35172757.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 577.435334 | 36089708.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 16.408000 | 1025500.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 18.452334 | 1153270.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 361.902125 | 22618882.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 311.904458 | 19494028.62 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.667708 | 41682.94 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.882667 | 60666.67 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.913709 | 201776.70 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.442792 | 194418.62 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.230250 | 1278781.25 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.779333 | 972416.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 24.280625 | 3035078.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.936542 | 2992067.75 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.954208 | 77409.50 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.236750 | 128699.22 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 12.937167 | 202143.23 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.111666 | 251744.78 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.455792 | 306974.00 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.846500 | 855812.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 23.682208 | 2960276.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.078375 | 1509796.88 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.976125 | 265251.95 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.552875 | 86763.67 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.273000 | 82390.62 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.344917 | 83514.33 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 36.009458 | 4501182.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.057708 | 1382213.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.603125 | 1450390.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.045333 | 1505666.62 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.589125 | 134205.08 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.525375 | 148833.98 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.011792 | 125184.25 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.176667 | 127760.42 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.156833 | 1269604.12 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.053167 | 1506645.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.954917 | 994364.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.116583 | 764572.88 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.867666 | 138557.28 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 22.484041 | 351313.14 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 17.864125 | 279126.95 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 17.669084 | 276079.44 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.007375 | 2000921.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.163167 | 4770395.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 43.722583 | 5465322.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 42.998209 | 5374776.12 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.346583 | 161665.36 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 24.333042 | 380203.78 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 18.320459 | 286257.17 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.570250 | 290160.16 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.183291 | 522911.37 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 33.478541 | 4184817.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 19.165250 | 2395656.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 17.547917 | 2193489.62 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.274667 | 129291.67 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.010250 | 47035.16 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.321417 | 51897.14 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.421875 | 84716.80 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.338166 | 792270.75 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.347416 | 668427.00 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.017125 | 752140.62 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.159625 | 894953.12 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.771875 | 183935.55 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.502667 | 117229.17 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.896541 | 60883.45 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.109666 | 79838.53 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.494250 | 561781.25 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.023958 | 627994.75 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.106208 | 888276.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.217333 | 902166.62 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.977500 | 187148.44 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.226708 | 128542.31 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.094458 | 95225.91 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.164417 | 111944.02 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 22.521917 | 2815239.62 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.050291 | 1506286.38 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.750250 | 1843781.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.229208 | 1778651.00 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.930542 | 233289.72 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.980958 | 155952.47 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.041291 | 110020.17 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.239875 | 128748.05 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.333958 | 791744.75 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.898125 | 1862265.62 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.135917 | 1266989.62 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 10.356250 | 1294531.25 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.834834 | 231794.28 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.562958 | 133796.22 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.569125 | 165142.58 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.445083 | 3055635.38 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 20.563458 | 2570432.25 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 18.841792 | 2355224.00 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.366667 | 271354.17 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 10.008375 | 156380.86 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.358042 | 177469.41 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.997333 | 1124666.62 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 12.249666 | 1531208.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.415125 | 1551890.62 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.152333 | 64880.20 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.568834 | 8888.03 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.336833 | 20888.02 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.943875 | 14748.05 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 3.104792 | 388099.00 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.467792 | 58474.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.919500 | 114937.50 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.050583 | 131322.88 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.341500 | 83460.94 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.115750 | 64308.59 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.933750 | 14589.84 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.265334 | 19770.84 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.296000 | 162000.00 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.873375 | 234171.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.746500 | 93312.50 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.741250 | 92656.25 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.381542 | 130961.59 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.821375 | 28458.98 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.956542 | 30570.97 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.435542 | 38055.34 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.491250 | 1311406.25 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.816542 | 352067.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.318958 | 414869.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.222208 | 402776.00 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.521917 | 86279.95 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.214958 | 159608.72 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.306250 | 36035.16 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.616125 | 40876.95 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.814458 | 476807.25 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.664917 | 708114.62 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.774167 | 471770.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.743375 | 467921.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.091958 | 110811.84 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.572792 | 87074.88 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.447458 | 53866.53 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.404750 | 53199.22 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.951292 | 2368911.50 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.311458 | 1288932.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.021541 | 877692.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.675042 | 959380.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.357167 | 83705.73 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.251333 | 175802.08 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.527709 | 101995.45 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.623333 | 87864.58 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.704750 | 463093.75 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.939958 | 1367494.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.595125 | 449390.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.484792 | 685599.00 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.942708 | 108479.81 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.793541 | 90524.08 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.366541 | 52602.20 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.469042 | 54203.78 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.380125 | 1672515.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.452750 | 1306593.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.895959 | 986994.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.231500 | 903937.50 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.839666 | 138119.78 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.010792 | 172043.62 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.943292 | 77238.94 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.278166 | 82471.34 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.908958 | 488619.75 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.436250 | 1179531.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.506917 | 813364.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.594750 | 949343.75 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.141833 | 174091.14 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.436417 | 116194.02 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.955125 | 93048.83 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.611083 | 103298.17 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.585417 | 3198177.12 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.732958 | 1716619.75 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.198167 | 1649770.88 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.169542 | 1646192.75 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.950208 | 233597.00 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.099500 | 157804.69 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.904250 | 123503.91 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.369166 | 130768.22 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.394834 | 799354.25 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.843250 | 1980406.25 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.908791 | 1113598.88 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.183042 | 1147880.25 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 28.576625 | 446509.77 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 20.472708 | 319886.06 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 15.816042 | 247125.66 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 15.081208 | 235643.88 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 70.259750 | 8782468.75 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 39.455250 | 4931906.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 36.317542 | 4539692.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 38.284500 | 4785562.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 23.138959 | 361546.23 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 28.443083 | 444423.17 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 19.194125 | 299908.20 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 24.787333 | 387302.08 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.436292 | 2179536.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 30.620791 | 3827598.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.406334 | 3300791.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 30.997250 | 3874656.25 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.767166 | 168236.97 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.616583 | 150259.11 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 43.822458 | 684725.91 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 61.057625 | 954025.39 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.989167 | 2498645.88 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.587584 | 2448448.00 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 108.768625 | 13596078.12 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 120.622833 | 15077854.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.614375 | 87724.61 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 17.239708 | 269370.44 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 66.886834 | 1045106.78 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 88.668375 | 1385443.36 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.638125 | 704765.62 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.265875 | 2283234.38 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 54.955083 | 6869385.38 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 64.516125 | 8064515.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 5.214000 | 325875.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.431000 | 526937.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 62.486542 | 3905408.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 200.023541 | 12501471.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 7.019125 | 438695.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 14.606083 | 912880.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 71.319042 | 4457440.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 164.137625 | 10258601.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013375 | 835.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001417 | 88.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014500 | 906.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001334 | 83.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.012334 | 770.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.042708 | 2669.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013750 | 859.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.029500 | 1843.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.010875 | 679.69 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.003542 | 221.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000167 | 10.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.013750 | 859.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.003750 | 234.38 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.011708 | 731.75 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.005375 | 335.94 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.012292 | 768.25 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002958 | 184.88 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `jax-cpu` is 27.6x faster than the slowest successful cell (`julia-base`, 72.403 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-direct` is 25.0x faster than the slowest successful cell (`julia-base`, 72.403 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-trace` is 25.2x faster than the slowest successful cell (`julia-base`, 72.403 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `jax-cpu` is 24.5x faster than the slowest successful cell (`julia-base`, 541.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `pytorch-cpu` is 28.6x faster than the slowest successful cell (`julia-base`, 541.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-direct` is 63.9x faster than the slowest successful cell (`julia-base`, 541.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-trace` is 63.9x faster than the slowest successful cell (`julia-base`, 541.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `jax-cpu` is 23.3x faster than the slowest successful cell (`julia-base`, 174.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`julia-base`, 174.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-direct` is 29.5x faster than the slowest successful cell (`julia-base`, 174.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-trace` is 29.0x faster than the slowest successful cell (`julia-base`, 174.182 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `jax-cpu` is 43.9x faster than the slowest successful cell (`julia-base`, 147.341 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `pytorch-cpu` is 12.1x faster than the slowest successful cell (`julia-base`, 147.341 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-direct` is 34.5x faster than the slowest successful cell (`julia-base`, 147.341 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-trace` is 34.2x faster than the slowest successful cell (`julia-base`, 147.341 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `jax-cpu` is 85.2x faster than the slowest successful cell (`julia-base`, 595.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `pytorch-cpu` is 52.1x faster than the slowest successful cell (`julia-base`, 595.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-direct` is 67.4x faster than the slowest successful cell (`julia-base`, 595.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-trace` is 67.4x faster than the slowest successful cell (`julia-base`, 595.126 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.3x faster than the slowest successful cell (`pytorch-cpu`, 18.607 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 18.607 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 15.226 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 15.226 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 15.226 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 20.864 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 20.864 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`pytorch-cpu`, 20.864 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 13.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 13.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 1160.9x faster than the slowest successful cell (`tenferro-direct`, 1.789 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 1760.9x faster than the slowest successful cell (`julia-base`, 2.861 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `pytorch-cpu` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 16.7x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 21.4x faster than the slowest successful cell (`jax-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 15.0x faster than the slowest successful cell (`jax-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 28.4x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 18.8x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 50.6x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 26.7x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 33.3x faster than the slowest successful cell (`pytorch-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 55.2x faster than the slowest successful cell (`pytorch-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `jax-cpu` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 60.0x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 27.0x faster than the slowest successful cell (`pytorch-cpu`, 0.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 67.8x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 26.0x faster than the slowest successful cell (`pytorch-cpu`, 0.079 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `jax-cpu` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 52.3x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 29.3x faster than the slowest successful cell (`pytorch-cpu`, 0.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `jax-cpu` is 13.5x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 93.1x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 38.7x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 26.5x faster than the slowest successful cell (`pytorch-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 25.6x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 58.5x faster than the slowest successful cell (`pytorch-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 23.4x faster than the slowest successful cell (`pytorch-cpu`, 0.073 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `jax-cpu` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 67.8x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 30.1x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 20.3x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.051 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`3x2x2`): `pytorch-cpu` is 88.8x faster than the slowest successful cell (`jax-cpu`, 0.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`3x2x2`): `tenferro-direct` is 264.5x faster than the slowest successful cell (`jax-cpu`, 0.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`3x2x2`): `tenferro-trace` is 126.0x faster than the slowest successful cell (`jax-cpu`, 0.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`1x64x24`): `pytorch-cpu` is 13.6x faster than the slowest successful cell (`jax-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`1x64x24`): `tenferro-direct` is 16.7x faster than the slowest successful cell (`jax-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`1x64x24`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`jax-cpu`, 0.175 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x2x2`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x2x2`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x4x4`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x4x4`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x2x2`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 23.5x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-trace` is 17.8x faster than the slowest successful cell (`jax-cpu`, 0.096 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 11.1x faster than the slowest successful cell (`jax-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `jax-cpu` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 54.1x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 33.9x faster than the slowest successful cell (`pytorch-cpu`, 0.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 43.7x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 22.3x faster than the slowest successful cell (`pytorch-cpu`, 0.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x64x24`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.113 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `jax-cpu` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 37.8x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 26.2x faster than the slowest successful cell (`pytorch-cpu`, 0.110 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 38.1x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 34.6x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 24.3x faster than the slowest successful cell (`pytorch-cpu`, 0.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 38.3x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 0.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 40.0x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`pytorch-cpu`, 0.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 29.2x faster than the slowest successful cell (`pytorch-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`pytorch-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 24.2x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 14.8x faster than the slowest successful cell (`pytorch-cpu`, 0.088 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `jax-cpu` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 0.140 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 55.2x faster than the slowest successful cell (`pytorch-cpu`, 0.140 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 30.9x faster than the slowest successful cell (`pytorch-cpu`, 0.140 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 34.6x faster than the slowest successful cell (`jax-cpu`, 0.111 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 25.4x faster than the slowest successful cell (`jax-cpu`, 0.111 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 30.2x faster than the slowest successful cell (`pytorch-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 24.0x faster than the slowest successful cell (`pytorch-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 28.5x faster than the slowest successful cell (`pytorch-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 25.2x faster than the slowest successful cell (`pytorch-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 27.1x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 28.7x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 18.0x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 28.0x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 18.8x faster than the slowest successful cell (`pytorch-cpu`, 0.119 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 25.4x faster than the slowest successful cell (`pytorch-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x2x2`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 19.3x faster than the slowest successful cell (`pytorch-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 0.102 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 16.0x faster than the slowest successful cell (`pytorch-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.044 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`1x32x32,rhs=1`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x2x2,rhs=1`): `tenferro-direct` is 34.6x faster than the slowest successful cell (`pytorch-cpu`, 0.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x32x32,rhs=1`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x4x4,rhs=1`): `tenferro-direct` is 18.7x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`3x2x2,rhs=1`): `tenferro-direct` is 15.0x faster than the slowest successful cell (`pytorch-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`3x4x4,rhs=1`): `tenferro-direct` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`4x4x4,rhs=1`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-direct` is 25.1x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x2x2,rhs=1`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x4x4,rhs=1`): `tenferro-direct` is 24.8x faster than the slowest successful cell (`pytorch-cpu`, 0.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x8x8,rhs=1`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 0.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=4, shape=`1x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=4, shape=`1x4x4`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 22.2x faster than the slowest successful cell (`jax-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=4, shape=`4x2x2`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svdvals` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 31.6x faster than the slowest successful cell (`jax-cpu`, 0.071 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=4, shape=`1024x16x16,rhs=1`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`julia-base`, 6.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `jax-cpu` is 24.6x faster than the slowest successful cell (`julia-base`, 390.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `pytorch-cpu` is 17.9x faster than the slowest successful cell (`julia-base`, 390.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`julia-base`, 390.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`julia-base`, 390.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 29.9x faster than the slowest successful cell (`julia-base`, 237.843 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 25.5x faster than the slowest successful cell (`julia-base`, 237.843 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`julia-base`, 237.843 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`julia-base`, 237.843 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `jax-cpu` is 38.4x faster than the slowest successful cell (`julia-base`, 332.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `pytorch-cpu` is 37.7x faster than the slowest successful cell (`julia-base`, 332.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-direct` is 42.9x faster than the slowest successful cell (`julia-base`, 332.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-trace` is 42.6x faster than the slowest successful cell (`julia-base`, 332.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `jax-cpu` is 34.1x faster than the slowest successful cell (`julia-base`, 261.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `pytorch-cpu` is 30.8x faster than the slowest successful cell (`julia-base`, 261.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-direct` is 26.2x faster than the slowest successful cell (`julia-base`, 261.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-trace` is 23.2x faster than the slowest successful cell (`julia-base`, 261.366 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `jax-cpu` is 21.3x faster than the slowest successful cell (`julia-base`, 644.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `pytorch-cpu` is 25.8x faster than the slowest successful cell (`julia-base`, 644.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-direct` is 31.8x faster than the slowest successful cell (`julia-base`, 644.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-trace` is 33.2x faster than the slowest successful cell (`julia-base`, 644.074 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `jax-cpu` is 25.1x faster than the slowest successful cell (`julia-base`, 385.770 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `pytorch-cpu` is 30.2x faster than the slowest successful cell (`julia-base`, 385.770 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`julia-base`, 385.770 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`julia-base`, 385.770 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 149.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-eager` is 13.3x faster than the slowest successful cell (`julia-base`, 149.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`julia-base`, 149.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 27.6x faster than the slowest successful cell (`julia-base`, 269.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 269.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 16.4x faster than the slowest successful cell (`julia-base`, 269.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`julia-base`, 269.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`julia-base`, 6.677 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `jax-cpu` is 76.4x faster than the slowest successful cell (`julia-base`, 947.353 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 55.2x faster than the slowest successful cell (`julia-base`, 947.353 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 57.0x faster than the slowest successful cell (`julia-base`, 947.353 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 57.5x faster than the slowest successful cell (`julia-base`, 947.353 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `jax-cpu` is 80.1x faster than the slowest successful cell (`julia-base`, 1010.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 66.9x faster than the slowest successful cell (`julia-base`, 1010.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 61.4x faster than the slowest successful cell (`julia-base`, 1010.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 62.2x faster than the slowest successful cell (`julia-base`, 1010.123 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 42.2x faster than the slowest successful cell (`julia-base`, 328.401 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 34.1x faster than the slowest successful cell (`julia-base`, 328.401 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`julia-base`, 328.401 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`julia-base`, 328.401 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `jax-cpu` is 56.7x faster than the slowest successful cell (`julia-base`, 1986.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `pytorch-cpu` is 35.5x faster than the slowest successful cell (`julia-base`, 1986.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-eager` is 34.0x faster than the slowest successful cell (`julia-base`, 1986.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-trace` is 32.6x faster than the slowest successful cell (`julia-base`, 1986.284 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 15.8x faster than the slowest successful cell (`tenferro-eager`, 1.385 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.4x faster than the slowest successful cell (`tenferro-eager`, 8.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 14066.4x faster than the slowest successful cell (`julia-base`, 18.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 11745.0x faster than the slowest successful cell (`julia-base`, 15.656 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 10834.6x faster than the slowest successful cell (`jax-cpu`, 15.342 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 4826.1x faster than the slowest successful cell (`julia-base`, 17.495 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 50245.9x faster than the slowest successful cell (`julia-base`, 219.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `strided-jl` is 11.3x faster than the slowest successful cell (`julia-base`, 233.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`julia-base`, 233.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 159894.9x faster than the slowest successful cell (`julia-base`, 233.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 333.6x faster than the slowest successful cell (`tenferro-direct`, 0.003 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 368.8x faster than the slowest successful cell (`tenferro-direct`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 136.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 85.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 146.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 153.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10881.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 108.8x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10319.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 25.8x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 207767.4 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2077.7x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 201376.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 503.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 189573.1 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1895.7x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 74051.2 GB/s at 0.004 ms. The conservative physical lower bound is 0.671 ms, so the cell is 185.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 30678.3 GB/s at 0.004 ms. The conservative physical lower bound is 1.342 ms, so the cell is 306.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 91993.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 230.0x faster than the bound.
