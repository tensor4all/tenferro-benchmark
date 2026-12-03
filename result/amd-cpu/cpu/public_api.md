# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261203_190043/run.yaml`
- Timestamp: `2026-12-03T19:00:43.683751+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261203_190043`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261203_190043/cpu_public_api_t1_20261203_190043.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261203_190043/cpu_public_api_t4_20261203_190043.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.799 ± 0.087 | - | 3.737 ± 0.069 | 4.654 ± 0.040 | 4.056 ± 0.169 | 6.176 ± 0.136 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.569 ± 0.026 | - | 2.494 ± 0.018 | 2.306 ± 0.068 | 3.327 ± 0.082 | 3.607 ± 0.366 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 129.298 ± 3.725 | - | 129.360 ± 4.750 | 126.560 ± 2.081 | 128.537 ± 1.262 | 148.594 ± 3.047 | 150.377 ± 4.921 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 42.201 ± 0.742 | - | 41.892 ± 0.575 | 42.222 ± 1.181 | 67.929 ± 2.336 | 148.512 ± 3.008 | 63.774 ± 1.893 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 107.565 ± 2.257 | - | 113.136 ± 2.249 | 94.826 ± 0.443 | 93.716 ± 0.994 | 136.017 ± 4.870 | 141.515 ± 3.568 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 44.355 ± 0.755 | - | 44.628 ± 0.513 | 31.285 ± 0.279 | 47.730 ± 0.308 | 130.851 ± 4.338 | 64.414 ± 3.203 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 48.490 ± 0.555 | - | 47.801 ± 0.548 | 43.773 ± 0.588 | 68.589 ± 0.195 | 47.111 ± 0.513 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 23.718 ± 0.594 | - | 23.592 ± 0.049 | 29.156 ± 0.796 | 29.870 ± 0.751 | 23.752 ± 0.348 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 47.752 ± 0.420 | - | unsupported | 43.942 ± 0.303 | 68.836 ± 0.710 | 50.059 ± 5.789 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 23.661 ± 0.236 | - | unsupported | 29.739 ± 0.630 | 30.019 ± 1.409 | 27.430 ± 4.708 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.579 ± 0.064 | - | 7.545 ± 0.151 | 11.727 ± 0.053 | 12.011 ± 0.128 | 11.957 ± 0.122 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 10.268 ± 0.057 | - | 10.260 ± 0.035 | 14.132 ± 0.514 | 17.626 ± 0.203 | 17.714 ± 0.100 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 71.183 ± 0.159 | - | 71.151 ± 0.229 | 112.686 ± 0.835 | 107.439 ± 1.270 | 87.410 ± 14.046 | 83.847 ± 1.161 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 31.165 ± 0.064 | - | 31.332 ± 0.137 | 43.393 ± 0.400 | 53.494 ± 0.784 | 84.741 ± 8.756 | 37.733 ± 9.290 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 115.753 ± 0.300 | - | 115.765 ± 0.269 | 156.630 ± 0.610 | 178.393 ± 1.487 | 148.932 ± 0.863 | 161.603 ± 21.561 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 49.480 ± 0.926 | - | 49.524 ± 0.319 | 63.872 ± 1.592 | 73.378 ± 0.365 | 152.157 ± 0.866 | 64.790 ± 33.500 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 73.056 ± 1.469 | - | 73.551 ± 2.430 | 70.441 ± 1.145 | 73.364 ± 1.049 | 80.491 ± 10.963 | 80.594 ± 2.206 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 25.555 ± 0.541 | - | 25.371 ± 0.829 | 24.220 ± 1.753 | 41.135 ± 0.896 | 78.113 ± 0.928 | 35.843 ± 1.351 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.555 ± 0.131 | - | 21.194 ± 0.279 | 24.271 ± 0.062 | 16.855 ± 0.287 | 4.234 ± 0.020 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.038 ± 0.190 | - | 9.233 ± 0.113 | 11.324 ± 0.081 | 2.506 ± 0.135 | 4.101 ± 0.027 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 7.578 ± 0.024 | - | 7.574 ± 0.096 | 9.861 ± 0.029 | 7.639 ± 0.027 | 9.110 ± 0.222 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.452 ± 0.029 | - | 4.444 ± 0.043 | 5.694 ± 0.046 | 7.984 ± 1.016 | 7.575 ± 0.244 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 4.674 ± 0.084 | - | 4.844 ± 0.089 | 5.627 ± 0.047 | 5.496 ± 0.069 | 5.800 ± 0.085 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.306 ± 0.137 | - | 3.269 ± 0.215 | 3.597 ± 0.109 | 4.995 ± 0.824 | 4.455 ± 0.164 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.675 ± 0.044 | - | 6.612 ± 0.077 | 7.790 ± 0.044 | 5.497 ± 0.040 | 5.423 ± 0.159 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.621 ± 0.150 | - | 6.811 ± 0.176 | 5.948 ± 0.088 | 6.344 ± 0.142 | 6.341 ± 1.619 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 48.165 ± 0.968 | - | 48.014 ± 0.341 | 43.239 ± 0.440 | 68.675 ± 0.908 | 47.227 ± 0.488 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 23.677 ± 0.107 | - | 23.819 ± 0.369 | 29.787 ± 2.582 | 30.118 ± 0.505 | 22.435 ± 0.096 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 50.497 ± 0.899 | - | unsupported | 51.877 ± 0.192 | 63.713 ± 2.004 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 22.901 ± 0.159 | - | unsupported | 25.815 ± 0.288 | 34.810 ± 0.488 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 126.046 ± 1.621 | - | 127.250 ± 3.020 | 126.698 ± 1.835 | 128.869 ± 2.047 | 143.890 ± 2.250 | 157.309 ± 3.826 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 41.746 ± 0.522 | - | 41.596 ± 0.973 | 41.814 ± 1.078 | 66.719 ± 2.975 | 143.896 ± 35.533 | 67.101 ± 13.883 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 138.247 ± 2.518 | - | 136.175 ± 4.482 | 137.624 ± 2.404 | 143.129 ± 1.002 | 152.787 ± 10.699 | 168.313 ± 5.136 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 46.749 ± 1.241 | - | 46.098 ± 3.772 | 46.719 ± 1.272 | 74.370 ± 0.870 | 157.447 ± 4.604 | 70.335 ± 6.915 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 28.107 ± 0.668 | - | 58.152 ± 0.297 | 76.979 ± 1.498 | 51.614 ± 0.189 | 81.021 ± 8.585 | 85.237 ± 9.818 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 12.676 ± 0.232 | - | 26.134 ± 0.705 | 33.131 ± 1.973 | 26.404 ± 0.864 | 82.594 ± 10.676 | 33.081 ± 10.688 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 10.353 ± 0.424 | - | 11.661 ± 0.659 | 36.555 ± 0.742 | 40.011 ± 0.326 | 38.306 ± 9.597 | 42.216 ± 7.704 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.667 ± 0.460 | - | 7.352 ± 0.375 | 13.039 ± 0.160 | 20.089 ± 0.626 | 36.634 ± 9.797 | 15.622 ± 16.353 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 23.042 ± 0.447 | - | 20.174 ± 0.309 | 53.070 ± 0.786 | 44.461 ± 1.091 | 21.396 ± 0.461 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 16.831 ± 1.482 | - | 14.955 ± 0.430 | 20.386 ± 0.699 | 24.830 ± 0.678 | 25.017 ± 0.964 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 28.226 ± 0.013 | - | 28.579 ± 0.035 | 57.470 ± 0.336 | 108.978 ± 0.869 | 77.003 ± 9.675 | 80.074 ± 9.151 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 11.903 ± 0.049 | - | 12.047 ± 0.036 | 22.617 ± 0.476 | 55.225 ± 0.697 | 68.906 ± 14.420 | 30.397 ± 18.484 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 136.659 ± 1.499 | - | 137.135 ± 3.575 | 137.145 ± 0.896 | 150.906 ± 2.756 | 153.136 ± 5.948 | 166.758 ± 3.834 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 45.667 ± 0.538 | - | 45.824 ± 0.697 | 46.314 ± 1.162 | 73.436 ± 0.767 | 154.413 ± 19.774 | 72.523 ± 0.811 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 20.424 ± 0.045 | - | 20.496 ± 0.061 | 45.207 ± 0.275 | 42.438 ± 0.951 | 76.197 ± 10.779 | 68.464 ± 12.005 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 8.418 ± 0.045 | - | 8.447 ± 0.013 | 17.101 ± 1.342 | 21.482 ± 0.308 | 63.225 ± 14.223 | 41.983 ± 18.819 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 20.437 ± 0.053 | - | 20.442 ± 0.051 | 32.718 ± 0.820 | 28.863 ± 0.230 | 38.138 ± 8.476 | 41.600 ± 10.041 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 8.136 ± 0.117 | - | 8.122 ± 0.023 | 11.683 ± 0.272 | 15.393 ± 0.462 | 38.734 ± 9.937 | 16.466 ± 10.393 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 25.325 ± 0.086 | - | 25.554 ± 0.069 | 51.141 ± 0.330 | 66.231 ± 0.673 | 83.875 ± 12.560 | 90.142 ± 12.676 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 10.593 ± 0.039 | - | 10.771 ± 0.032 | 19.576 ± 0.173 | 33.374 ± 0.697 | 84.157 ± 15.035 | 36.991 ± 20.244 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 13.225 ± 0.041 | - | 13.245 ± 0.035 | 33.274 ± 0.191 | 37.797 ± 0.254 | 46.541 ± 8.828 | 50.587 ± 9.731 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 5.648 ± 0.017 | - | 5.667 ± 0.092 | 12.153 ± 0.449 | 19.273 ± 0.231 | 46.982 ± 11.464 | 20.665 ± 10.311 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.323 ± 0.025 | 0.350 ± 0.012 | unsupported | unsupported | 0.531 ± 0.041 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.348 ± 0.013 | 0.414 ± 0.059 | unsupported | unsupported | 0.243 ± 0.045 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 141.297 ± 3.433 | - | 138.937 ± 2.508 | 138.193 ± 1.079 | 144.144 ± 2.956 | 153.132 ± 1.537 | 165.956 ± 0.538 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 46.195 ± 0.486 | - | 46.655 ± 1.164 | 46.470 ± 1.606 | 74.543 ± 1.510 | 160.612 ± 35.891 | 72.446 ± 3.131 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 137.680 ± 2.836 | - | 139.425 ± 4.403 | 138.483 ± 0.997 | 143.626 ± 2.504 | 153.571 ± 21.713 | 167.839 ± 1.205 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 46.074 ± 1.367 | - | 45.909 ± 1.040 | 46.578 ± 1.094 | 74.510 ± 2.271 | 160.414 ± 5.162 | 71.421 ± 1.283 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 136.696 ± 2.537 | - | 134.994 ± 1.281 | 138.478 ± 0.892 | 142.319 ± 2.103 | 152.859 ± 27.498 | 167.232 ± 3.274 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 46.339 ± 1.206 | - | 45.199 ± 0.847 | 46.625 ± 2.281 | 74.013 ± 2.310 | 153.846 ± 30.599 | 70.479 ± 2.799 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 127.389 ± 3.713 | - | 126.543 ± 3.969 | 128.201 ± 1.549 | 128.284 ± 3.756 | 142.953 ± 1.809 | 154.867 ± 0.958 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 41.666 ± 3.420 | - | 41.828 ± 0.705 | 41.687 ± 1.787 | 66.495 ± 0.513 | 143.746 ± 2.344 | 66.974 ± 1.385 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 57.889 ± 0.510 | - | 59.139 ± 0.173 | 64.078 ± 0.402 | 74.771 ± 0.543 | 125.601 ± 0.578 | 123.219 ± 16.853 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.666 ± 0.093 | - | 23.870 ± 1.079 | 22.272 ± 0.500 | 37.783 ± 0.735 | 125.795 ± 10.469 | 49.850 ± 14.676 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 17.054 ± 0.401 | - | 17.293 ± 0.473 | 12.745 ± 0.228 | 28.046 ± 0.639 | 12.886 ± 0.195 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.324 ± 0.227 | - | 7.829 ± 0.404 | 7.557 ± 0.849 | 14.595 ± 0.199 | 13.614 ± 0.287 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 2.013 ± 0.070 | - | 2.108 ± 0.053 | 24.865 ± 0.824 | 2.502 ± 0.023 | 1.468 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.904 ± 0.062 | - | 0.845 ± 0.027 | 11.203 ± 0.477 | 1.371 ± 0.045 | 1.463 ± 0.163 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 2.588 ± 0.052 | - | 2.586 ± 0.037 | 4.061 ± 0.010 | 3.132 ± 0.134 | 1.471 ± 0.120 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.289 ± 0.056 | - | 1.306 ± 0.083 | 2.321 ± 0.010 | 1.760 ± 0.035 | 1.658 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 16.688 ± 0.689 | - | 16.787 ± 0.709 | 12.868 ± 0.208 | 27.411 ± 0.406 | 13.144 ± 0.251 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 7.312 ± 0.221 | - | 7.664 ± 0.310 | 7.535 ± 0.251 | 14.430 ± 0.289 | 13.482 ± 0.498 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 2.002 ± 0.149 | - | 2.043 ± 0.032 | 23.592 ± 0.276 | 2.652 ± 0.008 | 1.426 ± 0.187 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.789 ± 0.020 | - | 0.808 ± 0.072 | 10.608 ± 0.431 | 1.402 ± 0.043 | 1.575 ± 0.083 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.535 ± 0.514 | - | 10.484 ± 0.204 | 16.302 ± 0.111 | 13.060 ± 0.512 | 6.825 ± 0.205 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 5.395 ± 0.187 | - | 5.336 ± 0.297 | 8.818 ± 0.079 | 6.994 ± 0.201 | 6.659 ± 0.379 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 11.720 ± 0.102 | - | 11.852 ± 0.120 | 11.622 ± 0.120 | 21.545 ± 0.416 | 11.770 ± 0.188 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 7.216 ± 1.113 | - | 7.034 ± 0.169 | 6.789 ± 0.213 | 11.334 ± 0.184 | 11.606 ± 0.184 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.294 ± 0.050 | - | 1.334 ± 0.049 | 2.459 ± 0.121 | 2.315 ± 0.224 | 1.208 ± 0.164 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.540 ± 0.279 | - | 0.529 ± 0.126 | 1.030 ± 0.110 | 1.840 ± 0.686 | 1.279 ± 0.094 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.595 ± 0.039 | - | 1.407 ± 0.129 | 1.104 ± 0.122 | 3.603 ± 0.163 | 1.197 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.700 ± 0.033 | - | 0.672 ± 0.040 | 0.398 ± 0.122 | 1.492 ± 0.249 | 1.364 ± 0.126 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 12.016 ± 0.573 | - | 11.936 ± 0.211 | 11.838 ± 0.350 | 21.197 ± 0.469 | 11.352 ± 0.420 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.312 ± 0.792 | - | 7.206 ± 0.649 | 7.269 ± 3.038 | 11.878 ± 0.281 | 11.647 ± 0.793 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.216 ± 0.180 | - | 1.295 ± 0.100 | 2.271 ± 0.650 | 2.212 ± 0.037 | 1.174 ± 0.188 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.449 ± 0.179 | - | 0.501 ± 0.046 | 0.963 ± 0.043 | 1.183 ± 0.056 | 1.177 ± 0.197 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.471 ± 0.102 | - | 1.593 ± 0.027 | 0.994 ± 0.066 | 3.638 ± 0.085 | 1.239 ± 0.066 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.679 ± 0.093 | - | 0.742 ± 0.064 | 0.390 ± 0.084 | 1.849 ± 0.118 | 1.277 ± 0.152 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.413 ± 0.086 | 1.340 ± 0.032 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.438 ± 0.026 | 0.418 ± 0.052 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 37.218 ± 0.184 | - | 39.347 ± 0.296 | 56.612 ± 0.269 | 74.848 ± 0.891 | 70.952 ± 13.748 | 78.398 ± 8.100 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 17.783 ± 0.429 | - | 17.925 ± 0.134 | 20.726 ± 0.445 | 41.615 ± 6.693 | 68.559 ± 12.127 | 34.891 ± 11.119 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 148.079 ± 2.299 | - | 147.113 ± 4.067 | 148.833 ± 3.144 | 250.148 ± 1.699 | 266.793 ± 3.395 | 268.142 ± 6.345 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 47.511 ± 0.322 | - | 47.084 ± 0.544 | 48.916 ± 0.760 | 127.451 ± 0.672 | 269.215 ± 2.628 | 110.817 ± 27.867 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 138.211 ± 2.885 | - | 140.193 ± 3.609 | 146.223 ± 3.804 | 160.221 ± 1.306 | 153.916 ± 5.555 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 48.590 ± 2.197 | - | 47.285 ± 0.945 | 53.485 ± 1.226 | 82.936 ± 1.932 | 158.991 ± 3.646 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 131.557 ± 2.178 | - | 130.417 ± 4.832 | 130.337 ± 1.082 | 133.054 ± 3.390 | 145.614 ± 2.573 | 152.078 ± 4.796 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 42.052 ± 1.483 | - | 41.886 ± 1.682 | 42.672 ± 1.574 | 69.890 ± 1.341 | 146.610 ± 9.513 | 63.431 ± 1.610 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 24.368 ± 0.071 | - | 24.889 ± 0.008 | 59.032 ± 1.826 | 108.350 ± 1.155 | 66.916 ± 13.956 | 76.242 ± 8.592 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.283 ± 0.046 | - | 10.473 ± 0.026 | 22.908 ± 0.313 | 54.931 ± 0.256 | 76.667 ± 11.144 | 42.548 ± 12.858 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 136.763 ± 2.744 | - | 135.236 ± 5.272 | 190.236 ± 3.628 | 138.984 ± 2.850 | 217.565 ± 8.438 | 223.039 ± 4.289 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 44.689 ± 0.467 | - | 44.412 ± 0.885 | 109.652 ± 45.597 | 70.209 ± 0.894 | 220.445 ± 3.268 | 94.913 ± 1.343 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 133.352 ± 3.334 | - | 135.694 ± 2.604 | 139.891 ± 2.901 | 145.597 ± 1.527 | 153.616 ± 7.331 | 169.347 ± 5.059 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 47.059 ± 2.496 | - | 46.021 ± 0.227 | 47.666 ± 1.304 | 73.720 ± 1.217 | 157.248 ± 7.261 | 69.521 ± 0.517 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 51.550 ± 0.068 | - | 51.944 ± 0.111 | 77.301 ± 0.381 | 41.448 ± 1.320 | 79.873 ± 13.251 | 88.800 ± 13.453 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 20.515 ± 0.231 | - | 20.614 ± 0.064 | 29.009 ± 0.323 | 20.863 ± 0.611 | 80.302 ± 15.474 | 34.615 ± 17.989 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 137.808 ± 3.615 | 136.490 ± 3.612 | unsupported | 148.983 ± 5.292 | 157.258 ± 3.056 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 48.289 ± 0.781 | 81.306 ± 2.422 | unsupported | 53.603 ± 0.491 | 82.936 ± 1.618 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 1.004 ± 0.044 | - | 1.118 ± 0.056 | 0.984 ± 0.066 | 1.294 ± 0.187 | 7.853 ± 3.970 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.385 ± 0.118 | - | 0.373 ± 0.115 | 0.479 ± 0.085 | 1.157 ± 0.233 | 7.831 ± 3.672 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 1.306 ± 0.233 | - | 1.389 ± 0.131 | 1.016 ± 0.136 | 1.118 ± 0.343 | 8.035 ± 4.162 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.585 ± 0.213 | - | 0.481 ± 0.205 | 0.411 ± 0.106 | 0.733 ± 0.281 | 2.263 ± 1.270 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.446 ± 0.098 | - | unsupported | 1.542 ± 0.112 | 1.408 ± 0.240 | 8.393 ± 6.625 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.684 ± 0.200 | - | unsupported | 0.901 ± 0.204 | 1.174 ± 0.181 | 7.864 ± 3.851 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.437 ± 0.019 | - | 0.478 ± 0.041 | 0.716 ± 0.035 | 0.423 ± 0.023 | 1.291 ± 0.111 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.358 ± 0.023 | - | 0.430 ± 0.070 | 0.358 ± 0.025 | 0.367 ± 0.017 | 1.273 ± 0.103 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.273 ± 0.140 | - | 1.179 ± 0.222 | 1.300 ± 0.034 | 1.132 ± 0.049 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.458 ± 0.208 | - | 0.424 ± 0.052 | 0.600 ± 0.111 | 0.706 ± 0.067 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.903 ± 0.105 | - | 1.037 ± 0.074 | 0.973 ± 0.166 | 1.096 ± 0.115 | 1.694 ± 10.989 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.413 ± 0.133 | - | 0.395 ± 0.019 | 0.564 ± 0.177 | 0.525 ± 0.183 | 9.127 ± 8.796 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.793 ± 0.028 | - | 0.894 ± 0.066 | 0.505 ± 0.022 | 0.498 ± 0.044 | 1.382 ± 0.045 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.185 ± 0.009 | - | 1.319 ± 0.011 | 0.661 ± 0.011 | 0.479 ± 0.068 | 1.347 ± 0.095 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.782 ± 0.022 | - | 0.002 ± 0.000 | 1.962 ± 0.204 | 1.687 ± 0.140 | 9.372 ± 2.584 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.737 ± 0.102 | - | 0.003 ± 0.000 | 1.449 ± 0.163 | 0.948 ± 0.059 | 9.550 ± 1.461 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.076 ± 0.001 | - | 0.077 ± 0.001 | 0.075 ± 0.001 | 0.095 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.135 ± 0.002 | - | 0.135 ± 0.003 | 0.125 ± 0.006 | 0.152 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.260 ± 0.012 | - | 0.260 ± 0.010 | 0.276 ± 0.011 | 0.340 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.049 ± 0.000 | - | 0.056 ± 0.004 | 0.148 ± 0.003 | 0.140 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.030 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.420 ± 0.014 | - | 0.429 ± 0.076 | 1.153 ± 0.007 | 0.695 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.017 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.038 ± 0.000 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.007 ± 0.000 | 0.032 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.076 ± 0.008 | - | 0.116 ± 0.000 | 0.085 ± 0.002 | 0.086 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.132 ± 0.001 | - | 0.186 ± 0.016 | 0.123 ± 0.001 | 0.153 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.253 ± 0.010 | - | 0.378 ± 0.010 | 0.338 ± 0.015 | 0.355 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.059 ± 0.002 | - | 0.098 ± 0.002 | 0.178 ± 0.002 | 0.132 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.005 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.262 ± 0.029 | - | 0.240 ± 0.007 | 1.369 ± 0.013 | 1.111 ± 0.222 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.020 ± 0.000 | - | 0.039 ± 0.019 | 0.058 ± 0.001 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | 0.023 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.546 ± 0.011 | - | 0.547 ± 0.014 | 0.723 ± 0.010 | 0.935 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.129 ± 0.013 | - | 2.144 ± 0.012 | 2.155 ± 0.008 | 2.780 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.711 ± 0.021 | - | 6.780 ± 0.260 | 6.618 ± 0.045 | 9.033 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.418 ± 0.016 | - | 2.449 ± 0.030 | 3.263 ± 0.028 | 2.647 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.103 ± 0.004 | - | 0.107 ± 0.005 | 0.124 ± 0.004 | 0.198 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.018 ± 0.001 | 0.034 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.035 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.030 ± 0.001 | 0.072 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.036 ± 0.001 | 0.077 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 19.702 ± 0.070 | - | 19.534 ± 0.116 | 26.091 ± 0.228 | 20.727 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.824 ± 0.006 | - | 0.825 ± 0.015 | 0.877 ± 0.008 | 0.987 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.002 | 0.026 ± 0.001 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.053 ± 0.001 | - | 0.055 ± 0.002 | 0.061 ± 0.004 | 0.134 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.561 ± 0.025 | - | 0.887 ± 0.001 | 0.729 ± 0.439 | 0.943 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.865 ± 0.002 | - | 0.870 ± 0.003 | 2.129 ± 0.008 | 2.230 ± 0.265 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.467 ± 0.013 | - | 2.485 ± 0.029 | 9.468 ± 0.098 | 5.928 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.419 ± 0.011 | - | 2.455 ± 0.044 | 2.305 ± 0.055 | 8.722 ± 5.948 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.106 ± 0.009 | - | 0.156 ± 0.003 | 0.178 ± 0.004 | 0.196 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | 0.027 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.017 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.004 | 0.030 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.033 ± 0.003 | 0.028 ± 0.001 | 0.056 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.019 ± 0.001 | 0.018 ± 0.005 | 0.042 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.028 ± 0.000 | - | 0.042 ± 0.003 | 0.035 ± 0.002 | 0.079 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 8.170 ± 0.044 | - | 8.213 ± 0.072 | 18.032 ± 7.255 | 27.979 ± 2.906 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.004 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.351 ± 0.017 | - | 0.356 ± 0.939 | 1.245 ± 0.014 | 2.975 ± 1.439 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | 0.031 ± 0.003 | 0.025 ± 0.001 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.054 ± 0.000 | - | 0.080 ± 0.002 | 0.060 ± 0.001 | 0.133 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.489 ± 0.011 | - | 0.488 ± 0.012 | 0.526 ± 0.014 | 0.497 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.926 ± 0.006 | - | 1.923 ± 0.010 | 1.942 ± 0.003 | 1.958 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.353 ± 0.032 | - | 6.313 ± 0.038 | 5.760 ± 0.082 | 6.541 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.729 ± 0.010 | - | 1.663 ± 0.018 | 1.341 ± 0.016 | 1.534 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.084 ± 0.003 | - | 0.087 ± 0.005 | 0.092 ± 0.010 | 0.168 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.028 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.020 ± 0.001 | - | 0.022 ± 0.000 | 0.027 ± 0.001 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.028 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.032 ± 0.001 | 0.050 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 13.702 ± 0.081 | - | 13.932 ± 0.035 | 10.688 ± 0.045 | 11.539 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.023 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.668 ± 0.010 | - | 0.676 ± 0.014 | 0.626 ± 0.014 | 0.785 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.024 ± 0.001 | 0.040 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.054 ± 0.002 | 0.119 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.488 ± 0.010 | - | 0.779 ± 0.012 | 0.803 ± 0.128 | 0.449 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.938 ± 0.007 | - | 1.943 ± 0.013 | 1.924 ± 0.008 | 1.325 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.309 ± 0.021 | - | 2.313 ± 0.023 | 8.496 ± 0.010 | 3.725 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.658 ± 0.009 | - | 1.749 ± 0.045 | 1.217 ± 0.040 | 1.813 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.085 ± 0.002 | - | 0.126 ± 0.004 | 0.135 ± 0.006 | 0.149 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.010 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.015 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.004 | 0.014 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.015 ± 0.001 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.032 ± 0.003 | 0.026 ± 0.001 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.001 | 0.027 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.017 ± 0.001 | 0.030 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.040 ± 0.003 | 0.031 ± 0.001 | 0.048 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.628 ± 0.086 | - | 5.314 ± 0.034 | 9.237 ± 0.156 | 14.565 ± 1.332 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.274 ± 0.014 | - | 0.280 ± 0.021 | 0.926 ± 0.005 | 0.456 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.028 ± 0.003 | 0.023 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.075 ± 0.003 | 0.053 ± 0.001 | 0.093 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.348 ± 0.016 | - | 0.354 ± 0.009 | 0.236 ± 0.013 | 0.451 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.568 ± 0.013 | - | 1.577 ± 0.020 | 0.947 ± 0.013 | 1.946 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.883 ± 0.022 | - | 4.893 ± 0.012 | 2.899 ± 0.009 | 6.552 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.899 ± 0.011 | - | 0.900 ± 0.005 | 0.551 ± 0.011 | 1.487 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.010 ± 0.003 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.061 ± 0.000 | - | 0.063 ± 0.000 | 0.041 ± 0.001 | 0.126 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.001 | 0.020 ± 0.006 | 0.035 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.019 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.021 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 7.168 ± 0.034 | - | 7.178 ± 0.039 | 4.363 ± 0.033 | 11.248 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.486 ± 0.009 | - | 0.493 ± 0.007 | 0.245 ± 0.017 | 0.775 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.039 ± 0.003 | - | 0.041 ± 0.000 | 0.032 ± 0.001 | 0.090 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.347 ± 0.022 | - | 0.599 ± 0.011 | 0.399 ± 0.014 | 0.437 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.578 ± 0.027 | - | 1.580 ± 0.186 | 0.950 ± 0.005 | 1.875 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.721 ± 0.009 | - | 1.729 ± 0.022 | 3.691 ± 0.019 | 3.591 ± 0.403 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.898 ± 0.007 | - | 1.164 ± 0.224 | 0.698 ± 0.012 | 1.804 ± 0.246 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.014 ± 0.002 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.061 ± 0.001 | - | 0.083 ± 0.002 | 0.057 ± 0.004 | 0.114 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.013 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.003 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.011 ± 0.003 | - | 0.012 ± 0.000 | 0.019 ± 0.004 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.024 ± 0.000 | 0.019 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.004 | 0.016 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.013 ± 0.005 | - | 0.014 ± 0.000 | 0.019 ± 0.002 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.030 ± 0.003 | 0.022 ± 0.006 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.484 ± 0.207 | - | 2.484 ± 0.024 | 5.272 ± 0.013 | 14.934 ± 4.695 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.005 | 0.018 ± 0.005 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.176 ± 0.002 | - | 0.183 ± 0.021 | 0.322 ± 0.015 | 0.459 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.022 ± 0.003 | 0.024 ± 0.003 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.039 ± 0.000 | - | 0.056 ± 0.002 | 0.032 ± 0.001 | 0.100 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.137 ± 0.001 | - | 0.140 ± 0.001 | 0.189 ± 0.002 | 0.139 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.269 ± 0.009 | - | 0.273 ± 0.032 | 0.258 ± 0.004 | 0.210 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.724 ± 0.023 | - | 0.728 ± 0.021 | 0.535 ± 0.012 | 0.598 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.130 ± 0.004 | - | 0.135 ± 0.003 | 0.185 ± 0.015 | 0.239 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.002 | 0.057 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.005 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.030 ± 0.002 | 0.055 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.014 ± 0.000 | 0.022 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.017 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.018 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.039 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.002 | 0.019 ± 0.000 | 0.048 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.016 ± 0.026 | - | 1.000 ± 0.009 | 1.323 ± 0.051 | 1.283 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.063 ± 0.000 | - | 0.065 ± 0.002 | 0.089 ± 0.001 | 0.123 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.005 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.001 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.137 ± 0.001 | - | 0.255 ± 0.011 | 0.171 ± 0.018 | 0.124 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.272 ± 0.009 | - | 0.467 ± 0.012 | 0.232 ± 0.016 | 0.239 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.327 ± 0.012 | - | 0.339 ± 0.012 | 0.381 ± 0.015 | 0.627 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.209 ± 0.001 | - | 0.214 ± 0.012 | 0.226 ± 0.020 | 0.218 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.025 ± 0.004 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.012 ± 0.009 | - | 0.020 ± 0.001 | 0.039 ± 0.002 | 0.031 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.025 ± 0.003 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.000 | - | 0.022 ± 0.003 | 0.042 ± 0.001 | 0.057 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.026 ± 0.005 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.030 ± 0.005 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.030 ± 0.003 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.007 ± 0.001 | - | 0.008 ± 0.000 | 0.026 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.030 ± 0.007 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.510 ± 0.013 | - | 0.516 ± 0.018 | 0.707 ± 0.040 | 1.006 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.028 ± 0.005 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.064 ± 0.002 | - | 0.108 ± 0.002 | 0.079 ± 0.001 | 0.161 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.001 | 0.020 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.032 ± 0.000 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.225 ± 0.009 | - | 0.230 ± 0.013 | 0.222 ± 0.002 | 0.323 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.669 ± 0.007 | - | 0.673 ± 0.012 | 0.529 ± 0.010 | 0.866 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.109 ± 0.008 | - | 2.143 ± 0.027 | 1.357 ± 0.014 | 2.335 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.467 ± 0.010 | - | 0.468 ± 0.017 | 0.565 ± 0.012 | 0.629 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.030 ± 0.000 | - | 0.032 ± 0.004 | 0.027 ± 0.002 | 0.076 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.026 ± 0.001 | - | 0.028 ± 0.000 | 0.030 ± 0.001 | 0.088 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | 0.029 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.001 | 0.011 ± 0.001 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.707 ± 0.010 | - | 3.693 ± 0.062 | 4.430 ± 0.044 | 4.788 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.222 ± 0.009 | - | 0.226 ± 0.010 | 0.175 ± 0.003 | 0.306 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.018 ± 0.001 | - | 0.020 ± 0.000 | 0.016 ± 0.000 | 0.041 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.229 ± 0.018 | - | 0.372 ± 0.013 | 0.325 ± 0.012 | 0.325 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.701 ± 0.010 | - | 1.001 ± 0.003 | 0.762 ± 0.004 | 0.862 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.867 ± 0.006 | - | 0.876 ± 0.015 | 2.022 ± 0.006 | 1.346 ± 0.086 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.470 ± 0.023 | - | 0.751 ± 0.012 | 0.511 ± 0.011 | 1.012 ± 1.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.030 ± 0.000 | - | 0.050 ± 0.002 | 0.045 ± 0.000 | 0.064 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.027 ± 0.000 | - | 0.046 ± 0.003 | 0.047 ± 0.001 | 0.071 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.004 | 0.011 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.028 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.019 ± 0.000 | 0.018 ± 0.000 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.865 ± 0.041 | - | 1.861 ± 0.026 | 3.757 ± 0.047 | 8.833 ± 1.902 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.118 ± 0.002 | - | 0.122 ± 0.003 | 0.289 ± 0.012 | 0.212 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.016 ± 0.000 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.030 ± 0.003 | 0.026 ± 0.000 | 0.039 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.198 ± 0.004 | - | 0.146 ± 0.009 | 0.099 ± 0.001 | 0.289 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.324 ± 0.057 | - | 0.268 ± 0.007 | 0.140 ± 0.004 | 0.375 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.763 ± 0.010 | - | 0.730 ± 0.024 | 0.408 ± 0.013 | 0.803 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.096 ± 0.001 | - | 0.104 ± 0.035 | 0.146 ± 0.003 | 0.186 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.002 | 0.019 ± 0.003 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.014 ± 0.003 | 0.030 ± 0.002 | 0.052 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.001 | 0.018 ± 0.001 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.001 | 0.017 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.020 ± 0.001 | 0.023 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.001 | - | 0.007 ± 0.002 | 0.018 ± 0.001 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.004 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.001 | 0.028 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.729 ± 0.011 | - | 0.781 ± 0.009 | 1.022 ± 0.003 | 0.996 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.001 | 0.022 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.049 ± 0.003 | - | 0.059 ± 0.021 | 0.082 ± 0.022 | 0.131 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.002 | 0.018 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.012 ± 0.002 | 0.021 ± 0.001 | 0.029 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.190 ± 0.002 | - | 0.256 ± 0.013 | 0.131 ± 0.001 | 0.280 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.317 ± 0.013 | - | 0.434 ± 0.009 | 0.172 ± 0.016 | 0.388 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.377 ± 0.032 | - | 0.373 ± 0.022 | 0.381 ± 0.012 | 0.853 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.143 ± 0.001 | - | 0.174 ± 0.079 | 0.204 ± 0.017 | 0.175 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.003 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.025 ± 0.005 | 0.043 ± 0.003 | 0.052 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.001 | 0.028 ± 0.003 | 0.018 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.001 | 0.029 ± 0.004 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.030 ± 0.003 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.003 | 0.023 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.027 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.030 ± 0.002 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.352 ± 0.013 | - | 0.448 ± 0.021 | 0.570 ± 0.017 | 0.784 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.029 ± 0.002 | 0.031 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.049 ± 0.001 | - | 0.087 ± 0.003 | 0.073 ± 0.000 | 0.173 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.029 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.021 ± 0.002 | 0.033 ± 0.003 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.191 ± 0.018 | - | 1.210 ± 0.049 | 1.545 ± 0.016 | 2.018 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.538 ± 0.047 | - | 3.535 ± 0.016 | 5.162 ± 0.042 | 5.168 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 11.102 ± 0.027 | - | 11.050 ± 0.023 | 16.082 ± 0.076 | 14.796 ± 0.114 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.259 ± 0.056 | - | 4.270 ± 0.042 | 5.741 ± 0.044 | 4.225 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.179 ± 0.008 | - | 0.181 ± 0.003 | 0.247 ± 0.019 | 0.238 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.152 ± 0.002 | - | 0.154 ± 0.002 | 0.206 ± 0.011 | 0.257 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.002 | 0.032 ± 0.001 | 0.047 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.031 ± 0.005 | 0.046 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | 0.066 ± 0.004 | 0.079 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.001 | 0.046 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.016 ± 0.001 | - | 0.018 ± 0.000 | 0.035 ± 0.001 | 0.051 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.044 ± 0.000 | - | 0.047 ± 0.002 | 0.079 ± 0.004 | 0.089 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 33.773 ± 0.298 | - | 33.818 ± 0.223 | 44.863 ± 0.185 | 33.846 ± 0.202 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.026 ± 0.004 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.411 ± 0.011 | - | 1.406 ± 0.022 | 1.668 ± 0.239 | 1.589 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | 0.056 ± 0.006 | 0.070 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.086 ± 0.005 | - | 0.088 ± 0.001 | 0.140 ± 0.005 | 0.162 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.185 ± 0.028 | - | 1.197 ± 0.775 | 1.521 ± 0.005 | 2.058 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.418 ± 0.013 | - | 1.432 ± 0.022 | 5.066 ± 0.063 | 2.745 ± 0.451 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.243 ± 0.022 | - | 4.282 ± 0.016 | 18.646 ± 0.140 | 7.699 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.285 ± 0.061 | - | 4.249 ± 0.061 | 4.722 ± 0.061 | 5.275 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.008 ± 0.004 | - | 0.010 ± 0.000 | 0.019 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.181 ± 0.009 | - | 0.271 ± 0.014 | 0.335 ± 0.020 | 0.261 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.006 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.153 ± 0.005 | - | 0.229 ± 0.014 | 0.287 ± 0.016 | 0.223 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.023 ± 0.001 | 0.032 ± 0.003 | 0.056 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.013 ± 0.007 | - | 0.013 ± 0.000 | 0.024 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.023 ± 0.001 | 0.029 ± 0.002 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.034 ± 0.000 | - | 0.053 ± 0.003 | 0.063 ± 0.001 | 0.074 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.015 ± 0.003 | 0.027 ± 0.005 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.028 ± 0.003 | 0.036 ± 0.005 | 0.050 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.045 ± 0.002 | - | 0.070 ± 0.002 | 0.078 ± 0.001 | 0.089 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 16.186 ± 0.355 | - | 15.948 ± 0.115 | 37.315 ± 0.280 | 74.076 ± 54.206 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.022 ± 0.001 | 0.036 ± 0.004 | 0.044 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.600 ± 0.019 | - | 0.605 ± 0.014 | 2.352 ± 0.019 | 0.897 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.049 ± 0.003 | 0.055 ± 0.002 | 0.084 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.086 ± 0.000 | - | 0.131 ± 0.001 | 0.140 ± 0.003 | 0.165 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.966 ± 0.002 | - | 0.975 ± 0.003 | 1.093 ± 0.006 | 1.318 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.181 ± 0.008 | - | 3.200 ± 0.018 | 4.379 ± 0.019 | 4.055 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.573 ± 0.135 | - | 10.547 ± 0.077 | 14.021 ± 0.417 | 12.406 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.250 ± 0.034 | - | 2.264 ± 0.026 | 2.536 ± 0.024 | 2.419 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.004 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.132 ± 0.002 | - | 0.135 ± 0.003 | 0.167 ± 0.011 | 0.188 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.005 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.095 ± 0.003 | - | 0.096 ± 0.001 | 0.135 ± 0.006 | 0.166 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.001 | 0.030 ± 0.001 | 0.042 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.030 ± 0.005 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.003 | 0.053 ± 0.001 | 0.076 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.006 | 0.033 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.032 ± 0.008 | 0.042 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.042 ± 0.000 | - | 0.044 ± 0.002 | 0.066 ± 0.003 | 0.085 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 18.070 ± 0.094 | - | 18.104 ± 0.082 | 19.904 ± 0.162 | 18.941 ± 0.625 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.002 | 0.021 ± 0.002 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.038 ± 0.003 | - | 1.045 ± 0.005 | 1.176 ± 0.021 | 1.134 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.028 ± 0.001 | - | 0.030 ± 0.001 | 0.048 ± 0.001 | 0.072 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.083 ± 0.000 | - | 0.084 ± 0.000 | 0.118 ± 0.005 | 0.142 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.959 ± 0.003 | - | 1.016 ± 0.638 | 1.046 ± 0.051 | 1.309 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 3.209 ± 0.011 | - | 3.223 ± 0.010 | 4.307 ± 0.115 | 2.104 ± 0.179 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.905 ± 0.008 | - | 3.929 ± 0.033 | 16.730 ± 0.051 | 6.257 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.232 ± 0.014 | - | 2.269 ± 0.037 | 2.775 ± 0.022 | 3.103 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.133 ± 0.003 | - | 0.197 ± 0.005 | 0.248 ± 0.016 | 0.209 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.007 ± 0.007 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.096 ± 0.003 | - | 0.148 ± 0.004 | 0.199 ± 0.015 | 0.185 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.022 ± 0.001 | 0.027 ± 0.002 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.011 ± 0.006 | - | 0.012 ± 0.000 | 0.022 ± 0.004 | 0.031 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.021 ± 0.003 | 0.026 ± 0.003 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.049 ± 0.002 | 0.054 ± 0.040 | 0.062 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.013 ± 0.006 | - | 0.014 ± 0.000 | 0.024 ± 0.003 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.026 ± 0.001 | 0.030 ± 0.001 | 0.043 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.043 ± 0.000 | - | 0.065 ± 0.003 | 0.066 ± 0.002 | 0.074 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.314 ± 0.137 | - | 8.284 ± 0.143 | 21.819 ± 0.142 | 24.994 ± 4.301 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.011 ± 0.011 | - | 0.020 ± 0.001 | 0.031 ± 0.004 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.419 ± 0.014 | - | 0.434 ± 0.018 | 1.752 ± 0.007 | 0.685 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.028 ± 0.001 | - | 0.044 ± 0.003 | 0.047 ± 0.005 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.085 ± 0.002 | - | 0.122 ± 0.001 | 0.118 ± 0.006 | 0.156 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.580 ± 0.009 | - | unsupported | 0.355 ± 0.009 | 0.804 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.977 ± 0.005 | - | unsupported | 1.937 ± 0.004 | 2.709 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.425 ± 0.022 | - | unsupported | 5.383 ± 0.043 | 6.874 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.187 ± 0.014 | - | unsupported | 1.151 ± 0.011 | 1.115 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.010 ± 0.001 | 0.016 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.058 ± 0.001 | - | unsupported | 0.063 ± 0.002 | 0.075 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.048 ± 0.003 | - | unsupported | 0.056 ± 0.004 | 0.071 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.002 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.027 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.032 ± 0.002 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 9.505 ± 0.085 | - | unsupported | 9.044 ± 0.057 | 8.557 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.028 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.462 ± 0.009 | - | unsupported | 0.422 ± 0.012 | 0.480 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.025 ± 0.000 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | 0.053 ± 0.002 | 0.071 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.586 ± 0.015 | - | unsupported | 0.586 ± 0.016 | 0.756 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.987 ± 0.017 | - | unsupported | 1.934 ± 0.013 | 1.424 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.953 ± 0.008 | - | unsupported | 7.680 ± 0.009 | 3.533 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.427 ± 0.260 | - | unsupported | 1.453 ± 0.022 | 1.456 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | 0.014 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.078 ± 0.002 | - | unsupported | 0.078 ± 0.030 | 0.085 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.017 ± 0.002 | 0.023 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.068 ± 0.002 | - | unsupported | 0.081 ± 0.004 | 0.093 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.017 ± 0.011 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.022 ± 0.004 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.028 ± 0.003 | 0.038 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.027 ± 0.012 | 0.030 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.031 ± 0.001 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.236 ± 0.026 | - | unsupported | 11.294 ± 0.062 | 11.992 ± 2.082 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.018 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.170 ± 0.001 | - | unsupported | 0.424 ± 0.015 | 0.317 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | 0.025 ± 0.001 | 0.046 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.044 ± 0.001 | - | unsupported | 0.053 ± 0.005 | 0.091 ± 0.008 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.487 ± 0.011 | - | unsupported | 0.954 ± 0.004 | 3.965 ± 0.028 | 2.513 ± 0.040 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.109 ± 0.005 | - | unsupported | 0.059 ± 0.005 | 0.143 ± 0.016 | 0.130 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.199 ± 0.003 | - | unsupported | 0.084 ± 0.002 | 0.203 ± 0.007 | 0.216 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.523 ± 0.021 | - | unsupported | 0.241 ± 0.002 | 0.549 ± 0.039 | 0.747 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.699 ± 0.019 | - | unsupported | 0.489 ± 0.015 | 1.089 ± 0.062 | 2.543 ± 1.075 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.194 ± 0.002 | - | unsupported | 0.063 ± 0.003 | 0.131 ± 0.033 | 0.097 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.329 ± 0.025 | - | unsupported | 0.081 ± 0.002 | 0.196 ± 0.003 | 0.188 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.239 ± 0.010 | - | unsupported | 0.160 ± 0.006 | 0.534 ± 0.022 | 0.688 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.571 ± 0.012 | - | unsupported | 0.371 ± 0.011 | 0.815 ± 0.016 | 0.407 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.055 ± 0.000 | - | unsupported | 0.045 ± 0.002 | 0.187 ± 0.004 | 0.068 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.070 ± 0.000 | - | unsupported | 0.060 ± 0.001 | 0.226 ± 0.007 | 0.107 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.217 ± 0.004 | - | unsupported | 0.167 ± 0.003 | 0.379 ± 0.018 | 0.200 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.319 ± 0.011 | - | unsupported | 0.557 ± 0.010 | 0.865 ± 0.090 | 0.418 ± 0.015 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.096 ± 0.000 | - | unsupported | 0.077 ± 0.002 | 0.196 ± 0.009 | 0.066 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.129 ± 0.001 | - | unsupported | 0.101 ± 0.003 | 0.238 ± 0.024 | 0.106 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.358 ± 0.010 | - | unsupported | 0.230 ± 0.013 | 0.388 ± 0.019 | 0.203 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.300 ± 0.010 | - | 0.293 ± 0.009 | 0.193 ± 0.011 | 0.398 ± 0.011 | 0.281 ± 0.018 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.074 ± 0.004 | 0.080 ± 0.013 | 0.053 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.049 ± 0.000 | 0.091 ± 0.016 | 0.103 ± 0.005 | 0.079 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.125 ± 0.001 | - | 0.125 ± 0.001 | 0.124 ± 0.003 | 0.173 ± 0.015 | 0.133 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.137 ± 0.001 | - | 0.143 ± 0.007 | 0.257 ± 0.013 | 0.420 ± 0.028 | 0.252 ± 0.019 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.067 ± 0.002 | - | 0.072 ± 0.002 | 0.124 ± 0.003 | 0.081 ± 0.005 | 0.052 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.085 ± 0.003 | 0.142 ± 0.004 | 0.169 ± 0.019 | 0.079 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.125 ± 0.006 | - | 0.208 ± 0.012 | 0.178 ± 0.012 | 0.193 ± 0.016 | 0.135 ± 0.022 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 41.173 ± 0.869 | - | 47.539 ± 1.387 | 62.296 ± 1.268 | 71.076 ± 0.261 | 53.430 ± 6.482 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 24.029 ± 0.157 | - | 24.202 ± 0.435 | 25.435 ± 3.601 | 60.967 ± 7.007 | 39.225 ± 6.176 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 23.431 ± 0.217 | - | 21.959 ± 0.629 | 26.615 ± 0.311 | 22.790 ± 0.278 | 21.999 ± 1.109 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 17.581 ± 0.432 | - | 13.251 ± 0.309 | 11.072 ± 0.219 | 14.126 ± 0.185 | 12.844 ± 0.304 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.343 ± 0.152 | - | 7.359 ± 0.126 | 8.066 ± 0.041 | 8.231 ± 0.115 | 8.062 ± 0.242 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 10.147 ± 0.018 | - | 10.157 ± 0.038 | 10.762 ± 0.102 | 11.981 ± 0.058 | 12.133 ± 0.285 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.943 ± 0.047 | - | 8.949 ± 0.127 | 8.912 ± 0.071 | 9.624 ± 0.035 | 9.118 ± 0.017 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 12.943 ± 0.166 | - | 13.003 ± 0.115 | 12.094 ± 0.388 | 14.349 ± 0.186 | 13.956 ± 0.090 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 19.853 ± 0.232 | - | 19.835 ± 0.266 | 19.666 ± 0.167 | 39.256 ± 0.236 | 14.831 ± 0.503 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 20.055 ± 0.239 | - | 20.072 ± 0.133 | 15.656 ± 0.457 | 32.998 ± 0.664 | 12.461 ± 0.618 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.339 ± 0.006 | 0.357 ± 0.010 | unsupported | 0.621 ± 0.007 | 0.765 ± 0.067 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.399 ± 0.053 | 6.540 ± 0.045 | unsupported | 9.040 ± 0.165 | 9.857 ± 0.068 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.366 ± 0.002 | 0.389 ± 0.014 | unsupported | 0.516 ± 0.065 | 1.275 ± 0.033 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.147 ± 0.740 | 4.266 ± 0.033 | unsupported | 5.555 ± 0.084 | 10.075 ± 0.243 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 34.072 ± 0.680 | - | 34.335 ± 0.719 | 44.498 ± 0.810 | 32.814 ± 0.357 | 27.916 ± 1.929 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 19.069 ± 0.153 | - | 18.556 ± 0.361 | 21.916 ± 0.236 | 20.471 ± 0.230 | 16.948 ± 0.383 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 16.284 ± 0.156 | 15.827 ± 0.101 | 9.231 ± 0.106 | 58.471 ± 0.528 | 9.811 ± 0.275 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.338 ± 0.280 | 9.943 ± 0.099 | 6.470 ± 0.108 | 55.209 ± 1.914 | 8.945 ± 0.063 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 23.162 ± 0.659 | - | 24.124 ± 0.377 | 35.050 ± 0.589 | 33.038 ± 0.198 | 25.137 ± 17.476 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 17.496 ± 0.300 | - | 17.286 ± 0.246 | 17.798 ± 2.699 | 25.141 ± 2.415 | 30.910 ± 9.713 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.604 ± 0.103 | - | 1.474 ± 0.041 | 1.616 ± 0.056 | 5.509 ± 0.325 | 2.730 ± 0.030 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.549 ± 0.083 | - | 0.712 ± 0.174 | 1.409 ± 0.083 | 3.324 ± 0.148 | 2.764 ± 0.055 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 17.126 ± 0.281 | - | 17.626 ± 0.060 | 21.234 ± 1.239 | 20.386 ± 0.255 | 19.522 ± 0.359 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 19.135 ± 0.281 | - | 19.474 ± 0.398 | 16.680 ± 0.183 | 21.948 ± 2.642 | 19.864 ± 2.183 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 17.107 ± 0.101 | - | 17.407 ± 0.097 | 21.235 ± 0.207 | 20.654 ± 0.121 | 19.818 ± 0.362 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 19.187 ± 0.149 | - | 19.399 ± 0.264 | 16.940 ± 0.065 | 21.980 ± 3.226 | 19.922 ± 2.932 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.114 ± 0.028 | 1.119 ± 0.009 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 21.329 ± 1.926 | 21.365 ± 0.218 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.115 ± 0.027 | 1.008 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 14.316 ± 1.097 | 14.067 ± 0.986 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.105 ± 0.014 | 1.114 ± 0.012 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 21.664 ± 0.291 | 21.671 ± 0.570 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.126 ± 0.023 | 1.124 ± 0.004 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 13.488 ± 0.815 | 13.168 ± 0.841 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 22.842 ± 0.543 | - | 22.488 ± 0.316 | 26.664 ± 0.211 | 22.297 ± 0.169 | 21.153 ± 1.415 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 17.590 ± 0.193 | - | 13.158 ± 0.424 | 11.330 ± 0.118 | 14.415 ± 0.847 | 12.684 ± 3.509 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 55.718 ± 1.028 | 55.375 ± 0.218 | 62.764 ± 0.951 | 66.746 ± 0.525 | 66.469 ± 1.615 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 55.640 ± 1.866 | 55.477 ± 1.008 | 38.588 ± 0.293 | 56.213 ± 1.025 | 53.581 ± 0.864 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 37.902 ± 1.294 | - | 37.431 ± 0.198 | 30.941 ± 0.392 | 133.939 ± 5.143 | 29.582 ± 0.205 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 19.121 ± 0.174 | - | 19.258 ± 0.546 | 25.603 ± 5.928 | 118.405 ± 15.271 | 20.126 ± 2.652 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.140 ± 0.004 | 0.141 ± 0.001 | unsupported | 0.159 ± 0.031 | 0.037 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.234 ± 0.008 | 2.221 ± 0.010 | unsupported | 2.517 ± 0.133 | 1.276 ± 0.060 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.082 ± 0.001 | 0.082 ± 0.001 | unsupported | 0.077 ± 0.015 | 0.146 ± 0.012 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.906 ± 0.008 | 0.907 ± 0.044 | unsupported | 1.033 ± 0.024 | 0.684 ± 0.209 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.078 ± 0.001 | 0.079 ± 0.000 | unsupported | 0.066 ± 0.002 | 0.238 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.245 ± 0.002 | 1.237 ± 0.004 | unsupported | 1.825 ± 0.043 | 2.676 ± 0.033 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.047 ± 0.001 | unsupported | 0.104 ± 0.008 | 0.160 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.574 ± 0.004 | 0.580 ± 0.317 | unsupported | 0.727 ± 0.014 | 1.114 ± 0.041 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.197 ± 0.001 | 0.198 ± 0.001 | unsupported | 0.288 ± 0.002 | 0.190 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 3.136 ± 0.008 | 3.123 ± 0.007 | unsupported | 4.510 ± 0.044 | 1.858 ± 0.030 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.086 ± 0.000 | 0.087 ± 0.001 | unsupported | 0.109 ± 0.003 | 0.149 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.195 ± 0.012 | 1.191 ± 0.007 | unsupported | 1.575 ± 0.172 | 0.983 ± 0.018 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.066 ± 0.003 | 0.090 ± 0.003 | unsupported | 0.165 ± 0.002 | 0.191 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.706 ± 0.019 | 0.763 ± 0.063 | unsupported | 1.818 ± 0.012 | 1.975 ± 0.130 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.141 ± 0.001 | 0.175 ± 0.002 | unsupported | 0.068 ± 0.001 | 0.183 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.484 ± 0.027 | 0.517 ± 0.024 | unsupported | 0.668 ± 0.012 | 1.210 ± 0.110 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.139 ± 0.002 | 0.148 ± 0.003 | unsupported | 0.140 ± 0.002 | 0.232 ± 0.027 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.749 ± 0.038 | 1.858 ± 0.084 | unsupported | 2.216 ± 0.042 | 2.421 ± 0.050 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.211 ± 0.003 | 0.239 ± 0.001 | unsupported | 0.064 ± 0.001 | 0.211 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.006 ± 0.041 | 1.019 ± 0.038 | unsupported | 0.740 ± 0.020 | 1.436 ± 0.051 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.158 ± 0.007 | 0.179 ± 0.003 | unsupported | unsupported | 0.254 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 2.069 ± 0.051 | 2.170 ± 0.091 | unsupported | unsupported | 3.571 ± 0.070 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.244 ± 0.002 | 0.284 ± 0.004 | unsupported | unsupported | 0.244 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.178 ± 0.008 | 1.275 ± 0.384 | unsupported | unsupported | 2.028 ± 0.239 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.012 ± 0.000 | 0.017 ± 0.000 | unsupported | 0.013 ± 0.001 | 0.051 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.108 ± 0.007 | 0.107 ± 0.007 | unsupported | 0.085 ± 0.010 | 0.223 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.031 ± 0.001 | 0.040 ± 0.002 | unsupported | 0.015 ± 0.000 | 0.038 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.112 ± 0.040 | 0.130 ± 0.017 | unsupported | 0.085 ± 0.008 | 0.160 ± 0.011 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.034 ± 0.002 | 0.047 ± 0.004 | unsupported | 0.112 ± 0.006 | 0.174 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.389 ± 0.005 | 0.436 ± 0.034 | unsupported | 1.530 ± 0.038 | 1.868 ± 0.049 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.076 ± 0.001 | 0.095 ± 0.004 | unsupported | 0.098 ± 0.002 | 0.162 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.302 ± 0.022 | 0.289 ± 0.031 | unsupported | 0.615 ± 0.063 | 1.559 ± 0.045 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.054 ± 0.001 | 0.055 ± 0.000 | unsupported | 0.117 ± 0.002 | 0.196 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.887 ± 0.002 | 0.866 ± 0.006 | unsupported | 1.853 ± 0.039 | 1.810 ± 0.052 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.037 ± 0.001 | unsupported | 0.083 ± 0.003 | 0.141 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.400 ± 0.002 | 0.401 ± 0.002 | unsupported | 0.711 ± 0.027 | 0.961 ± 0.026 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.056 ± 0.001 | 0.057 ± 0.000 | unsupported | 0.125 ± 0.002 | 0.200 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.916 ± 0.006 | 0.893 ± 0.009 | unsupported | 1.916 ± 0.041 | 1.772 ± 0.053 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.038 ± 0.002 | 0.038 ± 0.007 | unsupported | 0.091 ± 0.004 | 0.144 ± 0.005 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.417 ± 0.004 | 0.419 ± 0.007 | unsupported | 0.742 ± 0.016 | 1.250 ± 0.315 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.135 ± 0.003 | 0.149 ± 0.005 | unsupported | 0.142 ± 0.001 | 0.226 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.714 ± 0.044 | 1.803 ± 0.074 | unsupported | 1.236 ± 0.011 | 2.225 ± 0.065 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.209 ± 0.004 | 0.236 ± 0.002 | unsupported | 0.062 ± 0.002 | 0.202 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.028 ± 0.036 | 1.069 ± 0.023 | unsupported | 0.470 ± 0.003 | 1.729 ± 0.472 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.184 ± 0.001 | 0.184 ± 0.001 | unsupported | 0.280 ± 0.001 | 0.322 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 2.922 ± 0.006 | 2.910 ± 0.009 | unsupported | 4.367 ± 0.010 | 4.090 ± 0.046 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.082 ± 0.000 | 0.084 ± 0.001 | unsupported | 0.173 ± 0.004 | 0.220 ± 0.029 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.145 ± 0.002 | 1.145 ± 0.020 | unsupported | 1.579 ± 0.016 | 2.085 ± 0.027 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.771 ± 0.010 | 1.390 ± 0.013 | unsupported | 0.270 ± 0.003 | 0.235 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 19.501 ± 0.316 | 31.369 ± 0.461 | unsupported | 6.098 ± 0.221 | 2.457 ± 0.035 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.962 ± 0.032 | 1.696 ± 0.051 | unsupported | 0.192 ± 0.006 | 0.156 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 10.003 ± 0.315 | 23.638 ± 1.589 | unsupported | 2.419 ± 0.061 | 1.284 ± 0.033 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 30.858 ± 1.377 | - | unsupported | 30.702 ± 0.509 | - | 30.545 ± 0.522 | 35.830 ± 0.843 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 22.343 ± 0.255 | - | unsupported | 22.742 ± 1.429 | - | 31.994 ± 0.594 | 24.226 ± 2.029 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 23.488 ± 0.639 | - | unsupported | 27.536 ± 0.423 | - | 20.205 ± 0.928 | 21.146 ± 0.361 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 16.690 ± 0.590 | - | unsupported | 17.117 ± 0.636 | - | 21.102 ± 0.524 | 16.618 ± 0.279 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 15.080 ± 0.389 | - | unsupported | 24.267 ± 0.659 | - | 14.712 ± 0.277 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 15.974 ± 1.028 | - | unsupported | 15.872 ± 0.994 | - | 14.675 ± 0.184 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 31.482 ± 1.091 | - | unsupported | 30.244 ± 0.823 | - | 30.042 ± 0.584 | 36.176 ± 0.929 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 22.868 ± 1.027 | - | unsupported | 22.521 ± 1.164 | - | 32.488 ± 0.712 | 24.887 ± 2.398 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 50.596 ± 0.795 | - | unsupported | 51.501 ± 0.299 | - | 48.544 ± 0.200 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 22.891 ± 0.110 | - | unsupported | 25.715 ± 0.702 | - | 23.558 ± 0.137 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 50.528 ± 1.148 | - | unsupported | 51.441 ± 0.387 | - | 48.212 ± 0.195 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 22.937 ± 0.196 | - | unsupported | 25.660 ± 0.296 | - | 23.365 ± 0.254 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 30.948 ± 0.493 | - | unsupported | 29.983 ± 0.540 | - | 31.332 ± 2.078 | 35.556 ± 1.499 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 22.591 ± 1.285 | - | unsupported | 22.709 ± 0.504 | - | 31.818 ± 0.249 | 29.343 ± 2.678 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 24.630 ± 0.873 | - | unsupported | 24.090 ± 0.491 | - | 25.651 ± 0.728 | 28.590 ± 0.609 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 15.804 ± 0.424 | - | unsupported | 15.910 ± 1.262 | - | 25.216 ± 0.330 | 17.729 ± 0.948 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.552 ± 0.004 | unsupported | unsupported | 0.914 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 9.426 ± 0.038 | unsupported | unsupported | 13.149 ± 0.177 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.604 ± 0.002 | unsupported | unsupported | 0.578 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 6.428 ± 0.021 | unsupported | unsupported | 6.847 ± 0.049 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 30.705 ± 1.579 | - | unsupported | 31.235 ± 0.765 | - | 30.321 ± 0.837 | 35.649 ± 0.574 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 22.535 ± 0.475 | - | unsupported | 23.396 ± 1.115 | - | 32.271 ± 2.117 | 26.439 ± 0.732 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 110.683 ± 3.083 | - | 0.002 ± 0.000 | 110.944 ± 0.874 | 111.421 ± 2.335 | 136.691 ± 4.773 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 46.046 ± 0.540 | - | 0.002 ± 0.000 | 36.326 ± 1.317 | 57.986 ± 1.134 | 137.385 ± 3.674 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 68.803 ± 1.963 | - | 69.895 ± 1.081 | 68.422 ± 1.303 | 71.729 ± 1.192 | 77.965 ± 1.165 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 24.128 ± 0.819 | - | 23.044 ± 1.420 | 23.830 ± 0.753 | 38.563 ± 0.601 | 78.205 ± 1.260 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 221.575 ± 0.866 | - | 222.399 ± 1.002 | 220.129 ± 2.048 | 231.133 ± 0.971 | 259.851 ± 6.606 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 72.458 ± 0.920 | - | 71.902 ± 0.289 | 73.668 ± 7.288 | 114.552 ± 1.252 | 257.929 ± 5.583 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 62.956 ± 1.873 | - | 62.283 ± 1.911 | 73.628 ± 2.655 | 70.586 ± 0.667 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.717 ± 0.480 | - | 20.839 ± 0.249 | 25.063 ± 0.055 | 36.607 ± 1.403 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 138.797 ± 3.695 | - | 0.002 ± 0.000 | 126.096 ± 0.979 | 125.680 ± 3.294 | 156.960 ± 3.934 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 41.963 ± 0.797 | - | 0.002 ± 0.000 | 41.506 ± 0.756 | 54.589 ± 3.451 | 159.011 ± 3.680 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 91.148 ± 2.614 | - | 0.002 ± 0.000 | 82.347 ± 1.310 | 86.377 ± 0.684 | 219.367 ± 8.784 | 130.355 ± 10.704 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 30.859 ± 1.597 | - | 0.002 ± 0.000 | 80.183 ± 0.785 | 57.958 ± 1.775 | 214.335 ± 1.721 | 51.596 ± 1.999 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 60.421 ± 0.975 | - | 61.339 ± 1.513 | 66.781 ± 0.739 | 68.254 ± 2.433 | 82.967 ± 1.938 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 21.594 ± 0.201 | - | 21.500 ± 0.183 | 23.238 ± 1.566 | 34.238 ± 0.980 | 83.204 ± 0.958 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 61.913 ± 0.864 | - | 61.018 ± 0.837 | 66.481 ± 0.657 | 68.018 ± 3.843 | 83.119 ± 1.144 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 20.964 ± 0.688 | - | 20.978 ± 0.228 | 22.802 ± 0.456 | 33.912 ± 1.039 | 83.792 ± 3.135 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.493798 | 530862.38 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.165774 | 322860.88 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.607722 | 350482.62 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.889017 | 243063.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.560598 | 347537.38 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 6.625985 | 414124.06 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 22.609136 | 1413071.00 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 21.447756 | 1340484.75 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 7.005139 | 437821.19 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.682350 | 417646.88 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 12.238282 | 764892.62 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.933070 | 620816.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.417241 | 338577.56 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.711134 | 356945.88 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 157.709797 | 9856862.31 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 144.635726 | 9039732.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 102.382514 | 6398907.12 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 104.646115 | 6540382.19 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 20.407012 | 1275438.25 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.252646 | 515790.38 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.860504 | 366281.50 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.227315 | 389207.19 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 161.202619 | 10075163.69 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 88.878787 | 5554924.19 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 66.349446 | 4146840.38 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 68.262436 | 4266402.25 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.818573 | 1113660.81 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.906496 | 1119156.00 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 341.269623 | 21329351.44 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 341.832736 | 21364546.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.847607 | 1115475.44 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 16.125632 | 1007852.00 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 229.061332 | 14316333.25 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 225.069248 | 14066828.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.672633 | 1104539.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.826819 | 1114176.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 346.618673 | 21663667.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 346.743926 | 21671495.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 18.009518 | 1125594.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.987397 | 1124212.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 215.806379 | 13487898.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 210.688472 | 13168029.50 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.349367 | 36708.86 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.177999 | 159031.23 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.964878 | 140076.22 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.019019 | 140922.17 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.209424 | 1276178.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.132052 | 2516506.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.869255 | 2233656.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.770351 | 2221293.88 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.329764 | 145777.56 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.954936 | 77420.88 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.220538 | 81570.91 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.271282 | 82363.78 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.468214 | 683526.75 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.263425 | 1032928.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.249232 | 906154.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.256225 | 907028.12 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.219688 | 237807.62 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.218961 | 65921.27 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.001751 | 78152.36 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.059938 | 79061.53 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.404977 | 2675622.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.599686 | 1824960.75 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.957607 | 1244700.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.897494 | 1237186.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.223583 | 159743.48 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.672432 | 104256.75 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.000077 | 46876.20 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.035232 | 47425.50 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.911426 | 1113928.25 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.812989 | 726623.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.595838 | 574479.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.640721 | 580090.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.189964 | 190468.19 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.437751 | 288089.86 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.610057 | 197032.14 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.646315 | 197598.67 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.866160 | 1858270.00 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 36.080539 | 4510067.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.090248 | 3136281.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.982124 | 3122765.50 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.556352 | 149318.00 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.959776 | 108746.50 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.497150 | 85892.97 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.554487 | 86788.86 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.861857 | 982732.12 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.596728 | 1574591.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.558548 | 1194818.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.526237 | 1190779.62 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.222195 | 190971.80 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.546202 | 164784.41 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.251441 | 66428.77 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.784640 | 90385.00 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.796787 | 1974598.38 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.542432 | 1817804.00 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.645111 | 705638.88 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.105154 | 763144.25 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.713550 | 183024.22 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.363959 | 68186.86 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.042399 | 141287.48 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.213558 | 175211.84 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.678978 | 1209872.25 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.347775 | 668471.88 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.871314 | 483914.25 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.138529 | 517316.12 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.868074 | 232313.66 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.934915 | 139608.05 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.866086 | 138532.59 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.464964 | 147890.06 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.364208 | 2420526.00 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.724689 | 2215586.12 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.994182 | 1749272.75 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.867260 | 1858407.50 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.516084 | 211188.81 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.090361 | 63911.89 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.491536 | 210805.25 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.270096 | 238595.25 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.491000 | 1436375.00 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.917903 | 739737.88 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.045430 | 1005678.75 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.150244 | 1018780.50 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.279562 | 254368.16 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 10.113075 | 158016.80 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.434851 | 178669.55 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 28.570522 | 3571315.25 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 16.555389 | 2069423.63 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.357184 | 2169648.00 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.624301 | 244129.70 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.609135 | 243892.73 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.155460 | 283679.06 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.225860 | 2028232.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.425851 | 1178231.38 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 10.203875 | 1275484.38 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.268462 | 51069.72 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.815512 | 12742.38 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.790754 | 12355.53 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.065894 | 16654.59 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.785121 | 223140.12 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.676394 | 84549.25 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.861837 | 107729.62 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.855676 | 106959.50 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.423379 | 37865.30 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.944153 | 14752.39 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.963363 | 30677.55 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.552546 | 39883.53 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.280261 | 160032.62 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.681544 | 85193.00 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.895833 | 111979.12 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.040430 | 130053.75 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.111166 | 173611.97 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.197494 | 112460.84 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.173514 | 33961.16 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.011826 | 47059.78 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.946219 | 1868277.38 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.240557 | 1530069.62 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.108631 | 388578.88 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.488775 | 436096.88 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.351869 | 161747.95 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.276478 | 98069.97 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.848236 | 75753.69 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.091153 | 95174.27 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.469003 | 1558625.38 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.918308 | 614788.50 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.412727 | 301590.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.314896 | 289362.00 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.571445 | 196428.83 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.513750 | 117402.34 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.480233 | 54378.64 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.517002 | 54953.16 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.477089 | 1809636.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.821497 | 1852687.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.098613 | 887326.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.929479 | 866184.88 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.044348 | 141317.94 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.318720 | 83105.00 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.296241 | 35878.77 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.368475 | 37007.42 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.685081 | 960635.12 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.688297 | 711037.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.198295 | 399786.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.205158 | 400644.75 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.816068 | 200251.06 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.020369 | 125318.27 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.595276 | 56176.19 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.639488 | 56867.00 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.177931 | 1772241.38 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.331252 | 1916406.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.325473 | 915684.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.145950 | 893243.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.245349 | 144458.58 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.799023 | 90609.73 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.400194 | 37503.03 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.404482 | 37570.03 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.000582 | 1250072.75 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.932320 | 741540.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.337213 | 417151.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.348794 | 418599.25 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.456110 | 225876.72 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.111211 | 142362.67 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.617806 | 134653.22 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.520557 | 148758.70 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.796926 | 2224615.75 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.886669 | 1235833.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.715516 | 1714439.50 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.426043 | 1803255.38 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.942116 | 202220.56 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.949510 | 61711.09 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.387883 | 209185.67 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.109829 | 236091.08 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.830003 | 1728750.38 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.762683 | 470335.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.227828 | 1028478.50 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.551539 | 1068942.38 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.587541 | 321680.33 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.912568 | 279883.88 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.748071 | 183563.61 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.784588 | 184134.19 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 32.717717 | 4089714.62 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.933493 | 4366686.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.374538 | 2921817.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.283188 | 2910398.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.082045 | 220031.95 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.067861 | 172935.33 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.264008 | 82250.12 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.361409 | 83772.02 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.679748 | 2084968.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.632424 | 1579053.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.158425 | 1144803.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.158015 | 1144751.88 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.016139 | 234627.17 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.249698 | 269526.53 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 49.346003 | 771031.30 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 88.961611 | 1390025.17 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.658399 | 2457299.88 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 48.787825 | 6098478.12 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 156.010119 | 19501264.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 250.951233 | 31368904.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.989661 | 156088.45 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.265102 | 191642.22 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 61.547902 | 961685.97 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 108.527539 | 1695742.80 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.269698 | 1283712.25 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.348839 | 2418604.88 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 80.027382 | 10003422.75 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 189.102327 | 23637790.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.617990 | 913624.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.829646 | 551852.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 210.380409 | 13148775.56 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 150.808798 | 9425549.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.255047 | 578440.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.657029 | 603564.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 109.551693 | 6846980.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 102.845207 | 6427825.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023513 | 1469.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002454 | 153.38 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.024154 | 1509.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002334 | 145.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022982 | 1436.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007634 | 477.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000131 | 8.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.022192 | 1387.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.008145 | 509.06 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000150 | 9.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.022862 | 1428.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005731 | 358.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000210 | 13.12 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022752 | 1422.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006372 | 398.25 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.022231 | 1389.44 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003466 | 216.62 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020989 | 1311.81 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003277 | 204.81 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 11.324 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 24.865 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`pytorch-cpu`, 24.865 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 24.865 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 11.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 11.203 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 23.592 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 23.592 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 23.592 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 10.608 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 10.608 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 20.4x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 21.0x faster than the slowest successful cell (`julia-base`, 7.831 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`julia-base`, 7.864 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 17.4x faster than the slowest successful cell (`julia-base`, 9.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 16.2x faster than the slowest successful cell (`julia-base`, 9.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 22.1x faster than the slowest successful cell (`julia-base`, 9.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 23.1x faster than the slowest successful cell (`julia-base`, 9.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5316.2x faster than the slowest successful cell (`julia-base`, 9.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 9.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`julia-base`, 9.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3556.7x faster than the slowest successful cell (`julia-base`, 9.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x4x4`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`jax-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.8x faster than the slowest successful cell (`tenferro-eager`, 31.369 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 10.9x faster than the slowest successful cell (`tenferro-eager`, 1.696 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 18.4x faster than the slowest successful cell (`tenferro-eager`, 23.638 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 82692.4x faster than the slowest successful cell (`julia-base`, 136.691 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 56911.8x faster than the slowest successful cell (`julia-base`, 137.385 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 92711.1x faster than the slowest successful cell (`julia-base`, 156.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 64272.8x faster than the slowest successful cell (`julia-base`, 159.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 138576.7x faster than the slowest successful cell (`julia-base`, 219.367 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 94213.1x faster than the slowest successful cell (`julia-base`, 214.335 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 205.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 173.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 158.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 109.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 198.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 187.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 9511.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 95.1x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 6245.4 GB/s at 0.003 ms. The conservative physical lower bound is 0.042 ms, so the cell is 15.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 162392.9 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1623.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 111199.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 278.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 158556.1 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1585.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 108502.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 271.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 84786.9 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 847.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 58996.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 147.5x faster than the bound.
