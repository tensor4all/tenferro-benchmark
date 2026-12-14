# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261214_185752/run.yaml`
- Timestamp: `2026-12-14T18:57:52.402206+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261214_185752`.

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261214_185752/cpu_public_api_t1_20261214_185752.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261214_185752/cpu_public_api_t4_20261214_185752.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.656 ± 0.034 | - | 3.583 ± 0.018 | 4.494 ± 0.024 | 3.889 ± 0.022 | 4.904 ± 2.370 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.500 ± 0.056 | - | 2.491 ± 0.021 | 2.268 ± 0.021 | 3.046 ± 0.062 | 6.907 ± 5.840 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 127.835 ± 6.673 | - | 133.398 ± 9.559 | 132.135 ± 2.015 | 136.368 ± 0.989 | 151.639 ± 9.415 | 152.774 ± 5.926 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 41.100 ± 0.407 | - | 40.964 ± 1.696 | 41.498 ± 0.983 | 66.508 ± 1.496 | 147.876 ± 3.986 | 61.212 ± 0.216 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 107.625 ± 0.902 | - | 112.227 ± 1.649 | 99.937 ± 1.430 | 93.129 ± 1.926 | 135.167 ± 7.570 | 176.355 ± 3.298 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 43.912 ± 0.312 | - | 43.486 ± 0.442 | 31.181 ± 0.421 | 47.223 ± 0.623 | 130.747 ± 3.898 | 61.202 ± 1.569 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 46.724 ± 0.225 | - | 46.772 ± 0.237 | 42.339 ± 0.268 | 66.408 ± 0.145 | 46.656 ± 0.203 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 23.592 ± 0.346 | - | 23.373 ± 0.175 | 28.962 ± 2.338 | 29.472 ± 0.644 | 23.341 ± 0.216 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 46.576 ± 0.127 | - | unsupported | 42.740 ± 0.314 | 66.893 ± 0.431 | 47.147 ± 5.062 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 23.331 ± 0.218 | - | unsupported | 29.333 ± 0.641 | 29.488 ± 1.655 | 27.005 ± 4.447 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.410 ± 0.027 | - | 7.449 ± 0.023 | 11.611 ± 0.063 | 11.975 ± 0.120 | 11.886 ± 0.035 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 10.280 ± 0.079 | - | 10.331 ± 0.038 | 14.176 ± 0.091 | 17.495 ± 0.070 | 17.733 ± 0.315 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 71.085 ± 0.577 | - | 71.123 ± 0.071 | 109.993 ± 1.202 | 106.343 ± 2.408 | 83.689 ± 9.865 | 83.910 ± 3.049 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 31.109 ± 0.259 | - | 31.383 ± 0.304 | 43.014 ± 0.547 | 53.328 ± 1.413 | 83.840 ± 10.230 | 36.964 ± 1.519 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 115.817 ± 3.828 | - | 115.704 ± 0.062 | 155.709 ± 0.902 | 177.463 ± 1.350 | 199.284 ± 1.580 | 154.374 ± 16.005 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 49.309 ± 0.124 | - | 49.580 ± 0.789 | 63.565 ± 1.678 | 72.961 ± 0.499 | 153.247 ± 3.368 | 62.251 ± 13.047 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 74.166 ± 1.611 | - | 72.936 ± 2.622 | 73.612 ± 0.813 | 77.123 ± 3.323 | 80.838 ± 2.547 | 79.748 ± 1.778 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 25.220 ± 0.435 | - | 23.980 ± 0.922 | 23.356 ± 0.528 | 37.982 ± 1.880 | 79.225 ± 0.997 | 32.909 ± 0.318 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.421 ± 0.096 | - | 20.848 ± 0.260 | 24.241 ± 0.116 | 16.751 ± 0.692 | 4.168 ± 0.097 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.074 ± 0.084 | - | 9.125 ± 0.025 | 11.356 ± 0.405 | 2.904 ± 0.376 | 4.126 ± 0.093 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 7.434 ± 0.019 | - | 7.400 ± 0.065 | 8.991 ± 0.046 | 7.575 ± 0.280 | 9.241 ± 0.518 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.394 ± 0.893 | - | 4.427 ± 0.033 | 5.669 ± 0.051 | 6.994 ± 0.156 | 7.416 ± 1.794 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 4.491 ± 0.010 | - | 4.548 ± 0.004 | 5.417 ± 0.032 | 5.140 ± 0.059 | 4.835 ± 0.091 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.212 ± 0.022 | - | 3.141 ± 0.031 | 3.547 ± 0.037 | 4.995 ± 1.015 | 4.472 ± 0.371 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.448 ± 0.030 | - | 6.451 ± 0.052 | 7.727 ± 0.150 | 5.448 ± 0.069 | 5.373 ± 0.076 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.439 ± 0.041 | - | 6.411 ± 0.040 | 5.856 ± 0.029 | 6.022 ± 0.024 | 6.298 ± 0.385 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 46.847 ± 0.113 | - | 46.872 ± 0.081 | 42.551 ± 0.688 | 66.739 ± 0.445 | 44.156 ± 0.288 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 23.292 ± 0.178 | - | 23.225 ± 0.146 | 28.983 ± 0.302 | 29.433 ± 0.365 | 22.246 ± 0.266 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 48.268 ± 0.200 | - | unsupported | 51.880 ± 0.512 | 61.539 ± 0.741 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 23.124 ± 0.171 | - | unsupported | 25.258 ± 0.152 | 34.832 ± 1.590 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 123.363 ± 3.378 | - | 123.521 ± 2.957 | 130.551 ± 1.707 | 138.500 ± 2.072 | 147.378 ± 7.317 | 156.922 ± 5.141 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 41.892 ± 0.622 | - | 41.495 ± 0.262 | 40.871 ± 0.646 | 66.678 ± 1.025 | 145.376 ± 3.764 | 65.496 ± 5.752 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 137.614 ± 3.739 | - | 139.881 ± 7.867 | 140.076 ± 4.970 | 145.754 ± 6.382 | 163.218 ± 15.461 | 181.353 ± 9.194 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 47.030 ± 1.576 | - | 79.874 ± 5.241 | 45.725 ± 1.325 | 72.531 ± 1.554 | 155.524 ± 8.791 | 73.501 ± 11.490 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 27.354 ± 0.258 | - | 57.902 ± 0.608 | 76.367 ± 1.697 | 51.789 ± 0.655 | 81.792 ± 7.983 | 88.400 ± 8.619 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 12.607 ± 0.280 | - | 25.626 ± 0.381 | 32.585 ± 0.529 | 26.137 ± 0.254 | 81.863 ± 9.677 | 32.902 ± 8.102 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 10.131 ± 0.189 | - | 9.950 ± 0.203 | 38.959 ± 1.092 | 41.243 ± 0.643 | 37.851 ± 8.336 | 50.587 ± 7.220 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.139 ± 0.292 | - | 6.968 ± 0.209 | 12.526 ± 0.532 | 25.691 ± 3.581 | 44.895 ± 9.979 | 14.355 ± 14.705 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 22.817 ± 0.443 | - | 23.325 ± 0.806 | 54.364 ± 1.941 | 45.241 ± 1.477 | 25.493 ± 0.881 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 13.661 ± 0.197 | - | 13.993 ± 0.279 | 19.637 ± 0.382 | 23.636 ± 0.283 | 24.112 ± 3.138 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 28.265 ± 0.081 | - | 28.356 ± 0.023 | 58.334 ± 1.308 | 109.238 ± 0.228 | 74.894 ± 9.045 | 72.779 ± 8.137 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 11.860 ± 0.043 | - | 11.870 ± 0.070 | 21.596 ± 0.346 | 55.267 ± 0.303 | 69.809 ± 13.741 | 29.022 ± 15.713 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 134.792 ± 7.082 | - | 136.424 ± 4.883 | 141.314 ± 3.436 | 155.563 ± 4.275 | 154.636 ± 4.876 | 172.331 ± 2.356 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 45.984 ± 0.563 | - | 45.712 ± 0.684 | 44.949 ± 1.633 | 78.145 ± 1.435 | 158.426 ± 6.525 | 69.796 ± 2.994 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 20.417 ± 0.057 | - | 20.738 ± 0.094 | 45.024 ± 1.548 | 44.001 ± 1.041 | 65.625 ± 12.365 | 68.572 ± 11.359 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 8.411 ± 0.064 | - | 8.649 ± 0.018 | 16.643 ± 0.243 | 26.460 ± 1.038 | 74.986 ± 14.426 | 27.328 ± 14.418 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 20.645 ± 0.067 | - | 20.394 ± 0.066 | 33.289 ± 1.201 | 30.060 ± 0.256 | 38.705 ± 8.336 | 41.817 ± 10.558 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 8.086 ± 0.010 | - | 8.212 ± 0.242 | 11.575 ± 0.276 | 14.266 ± 0.279 | 47.425 ± 11.021 | 17.561 ± 10.019 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 25.612 ± 0.042 | - | 25.223 ± 0.075 | 51.173 ± 1.958 | 67.690 ± 0.871 | 85.425 ± 11.373 | 90.375 ± 12.672 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 10.871 ± 0.032 | - | 10.566 ± 0.021 | 18.990 ± 0.233 | 52.263 ± 9.162 | 84.269 ± 13.524 | 38.616 ± 26.300 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 13.253 ± 0.057 | - | 13.254 ± 0.040 | 33.193 ± 0.708 | 37.684 ± 0.200 | 46.695 ± 8.972 | 50.569 ± 8.450 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 5.643 ± 0.025 | - | 5.742 ± 0.035 | 11.899 ± 0.180 | 18.880 ± 0.335 | 46.956 ± 10.187 | 20.735 ± 9.054 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.313 ± 0.010 | 0.335 ± 0.008 | unsupported | unsupported | 0.518 ± 0.009 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.351 ± 0.009 | 0.398 ± 0.008 | unsupported | unsupported | 0.389 ± 0.048 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 141.440 ± 1.969 | - | 136.762 ± 2.851 | 142.289 ± 10.458 | 152.797 ± 2.583 | 160.778 ± 3.647 | 175.824 ± 10.125 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 45.820 ± 0.941 | - | 45.101 ± 1.050 | 44.629 ± 1.613 | 73.058 ± 1.012 | 159.626 ± 18.687 | 74.225 ± 6.433 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 138.175 ± 7.206 | - | 143.782 ± 8.184 | 145.108 ± 4.521 | 146.925 ± 4.535 | 167.359 ± 2.583 | 176.601 ± 8.925 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 45.228 ± 0.934 | - | 44.170 ± 0.281 | 45.327 ± 3.431 | 73.259 ± 2.077 | 161.095 ± 5.121 | 70.853 ± 0.823 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 135.871 ± 4.380 | - | 136.259 ± 7.129 | 141.157 ± 6.413 | 148.845 ± 9.740 | 154.315 ± 8.469 | 173.836 ± 4.152 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 46.567 ± 0.740 | - | 45.335 ± 0.499 | 45.623 ± 0.522 | 71.564 ± 0.791 | 158.689 ± 35.563 | 70.857 ± 1.981 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 124.928 ± 3.946 | - | 127.628 ± 7.126 | 129.611 ± 1.111 | 138.031 ± 1.823 | 146.241 ± 2.171 | 159.935 ± 1.927 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 42.136 ± 0.725 | - | 41.616 ± 1.655 | 40.742 ± 0.783 | 66.274 ± 0.723 | 147.358 ± 16.281 | 66.770 ± 21.306 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 57.848 ± 0.090 | - | 58.197 ± 0.266 | 62.908 ± 1.207 | 75.204 ± 0.664 | 126.073 ± 0.480 | 123.239 ± 15.542 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 23.516 ± 0.134 | - | 23.782 ± 0.650 | 21.904 ± 0.269 | 37.520 ± 0.221 | 126.148 ± 10.029 | 50.267 ± 14.862 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 16.475 ± 0.074 | - | 16.106 ± 0.371 | 13.819 ± 0.713 | 29.719 ± 1.529 | 14.417 ± 0.310 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.364 ± 0.479 | - | 7.178 ± 0.736 | 6.171 ± 0.214 | 14.621 ± 0.889 | 14.284 ± 0.746 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.817 ± 0.068 | - | 1.905 ± 0.081 | 24.157 ± 0.421 | 2.429 ± 0.053 | 1.228 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.822 ± 0.131 | - | 0.838 ± 0.029 | 11.305 ± 0.247 | 1.324 ± 0.030 | 1.360 ± 0.145 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 2.522 ± 0.652 | - | 2.481 ± 0.079 | 4.097 ± 0.045 | 2.524 ± 0.123 | 1.259 ± 0.275 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.361 ± 5.333 | - | 1.292 ± 0.039 | 2.297 ± 0.015 | 1.308 ± 0.092 | 1.136 ± 0.480 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 16.427 ± 0.545 | - | 16.217 ± 0.370 | 13.104 ± 0.567 | 28.789 ± 0.676 | 14.218 ± 0.218 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 6.929 ± 0.392 | - | 7.677 ± 0.497 | 6.463 ± 0.427 | 14.834 ± 1.389 | 13.815 ± 0.692 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.788 ± 0.067 | - | 1.868 ± 0.086 | 23.293 ± 0.504 | 2.523 ± 0.077 | 1.187 ± 0.106 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.785 ± 0.044 | - | 0.797 ± 0.044 | 10.183 ± 0.381 | 1.517 ± 0.093 | 1.151 ± 0.477 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.345 ± 0.236 | - | 10.371 ± 0.167 | 16.364 ± 0.107 | 13.927 ± 0.821 | 7.013 ± 0.884 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 5.289 ± 0.176 | - | 5.143 ± 0.114 | 8.770 ± 0.422 | 7.272 ± 0.474 | 6.920 ± 0.237 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 10.633 ± 0.179 | - | 10.727 ± 0.191 | 12.414 ± 0.413 | 22.108 ± 0.826 | 11.759 ± 0.431 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 6.341 ± 0.313 | - | 6.552 ± 0.214 | 6.154 ± 0.132 | 11.293 ± 0.260 | 11.430 ± 0.319 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.951 ± 0.023 | - | 1.008 ± 0.141 | 2.366 ± 0.152 | 2.040 ± 0.010 | 0.968 ± 0.121 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.474 ± 0.024 | - | 0.422 ± 0.039 | 0.920 ± 0.032 | 1.781 ± 0.025 | 0.886 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.238 ± 0.069 | - | 1.282 ± 0.111 | 0.993 ± 0.223 | 3.598 ± 0.611 | 1.167 ± 0.127 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.608 ± 0.022 | - | 0.660 ± 0.168 | 0.380 ± 0.057 | 1.699 ± 0.127 | 1.024 ± 0.085 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 10.674 ± 0.311 | - | 10.804 ± 0.236 | 11.752 ± 0.248 | 22.086 ± 0.563 | 11.762 ± 0.343 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.425 ± 0.413 | - | 6.224 ± 0.188 | 6.389 ± 0.632 | 11.303 ± 0.177 | 11.406 ± 0.192 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.051 ± 0.122 | - | 1.089 ± 0.154 | 2.110 ± 0.106 | 2.025 ± 0.014 | 0.928 ± 0.062 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.641 ± 0.027 | - | 0.598 ± 0.026 | 0.900 ± 0.078 | 1.796 ± 0.082 | 0.917 ± 0.151 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.240 ± 0.100 | - | 1.430 ± 0.089 | 0.941 ± 0.070 | 3.545 ± 0.310 | 1.005 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.667 ± 0.048 | - | 0.631 ± 0.057 | 0.455 ± 0.071 | 1.268 ± 0.069 | 0.936 ± 0.127 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.052 ± 0.038 | 1.102 ± 0.137 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.409 ± 0.033 | 0.380 ± 0.034 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 38.724 ± 0.055 | - | 37.568 ± 0.055 | 56.864 ± 1.452 | 73.149 ± 0.606 | 73.058 ± 17.347 | 80.080 ± 6.974 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 18.046 ± 0.109 | - | 17.858 ± 0.396 | 20.748 ± 0.211 | 37.947 ± 0.788 | 72.076 ± 10.284 | 32.934 ± 9.429 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 145.932 ± 4.019 | - | 146.027 ± 3.714 | 155.637 ± 7.432 | 256.239 ± 1.920 | 274.127 ± 8.955 | 273.999 ± 4.497 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 46.881 ± 0.329 | - | 46.975 ± 1.163 | 47.930 ± 1.596 | 129.408 ± 0.766 | 270.259 ± 5.330 | 110.265 ± 4.377 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 140.111 ± 3.033 | - | 139.715 ± 3.171 | 162.272 ± 11.067 | 163.642 ± 5.096 | 161.677 ± 21.050 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 48.315 ± 1.004 | - | 47.826 ± 1.839 | 52.771 ± 1.815 | 81.231 ± 2.375 | 159.246 ± 35.442 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 131.888 ± 9.125 | - | 134.022 ± 8.169 | 137.231 ± 2.354 | 139.611 ± 1.638 | 149.138 ± 9.979 | 155.887 ± 5.797 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 41.812 ± 6.334 | - | 41.591 ± 1.396 | 41.223 ± 0.629 | 68.958 ± 2.007 | 147.693 ± 3.293 | 63.577 ± 2.686 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 24.408 ± 0.095 | - | 24.474 ± 0.062 | 59.996 ± 1.133 | 109.216 ± 1.121 | 67.064 ± 13.723 | 69.279 ± 8.526 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.304 ± 0.084 | - | 10.313 ± 0.071 | 22.219 ± 0.695 | 54.832 ± 0.864 | 74.912 ± 8.122 | 38.280 ± 11.147 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 132.770 ± 0.634 | - | 134.524 ± 5.285 | 196.395 ± 4.980 | 139.830 ± 3.106 | 221.783 ± 4.501 | 224.528 ± 4.457 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 44.383 ± 0.584 | - | 44.410 ± 0.812 | 68.966 ± 4.210 | 70.026 ± 1.945 | 223.595 ± 4.336 | 94.956 ± 3.790 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 140.298 ± 5.070 | - | 140.107 ± 9.176 | 138.839 ± 5.212 | 145.411 ± 6.448 | 152.905 ± 4.557 | 179.080 ± 12.235 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 47.439 ± 0.717 | - | 45.451 ± 1.173 | 46.120 ± 1.432 | 73.622 ± 1.554 | 156.581 ± 9.017 | 71.988 ± 1.046 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 51.471 ± 0.067 | - | 51.341 ± 0.043 | 77.583 ± 1.022 | 41.733 ± 0.735 | 82.258 ± 13.367 | 89.041 ± 12.091 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 20.478 ± 0.116 | - | 20.461 ± 0.175 | 28.518 ± 0.786 | 20.954 ± 0.452 | 81.100 ± 13.614 | 37.386 ± 16.240 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 138.603 ± 3.977 | 135.327 ± 3.611 | unsupported | 160.175 ± 5.963 | 166.546 ± 4.782 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 47.303 ± 0.688 | 47.407 ± 0.623 | unsupported | 52.430 ± 0.917 | 82.177 ± 5.245 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.842 ± 0.023 | - | 0.961 ± 0.162 | 0.891 ± 0.044 | 0.983 ± 0.335 | 7.540 ± 4.032 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.376 ± 0.030 | - | 0.355 ± 0.053 | 0.338 ± 0.041 | 0.965 ± 0.242 | 7.596 ± 4.431 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.910 ± 0.235 | - | 0.990 ± 0.083 | 0.967 ± 0.098 | 1.083 ± 0.313 | 1.510 ± 1.762 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.393 ± 0.153 | - | 0.425 ± 0.115 | 0.366 ± 0.036 | 0.865 ± 0.161 | 8.011 ± 4.117 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.354 ± 0.128 | - | unsupported | 1.401 ± 0.116 | 1.358 ± 0.106 | 8.070 ± 2.939 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.545 ± 0.119 | - | unsupported | 0.703 ± 0.154 | 1.083 ± 0.060 | 4.811 ± 8.548 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.386 ± 0.011 | - | 0.468 ± 0.017 | 0.685 ± 0.005 | 0.428 ± 0.029 | 1.294 ± 0.095 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.346 ± 0.027 | - | 0.408 ± 0.012 | 0.345 ± 0.012 | 0.462 ± 0.018 | 1.178 ± 0.143 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.922 ± 0.265 | - | 0.862 ± 0.124 | 1.283 ± 0.132 | 1.108 ± 0.099 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.420 ± 0.126 | - | 0.372 ± 0.089 | 0.503 ± 0.014 | 1.060 ± 0.033 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.968 ± 0.061 | - | 0.871 ± 0.027 | 0.889 ± 0.042 | 0.987 ± 0.186 | 1.574 ± 11.565 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.335 ± 0.043 | - | 0.376 ± 0.060 | 0.362 ± 0.113 | 0.643 ± 0.142 | 8.194 ± 8.331 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.814 ± 0.011 | - | 0.918 ± 0.019 | 0.557 ± 0.023 | 0.434 ± 0.025 | 1.354 ± 0.050 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.189 ± 0.013 | - | 1.315 ± 0.025 | 0.620 ± 0.008 | 0.467 ± 0.022 | 1.532 ± 0.141 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.681 ± 0.098 | - | 0.002 ± 0.000 | 2.168 ± 0.162 | 1.842 ± 0.219 | 9.317 ± 1.598 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.696 ± 0.083 | - | 0.003 ± 0.000 | 0.746 ± 0.089 | 1.223 ± 0.212 | 9.217 ± 4.997 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.075 ± 0.001 | - | 0.077 ± 0.001 | 0.076 ± 0.001 | 0.103 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.133 ± 0.002 | - | 0.137 ± 0.001 | 0.125 ± 0.000 | 0.159 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.257 ± 0.019 | - | 0.260 ± 0.010 | 0.281 ± 0.033 | 0.382 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.049 ± 0.001 | - | 0.053 ± 0.000 | 0.147 ± 0.003 | 0.148 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.399 ± 0.027 | - | 0.389 ± 0.020 | 1.159 ± 0.009 | 0.707 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.039 ± 0.000 | 0.070 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.075 ± 0.000 | - | 0.116 ± 0.001 | 0.085 ± 0.002 | 0.099 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.131 ± 0.000 | - | 0.187 ± 0.013 | 0.124 ± 0.002 | 0.181 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.255 ± 0.010 | - | 0.379 ± 0.012 | 0.341 ± 0.019 | 0.347 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.060 ± 0.001 | - | 0.099 ± 0.003 | 0.179 ± 0.002 | 0.128 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.016 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.254 ± 0.045 | - | 0.236 ± 0.005 | 1.391 ± 0.011 | 1.101 ± 0.239 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.020 ± 0.000 | - | 0.037 ± 0.003 | 0.059 ± 0.000 | 0.070 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.543 ± 0.024 | - | 0.545 ± 0.009 | 0.718 ± 0.014 | 0.924 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.120 ± 0.011 | - | 2.139 ± 0.012 | 2.170 ± 0.008 | 2.745 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.614 ± 0.720 | - | 6.613 ± 0.020 | 6.648 ± 0.053 | 9.106 ± 0.441 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.400 ± 0.017 | - | 2.411 ± 0.014 | 3.263 ± 0.034 | 2.615 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.104 ± 0.007 | - | 0.106 ± 0.003 | 0.123 ± 0.003 | 0.161 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.028 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | 0.033 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.029 ± 0.001 | 0.099 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.001 | 0.018 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.004 | 0.036 ± 0.001 | 0.081 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 19.229 ± 0.067 | - | 19.307 ± 0.067 | 26.135 ± 0.406 | 22.329 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.002 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.822 ± 0.004 | - | 0.826 ± 0.008 | 0.879 ± 0.019 | 0.967 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.002 | 0.054 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.053 ± 0.000 | - | 0.055 ± 0.000 | 0.061 ± 0.001 | 0.113 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.565 ± 0.027 | - | 0.870 ± 0.002 | 0.731 ± 0.426 | 0.948 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.861 ± 0.393 | - | 0.871 ± 0.026 | 2.128 ± 0.007 | 2.189 ± 0.301 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.485 ± 0.014 | - | 2.489 ± 0.018 | 9.330 ± 0.144 | 5.845 ± 0.105 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.406 ± 0.018 | - | 2.426 ± 0.037 | 2.249 ± 0.010 | 3.374 ± 0.636 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.104 ± 0.001 | - | 0.157 ± 0.003 | 0.179 ± 0.006 | 0.174 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.003 | 0.011 ± 0.001 | 0.033 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.016 ± 0.001 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.004 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.015 ± 0.006 | - | 0.016 ± 0.000 | 0.016 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.033 ± 0.003 | 0.030 ± 0.001 | 0.086 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.001 | 0.018 ± 0.004 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.012 ± 0.008 | - | 0.019 ± 0.001 | 0.018 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.028 ± 0.000 | - | 0.043 ± 0.003 | 0.036 ± 0.001 | 0.093 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 8.117 ± 0.073 | - | 8.087 ± 0.037 | 17.607 ± 0.251 | 30.992 ± 3.295 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.013 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.349 ± 0.015 | - | 0.358 ± 1.136 | 1.247 ± 0.011 | 2.691 ± 1.694 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | 0.031 ± 0.003 | 0.027 ± 0.005 | 0.047 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.054 ± 0.000 | - | 0.080 ± 0.003 | 0.062 ± 0.003 | 0.118 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.492 ± 0.024 | - | 0.496 ± 0.010 | 0.522 ± 0.011 | 0.461 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.949 ± 0.017 | - | 1.946 ± 0.003 | 1.948 ± 0.021 | 1.963 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.391 ± 0.028 | - | 6.412 ± 0.022 | 5.707 ± 0.036 | 6.489 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.746 ± 0.009 | - | 1.695 ± 0.039 | 1.354 ± 0.072 | 1.526 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.021 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.085 ± 0.001 | - | 0.087 ± 0.000 | 0.092 ± 0.004 | 0.171 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.007 | 0.035 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.026 ± 0.001 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.038 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.026 ± 0.001 | - | 0.028 ± 0.000 | 0.032 ± 0.001 | 0.052 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 13.890 ± 0.131 | - | 14.023 ± 0.026 | 10.736 ± 0.169 | 11.473 ± 0.167 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.672 ± 0.005 | - | 0.678 ± 0.009 | 0.631 ± 0.017 | 0.787 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.053 ± 0.002 | 0.053 ± 0.001 | 0.119 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.490 ± 0.009 | - | 0.780 ± 0.007 | 0.801 ± 0.074 | 0.446 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 1.959 ± 0.013 | - | 1.947 ± 0.020 | 1.943 ± 0.026 | 1.880 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.334 ± 0.153 | - | 2.336 ± 0.170 | 8.500 ± 0.011 | 3.679 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.695 ± 0.006 | - | 1.743 ± 0.023 | 1.191 ± 0.034 | 1.995 ± 0.197 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.086 ± 0.005 | - | 0.127 ± 0.003 | 0.137 ± 0.010 | 0.150 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.015 ± 0.001 | 0.033 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.021 ± 0.003 | - | 0.031 ± 0.003 | 0.026 ± 0.001 | 0.050 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.001 | 0.032 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.027 ± 0.005 | - | 0.040 ± 0.003 | 0.032 ± 0.002 | 0.057 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.663 ± 0.012 | - | 5.291 ± 0.030 | 9.134 ± 0.100 | 14.007 ± 1.124 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.004 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.276 ± 0.017 | - | 0.282 ± 0.016 | 0.924 ± 0.005 | 0.504 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.017 ± 0.001 | - | 0.028 ± 0.001 | 0.025 ± 0.002 | 0.038 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.052 ± 0.001 | - | 0.075 ± 0.002 | 0.053 ± 0.001 | 0.110 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.354 ± 0.013 | - | 0.356 ± 0.010 | 0.235 ± 0.010 | 0.452 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.581 ± 0.008 | - | 1.599 ± 0.271 | 0.950 ± 0.008 | 1.948 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.923 ± 0.021 | - | 4.941 ± 0.029 | 2.943 ± 0.062 | 6.414 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.914 ± 0.004 | - | 0.910 ± 0.006 | 0.583 ± 0.018 | 1.463 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.010 ± 0.001 | 0.019 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.061 ± 0.000 | - | 0.064 ± 0.001 | 0.042 ± 0.001 | 0.132 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.001 | 0.020 ± 0.001 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.022 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 7.286 ± 0.032 | - | 7.216 ± 0.013 | 4.616 ± 0.045 | 11.190 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.495 ± 0.009 | - | 0.497 ± 0.010 | 0.267 ± 0.036 | 0.756 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.003 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.033 ± 0.001 | 0.106 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.350 ± 0.017 | - | 0.600 ± 0.013 | 0.396 ± 0.013 | 0.451 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.569 ± 0.006 | - | 1.582 ± 0.197 | 0.943 ± 0.004 | 1.885 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.731 ± 0.006 | - | 1.723 ± 0.020 | 3.669 ± 0.016 | 3.651 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.913 ± 0.018 | - | 1.170 ± 0.236 | 0.698 ± 0.020 | 1.750 ± 0.258 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.014 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.062 ± 0.000 | - | 0.084 ± 0.003 | 0.055 ± 0.003 | 0.163 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.015 ± 0.003 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.016 ± 0.010 | - | 0.024 ± 0.001 | 0.019 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.020 ± 0.002 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | 0.030 ± 0.003 | 0.022 ± 0.000 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.478 ± 0.069 | - | 2.499 ± 0.023 | 5.258 ± 0.026 | 13.996 ± 1.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.018 ± 0.003 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.178 ± 0.003 | - | 0.197 ± 0.017 | 0.321 ± 0.017 | 0.417 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.022 ± 0.000 | 0.025 ± 0.003 | 0.031 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.040 ± 0.000 | - | 0.055 ± 0.002 | 0.032 ± 0.001 | 0.101 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.137 ± 0.002 | - | 0.140 ± 0.003 | 0.190 ± 0.003 | 0.149 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.278 ± 0.028 | - | 0.289 ± 0.014 | 0.264 ± 0.019 | 0.220 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.743 ± 0.014 | - | 0.746 ± 0.004 | 0.534 ± 0.029 | 0.613 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.130 ± 0.001 | - | 0.132 ± 0.002 | 0.178 ± 0.007 | 0.272 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.003 | 0.088 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.020 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.003 | 0.029 ± 0.002 | 0.058 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.000 | 0.024 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.004 ± 0.004 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.017 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.039 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.006 ± 0.017 | - | 0.990 ± 0.014 | 1.305 ± 0.025 | 1.342 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.063 ± 0.001 | - | 0.066 ± 0.003 | 0.088 ± 0.002 | 0.164 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.003 | 0.030 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.001 | 0.049 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.138 ± 0.002 | - | 0.253 ± 0.011 | 0.180 ± 0.011 | 0.133 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.280 ± 0.011 | - | 0.479 ± 0.011 | 0.245 ± 0.017 | 0.211 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.327 ± 0.023 | - | 0.337 ± 0.016 | 0.377 ± 0.017 | 0.650 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.209 ± 0.002 | - | 0.216 ± 0.003 | 0.225 ± 0.017 | 0.227 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.023 ± 0.002 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.020 ± 0.001 | 0.039 ± 0.001 | 0.053 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.025 ± 0.003 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.003 | - | 0.023 ± 0.000 | 0.043 ± 0.001 | 0.060 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.023 ± 0.004 | 0.025 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.027 ± 0.005 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.028 ± 0.004 | 0.028 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.002 | 0.024 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.004 | - | 0.008 ± 0.000 | 0.026 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.026 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.011 ± 0.005 | - | 0.012 ± 0.000 | 0.029 ± 0.001 | 0.027 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.509 ± 0.014 | - | 0.522 ± 0.038 | 0.687 ± 0.015 | 0.958 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.028 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.064 ± 0.012 | - | 0.108 ± 0.005 | 0.078 ± 0.002 | 0.163 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.010 ± 0.007 | - | 0.016 ± 0.000 | 0.032 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.228 ± 0.012 | - | 0.229 ± 0.002 | 0.223 ± 0.003 | 0.323 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.687 ± 0.021 | - | 0.687 ± 0.011 | 0.531 ± 0.010 | 0.894 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.231 ± 0.010 | - | 2.208 ± 0.016 | 1.367 ± 0.020 | 2.305 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.462 ± 0.011 | - | 0.471 ± 0.008 | 0.569 ± 0.024 | 0.629 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.072 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.026 ± 0.000 | - | 0.029 ± 0.001 | 0.029 ± 0.001 | 0.070 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.719 ± 0.038 | - | 3.664 ± 0.066 | 4.471 ± 0.024 | 4.699 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.218 ± 0.010 | - | 0.221 ± 0.005 | 0.175 ± 0.010 | 0.261 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.016 ± 0.000 | 0.042 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.361 ± 0.093 | - | 0.372 ± 0.015 | 0.324 ± 0.009 | 0.322 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.686 ± 0.010 | - | 1.005 ± 0.002 | 0.767 ± 0.012 | 0.859 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.878 ± 0.017 | - | 0.877 ± 0.006 | 2.053 ± 0.009 | 1.338 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.473 ± 0.010 | - | 0.749 ± 0.005 | 0.513 ± 0.026 | 0.935 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.031 ± 0.000 | - | 0.049 ± 0.003 | 0.045 ± 0.002 | 0.055 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.027 ± 0.000 | - | 0.046 ± 0.003 | 0.048 ± 0.003 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.022 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.015 ± 0.006 | - | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.028 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.009 ± 0.001 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.007 | - | 0.019 ± 0.001 | 0.018 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.827 ± 0.014 | - | 1.830 ± 0.015 | 3.760 ± 0.043 | 7.994 ± 2.665 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.117 ± 0.001 | - | 0.132 ± 0.007 | 0.290 ± 0.011 | 0.214 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.013 ± 0.005 | - | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.020 ± 0.000 | - | 0.031 ± 0.003 | 0.026 ± 0.002 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.189 ± 0.006 | - | 0.143 ± 0.011 | 0.099 ± 0.004 | 0.262 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.306 ± 0.011 | - | 0.266 ± 0.011 | 0.141 ± 0.003 | 0.406 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.796 ± 0.007 | - | 0.745 ± 0.010 | 0.407 ± 0.013 | 0.814 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.095 ± 0.001 | - | 0.104 ± 0.038 | 0.148 ± 0.013 | 0.212 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.005 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.003 | 0.030 ± 0.002 | 0.050 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.020 ± 0.003 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.729 ± 0.011 | - | 0.774 ± 0.023 | 1.024 ± 0.015 | 0.994 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.001 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.057 ± 0.020 | 0.081 ± 0.007 | 0.129 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.001 | 0.026 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.021 ± 0.001 | 0.027 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.190 ± 0.003 | - | 0.254 ± 0.013 | 0.132 ± 0.007 | 0.262 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.311 ± 0.009 | - | 0.429 ± 0.011 | 0.172 ± 0.001 | 0.372 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.385 ± 0.012 | - | 0.382 ± 0.490 | 0.384 ± 0.012 | 0.827 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.144 ± 0.003 | - | 0.181 ± 0.083 | 0.204 ± 0.016 | 0.182 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.027 ± 0.004 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.022 ± 0.005 | 0.043 ± 0.003 | 0.036 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.004 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.027 ± 0.003 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.004 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.026 ± 0.002 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.029 ± 0.002 | 0.024 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.003 | 0.020 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.027 ± 0.004 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.010 ± 0.000 | - | 0.017 ± 0.001 | 0.029 ± 0.003 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.356 ± 0.013 | - | 0.442 ± 0.015 | 0.570 ± 0.020 | 0.760 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.001 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.092 ± 0.040 | 0.074 ± 0.001 | 0.154 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.029 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.007 | - | 0.022 ± 0.003 | 0.032 ± 0.001 | 0.029 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.192 ± 0.018 | - | 1.194 ± 0.020 | 1.547 ± 0.013 | 2.039 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.542 ± 0.024 | - | 3.536 ± 0.020 | 5.141 ± 0.035 | 5.166 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 11.004 ± 0.061 | - | 10.986 ± 0.012 | 15.940 ± 0.093 | 14.753 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.182 ± 0.037 | - | 4.186 ± 0.033 | 5.594 ± 0.021 | 4.214 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.001 | 0.030 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.178 ± 0.011 | - | 0.183 ± 0.032 | 0.239 ± 0.039 | 0.244 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.001 | 0.043 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.152 ± 0.001 | - | 0.156 ± 0.007 | 0.206 ± 0.017 | 0.275 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.032 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.003 | 0.040 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.030 ± 0.001 | 0.044 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | 0.063 ± 0.002 | 0.074 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.018 ± 0.013 | 0.019 ± 0.001 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.016 ± 0.001 | - | 0.019 ± 0.000 | 0.034 ± 0.001 | 0.089 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.044 ± 0.000 | - | 0.047 ± 0.000 | 0.079 ± 0.002 | 0.108 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 33.307 ± 0.111 | - | 33.290 ± 0.097 | 44.711 ± 0.164 | 33.416 ± 0.282 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.026 ± 0.012 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.387 ± 0.011 | - | 1.402 ± 0.023 | 1.637 ± 0.016 | 1.542 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | 0.057 ± 0.003 | 0.070 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.087 ± 0.005 | - | 0.088 ± 0.000 | 0.140 ± 0.004 | 0.173 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.191 ± 0.011 | - | 1.212 ± 0.757 | 1.569 ± 0.016 | 2.020 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.418 ± 0.010 | - | 1.428 ± 0.010 | 5.082 ± 0.044 | 2.735 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.246 ± 0.013 | - | 4.261 ± 0.011 | 18.641 ± 0.296 | 7.824 ± 0.252 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.213 ± 0.029 | - | 4.205 ± 0.018 | 4.662 ± 0.020 | 5.012 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.006 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.184 ± 0.025 | - | 0.269 ± 0.013 | 0.337 ± 0.023 | 0.277 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.020 ± 0.001 | 0.032 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.159 ± 0.017 | - | 0.228 ± 0.015 | 0.287 ± 0.016 | 0.240 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.024 ± 0.005 | 0.033 ± 0.008 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.025 ± 0.003 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.004 | - | 0.023 ± 0.001 | 0.031 ± 0.003 | 0.051 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.034 ± 0.000 | - | 0.053 ± 0.003 | 0.063 ± 0.001 | 0.072 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.027 ± 0.004 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.028 ± 0.003 | 0.035 ± 0.001 | 0.060 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.045 ± 0.000 | - | 0.070 ± 0.002 | 0.079 ± 0.001 | 0.089 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 15.680 ± 0.239 | - | 15.810 ± 0.239 | 36.466 ± 0.393 | 56.983 ± 26.998 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.023 ± 0.003 | 0.037 ± 0.004 | 0.044 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.596 ± 0.017 | - | 0.601 ± 0.011 | 2.357 ± 0.021 | 0.784 ± 0.147 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.049 ± 0.003 | 0.055 ± 0.002 | 0.085 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.087 ± 0.001 | - | 0.131 ± 0.002 | 0.141 ± 0.003 | 0.162 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.964 ± 0.002 | - | 0.958 ± 0.005 | 1.136 ± 0.006 | 1.361 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.226 ± 0.012 | - | 3.210 ± 0.030 | 4.404 ± 0.018 | 4.083 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.719 ± 0.118 | - | 10.624 ± 0.009 | 13.969 ± 0.070 | 12.268 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.237 ± 0.011 | - | 2.244 ± 0.011 | 2.444 ± 0.039 | 2.450 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.013 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.132 ± 0.001 | - | 0.134 ± 0.003 | 0.169 ± 0.009 | 0.192 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.039 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.094 ± 0.002 | - | 0.097 ± 0.004 | 0.137 ± 0.008 | 0.185 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.028 ± 0.002 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.029 ± 0.002 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | 0.052 ± 0.001 | 0.065 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.031 ± 0.001 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | 0.065 ± 0.001 | 0.089 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 17.806 ± 0.044 | - | 17.982 ± 1.058 | 19.680 ± 0.126 | 18.663 ± 0.276 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.006 | - | 0.012 ± 0.002 | 0.021 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.060 ± 0.059 | - | 1.055 ± 0.014 | 1.185 ± 0.026 | 1.198 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.028 ± 0.000 | - | 0.030 ± 0.001 | 0.049 ± 0.005 | 0.075 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.085 ± 0.001 | - | 0.086 ± 0.002 | 0.118 ± 0.002 | 0.172 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.956 ± 0.003 | - | 1.059 ± 0.614 | 1.051 ± 0.024 | 1.310 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 3.224 ± 0.025 | - | 3.213 ± 0.036 | 4.306 ± 0.033 | 2.456 ± 0.412 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.925 ± 0.008 | - | 3.946 ± 0.012 | 16.735 ± 0.045 | 6.273 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.273 ± 0.021 | - | 2.274 ± 0.028 | 2.778 ± 0.024 | 3.040 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.004 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.134 ± 0.006 | - | 0.198 ± 0.014 | 0.257 ± 0.014 | 0.210 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | 0.031 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.096 ± 0.002 | - | 0.147 ± 0.004 | 0.197 ± 0.008 | 0.161 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.014 ± 0.001 | - | 0.022 ± 0.003 | 0.027 ± 0.002 | 0.046 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.022 ± 0.003 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.013 ± 0.008 | - | 0.022 ± 0.009 | 0.027 ± 0.001 | 0.040 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.034 ± 0.017 | - | 0.049 ± 0.002 | 0.052 ± 0.001 | 0.063 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | 0.030 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.016 ± 0.001 | - | 0.026 ± 0.000 | 0.031 ± 0.001 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.043 ± 0.002 | - | 0.064 ± 0.002 | 0.065 ± 0.001 | 0.091 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.172 ± 0.108 | - | 8.124 ± 0.055 | 22.062 ± 0.273 | 25.993 ± 4.964 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.020 ± 0.000 | 0.030 ± 0.003 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.418 ± 0.011 | - | 0.439 ± 0.075 | 1.759 ± 0.016 | 0.677 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.028 ± 0.000 | - | 0.044 ± 0.002 | 0.048 ± 0.001 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.084 ± 0.000 | - | 0.123 ± 0.002 | 0.118 ± 0.003 | 0.140 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.583 ± 0.007 | - | unsupported | 0.391 ± 0.012 | 1.155 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 2.002 ± 0.236 | - | unsupported | 1.959 ± 0.012 | 2.730 ± 0.625 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.439 ± 0.016 | - | unsupported | 5.373 ± 0.039 | 6.926 ± 1.638 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.193 ± 0.009 | - | unsupported | 1.152 ± 0.016 | 1.136 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.059 ± 0.001 | - | unsupported | 0.064 ± 0.001 | 0.075 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.047 ± 0.001 | - | unsupported | 0.054 ± 0.002 | 0.095 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.027 ± 0.001 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.018 ± 0.005 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.031 ± 0.001 | 0.045 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 9.516 ± 0.021 | - | unsupported | 9.120 ± 0.368 | 8.916 ± 0.178 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.457 ± 0.009 | - | unsupported | 0.445 ± 0.022 | 0.672 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.025 ± 0.000 | 0.058 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.051 ± 0.004 | 0.071 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.582 ± 0.012 | - | unsupported | 0.583 ± 0.013 | 0.752 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 1.981 ± 0.025 | - | unsupported | 1.923 ± 0.004 | 1.649 ± 0.271 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.956 ± 0.002 | - | unsupported | 7.700 ± 0.008 | 3.518 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.438 ± 0.261 | - | unsupported | 1.465 ± 0.008 | 1.434 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | unsupported | 0.013 ± 0.001 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.079 ± 0.002 | - | unsupported | 0.086 ± 0.024 | 0.089 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.017 ± 0.002 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.070 ± 0.004 | - | unsupported | 0.078 ± 0.005 | 0.087 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.023 ± 0.002 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.026 ± 0.001 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.026 ± 0.004 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | 0.032 ± 0.001 | 0.055 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.226 ± 0.022 | - | unsupported | 11.295 ± 0.205 | 11.510 ± 0.696 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.018 ± 0.002 | 0.021 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.170 ± 0.013 | - | unsupported | 0.587 ± 0.149 | 0.316 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | 0.025 ± 0.001 | 0.039 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.052 ± 0.001 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.428 ± 0.009 | - | unsupported | 0.949 ± 0.003 | 3.563 ± 0.039 | 2.504 ± 0.916 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.107 ± 0.000 | - | unsupported | 0.059 ± 0.002 | 0.115 ± 0.006 | 0.134 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.195 ± 0.001 | - | unsupported | 0.084 ± 0.001 | 0.187 ± 0.008 | 0.222 ± 0.143 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.496 ± 0.019 | - | unsupported | 0.247 ± 0.019 | 0.518 ± 0.025 | 0.671 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.681 ± 0.014 | - | unsupported | 0.497 ± 0.013 | 1.078 ± 0.108 | 2.447 ± 0.778 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.193 ± 0.012 | - | unsupported | 0.063 ± 0.007 | 0.118 ± 0.003 | 0.092 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.324 ± 0.016 | - | unsupported | 0.078 ± 0.003 | 0.194 ± 0.008 | 0.169 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.227 ± 0.002 | - | unsupported | 0.161 ± 0.003 | 0.525 ± 0.049 | 0.679 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.570 ± 0.008 | - | unsupported | 0.378 ± 0.010 | 0.835 ± 0.010 | 0.405 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.055 ± 0.001 | - | unsupported | 0.045 ± 0.001 | 0.230 ± 0.042 | 0.066 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.070 ± 0.001 | - | unsupported | 0.061 ± 0.003 | 0.236 ± 0.020 | 0.107 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.217 ± 0.003 | - | unsupported | 0.172 ± 0.008 | 0.415 ± 0.040 | 0.200 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.314 ± 0.011 | - | unsupported | 0.559 ± 0.009 | 0.856 ± 0.087 | 0.405 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.095 ± 0.002 | - | unsupported | 0.075 ± 0.003 | 0.203 ± 0.015 | 0.065 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.130 ± 0.020 | - | unsupported | 0.099 ± 0.001 | 0.242 ± 0.010 | 0.107 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.360 ± 0.013 | - | unsupported | 0.226 ± 0.014 | 0.378 ± 0.017 | 0.200 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.302 ± 0.009 | - | 0.297 ± 0.009 | 0.206 ± 0.013 | 0.392 ± 0.013 | 0.250 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.078 ± 0.003 | 0.093 ± 0.013 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.049 ± 0.000 | 0.094 ± 0.002 | 0.102 ± 0.030 | 0.077 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.126 ± 0.000 | - | 0.127 ± 0.012 | 0.130 ± 0.005 | 0.188 ± 0.019 | 0.132 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.174 ± 0.002 | - | 0.143 ± 0.001 | 0.256 ± 0.007 | 0.413 ± 0.034 | 0.245 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.070 ± 0.002 | - | 0.072 ± 0.003 | 0.126 ± 0.004 | 0.083 ± 0.005 | 0.051 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.054 ± 0.000 | - | 0.085 ± 0.003 | 0.140 ± 0.004 | 0.106 ± 0.004 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.128 ± 0.002 | - | 0.207 ± 0.011 | 0.177 ± 0.002 | 0.191 ± 0.024 | 0.130 ± 0.002 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 39.435 ± 0.334 | - | 44.374 ± 0.230 | 60.084 ± 0.577 | 60.949 ± 0.326 | 49.859 ± 6.071 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 23.208 ± 0.193 | - | 23.329 ± 0.391 | 24.978 ± 0.270 | 50.296 ± 0.731 | 31.754 ± 18.975 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 21.918 ± 0.122 | - | 20.455 ± 0.211 | 26.027 ± 0.582 | 22.099 ± 0.400 | 20.815 ± 0.196 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 16.962 ± 0.100 | - | 12.393 ± 0.499 | 11.237 ± 0.193 | 14.179 ± 0.255 | 12.611 ± 2.131 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.240 ± 0.032 | - | 7.244 ± 0.034 | 7.937 ± 0.100 | 7.907 ± 0.031 | 8.237 ± 0.075 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 10.109 ± 0.140 | - | 10.143 ± 0.023 | 10.700 ± 0.078 | 11.721 ± 1.468 | 11.591 ± 0.194 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 8.948 ± 0.018 | - | 8.905 ± 0.023 | 8.845 ± 0.053 | 9.507 ± 0.057 | 9.157 ± 0.156 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 12.771 ± 0.137 | - | 12.769 ± 0.053 | 12.034 ± 0.050 | 14.325 ± 0.824 | 13.750 ± 0.080 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 19.457 ± 0.062 | - | 19.696 ± 0.081 | 19.339 ± 0.174 | 38.347 ± 0.970 | 14.404 ± 0.299 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 19.309 ± 0.085 | - | 19.422 ± 0.098 | 15.118 ± 0.091 | 32.542 ± 1.102 | 12.511 ± 0.219 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.329 ± 0.002 | 0.348 ± 0.006 | unsupported | 0.612 ± 0.004 | 0.741 ± 0.027 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.249 ± 0.007 | 6.353 ± 0.027 | unsupported | 8.718 ± 0.158 | 9.690 ± 0.163 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.363 ± 0.007 | 0.388 ± 0.018 | unsupported | 0.521 ± 0.005 | 1.208 ± 0.044 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.131 ± 0.625 | 4.249 ± 0.713 | unsupported | 5.658 ± 0.210 | 9.702 ± 0.198 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 31.670 ± 0.307 | - | 31.726 ± 0.231 | 42.906 ± 0.305 | 31.547 ± 0.234 | 27.213 ± 2.833 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 18.456 ± 0.172 | - | 18.081 ± 0.415 | 21.452 ± 0.370 | 20.019 ± 1.101 | 17.028 ± 0.894 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 15.448 ± 0.146 | 15.169 ± 0.072 | 9.174 ± 0.039 | 57.262 ± 0.553 | 9.575 ± 0.164 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.041 ± 0.195 | 9.737 ± 0.078 | 6.135 ± 0.084 | 54.758 ± 0.767 | 8.759 ± 0.060 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 21.848 ± 0.090 | - | 21.906 ± 0.061 | 32.794 ± 0.704 | 32.569 ± 0.123 | 27.799 ± 16.078 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 17.176 ± 0.039 | - | 16.913 ± 0.173 | 15.724 ± 0.156 | 24.985 ± 2.433 | 24.934 ± 8.315 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.068 ± 0.111 | - | 1.036 ± 0.140 | 1.388 ± 0.199 | 20.844 ± 0.176 | 2.776 ± 0.054 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.443 ± 0.022 | - | 0.442 ± 0.052 | 1.295 ± 0.104 | 2.776 ± 1.055 | 2.713 ± 0.029 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 15.988 ± 0.109 | - | 16.586 ± 0.092 | 20.358 ± 0.099 | 19.796 ± 0.050 | 21.354 ± 1.846 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 18.677 ± 0.135 | - | 18.823 ± 0.091 | 16.157 ± 0.146 | 20.866 ± 0.795 | 19.693 ± 2.732 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 16.041 ± 0.093 | - | 16.580 ± 0.043 | 20.396 ± 0.100 | 19.718 ± 0.042 | 19.426 ± 0.526 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 18.704 ± 0.060 | - | 18.800 ± 0.107 | 16.243 ± 0.146 | 21.048 ± 0.602 | 19.803 ± 0.523 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.995 ± 0.015 | 1.078 ± 0.010 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 21.171 ± 1.762 | 20.946 ± 0.164 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.038 ± 0.075 | 1.098 ± 0.023 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 13.521 ± 1.094 | 12.926 ± 0.667 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.001 ± 0.018 | 0.989 ± 0.010 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 22.144 ± 0.976 | 22.932 ± 0.049 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.085 ± 0.073 | 1.098 ± 0.011 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 13.258 ± 0.375 | 13.094 ± 0.809 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 22.153 ± 1.517 | - | 20.562 ± 0.607 | 25.938 ± 0.423 | 21.963 ± 0.078 | 20.871 ± 0.384 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 16.906 ± 0.054 | - | 12.430 ± 1.395 | 11.273 ± 0.220 | 14.203 ± 0.922 | 12.608 ± 5.061 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 53.421 ± 0.206 | 53.386 ± 0.302 | 61.918 ± 1.424 | 65.361 ± 0.750 | 62.128 ± 1.430 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 54.192 ± 0.414 | 53.121 ± 0.324 | 37.982 ± 0.263 | 54.577 ± 1.942 | 53.602 ± 7.369 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 35.563 ± 0.187 | - | 36.282 ± 0.503 | 31.075 ± 0.348 | 134.765 ± 1.094 | 30.117 ± 1.555 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 18.831 ± 0.137 | - | 18.458 ± 0.216 | 25.422 ± 1.596 | 129.314 ± 17.082 | 19.881 ± 0.192 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.139 ± 0.000 | 0.140 ± 0.002 | unsupported | 0.154 ± 0.003 | 0.149 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.227 ± 0.014 | 2.215 ± 0.023 | unsupported | 2.451 ± 0.041 | 0.421 ± 0.642 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.082 ± 0.002 | 0.082 ± 0.001 | unsupported | 0.076 ± 0.003 | 0.054 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.909 ± 0.081 | 0.905 ± 0.003 | unsupported | 3.436 ± 0.663 | 0.808 ± 0.274 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.080 ± 0.001 | unsupported | 0.141 ± 0.018 | 0.256 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.244 ± 0.005 | 1.236 ± 0.014 | unsupported | 1.773 ± 0.028 | 2.669 ± 0.218 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.007 | unsupported | 0.097 ± 0.032 | 0.152 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.599 ± 0.002 | 0.571 ± 0.002 | unsupported | 0.702 ± 0.009 | 1.134 ± 0.106 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.197 ± 0.002 | 0.197 ± 0.001 | unsupported | 0.282 ± 0.005 | 0.204 ± 0.022 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 3.132 ± 0.003 | 3.121 ± 0.005 | unsupported | 4.445 ± 0.013 | 1.852 ± 0.044 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.086 ± 0.000 | 0.088 ± 0.002 | unsupported | 0.107 ± 0.001 | 0.138 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.229 ± 0.003 | 1.189 ± 0.015 | unsupported | 1.502 ± 0.010 | 1.005 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.059 ± 0.001 | 0.080 ± 0.008 | unsupported | 0.158 ± 0.001 | 0.208 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.651 ± 0.020 | 0.683 ± 0.027 | unsupported | 1.789 ± 0.027 | 1.888 ± 0.012 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.142 ± 0.003 | 0.176 ± 0.002 | unsupported | 0.067 ± 0.001 | 0.177 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.464 ± 0.021 | 0.500 ± 0.032 | unsupported | 0.365 ± 0.004 | 1.151 ± 0.024 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.130 ± 0.004 | 0.144 ± 0.008 | unsupported | 0.131 ± 0.009 | 0.225 ± 0.022 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.676 ± 0.022 | 1.745 ± 0.103 | unsupported | 2.069 ± 0.021 | 2.341 ± 0.077 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.212 ± 0.005 | 0.243 ± 0.005 | unsupported | 0.063 ± 0.002 | 0.211 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.011 ± 0.022 | 1.058 ± 0.022 | unsupported | 0.498 ± 0.005 | 1.409 ± 0.078 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.149 ± 0.005 | 0.171 ± 0.012 | unsupported | unsupported | 0.262 ± 0.019 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.923 ± 0.027 | 1.969 ± 0.029 | unsupported | unsupported | 3.237 ± 0.054 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.244 ± 0.003 | 0.284 ± 0.005 | unsupported | unsupported | 0.239 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.173 ± 0.024 | 1.214 ± 0.034 | unsupported | unsupported | 1.935 ± 0.279 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.011 ± 0.001 | 0.016 ± 0.000 | unsupported | 0.013 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.105 ± 0.002 | 0.110 ± 0.002 | unsupported | 0.091 ± 0.002 | 0.221 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.029 ± 0.000 | 0.037 ± 0.003 | unsupported | 0.015 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.127 ± 0.001 | 0.129 ± 0.006 | unsupported | 0.095 ± 0.004 | 0.216 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.030 ± 0.005 | 0.043 ± 0.003 | unsupported | 0.101 ± 0.001 | 0.170 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.344 ± 0.023 | 0.389 ± 0.022 | unsupported | 1.405 ± 0.061 | 1.687 ± 0.023 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.073 ± 0.002 | 0.094 ± 0.003 | unsupported | 0.405 ± 0.098 | 0.149 ± 0.007 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.247 ± 0.018 | 0.262 ± 0.042 | unsupported | 0.339 ± 0.074 | 1.051 ± 0.054 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.054 ± 0.001 | 0.055 ± 0.001 | unsupported | 0.116 ± 0.001 | 0.199 ± 0.009 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.889 ± 0.005 | 0.863 ± 0.002 | unsupported | 1.800 ± 0.009 | 1.779 ± 0.044 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.036 ± 0.001 | 0.037 ± 0.001 | unsupported | 0.084 ± 0.003 | 0.132 ± 0.006 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.420 ± 0.001 | 0.401 ± 0.008 | unsupported | 2.450 ± 0.428 | 0.952 ± 0.023 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.056 ± 0.000 | 0.056 ± 0.000 | unsupported | 0.119 ± 0.003 | 0.200 ± 0.005 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.912 ± 0.004 | 0.898 ± 0.023 | unsupported | 1.841 ± 0.049 | 1.752 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.037 ± 0.000 | 0.038 ± 0.001 | unsupported | 0.086 ± 0.001 | 0.132 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.442 ± 0.004 | 0.416 ± 0.004 | unsupported | 2.666 ± 0.804 | 0.959 ± 0.033 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.129 ± 0.003 | 0.146 ± 0.005 | unsupported | 0.138 ± 0.002 | 0.243 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.662 ± 0.045 | 1.714 ± 0.055 | unsupported | 1.199 ± 0.058 | 2.204 ± 0.060 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.208 ± 0.014 | 0.243 ± 0.002 | unsupported | 0.061 ± 0.003 | 0.203 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.066 ± 0.107 | 1.075 ± 0.026 | unsupported | 0.497 ± 0.008 | 1.297 ± 0.067 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.183 ± 0.001 | 0.183 ± 0.001 | unsupported | 0.274 ± 0.002 | 0.339 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 2.914 ± 0.004 | 2.905 ± 0.007 | unsupported | 4.191 ± 0.053 | 3.980 ± 0.071 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.144 ± 0.080 | 0.083 ± 0.001 | unsupported | 0.169 ± 0.005 | 0.205 ± 0.011 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.173 ± 0.012 | 1.141 ± 0.006 | unsupported | 1.518 ± 0.026 | 2.083 ± 0.066 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.760 ± 0.022 | 1.328 ± 0.014 | unsupported | 0.274 ± 0.003 | 0.229 ± 0.016 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 18.530 ± 0.102 | 28.821 ± 0.466 | unsupported | 6.084 ± 0.066 | 2.302 ± 0.027 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.953 ± 0.035 | 1.662 ± 0.050 | unsupported | 0.683 ± 0.175 | 0.155 ± 0.010 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 9.003 ± 0.049 | 21.569 ± 0.501 | unsupported | 2.172 ± 0.044 | 1.213 ± 0.026 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 28.148 ± 0.747 | - | unsupported | 32.593 ± 1.404 | - | 34.492 ± 1.018 | 40.326 ± 0.717 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 21.453 ± 0.235 | - | unsupported | 21.388 ± 0.352 | - | 33.140 ± 1.548 | 22.117 ± 0.575 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 21.160 ± 0.151 | - | unsupported | 29.915 ± 0.331 | - | 21.932 ± 1.033 | 22.497 ± 0.700 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 16.003 ± 0.568 | - | unsupported | 16.364 ± 1.431 | - | 24.771 ± 0.827 | 16.173 ± 0.735 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 13.760 ± 0.312 | - | unsupported | 27.235 ± 1.731 | - | 14.483 ± 0.282 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 15.891 ± 0.659 | - | unsupported | 15.694 ± 0.249 | - | 15.179 ± 0.422 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 28.605 ± 0.388 | - | unsupported | 30.458 ± 0.633 | - | 30.427 ± 0.595 | 38.404 ± 0.521 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 21.672 ± 0.149 | - | unsupported | 22.671 ± 1.626 | - | 33.746 ± 0.678 | 21.823 ± 1.035 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 48.070 ± 0.471 | - | unsupported | 50.930 ± 0.414 | - | 48.060 ± 0.170 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 23.209 ± 0.120 | - | unsupported | 25.007 ± 0.158 | - | 23.654 ± 9.006 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 47.941 ± 0.266 | - | unsupported | 50.938 ± 0.701 | - | 47.949 ± 0.247 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 23.277 ± 0.227 | - | unsupported | 25.012 ± 0.131 | - | 23.382 ± 0.137 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 27.681 ± 0.127 | - | unsupported | 32.946 ± 1.102 | - | 32.744 ± 0.327 | 40.351 ± 1.263 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 21.634 ± 0.599 | - | unsupported | 22.448 ± 0.657 | - | 33.999 ± 1.225 | 22.819 ± 0.562 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 22.457 ± 0.548 | - | unsupported | 24.860 ± 0.123 | - | 27.725 ± 1.121 | 30.235 ± 1.029 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 15.485 ± 0.426 | - | unsupported | 16.061 ± 1.564 | - | 26.376 ± 0.657 | 16.079 ± 0.965 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.546 ± 0.002 | unsupported | unsupported | 0.898 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 8.977 ± 0.016 | unsupported | unsupported | 12.568 ± 0.223 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.605 ± 0.004 | unsupported | unsupported | 0.609 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 6.361 ± 0.083 | unsupported | unsupported | 6.719 ± 0.149 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 28.042 ± 0.435 | - | unsupported | 32.350 ± 0.977 | - | 33.140 ± 0.574 | 39.634 ± 0.475 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 21.520 ± 0.622 | - | unsupported | 22.447 ± 0.731 | - | 32.847 ± 0.678 | 22.784 ± 0.877 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 110.055 ± 3.317 | - | 0.002 ± 0.000 | 112.290 ± 2.191 | 109.731 ± 4.150 | 136.922 ± 2.732 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 45.852 ± 0.395 | - | 0.002 ± 0.000 | 35.874 ± 0.754 | 56.144 ± 0.195 | 138.763 ± 7.293 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 67.933 ± 1.616 | - | 68.621 ± 1.715 | 74.310 ± 1.876 | 75.396 ± 3.403 | 79.638 ± 2.425 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 23.615 ± 1.007 | - | 22.759 ± 0.266 | 23.247 ± 0.351 | 37.491 ± 1.583 | 80.575 ± 4.167 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 219.337 ± 1.117 | - | 219.124 ± 1.777 | 227.194 ± 3.163 | 229.614 ± 3.320 | 257.759 ± 7.226 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 71.600 ± 2.162 | - | 71.300 ± 1.730 | 70.710 ± 1.064 | 114.159 ± 2.609 | 254.805 ± 2.810 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 61.163 ± 1.581 | - | 61.085 ± 1.662 | 80.806 ± 3.068 | 72.881 ± 6.772 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.642 ± 0.312 | - | 20.462 ± 0.078 | 24.773 ± 0.310 | 37.124 ± 0.771 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 136.783 ± 3.999 | - | 0.002 ± 0.000 | 132.018 ± 6.547 | 124.861 ± 4.531 | 156.926 ± 1.680 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 42.020 ± 1.440 | - | 0.002 ± 0.000 | 40.351 ± 0.136 | 50.169 ± 7.853 | 160.878 ± 5.170 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 86.430 ± 2.267 | - | 0.002 ± 0.000 | 83.222 ± 0.683 | 92.649 ± 3.022 | 218.021 ± 10.198 | 131.139 ± 3.454 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 31.096 ± 2.839 | - | 0.002 ± 0.001 | 80.914 ± 1.287 | 46.403 ± 1.942 | 244.891 ± 3.903 | 54.346 ± 0.992 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 59.731 ± 1.373 | - | 60.483 ± 1.349 | 69.247 ± 0.846 | 68.023 ± 1.974 | 82.953 ± 2.197 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 21.241 ± 0.234 | - | 21.324 ± 0.261 | 23.471 ± 0.269 | 34.465 ± 0.688 | 81.032 ± 4.440 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 60.150 ± 1.149 | - | 58.899 ± 0.908 | 69.754 ± 2.089 | 68.559 ± 0.899 | 82.456 ± 3.641 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 20.804 ± 0.392 | - | 20.481 ± 0.309 | 22.494 ± 0.236 | 34.896 ± 1.099 | 84.608 ± 4.003 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.290217 | 518138.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.008094 | 313005.88 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.367596 | 335474.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.228680 | 389292.50 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.613137 | 350821.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 6.367742 | 397983.88 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 16.837033 | 1052314.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 17.627212 | 1101700.75 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.545545 | 409096.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.077178 | 379823.62 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.858827 | 741176.69 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.797230 | 612326.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.265094 | 329068.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.561457 | 347591.06 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 155.034275 | 9689642.19 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 139.488973 | 8718060.81 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 99.989679 | 6249354.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 101.654034 | 6353377.12 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 19.321505 | 1207594.06 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.334789 | 520924.31 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.808218 | 363013.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.212786 | 388299.12 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 155.228872 | 9701804.50 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 90.526587 | 5657911.69 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 66.091054 | 4130690.88 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 67.980296 | 4248768.50 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.927689 | 995480.56 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.248712 | 1078044.50 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 338.739630 | 21171226.88 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 335.137853 | 20946115.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 16.608114 | 1038007.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.567783 | 1097986.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 216.332679 | 13520792.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 206.808999 | 12925562.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.013191 | 1000824.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.817163 | 988572.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 354.298010 | 22143625.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 366.906278 | 22931642.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.356798 | 1084799.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.571730 | 1098233.12 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 212.132458 | 13258278.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 209.500644 | 13093790.25 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.521582 | 148774.72 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.858174 | 154033.97 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.916759 | 139324.36 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.965050 | 140078.91 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 3.367353 | 420919.12 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.605419 | 2450677.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.812258 | 2226532.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.718572 | 2214821.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.440890 | 53763.91 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.840481 | 75632.52 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.236996 | 81828.06 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.270188 | 82346.69 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.465728 | 808216.00 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 27.491770 | 3436471.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.268444 | 908555.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.242225 | 905278.12 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.375190 | 255862.34 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.032689 | 141135.77 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.987645 | 77931.95 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.093493 | 79585.83 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.348098 | 2668512.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.185764 | 1773220.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.950113 | 1243764.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.889098 | 1236137.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.704152 | 151627.38 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.210318 | 97036.22 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.998901 | 46857.83 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.042001 | 47531.27 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.070423 | 1133802.88 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.612157 | 701519.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.795579 | 599447.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.571197 | 571399.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.057961 | 204030.64 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.068263 | 282316.61 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.606875 | 196982.42 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.616413 | 197131.45 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.813783 | 1851722.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.560718 | 4445089.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.057709 | 3132213.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.971347 | 3121418.38 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.859281 | 138426.27 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.834829 | 106794.20 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.484530 | 85695.78 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.622790 | 87856.09 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.040881 | 1005110.13 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.017411 | 1502176.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.831137 | 1228892.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.514914 | 1189364.25 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.304252 | 207878.94 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.143348 | 158489.81 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.763925 | 58811.33 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.130241 | 80160.02 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.101997 | 1887749.62 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.308043 | 1788505.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.206416 | 650802.00 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.466924 | 683365.50 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.355900 | 177435.94 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.277887 | 66841.98 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.069019 | 141703.42 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.260326 | 175942.59 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.211723 | 1151465.38 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.922187 | 365273.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.710635 | 463829.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.001700 | 500212.50 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.382971 | 224733.92 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.400235 | 131253.67 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.307879 | 129810.61 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.239142 | 144361.59 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.725850 | 2340731.25 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.553257 | 2069157.12 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.406485 | 1675810.62 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.962819 | 1745352.38 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.477445 | 210585.08 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.022649 | 62853.89 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.599240 | 212488.12 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.561989 | 243156.08 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.275420 | 1409427.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.985859 | 498232.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.084965 | 1010620.62 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.466629 | 1058328.62 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.798884 | 262482.56 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.549322 | 149208.16 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.939304 | 170926.62 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.897093 | 3237136.62 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.382061 | 1922757.62 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.754189 | 1969273.62 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.296403 | 239006.30 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.629896 | 244217.12 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.191577 | 284243.39 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.480023 | 1935002.88 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.382035 | 1172754.38 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.709649 | 1213706.12 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.190792 | 49856.12 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.833230 | 13019.22 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.705681 | 11026.27 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.007525 | 15742.58 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.767638 | 220954.75 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.728484 | 91060.50 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.843001 | 105375.12 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.877847 | 109730.88 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.462294 | 38473.34 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.928570 | 14508.91 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.876628 | 29322.31 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.370774 | 37043.34 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.728155 | 216019.38 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.763731 | 95466.38 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.018659 | 127332.38 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.028618 | 128577.25 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.889122 | 170142.53 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.459061 | 100922.83 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.940111 | 30314.23 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.773842 | 43341.28 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.499238 | 1687404.75 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.240011 | 1405001.38 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.752553 | 344069.12 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.114673 | 389334.12 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.541241 | 149081.89 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 25.899425 | 404678.52 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.680482 | 73132.53 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.009914 | 93904.91 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.410281 | 1051285.12 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.714307 | 339288.38 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.978939 | 247367.38 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.092692 | 261586.50 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.721863 | 198779.11 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.436301 | 116192.20 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.465746 | 54152.28 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.489932 | 54530.19 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.230245 | 1778780.62 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.403552 | 1800444.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.110759 | 888844.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.902478 | 862809.75 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.441244 | 131894.44 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.360726 | 83761.34 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.303778 | 35996.53 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.352499 | 36757.80 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.612093 | 951511.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.596073 | 2449509.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.362513 | 420314.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.208583 | 401072.88 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.815637 | 200244.33 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.639981 | 119374.70 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.583527 | 55992.61 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.608093 | 56376.45 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.015544 | 1751943.00 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.730224 | 1841278.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.297669 | 912208.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.182302 | 897787.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.427146 | 131674.16 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.501539 | 85961.55 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.367227 | 36987.92 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.420207 | 37815.73 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.672898 | 959112.25 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 21.328439 | 2666054.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.535206 | 441900.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.330092 | 416261.50 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.572648 | 243322.62 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.839216 | 138112.75 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.227078 | 128548.09 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.345101 | 146017.20 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.632664 | 2204083.00 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.591685 | 1198960.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.293744 | 1661718.00 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.715795 | 1714474.38 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.021366 | 203458.84 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.895490 | 60867.03 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.298196 | 207784.31 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.577688 | 243401.38 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.378647 | 1297330.88 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.974378 | 496797.25 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.526983 | 1065872.88 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.596753 | 1074594.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 21.665693 | 338526.45 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.519876 | 273748.06 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.693906 | 182717.28 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.741566 | 183461.97 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 31.837783 | 3979722.88 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 33.525447 | 4190680.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.313989 | 2914248.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.242484 | 2905310.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.101689 | 204713.89 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.832871 | 169263.61 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.234039 | 144281.86 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.313159 | 83018.11 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.662719 | 2082839.88 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.141453 | 1517681.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.384559 | 1173069.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.125785 | 1140723.12 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.667173 | 229174.58 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.521088 | 273767.00 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 48.621682 | 759713.78 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 84.984608 | 1327884.50 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.415849 | 2301981.12 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 48.673804 | 6084225.50 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 148.243600 | 18530450.00 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 230.565202 | 28820650.25 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.914452 | 154913.31 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 43.719951 | 683124.23 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 60.974868 | 952732.31 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 106.399619 | 1662494.05 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.703405 | 1212925.62 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 17.372075 | 2171509.38 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 72.023717 | 9002964.62 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 172.554787 | 21569348.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.369268 | 898079.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.742292 | 546393.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 201.081339 | 12567583.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 143.625415 | 8976588.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.745773 | 609110.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.677330 | 604833.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 107.499452 | 6718715.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 101.780364 | 6361272.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023404 | 1462.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002365 | 147.81 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023845 | 1490.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002344 | 146.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000160 | 10.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022552 | 1409.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007825 | 489.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.022512 | 1407.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007864 | 491.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.023244 | 1452.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005160 | 322.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022993 | 1437.06 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005951 | 371.94 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.021400 | 1337.50 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003376 | 211.00 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.021129 | 1320.56 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003546 | 221.62 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 24.241 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 11.356 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 19.7x faster than the slowest successful cell (`pytorch-cpu`, 24.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 24.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 24.157 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 11.305 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`pytorch-cpu`, 11.305 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 19.6x faster than the slowest successful cell (`pytorch-cpu`, 23.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 23.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 23.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 10.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 10.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.5x faster than the slowest successful cell (`julia-base`, 7.596 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 7.596 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 21.4x faster than the slowest successful cell (`julia-base`, 7.596 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 8.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 20.4x faster than the slowest successful cell (`julia-base`, 8.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 18.8x faster than the slowest successful cell (`julia-base`, 8.011 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 12.7x faster than the slowest successful cell (`julia-base`, 8.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 22.6x faster than the slowest successful cell (`julia-base`, 8.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 24.4x faster than the slowest successful cell (`julia-base`, 8.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 21.8x faster than the slowest successful cell (`julia-base`, 8.194 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5254.8x faster than the slowest successful cell (`julia-base`, 9.317 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.4x faster than the slowest successful cell (`julia-base`, 9.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`julia-base`, 9.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3420.1x faster than the slowest successful cell (`julia-base`, 9.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`3x2x2`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.016 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 15.0x faster than the slowest successful cell (`jax-cpu`, 20.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 19.5x faster than the slowest successful cell (`jax-cpu`, 20.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`jax-cpu`, 20.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.5x faster than the slowest successful cell (`tenferro-eager`, 28.821 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 10.7x faster than the slowest successful cell (`tenferro-eager`, 1.662 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 17.8x faster than the slowest successful cell (`tenferro-eager`, 21.569 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 80875.3x faster than the slowest successful cell (`julia-base`, 136.922 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 56753.8x faster than the slowest successful cell (`julia-base`, 138.763 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 94363.0x faster than the slowest successful cell (`julia-base`, 156.926 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 65798.7x faster than the slowest successful cell (`julia-base`, 160.878 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 144098.3x faster than the slowest successful cell (`julia-base`, 218.021 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 104923.5x faster than the slowest successful cell (`julia-base`, 244.891 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 140.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 175.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 207.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 130.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 191.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 165.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 9458.0 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 94.6x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 6222.3 GB/s at 0.003 ms. The conservative physical lower bound is 0.042 ms, so the cell is 15.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 158556.1 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1585.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 109789.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 274.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 161416.4 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1614.2x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 109789.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 274.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 88709.7 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 887.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 57505.5 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 143.8x faster than the bound.
