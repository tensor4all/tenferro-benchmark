# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261205_183526/run.yaml`
- Timestamp: `2026-12-05T18:35:26.290416+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261205_183526`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261205_183526/cpu_public_api_t1_20261205_183526.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261205_183526/cpu_public_api_t4_20261205_183526.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 1.386 ± 0.008 | - | 1.388 ± 0.009 | 3.670 ± 0.094 | 2.272 ± 0.187 | 1.946 ± 0.020 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 0.948 ± 0.043 | - | 0.946 ± 0.008 | 1.535 ± 0.036 | 1.545 ± 0.101 | 1.396 ± 0.118 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 85.418 ± 0.916 | - | 85.421 ± 2.126 | 83.243 ± 3.723 | 84.845 ± 1.979 | 96.093 ± 0.322 | 105.281 ± 12.820 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 28.765 ± 0.626 | - | 28.987 ± 0.346 | 28.493 ± 1.108 | 44.311 ± 2.457 | 94.463 ± 2.112 | 48.504 ± 4.975 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 68.324 ± 1.159 | - | 67.767 ± 1.045 | 66.755 ± 1.224 | 65.525 ± 1.433 | 76.637 ± 0.711 | 78.200 ± 1.191 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 26.108 ± 1.241 | - | 26.108 ± 1.130 | 21.842 ± 0.508 | 32.739 ± 0.687 | 77.130 ± 2.568 | 38.335 ± 3.162 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 16.092 ± 0.332 | - | 15.955 ± 0.047 | 36.746 ± 0.143 | 45.762 ± 0.401 | 22.440 ± 1.298 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 8.649 ± 0.160 | - | 8.735 ± 0.095 | 20.977 ± 1.034 | 18.537 ± 0.302 | 10.191 ± 0.091 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 15.425 ± 0.500 | - | unsupported | 36.498 ± 0.625 | 50.447 ± 0.453 | 22.667 ± 4.139 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 8.711 ± 0.071 | - | unsupported | 20.842 ± 0.609 | 18.606 ± 0.921 | 12.656 ± 1.961 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 3.689 ± 0.004 | - | 3.674 ± 0.012 | 7.573 ± 0.148 | 7.506 ± 0.051 | 7.480 ± 0.109 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 4.614 ± 0.056 | - | 4.477 ± 0.024 | 7.644 ± 0.583 | 9.271 ± 0.247 | 8.838 ± 0.169 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 48.557 ± 0.304 | - | 48.752 ± 0.609 | 71.959 ± 0.572 | 61.185 ± 1.201 | 53.787 ± 11.476 | 52.984 ± 3.103 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 18.706 ± 0.195 | - | 18.114 ± 0.810 | 25.699 ± 0.237 | 31.101 ± 0.503 | 53.070 ± 11.136 | 24.019 ± 5.976 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 61.980 ± 2.145 | - | 62.428 ± 0.483 | 93.466 ± 7.024 | 108.269 ± 2.054 | 79.547 ± 3.501 | 87.859 ± 16.833 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 28.858 ± 0.373 | - | 28.529 ± 0.788 | 35.703 ± 0.436 | 42.904 ± 0.824 | 79.888 ± 2.519 | 39.886 ± 10.548 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 46.426 ± 0.822 | - | 45.448 ± 1.852 | 49.226 ± 1.035 | 49.862 ± 0.966 | 51.668 ± 10.871 | 56.629 ± 1.060 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 16.888 ± 0.470 | - | 16.893 ± 0.503 | 17.162 ± 0.342 | 25.682 ± 0.405 | 50.912 ± 2.211 | 28.006 ± 1.178 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.228 ± 0.034 | - | 10.750 ± 0.086 | 11.639 ± 0.173 | 12.136 ± 0.468 | 2.828 ± 0.004 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.026 ± 0.015 | - | 5.109 ± 0.118 | 5.948 ± 0.318 | 2.090 ± 0.497 | 2.978 ± 0.027 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 2.881 ± 0.016 | - | 2.864 ± 0.012 | 6.710 ± 0.094 | 4.123 ± 0.014 | 4.810 ± 0.066 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 1.869 ± 0.017 | - | 1.885 ± 0.004 | 3.479 ± 0.090 | 3.689 ± 0.087 | 4.333 ± 0.997 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 1.752 ± 0.011 | - | 1.743 ± 0.010 | 3.894 ± 0.034 | 2.519 ± 0.032 | 2.284 ± 0.012 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 1.282 ± 0.013 | - | 1.256 ± 0.014 | 2.184 ± 0.072 | 1.886 ± 0.020 | 1.724 ± 0.012 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 2.645 ± 0.025 | - | 2.643 ± 0.012 | 5.101 ± 0.051 | 3.055 ± 0.020 | 2.918 ± 0.105 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 2.769 ± 0.032 | - | 2.748 ± 0.027 | 3.432 ± 0.072 | 3.124 ± 0.067 | 3.384 ± 0.171 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 15.338 ± 0.395 | - | 15.766 ± 0.467 | 36.714 ± 0.607 | 45.125 ± 0.281 | 19.925 ± 0.352 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 8.604 ± 0.094 | - | 8.671 ± 0.131 | 19.869 ± 0.641 | 18.461 ± 0.386 | 10.610 ± 2.569 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 16.780 ± 0.345 | - | unsupported | 33.865 ± 0.330 | 35.001 ± 0.924 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 9.738 ± 0.083 | - | unsupported | 17.235 ± 0.173 | 17.921 ± 0.762 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 86.077 ± 0.905 | - | 84.009 ± 1.930 | 81.348 ± 1.704 | 91.529 ± 5.931 | 98.535 ± 1.806 | 141.337 ± 2.682 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 27.852 ± 1.645 | - | 27.204 ± 0.233 | 28.304 ± 0.438 | 48.059 ± 6.377 | 99.096 ± 41.800 | 51.668 ± 1.668 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 88.073 ± 1.661 | - | 90.718 ± 1.238 | 91.381 ± 2.293 | 102.461 ± 3.248 | 104.169 ± 10.131 | 153.672 ± 0.801 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 30.410 ± 1.263 | - | 29.374 ± 0.335 | 31.006 ± 0.957 | 50.771 ± 2.090 | 102.275 ± 1.087 | 69.023 ± 21.782 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 8.430 ± 0.103 | - | 27.031 ± 0.694 | 45.457 ± 0.326 | 34.017 ± 0.787 | 42.760 ± 9.346 | 47.242 ± 8.734 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 4.957 ± 0.081 | - | 13.210 ± 0.084 | 20.345 ± 0.729 | 15.730 ± 0.424 | 44.172 ± 9.493 | 19.479 ± 9.435 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 6.767 ± 0.099 | - | 6.466 ± 0.397 | 25.182 ± 1.044 | 29.754 ± 0.337 | 31.647 ± 10.131 | 38.362 ± 8.414 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 5.240 ± 0.020 | - | 5.292 ± 0.021 | 9.188 ± 0.258 | 15.201 ± 0.608 | 29.558 ± 7.889 | 13.014 ± 11.752 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 13.225 ± 0.179 | - | 13.597 ± 0.085 | 31.352 ± 0.220 | 28.539 ± 0.281 | 14.225 ± 0.854 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 11.769 ± 0.378 | - | 11.799 ± 0.145 | 13.689 ± 0.367 | 21.921 ± 17.642 | 13.861 ± 0.090 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 8.348 ± 0.065 | - | 8.359 ± 0.037 | 45.582 ± 2.251 | 81.276 ± 0.696 | 50.455 ± 9.746 | 47.289 ± 10.290 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 3.288 ± 0.034 | - | 3.292 ± 0.032 | 14.182 ± 0.230 | 39.189 ± 0.335 | 52.165 ± 7.569 | 18.846 ± 11.883 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 90.542 ± 1.900 | - | 87.885 ± 8.964 | 89.962 ± 1.467 | 103.201 ± 1.509 | 106.651 ± 21.755 | 155.582 ± 1.500 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 29.528 ± 0.819 | - | 28.425 ± 0.155 | 30.436 ± 1.880 | 51.029 ± 0.453 | 106.840 ± 0.800 | 64.808 ± 3.381 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 4.374 ± 0.043 | - | 4.412 ± 0.027 | 35.191 ± 0.986 | 25.334 ± 0.394 | 45.174 ± 12.354 | 42.699 ± 12.024 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 2.437 ± 0.069 | - | 2.503 ± 0.045 | 11.366 ± 0.344 | 13.018 ± 0.544 | 39.037 ± 12.441 | 17.026 ± 12.970 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 6.052 ± 0.042 | - | 6.004 ± 0.045 | 15.451 ± 0.939 | 14.464 ± 0.027 | 23.583 ± 8.213 | 24.200 ± 9.024 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 2.356 ± 0.007 | - | 2.357 ± 0.011 | 5.337 ± 0.159 | 7.326 ± 0.180 | 22.842 ± 8.297 | 9.701 ± 8.754 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 8.195 ± 0.119 | - | 8.253 ± 0.041 | 36.338 ± 0.326 | 43.943 ± 1.334 | 45.888 ± 13.162 | 49.709 ± 13.385 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 3.557 ± 0.028 | - | 3.552 ± 0.021 | 11.682 ± 0.133 | 21.227 ± 0.861 | 51.591 ± 12.616 | 26.895 ± 7.304 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 4.142 ± 0.024 | - | 4.139 ± 0.015 | 15.160 ± 0.096 | 22.860 ± 0.046 | 25.927 ± 7.804 | 28.163 ± 11.263 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 1.875 ± 0.111 | - | 1.889 ± 0.014 | 5.417 ± 0.272 | 10.832 ± 0.175 | 26.490 ± 8.550 | 11.268 ± 8.903 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.091 ± 0.005 | 0.101 ± 0.004 | unsupported | unsupported | 0.294 ± 0.002 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.119 ± 0.005 | 0.128 ± 0.059 | unsupported | unsupported | 0.202 ± 0.032 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 93.815 ± 2.133 | - | 95.013 ± 2.545 | 89.500 ± 3.663 | 102.703 ± 4.862 | 113.063 ± 8.765 | 154.382 ± 3.326 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 32.432 ± 0.168 | - | 33.411 ± 1.813 | 31.561 ± 1.608 | 52.063 ± 0.591 | 113.154 ± 1.234 | 63.562 ± 3.471 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 93.390 ± 4.597 | - | 94.056 ± 2.449 | 91.153 ± 1.211 | 101.377 ± 1.111 | 106.714 ± 38.393 | 157.578 ± 2.149 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 33.573 ± 0.474 | - | 33.351 ± 1.135 | 31.801 ± 1.023 | 51.539 ± 1.015 | 110.123 ± 1.309 | 64.506 ± 3.501 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 91.451 ± 0.931 | - | 90.211 ± 4.470 | 87.905 ± 1.260 | 101.717 ± 1.314 | 110.198 ± 1.245 | 159.518 ± 2.988 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 30.379 ± 0.398 | - | 30.043 ± 0.825 | 29.893 ± 3.112 | 50.160 ± 1.540 | 107.895 ± 35.037 | 64.520 ± 1.405 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 79.757 ± 2.562 | - | 83.794 ± 21.274 | 82.879 ± 1.936 | 87.307 ± 1.085 | 97.124 ± 0.834 | 140.872 ± 1.384 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 27.524 ± 0.927 | - | 27.316 ± 0.342 | 28.216 ± 0.612 | 45.405 ± 0.379 | 99.236 ± 2.263 | 56.432 ± 8.740 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 32.690 ± 2.867 | - | 32.601 ± 0.280 | 24.544 ± 0.125 | 45.723 ± 0.494 | 91.537 ± 3.597 | 67.568 ± 17.321 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 14.372 ± 0.080 | - | 14.386 ± 0.335 | 9.402 ± 0.221 | 22.711 ± 0.867 | 93.959 ± 10.400 | 26.954 ± 13.378 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 10.461 ± 0.100 | - | 10.323 ± 0.111 | 9.500 ± 0.158 | 47.074 ± 0.121 | 9.665 ± 0.125 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 5.221 ± 0.118 | - | 5.033 ± 0.097 | 5.409 ± 0.287 | 22.799 ± 0.138 | 9.896 ± 0.304 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.296 ± 0.015 | - | 1.296 ± 0.016 | 21.802 ± 0.430 | 1.242 ± 0.009 | 1.055 ± 0.119 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.544 ± 0.014 | - | 0.560 ± 0.073 | 9.469 ± 0.228 | 1.056 ± 0.452 | 0.812 ± 0.099 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.004 ± 0.033 | - | 1.025 ± 0.039 | 2.614 ± 0.170 | 3.019 ± 0.022 | 0.726 ± 0.097 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.411 ± 0.047 | - | 0.450 ± 0.032 | 1.244 ± 0.090 | 2.205 ± 0.677 | 0.563 ± 0.054 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 9.688 ± 0.021 | - | 9.745 ± 0.055 | 9.437 ± 0.149 | 46.975 ± 0.070 | 9.855 ± 0.159 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 5.008 ± 0.066 | - | 4.954 ± 0.044 | 5.113 ± 0.020 | 23.092 ± 0.255 | 10.125 ± 0.292 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.213 ± 0.013 | - | 1.224 ± 0.009 | 20.461 ± 0.211 | 1.305 ± 0.011 | 0.953 ± 0.049 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.553 ± 0.024 | - | 0.553 ± 0.019 | 9.117 ± 0.266 | 1.060 ± 0.391 | 0.779 ± 0.061 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 7.064 ± 0.059 | - | 7.219 ± 0.068 | 9.175 ± 0.622 | 12.222 ± 0.134 | 5.266 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 2.840 ± 0.059 | - | 2.793 ± 0.124 | 3.987 ± 0.086 | 5.943 ± 0.102 | 5.339 ± 0.265 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 6.089 ± 0.035 | - | 6.182 ± 0.051 | 5.868 ± 0.042 | 23.447 ± 0.313 | 6.253 ± 0.078 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 5.308 ± 0.110 | - | 5.731 ± 0.168 | 5.024 ± 0.047 | 11.964 ± 0.120 | 6.276 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.614 ± 0.077 | - | 0.647 ± 0.035 | 1.768 ± 0.019 | 1.156 ± 0.014 | 0.623 ± 0.082 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.226 ± 0.017 | - | 0.248 ± 0.046 | 0.866 ± 0.019 | 1.193 ± 0.018 | 0.506 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 0.999 ± 0.008 | - | 1.023 ± 0.052 | 0.533 ± 0.020 | 0.981 ± 0.017 | 0.691 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.467 ± 0.134 | - | 0.482 ± 0.030 | 0.208 ± 0.026 | 0.667 ± 0.210 | 0.582 ± 0.087 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 6.195 ± 0.261 | - | 6.164 ± 0.094 | 5.981 ± 0.545 | 19.189 ± 0.203 | 6.095 ± 0.107 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 5.700 ± 0.056 | - | 5.715 ± 0.025 | 5.386 ± 0.226 | 9.670 ± 0.053 | 6.630 ± 0.378 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.624 ± 0.031 | - | 0.662 ± 0.058 | 1.802 ± 0.020 | 1.165 ± 0.013 | 0.575 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.244 ± 0.032 | - | 0.253 ± 0.025 | 0.824 ± 0.030 | 0.654 ± 0.513 | 0.519 ± 0.072 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 0.959 ± 0.098 | - | 1.198 ± 0.857 | 0.521 ± 0.018 | 0.885 ± 0.017 | 1.066 ± 0.054 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.464 ± 0.033 | - | 0.477 ± 0.017 | 0.206 ± 0.009 | 0.659 ± 0.028 | 0.910 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.597 ± 0.022 | 0.616 ± 0.009 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.221 ± 0.014 | 0.199 ± 0.012 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 26.829 ± 0.374 | - | 21.076 ± 0.341 | 39.279 ± 0.301 | 46.197 ± 0.852 | 59.458 ± 30.079 | 53.412 ± 8.412 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 9.685 ± 0.149 | - | 8.548 ± 0.125 | 13.994 ± 0.271 | 23.502 ± 0.715 | 55.140 ± 11.850 | 26.521 ± 8.932 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 85.455 ± 0.690 | - | 84.676 ± 5.588 | 95.424 ± 4.250 | 138.968 ± 2.799 | 172.817 ± 6.927 | 183.284 ± 3.488 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 27.403 ± 0.262 | - | 27.427 ± 0.764 | 30.742 ± 0.746 | 71.070 ± 4.611 | 172.130 ± 4.118 | 72.210 ± 4.268 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 92.685 ± 4.675 | - | 92.576 ± 2.644 | 107.008 ± 3.545 | 107.562 ± 3.609 | 111.531 ± 3.897 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 31.972 ± 0.909 | - | 30.346 ± 0.335 | 36.657 ± 0.750 | 51.852 ± 1.597 | 106.386 ± 5.797 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 86.683 ± 2.181 | - | 87.964 ± 16.295 | 90.239 ± 1.508 | 94.672 ± 1.319 | 102.319 ± 2.187 | 140.555 ± 1.228 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 28.102 ± 0.920 | - | 27.747 ± 0.156 | 31.830 ± 0.900 | 48.411 ± 2.023 | 100.003 ± 4.563 | 57.479 ± 0.999 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 6.297 ± 0.080 | - | 6.282 ± 0.034 | 47.261 ± 0.906 | 80.995 ± 0.509 | 43.180 ± 12.979 | 51.515 ± 6.942 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 2.652 ± 0.006 | - | 2.662 ± 0.011 | 14.463 ± 0.183 | 40.028 ± 1.456 | 50.631 ± 8.941 | 25.957 ± 9.682 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 84.478 ± 1.475 | - | 82.937 ± 1.118 | 128.692 ± 2.672 | 87.652 ± 0.869 | 151.650 ± 7.276 | 149.217 ± 4.842 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 27.308 ± 0.448 | - | 27.004 ± 1.036 | 42.467 ± 1.427 | 46.618 ± 3.063 | 146.123 ± 5.655 | 64.952 ± 13.308 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 91.913 ± 2.659 | - | 89.536 ± 1.051 | 90.328 ± 1.241 | 101.990 ± 3.421 | 102.623 ± 0.833 | 161.518 ± 13.729 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 30.172 ± 0.507 | - | 29.898 ± 0.708 | 30.150 ± 0.152 | 50.505 ± 1.425 | 100.511 ± 0.832 | 66.661 ± 1.076 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 15.413 ± 0.384 | - | 14.533 ± 0.195 | 56.499 ± 2.100 | 24.765 ± 0.235 | 50.685 ± 13.243 | 54.999 ± 14.108 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 8.712 ± 0.368 | - | 8.216 ± 0.466 | 18.548 ± 3.976 | 12.519 ± 0.614 | 49.471 ± 11.670 | 32.461 ± 12.921 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 92.173 ± 2.335 | 92.754 ± 0.612 | unsupported | 106.837 ± 2.934 | 109.232 ± 2.953 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 31.707 ± 0.550 | 31.267 ± 0.277 | unsupported | 36.873 ± 0.547 | 52.663 ± 0.859 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.542 ± 0.051 | - | 0.575 ± 0.079 | 0.445 ± 0.019 | 0.596 ± 0.023 | 4.949 ± 2.447 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.226 ± 0.023 | - | 0.224 ± 0.020 | 0.217 ± 0.014 | 0.554 ± 0.027 | 5.003 ± 2.370 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.524 ± 0.069 | - | 0.511 ± 0.021 | 0.493 ± 0.034 | 0.491 ± 0.019 | 5.009 ± 2.381 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.205 ± 0.027 | - | 0.217 ± 0.019 | 0.215 ± 0.019 | 0.274 ± 0.032 | 5.040 ± 2.332 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 0.767 ± 0.095 | - | unsupported | 0.747 ± 0.072 | 0.821 ± 0.106 | 5.462 ± 3.523 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.426 ± 0.069 | - | unsupported | 0.438 ± 0.088 | 0.582 ± 0.086 | 3.514 ± 6.608 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.195 ± 0.001 | - | 0.224 ± 0.009 | 0.358 ± 0.007 | 0.194 ± 0.013 | 0.793 ± 0.080 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.149 ± 0.023 | - | 0.178 ± 0.013 | 0.174 ± 0.004 | 0.127 ± 0.014 | 0.803 ± 0.084 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.447 ± 0.058 | - | 0.504 ± 0.083 | 0.666 ± 0.086 | 0.628 ± 0.013 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.195 ± 0.019 | - | 0.181 ± 0.036 | 0.351 ± 0.308 | 0.600 ± 0.019 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.505 ± 0.019 | - | 0.529 ± 0.039 | 0.470 ± 0.038 | 0.506 ± 0.019 | 0.768 ± 9.679 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.217 ± 0.029 | - | 0.208 ± 0.017 | 0.208 ± 0.059 | 0.273 ± 0.026 | 5.729 ± 7.569 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.415 ± 0.010 | - | 0.449 ± 0.007 | 0.214 ± 0.007 | 0.207 ± 0.012 | 0.938 ± 0.174 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.631 ± 0.020 | - | 0.644 ± 0.004 | 0.240 ± 0.044 | 0.225 ± 0.025 | 1.012 ± 0.792 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.003 ± 0.032 | - | 0.001 ± 0.000 | 1.086 ± 0.020 | 0.852 ± 0.140 | 6.652 ± 2.850 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.575 ± 0.037 | - | 0.001 ± 0.001 | 0.626 ± 0.061 | 0.634 ± 0.131 | 6.678 ± 3.175 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.048 ± 0.000 | - | 0.048 ± 0.000 | 0.045 ± 0.000 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.083 ± 0.000 | - | 0.083 ± 0.000 | 0.062 ± 0.001 | 0.104 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.181 ± 0.011 | - | 0.170 ± 0.001 | 0.151 ± 0.001 | 0.204 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.099 ± 0.003 | 0.082 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.025 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.190 ± 0.000 | - | 0.169 ± 0.001 | 0.800 ± 0.008 | 0.460 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.048 ± 0.000 | - | 0.064 ± 0.002 | 0.047 ± 0.000 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.085 ± 0.000 | - | 0.106 ± 0.000 | 0.071 ± 0.000 | 0.094 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.069 ± 0.000 | - | 0.069 ± 0.001 | 0.174 ± 0.003 | 0.195 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | 0.089 ± 0.001 | 0.066 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.004 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.108 ± 0.002 | - | 0.112 ± 0.002 | 0.741 ± 0.006 | 0.671 ± 0.145 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.027 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.282 ± 0.006 | - | 0.291 ± 0.003 | 0.400 ± 0.017 | 0.521 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.449 ± 0.008 | - | 1.443 ± 0.009 | 1.335 ± 0.008 | 1.748 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 4.490 ± 0.047 | - | 4.386 ± 0.050 | 4.159 ± 0.148 | 6.087 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.126 ± 0.005 | - | 1.128 ± 0.001 | 2.076 ± 0.006 | 1.665 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.061 ± 0.005 | - | 0.061 ± 0.001 | 0.070 ± 0.001 | 0.100 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 8.960 ± 0.035 | - | 8.988 ± 0.043 | 16.364 ± 0.074 | 12.541 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.484 ± 0.008 | - | 0.487 ± 0.009 | 0.531 ± 0.006 | 0.617 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | 0.035 ± 0.000 | 0.072 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.126 ± 0.001 | - | 0.128 ± 0.001 | 0.559 ± 0.008 | 0.545 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.518 ± 0.006 | - | 0.522 ± 0.007 | 1.328 ± 0.005 | 1.561 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.514 ± 0.298 | - | 1.499 ± 0.013 | 5.110 ± 0.004 | 3.842 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.142 ± 0.005 | - | 1.144 ± 0.271 | 1.264 ± 0.012 | 1.971 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.062 ± 0.001 | - | 0.077 ± 0.001 | 0.086 ± 0.003 | 0.088 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.006 ± 0.002 | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.019 ± 0.000 | - | 0.024 ± 0.000 | 0.019 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 3.563 ± 0.032 | - | 3.579 ± 0.296 | 10.144 ± 0.173 | 14.993 ± 2.423 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.185 ± 0.001 | - | 0.185 ± 0.001 | 0.653 ± 0.008 | 0.524 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.005 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.036 ± 0.000 | - | 0.044 ± 0.002 | 0.035 ± 0.000 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.256 ± 0.008 | - | 0.257 ± 0.008 | 0.223 ± 0.001 | 0.212 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.228 ± 0.010 | - | 1.222 ± 0.010 | 1.164 ± 0.005 | 1.216 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 3.874 ± 0.007 | - | 3.917 ± 0.025 | 3.494 ± 0.013 | 4.177 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 0.903 ± 0.006 | - | 0.896 ± 0.003 | 0.833 ± 0.013 | 0.856 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.050 ± 0.001 | - | 0.050 ± 0.000 | 0.047 ± 0.001 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 7.038 ± 0.016 | - | 7.072 ± 0.009 | 6.544 ± 0.019 | 6.592 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.394 ± 0.006 | - | 0.397 ± 0.006 | 0.356 ± 0.006 | 0.481 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.031 ± 0.000 | - | 0.032 ± 0.000 | 0.030 ± 0.000 | 0.059 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.261 ± 0.007 | - | 0.390 ± 0.022 | 0.367 ± 0.005 | 0.195 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.442 ± 0.026 | - | 0.440 ± 0.011 | 1.165 ± 0.002 | 1.058 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.316 ± 0.047 | - | 1.358 ± 0.016 | 4.708 ± 0.019 | 1.871 ± 0.296 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 0.914 ± 0.067 | - | 1.118 ± 0.223 | 0.658 ± 0.032 | 0.998 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.053 ± 0.003 | - | 0.062 ± 0.003 | 0.065 ± 0.001 | 0.067 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.002 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | 0.022 ± 0.002 | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 3.021 ± 0.058 | - | 2.851 ± 0.271 | 5.007 ± 0.092 | 7.866 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.007 ± 0.002 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.149 ± 0.006 | - | 0.146 ± 0.009 | 0.489 ± 0.007 | 0.296 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.011 ± 0.003 | - | 0.017 ± 0.005 | 0.017 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.033 ± 0.000 | - | 0.040 ± 0.002 | 0.031 ± 0.000 | 0.044 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.175 ± 0.001 | - | 0.177 ± 0.000 | 0.124 ± 0.008 | 0.213 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 0.974 ± 0.002 | - | 0.979 ± 0.001 | 0.618 ± 0.004 | 1.222 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.117 ± 0.021 | - | 3.115 ± 0.013 | 1.935 ± 0.007 | 4.113 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.545 ± 0.007 | - | 0.547 ± 0.006 | 0.377 ± 0.008 | 0.845 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.039 ± 0.001 | - | 0.039 ± 0.000 | 0.025 ± 0.000 | 0.074 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.005 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 4.352 ± 0.012 | - | 4.357 ± 0.006 | 2.988 ± 0.010 | 6.452 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.301 ± 0.006 | - | 0.302 ± 0.006 | 0.158 ± 0.001 | 0.476 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.178 ± 0.011 | - | 0.261 ± 0.011 | 0.196 ± 0.002 | 0.199 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.347 ± 0.004 | - | 0.344 ± 0.014 | 0.595 ± 0.143 | 0.784 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 0.998 ± 0.018 | - | 1.011 ± 0.011 | 2.139 ± 0.013 | 2.362 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.574 ± 0.003 | - | 0.672 ± 0.008 | 0.392 ± 0.008 | 1.009 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.040 ± 0.001 | - | 0.047 ± 0.002 | 0.028 ± 0.001 | 0.072 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.011 ± 0.002 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.013 ± 0.003 | - | 0.017 ± 0.002 | 0.011 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.481 ± 0.012 | - | 1.471 ± 0.015 | 3.055 ± 0.009 | 7.903 ± 0.200 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.107 ± 0.001 | - | 0.111 ± 0.000 | 0.178 ± 0.002 | 0.244 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.011 ± 0.003 | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.025 ± 0.000 | - | 0.031 ± 0.002 | 0.018 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.072 ± 0.001 | - | 0.074 ± 0.001 | 0.096 ± 0.000 | 0.077 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.133 ± 0.002 | - | 0.135 ± 0.004 | 0.133 ± 0.001 | 0.132 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.361 ± 0.006 | - | 0.354 ± 0.007 | 0.298 ± 0.009 | 0.334 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.064 ± 0.002 | - | 0.065 ± 0.000 | 0.098 ± 0.003 | 0.130 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.493 ± 0.008 | - | 0.482 ± 0.008 | 0.755 ± 0.002 | 0.782 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.031 ± 0.000 | - | 0.031 ± 0.000 | 0.045 ± 0.000 | 0.067 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.073 ± 0.000 | - | 0.112 ± 0.001 | 0.083 ± 0.000 | 0.073 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.135 ± 0.001 | - | 0.214 ± 0.008 | 0.110 ± 0.001 | 0.117 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.171 ± 0.008 | - | 0.176 ± 0.001 | 0.206 ± 0.003 | 0.368 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.093 ± 0.003 | - | 0.092 ± 0.002 | 0.113 ± 0.003 | 0.105 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.018 ± 0.004 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.229 ± 0.009 | - | 0.231 ± 0.009 | 0.353 ± 0.007 | 0.555 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.024 ± 0.000 | - | 0.024 ± 0.000 | 0.033 ± 0.001 | 0.085 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.014 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.141 ± 0.000 | - | 0.145 ± 0.001 | 0.107 ± 0.000 | 0.169 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.369 ± 0.008 | - | 0.367 ± 0.006 | 0.292 ± 0.006 | 0.460 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.151 ± 0.010 | - | 1.155 ± 0.009 | 0.763 ± 0.006 | 1.283 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.222 ± 0.007 | - | 0.219 ± 0.012 | 0.360 ± 0.004 | 0.344 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.016 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 1.738 ± 0.005 | - | 1.747 ± 0.009 | 2.867 ± 0.012 | 2.641 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.003 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.119 ± 0.001 | - | 0.121 ± 0.001 | 0.091 ± 0.000 | 0.117 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.147 ± 0.003 | - | 0.186 ± 0.005 | 0.159 ± 0.001 | 0.155 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.147 ± 0.001 | - | 0.149 ± 0.002 | 0.397 ± 0.007 | 0.424 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.478 ± 0.009 | - | 0.479 ± 0.012 | 1.066 ± 0.005 | 0.692 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.221 ± 0.016 | - | 0.277 ± 0.006 | 0.301 ± 0.009 | 0.998 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | 0.022 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 0.795 ± 0.046 | - | 0.870 ± 0.176 | 2.304 ± 0.061 | 3.501 ± 0.533 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.064 ± 0.001 | - | 0.065 ± 0.001 | 0.138 ± 0.001 | 0.103 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.011 ± 0.004 | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.100 ± 0.000 | - | 0.079 ± 0.000 | 0.046 ± 0.000 | 0.171 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.151 ± 0.017 | - | 0.132 ± 0.003 | 0.067 ± 0.000 | 0.234 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.378 ± 0.008 | - | 0.374 ± 0.008 | 0.237 ± 0.000 | 0.458 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.047 ± 0.001 | - | 0.047 ± 0.001 | 0.079 ± 0.001 | 0.093 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.351 ± 0.009 | - | 0.365 ± 0.012 | 0.593 ± 0.010 | 0.593 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | 0.042 ± 0.001 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.096 ± 0.000 | - | 0.113 ± 0.000 | 0.063 ± 0.000 | 0.152 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.074 ± 0.001 | - | 0.088 ± 0.003 | 0.085 ± 0.000 | 0.237 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.177 ± 0.008 | - | 0.202 ± 0.014 | 0.217 ± 0.009 | 0.471 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.065 ± 0.002 | - | 0.076 ± 0.002 | 0.099 ± 0.001 | 0.085 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.005 ± 0.001 | - | 0.011 ± 0.000 | 0.019 ± 0.002 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.161 ± 0.001 | - | 0.195 ± 0.005 | 0.303 ± 0.009 | 0.416 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.021 ± 0.000 | - | 0.027 ± 0.000 | 0.033 ± 0.001 | 0.079 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.700 ± 0.008 | - | 0.703 ± 0.001 | 0.881 ± 0.005 | 1.224 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.317 ± 0.006 | - | 2.321 ± 0.007 | 3.093 ± 0.009 | 3.211 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 7.284 ± 0.035 | - | 7.297 ± 0.031 | 9.677 ± 0.041 | 9.512 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 1.830 ± 0.011 | - | 1.831 ± 0.010 | 3.509 ± 0.033 | 2.507 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.104 ± 0.001 | - | 0.105 ± 0.000 | 0.128 ± 0.001 | 0.135 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.085 ± 0.001 | - | 0.086 ± 0.001 | 0.117 ± 0.002 | 0.136 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.033 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | 0.043 ± 0.000 | 0.046 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 14.440 ± 0.066 | - | 14.821 ± 0.269 | 27.627 ± 0.078 | 19.800 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 0.813 ± 0.005 | - | 0.818 ± 0.001 | 0.993 ± 0.001 | 0.951 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.020 ± 0.000 | - | 0.020 ± 0.000 | 0.029 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.056 ± 0.000 | - | 0.058 ± 0.001 | 0.079 ± 0.000 | 0.102 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.255 ± 0.001 | - | 0.256 ± 0.008 | 0.877 ± 0.346 | 1.184 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 0.774 ± 0.009 | - | 0.778 ± 0.010 | 3.043 ± 0.013 | 1.551 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 2.331 ± 0.007 | - | 2.423 ± 0.034 | 11.670 ± 0.216 | 4.736 ± 0.278 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 1.834 ± 0.020 | - | 1.853 ± 0.015 | 2.844 ± 0.020 | 2.842 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.108 ± 0.001 | - | 0.130 ± 0.002 | 0.170 ± 0.003 | 0.124 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.086 ± 0.001 | - | 0.107 ± 0.000 | 0.146 ± 0.001 | 0.125 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.028 ± 0.002 | 0.032 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.029 ± 0.000 | - | 0.036 ± 0.002 | 0.042 ± 0.000 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 6.388 ± 0.236 | - | 6.502 ± 0.066 | 22.308 ± 0.256 | 31.506 ± 14.878 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.315 ± 0.006 | - | 0.306 ± 0.008 | 1.307 ± 0.012 | 0.421 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.020 ± 0.000 | - | 0.026 ± 0.000 | 0.028 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.057 ± 0.000 | - | 0.070 ± 0.002 | 0.079 ± 0.000 | 0.088 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.551 ± 0.006 | - | 0.556 ± 0.007 | 0.652 ± 0.008 | 0.741 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.007 ± 0.002 | - | 2.011 ± 0.002 | 2.719 ± 0.008 | 2.432 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 6.780 ± 0.078 | - | 6.679 ± 0.027 | 8.787 ± 0.040 | 7.674 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.174 ± 0.015 | - | 1.159 ± 0.008 | 1.560 ± 0.011 | 1.346 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.080 ± 0.001 | - | 0.080 ± 0.001 | 0.091 ± 0.001 | 0.112 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.055 ± 0.001 | - | 0.055 ± 0.000 | 0.071 ± 0.000 | 0.102 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.028 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | 0.036 ± 0.000 | 0.039 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 9.543 ± 0.351 | - | 9.313 ± 0.191 | 12.198 ± 0.216 | 10.507 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.617 ± 0.003 | - | 0.620 ± 0.006 | 0.707 ± 0.003 | 0.723 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.025 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.052 ± 0.000 | - | 0.053 ± 0.000 | 0.069 ± 0.000 | 0.077 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.565 ± 0.008 | - | 0.770 ± 0.005 | 0.841 ± 0.242 | 0.743 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.693 ± 0.008 | - | 0.695 ± 0.008 | 2.579 ± 0.015 | 1.204 ± 0.181 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 2.114 ± 0.019 | - | 2.092 ± 0.007 | 10.317 ± 0.210 | 4.075 ± 0.863 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.157 ± 0.007 | - | 1.188 ± 0.187 | 1.537 ± 0.011 | 1.620 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.079 ± 0.001 | - | 0.089 ± 0.001 | 0.142 ± 0.110 | 0.102 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.056 ± 0.001 | - | 0.066 ± 0.002 | 0.094 ± 0.001 | 0.152 ± 0.876 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.020 ± 0.000 | - | 0.025 ± 0.002 | 0.027 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.032 ± 0.001 | 0.034 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 3.844 ± 0.029 | - | 3.836 ± 0.038 | 12.002 ± 4.941 | 13.997 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.002 | 0.013 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.206 ± 0.007 | - | 0.206 ± 0.008 | 0.908 ± 0.008 | 0.295 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.023 ± 0.002 | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.063 ± 0.002 | 0.066 ± 0.000 | 0.070 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.338 ± 0.010 | - | unsupported | 0.170 ± 0.003 | 0.392 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.227 ± 0.007 | - | unsupported | 1.129 ± 0.008 | 1.537 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 3.419 ± 0.016 | - | unsupported | 3.041 ± 0.002 | 3.968 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 0.745 ± 0.004 | - | unsupported | 0.656 ± 0.008 | 0.711 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.036 ± 0.001 | - | unsupported | 0.033 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.028 ± 0.001 | - | unsupported | 0.028 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.011 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.014 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 5.918 ± 0.021 | - | unsupported | 5.194 ± 0.053 | 5.488 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.274 ± 0.005 | - | unsupported | 0.237 ± 0.000 | 0.294 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.027 ± 0.000 | - | unsupported | 0.027 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.343 ± 0.012 | - | unsupported | 0.282 ± 0.008 | 0.391 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.437 ± 0.007 | - | unsupported | 1.175 ± 0.004 | 0.793 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.165 ± 0.003 | - | unsupported | 4.165 ± 0.027 | 2.067 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 0.844 ± 0.008 | - | unsupported | 0.785 ± 0.177 | 0.817 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.005 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.044 ± 0.002 | - | unsupported | 0.044 ± 0.002 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.035 ± 0.002 | - | unsupported | 0.038 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.018 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 1.956 ± 0.027 | - | unsupported | 6.003 ± 0.027 | 6.592 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.102 ± 0.001 | - | unsupported | 0.312 ± 0.076 | 0.170 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.034 ± 0.002 | - | unsupported | 0.028 ± 0.000 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 0.756 ± 0.015 | - | unsupported | 0.634 ± 0.002 | 2.306 ± 0.072 | 1.710 ± 0.842 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.058 ± 0.000 | - | unsupported | 0.030 ± 0.000 | 0.075 ± 0.002 | 0.088 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.103 ± 0.001 | - | unsupported | 0.042 ± 0.001 | 0.121 ± 0.018 | 0.104 ± 0.037 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.263 ± 0.009 | - | unsupported | 0.143 ± 0.003 | 0.277 ± 0.012 | 0.431 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.325 ± 0.018 | - | unsupported | 0.291 ± 0.009 | 0.588 ± 0.037 | 1.515 ± 1.622 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.084 ± 0.002 | - | unsupported | 0.030 ± 0.001 | 0.067 ± 0.004 | 0.057 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.151 ± 0.002 | - | unsupported | 0.040 ± 0.000 | 0.111 ± 0.002 | 0.099 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.130 ± 0.002 | - | unsupported | 0.092 ± 0.001 | 0.327 ± 0.016 | 0.420 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.326 ± 0.008 | - | unsupported | 0.221 ± 0.007 | 0.478 ± 0.018 | 0.218 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.028 ± 0.000 | - | unsupported | 0.021 ± 0.000 | 0.120 ± 0.001 | 0.035 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.035 ± 0.000 | - | unsupported | 0.027 ± 0.000 | 0.147 ± 0.003 | 0.056 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.111 ± 0.000 | - | unsupported | 0.100 ± 0.003 | 0.219 ± 0.002 | 0.103 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.166 ± 0.001 | - | unsupported | 0.281 ± 0.008 | 0.472 ± 0.029 | 0.250 ± 0.078 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.041 ± 0.001 | - | unsupported | 0.035 ± 0.002 | 0.112 ± 0.010 | 0.061 ± 0.051 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.051 ± 0.001 | - | unsupported | 0.047 ± 0.002 | 0.142 ± 0.004 | 0.069 ± 0.065 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.072 ± 0.000 | - | unsupported | 0.125 ± 0.001 | 0.216 ± 0.010 | 0.161 ± 0.126 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.175 ± 0.001 | - | 0.176 ± 0.001 | 0.117 ± 0.001 | 0.215 ± 0.007 | 0.130 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.038 ± 0.001 | 0.050 ± 0.001 | 0.026 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | 0.046 ± 0.002 | 0.063 ± 0.001 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.067 ± 0.000 | - | 0.070 ± 0.001 | 0.069 ± 0.001 | 0.109 ± 0.013 | 0.065 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.076 ± 0.001 | - | 0.078 ± 0.000 | 0.143 ± 0.002 | 0.299 ± 0.070 | 0.123 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.030 ± 0.002 | - | 0.032 ± 0.001 | 0.058 ± 0.001 | 0.052 ± 0.001 | 0.025 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.025 ± 0.000 | - | 0.038 ± 0.001 | 0.069 ± 0.001 | 0.064 ± 0.001 | 0.036 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.038 ± 0.001 | - | 0.039 ± 0.000 | 0.092 ± 0.001 | 0.120 ± 0.006 | 0.062 ± 0.000 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 13.266 ± 0.068 | - | 13.639 ± 0.062 | 46.083 ± 17.624 | 46.748 ± 0.188 | 27.432 ± 19.585 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 8.632 ± 0.100 | - | 8.701 ± 0.060 | 17.801 ± 0.272 | 41.702 ± 6.133 | 26.064 ± 8.576 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 9.506 ± 0.187 | - | 8.584 ± 0.457 | 16.876 ± 0.448 | 12.244 ± 0.023 | 9.898 ± 2.251 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 7.138 ± 0.074 | - | 4.958 ± 0.115 | 6.888 ± 0.263 | 6.373 ± 0.083 | 6.126 ± 2.967 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 4.292 ± 0.052 | - | 4.250 ± 0.043 | 4.714 ± 0.056 | 4.465 ± 0.021 | 4.487 ± 0.088 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 5.108 ± 0.127 | - | 4.962 ± 0.062 | 6.217 ± 0.747 | 6.230 ± 0.133 | 5.826 ± 0.092 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 5.308 ± 0.035 | - | 5.427 ± 0.011 | 5.184 ± 0.015 | 5.618 ± 0.034 | 5.112 ± 0.084 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 6.433 ± 0.070 | - | 6.575 ± 0.088 | 6.263 ± 0.110 | 7.639 ± 0.368 | 7.398 ± 0.059 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 10.530 ± 0.153 | - | 10.397 ± 1.251 | 10.781 ± 0.060 | 19.567 ± 0.201 | 7.746 ± 0.182 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 9.823 ± 0.051 | - | 9.625 ± 0.429 | 8.720 ± 0.138 | 18.231 ± 0.869 | 7.380 ± 0.057 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.130 ± 0.007 | 0.130 ± 0.001 | unsupported | 0.373 ± 0.002 | 0.422 ± 0.029 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 2.301 ± 0.076 | 2.495 ± 0.625 | unsupported | 5.357 ± 0.086 | 4.628 ± 0.108 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.147 ± 0.002 | 0.164 ± 0.001 | unsupported | 0.289 ± 0.006 | 0.640 ± 0.137 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 1.782 ± 0.030 | 1.811 ± 0.165 | unsupported | 3.387 ± 0.512 | 4.373 ± 0.155 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 12.367 ± 0.552 | - | 12.556 ± 0.329 | 26.093 ± 0.276 | 19.671 ± 0.050 | 13.529 ± 1.945 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 7.187 ± 0.175 | - | 7.078 ± 0.067 | 13.476 ± 0.397 | 10.881 ± 0.147 | 8.229 ± 0.585 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 7.666 ± 1.791 | 7.259 ± 1.071 | 5.422 ± 0.017 | 29.363 ± 1.346 | 3.402 ± 0.075 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 4.218 ± 0.024 | 4.403 ± 0.465 | 3.644 ± 0.065 | 26.991 ± 0.382 | 2.905 ± 0.027 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 8.863 ± 0.247 | - | 8.959 ± 1.645 | 20.388 ± 0.336 | 20.173 ± 0.300 | 15.269 ± 15.636 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 7.035 ± 0.083 | - | 7.175 ± 0.088 | 9.469 ± 0.094 | 14.390 ± 0.595 | 13.930 ± 6.327 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.677 ± 0.016 | - | 0.606 ± 0.023 | 0.672 ± 0.036 | 3.265 ± 0.047 | 1.891 ± 0.012 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.484 ± 0.020 | - | 0.259 ± 0.027 | 0.772 ± 0.047 | 8.949 ± 4.350 | 2.003 ± 0.029 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 6.871 ± 0.182 | - | 6.579 ± 0.104 | 12.520 ± 0.293 | 10.821 ± 0.086 | 10.810 ± 0.075 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 7.398 ± 0.108 | - | 7.493 ± 0.110 | 9.820 ± 0.085 | 11.996 ± 0.537 | 11.193 ± 0.838 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 6.706 ± 0.103 | - | 6.527 ± 0.088 | 12.305 ± 0.234 | 10.635 ± 0.091 | 9.657 ± 1.698 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 7.592 ± 0.082 | - | 7.664 ± 0.049 | 9.972 ± 0.279 | 10.478 ± 0.379 | 10.557 ± 2.421 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.492 ± 0.069 | 0.545 ± 0.007 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 11.115 ± 0.786 | 10.447 ± 0.320 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 0.506 ± 0.007 | 0.495 ± 0.004 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 6.507 ± 0.358 | 6.368 ± 0.301 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.474 ± 0.074 | 0.501 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 10.332 ± 0.217 | 10.042 ± 0.953 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 0.496 ± 0.004 | 0.497 ± 0.069 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 6.209 ± 0.110 | 6.441 ± 0.281 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 9.059 ± 3.383 | - | 8.696 ± 0.239 | 16.874 ± 0.097 | 12.247 ± 0.173 | 9.626 ± 0.332 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 7.059 ± 0.044 | - | 5.014 ± 0.121 | 6.764 ± 0.131 | 6.417 ± 0.056 | 6.054 ± 1.611 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 21.462 ± 0.875 | 21.924 ± 0.480 | 35.906 ± 0.617 | 30.721 ± 1.082 | 29.118 ± 6.444 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 14.329 ± 0.152 | 13.974 ± 0.024 | 22.933 ± 0.354 | 25.808 ± 0.260 | 28.513 ± 9.583 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 12.287 ± 1.661 | - | 12.914 ± 0.177 | 20.412 ± 0.085 | 103.234 ± 0.494 | 14.502 ± 0.631 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 7.956 ± 0.098 | - | 7.986 ± 0.150 | 14.257 ± 0.069 | 90.321 ± 7.929 | 12.093 ± 0.753 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.040 ± 0.000 | 0.040 ± 0.001 | unsupported | 0.105 ± 0.021 | 0.096 ± 0.010 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 0.654 ± 0.053 | 0.645 ± 0.014 | unsupported | 1.537 ± 0.023 | 0.515 ± 0.567 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.026 ± 0.002 | 0.027 ± 0.000 | unsupported | 0.093 ± 0.090 | 0.059 ± 0.038 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.278 ± 0.002 | 0.288 ± 0.002 | unsupported | 0.606 ± 0.007 | 0.525 ± 0.265 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | unsupported | 0.067 ± 0.009 | 0.147 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.311 ± 0.001 | 0.313 ± 0.002 | unsupported | 0.785 ± 0.017 | 1.725 ± 0.043 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | unsupported | 0.047 ± 0.002 | 0.085 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.151 ± 0.001 | 0.152 ± 0.006 | unsupported | 0.320 ± 0.007 | 0.658 ± 0.011 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.068 ± 0.001 | 0.068 ± 0.001 | unsupported | 0.113 ± 0.000 | 0.119 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.146 ± 0.018 | 1.145 ± 0.006 | unsupported | 1.705 ± 0.005 | 1.281 ± 0.038 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.034 ± 0.000 | 0.034 ± 0.000 | unsupported | 0.030 ± 0.001 | 0.080 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.442 ± 0.002 | 0.429 ± 0.003 | unsupported | 0.642 ± 0.019 | 0.651 ± 0.021 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.027 ± 0.004 | 0.035 ± 0.005 | unsupported | 0.101 ± 0.001 | 0.116 ± 0.037 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.359 ± 0.006 | 0.375 ± 0.015 | unsupported | 0.601 ± 0.017 | 1.291 ± 0.019 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.064 ± 0.002 | 0.075 ± 0.007 | unsupported | 0.026 ± 0.000 | 0.103 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.281 ± 0.046 | 0.467 ± 0.049 | unsupported | 0.235 ± 0.010 | 0.752 ± 0.021 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.039 ± 0.004 | 0.045 ± 0.001 | unsupported | 0.064 ± 0.001 | 0.174 ± 0.012 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 0.495 ± 0.015 | 0.520 ± 0.028 | unsupported | 0.389 ± 0.012 | 2.070 ± 0.052 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.078 ± 0.002 | 0.085 ± 0.005 | unsupported | 0.013 ± 0.000 | 0.155 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.345 ± 0.022 | 0.354 ± 0.007 | unsupported | 0.172 ± 0.004 | 1.183 ± 0.053 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.045 ± 0.005 | 0.054 ± 0.013 | unsupported | unsupported | 0.186 ± 0.011 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 0.619 ± 0.010 | 0.623 ± 0.016 | unsupported | unsupported | 2.732 ± 0.020 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.093 ± 0.002 | 0.104 ± 0.003 | unsupported | unsupported | 0.171 ± 0.007 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.428 ± 0.001 | 0.452 ± 0.035 | unsupported | unsupported | 1.595 ± 0.099 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.005 ± 0.000 | 0.007 ± 0.000 | unsupported | 0.007 ± 0.000 | 0.028 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.054 ± 0.001 | 0.057 ± 0.003 | unsupported | 0.037 ± 0.001 | 0.262 ± 0.087 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.016 ± 0.000 | unsupported | 0.007 ± 0.000 | 0.021 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.044 ± 0.001 | 0.043 ± 0.002 | unsupported | 0.028 ± 0.003 | 0.101 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.015 ± 0.003 | 0.019 ± 0.004 | unsupported | 0.059 ± 0.000 | 0.121 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.193 ± 0.009 | 0.204 ± 0.011 | unsupported | 0.241 ± 0.002 | 1.302 ± 0.033 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.035 ± 0.006 | 0.040 ± 0.002 | unsupported | 0.021 ± 0.000 | 0.085 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.136 ± 0.020 | 0.159 ± 0.032 | unsupported | 0.146 ± 0.010 | 0.775 ± 0.038 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.001 | unsupported | 0.055 ± 0.001 | 0.116 ± 0.019 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.220 ± 0.001 | 0.227 ± 0.004 | unsupported | 0.792 ± 0.025 | 1.097 ± 0.028 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | unsupported | 0.039 ± 0.001 | 0.086 ± 0.121 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.111 ± 0.013 | 0.113 ± 0.002 | unsupported | 0.297 ± 0.006 | 0.725 ± 0.165 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | unsupported | 0.055 ± 0.001 | 0.114 ± 0.009 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.243 ± 0.001 | 0.242 ± 0.005 | unsupported | 0.782 ± 0.012 | 1.129 ± 0.028 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.015 ± 0.000 | unsupported | 0.041 ± 0.002 | 0.080 ± 0.005 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.117 ± 0.000 | 0.118 ± 0.002 | unsupported | 0.307 ± 0.005 | 0.592 ± 0.125 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.036 ± 0.001 | 0.045 ± 0.001 | unsupported | 0.073 ± 0.000 | 0.170 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 0.517 ± 0.018 | 0.512 ± 0.013 | unsupported | 0.431 ± 0.002 | 2.104 ± 0.087 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.076 ± 0.005 | 0.085 ± 0.006 | unsupported | 0.015 ± 0.000 | 0.146 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.331 ± 0.015 | 0.356 ± 0.006 | unsupported | 0.170 ± 0.011 | 1.191 ± 0.100 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.062 ± 0.000 | 0.062 ± 0.001 | unsupported | 0.105 ± 0.001 | 0.218 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.006 ± 0.005 | 0.979 ± 0.005 | unsupported | 1.583 ± 0.018 | 2.885 ± 0.030 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.032 ± 0.000 | 0.032 ± 0.039 | unsupported | 0.069 ± 0.001 | 0.126 ± 0.001 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.408 ± 0.001 | 0.397 ± 0.003 | unsupported | 0.575 ± 0.056 | 1.458 ± 0.045 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.364 ± 0.004 | 0.810 ± 0.017 | unsupported | 0.169 ± 0.003 | 0.118 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 6.754 ± 0.038 | 14.377 ± 0.390 | unsupported | 3.846 ± 1.706 | 1.162 ± 0.032 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.308 ± 0.013 | 0.832 ± 0.100 | unsupported | 0.087 ± 0.019 | 0.076 ± 0.006 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 4.369 ± 0.182 | 13.595 ± 0.329 | unsupported | 1.486 ± 0.026 | 0.612 ± 0.067 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 21.359 ± 19.948 | - | unsupported | 18.777 ± 0.064 | - | 18.553 ± 0.214 | 66.748 ± 0.842 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 16.997 ± 0.098 | - | unsupported | 16.414 ± 0.125 | - | 18.454 ± 0.069 | 24.295 ± 0.400 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 12.513 ± 0.143 | - | unsupported | 12.425 ± 0.067 | - | 12.486 ± 0.059 | 12.842 ± 0.043 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 11.790 ± 0.321 | - | unsupported | 11.503 ± 0.193 | - | 12.514 ± 0.109 | 11.448 ± 0.125 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 11.713 ± 0.182 | - | unsupported | 12.445 ± 0.054 | - | 11.786 ± 0.102 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 11.524 ± 0.148 | - | unsupported | 11.543 ± 3.595 | - | 12.166 ± 0.203 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 18.422 ± 0.049 | - | unsupported | 18.743 ± 0.295 | - | 18.379 ± 0.244 | 68.180 ± 0.358 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 16.572 ± 0.093 | - | unsupported | 16.548 ± 0.037 | - | 18.452 ± 0.187 | 26.598 ± 0.511 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 16.550 ± 0.239 | - | unsupported | 33.874 ± 1.431 | - | 20.254 ± 0.329 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 9.586 ± 0.253 | - | unsupported | 16.964 ± 0.805 | - | 9.596 ± 0.071 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 16.553 ± 0.248 | - | unsupported | 34.300 ± 0.912 | - | 20.035 ± 0.066 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 9.581 ± 0.027 | - | unsupported | 17.610 ± 2.017 | - | 9.411 ± 0.111 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 18.436 ± 0.136 | - | unsupported | 18.766 ± 0.101 | - | 18.476 ± 0.083 | 68.234 ± 1.157 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 16.947 ± 0.051 | - | unsupported | 16.498 ± 0.057 | - | 18.488 ± 0.138 | 24.528 ± 0.377 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 12.441 ± 0.063 | - | unsupported | 12.565 ± 0.104 | - | 12.506 ± 0.076 | 51.873 ± 0.901 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 11.465 ± 0.069 | - | unsupported | 11.545 ± 3.978 | - | 12.512 ± 0.071 | 19.222 ± 0.339 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.227 ± 0.002 | unsupported | unsupported | 0.501 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 3.474 ± 0.084 | unsupported | unsupported | 7.541 ± 0.183 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.245 ± 0.001 | unsupported | unsupported | 0.345 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 2.403 ± 0.052 | unsupported | unsupported | 3.960 ± 0.103 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 18.501 ± 2.032 | - | unsupported | 18.745 ± 0.244 | - | 18.439 ± 0.573 | 66.227 ± 1.379 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 16.965 ± 0.117 | - | unsupported | 16.373 ± 0.045 | - | 18.524 ± 0.205 | 24.406 ± 5.976 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 79.758 ± 2.522 | - | 0.001 ± 0.000 | 75.033 ± 3.051 | 79.049 ± 1.089 | 95.530 ± 4.554 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 29.556 ± 0.701 | - | 0.001 ± 0.000 | 23.257 ± 0.450 | 41.017 ± 1.504 | 96.134 ± 0.790 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 45.709 ± 1.239 | - | 44.402 ± 1.556 | 45.702 ± 0.803 | 51.180 ± 1.637 | 50.201 ± 0.367 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 16.487 ± 0.556 | - | 15.879 ± 0.185 | 16.676 ± 1.323 | 26.606 ± 0.678 | 52.885 ± 2.158 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 145.434 ± 5.764 | - | 154.757 ± 2.182 | 157.524 ± 8.324 | 159.486 ± 3.768 | 180.038 ± 4.073 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 46.678 ± 1.677 | - | 46.113 ± 1.990 | 46.752 ± 0.965 | 81.337 ± 7.727 | 189.228 ± 7.242 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 42.040 ± 1.228 | - | 38.397 ± 0.537 | 56.793 ± 2.773 | 43.793 ± 0.458 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 14.267 ± 1.080 | - | 13.695 ± 0.089 | 19.174 ± 1.183 | 22.368 ± 0.967 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 97.757 ± 2.250 | - | 0.001 ± 0.000 | 86.898 ± 1.925 | 94.573 ± 1.005 | 111.436 ± 1.258 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 28.220 ± 0.324 | - | 0.001 ± 0.000 | 28.255 ± 0.187 | 31.923 ± 0.597 | 115.562 ± 1.961 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 60.871 ± 2.843 | - | 0.001 ± 0.000 | 52.717 ± 0.452 | 53.008 ± 0.244 | 132.225 ± 9.893 | 88.888 ± 1.029 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 21.393 ± 0.594 | - | 0.001 ± 0.000 | 51.216 ± 0.337 | 27.832 ± 0.346 | 132.287 ± 1.955 | 39.061 ± 1.090 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 42.120 ± 0.537 | - | 43.350 ± 0.817 | 49.328 ± 0.292 | 46.549 ± 1.112 | 56.726 ± 0.685 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 14.221 ± 0.050 | - | 14.248 ± 0.223 | 15.994 ± 0.191 | 24.882 ± 0.460 | 60.715 ± 3.114 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 42.309 ± 2.495 | - | 41.248 ± 0.489 | 46.907 ± 0.831 | 46.260 ± 1.984 | 56.856 ± 0.138 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 14.030 ± 0.255 | - | 13.688 ± 0.060 | 14.874 ± 0.492 | 24.114 ± 0.506 | 59.380 ± 0.500 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.706478 | 294154.88 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 1.461927 | 91370.44 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 1.621749 | 101359.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.227897 | 201743.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.897214 | 118575.88 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.045458 | 127841.12 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 9.557463 | 597341.44 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 9.851447 | 615715.44 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 3.539624 | 221226.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 3.179350 | 198709.38 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.747830 | 421739.38 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 5.974529 | 373408.06 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 2.076566 | 129785.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 2.086010 | 130375.62 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 74.047938 | 4627996.12 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 85.711518 | 5356969.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 36.810279 | 2300642.44 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 39.927368 | 2495460.50 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 10.242328 | 640145.50 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.623693 | 288980.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.351861 | 146991.31 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.618344 | 163646.50 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 69.975029 | 4373439.31 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 54.188199 | 3386762.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 28.515298 | 1782206.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 28.970645 | 1810665.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 7.870506 | 491906.62 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.718386 | 544899.12 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 177.832447 | 11114527.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 167.159679 | 10447479.94 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.089615 | 505600.94 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.913880 | 494617.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 104.111136 | 6506946.00 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 101.880908 | 6367556.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 7.576262 | 473516.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 8.014213 | 500888.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 165.314253 | 10332140.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 160.670614 | 10041913.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.934391 | 495899.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.951466 | 496966.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 99.346798 | 6209174.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 103.048509 | 6440531.81 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.145285 | 96020.08 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.688550 | 104508.59 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.557582 | 39962.22 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.579436 | 40303.69 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.116269 | 514533.62 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.292653 | 1536581.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.231930 | 653991.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.162636 | 645329.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.798475 | 59351.17 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.963396 | 93178.06 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.687848 | 26372.62 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.716312 | 26817.38 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.200873 | 525109.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.851016 | 606377.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.220853 | 277606.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.300073 | 287509.12 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.402215 | 146909.61 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.265511 | 66648.61 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.221855 | 19091.48 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.240093 | 19376.45 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.798537 | 1724817.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.282628 | 785328.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.485644 | 310705.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.501217 | 312652.12 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.429618 | 84837.78 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.038359 | 47474.36 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.066911 | 16670.48 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.081854 | 16903.97 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.262415 | 657801.88 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.556982 | 319622.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.204930 | 150616.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.217809 | 152226.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.622476 | 119101.19 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.201976 | 112530.88 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.350109 | 67970.45 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.375687 | 68370.11 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.249375 | 1281171.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.636582 | 1704572.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.164469 | 1145558.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.156386 | 1144548.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.114282 | 79910.66 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.930676 | 30166.81 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.162856 | 33794.62 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.195114 | 34298.66 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.205640 | 650705.00 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.139022 | 642377.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.539515 | 442439.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.431612 | 428951.50 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.417898 | 115904.66 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.440386 | 100631.03 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.700738 | 26574.03 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.212370 | 34568.28 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.330808 | 1291351.00 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.808832 | 601104.00 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.869784 | 358723.00 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.001051 | 375131.38 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.620195 | 103440.55 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.643231 | 25675.48 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.112270 | 64254.22 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.806999 | 75109.36 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.019328 | 752416.00 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.881713 | 235214.12 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.250709 | 281338.62 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.739947 | 467493.38 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.151488 | 174242.00 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.092190 | 63940.47 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.527657 | 39494.64 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.900039 | 45313.11 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.562423 | 2070302.87 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.115965 | 389495.62 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.963856 | 495482.00 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.163607 | 520450.88 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.946909 | 155420.45 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.839698 | 13120.28 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.014261 | 78347.83 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.440806 | 85012.59 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.461225 | 1182653.12 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.379784 | 172473.00 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.761109 | 345138.62 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.834760 | 354345.00 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.913029 | 186141.08 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.862132 | 44720.81 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.465072 | 54141.75 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.858585 | 2732323.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.954672 | 619334.00 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.980882 | 622610.25 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.974991 | 171484.23 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.950125 | 92970.70 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.654749 | 103980.45 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.760346 | 1595043.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.421096 | 427637.00 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.612275 | 451534.38 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.800591 | 28134.23 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.435838 | 6809.97 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.292272 | 4566.75 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.460305 | 7192.27 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.095916 | 261989.50 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.295046 | 36880.75 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.434155 | 54269.38 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.453986 | 56748.25 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.342858 | 20982.16 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.479083 | 7485.67 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.916414 | 14318.97 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.041172 | 16268.31 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.806547 | 100818.38 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.220423 | 27552.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.355727 | 44465.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.341986 | 42748.25 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.757119 | 121204.98 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.791315 | 59239.30 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.932268 | 14566.69 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.217999 | 19031.23 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.415366 | 1301920.75 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.926560 | 240820.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.543961 | 192995.12 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.634629 | 204328.62 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.415306 | 84614.16 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.324641 | 20697.52 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.214925 | 34608.20 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.582530 | 40352.03 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.203377 | 775422.12 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.167344 | 145918.00 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.084418 | 135552.25 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.272702 | 159087.75 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.403835 | 115684.92 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.496429 | 54631.70 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.867450 | 13553.91 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.895322 | 13989.41 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.776430 | 1097053.75 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.333334 | 791666.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.762712 | 220339.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.819878 | 227484.75 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.495367 | 85865.11 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.473656 | 38650.88 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.908522 | 14195.66 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.923825 | 14434.77 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.800328 | 725041.00 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.372072 | 296509.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.890785 | 111348.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.907100 | 113387.50 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.315592 | 114306.12 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.508488 | 54820.12 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.905497 | 14148.39 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.921381 | 14396.58 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.028541 | 1128567.62 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.259462 | 782432.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.945407 | 243175.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.938487 | 242310.88 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.134682 | 80229.41 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.595320 | 40551.88 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.926820 | 14481.56 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.939178 | 14674.66 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.739496 | 592437.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.458564 | 307320.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.933119 | 116639.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.947641 | 118455.12 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.865386 | 169771.66 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.661169 | 72830.77 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.296447 | 35881.98 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.875762 | 44933.78 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.829075 | 2103634.38 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.447115 | 430889.38 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.135886 | 516985.75 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.092579 | 511572.37 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.375435 | 146491.17 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.986430 | 15412.97 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.871697 | 76120.27 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.431632 | 84869.25 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.524905 | 1190613.12 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.359413 | 169926.62 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.644123 | 330515.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.845777 | 355722.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.936155 | 217752.42 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.702661 | 104729.08 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.939639 | 61556.86 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.958988 | 61859.19 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.078949 | 2884868.62 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.664956 | 1583119.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.047542 | 1005942.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.834610 | 979326.25 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.039458 | 125616.53 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.424192 | 69128.00 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.049605 | 32025.08 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.071478 | 32366.84 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.665243 | 1458155.38 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.602581 | 575322.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.264770 | 408096.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.179811 | 397476.38 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.528594 | 117634.28 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.828523 | 169195.67 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 23.317340 | 364333.44 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 51.844956 | 810077.44 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.299240 | 1162405.00 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 30.771488 | 3846436.00 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 54.033651 | 6754206.38 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 115.017377 | 14377172.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.865837 | 76028.70 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.590974 | 87358.97 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 19.731846 | 308310.09 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 53.243040 | 831922.50 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.894139 | 611767.38 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.891153 | 1486394.12 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 34.954122 | 4369265.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 108.762086 | 13595260.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 8.019248 | 501203.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 3.638754 | 227422.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 120.648200 | 7540512.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 55.591908 | 3474494.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.514798 | 344674.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 3.923956 | 245247.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 63.364948 | 3960309.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 38.450459 | 2403153.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.014001 | 875.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001222 | 76.38 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013791 | 861.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001212 | 75.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013260 | 828.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007952 | 497.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000080 | 5.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.012759 | 797.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007612 | 475.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.013710 | 856.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006229 | 389.31 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000230 | 14.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.012989 | 811.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005829 | 364.31 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000061 | 3.81 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.013741 | 858.81 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004106 | 256.62 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000060 | 3.75 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.012309 | 769.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004077 | 254.81 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`julia-base`, 52.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`julia-base`, 52.165 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 45.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 45.174 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.0x faster than the slowest successful cell (`julia-base`, 39.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.6x faster than the slowest successful cell (`julia-base`, 39.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.5x faster than the slowest successful cell (`julia-base`, 51.591 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`julia-base`, 51.591 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 26.490 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 14.0x faster than the slowest successful cell (`julia-base`, 26.490 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 17.6x faster than the slowest successful cell (`pytorch-cpu`, 21.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 20.7x faster than the slowest successful cell (`pytorch-cpu`, 21.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 21.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 16.8x faster than the slowest successful cell (`pytorch-cpu`, 21.802 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 9.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 17.4x faster than the slowest successful cell (`pytorch-cpu`, 9.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 9.469 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 15.7x faster than the slowest successful cell (`pytorch-cpu`, 20.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 21.5x faster than the slowest successful cell (`pytorch-cpu`, 20.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 20.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 16.7x faster than the slowest successful cell (`pytorch-cpu`, 20.461 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 9.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 9.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 9.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 80.995 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=1, shape=`8388608`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`jax-cpu`, 80.995 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 19.1x faster than the slowest successful cell (`julia-base`, 50.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 19.0x faster than the slowest successful cell (`julia-base`, 50.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 11.1x faster than the slowest successful cell (`julia-base`, 4.949 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 23.0x faster than the slowest successful cell (`julia-base`, 5.003 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 22.1x faster than the slowest successful cell (`julia-base`, 5.003 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 22.4x faster than the slowest successful cell (`julia-base`, 5.003 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 5.009 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 5.009 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 18.4x faster than the slowest successful cell (`julia-base`, 5.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 23.4x faster than the slowest successful cell (`julia-base`, 5.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 24.5x faster than the slowest successful cell (`julia-base`, 5.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 23.2x faster than the slowest successful cell (`julia-base`, 5.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 21.0x faster than the slowest successful cell (`julia-base`, 5.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 27.5x faster than the slowest successful cell (`julia-base`, 5.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 26.5x faster than the slowest successful cell (`julia-base`, 5.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 27.6x faster than the slowest successful cell (`julia-base`, 5.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6383.4x faster than the slowest successful cell (`julia-base`, 6.652 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.5x faster than the slowest successful cell (`julia-base`, 6.678 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 6.678 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`julia-base`, 6.678 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 5377.0x faster than the slowest successful cell (`julia-base`, 6.678 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 18.1x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 11.6x faster than the slowest successful cell (`jax-cpu`, 8.949 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 18.5x faster than the slowest successful cell (`jax-cpu`, 8.949 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 34.5x faster than the slowest successful cell (`jax-cpu`, 8.949 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`jax-cpu`, 90.321 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`jax-cpu`, 90.321 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/log_softmax` (f32, threads=4, shape=`1024x64`): `pytorch-cpu` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.155 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.4x faster than the slowest successful cell (`tenferro-eager`, 14.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 10.9x faster than the slowest successful cell (`tenferro-eager`, 0.832 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 22.2x faster than the slowest successful cell (`tenferro-eager`, 13.595 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 82211.5x faster than the slowest successful cell (`julia-base`, 95.530 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 79978.6x faster than the slowest successful cell (`julia-base`, 96.134 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 104048.6x faster than the slowest successful cell (`julia-base`, 111.436 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 99451.2x faster than the slowest successful cell (`julia-base`, 115.562 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 132093.4x faster than the slowest successful cell (`julia-base`, 132.225 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 117902.5x faster than the slowest successful cell (`julia-base`, 132.287 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 138.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 159.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 77.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 58.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 214.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 192.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 16093.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 160.9x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13501.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 33.8x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 231011.6 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2310.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 223324.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 558.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 250640.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2506.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 231011.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 577.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 134083.6 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1340.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 119623.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 299.1x faster than the bound.
