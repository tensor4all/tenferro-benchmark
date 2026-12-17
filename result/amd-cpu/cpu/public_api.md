# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261217_184449/run.yaml`
- Timestamp: `2026-12-17T18:44:49.241281+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261217_184449`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

## CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261217_184449/cpu_public_api_t1_20261217_184449.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261217_184449/cpu_public_api_t4_20261217_184449.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 2.628 ± 0.030 | - | 2.601 ± 0.031 | - | 2.875 ± 0.072 | 3.677 ± 0.034 | 4.012 ± 0.089 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 1.910 ± 0.017 | - | 1.933 ± 0.021 | - | 1.568 ± 0.028 | 2.874 ± 0.085 | 2.863 ± 0.693 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 101.209 ± 0.556 | - | 101.553 ± 0.911 | - | 101.915 ± 3.155 | 101.415 ± 2.480 | 107.442 ± 15.314 | 121.033 ± 2.301 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 37.937 ± 0.276 | - | 37.922 ± 0.310 | - | 37.692 ± 0.929 | 56.366 ± 1.062 | 107.813 ± 0.602 | 48.170 ± 5.460 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 125.847 ± 3.449 | - | 126.516 ± 8.463 | - | 135.936 ± 3.084 | 139.328 ± 1.547 | 134.690 ± 19.053 | 133.356 ± 3.064 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 34.310 ± 0.256 | - | 34.439 ± 0.469 | - | 28.748 ± 2.837 | 72.225 ± 1.297 | 138.404 ± 8.938 | 44.281 ± 3.924 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 25.434 ± 0.500 | - | 25.382 ± 0.392 | - | 24.556 ± 0.061 | 73.388 ± 1.025 | 29.228 ± 0.482 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 13.480 ± 0.105 | - | 13.405 ± 0.088 | - | 12.644 ± 0.097 | 37.792 ± 0.433 | 15.395 ± 0.296 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 25.556 ± 0.687 | - | unsupported | - | 25.520 ± 0.157 | 80.219 ± 0.216 | 30.340 ± 3.070 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 13.891 ± 0.610 | - | unsupported | - | 13.130 ± 0.332 | 39.346 ± 2.979 | 18.430 ± 2.047 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 6.051 ± 0.096 | - | 6.071 ± 0.120 | - | 10.201 ± 0.095 | 10.028 ± 0.128 | 10.064 ± 0.244 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 8.677 ± 0.335 | - | 8.641 ± 0.187 | - | 9.540 ± 0.282 | 13.931 ± 4.685 | 13.747 ± 0.199 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 48.871 ± 3.026 | - | 46.965 ± 0.962 | - | 96.057 ± 2.057 | 85.819 ± 1.123 | 69.007 ± 10.990 | 68.347 ± 2.108 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 22.694 ± 0.628 | - | 22.664 ± 0.594 | - | 36.990 ± 0.524 | 46.696 ± 0.366 | 68.065 ± 6.520 | 31.423 ± 4.638 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 83.187 ± 2.537 | - | 86.945 ± 5.001 | - | 126.039 ± 1.821 | 172.968 ± 1.017 | 100.380 ± 2.836 | 107.483 ± 24.714 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 34.811 ± 0.462 | - | 34.710 ± 0.259 | - | 47.174 ± 0.318 | 66.617 ± 0.463 | 105.427 ± 2.655 | 42.129 ± 12.359 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 62.629 ± 0.355 | - | 60.381 ± 0.664 | - | 61.829 ± 0.480 | 61.354 ± 1.860 | 65.886 ± 3.326 | 65.399 ± 3.769 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 23.197 ± 2.166 | - | 23.076 ± 0.580 | - | 22.662 ± 0.395 | 33.553 ± 1.558 | 65.843 ± 0.982 | 26.668 ± 0.412 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.760 ± 0.032 | - | 17.165 ± 11.105 | - | 13.189 ± 4.676 | 13.843 ± 0.930 | 2.418 ± 0.360 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.884 ± 0.007 | - | 7.372 ± 0.575 | - | 6.552 ± 0.242 | 3.711 ± 0.913 | 2.444 ± 0.684 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 4.790 ± 0.050 | - | 4.813 ± 0.075 | - | 4.601 ± 0.054 | 5.804 ± 0.084 | 6.575 ± 0.098 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.073 ± 0.055 | - | 3.029 ± 0.029 | - | 3.099 ± 0.142 | 6.722 ± 0.224 | 5.791 ± 0.121 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 3.257 ± 0.151 | - | 3.167 ± 0.068 | - | 3.128 ± 0.053 | 4.338 ± 0.047 | 4.128 ± 0.050 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 2.544 ± 0.017 | - | 2.353 ± 0.058 | - | 2.184 ± 0.179 | 3.520 ± 0.068 | 3.062 ± 0.029 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 4.969 ± 0.044 | - | 4.956 ± 0.041 | - | 3.703 ± 0.027 | 4.820 ± 0.025 | 5.288 ± 0.312 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 4.976 ± 0.124 | - | 4.985 ± 0.096 | - | 3.805 ± 0.649 | 6.412 ± 0.680 | 6.575 ± 0.171 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 25.266 ± 0.234 | - | 25.113 ± 0.258 | - | 24.852 ± 0.197 | 73.384 ± 0.247 | 27.796 ± 0.112 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 13.368 ± 0.133 | - | 13.528 ± 0.115 | - | 13.033 ± 0.601 | 38.352 ± 0.387 | 14.605 ± 0.157 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 28.759 ± 0.127 | - | unsupported | - | 25.983 ± 0.168 | 60.141 ± 0.448 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 16.135 ± 0.098 | - | unsupported | - | 12.807 ± 0.039 | 30.161 ± 0.328 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 102.353 ± 5.570 | - | 102.139 ± 1.021 | - | 103.381 ± 4.390 | 106.891 ± 1.208 | 109.706 ± 3.336 | 122.884 ± 0.749 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 37.329 ± 0.410 | - | 36.972 ± 1.011 | - | 37.644 ± 0.132 | 59.447 ± 2.838 | 107.263 ± 8.655 | 50.846 ± 1.655 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 119.846 ± 1.869 | - | 119.425 ± 1.192 | - | 118.303 ± 5.575 | 136.676 ± 0.636 | 120.077 ± 12.942 | 133.721 ± 1.116 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 45.134 ± 1.349 | - | 44.210 ± 0.635 | - | 44.289 ± 0.348 | 85.933 ± 17.835 | 114.297 ± 15.846 | 55.717 ± 1.091 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 39.680 ± 0.492 | - | 44.738 ± 2.071 | - | 55.984 ± 1.271 | 51.897 ± 2.100 | 53.671 ± 0.168 | 60.284 ± 2.990 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 7.961 ± 0.190 | - | 16.225 ± 0.622 | - | 22.077 ± 0.658 | 26.093 ± 0.289 | 53.880 ± 5.822 | 25.223 ± 5.211 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 16.133 ± 0.183 | - | 15.991 ± 0.179 | - | 33.868 ± 0.292 | 38.146 ± 0.090 | 35.031 ± 3.400 | 38.630 ± 3.686 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 7.051 ± 0.701 | - | 7.904 ± 0.254 | - | 12.698 ± 0.219 | 20.454 ± 0.326 | 32.597 ± 4.472 | 15.403 ± 5.804 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 34.394 ± 2.002 | - | 35.511 ± 3.402 | - | 54.199 ± 1.681 | 44.703 ± 0.468 | 31.847 ± 0.341 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 17.046 ± 0.205 | - | 17.367 ± 1.542 | - | 21.101 ± 0.806 | 23.473 ± 0.180 | 32.804 ± 1.255 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 19.778 ± 1.411 | - | 20.044 ± 3.773 | - | 31.147 ± 0.650 | 67.859 ± 1.899 | 57.601 ± 4.781 | 60.492 ± 3.788 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 6.815 ± 0.089 | - | 6.785 ± 0.070 | - | 11.425 ± 0.293 | 36.594 ± 0.769 | 58.066 ± 6.927 | 24.658 ± 5.783 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 116.333 ± 5.905 | - | 110.536 ± 22.412 | - | 117.791 ± 4.322 | 158.663 ± 0.773 | 123.792 ± 2.136 | 135.336 ± 1.658 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 44.367 ± 6.216 | - | 43.728 ± 1.644 | - | 42.746 ± 0.451 | 84.310 ± 1.454 | 121.454 ± 3.830 | 55.959 ± 2.724 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 14.491 ± 1.708 | - | 14.444 ± 2.659 | - | 29.866 ± 0.535 | 49.916 ± 0.616 | 59.268 ± 7.329 | 57.029 ± 5.858 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 4.033 ± 0.275 | - | 4.581 ± 0.082 | - | 10.386 ± 0.306 | 17.839 ± 8.331 | 56.918 ± 7.738 | 22.150 ± 9.079 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 25.460 ± 0.546 | - | 27.097 ± 0.366 | - | 30.966 ± 0.614 | 23.241 ± 12.052 | 29.128 ± 2.241 | 31.430 ± 3.963 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 4.767 ± 0.147 | - | 4.794 ± 0.647 | - | 8.340 ± 0.154 | 11.697 ± 0.893 | 29.517 ± 6.237 | 12.666 ± 5.804 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 42.099 ± 4.839 | - | 45.228 ± 1.299 | - | 32.403 ± 0.198 | 65.413 ± 0.127 | 66.872 ± 7.637 | 71.340 ± 8.536 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 7.084 ± 0.145 | - | 7.296 ± 0.269 | - | 11.276 ± 5.227 | 34.854 ± 0.614 | 67.384 ± 6.992 | 27.210 ± 8.042 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 22.459 ± 0.406 | - | 14.939 ± 2.621 | - | 26.702 ± 0.388 | 42.481 ± 0.219 | 34.324 ± 0.447 | 36.540 ± 4.165 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 3.151 ± 0.085 | - | 3.120 ± 0.031 | - | 7.724 ± 0.222 | 22.758 ± 0.125 | 35.132 ± 5.520 | 14.868 ± 5.545 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.258 ± 0.003 | 0.287 ± 0.013 | unsupported | - | unsupported | 0.468 ± 0.003 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.247 ± 0.024 | 0.236 ± 0.021 | unsupported | - | unsupported | 0.381 ± 0.033 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.211 ± 0.014 | 0.229 ± 0.024 | unsupported | - | unsupported | 0.429 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.228 ± 0.020 | 0.250 ± 0.114 | unsupported | - | unsupported | 0.357 ± 0.047 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 114.908 ± 3.272 | - | 115.071 ± 7.173 | - | 119.462 ± 1.903 | 139.170 ± 1.474 | 126.615 ± 4.009 | 134.504 ± 1.600 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 43.882 ± 2.475 | - | 42.930 ± 1.369 | - | 44.641 ± 0.678 | 73.804 ± 1.279 | 128.059 ± 6.000 | 56.429 ± 4.829 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 114.482 ± 1.582 | - | 114.551 ± 2.944 | - | 118.775 ± 0.660 | 138.624 ± 5.005 | 129.929 ± 7.662 | 136.220 ± 5.514 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 43.701 ± 3.539 | - | 43.097 ± 1.744 | - | 44.423 ± 0.689 | 73.601 ± 0.376 | 126.340 ± 1.856 | 56.996 ± 6.071 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 115.713 ± 7.983 | - | 118.801 ± 0.867 | - | 113.499 ± 0.848 | 137.215 ± 3.488 | 120.104 ± 1.530 | 136.267 ± 5.364 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 44.952 ± 0.442 | - | 44.537 ± 3.714 | - | 43.600 ± 0.279 | 72.679 ± 0.962 | 121.424 ± 1.932 | 69.530 ± 16.478 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 102.420 ± 13.418 | - | 102.704 ± 1.167 | - | 102.844 ± 2.803 | 106.372 ± 4.407 | 112.555 ± 11.885 | 125.759 ± 4.904 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 37.677 ± 0.801 | - | 37.204 ± 0.471 | - | 37.308 ± 0.419 | 58.030 ± 3.064 | 107.819 ± 1.655 | 50.153 ± 1.506 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 56.940 ± 0.153 | - | 56.743 ± 0.409 | - | 33.676 ± 0.946 | 66.923 ± 0.220 | 104.411 ± 0.132 | 75.983 ± 8.956 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 26.543 ± 1.150 | - | 27.760 ± 0.933 | - | 12.398 ± 0.218 | 34.956 ± 1.998 | 104.561 ± 0.598 | 33.802 ± 12.628 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 25.935 ± 1.499 | - | 25.417 ± 2.770 | - | 17.528 ± 0.307 | 80.000 ± 1.071 | 28.683 ± 0.395 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 8.931 ± 0.191 | - | 11.348 ± 0.094 | - | 6.339 ± 0.173 | 40.849 ± 0.466 | 30.554 ± 2.245 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.824 ± 0.083 | - | 1.849 ± 0.014 | - | 1.164 ± 0.024 | 5.313 ± 2.078 | 1.388 ± 0.039 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.819 ± 0.015 | - | 0.822 ± 0.018 | - | 0.615 ± 0.021 | 3.533 ± 1.199 | 1.472 ± 0.524 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.218 ± 0.070 | - | 1.217 ± 0.019 | - | 1.767 ± 0.010 | 1.625 ± 0.017 | 1.175 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.593 ± 0.431 | - | 0.653 ± 0.030 | - | 0.892 ± 0.014 | 0.932 ± 0.016 | 1.245 ± 0.123 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 34.597 ± 2.047 | - | 30.302 ± 5.827 | - | 16.902 ± 0.205 | 79.721 ± 0.269 | 23.680 ± 1.100 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 9.109 ± 2.363 | - | 8.706 ± 0.701 | - | 5.935 ± 0.124 | 40.379 ± 0.119 | 24.330 ± 0.296 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.837 ± 0.028 | - | 1.824 ± 0.026 | - | 1.165 ± 0.012 | 5.812 ± 1.735 | 1.346 ± 0.037 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.821 ± 0.011 | - | 0.823 ± 0.005 | - | 0.599 ± 0.019 | 2.537 ± 0.114 | 1.498 ± 0.175 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.242 ± 0.024 | - | 1.232 ± 0.035 | - | 1.776 ± 0.029 | 1.594 ± 0.026 | 1.169 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.577 ± 0.014 | - | 0.649 ± 0.017 | - | 0.889 ± 0.007 | 1.483 ± 0.516 | 1.218 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 17.634 ± 0.318 | - | 17.355 ± 0.290 | - | 16.976 ± 0.448 | 29.240 ± 0.135 | 17.558 ± 0.135 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 8.047 ± 0.251 | - | 8.313 ± 0.360 | - | 7.330 ± 0.356 | 15.543 ± 0.083 | 18.205 ± 0.329 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.151 ± 0.016 | - | 1.157 ± 0.010 | - | 1.162 ± 0.002 | 1.315 ± 0.088 | 1.140 ± 0.011 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.601 ± 0.017 | - | 0.610 ± 0.022 | - | 0.606 ± 0.017 | 0.910 ± 0.077 | 1.136 ± 0.015 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.158 ± 0.025 | - | 1.158 ± 0.010 | - | 1.696 ± 0.005 | 1.276 ± 0.024 | 1.139 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.574 ± 0.026 | - | 0.591 ± 0.020 | - | 0.799 ± 0.028 | 0.807 ± 0.588 | 1.153 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 20.081 ± 1.043 | - | 17.496 ± 0.439 | - | 17.148 ± 0.157 | 21.107 ± 0.083 | 17.515 ± 0.483 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 8.295 ± 0.135 | - | 8.059 ± 0.350 | - | 7.316 ± 0.644 | 11.536 ± 1.035 | 18.326 ± 0.387 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.143 ± 0.013 | - | 1.149 ± 0.004 | - | 1.163 ± 0.019 | 1.352 ± 0.069 | 1.140 ± 0.007 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.500 ± 0.020 | - | 0.606 ± 0.020 | - | 0.606 ± 0.021 | 1.288 ± 0.537 | 1.166 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.155 ± 0.009 | 1.155 ± 0.004 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.600 ± 0.012 | 0.605 ± 0.133 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.177 ± 0.005 | 1.176 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.758 ± 0.024 | 0.759 ± 0.058 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.158 ± 0.021 | - | 1.174 ± 0.016 | - | 1.695 ± 0.023 | 1.322 ± 0.027 | 1.159 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.553 ± 0.028 | - | 0.598 ± 0.022 | - | 0.804 ± 0.006 | 1.354 ± 0.620 | 1.202 ± 0.121 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 36.120 ± 0.244 | - | 34.815 ± 0.503 | - | 65.443 ± 1.620 | 63.957 ± 0.601 | 64.093 ± 9.258 | 69.557 ± 8.341 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 12.053 ± 0.039 | - | 11.932 ± 0.066 | - | 19.404 ± 0.736 | 36.934 ± 3.415 | 68.497 ± 9.436 | 25.283 ± 5.837 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 136.918 ± 0.331 | - | 136.415 ± 1.249 | - | 133.154 ± 0.625 | 253.481 ± 1.252 | 198.505 ± 1.622 | 198.469 ± 1.207 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 49.119 ± 2.018 | - | 45.197 ± 1.030 | - | 41.881 ± 0.566 | 144.013 ± 27.658 | 202.203 ± 1.287 | 79.731 ± 1.528 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 117.765 ± 0.859 | - | 118.917 ± 4.655 | - | 130.584 ± 0.770 | 124.882 ± 1.308 | 123.802 ± 8.432 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 46.534 ± 1.374 | - | 46.079 ± 5.610 | - | 46.715 ± 6.176 | 67.955 ± 0.604 | 124.778 ± 4.912 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 106.017 ± 6.271 | - | 104.596 ± 2.224 | - | 109.542 ± 1.210 | 116.112 ± 7.727 | 110.297 ± 3.514 | 127.039 ± 1.529 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 38.428 ± 0.644 | - | 37.898 ± 0.507 | - | 38.886 ± 0.744 | 62.423 ± 3.327 | 112.606 ± 1.841 | 51.991 ± 2.784 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 21.310 ± 0.342 | - | 23.157 ± 0.633 | - | 32.856 ± 0.231 | 69.600 ± 1.194 | 56.887 ± 7.265 | 64.490 ± 5.711 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 5.653 ± 0.097 | - | 5.682 ± 0.038 | - | 11.411 ± 0.151 | 36.701 ± 0.450 | 56.852 ± 9.253 | 22.965 ± 7.438 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 120.944 ± 1.154 | - | 121.941 ± 1.414 | - | 121.000 ± 4.308 | 120.996 ± 6.212 | 187.352 ± 5.798 | 182.945 ± 1.226 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 41.710 ± 0.850 | - | 42.345 ± 0.287 | - | 40.543 ± 0.464 | 67.584 ± 13.144 | 190.357 ± 11.979 | 64.259 ± 1.432 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 115.988 ± 3.875 | - | 118.823 ± 2.913 | - | 116.348 ± 0.973 | 136.606 ± 0.607 | 119.961 ± 2.486 | 134.947 ± 4.017 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 45.606 ± 2.744 | - | 44.139 ± 0.946 | - | 44.318 ± 0.284 | 72.368 ± 0.625 | 120.683 ± 12.188 | 56.105 ± 3.342 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 54.703 ± 1.110 | - | 53.940 ± 0.894 | - | 34.590 ± 0.249 | 43.555 ± 1.206 | 62.348 ± 5.814 | 68.171 ± 6.046 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 14.289 ± 0.167 | - | 13.359 ± 1.012 | - | 13.010 ± 1.085 | 23.267 ± 0.262 | 64.157 ± 9.404 | 26.120 ± 9.251 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 117.708 ± 2.600 | 119.515 ± 5.007 | unsupported | - | 131.643 ± 0.396 | 124.333 ± 1.520 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 46.403 ± 0.469 | 45.825 ± 3.825 | unsupported | - | 46.466 ± 0.474 | 67.944 ± 0.539 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 1.141 ± 0.025 | - | 1.156 ± 0.010 | - | 1.153 ± 0.001 | 1.166 ± 0.022 | 6.693 ± 3.945 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.595 ± 0.021 | - | 0.603 ± 0.026 | - | 0.611 ± 0.022 | 1.159 ± 0.015 | 2.007 ± 0.402 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.142 ± 0.009 | - | 1.141 ± 0.015 | - | 1.162 ± 0.012 | 1.181 ± 0.102 | 5.680 ± 3.808 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.812 ± 0.152 | - | 0.602 ± 0.069 | - | 0.600 ± 0.029 | 0.678 ± 0.033 | 1.766 ± 1.312 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.711 ± 0.002 | - | unsupported | - | 1.764 ± 0.038 | 1.783 ± 0.004 | 4.400 ± 12.802 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 1.070 ± 0.236 | - | unsupported | - | 0.948 ± 0.015 | 1.245 ± 0.161 | 7.500 ± 8.703 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.493 ± 0.025 | - | 0.492 ± 0.042 | - | 0.782 ± 0.004 | 0.363 ± 0.039 | 1.079 ± 0.095 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.622 ± 0.262 | - | 0.396 ± 0.231 | - | 0.383 ± 0.027 | 0.295 ± 0.129 | 1.069 ± 0.099 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.145 ± 0.016 | - | 1.142 ± 0.001 | - | 1.754 ± 0.012 | 1.178 ± 0.014 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.672 ± 0.053 | - | 0.597 ± 0.021 | - | 0.915 ± 0.008 | 0.658 ± 0.035 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.137 ± 0.007 | - | 1.146 ± 0.015 | - | 1.164 ± 0.013 | 1.168 ± 0.023 | 6.572 ± 12.717 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.593 ± 0.020 | - | 0.606 ± 0.024 | - | 0.602 ± 0.013 | 0.649 ± 0.026 | 6.761 ± 7.519 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 1.129 ± 0.173 | - | 1.064 ± 0.158 | - | 0.834 ± 0.012 | 0.669 ± 0.029 | 1.806 ± 0.103 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.988 ± 0.051 | - | 1.010 ± 0.076 | - | 0.689 ± 0.056 | 0.815 ± 0.117 | 1.773 ± 0.178 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.726 ± 0.042 | - | 0.001 ± 0.000 | - | 1.750 ± 0.037 | 1.736 ± 0.044 | 8.127 ± 0.876 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 1.058 ± 0.067 | - | 0.001 ± 0.000 | - | 0.891 ± 0.017 | 0.958 ± 0.104 | 8.991 ± 1.558 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.071 ± 0.009 | - | 0.069 ± 0.006 | - | 0.059 ± 0.005 | 0.105 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.109 ± 0.000 | - | 0.112 ± 0.003 | - | 0.073 ± 0.002 | 0.139 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.212 ± 0.011 | - | 0.225 ± 0.014 | - | 0.290 ± 0.015 | 0.256 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.129 ± 0.003 | 0.120 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.061 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.004 ± 0.001 | - | 0.004 ± 0.002 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.057 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.309 ± 0.013 | - | 0.356 ± 0.026 | - | 1.004 ± 0.006 | 0.641 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.017 ± 0.000 | - | 0.018 ± 0.001 | - | 0.028 ± 0.000 | 0.075 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.002 | 0.058 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.065 ± 0.005 | - | 0.091 ± 0.002 | - | 0.049 ± 0.001 | 0.074 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.114 ± 0.007 | - | 0.143 ± 0.024 | - | 0.091 ± 0.001 | 0.130 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.084 ± 0.004 | - | 0.086 ± 0.001 | - | 0.284 ± 0.018 | 0.356 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.059 ± 0.002 | - | 0.058 ± 0.002 | - | 0.096 ± 0.005 | 0.147 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.026 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.060 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.144 ± 0.003 | - | 0.165 ± 0.012 | - | 0.691 ± 0.004 | 0.996 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.039 ± 0.001 | 0.080 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.062 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.418 ± 0.029 | - | 0.409 ± 0.017 | - | 0.569 ± 0.052 | 0.612 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.656 ± 0.009 | - | 1.697 ± 0.062 | - | 1.905 ± 0.025 | 2.035 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 5.397 ± 0.070 | - | 5.535 ± 0.034 | - | 6.134 ± 0.053 | 7.055 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.758 ± 0.095 | - | 1.758 ± 0.023 | - | 1.664 ± 0.014 | 2.402 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.081 ± 0.004 | - | 0.078 ± 0.001 | - | 0.099 ± 0.007 | 0.136 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.003 ± 0.004 | - | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.005 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.027 ± 0.001 | 0.056 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.032 ± 0.001 | 0.064 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 14.489 ± 0.219 | - | 14.695 ± 0.414 | - | 13.098 ± 0.127 | 18.843 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.005 | - | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.599 ± 0.041 | - | 0.618 ± 0.022 | - | 0.659 ± 0.029 | 0.792 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.022 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.043 ± 0.001 | - | 0.045 ± 0.000 | - | 0.055 ± 0.002 | 0.090 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.182 ± 0.042 | - | 0.181 ± 0.004 | - | 0.597 ± 0.158 | 0.616 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.638 ± 0.010 | - | 0.639 ± 0.015 | - | 1.897 ± 0.026 | 2.659 ± 0.216 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.958 ± 0.012 | - | 1.972 ± 0.037 | - | 6.972 ± 0.025 | 5.867 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.787 ± 0.176 | - | 1.801 ± 0.123 | - | 1.331 ± 0.051 | 4.169 ± 0.998 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.080 ± 0.006 | - | 0.093 ± 0.006 | - | 0.107 ± 0.009 | 0.154 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.001 | - | 0.013 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.024 ± 0.000 | - | 0.026 ± 0.001 | 0.046 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.011 ± 0.003 | - | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.023 ± 0.003 | - | 0.028 ± 0.005 | - | 0.032 ± 0.001 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 6.399 ± 0.142 | - | 6.395 ± 0.225 | - | 10.421 ± 0.078 | 26.021 ± 5.744 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.241 ± 0.009 | - | 0.244 ± 0.016 | - | 0.764 ± 0.022 | 1.875 ± 1.711 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.019 ± 0.003 | - | 0.022 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | 0.052 ± 0.001 | - | 0.055 ± 0.001 | 0.083 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.376 ± 0.013 | - | 0.377 ± 0.007 | - | 0.417 ± 0.035 | 0.303 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.459 ± 0.011 | - | 1.557 ± 0.034 | - | 1.512 ± 0.019 | 1.440 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 4.984 ± 0.097 | - | 4.706 ± 0.057 | - | 4.536 ± 0.032 | 4.895 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.318 ± 0.016 | - | 1.406 ± 0.052 | - | 0.918 ± 0.031 | 1.252 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.068 ± 0.002 | - | 0.066 ± 0.005 | - | 0.060 ± 0.001 | 0.110 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.002 | - | 0.011 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.002 | - | 0.022 ± 0.004 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.025 ± 0.001 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 10.728 ± 0.306 | - | 10.935 ± 0.577 | - | 7.156 ± 0.118 | 9.445 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.520 ± 0.020 | - | 0.516 ± 0.010 | - | 0.398 ± 0.014 | 0.597 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.021 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.038 ± 0.001 | - | 0.039 ± 0.006 | - | 0.042 ± 0.000 | 0.075 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.375 ± 0.016 | - | 0.509 ± 0.015 | - | 0.496 ± 0.112 | 0.294 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.553 ± 0.004 | - | 0.556 ± 0.016 | - | 1.545 ± 0.008 | 0.977 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.686 ± 0.011 | - | 1.689 ± 0.015 | - | 5.273 ± 0.061 | 3.349 ± 0.086 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.422 ± 0.091 | - | 1.382 ± 0.072 | - | 0.838 ± 0.041 | 1.460 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.068 ± 0.004 | - | 0.079 ± 0.007 | - | 0.071 ± 0.004 | 0.101 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.002 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.003 | - | 0.007 ± 0.000 | - | 0.008 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.003 | - | 0.009 ± 0.002 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.002 | - | 0.020 ± 0.000 | - | 0.019 ± 0.002 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.007 | - | 0.027 ± 0.000 | - | 0.025 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 4.361 ± 0.169 | - | 4.730 ± 0.337 | - | 6.358 ± 0.023 | 12.986 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.212 ± 0.009 | - | 0.214 ± 0.012 | - | 0.489 ± 0.011 | 0.455 ± 0.193 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.003 | - | 0.046 ± 0.000 | - | 0.042 ± 0.001 | 0.073 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.303 ± 0.023 | - | 0.311 ± 0.012 | - | 0.181 ± 0.013 | 0.307 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.025 ± 0.010 | - | 1.052 ± 0.014 | - | 0.839 ± 0.002 | 1.442 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.009 ± 0.014 | - | 3.015 ± 0.014 | - | 2.561 ± 0.002 | 4.852 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.521 ± 0.018 | - | 0.507 ± 0.014 | - | 0.435 ± 0.027 | 1.226 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.002 | - | 0.002 ± 0.000 | - | 0.007 ± 0.001 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.034 ± 0.001 | 0.120 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.004 | - | 0.018 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.041 ± 0.133 | - | 3.971 ± 0.084 | - | 3.566 ± 0.136 | 9.282 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.272 ± 0.012 | - | 0.262 ± 0.010 | - | 0.211 ± 0.009 | 0.598 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.028 ± 0.000 | 0.094 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.295 ± 0.017 | - | 0.406 ± 0.015 | - | 0.237 ± 0.002 | 0.291 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.389 ± 0.011 | - | 0.397 ± 0.011 | - | 0.842 ± 0.004 | 0.981 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.096 ± 0.013 | - | 1.070 ± 0.032 | - | 2.820 ± 0.021 | 3.217 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.507 ± 0.014 | - | 0.553 ± 0.030 | - | 0.548 ± 0.013 | 1.411 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.037 ± 0.003 | - | 0.043 ± 0.000 | - | 0.037 ± 0.001 | 0.098 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.004 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | - | 0.015 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.004 | - | 0.012 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.440 ± 0.005 | - | 1.457 ± 0.023 | - | 4.274 ± 0.037 | 11.268 ± 0.338 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.003 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.104 ± 0.010 | - | 0.107 ± 0.002 | - | 0.233 ± 0.018 | 0.404 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.024 ± 0.000 | - | 0.030 ± 0.000 | - | 0.028 ± 0.000 | 0.099 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.112 ± 0.000 | - | 0.105 ± 0.007 | - | 0.135 ± 0.004 | 0.104 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.204 ± 0.016 | - | 0.200 ± 0.004 | - | 0.178 ± 0.010 | 0.174 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.540 ± 0.030 | - | 0.546 ± 0.019 | - | 0.675 ± 0.033 | 0.511 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.109 ± 0.008 | - | 0.109 ± 0.003 | - | 0.118 ± 0.006 | 0.185 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.001 | - | 0.018 ± 0.000 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.010 ± 0.001 | - | 0.012 ± 0.000 | - | 0.021 ± 0.000 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.038 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.859 ± 0.036 | - | 0.907 ± 0.028 | - | 1.040 ± 0.037 | 1.177 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.055 ± 0.002 | - | 0.056 ± 0.003 | - | 0.061 ± 0.004 | 0.098 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.027 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.016 ± 0.000 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.101 ± 0.003 | - | 0.150 ± 0.004 | - | 0.107 ± 0.006 | 0.108 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.207 ± 0.024 | - | 0.271 ± 0.014 | - | 0.132 ± 0.004 | 0.190 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.265 ± 0.008 | - | 0.247 ± 0.014 | - | 0.367 ± 0.032 | 0.712 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.165 ± 0.009 | - | 0.164 ± 0.007 | - | 0.124 ± 0.005 | 0.173 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | - | 0.022 ± 0.001 | 0.050 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.010 ± 0.001 | - | 0.013 ± 0.000 | - | 0.026 ± 0.002 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.002 | - | 0.006 ± 0.001 | - | 0.014 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.001 | - | 0.018 ± 0.000 | 0.042 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.002 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.003 | - | 0.018 ± 0.000 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.394 ± 0.032 | - | 0.392 ± 0.031 | - | 0.534 ± 0.028 | 0.869 ± 0.184 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.037 ± 0.001 | - | 0.037 ± 0.001 | - | 0.055 ± 0.002 | 0.128 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.001 | 0.041 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.021 ± 0.002 | 0.046 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.217 ± 0.018 | - | 0.225 ± 0.016 | - | 0.157 ± 0.012 | 0.227 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.509 ± 0.005 | - | 0.510 ± 0.010 | - | 0.579 ± 0.009 | 0.605 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.352 ± 0.016 | - | 1.350 ± 0.016 | - | 1.387 ± 0.024 | 1.594 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.305 ± 0.009 | - | 0.306 ± 0.015 | - | 0.369 ± 0.015 | 0.564 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | - | 0.016 ± 0.000 | 0.074 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.018 ± 0.006 | - | 0.019 ± 0.000 | - | 0.021 ± 0.003 | 0.052 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.009 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.473 ± 0.063 | - | 2.522 ± 0.105 | - | 2.892 ± 0.056 | 4.304 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.120 ± 0.004 | - | 0.126 ± 0.005 | - | 0.087 ± 0.003 | 0.179 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.004 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.215 ± 0.012 | - | 0.301 ± 0.016 | - | 0.218 ± 0.004 | 0.242 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.200 ± 0.010 | - | 0.203 ± 0.015 | - | 0.689 ± 0.061 | 0.578 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.500 ± 0.011 | - | 0.512 ± 0.025 | - | 1.589 ± 0.030 | 1.026 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.311 ± 0.007 | - | 0.331 ± 0.012 | - | 0.304 ± 0.019 | 1.994 ± 0.789 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.024 ± 0.002 | - | 0.026 ± 0.003 | - | 0.023 ± 0.001 | 0.052 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.002 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.017 ± 0.000 | - | 0.026 ± 0.002 | - | 0.023 ± 0.006 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.163 ± 0.042 | - | 1.137 ± 0.036 | - | 2.265 ± 0.064 | 11.981 ± 2.106 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.073 ± 0.009 | - | 0.075 ± 0.002 | - | 0.116 ± 0.007 | 0.180 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.002 | - | 0.012 ± 0.003 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.012 ± 0.002 | - | 0.019 ± 0.000 | - | 0.023 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.134 ± 0.006 | - | 0.109 ± 0.003 | - | 0.066 ± 0.002 | 0.217 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.196 ± 0.025 | - | 0.180 ± 0.016 | - | 0.083 ± 0.001 | 0.290 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.542 ± 0.014 | - | 0.491 ± 0.015 | - | 0.642 ± 0.042 | 0.604 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.079 ± 0.009 | - | 0.074 ± 0.003 | - | 0.095 ± 0.004 | 0.159 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.009 ± 0.003 | - | 0.010 ± 0.000 | - | 0.018 ± 0.000 | 0.042 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.566 ± 0.018 | - | 0.608 ± 0.024 | - | 0.732 ± 0.012 | 0.966 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.040 ± 0.001 | - | 0.041 ± 0.001 | - | 0.057 ± 0.014 | 0.096 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.020 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.135 ± 0.007 | - | 0.153 ± 0.006 | - | 0.091 ± 0.002 | 0.216 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.104 ± 0.011 | - | 0.150 ± 0.009 | - | 0.142 ± 0.029 | 0.276 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.231 ± 0.030 | - | 0.260 ± 0.095 | - | 0.440 ± 0.019 | 0.856 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.126 ± 0.005 | - | 0.115 ± 0.014 | - | 0.099 ± 0.005 | 0.145 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.022 ± 0.001 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.001 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.004 ± 0.004 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.002 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.020 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.002 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.010 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.021 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.290 ± 0.025 | - | 0.339 ± 0.006 | - | 0.402 ± 0.035 | 0.754 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.002 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.027 ± 0.001 | - | 0.034 ± 0.001 | - | 0.048 ± 0.001 | 0.133 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.006 ± 0.000 | - | 0.006 ± 0.002 | - | 0.016 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.024 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.848 ± 0.033 | - | 0.842 ± 0.013 | - | 1.140 ± 0.009 | 1.501 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.977 ± 0.016 | - | 2.983 ± 0.012 | - | 4.365 ± 0.040 | 4.086 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 9.533 ± 0.030 | - | 9.579 ± 0.030 | - | 14.100 ± 0.011 | 12.213 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.186 ± 0.021 | - | 3.295 ± 0.052 | - | 2.847 ± 0.020 | 3.739 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.146 ± 0.009 | - | 0.142 ± 0.005 | - | 0.170 ± 0.003 | 0.202 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.008 ± 0.000 | - | 0.008 ± 0.004 | - | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.113 ± 0.003 | - | 0.109 ± 0.001 | - | 0.155 ± 0.010 | 0.213 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.024 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.021 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.030 ± 0.000 | - | 0.050 ± 0.008 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.026 ± 0.002 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.064 ± 0.002 | 0.065 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 26.248 ± 0.163 | - | 25.910 ± 0.101 | - | 22.788 ± 0.464 | 29.196 ± 0.169 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.114 ± 0.068 | - | 1.096 ± 0.010 | - | 1.274 ± 0.118 | 1.257 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.043 ± 0.001 | 0.054 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.073 ± 0.000 | - | 0.075 ± 0.000 | - | 0.115 ± 0.002 | 0.140 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.342 ± 0.006 | - | 0.345 ± 0.013 | - | 1.121 ± 0.009 | 1.493 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.068 ± 0.006 | - | 1.084 ± 0.014 | - | 4.284 ± 0.030 | 2.030 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 3.201 ± 0.013 | - | 3.226 ± 0.015 | - | 15.089 ± 0.036 | 6.510 ± 0.250 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.229 ± 0.017 | - | 3.231 ± 0.048 | - | 2.920 ± 0.122 | 5.182 ± 0.209 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.146 ± 0.002 | - | 0.163 ± 0.003 | - | 0.172 ± 0.019 | 0.187 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.105 ± 0.009 | - | 0.125 ± 0.002 | - | 0.158 ± 0.014 | 0.192 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.023 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.008 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.021 ± 0.002 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.035 ± 0.000 | - | 0.050 ± 0.003 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.002 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.020 ± 0.000 | - | 0.025 ± 0.001 | 0.035 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.038 ± 0.000 | - | 0.046 ± 0.003 | - | 0.064 ± 0.001 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 11.749 ± 0.061 | - | 11.754 ± 0.063 | - | 22.830 ± 2.795 | 85.942 ± 60.804 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.014 ± 0.002 | - | 0.019 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.453 ± 0.015 | - | 0.419 ± 0.013 | - | 1.276 ± 0.091 | 0.660 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.028 ± 0.000 | - | 0.033 ± 0.000 | - | 0.042 ± 0.000 | 0.054 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.077 ± 0.001 | - | 0.089 ± 0.002 | - | 0.115 ± 0.003 | 0.158 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.675 ± 0.005 | - | 0.694 ± 0.171 | - | 0.857 ± 0.084 | 0.975 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.432 ± 0.027 | - | 2.447 ± 0.034 | - | 3.541 ± 0.072 | 3.236 ± 0.190 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 7.841 ± 0.059 | - | 7.810 ± 0.036 | - | 10.456 ± 0.066 | 10.151 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.829 ± 0.052 | - | 1.888 ± 0.070 | - | 1.728 ± 0.060 | 2.017 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.107 ± 0.003 | - | 0.104 ± 0.003 | - | 0.108 ± 0.025 | 0.156 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.086 ± 0.002 | - | 0.085 ± 0.005 | - | 0.088 ± 0.006 | 0.143 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.009 ± 0.001 | - | 0.011 ± 0.000 | - | 0.019 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.026 ± 0.002 | - | 0.025 ± 0.003 | - | 0.038 ± 0.001 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.022 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.046 ± 0.000 | 0.056 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 14.705 ± 0.168 | - | 14.960 ± 0.125 | - | 13.548 ± 0.115 | 15.772 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.008 ± 0.002 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.817 ± 0.008 | - | 0.823 ± 0.010 | - | 0.784 ± 0.013 | 0.914 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.036 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.062 ± 0.002 | - | 0.062 ± 0.000 | - | 0.083 ± 0.001 | 0.145 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.675 ± 0.018 | - | 0.846 ± 0.165 | - | 0.832 ± 0.020 | 0.990 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.875 ± 0.014 | - | 0.881 ± 0.077 | - | 3.489 ± 0.032 | 1.585 ± 0.285 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.586 ± 0.031 | - | 2.590 ± 0.024 | - | 11.359 ± 0.079 | 5.213 ± 0.117 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.860 ± 0.044 | - | 1.887 ± 0.069 | - | 1.744 ± 0.112 | 2.950 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.005 ± 0.002 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.110 ± 0.007 | - | 0.115 ± 0.001 | - | 0.105 ± 0.030 | 0.163 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.002 | - | 0.012 ± 0.000 | 0.021 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.072 ± 0.001 | - | 0.088 ± 0.003 | - | 0.099 ± 0.009 | 0.124 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.004 | - | 0.036 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.002 | - | 0.013 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.002 | - | 0.016 ± 0.000 | - | 0.022 ± 0.006 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | 0.038 ± 0.000 | - | 0.046 ± 0.001 | 0.055 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 6.154 ± 0.045 | - | 6.131 ± 0.032 | - | 13.199 ± 0.196 | 25.015 ± 1.643 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.287 ± 0.017 | - | 0.289 ± 0.020 | - | 0.780 ± 0.066 | 0.478 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.022 ± 0.000 | - | 0.027 ± 0.002 | - | 0.035 ± 0.001 | 0.048 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.063 ± 0.001 | - | 0.073 ± 0.000 | - | 0.086 ± 0.008 | 0.122 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.415 ± 0.042 | - | unsupported | - | 0.271 ± 0.015 | 0.549 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.663 ± 0.003 | - | unsupported | - | 1.456 ± 0.010 | 1.861 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.724 ± 0.012 | - | unsupported | - | 3.969 ± 0.260 | 4.910 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.036 ± 0.014 | - | unsupported | - | 0.824 ± 0.007 | 0.940 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.047 ± 0.001 | - | unsupported | - | 0.044 ± 0.009 | 0.055 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.039 ± 0.001 | - | unsupported | - | 0.035 ± 0.001 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.024 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.013 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | unsupported | - | 0.027 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 8.223 ± 0.092 | - | unsupported | - | 6.512 ± 0.020 | 8.118 ± 0.236 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.369 ± 0.011 | - | unsupported | - | 0.284 ± 0.019 | 0.380 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.017 ± 0.004 | - | unsupported | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.057 ± 0.019 | - | unsupported | - | 0.037 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.387 ± 0.015 | - | unsupported | - | 0.371 ± 0.014 | 0.558 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.591 ± 0.015 | - | unsupported | - | 1.442 ± 0.009 | 1.016 ± 0.146 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.673 ± 0.075 | - | unsupported | - | 4.964 ± 0.168 | 2.560 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.077 ± 0.053 | - | unsupported | - | 0.882 ± 0.006 | 1.717 ± 0.092 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.053 ± 0.003 | - | unsupported | - | 0.043 ± 0.002 | 0.054 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.041 ± 0.003 | - | unsupported | - | 0.041 ± 0.003 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | - | 0.013 ± 0.002 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.024 ± 0.000 | - | unsupported | - | 0.023 ± 0.003 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | unsupported | - | 0.021 ± 0.002 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.786 ± 0.022 | - | unsupported | - | 6.908 ± 0.081 | 13.403 ± 1.436 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.134 ± 0.003 | - | unsupported | - | 0.286 ± 0.019 | 0.235 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.014 ± 0.001 | - | unsupported | - | 0.017 ± 0.000 | 0.021 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.047 ± 0.012 | - | unsupported | - | 0.037 ± 0.001 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.139 ± 0.043 | - | unsupported | - | 1.394 ± 0.031 | 2.982 ± 0.144 | 1.855 ± 0.730 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.084 ± 0.001 | - | unsupported | - | 0.042 ± 0.002 | 0.106 ± 0.014 | 0.099 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.142 ± 0.009 | - | unsupported | - | 0.052 ± 0.003 | 0.164 ± 0.021 | 0.140 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.351 ± 0.015 | - | unsupported | - | 0.388 ± 0.018 | 0.388 ± 0.023 | 0.676 ± 0.080 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.546 ± 0.009 | - | unsupported | - | 0.519 ± 0.028 | 1.362 ± 0.059 | 2.224 ± 0.052 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.118 ± 0.022 | - | unsupported | - | 0.040 ± 0.002 | 0.090 ± 0.018 | 0.080 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.185 ± 0.008 | - | unsupported | - | 0.059 ± 0.006 | 0.168 ± 0.005 | 0.141 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.197 ± 0.034 | - | unsupported | - | 0.149 ± 0.016 | 0.589 ± 0.069 | 0.570 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.501 ± 0.018 | - | unsupported | - | 0.503 ± 0.030 | 0.751 ± 0.005 | 0.295 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.038 ± 0.000 | - | unsupported | - | 0.029 ± 0.002 | 0.147 ± 0.008 | 0.047 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.048 ± 0.000 | - | unsupported | - | 0.036 ± 0.001 | 0.182 ± 0.005 | 0.072 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.171 ± 0.005 | - | unsupported | - | 0.241 ± 0.004 | 0.288 ± 0.012 | 0.124 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.243 ± 0.015 | - | unsupported | - | 0.553 ± 0.041 | 1.072 ± 0.046 | 0.272 ± 0.017 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.049 ± 0.001 | - | unsupported | - | 0.040 ± 0.003 | 0.144 ± 0.014 | 0.047 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.061 ± 0.002 | - | unsupported | - | 0.055 ± 0.001 | 0.170 ± 0.013 | 0.072 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.099 ± 0.002 | - | unsupported | - | 0.280 ± 0.008 | 0.304 ± 0.017 | 0.128 ± 0.006 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.263 ± 0.037 | - | 0.259 ± 0.030 | - | 0.255 ± 0.036 | 0.362 ± 0.031 | 0.165 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | - | 0.052 ± 0.009 | 0.060 ± 0.001 | 0.040 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.034 ± 0.000 | - | 0.035 ± 0.000 | - | 0.088 ± 0.024 | 0.070 ± 0.002 | 0.057 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.098 ± 0.003 | - | 0.101 ± 0.002 | - | 0.127 ± 0.010 | 0.122 ± 0.013 | 0.090 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.105 ± 0.019 | - | 0.106 ± 0.016 | - | 0.284 ± 0.011 | 0.423 ± 0.046 | 0.166 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | - | 0.068 ± 0.005 | 0.062 ± 0.001 | 0.040 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.034 ± 0.002 | - | 0.048 ± 0.002 | - | 0.101 ± 0.003 | 0.072 ± 0.009 | 0.057 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.051 ± 0.002 | - | 0.052 ± 0.000 | - | 0.154 ± 0.007 | 0.187 ± 0.053 | 0.091 ± 0.007 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 24.122 ± 0.902 | - | 25.843 ± 1.053 | - | 49.080 ± 1.425 | 68.921 ± 1.008 | 41.260 ± 20.515 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 15.129 ± 0.337 | - | 15.220 ± 0.231 | - | 17.705 ± 0.238 | 55.969 ± 8.728 | 42.794 ± 9.048 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 16.321 ± 0.374 | - | 13.421 ± 0.145 | - | 13.510 ± 0.056 | 18.205 ± 0.137 | 18.354 ± 0.513 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 12.355 ± 0.915 | - | 8.553 ± 0.257 | - | 6.999 ± 1.788 | 13.109 ± 0.606 | 11.222 ± 1.072 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 7.283 ± 1.222 | - | 6.344 ± 0.419 | - | 6.000 ± 0.047 | 6.832 ± 0.066 | 6.627 ± 0.118 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 8.643 ± 0.206 | - | 8.641 ± 0.141 | - | 7.206 ± 0.050 | 9.774 ± 0.865 | 9.331 ± 0.645 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 7.788 ± 0.019 | - | 7.773 ± 0.044 | - | 7.335 ± 0.096 | 7.686 ± 0.030 | 7.396 ± 0.068 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 10.124 ± 0.124 | - | 10.207 ± 0.180 | - | 8.027 ± 0.031 | 10.977 ± 0.056 | 10.586 ± 0.046 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 10.845 ± 0.051 | - | 10.580 ± 0.046 | - | 11.308 ± 0.073 | 26.824 ± 0.231 | 10.918 ± 0.335 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 10.212 ± 0.224 | - | 10.301 ± 0.191 | - | 10.898 ± 1.523 | 23.097 ± 2.015 | 10.047 ± 0.344 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.223 ± 0.012 | 0.227 ± 0.013 | unsupported | - | 0.301 ± 0.006 | 0.649 ± 0.026 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 4.185 ± 0.101 | 4.231 ± 0.308 | unsupported | - | 5.518 ± 0.143 | 8.191 ± 0.454 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.254 ± 0.009 | 0.271 ± 0.084 | unsupported | - | 0.207 ± 0.006 | 1.824 ± 0.195 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 3.379 ± 0.085 | 3.369 ± 0.104 | unsupported | - | 3.123 ± 0.064 | 10.792 ± 0.571 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 22.330 ± 0.585 | - | 21.962 ± 0.260 | - | 18.741 ± 0.161 | 37.274 ± 0.716 | 24.956 ± 0.728 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 15.935 ± 0.384 | - | 14.620 ± 0.742 | - | 10.190 ± 0.094 | 22.998 ± 2.121 | 15.016 ± 0.634 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 11.245 ± 0.108 | 11.011 ± 0.058 | - | 5.230 ± 0.044 | 43.399 ± 0.591 | 5.681 ± 0.134 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 7.223 ± 0.155 | 6.958 ± 0.108 | - | 3.439 ± 0.050 | 47.844 ± 1.403 | 4.948 ± 0.502 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 16.317 ± 1.498 | - | 16.722 ± 0.321 | - | 24.102 ± 0.364 | 31.331 ± 0.407 | 34.828 ± 18.450 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 13.743 ± 0.209 | - | 13.448 ± 0.101 | - | 12.070 ± 0.342 | 27.551 ± 1.384 | 27.128 ± 8.980 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.146 ± 0.015 | - | 1.157 ± 0.008 | - | 1.209 ± 0.072 | 6.164 ± 0.536 | 1.587 ± 0.055 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.604 ± 0.533 | - | 0.612 ± 0.028 | - | 1.175 ± 0.025 | 6.584 ± 3.920 | 1.689 ± 0.058 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 11.697 ± 0.213 | - | 11.904 ± 0.106 | - | 18.931 ± 0.013 | 14.170 ± 0.132 | 16.167 ± 0.201 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 12.823 ± 1.279 | - | 12.117 ± 2.435 | - | 48.016 ± 1.089 | 18.523 ± 0.510 | 17.865 ± 0.190 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 11.586 ± 0.047 | - | 11.839 ± 0.125 | - | 19.119 ± 0.149 | 14.003 ± 0.036 | 16.087 ± 0.320 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 12.095 ± 0.059 | - | 12.058 ± 0.056 | - | 47.994 ± 0.231 | 18.165 ± 0.463 | 18.016 ± 1.865 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.829 ± 0.067 | 0.849 ± 0.022 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 18.298 ± 0.457 | 18.067 ± 0.652 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.962 ± 0.017 | 0.956 ± 0.019 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 11.199 ± 0.850 | 11.222 ± 0.255 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.815 ± 0.059 | 0.850 ± 0.021 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 17.645 ± 0.211 | 17.895 ± 0.065 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.946 ± 0.007 | 0.950 ± 0.021 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 11.734 ± 3.774 | 11.385 ± 0.428 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 16.312 ± 0.360 | - | 13.409 ± 0.108 | - | 13.523 ± 0.096 | 19.144 ± 0.368 | 19.548 ± 1.225 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 14.063 ± 0.258 | - | 8.545 ± 0.056 | - | 8.540 ± 1.852 | 13.173 ± 1.367 | 10.927 ± 8.295 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 39.208 ± 1.462 | 38.340 ± 1.474 | - | 80.954 ± 0.677 | 46.538 ± 0.154 | 51.164 ± 2.574 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 28.255 ± 1.457 | 26.983 ± 0.663 | - | 174.326 ± 2.094 | 52.469 ± 0.914 | 54.960 ± 6.604 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 22.960 ± 0.101 | - | 23.933 ± 0.453 | - | 17.536 ± 0.292 | 165.510 ± 9.391 | 22.325 ± 0.679 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 14.154 ± 0.770 | - | 14.668 ± 0.340 | - | 9.693 ± 0.756 | 145.698 ± 18.230 | 15.403 ± 0.428 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.073 ± 0.001 | 0.074 ± 0.001 | 0.074 ± 0.000 | 1 | 0.076 ± 0.021 | 0.026 ± 0.015 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 1.203 ± 0.035 | 1.199 ± 0.006 | 1.225 ± 0.014 | 1 | 0.575 ± 0.020 | 1.275 ± 0.427 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.042 ± 0.002 | 0.042 ± 0.002 | 0.043 ± 0.002 | 1 | 0.047 ± 0.004 | 0.105 ± 0.021 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.552 ± 0.118 | 0.557 ± 0.005 | 0.567 ± 0.005 | 1 | 0.565 ± 0.014 | 0.625 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.035 ± 0.002 | 0.036 ± 0.001 | 0.119 ± 0.004 | 8 | 0.095 ± 0.027 | 0.201 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 0.670 ± 0.022 | 0.626 ± 0.010 | 2.598 ± 0.122 | 8 | 1.273 ± 0.048 | 2.182 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.023 ± 0.001 | 0.023 ± 0.001 | 0.102 ± 0.016 | 8 | 0.059 ± 0.015 | 0.145 ± 0.019 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.326 ± 0.014 | 0.368 ± 0.039 | 1.373 ± 0.451 | 8 | 0.536 ± 0.022 | 0.934 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.114 ± 0.001 | 0.121 ± 0.001 | 0.170 ± 0.003 | 6 | 0.152 ± 0.002 | 0.149 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 2.082 ± 0.060 | 1.859 ± 0.005 | 2.990 ± 0.074 | 6 | 2.696 ± 0.048 | 1.781 ± 0.165 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.056 ± 0.001 | 0.056 ± 0.001 | 0.102 ± 0.006 | 6 | 0.076 ± 0.001 | 0.126 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.837 ± 0.010 | 0.848 ± 0.173 | 1.445 ± 0.059 | 6 | 1.078 ± 0.013 | 0.933 ± 0.170 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.136 ± 0.008 | 0.137 ± 0.007 | 0.136 ± 0.002 | 11 | 0.113 ± 0.001 | 0.163 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.107 ± 0.106 | 1.065 ± 0.137 | 1.236 ± 0.149 | 11 | 0.747 ± 0.012 | 2.163 ± 0.122 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.085 ± 0.005 | 0.086 ± 0.008 | 0.087 ± 0.006 | 11 | 0.056 ± 0.001 | 0.152 ± 0.048 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.721 ± 0.059 | 0.755 ± 0.092 | 0.676 ± 0.080 | 11 | 0.286 ± 0.005 | 1.413 ± 0.051 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.054 ± 0.020 | 0.054 ± 0.011 | 0.053 ± 0.004 | 11 | 0.151 ± 0.001 | 0.151 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.061 ± 0.183 | 1.171 ± 0.114 | 1.171 ± 0.068 | 11 | 1.607 ± 0.017 | 2.027 ± 0.139 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.098 ± 0.007 | 0.097 ± 0.030 | 0.094 ± 0.007 | 11 | 0.105 ± 0.002 | 0.146 ± 0.011 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.619 ± 0.061 | 0.678 ± 0.073 | 0.652 ± 0.063 | 11 | 1.340 ± 0.033 | 1.260 ± 0.321 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.197 ± 0.005 | 0.201 ± 0.005 | 0.193 ± 0.002 | 10 | 0.074 ± 0.001 | 0.227 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.557 ± 0.058 | 1.727 ± 0.109 | 1.689 ± 0.148 | 10 | 0.751 ± 0.012 | 3.273 ± 0.084 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.119 ± 0.007 | 0.120 ± 0.005 | 0.120 ± 0.009 | 10 | 0.048 ± 0.002 | 0.227 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.001 ± 0.016 | 1.083 ± 0.112 | 1.025 ± 0.022 | 10 | 0.371 ± 0.019 | 2.024 ± 0.084 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.071 ± 0.022 | 0.078 ± 0.005 | 0.067 ± 0.001 | 10 | 0.077 ± 0.002 | 0.172 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.316 ± 0.291 | 1.499 ± 0.162 | 1.354 ± 0.156 | 10 | 1.536 ± 0.018 | 2.399 ± 0.486 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.121 ± 0.008 | 0.120 ± 0.003 | 0.114 ± 0.002 | 10 | 0.098 ± 0.004 | 0.174 ± 0.034 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.796 ± 0.059 | 0.867 ± 0.076 | 0.916 ± 0.213 | 10 | 0.626 ± 0.012 | 1.547 ± 0.232 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.232 ± 0.006 | 0.230 ± 0.005 | 0.224 ± 0.008 | 11 | unsupported | 0.246 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.195 ± 0.334 | 2.275 ± 0.304 | 2.210 ± 0.420 | 11 | unsupported | 4.517 ± 0.438 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.130 ± 0.005 | 0.134 ± 0.005 | 0.134 ± 0.006 | 11 | unsupported | 0.267 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.372 ± 0.076 | 1.374 ± 0.189 | 1.390 ± 0.056 | 11 | unsupported | 3.004 ± 0.266 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.097 ± 0.018 | 0.095 ± 0.023 | 0.090 ± 0.006 | 11 | unsupported | 0.183 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.883 ± 0.238 | 2.202 ± 1.235 | 1.836 ± 0.436 | 11 | unsupported | 3.248 ± 0.216 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.141 ± 0.004 | 0.153 ± 0.054 | 0.142 ± 0.006 | 11 | unsupported | 0.192 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.100 ± 0.105 | 1.190 ± 0.147 | 1.038 ± 0.022 | 11 | unsupported | 2.036 ± 0.166 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | 3 | 0.010 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.153 ± 0.004 | 0.156 ± 0.003 | 0.156 ± 0.007 | 3 | 0.155 ± 0.007 | 0.260 ± 0.108 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.002 | 0.014 ± 0.004 | 0.016 ± 0.003 | 3 | 0.011 ± 0.001 | 0.033 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.069 ± 0.010 | 0.066 ± 0.006 | 0.068 ± 0.005 | 3 | 0.055 ± 0.005 | 0.227 ± 0.012 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.010 ± 0.001 | 0.011 ± 0.001 | 0.011 ± 0.000 | 3 | 0.007 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.163 ± 0.004 | 0.167 ± 0.007 | 0.168 ± 0.002 | 3 | 0.266 ± 0.016 | 0.204 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.001 | 0.014 ± 0.002 | 0.015 ± 0.002 | 3 | 0.010 ± 0.000 | 0.038 ± 0.011 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.107 ± 0.011 | 0.092 ± 0.015 | 0.088 ± 0.004 | 3 | 0.113 ± 0.004 | 0.185 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.069 ± 0.006 | 0.071 ± 0.008 | 0.070 ± 0.001 | 7 | 0.064 ± 0.001 | 0.155 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.573 ± 0.221 | 0.618 ± 0.216 | 0.590 ± 0.186 | 7 | 0.783 ± 0.005 | 2.438 ± 0.246 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.045 ± 0.009 | 0.046 ± 0.006 | 0.047 ± 0.006 | 7 | 0.072 ± 0.001 | 0.141 ± 0.033 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.371 ± 0.082 | 0.340 ± 0.083 | 0.508 ± 0.324 | 7 | 0.417 ± 0.012 | 1.276 ± 0.121 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.039 ± 0.014 | 0.035 ± 0.009 | 0.032 ± 0.001 | 7 | 0.102 ± 0.001 | 0.133 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.591 ± 0.201 | 0.708 ± 0.188 | 0.627 ± 0.173 | 7 | 1.907 ± 0.049 | 2.295 ± 0.057 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.053 ± 0.005 | 0.051 ± 0.006 | 0.053 ± 0.008 | 7 | 0.151 ± 0.003 | 0.124 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.336 ± 0.097 | 0.359 ± 0.089 | 0.332 ± 0.070 | 7 | 1.807 ± 0.131 | 1.290 ± 0.158 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.027 ± 0.005 | 0.028 ± 0.001 | 0.097 ± 0.006 | 9 | 0.060 ± 0.001 | 0.145 ± 0.001 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.446 ± 0.082 | 0.479 ± 0.051 | 3.066 ± 0.121 | 9 | 1.098 ± 0.183 | 1.628 ± 0.159 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.018 ± 0.001 | 0.019 ± 0.001 | 0.117 ± 0.004 | 9 | 0.057 ± 0.002 | 0.119 ± 0.011 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.227 ± 0.018 | 0.228 ± 0.020 | 1.696 ± 0.173 | 9 | 0.493 ± 0.006 | 0.904 ± 0.154 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.028 ± 0.005 | 0.028 ± 0.002 | 0.108 ± 0.006 | 10 | 0.062 ± 0.001 | 0.148 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.477 ± 0.064 | 0.515 ± 0.043 | 3.773 ± 0.206 | 10 | 1.162 ± 0.124 | 1.609 ± 0.038 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.019 ± 0.001 | 0.019 ± 0.000 | 0.126 ± 0.007 | 10 | 0.059 ± 0.001 | 0.132 ± 0.013 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.229 ± 0.016 | 0.236 ± 0.009 | 1.944 ± 0.021 | 10 | 0.508 ± 0.006 | 0.936 ± 0.018 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.044 ± 0.009 | 0.044 ± 0.007 | 0.208 ± 0.003 | 9 | 0.082 ± 0.004 | 0.230 ± 0.008 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.711 ± 0.114 | 0.670 ± 0.142 | 1.764 ± 0.054 | 9 | 0.872 ± 0.010 | 3.677 ± 0.047 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.034 ± 0.002 | 0.045 ± 0.001 | 0.119 ± 0.004 | 9 | 0.046 ± 0.001 | 0.247 ± 0.029 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.382 ± 0.099 | 0.314 ± 0.064 | 1.127 ± 0.018 | 9 | 0.347 ± 0.016 | 2.075 ± 0.154 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.071 ± 0.010 | 0.077 ± 0.005 | 0.075 ± 0.002 | 9 | 0.097 ± 0.006 | 0.162 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.315 ± 0.029 | 1.311 ± 0.032 | 1.362 ± 0.074 | 9 | 1.934 ± 0.042 | 2.684 ± 0.410 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.113 ± 0.002 | 0.109 ± 0.006 | 0.111 ± 0.002 | 9 | 0.097 ± 0.004 | 0.155 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.800 ± 0.074 | 0.812 ± 0.028 | 0.821 ± 0.049 | 9 | 0.771 ± 0.017 | 1.424 ± 0.179 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.082 ± 0.001 | 0.087 ± 0.001 | 0.121 ± 0.003 | 7 | 0.135 ± 0.001 | 0.253 ± 0.013 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 1.483 ± 0.467 | 1.374 ± 0.015 | 3.381 ± 0.150 | 7 | 2.453 ± 0.034 | 3.124 ± 0.027 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.044 ± 0.001 | 0.044 ± 0.001 | 0.119 ± 0.004 | 7 | 0.101 ± 0.003 | 0.175 ± 0.017 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.620 ± 0.004 | 0.631 ± 0.029 | 1.788 ± 0.087 | 7 | 0.948 ± 0.078 | 1.675 ± 0.048 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.661 ± 0.005 | 0.691 ± 0.003 | 0.681 ± 0.007 | 43 | 0.280 ± 0.001 | 0.171 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 10.923 ± 0.646 | 11.501 ± 0.549 | 11.065 ± 0.564 | 49 | 5.973 ± 0.227 | 1.620 ± 0.083 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.453 ± 0.011 | 0.479 ± 0.026 | 0.458 ± 0.004 | 43 | 0.169 ± 0.005 | 0.134 ± 0.012 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 5.923 ± 0.055 | 6.036 ± 0.204 | 6.411 ± 0.545 | 49 | 2.713 ± 0.051 | 0.911 ± 0.065 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.652 ± 0.042 | 0.700 ± 0.062 | 0.707 ± 0.053 | 43 | 0.332 ± 0.002 | 0.167 ± 0.008 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 11.760 ± 0.559 | 11.109 ± 0.464 | 11.403 ± 0.521 | 49 | 5.204 ± 0.062 | 1.784 ± 0.055 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.485 ± 0.007 | 0.500 ± 0.003 | 0.497 ± 0.021 | 43 | 0.240 ± 0.009 | 0.156 ± 0.013 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 5.995 ± 0.088 | 6.155 ± 0.117 | 6.188 ± 0.051 | 49 | 3.000 ± 0.029 | 1.081 ± 0.054 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 51.419 ± 0.315 | - | unsupported | - | 51.177 ± 0.331 | - | 49.625 ± 0.451 | 51.422 ± 1.178 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 25.453 ± 0.813 | - | unsupported | - | 26.058 ± 2.352 | - | 49.217 ± 0.336 | 27.200 ± 3.579 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 43.874 ± 0.293 | - | unsupported | - | 39.844 ± 1.033 | - | 36.442 ± 0.240 | 42.145 ± 19.378 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 18.346 ± 0.144 | - | unsupported | - | 17.731 ± 0.160 | - | 36.839 ± 0.581 | 18.077 ± 1.225 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 20.727 ± 0.173 | - | unsupported | - | 38.499 ± 0.353 | - | 22.105 ± 0.223 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 18.054 ± 0.161 | - | unsupported | - | 18.495 ± 2.833 | - | 21.151 ± 0.315 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 50.271 ± 1.673 | - | unsupported | - | 49.372 ± 0.632 | - | 47.611 ± 3.704 | 51.940 ± 2.000 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 25.230 ± 0.300 | - | unsupported | - | 24.141 ± 0.454 | - | 49.645 ± 0.343 | 26.466 ± 0.351 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 28.593 ± 0.129 | - | unsupported | - | 25.920 ± 0.173 | - | 29.444 ± 0.126 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 15.946 ± 0.106 | - | unsupported | - | 12.731 ± 0.087 | - | 15.137 ± 0.179 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 28.915 ± 0.174 | - | unsupported | - | 26.095 ± 0.136 | - | 29.109 ± 0.126 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 15.987 ± 0.108 | - | unsupported | - | 12.780 ± 0.030 | - | 14.765 ± 0.214 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 51.425 ± 0.210 | - | unsupported | - | 49.362 ± 1.052 | - | 49.590 ± 0.434 | 51.222 ± 1.335 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 24.734 ± 0.721 | - | unsupported | - | 24.449 ± 0.299 | - | 49.739 ± 0.473 | 26.242 ± 0.279 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 40.556 ± 2.238 | - | unsupported | - | 39.354 ± 1.564 | - | 38.750 ± 0.471 | 38.445 ± 0.883 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 18.281 ± 0.191 | - | unsupported | - | 17.239 ± 0.293 | - | 39.956 ± 0.325 | 17.588 ± 0.332 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.392 ± 0.012 | unsupported | unsupported | - | 0.457 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 6.527 ± 0.023 | unsupported | unsupported | - | 7.256 ± 0.015 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.468 ± 0.007 | unsupported | unsupported | - | 0.421 ± 0.002 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 4.718 ± 0.083 | unsupported | unsupported | - | 3.967 ± 0.030 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 51.751 ± 0.745 | - | unsupported | - | 51.234 ± 0.148 | - | 49.839 ± 0.864 | 51.293 ± 1.067 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 25.353 ± 0.507 | - | unsupported | - | 25.417 ± 2.321 | - | 49.597 ± 0.200 | 25.642 ± 0.699 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 91.609 ± 3.466 | - | 0.001 ± 0.000 | - | 89.231 ± 3.533 | 90.783 ± 0.892 | 99.907 ± 10.067 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 39.489 ± 0.269 | - | 0.001 ± 0.000 | - | 31.194 ± 0.546 | 50.332 ± 1.074 | 102.917 ± 14.415 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 62.252 ± 3.392 | - | 62.952 ± 0.956 | - | 64.092 ± 1.463 | 65.648 ± 1.674 | 66.285 ± 2.525 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 23.949 ± 0.193 | - | 24.163 ± 0.500 | - | 24.826 ± 1.649 | 34.880 ± 0.286 | 67.879 ± 12.575 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 182.590 ± 3.654 | - | 182.311 ± 8.697 | - | 180.896 ± 2.630 | 184.721 ± 2.566 | 196.447 ± 1.896 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 64.098 ± 1.252 | - | 64.398 ± 0.581 | - | 63.303 ± 1.570 | 100.266 ± 1.276 | 197.297 ± 2.969 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 50.754 ± 0.549 | - | 50.918 ± 0.414 | - | 63.618 ± 0.765 | 55.516 ± 0.647 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 18.909 ± 0.464 | - | 18.682 ± 0.343 | - | 24.034 ± 0.974 | 31.177 ± 0.720 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 163.555 ± 3.812 | - | 0.001 ± 0.000 | - | 102.782 ± 1.718 | 113.487 ± 1.271 | 170.823 ± 1.492 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 37.985 ± 0.626 | - | 0.001 ± 0.000 | - | 37.212 ± 1.610 | 44.136 ± 6.148 | 170.085 ± 0.636 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 132.877 ± 10.421 | - | 0.001 ± 0.000 | - | 70.212 ± 0.800 | 84.736 ± 1.507 | 223.639 ± 12.033 | 86.826 ± 2.648 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 40.481 ± 6.230 | - | 0.001 ± 0.000 | - | 69.264 ± 7.131 | 45.542 ± 1.442 | 213.609 ± 1.435 | 39.111 ± 0.471 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 49.064 ± 0.719 | - | 49.132 ± 0.430 | - | 57.609 ± 0.443 | 53.468 ± 0.790 | 73.767 ± 1.508 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.297 ± 0.150 | - | 20.262 ± 0.311 | - | 21.537 ± 0.502 | 28.871 ± 0.405 | 72.778 ± 0.954 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 49.516 ± 0.229 | - | 49.613 ± 0.423 | - | 53.682 ± 0.527 | 52.203 ± 1.220 | 74.203 ± 1.298 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 20.408 ± 0.433 | - | 20.786 ± 0.194 | - | 18.957 ± 0.098 | 29.221 ± 0.294 | 74.196 ± 0.811 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Trace launch counts

Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.

| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 8 | 5 | 5 | 1 (4) | 0 | 1 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 6 | 6 | 6 | 1 (8) | 1 | 0 |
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
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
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
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.484985 | 467811.56 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.135486 | 258467.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.592167 | 287010.44 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.098412 | 381150.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 3.949899 | 246868.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 3.776169 | 236010.56 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.858740 | 428671.25 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 3.368651 | 210540.69 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.668742 | 229296.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.716125 | 357257.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 3.642435 | 227652.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 3.999711 | 249981.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.474294 | 1154643.38 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.477617 | 1154851.06 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.602363 | 600147.69 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.681920 | 605120.00 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.824009 | 1176500.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.815311 | 1175956.94 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 12.122795 | 757674.69 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 12.138893 | 758680.81 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 10.381395 | 648837.19 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 4.808103 | 300506.44 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 3.566644 | 222915.25 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 3.630176 | 226886.00 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 131.057068 | 8191066.75 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 88.291988 | 5518249.25 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 66.955269 | 4184704.31 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 67.702074 | 4231379.62 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 29.176828 | 1823551.75 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.308221 | 206763.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.060532 | 253783.25 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 4.340534 | 271283.38 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 172.676092 | 10792255.75 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 49.963586 | 3122724.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 54.061384 | 3378836.50 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 53.899783 | 3368736.44 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 13.269589 | 829349.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 13.578574 | 848660.88 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 292.765290 | 18297830.62 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 289.078292 | 18067393.25 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 15.394089 | 962130.56 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.302894 | 956430.88 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 179.181578 | 11198848.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 179.544625 | 11221539.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 13.039010 | 814938.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 13.604560 | 850285.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 282.323759 | 17645234.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 286.316047 | 17894752.94 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 15.140001 | 946250.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.203087 | 950192.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 187.737196 | 11733574.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 182.166738 | 11385421.12 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.645687 | 25713.86 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.895354 | 76489.91 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.672550 | 73008.59 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.720484 | 73757.56 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.755456 | 74304.00 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.203668 | 1275458.50 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.602812 | 575351.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.627174 | 1203396.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.592081 | 1199010.12 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.801451 | 1225181.38 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.703373 | 104740.20 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.989386 | 46709.16 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.681404 | 41896.94 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.706058 | 42282.16 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.751273 | 42988.64 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.002607 | 625325.88 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.522572 | 565321.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.419901 | 552487.62 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.458219 | 557277.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.533752 | 566719.00 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.882139 | 201283.42 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.054448 | 94600.75 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.231072 | 34860.50 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.285528 | 35711.38 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.616206 | 119003.22 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.456349 | 2182043.62 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.182235 | 1272779.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.357897 | 669737.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.011801 | 626475.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 20.780736 | 2597592.00 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.275996 | 144937.44 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.762296 | 58785.88 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.472817 | 23012.77 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.499053 | 23422.70 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.556371 | 102443.30 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.474478 | 934309.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.289836 | 536229.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.611425 | 326428.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.943788 | 367973.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 10.984559 | 1373069.88 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.552715 | 149261.17 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.757220 | 152456.56 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.287481 | 113866.89 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.728054 | 120750.84 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 10.861332 | 169708.31 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.251708 | 1781463.50 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 21.564478 | 2695559.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 16.655436 | 2081929.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.874321 | 1859290.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 23.916247 | 2989530.88 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.035057 | 125547.77 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.873439 | 76147.48 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.568361 | 55755.64 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.591331 | 56114.55 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.514607 | 101790.73 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.460855 | 932606.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.621617 | 1077702.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.696599 | 837074.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.780238 | 847529.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.563029 | 1445378.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.413328 | 162708.25 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.238949 | 113108.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.725135 | 136330.23 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.743525 | 136617.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.677204 | 135581.31 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.304040 | 2163005.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.979971 | 747496.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.853292 | 1106661.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.516747 | 1064593.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.885011 | 1235626.38 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.743781 | 152246.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.557149 | 55580.45 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.468665 | 85447.89 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.531535 | 86430.23 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.561041 | 86891.27 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.305826 | 1413228.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.290528 | 286316.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.768128 | 721016.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.041520 | 755190.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.411274 | 676409.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.684002 | 151312.53 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.683786 | 151309.16 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.442693 | 53792.08 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.444343 | 53817.86 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.413054 | 53328.97 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.213152 | 2026644.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.857183 | 1607147.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.484919 | 1060614.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.369991 | 1171248.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.371653 | 1171456.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.357744 | 146214.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.688643 | 104510.05 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.282926 | 98170.72 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.191389 | 96740.45 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.008360 | 93880.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.079866 | 1259983.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.723684 | 1340460.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.950321 | 618790.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.422187 | 677773.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.218758 | 652344.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.548711 | 227323.61 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.743633 | 74119.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.637866 | 197466.66 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.851049 | 200797.64 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.358073 | 193094.89 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.185879 | 3273234.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.008225 | 751028.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 12.453978 | 1556747.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.819295 | 1727411.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.514578 | 1689322.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.522762 | 226918.16 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.047921 | 47623.77 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.595876 | 118685.56 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.659888 | 119685.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.684354 | 120068.03 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.188718 | 2023589.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.968114 | 371014.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.005656 | 1000707.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.664586 | 1083073.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.202067 | 1025258.38 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.004017 | 171937.77 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.920835 | 76888.05 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.536023 | 70875.36 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.990748 | 77980.44 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.265722 | 66651.91 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.193637 | 2399204.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.289834 | 1536229.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.531383 | 1316422.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.991201 | 1498900.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.831641 | 1353955.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.160512 | 174383.00 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.295815 | 98372.11 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.734972 | 120858.94 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.651380 | 119552.81 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.283789 | 113809.20 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.376467 | 1547058.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.004077 | 625509.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.365088 | 795636.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.936906 | 867113.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.326429 | 915803.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.772247 | 246441.36 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 14.867667 | 232307.30 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 14.722859 | 230044.67 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 14.343951 | 224124.23 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 36.136684 | 4517085.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.559242 | 2194905.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 18.199826 | 2274978.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.678664 | 2209833.00 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.081405 | 266896.95 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.289686 | 129526.34 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.555809 | 133684.52 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.561277 | 133769.95 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 24.034257 | 3004282.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.974341 | 1371792.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 10.992693 | 1374086.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 11.119924 | 1389990.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.680087 | 182501.36 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.186447 | 96663.23 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.069650 | 94838.28 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.740259 | 89691.55 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.986559 | 3248319.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.063183 | 1882897.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.615226 | 2201903.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.687980 | 1835997.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.293501 | 192085.95 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.019255 | 140925.86 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.779509 | 152804.83 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.073239 | 141769.36 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.285020 | 2035627.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.802037 | 1100254.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.516029 | 1189503.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.302730 | 1037841.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.808621 | 43884.70 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.625821 | 9778.45 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.727041 | 11360.02 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.755713 | 11808.02 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.779344 | 12177.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.076176 | 259522.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.238432 | 154804.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.222848 | 152856.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.249192 | 156149.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.248027 | 156003.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.116869 | 33076.08 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.673048 | 10516.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.888149 | 13877.33 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.926351 | 14474.23 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.008457 | 15757.14 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.816311 | 227038.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.439355 | 54919.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.552331 | 69041.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.526746 | 65843.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.541705 | 67713.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.182894 | 49732.72 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.442277 | 6910.58 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.643352 | 10052.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.717412 | 11209.56 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.711671 | 11119.86 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.630791 | 203848.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.124308 | 265538.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.303550 | 162943.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.332669 | 166583.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 1.340687 | 167585.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.416951 | 37764.86 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.622015 | 9718.98 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.886504 | 13851.62 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.925012 | 14453.31 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.945675 | 14776.17 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.477087 | 184635.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.907120 | 113390.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.856849 | 107106.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.734191 | 91773.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.703339 | 87917.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.915783 | 154934.11 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.095133 | 63986.45 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.437696 | 69339.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.561429 | 71272.33 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.493916 | 70217.44 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.505828 | 2438228.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.261659 | 782707.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.587358 | 573419.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.946045 | 618255.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.718462 | 589807.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.025597 | 141024.95 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.619105 | 72173.52 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.885187 | 45081.05 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.934090 | 45845.16 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.034083 | 47407.55 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.211197 | 1276399.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.332805 | 416600.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.967721 | 370965.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.721272 | 340159.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.066419 | 508302.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.504864 | 132888.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.551427 | 102366.05 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.492279 | 38941.86 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.226360 | 34786.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.060534 | 32195.84 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.361787 | 2295223.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.252859 | 1906607.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.727359 | 590919.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.660631 | 707578.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.014940 | 626867.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.908999 | 123578.11 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.690991 | 151421.73 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.382481 | 52851.27 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.268344 | 51067.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.371515 | 52679.92 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.319904 | 1289988.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 14.453733 | 1806716.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.688583 | 336072.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.869141 | 358642.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.653811 | 331726.38 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.305170 | 145393.28 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.869993 | 60468.64 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.705755 | 26652.42 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.762348 | 27536.69 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.220126 | 97189.47 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.020357 | 1627544.62 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.784665 | 1098083.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.565439 | 445679.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.830083 | 478760.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.531184 | 3066398.00 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.616481 | 119007.52 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.655050 | 57110.16 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.160134 | 18127.09 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.218114 | 19033.03 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.500629 | 117197.33 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.232251 | 904031.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.945694 | 493211.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.817199 | 227149.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.825374 | 228171.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 13.566999 | 1695874.88 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.460569 | 147821.39 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.961041 | 61891.27 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.806610 | 28228.28 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.793677 | 28026.20 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.881700 | 107526.56 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.875336 | 1609417.00 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.293218 | 1161652.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.815808 | 476976.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.120618 | 515077.25 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 30.181959 | 3772744.88 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.466577 | 132290.27 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.744280 | 58504.38 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.240281 | 19379.39 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.234929 | 19295.77 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.054532 | 125852.06 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.489563 | 936195.38 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.063513 | 507939.13 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.832922 | 229115.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.889347 | 236168.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 15.550447 | 1943805.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.691649 | 229557.02 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.263290 | 82238.91 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.832878 | 44263.72 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.819345 | 44052.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 13.339005 | 208421.95 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 29.419697 | 3677462.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.978154 | 872269.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.688201 | 711025.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.362457 | 670307.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 14.108759 | 1763594.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.839839 | 247497.48 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.954171 | 46158.92 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.161388 | 33771.69 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.867066 | 44797.91 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.607738 | 118870.91 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.598855 | 2074856.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.779239 | 347404.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.056226 | 382028.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.515012 | 314376.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.015211 | 1126901.38 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.393451 | 162397.67 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.236871 | 97451.11 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.523344 | 70677.25 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.910640 | 76728.75 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.793731 | 74902.05 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.473183 | 2684147.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.468249 | 1933531.12 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.519081 | 1314885.12 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.488666 | 1311083.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.893791 | 1361723.88 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.932779 | 155199.67 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.208332 | 97005.19 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.203857 | 112560.27 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.006929 | 109483.27 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.086308 | 110723.56 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.395873 | 1424484.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.169047 | 771130.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.397801 | 799725.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.498644 | 812330.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.570529 | 821316.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.177267 | 252769.80 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.632782 | 134887.22 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.278782 | 82480.97 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.563082 | 86923.16 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.733314 | 120833.03 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.990712 | 3123839.00 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.624995 | 2453124.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.862047 | 1482755.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.992021 | 1374002.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 27.050531 | 3381316.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.227009 | 175422.02 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.474759 | 101168.11 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.845357 | 44458.70 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.798547 | 43727.30 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.618647 | 119041.36 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.403604 | 1675450.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.584985 | 948123.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.962604 | 620325.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.044680 | 630585.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 14.307237 | 1788404.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.913615 | 170525.23 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.934450 | 280225.78 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 42.290849 | 660794.52 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 44.253253 | 691457.08 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 43.562245 | 680660.08 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.957911 | 1619738.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 47.783760 | 5972970.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 87.381003 | 10922625.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 92.011329 | 11501416.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 88.520592 | 11065074.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.564461 | 133819.70 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.827545 | 169180.39 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.992552 | 453008.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 30.630671 | 478604.23 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 29.326809 | 458231.39 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.291940 | 911492.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 21.704622 | 2713077.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 47.383809 | 5922976.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 48.286624 | 6035828.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 51.284560 | 6410570.00 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.705695 | 167276.48 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 21.268409 | 332318.89 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 41.698969 | 651546.39 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 44.770272 | 699535.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 45.262621 | 707228.45 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.272829 | 1784103.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 41.628422 | 5203552.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 94.082884 | 11760360.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 88.871069 | 11108883.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 91.226354 | 11403294.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.993767 | 156152.61 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.355372 | 239927.69 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 31.052573 | 485196.45 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 32.005219 | 500081.55 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 31.814268 | 497097.94 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.644263 | 1080532.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 23.997967 | 2999745.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 47.958066 | 5994758.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 49.242859 | 6155357.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 49.507885 | 6188485.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 7.313515 | 457094.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 6.270604 | 391912.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 116.096190 | 7256011.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 104.424899 | 6526556.19 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 6.739388 | 421211.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.489181 | 468073.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 63.471763 | 3966985.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 75.482180 | 4717636.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.015419 | 963.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001724 | 107.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.014610 | 913.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001825 | 114.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000098 | 6.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.014804 | 925.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007198 | 449.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000189 | 11.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013406 | 837.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006951 | 434.44 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000777 | 48.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.014199 | 887.44 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005776 | 361.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000413 | 25.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.014167 | 885.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006300 | 393.75 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000076 | 4.75 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.013618 | 851.12 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003994 | 249.62 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000099 | 6.19 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.013493 | 843.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004034 | 252.13 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 56.918 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`julia-base`, 56.918 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`julia-base`, 35.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`julia-base`, 35.132 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 56.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`julia-base`, 56.852 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 10.4x faster than the slowest successful cell (`julia-base`, 6.761 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`julia-base`, 6.761 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`julia-base`, 6.761 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`julia-base`, 6.761 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 7761.8x faster than the slowest successful cell (`julia-base`, 8.127 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 8.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 7339.6x faster than the slowest successful cell (`julia-base`, 8.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 22.8x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 30.8x faster than the slowest successful cell (`jax-cpu`, 0.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 20.2x faster than the slowest successful cell (`jax-cpu`, 0.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 22.4x faster than the slowest successful cell (`jax-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 28.2x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.060 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 20.8x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`jax-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 11.981 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 11.981 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 13.9x faster than the slowest successful cell (`jax-cpu`, 47.844 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`jax-cpu`, 6.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`jax-cpu`, 6.584 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 15.0x faster than the slowest successful cell (`jax-cpu`, 145.698 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 145.698 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 98527.3x faster than the slowest successful cell (`julia-base`, 99.907 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 89415.6x faster than the slowest successful cell (`julia-base`, 102.917 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 165365.5x faster than the slowest successful cell (`julia-base`, 170.823 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 142808.5x faster than the slowest successful cell (`julia-base`, 170.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 242821.6x faster than the slowest successful cell (`julia-base`, 223.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 191234.8x faster than the slowest successful cell (`julia-base`, 213.609 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 154.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 69.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 18.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 34.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 170.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 140.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 16016.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 160.2x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13689.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 34.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 264729.2 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2647.3x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 233219.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 583.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 259860.1 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2598.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 225386.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 563.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 145730.4 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1457.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 120159.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 300.4x faster than the bound.
