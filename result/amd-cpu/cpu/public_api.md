# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261231_190029/run.yaml`
- Timestamp: `2026-12-31T19:00:29.907903+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261231_190029`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261231_190029/cpu_public_api_t1_20261231_190029.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261231_190029/cpu_public_api_t4_20261231_190029.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 3.775 ± 0.022 | - | 3.789 ± 0.027 | - | 4.572 ± 0.044 | 3.968 ± 0.331 | 3.679 ± 0.102 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 2.232 ± 0.050 | - | 2.413 ± 0.047 | - | 2.304 ± 0.085 | 3.994 ± 0.305 | 6.514 ± 3.442 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 126.457 ± 3.713 | - | 125.693 ± 2.826 | - | 122.580 ± 1.296 | 126.398 ± 1.181 | 144.784 ± 3.326 | 147.187 ± 4.301 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 41.212 ± 0.479 | - | 41.885 ± 1.320 | - | 41.406 ± 1.196 | 67.341 ± 1.784 | 143.839 ± 2.748 | 61.426 ± 15.392 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 105.075 ± 1.544 | - | 109.814 ± 2.303 | - | 94.512 ± 1.324 | 92.649 ± 1.694 | 130.405 ± 2.484 | 173.387 ± 1.604 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 43.648 ± 0.795 | - | 42.906 ± 2.100 | - | 31.075 ± 0.106 | 45.721 ± 0.387 | 129.691 ± 5.178 | 62.922 ± 3.200 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 47.412 ± 0.527 | - | 47.366 ± 0.206 | - | 42.818 ± 0.456 | 68.109 ± 0.410 | 46.752 ± 0.844 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 23.485 ± 0.296 | - | 23.373 ± 0.160 | - | 29.269 ± 0.253 | 29.213 ± 0.373 | 23.346 ± 0.745 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 47.614 ± 0.302 | - | unsupported | - | 44.187 ± 0.638 | 68.533 ± 0.330 | 47.425 ± 7.965 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 23.425 ± 0.182 | - | unsupported | - | 29.515 ± 0.285 | 30.085 ± 0.916 | 26.982 ± 3.329 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.471 ± 0.025 | - | 7.484 ± 0.026 | - | 11.641 ± 0.090 | 11.954 ± 0.031 | 11.863 ± 0.031 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 10.201 ± 0.023 | - | 8.734 ± 0.017 | - | 14.039 ± 0.073 | 17.485 ± 0.602 | 18.062 ± 0.152 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 70.284 ± 0.133 | - | 70.508 ± 0.287 | - | 107.869 ± 1.169 | 107.474 ± 2.150 | 86.730 ± 13.329 | 83.155 ± 1.635 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 31.318 ± 5.801 | - | 31.125 ± 0.075 | - | 43.249 ± 0.515 | 52.924 ± 0.685 | 84.716 ± 7.161 | 39.445 ± 4.715 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 116.496 ± 0.066 | - | 116.672 ± 0.181 | - | 153.332 ± 1.168 | 177.048 ± 2.073 | 224.004 ± 2.106 | 156.980 ± 4.806 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 49.581 ± 0.206 | - | 49.609 ± 0.251 | - | 63.509 ± 0.671 | 72.944 ± 1.301 | 225.871 ± 0.793 | 70.981 ± 21.156 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 70.718 ± 1.587 | - | 69.596 ± 1.613 | - | 70.057 ± 0.721 | 72.953 ± 1.423 | 78.881 ± 0.870 | 78.646 ± 1.265 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 25.255 ± 1.061 | - | 24.584 ± 0.786 | - | 23.541 ± 0.415 | 37.281 ± 0.967 | 77.575 ± 0.915 | 34.728 ± 1.540 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 2.302 ± 0.071 | - | 20.832 ± 0.103 | - | 24.160 ± 0.024 | 16.310 ± 0.343 | 4.134 ± 0.034 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.843 ± 0.039 | - | 9.211 ± 0.098 | - | 11.279 ± 0.038 | 2.774 ± 0.586 | 4.275 ± 0.039 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 6.152 ± 0.040 | - | 6.117 ± 0.040 | - | 9.865 ± 0.105 | 7.760 ± 0.100 | 8.969 ± 0.423 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 3.728 ± 0.052 | - | 3.929 ± 0.080 | - | 5.742 ± 0.114 | 6.952 ± 0.080 | 7.469 ± 0.193 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 4.473 ± 0.038 | - | 4.359 ± 0.053 | - | 5.753 ± 0.094 | 5.151 ± 0.072 | 4.834 ± 0.034 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 3.012 ± 0.018 | - | 3.278 ± 0.057 | - | 3.621 ± 0.110 | 4.996 ± 2.992 | 5.462 ± 0.172 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 6.302 ± 0.079 | - | 6.264 ± 0.023 | - | 7.689 ± 0.056 | 5.466 ± 0.112 | 5.387 ± 0.096 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 6.272 ± 0.042 | - | 6.319 ± 0.097 | - | 6.003 ± 0.069 | 6.177 ± 0.081 | 5.767 ± 0.072 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 47.435 ± 0.111 | - | 47.185 ± 0.224 | - | 43.804 ± 0.925 | 68.290 ± 0.267 | 44.235 ± 0.653 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 23.483 ± 0.123 | - | 23.558 ± 0.064 | - | 29.414 ± 1.009 | 29.902 ± 0.610 | 22.178 ± 0.090 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 50.201 ± 0.298 | - | unsupported | - | 51.069 ± 0.484 | 61.267 ± 4.163 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 23.023 ± 0.461 | - | unsupported | - | 25.900 ± 6.824 | 34.981 ± 0.507 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 122.987 ± 2.701 | - | 124.015 ± 4.640 | - | 123.926 ± 1.895 | 128.187 ± 1.910 | 136.586 ± 3.247 | 153.057 ± 5.018 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 41.509 ± 0.558 | - | 41.028 ± 4.804 | - | 41.277 ± 0.489 | 66.985 ± 0.814 | 137.758 ± 7.089 | 66.417 ± 1.012 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 133.747 ± 4.418 | - | 134.287 ± 4.359 | - | 136.638 ± 1.795 | 142.380 ± 5.648 | 148.622 ± 9.049 | 166.945 ± 3.478 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 46.744 ± 1.771 | - | 45.579 ± 0.942 | - | 47.003 ± 0.529 | 73.413 ± 0.642 | 150.894 ± 7.608 | 96.442 ± 3.743 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 28.877 ± 3.153 | - | 28.044 ± 0.106 | - | 76.132 ± 0.421 | 51.371 ± 0.760 | 81.042 ± 10.744 | 84.747 ± 10.092 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 12.995 ± 0.223 | - | 11.380 ± 0.040 | - | 33.913 ± 0.970 | 26.217 ± 0.516 | 80.682 ± 7.959 | 42.931 ± 16.590 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 10.140 ± 0.493 | - | 9.570 ± 0.272 | - | 35.296 ± 1.085 | 41.694 ± 1.538 | 36.293 ± 10.212 | 41.883 ± 10.064 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 8.013 ± 0.170 | - | 8.271 ± 0.345 | - | 12.644 ± 0.475 | 21.582 ± 0.137 | 45.586 ± 9.910 | 14.486 ± 17.499 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 20.151 ± 0.591 | - | 23.444 ± 0.280 | - | 52.311 ± 1.677 | 43.006 ± 1.054 | 23.798 ± 0.111 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 15.969 ± 6.605 | - | 16.125 ± 0.281 | - | 19.849 ± 1.064 | 24.828 ± 0.279 | 24.208 ± 0.749 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 27.752 ± 0.071 | - | 28.162 ± 0.062 | - | 55.274 ± 0.985 | 107.937 ± 0.202 | 75.929 ± 12.162 | 71.652 ± 9.600 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 11.755 ± 0.009 | - | 11.905 ± 0.007 | - | 21.869 ± 0.131 | 55.012 ± 0.796 | 76.303 ± 9.472 | 30.822 ± 18.135 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 135.306 ± 2.385 | - | 131.657 ± 2.251 | - | 134.731 ± 1.267 | 141.240 ± 1.345 | 152.308 ± 2.530 | 164.388 ± 5.145 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 80.318 ± 5.081 | - | 45.686 ± 3.775 | - | 45.796 ± 0.528 | 76.551 ± 1.728 | 150.624 ± 6.116 | 71.709 ± 0.293 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 20.555 ± 0.044 | - | 20.580 ± 0.049 | - | 44.201 ± 0.473 | 41.511 ± 0.287 | 63.095 ± 14.822 | 67.904 ± 12.676 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 8.463 ± 0.015 | - | 8.512 ± 0.037 | - | 16.825 ± 0.204 | 21.648 ± 0.361 | 62.777 ± 15.434 | 27.317 ± 16.778 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 20.701 ± 0.125 | - | 20.408 ± 0.104 | - | 31.974 ± 0.640 | 28.672 ± 0.420 | 37.823 ± 8.296 | 41.265 ± 10.558 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 8.210 ± 0.082 | - | 8.130 ± 0.025 | - | 11.591 ± 0.329 | 14.388 ± 0.325 | 38.285 ± 5.063 | 16.025 ± 12.401 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 25.591 ± 0.072 | - | 25.817 ± 0.131 | - | 50.231 ± 0.258 | 66.737 ± 0.351 | 83.932 ± 12.146 | 90.395 ± 12.983 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 10.908 ± 0.268 | - | 10.697 ± 0.022 | - | 19.133 ± 0.323 | 33.076 ± 0.223 | 85.226 ± 13.468 | 36.740 ± 15.375 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 13.893 ± 0.068 | - | 14.072 ± 0.127 | - | 32.455 ± 0.462 | 37.532 ± 0.097 | 46.422 ± 9.896 | 51.042 ± 9.643 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 5.906 ± 0.014 | - | 5.952 ± 0.054 | - | 11.990 ± 0.247 | 19.382 ± 0.457 | 46.915 ± 10.001 | 20.574 ± 13.016 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.263 ± 0.002 | 0.244 ± 0.001 | unsupported | - | unsupported | 0.522 ± 0.046 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.138 ± 0.001 | 0.150 ± 0.007 | unsupported | - | unsupported | 0.401 ± 0.012 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.257 ± 0.010 | 0.290 ± 0.003 | unsupported | - | unsupported | 0.517 ± 0.025 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.150 ± 0.005 | 0.163 ± 0.005 | unsupported | - | unsupported | 0.358 ± 0.024 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 135.220 ± 2.769 | - | 138.799 ± 3.621 | - | 135.523 ± 2.247 | 142.315 ± 5.710 | 157.895 ± 5.811 | 167.975 ± 1.625 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 46.734 ± 0.379 | - | 45.715 ± 0.561 | - | 45.562 ± 0.972 | 73.008 ± 0.311 | 155.965 ± 1.885 | 71.684 ± 1.100 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 136.868 ± 2.505 | - | 136.547 ± 2.764 | - | 135.102 ± 2.824 | 141.682 ± 2.041 | 153.614 ± 20.943 | 169.742 ± 2.528 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 46.201 ± 0.395 | - | 45.370 ± 0.250 | - | 45.667 ± 1.325 | 71.793 ± 2.559 | 158.419 ± 2.499 | 71.496 ± 1.678 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 133.139 ± 7.642 | - | 135.010 ± 3.853 | - | 137.461 ± 2.262 | 141.524 ± 3.036 | 149.667 ± 0.708 | 167.665 ± 2.532 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 47.338 ± 0.857 | - | 69.830 ± 24.909 | - | 45.685 ± 0.480 | 73.041 ± 1.218 | 152.311 ± 2.385 | 70.275 ± 1.313 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 124.950 ± 4.185 | - | 126.518 ± 2.817 | - | 124.774 ± 1.944 | 128.213 ± 1.617 | 138.777 ± 4.312 | 155.282 ± 7.022 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 41.461 ± 1.597 | - | 41.081 ± 0.639 | - | 40.962 ± 0.762 | 66.073 ± 1.117 | 141.596 ± 40.359 | 65.668 ± 0.744 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 57.941 ± 0.069 | - | 58.589 ± 0.142 | - | 63.350 ± 0.600 | 74.761 ± 0.320 | 125.763 ± 1.302 | 122.183 ± 16.803 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 23.618 ± 0.090 | - | 23.656 ± 0.099 | - | 22.230 ± 0.109 | 37.672 ± 0.176 | 125.810 ± 0.534 | 49.801 ± 18.114 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 13.045 ± 0.347 | - | 12.702 ± 0.316 | - | 12.581 ± 0.343 | 27.323 ± 0.636 | 13.531 ± 0.332 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 7.375 ± 0.074 | - | 7.437 ± 0.566 | - | 6.861 ± 0.402 | 14.818 ± 0.318 | 13.831 ± 0.239 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.380 ± 0.156 | - | 1.498 ± 0.089 | - | 1.391 ± 0.048 | 2.910 ± 0.515 | 1.441 ± 0.235 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.636 ± 0.058 | - | 0.645 ± 0.138 | - | 0.662 ± 0.018 | 1.729 ± 0.143 | 1.366 ± 0.271 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.549 ± 0.053 | - | 2.538 ± 0.059 | - | 2.526 ± 0.043 | 2.442 ± 0.061 | 1.691 ± 0.124 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.344 ± 0.083 | - | 1.409 ± 0.062 | - | 1.078 ± 0.042 | 1.372 ± 0.037 | 1.402 ± 0.223 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 12.785 ± 0.223 | - | 13.119 ± 0.255 | - | 12.685 ± 0.268 | 27.487 ± 0.641 | 14.183 ± 1.419 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 7.267 ± 0.358 | - | 7.429 ± 0.152 | - | 6.835 ± 0.244 | 14.351 ± 0.316 | 14.170 ± 0.419 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.616 ± 0.219 | - | 1.244 ± 0.218 | - | 1.277 ± 0.028 | 2.824 ± 0.356 | 1.591 ± 0.100 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.634 ± 0.086 | - | 0.697 ± 0.118 | - | 0.544 ± 0.028 | 1.607 ± 0.116 | 1.381 ± 0.247 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.508 ± 0.075 | - | 2.542 ± 0.027 | - | 2.509 ± 0.165 | 2.460 ± 0.053 | 1.624 ± 0.069 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.368 ± 0.075 | - | 1.463 ± 0.052 | - | 1.048 ± 0.022 | 1.355 ± 0.026 | 1.555 ± 0.083 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 11.344 ± 0.208 | - | 11.312 ± 0.292 | - | 11.561 ± 0.154 | 20.865 ± 1.018 | 11.714 ± 0.223 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 7.066 ± 0.307 | - | 7.216 ± 0.452 | - | 6.768 ± 0.382 | 11.568 ± 0.096 | 11.331 ± 0.340 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.259 ± 0.066 | - | 1.019 ± 0.096 | - | 0.891 ± 0.066 | 3.362 ± 0.278 | 1.170 ± 0.095 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.681 ± 0.167 | - | 0.774 ± 0.113 | - | 0.385 ± 0.103 | 1.560 ± 0.096 | 1.101 ± 0.238 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.262 ± 0.127 | - | 1.225 ± 0.285 | - | 2.088 ± 0.136 | 2.062 ± 0.046 | 1.371 ± 0.072 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.801 ± 0.051 | - | 0.980 ± 0.062 | - | 0.963 ± 0.046 | 1.807 ± 0.666 | 1.391 ± 0.136 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 11.553 ± 0.143 | - | 11.595 ± 0.209 | - | 11.570 ± 0.644 | 20.905 ± 0.299 | 11.769 ± 0.121 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.233 ± 0.396 | - | 7.141 ± 0.189 | - | 6.877 ± 0.320 | 11.414 ± 0.360 | 11.374 ± 0.229 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.204 ± 0.095 | - | 1.207 ± 0.038 | - | 1.003 ± 0.062 | 3.544 ± 0.230 | 1.073 ± 0.260 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.778 ± 0.114 | - | 0.937 ± 0.258 | - | 0.461 ± 0.068 | 1.818 ± 0.177 | 1.019 ± 0.390 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.306 ± 0.124 | 1.402 ± 0.063 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.577 ± 0.016 | 0.686 ± 0.066 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.366 ± 0.051 | 1.406 ± 0.053 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.914 ± 0.051 | 0.936 ± 0.058 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.371 ± 0.043 | - | 1.333 ± 0.082 | - | 2.062 ± 0.088 | 2.093 ± 0.056 | 1.374 ± 0.164 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.908 ± 0.019 | - | 0.915 ± 0.044 | - | 0.940 ± 0.054 | 1.188 ± 0.046 | 1.417 ± 0.069 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 37.465 ± 0.143 | - | 39.647 ± 0.238 | - | 55.943 ± 0.328 | 73.099 ± 0.382 | 70.200 ± 13.208 | 78.315 ± 6.936 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 18.564 ± 0.666 | - | 18.348 ± 0.072 | - | 20.680 ± 0.348 | 38.336 ± 1.443 | 76.472 ± 13.379 | 43.326 ± 10.870 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 140.927 ± 3.507 | - | 144.341 ± 3.399 | - | 146.293 ± 2.968 | 250.338 ± 1.409 | 263.939 ± 0.702 | 267.619 ± 4.812 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 46.794 ± 0.510 | - | 46.596 ± 0.435 | - | 47.923 ± 1.343 | 137.416 ± 11.883 | 264.960 ± 24.927 | 112.924 ± 21.549 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 135.595 ± 3.261 | - | 139.878 ± 3.748 | - | 146.773 ± 4.182 | 159.563 ± 3.150 | 156.307 ± 30.614 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 49.603 ± 1.268 | - | 48.134 ± 0.712 | - | 51.629 ± 0.772 | 80.983 ± 0.385 | 155.147 ± 2.449 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 126.551 ± 3.794 | - | 125.957 ± 4.414 | - | 127.751 ± 1.887 | 137.799 ± 1.626 | 141.180 ± 6.915 | 147.160 ± 5.066 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 42.048 ± 0.824 | - | 41.671 ± 1.292 | - | 41.663 ± 0.681 | 67.019 ± 0.942 | 142.398 ± 1.202 | 65.172 ± 0.289 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 24.420 ± 0.100 | - | 24.972 ± 0.100 | - | 56.948 ± 0.861 | 107.934 ± 0.689 | 66.240 ± 14.093 | 68.628 ± 9.500 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 10.243 ± 0.033 | - | 10.458 ± 0.062 | - | 22.560 ± 0.524 | 54.276 ± 0.421 | 73.651 ± 11.252 | 41.336 ± 12.608 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 133.804 ± 3.795 | - | 132.737 ± 3.845 | - | 186.999 ± 0.519 | 137.843 ± 2.525 | 212.892 ± 1.479 | 221.628 ± 2.406 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 44.802 ± 1.140 | - | 44.702 ± 1.091 | - | 68.576 ± 1.994 | 69.119 ± 12.052 | 219.044 ± 1.687 | 95.480 ± 29.507 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 134.388 ± 1.659 | - | 133.351 ± 1.808 | - | 137.269 ± 1.760 | 140.164 ± 1.538 | 148.172 ± 31.933 | 168.901 ± 1.064 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 46.553 ± 0.453 | - | 45.181 ± 0.210 | - | 46.253 ± 0.888 | 73.396 ± 2.450 | 150.049 ± 5.165 | 72.157 ± 2.389 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 51.326 ± 0.089 | - | 51.764 ± 0.153 | - | 76.079 ± 1.087 | 39.352 ± 0.155 | 86.380 ± 13.126 | 87.837 ± 15.177 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 20.539 ± 0.234 | - | 20.614 ± 0.185 | - | 28.673 ± 0.370 | 20.356 ± 1.426 | 79.257 ± 14.722 | 36.143 ± 16.076 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 134.850 ± 5.020 | 138.462 ± 4.288 | unsupported | - | 147.417 ± 2.481 | 161.758 ± 3.595 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 47.692 ± 1.593 | 47.867 ± 0.313 | unsupported | - | 51.837 ± 1.041 | 81.902 ± 1.276 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.909 ± 0.080 | - | 0.998 ± 0.080 | - | 0.914 ± 0.068 | 1.181 ± 0.129 | 7.899 ± 3.690 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.389 ± 0.047 | - | 0.500 ± 0.132 | - | 0.420 ± 0.031 | 1.144 ± 0.044 | 7.927 ± 4.031 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 1.068 ± 0.345 | - | 0.939 ± 0.179 | - | 0.971 ± 0.119 | 1.337 ± 0.144 | 7.762 ± 3.734 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.393 ± 0.251 | - | 0.444 ± 0.056 | - | 0.360 ± 0.059 | 0.808 ± 0.352 | 7.911 ± 4.308 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.486 ± 0.158 | - | unsupported | - | 1.417 ± 0.315 | 1.722 ± 0.439 | 8.481 ± 4.821 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.708 ± 0.116 | - | unsupported | - | 0.674 ± 0.034 | 1.416 ± 0.301 | 7.223 ± 4.064 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.424 ± 0.020 | - | 0.426 ± 0.026 | - | 0.684 ± 0.012 | 0.436 ± 0.020 | 1.236 ± 0.050 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.399 ± 0.042 | - | 0.385 ± 0.027 | - | 0.364 ± 0.015 | 0.383 ± 0.033 | 1.281 ± 0.181 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.032 ± 0.369 | - | 1.032 ± 0.239 | - | 1.346 ± 0.325 | 1.188 ± 0.239 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.466 ± 0.206 | - | 0.503 ± 0.166 | - | 0.554 ± 0.133 | 1.070 ± 0.016 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.991 ± 0.185 | - | 0.986 ± 0.062 | - | 0.996 ± 0.063 | 1.114 ± 0.217 | 1.728 ± 11.432 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.595 ± 0.055 | - | 0.608 ± 0.244 | - | 0.354 ± 0.073 | 0.669 ± 0.073 | 8.526 ± 8.699 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.818 ± 0.005 | - | 0.821 ± 0.010 | - | 0.480 ± 0.074 | 0.457 ± 0.012 | 1.411 ± 0.174 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 1.125 ± 0.045 | - | 0.845 ± 0.036 | - | 0.651 ± 0.012 | 0.581 ± 0.147 | 1.378 ± 0.209 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.648 ± 0.032 | - | 0.001 ± 0.000 | - | 1.895 ± 0.089 | 1.587 ± 0.103 | 6.048 ± 7.238 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.847 ± 0.134 | - | 0.002 ± 0.000 | - | 0.911 ± 0.334 | 0.998 ± 0.192 | 9.236 ± 3.585 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.095 ± 0.001 | - | 0.097 ± 0.001 | - | 0.075 ± 0.001 | 0.114 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.156 ± 0.002 | - | 0.159 ± 0.003 | - | 0.127 ± 0.004 | 0.171 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.277 ± 0.013 | - | 0.281 ± 0.008 | - | 0.278 ± 0.012 | 0.331 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.045 ± 0.000 | - | 0.047 ± 0.001 | - | 0.149 ± 0.004 | 0.125 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.032 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.031 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.354 ± 0.010 | - | 0.369 ± 0.011 | - | 1.151 ± 0.008 | 0.688 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.019 ± 0.000 | - | 0.020 ± 0.004 | - | 0.040 ± 0.001 | 0.066 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.097 ± 0.000 | - | 0.098 ± 0.002 | - | 0.085 ± 0.000 | 0.101 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.161 ± 0.002 | - | 0.157 ± 0.001 | - | 0.124 ± 0.002 | 0.140 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.302 ± 0.013 | - | 0.280 ± 0.004 | - | 0.340 ± 0.010 | 0.375 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.056 ± 0.000 | - | 0.059 ± 0.000 | - | 0.178 ± 0.003 | 0.133 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.014 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.004 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.224 ± 0.016 | - | 0.240 ± 0.020 | - | 1.374 ± 0.025 | 1.999 ± 0.731 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.059 ± 0.001 | 0.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.611 ± 0.016 | - | 0.615 ± 0.010 | - | 0.720 ± 0.006 | 0.927 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 2.063 ± 0.005 | - | 2.070 ± 0.008 | - | 2.153 ± 0.007 | 2.755 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 6.433 ± 0.017 | - | 6.438 ± 0.017 | - | 6.550 ± 0.017 | 9.002 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 1.621 ± 0.014 | - | 1.640 ± 0.012 | - | 3.259 ± 0.012 | 2.651 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.078 ± 0.002 | - | 0.081 ± 0.003 | - | 0.122 ± 0.005 | 0.194 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.003 | - | 0.017 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.029 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.008 ± 0.001 | - | 0.011 ± 0.000 | - | 0.016 ± 0.002 | 0.030 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.023 ± 0.000 | - | 0.030 ± 0.002 | 0.098 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.053 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.000 | - | 0.035 ± 0.001 | 0.106 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 12.892 ± 0.100 | - | 12.910 ± 0.068 | - | 25.758 ± 0.160 | 22.416 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.609 ± 0.011 | - | 0.616 ± 0.122 | - | 0.874 ± 0.003 | 0.967 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | - | 0.026 ± 0.001 | 0.049 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.052 ± 0.000 | - | 0.055 ± 0.000 | - | 0.060 ± 0.001 | 0.165 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.608 ± 0.027 | - | 0.607 ± 0.010 | - | 0.711 ± 0.431 | 0.924 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.871 ± 0.003 | - | 0.906 ± 0.005 | - | 2.129 ± 0.016 | 2.140 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.473 ± 0.019 | - | 2.521 ± 0.004 | - | 9.313 ± 0.117 | 5.875 ± 0.177 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.625 ± 0.025 | - | 1.636 ± 0.024 | - | 2.279 ± 0.032 | 3.482 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.078 ± 0.005 | - | 0.082 ± 0.007 | - | 0.178 ± 0.017 | 0.194 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.002 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.028 ± 0.001 | 0.086 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.026 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.003 | 0.044 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | 0.030 ± 0.000 | - | 0.035 ± 0.005 | 0.081 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 6.014 ± 0.218 | - | 6.015 ± 0.057 | - | 17.865 ± 0.302 | 30.019 ± 9.345 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.022 ± 0.004 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.262 ± 0.017 | - | 0.310 ± 0.021 | - | 1.264 ± 0.017 | 2.076 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.021 ± 0.000 | - | 0.026 ± 0.001 | 0.055 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.052 ± 0.002 | - | 0.055 ± 0.025 | - | 0.060 ± 0.001 | 0.114 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.555 ± 0.013 | - | 0.555 ± 0.009 | - | 0.521 ± 0.013 | 0.441 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.880 ± 0.018 | - | 1.889 ± 0.039 | - | 1.976 ± 0.008 | 1.948 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 5.914 ± 0.014 | - | 5.909 ± 0.011 | - | 5.725 ± 0.015 | 6.449 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 0.876 ± 0.008 | - | 0.880 ± 0.010 | - | 1.360 ± 0.017 | 1.469 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.071 ± 0.006 | - | 0.075 ± 0.001 | - | 0.092 ± 0.027 | 0.129 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.029 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.026 ± 0.001 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.025 ± 0.001 | - | 0.028 ± 0.000 | - | 0.031 ± 0.006 | 0.047 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 6.813 ± 0.025 | - | 6.862 ± 0.029 | - | 10.648 ± 0.085 | 11.465 ± 0.131 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.564 ± 0.010 | - | 0.574 ± 0.016 | - | 0.629 ± 0.018 | 0.740 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.002 | - | 0.023 ± 0.000 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.047 ± 0.001 | - | 0.051 ± 0.001 | - | 0.053 ± 0.001 | 0.092 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.547 ± 0.011 | - | 0.561 ± 0.022 | - | 0.797 ± 0.102 | 0.482 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.869 ± 0.010 | - | 1.869 ± 0.006 | - | 1.948 ± 0.004 | 1.922 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.215 ± 0.010 | - | 2.243 ± 0.021 | - | 8.509 ± 0.009 | 3.696 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.881 ± 0.012 | - | 0.915 ± 0.028 | - | 1.204 ± 0.035 | 1.870 ± 0.204 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.026 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.074 ± 0.006 | - | 0.079 ± 0.008 | - | 0.138 ± 0.006 | 0.132 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.030 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.001 | 0.034 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.005 | - | 0.006 ± 0.000 | - | 0.015 ± 0.002 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.014 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.022 ± 0.003 | - | 0.026 ± 0.001 | 0.042 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.015 ± 0.002 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.001 | 0.033 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | - | 0.031 ± 0.001 | 0.046 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 3.062 ± 0.014 | - | 3.105 ± 0.017 | - | 9.168 ± 0.102 | 14.496 ± 1.859 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.003 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.227 ± 0.015 | - | 0.267 ± 0.015 | - | 0.925 ± 0.004 | 0.477 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.023 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.050 ± 0.003 | - | 0.052 ± 0.001 | 0.091 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.422 ± 0.013 | - | 0.424 ± 0.010 | - | 0.299 ± 0.018 | 0.466 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.391 ± 0.010 | - | 1.384 ± 0.009 | - | 0.967 ± 0.019 | 1.934 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.804 ± 0.012 | - | 3.796 ± 0.008 | - | 2.885 ± 0.012 | 6.489 ± 0.098 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.604 ± 0.010 | - | 0.603 ± 0.014 | - | 0.551 ± 0.014 | 1.470 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.043 ± 0.000 | - | 0.045 ± 0.002 | - | 0.041 ± 0.004 | 0.156 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.013 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.025 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | - | 0.010 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.013 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.002 | 0.038 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.015 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.022 ± 0.005 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.775 ± 0.073 | - | 4.752 ± 0.067 | - | 4.301 ± 0.020 | 11.255 ± 0.739 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.012 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.330 ± 0.010 | - | 0.334 ± 0.013 | - | 0.244 ± 0.005 | 0.777 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.001 | - | 0.019 ± 0.013 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.032 ± 0.000 | 0.087 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.422 ± 0.010 | - | 0.425 ± 0.015 | - | 0.399 ± 0.014 | 0.442 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 1.377 ± 0.016 | - | 1.381 ± 0.031 | - | 0.946 ± 0.004 | 1.286 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.392 ± 0.012 | - | 1.426 ± 0.008 | - | 3.680 ± 0.010 | 3.647 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.622 ± 0.011 | - | 0.624 ± 0.012 | - | 0.694 ± 0.020 | 1.994 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.014 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.044 ± 0.000 | - | 0.047 ± 0.003 | - | 0.055 ± 0.004 | 0.158 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.002 | 0.022 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.001 | 0.044 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.005 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.022 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.806 ± 0.013 | - | 1.829 ± 0.018 | - | 5.213 ± 0.057 | 13.890 ± 4.084 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.002 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.132 ± 0.002 | - | 0.168 ± 0.014 | - | 0.321 ± 0.012 | 0.427 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.024 ± 0.002 | 0.030 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.034 ± 0.004 | 0.101 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.143 ± 0.002 | - | 0.150 ± 0.001 | - | 0.190 ± 0.016 | 0.164 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.290 ± 0.011 | - | 0.295 ± 0.012 | - | 0.253 ± 0.014 | 0.241 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.726 ± 0.005 | - | 0.730 ± 0.010 | - | 0.543 ± 0.012 | 0.583 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.123 ± 0.002 | - | 0.132 ± 0.008 | - | 0.182 ± 0.019 | 0.205 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.027 ± 0.002 | 0.052 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.029 ± 0.002 | 0.062 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.001 | 0.019 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.019 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.003 | 0.077 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.001 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.047 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.964 ± 0.002 | - | 0.980 ± 0.002 | - | 1.305 ± 0.047 | 1.247 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.062 ± 0.000 | - | 0.068 ± 0.004 | - | 0.088 ± 0.001 | 0.166 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.001 | 0.042 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.020 ± 0.001 | 0.045 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.146 ± 0.002 | - | 0.147 ± 0.011 | - | 0.170 ± 0.004 | 0.128 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.303 ± 0.024 | - | 0.305 ± 0.012 | - | 0.231 ± 0.003 | 0.231 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.335 ± 0.015 | - | 0.382 ± 0.016 | - | 0.381 ± 0.015 | 0.639 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.205 ± 0.002 | - | 0.181 ± 0.022 | - | 0.226 ± 0.003 | 0.216 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.023 ± 0.003 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.039 ± 0.001 | 0.045 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.024 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.012 ± 0.012 | - | 0.015 ± 0.001 | - | 0.043 ± 0.002 | 0.066 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.023 ± 0.004 | 0.025 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.026 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.005 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.029 ± 0.003 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.490 ± 0.012 | - | 0.556 ± 0.023 | - | 0.739 ± 0.032 | 0.877 ± 0.170 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.000 | 0.024 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.063 ± 0.000 | - | 0.067 ± 0.000 | - | 0.079 ± 0.004 | 0.167 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.028 ± 0.006 | 0.040 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.031 ± 0.000 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.278 ± 0.007 | - | 0.281 ± 0.010 | - | 0.221 ± 0.005 | 0.328 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.661 ± 0.022 | - | 0.665 ± 0.007 | - | 0.536 ± 0.108 | 0.874 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.591 ± 0.011 | - | 1.590 ± 0.013 | - | 1.357 ± 0.010 | 2.383 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.287 ± 0.010 | - | 0.296 ± 0.017 | - | 0.571 ± 0.022 | 0.644 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.017 ± 0.000 | - | 0.020 ± 0.000 | - | 0.027 ± 0.001 | 0.095 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.001 | 0.022 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.029 ± 0.001 | 0.070 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.003 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.003 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.011 ± 0.000 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.292 ± 0.010 | - | 2.339 ± 0.070 | - | 4.433 ± 0.053 | 4.812 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.119 ± 0.002 | - | 0.121 ± 0.003 | - | 0.176 ± 0.008 | 0.252 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.016 ± 0.000 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.278 ± 0.011 | - | 0.280 ± 0.016 | - | 0.324 ± 0.013 | 0.341 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.666 ± 0.022 | - | 0.667 ± 0.013 | - | 0.761 ± 0.014 | 0.868 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.653 ± 0.016 | - | 0.681 ± 0.013 | - | 2.024 ± 0.116 | 1.354 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.292 ± 0.025 | - | 0.295 ± 0.008 | - | 0.507 ± 0.017 | 1.029 ± 1.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.018 ± 0.001 | - | 0.020 ± 0.000 | - | 0.045 ± 0.001 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.047 ± 0.002 | 0.075 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.032 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.136 ± 0.014 | - | 1.170 ± 0.022 | - | 3.773 ± 0.029 | 7.908 ± 1.839 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.003 | - | 0.012 ± 0.000 | 0.028 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.064 ± 0.003 | - | 0.101 ± 0.003 | - | 0.290 ± 0.019 | 0.221 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.002 | - | 0.015 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.026 ± 0.001 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.210 ± 0.010 | - | 0.169 ± 0.010 | - | 0.099 ± 0.013 | 0.258 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.314 ± 0.009 | - | 0.265 ± 0.009 | - | 0.141 ± 0.002 | 0.373 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.843 ± 0.002 | - | 0.765 ± 0.013 | - | 0.417 ± 0.028 | 0.818 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.094 ± 0.001 | - | 0.134 ± 0.003 | - | 0.147 ± 0.003 | 0.177 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.031 ± 0.001 | 0.056 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.017 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.005 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | - | 0.018 ± 0.002 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.020 ± 0.000 | 0.028 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.714 ± 0.014 | - | 0.723 ± 0.006 | - | 1.033 ± 0.011 | 1.038 ± 0.218 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.021 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.074 ± 0.000 | - | 0.082 ± 0.006 | 0.123 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.001 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.021 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.214 ± 0.020 | - | 0.173 ± 0.003 | - | 0.133 ± 0.003 | 0.266 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.324 ± 0.011 | - | 0.284 ± 0.011 | - | 0.172 ± 0.002 | 0.372 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.407 ± 0.014 | - | 0.387 ± 0.012 | - | 0.379 ± 0.014 | 1.041 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.147 ± 0.009 | - | 0.182 ± 0.004 | - | 0.204 ± 0.003 | 0.191 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.027 ± 0.004 | 0.023 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.044 ± 0.003 | 0.062 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.027 ± 0.004 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.003 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.029 ± 0.002 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.003 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.026 ± 0.004 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.030 ± 0.003 | 0.029 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.363 ± 0.017 | - | 0.420 ± 0.018 | - | 0.578 ± 0.015 | 0.758 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.029 ± 0.004 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.074 ± 0.000 | - | 0.074 ± 0.002 | 0.205 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.030 ± 0.004 | 0.022 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.033 ± 0.004 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 1.249 ± 0.009 | - | 1.252 ± 0.047 | - | 1.556 ± 0.016 | 2.024 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.576 ± 0.011 | - | 3.631 ± 0.053 | - | 5.167 ± 0.046 | 5.090 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.161 ± 0.067 | - | 10.182 ± 0.019 | - | 16.013 ± 0.038 | 14.895 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 3.902 ± 0.016 | - | 3.936 ± 0.009 | - | 5.593 ± 0.014 | 4.214 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.001 | 0.034 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.243 ± 0.065 | - | 0.167 ± 0.030 | - | 0.233 ± 0.014 | 0.241 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.003 | - | 0.019 ± 0.001 | 0.036 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.122 ± 0.010 | - | 0.132 ± 0.011 | - | 0.204 ± 0.010 | 0.224 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.032 ± 0.001 | 0.044 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.001 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.030 ± 0.001 | 0.043 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.035 ± 0.000 | - | 0.064 ± 0.003 | 0.076 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.007 ± 0.001 | - | 0.010 ± 0.000 | - | 0.019 ± 0.004 | 0.036 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.020 ± 0.000 | - | 0.035 ± 0.001 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.042 ± 0.001 | - | 0.045 ± 0.000 | - | 0.080 ± 0.008 | 0.096 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 31.244 ± 0.285 | - | 31.380 ± 0.124 | - | 44.404 ± 0.240 | 33.455 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.025 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.189 ± 0.006 | - | 1.230 ± 0.225 | - | 1.639 ± 0.018 | 1.540 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.031 ± 0.001 | - | 0.034 ± 0.000 | - | 0.056 ± 0.001 | 0.068 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.080 ± 0.000 | - | 0.084 ± 0.001 | - | 0.141 ± 0.006 | 0.164 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 1.259 ± 0.003 | - | 1.263 ± 0.007 | - | 1.518 ± 0.017 | 2.062 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.491 ± 0.013 | - | 1.526 ± 0.018 | - | 5.169 ± 0.063 | 2.728 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 4.149 ± 0.020 | - | 4.186 ± 0.019 | - | 18.730 ± 0.075 | 7.877 ± 0.600 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 3.911 ± 0.066 | - | 3.909 ± 0.065 | - | 4.645 ± 0.021 | 4.950 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.001 | 0.030 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.158 ± 0.003 | - | 0.158 ± 0.006 | - | 0.333 ± 0.015 | 0.236 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.020 ± 0.001 | 0.034 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.127 ± 0.003 | - | 0.130 ± 0.005 | - | 0.290 ± 0.013 | 0.243 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.002 | - | 0.016 ± 0.000 | - | 0.031 ± 0.002 | 0.045 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.025 ± 0.005 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.031 ± 0.002 | 0.045 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.032 ± 0.000 | - | 0.036 ± 0.001 | - | 0.063 ± 0.005 | 0.073 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | - | 0.026 ± 0.005 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.020 ± 0.000 | - | 0.035 ± 0.002 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.042 ± 0.002 | - | 0.045 ± 0.000 | - | 0.080 ± 0.004 | 0.091 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 14.924 ± 0.216 | - | 14.862 ± 0.159 | - | 36.638 ± 0.332 | 60.987 ± 30.073 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.016 ± 0.016 | - | 0.038 ± 0.002 | 0.044 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.544 ± 0.013 | - | 0.586 ± 0.008 | - | 2.331 ± 0.015 | 0.881 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.034 ± 0.005 | - | 0.057 ± 0.001 | 0.071 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.081 ± 0.000 | - | 0.084 ± 0.000 | - | 0.145 ± 0.011 | 0.180 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 1.061 ± 0.006 | - | 1.069 ± 0.004 | - | 1.096 ± 0.009 | 1.374 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.830 ± 0.005 | - | 2.840 ± 0.008 | - | 4.360 ± 0.029 | 4.095 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 8.594 ± 0.018 | - | 8.598 ± 0.014 | - | 13.840 ± 0.034 | 12.328 ± 2.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.941 ± 0.010 | - | 1.942 ± 0.007 | - | 2.501 ± 0.017 | 2.400 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.036 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.119 ± 0.004 | - | 0.123 ± 0.004 | - | 0.169 ± 0.015 | 0.185 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.002 | 0.038 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.081 ± 0.001 | - | 0.089 ± 0.006 | - | 0.133 ± 0.011 | 0.160 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.001 | - | 0.028 ± 0.001 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.008 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.027 ± 0.001 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.027 ± 0.000 | - | 0.030 ± 0.000 | - | 0.055 ± 0.019 | 0.063 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.002 | - | 0.017 ± 0.002 | 0.035 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.014 ± 0.001 | - | 0.017 ± 0.000 | - | 0.031 ± 0.002 | 0.046 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.035 ± 0.000 | - | 0.038 ± 0.000 | - | 0.065 ± 0.001 | 0.074 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 15.443 ± 0.056 | - | 15.374 ± 0.072 | - | 19.428 ± 0.158 | 18.639 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.020 ± 0.001 | 0.036 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.924 ± 0.004 | - | 0.958 ± 0.059 | - | 1.158 ± 0.008 | 1.128 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.028 ± 0.001 | - | 0.047 ± 0.001 | 0.059 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.069 ± 0.001 | - | 0.072 ± 0.002 | - | 0.118 ± 0.004 | 0.138 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 1.037 ± 0.006 | - | 1.042 ± 0.005 | - | 1.057 ± 0.016 | 1.311 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.854 ± 0.007 | - | 2.857 ± 0.013 | - | 4.307 ± 0.036 | 2.493 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 3.393 ± 0.010 | - | 3.443 ± 0.016 | - | 16.740 ± 0.050 | 6.378 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.968 ± 0.045 | - | 1.969 ± 0.016 | - | 2.792 ± 0.025 | 3.119 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.003 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.122 ± 0.007 | - | 0.121 ± 0.002 | - | 0.260 ± 0.027 | 0.212 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.018 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.082 ± 0.001 | - | 0.085 ± 0.001 | - | 0.197 ± 0.008 | 0.185 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.014 ± 0.000 | - | 0.029 ± 0.005 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.022 ± 0.005 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.020 ± 0.012 | - | 0.014 ± 0.000 | - | 0.027 ± 0.001 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.031 ± 0.000 | - | 0.053 ± 0.005 | 0.065 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.008 ± 0.006 | - | 0.009 ± 0.000 | - | 0.024 ± 0.002 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.001 | - | 0.017 ± 0.000 | - | 0.031 ± 0.001 | 0.045 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.035 ± 0.000 | - | 0.039 ± 0.008 | - | 0.066 ± 0.004 | 0.075 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 7.129 ± 0.085 | - | 7.090 ± 0.081 | - | 21.879 ± 0.129 | 26.002 ± 5.755 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.030 ± 0.004 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.383 ± 0.010 | - | 0.426 ± 0.019 | - | 1.774 ± 0.013 | 0.955 ± 0.178 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.028 ± 0.000 | - | 0.047 ± 0.001 | 0.060 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.069 ± 0.000 | - | 0.072 ± 0.000 | - | 0.118 ± 0.003 | 0.157 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.615 ± 0.011 | - | unsupported | - | 0.353 ± 0.011 | 0.747 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 2.025 ± 0.021 | - | unsupported | - | 1.934 ± 0.004 | 2.713 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 5.406 ± 0.015 | - | unsupported | - | 5.300 ± 0.009 | 6.828 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.134 ± 0.003 | - | unsupported | - | 1.144 ± 0.010 | 1.104 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.009 ± 0.003 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.052 ± 0.001 | - | unsupported | - | 0.064 ± 0.006 | 0.077 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.025 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.037 ± 0.000 | - | unsupported | - | 0.055 ± 0.001 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.022 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | - | 0.027 ± 0.004 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.026 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.023 ± 0.001 | - | unsupported | - | 0.032 ± 0.001 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 9.058 ± 0.024 | - | unsupported | - | 9.003 ± 0.057 | 8.511 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.012 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.403 ± 0.017 | - | unsupported | - | 0.430 ± 0.014 | 0.470 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.024 ± 0.000 | 0.044 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | - | 0.051 ± 0.006 | 0.068 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.616 ± 0.010 | - | unsupported | - | 0.582 ± 0.015 | 0.754 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 1.989 ± 0.009 | - | unsupported | - | 1.957 ± 0.007 | 1.400 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.962 ± 0.058 | - | unsupported | - | 7.674 ± 0.012 | 3.537 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.387 ± 0.333 | - | unsupported | - | 1.445 ± 0.009 | 1.451 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.013 ± 0.001 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.070 ± 0.002 | - | unsupported | - | 0.067 ± 0.032 | 0.073 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.017 ± 0.003 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.051 ± 0.003 | - | unsupported | - | 0.080 ± 0.004 | 0.090 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.015 ± 0.005 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.024 ± 0.004 | 0.029 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.026 ± 0.001 | 0.039 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.016 ± 0.001 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.026 ± 0.006 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.000 | - | unsupported | - | 0.032 ± 0.001 | 0.044 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 3.233 ± 0.012 | - | unsupported | - | 11.266 ± 0.049 | 11.614 ± 10.749 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.018 ± 0.001 | 0.029 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.153 ± 0.001 | - | unsupported | - | 0.425 ± 0.015 | 0.315 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | - | 0.025 ± 0.000 | 0.045 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | - | 0.052 ± 0.001 | 0.069 ± 0.005 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.464 ± 0.007 | - | unsupported | - | 0.950 ± 0.002 | 3.513 ± 0.058 | 2.477 ± 0.065 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.128 ± 0.002 | - | unsupported | - | 0.060 ± 0.002 | 0.129 ± 0.004 | 0.127 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.214 ± 0.009 | - | unsupported | - | 0.084 ± 0.003 | 0.201 ± 0.010 | 0.216 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.510 ± 0.016 | - | unsupported | - | 0.244 ± 0.012 | 0.511 ± 0.024 | 0.690 ± 0.231 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.708 ± 0.009 | - | unsupported | - | 0.484 ± 0.015 | 1.129 ± 0.092 | 2.602 ± 0.181 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.215 ± 0.013 | - | unsupported | - | 0.061 ± 0.002 | 0.117 ± 0.035 | 0.103 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.357 ± 0.014 | - | unsupported | - | 0.079 ± 0.001 | 0.299 ± 0.079 | 0.191 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.254 ± 0.016 | - | unsupported | - | 0.158 ± 0.018 | 0.587 ± 0.022 | 0.709 ± 0.042 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.603 ± 0.011 | - | unsupported | - | 0.377 ± 0.011 | 0.804 ± 0.016 | 0.415 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.064 ± 0.000 | - | unsupported | - | 0.045 ± 0.006 | 0.219 ± 0.017 | 0.066 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.079 ± 0.003 | - | unsupported | - | 0.064 ± 0.005 | 0.247 ± 0.027 | 0.107 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.261 ± 0.007 | - | unsupported | - | 0.168 ± 0.002 | 0.383 ± 0.019 | 0.210 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.329 ± 0.013 | - | unsupported | - | 0.564 ± 0.012 | 0.808 ± 0.031 | 0.409 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.112 ± 0.001 | - | unsupported | - | 0.073 ± 0.002 | 0.208 ± 0.025 | 0.066 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.139 ± 0.001 | - | unsupported | - | 0.099 ± 0.002 | 0.252 ± 0.017 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.405 ± 0.012 | - | unsupported | - | 0.231 ± 0.014 | 0.372 ± 0.014 | 0.202 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.329 ± 0.008 | - | 0.322 ± 0.009 | - | 0.200 ± 0.009 | 0.392 ± 0.015 | 0.281 ± 0.011 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.049 ± 0.000 | - | 0.052 ± 0.000 | - | 0.074 ± 0.010 | 0.077 ± 0.006 | 0.055 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.058 ± 0.000 | - | 0.061 ± 0.001 | - | 0.087 ± 0.002 | 0.102 ± 0.002 | 0.077 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.152 ± 0.001 | - | 0.153 ± 0.001 | - | 0.123 ± 0.001 | 0.176 ± 0.020 | 0.131 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.157 ± 0.005 | - | 0.179 ± 0.004 | - | 0.259 ± 0.013 | 0.391 ± 0.016 | 0.278 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.084 ± 0.003 | - | 0.051 ± 0.003 | - | 0.125 ± 0.006 | 0.097 ± 0.022 | 0.052 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.058 ± 0.000 | - | 0.060 ± 0.000 | - | 0.143 ± 0.010 | 0.106 ± 0.005 | 0.078 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.150 ± 0.000 | - | 0.156 ± 0.025 | - | 0.180 ± 0.012 | 0.192 ± 0.010 | 0.133 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 46.316 ± 0.435 | - | 46.424 ± 1.669 | - | 63.437 ± 0.545 | 71.448 ± 1.327 | 49.742 ± 4.840 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 25.115 ± 0.189 | - | 25.985 ± 0.310 | - | 25.185 ± 0.368 | 60.981 ± 3.996 | 44.084 ± 7.195 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 22.084 ± 0.254 | - | 19.580 ± 0.170 | - | 26.441 ± 0.488 | 22.781 ± 0.165 | 20.977 ± 2.331 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 16.584 ± 0.369 | - | 12.147 ± 0.099 | - | 11.234 ± 0.426 | 14.332 ± 0.251 | 12.623 ± 2.133 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.854 ± 0.071 | - | 6.935 ± 0.074 | - | 8.035 ± 0.055 | 8.118 ± 0.046 | 8.315 ± 4.099 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 9.606 ± 0.020 | - | 7.625 ± 0.027 | - | 10.548 ± 0.078 | 11.766 ± 2.411 | 11.569 ± 0.108 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 8.215 ± 0.037 | - | 8.227 ± 0.017 | - | 8.903 ± 0.172 | 9.582 ± 0.045 | 9.288 ± 0.053 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 11.759 ± 0.032 | - | 9.289 ± 0.024 | - | 12.037 ± 0.110 | 14.449 ± 0.158 | 13.762 ± 0.059 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 15.566 ± 0.227 | - | 15.291 ± 0.060 | - | 19.432 ± 0.252 | 39.082 ± 0.423 | 15.528 ± 0.772 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 15.784 ± 0.397 | - | 15.852 ± 0.361 | - | 15.144 ± 0.195 | 33.264 ± 0.716 | 12.522 ± 0.611 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.323 ± 0.004 | 0.324 ± 0.002 | unsupported | - | 0.526 ± 0.008 | 0.765 ± 0.013 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 6.293 ± 0.215 | 6.294 ± 0.057 | unsupported | - | 8.899 ± 0.035 | 9.561 ± 0.063 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.371 ± 0.005 | 0.478 ± 0.009 | unsupported | - | 0.513 ± 0.041 | 1.234 ± 0.053 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 4.158 ± 0.075 | 4.603 ± 0.654 | unsupported | - | 5.772 ± 10.430 | 9.719 ± 0.521 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 33.003 ± 0.466 | - | 32.401 ± 0.896 | - | 43.488 ± 0.209 | 32.216 ± 0.516 | 27.884 ± 0.126 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 18.910 ± 0.205 | - | 18.469 ± 0.379 | - | 22.096 ± 0.112 | 20.454 ± 0.714 | 16.855 ± 0.873 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 12.231 ± 0.173 | 12.075 ± 0.080 | - | 9.489 ± 0.096 | 57.823 ± 0.440 | 9.675 ± 0.093 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 7.960 ± 0.041 | 8.264 ± 0.244 | - | 6.148 ± 0.176 | 55.986 ± 2.010 | 8.923 ± 0.172 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 22.810 ± 0.314 | - | 22.903 ± 0.843 | - | 34.180 ± 0.147 | 32.216 ± 0.400 | 28.767 ± 15.787 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 16.465 ± 0.079 | - | 15.635 ± 1.239 | - | 16.038 ± 0.247 | 26.740 ± 14.734 | 23.624 ± 16.537 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.223 ± 0.293 | - | 1.127 ± 0.282 | - | 1.442 ± 0.075 | 4.361 ± 0.293 | 2.719 ± 0.040 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.473 ± 0.081 | - | 0.671 ± 0.095 | - | 1.316 ± 0.067 | 3.727 ± 0.898 | 2.733 ± 0.014 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 17.300 ± 0.160 | - | 19.052 ± 0.112 | - | 20.219 ± 0.236 | 20.244 ± 0.537 | 21.219 ± 2.755 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 19.131 ± 0.422 | - | 15.896 ± 0.220 | - | 16.441 ± 0.167 | 20.883 ± 1.393 | 18.198 ± 0.309 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 17.101 ± 0.388 | - | 18.971 ± 0.279 | - | 20.342 ± 1.112 | 20.275 ± 0.548 | 19.732 ± 0.382 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 19.124 ± 0.623 | - | 16.083 ± 0.432 | - | 16.660 ± 0.356 | 20.898 ± 2.005 | 18.196 ± 0.237 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.910 ± 0.007 | 0.947 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 19.464 ± 1.136 | 19.262 ± 0.679 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.922 ± 0.029 | 0.943 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 12.763 ± 0.951 | 11.787 ± 0.685 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.911 ± 0.017 | 0.942 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 18.708 ± 0.257 | 18.956 ± 0.558 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.907 ± 0.029 | 0.945 ± 0.014 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 12.461 ± 0.344 | 11.516 ± 0.763 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 22.549 ± 0.560 | - | 19.609 ± 0.309 | - | 26.211 ± 0.331 | 22.179 ± 0.723 | 20.856 ± 0.281 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 16.308 ± 0.064 | - | 12.187 ± 0.275 | - | 11.489 ± 0.292 | 14.159 ± 0.871 | 12.531 ± 2.925 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 54.170 ± 0.141 | 54.809 ± 0.490 | - | 62.108 ± 0.968 | 66.236 ± 0.165 | 65.866 ± 1.237 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 53.855 ± 0.526 | 54.995 ± 0.862 | - | 38.302 ± 1.112 | 52.473 ± 0.117 | 53.884 ± 7.961 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 37.048 ± 1.275 | - | 36.705 ± 0.706 | - | 30.712 ± 0.265 | 131.397 ± 2.107 | 29.877 ± 0.810 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 18.584 ± 0.329 | - | 19.370 ± 0.137 | - | 24.741 ± 0.632 | 115.832 ± 10.822 | 20.132 ± 0.351 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.140 ± 0.001 | 0.139 ± 0.001 | 0.141 ± 0.000 | 1 | 0.160 ± 0.031 | 0.147 ± 0.014 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 2.312 ± 0.185 | 2.225 ± 0.013 | 2.215 ± 0.011 | 1 | 1.609 ± 0.003 | 1.162 ± 0.598 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.083 ± 0.001 | 0.085 ± 0.001 | 1 | 0.077 ± 0.004 | 0.131 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.905 ± 0.003 | 0.922 ± 0.008 | 0.946 ± 0.111 | 1 | 1.020 ± 0.037 | 0.708 ± 0.492 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.079 ± 0.001 | 0.079 ± 0.001 | 0.081 ± 0.001 | 1 | 0.066 ± 0.001 | 0.250 ± 0.011 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.340 ± 0.001 | 1.277 ± 0.013 | 1.238 ± 0.003 | 1 | 0.916 ± 0.007 | 2.699 ± 0.045 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.060 ± 0.002 | 0.064 ± 0.003 | 1 | 0.098 ± 0.008 | 0.162 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.571 ± 0.004 | 0.590 ± 0.005 | 0.594 ± 0.014 | 1 | 0.741 ± 0.101 | 1.120 ± 0.054 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.199 ± 0.000 | 0.198 ± 0.003 | 0.199 ± 0.001 | 1 | 0.225 ± 0.001 | 0.197 ± 0.001 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 3.299 ± 0.007 | 3.161 ± 0.013 | 3.121 ± 0.029 | 1 | 4.441 ± 0.010 | 1.830 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.085 ± 0.000 | 0.098 ± 0.003 | 0.104 ± 0.002 | 1 | 0.108 ± 0.002 | 0.142 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 1.194 ± 0.008 | 1.207 ± 0.008 | 1.213 ± 0.013 | 1 | 1.541 ± 0.014 | 0.993 ± 0.038 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.069 ± 0.000 | 0.069 ± 0.001 | 0.070 ± 0.001 | 1 | 0.103 ± 0.001 | 0.189 ± 0.015 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.525 ± 0.005 | 0.527 ± 0.020 | 0.533 ± 0.005 | 1 | 0.908 ± 0.006 | 1.927 ± 0.086 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.063 ± 0.000 | 0.063 ± 0.001 | 0.078 ± 0.002 | 1 | 0.070 ± 0.002 | 0.183 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.198 ± 0.005 | 0.213 ± 0.004 | 0.221 ± 0.007 | 1 | 0.687 ± 0.027 | 1.191 ± 0.060 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.028 ± 0.003 | 0.028 ± 0.003 | 0.029 ± 0.003 | 1 | 0.153 ± 0.003 | 0.184 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.547 ± 0.013 | 0.572 ± 0.024 | 0.517 ± 0.066 | 1 | 1.636 ± 0.024 | 2.006 ± 0.023 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.048 ± 0.008 | 0.055 ± 0.011 | 0.061 ± 0.007 | 1 | 0.163 ± 0.002 | 0.183 ± 0.009 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.298 ± 0.012 | 0.330 ± 0.095 | 0.322 ± 0.043 | 1 | 1.984 ± 0.034 | 1.311 ± 0.295 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.079 ± 0.000 | 0.081 ± 0.000 | 1 | 0.081 ± 0.004 | 0.240 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.012 ± 0.006 | 0.995 ± 0.001 | 0.994 ± 0.011 | 1 | 1.263 ± 0.019 | 2.301 ± 0.027 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.081 ± 0.001 | 0.092 ± 0.002 | 0.095 ± 0.006 | 1 | 0.067 ± 0.004 | 0.214 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.480 ± 0.006 | 0.468 ± 0.224 | 0.464 ± 0.009 | 1 | 0.785 ± 0.019 | 1.374 ± 0.037 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.116 ± 0.002 | 0.117 ± 0.003 | 0.117 ± 0.002 | 1 | 0.086 ± 0.003 | 0.210 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.820 ± 0.038 | 1.837 ± 0.087 | 1.747 ± 0.016 | 1 | 1.524 ± 0.054 | 2.357 ± 0.019 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.080 ± 0.003 | 0.097 ± 0.004 | 0.099 ± 0.001 | 1 | 0.151 ± 0.004 | 0.202 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.902 ± 0.008 | 0.906 ± 0.013 | 0.912 ± 0.008 | 1 | 1.029 ± 0.040 | 1.355 ± 0.169 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.097 ± 0.001 | 0.100 ± 0.001 | 0.100 ± 0.001 | 1 | unsupported | 0.250 ± 0.020 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.158 ± 0.013 | 1.163 ± 0.002 | 1.137 ± 0.009 | 1 | unsupported | 3.253 ± 0.106 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.090 ± 0.001 | 0.100 ± 0.001 | 0.104 ± 0.002 | 1 | unsupported | 0.246 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.543 ± 0.003 | 0.521 ± 0.004 | 0.526 ± 0.005 | 1 | unsupported | 1.898 ± 0.034 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.104 ± 0.000 | 0.108 ± 0.001 | 0.107 ± 0.001 | 1 | unsupported | 0.235 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.736 ± 0.007 | 1.724 ± 0.008 | 1.665 ± 0.019 | 1 | unsupported | 3.271 ± 0.022 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.077 ± 0.001 | 0.093 ± 0.002 | 0.096 ± 0.003 | 1 | unsupported | 0.229 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.869 ± 0.007 | 0.868 ± 0.017 | 0.871 ± 0.016 | 1 | unsupported | 1.874 ± 0.185 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.016 ± 0.001 | 0.017 ± 0.000 | 0.019 ± 0.000 | 3 | 0.013 ± 0.000 | 0.068 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.095 ± 0.002 | 0.101 ± 0.024 | 0.093 ± 0.002 | 3 | 0.088 ± 0.006 | 0.227 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.031 ± 0.001 | 0.050 ± 0.001 | 0.053 ± 0.001 | 3 | 0.015 ± 0.000 | 0.043 ± 0.013 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.118 ± 0.026 | 0.118 ± 0.005 | 0.109 ± 0.015 | 3 | 0.107 ± 0.030 | 0.173 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.000 | 3 | 0.014 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.104 ± 0.012 | 0.098 ± 0.002 | 0.094 ± 0.005 | 3 | 0.168 ± 0.006 | 0.279 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.047 ± 0.002 | 0.050 ± 0.001 | 3 | 0.014 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.087 ± 0.023 | 0.101 ± 0.010 | 0.119 ± 0.006 | 3 | 0.095 ± 0.002 | 0.258 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.035 ± 0.001 | 0.035 ± 0.001 | 0.037 ± 0.001 | 1 | 0.046 ± 0.003 | 0.171 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.342 ± 0.026 | 0.342 ± 0.014 | 0.340 ± 0.009 | 1 | 0.569 ± 0.045 | 1.689 ± 0.032 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.042 ± 0.001 | 0.043 ± 0.001 | 0.056 ± 0.001 | 1 | 0.106 ± 0.003 | 0.158 ± 0.008 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.154 ± 0.011 | 0.176 ± 0.010 | 0.178 ± 0.127 | 1 | 0.629 ± 0.070 | 1.095 ± 0.092 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.018 ± 0.003 | 0.017 ± 0.003 | 0.019 ± 0.003 | 1 | 0.099 ± 0.003 | 0.167 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.381 ± 0.014 | 0.406 ± 0.052 | 0.349 ± 0.050 | 1 | 1.408 ± 0.049 | 1.667 ± 0.029 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.033 ± 0.012 | 0.031 ± 0.006 | 0.047 ± 0.004 | 1 | 0.230 ± 0.004 | 0.171 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.217 ± 0.019 | 0.244 ± 0.038 | 0.240 ± 0.031 | 1 | 2.826 ± 0.126 | 1.074 ± 0.092 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.054 ± 0.001 | 0.055 ± 0.000 | 0.056 ± 0.001 | 1 | 0.120 ± 0.003 | 0.179 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.921 ± 0.008 | 0.888 ± 0.002 | 0.851 ± 0.005 | 1 | 0.969 ± 0.006 | 1.790 ± 0.114 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.050 ± 0.006 | 0.053 ± 0.001 | 1 | 0.096 ± 0.006 | 0.141 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.397 ± 0.001 | 0.416 ± 0.007 | 0.422 ± 0.017 | 1 | 0.703 ± 0.016 | 0.957 ± 0.013 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.056 ± 0.000 | 0.057 ± 0.001 | 0.058 ± 0.001 | 1 | 0.122 ± 0.002 | 0.186 ± 0.018 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.944 ± 0.005 | 0.922 ± 0.007 | 0.881 ± 0.004 | 1 | 0.994 ± 0.005 | 1.759 ± 0.047 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.037 ± 0.000 | 0.050 ± 0.003 | 0.055 ± 0.003 | 1 | 0.100 ± 0.002 | 0.136 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.414 ± 0.002 | 0.433 ± 0.007 | 0.434 ± 0.006 | 1 | 0.720 ± 0.008 | 0.987 ± 0.029 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.068 ± 0.001 | 0.068 ± 0.001 | 0.070 ± 0.001 | 1 | 0.081 ± 0.000 | 0.240 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.925 ± 0.013 | 0.936 ± 0.012 | 0.914 ± 0.012 | 1 | 1.220 ± 0.007 | 2.209 ± 0.057 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.076 ± 0.003 | 0.088 ± 0.001 | 0.091 ± 0.001 | 1 | 0.062 ± 0.002 | 0.209 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.470 ± 0.017 | 0.463 ± 0.011 | 0.459 ± 0.002 | 1 | 0.482 ± 0.002 | 1.360 ± 0.116 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.072 ± 0.001 | 0.096 ± 0.024 | 0.069 ± 0.010 | 1 | 0.160 ± 0.001 | 0.225 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.170 ± 0.026 | 1.134 ± 0.031 | 1.094 ± 0.023 | 1 | 3.516 ± 0.025 | 2.237 ± 0.019 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.056 ± 0.004 | 0.073 ± 0.004 | 0.074 ± 0.003 | 1 | 0.137 ± 0.001 | 0.189 ± 0.008 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.587 ± 0.035 | 0.628 ± 0.772 | 0.586 ± 0.045 | 1 | 1.400 ± 0.263 | 1.281 ± 0.039 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.192 ± 0.000 | 0.192 ± 0.001 | 0.194 ± 0.001 | 1 | 0.277 ± 0.001 | 0.329 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 3.086 ± 0.008 | 3.075 ± 0.027 | 3.044 ± 0.008 | 1 | 3.446 ± 0.013 | 4.033 ± 0.019 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.084 ± 0.000 | 0.096 ± 0.005 | 0.103 ± 0.002 | 1 | 0.204 ± 0.002 | 0.213 ± 0.012 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 1.170 ± 0.002 | 1.186 ± 0.010 | 1.194 ± 0.004 | 1 | 1.520 ± 0.017 | 2.111 ± 0.063 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.732 ± 0.017 | 0.772 ± 0.008 | 0.761 ± 0.021 | 43 | 0.203 ± 0.001 | 0.216 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 12.360 ± 0.127 | 14.048 ± 5.475 | 13.013 ± 1.007 | 49 | 5.767 ± 0.260 | 2.327 ± 0.032 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.929 ± 0.028 | 1.004 ± 0.047 | 1.000 ± 0.035 | 43 | 0.266 ± 0.010 | 0.159 ± 0.014 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 8.349 ± 0.342 | 8.575 ± 1.851 | 8.334 ± 1.412 | 49 | 2.403 ± 0.094 | 1.224 ± 0.028 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.755 ± 0.005 | 0.799 ± 0.004 | 0.797 ± 0.001 | 43 | 0.356 ± 0.003 | 0.330 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 19.176 ± 0.210 | 19.205 ± 3.173 | 19.086 ± 0.999 | 49 | 9.131 ± 0.113 | 3.472 ± 0.081 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.928 ± 0.033 | 1.004 ± 0.025 | 1.013 ± 0.088 | 43 | 0.407 ± 0.003 | 0.221 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 9.229 ± 0.277 | 10.333 ± 0.660 | 9.759 ± 0.299 | 49 | 3.052 ± 0.422 | 1.803 ± 0.018 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 30.881 ± 0.935 | - | unsupported | - | 30.807 ± 0.506 | - | 30.282 ± 0.745 | 37.455 ± 0.375 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 22.499 ± 0.635 | - | unsupported | - | 22.990 ± 0.573 | - | 34.340 ± 0.665 | 22.969 ± 0.235 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 24.149 ± 0.645 | - | unsupported | - | 25.419 ± 0.153 | - | 23.794 ± 0.250 | 25.120 ± 0.408 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 15.765 ± 0.222 | - | unsupported | - | 16.765 ± 0.900 | - | 23.297 ± 0.360 | 16.802 ± 0.444 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 14.958 ± 0.545 | - | unsupported | - | 24.070 ± 0.832 | - | 14.206 ± 0.550 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 15.843 ± 0.398 | - | unsupported | - | 16.709 ± 0.795 | - | 14.965 ± 0.199 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 30.111 ± 0.535 | - | unsupported | - | 30.875 ± 0.583 | - | 30.865 ± 0.537 | 39.243 ± 1.274 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 22.365 ± 0.185 | - | unsupported | - | 23.225 ± 0.769 | - | 32.429 ± 0.398 | 23.675 ± 1.797 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 49.792 ± 0.800 | - | unsupported | - | 50.823 ± 0.561 | - | 48.053 ± 0.279 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 22.997 ± 0.258 | - | unsupported | - | 25.715 ± 0.480 | - | 23.721 ± 0.173 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 49.751 ± 6.135 | - | unsupported | - | 50.681 ± 0.528 | - | 47.632 ± 0.952 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 23.001 ± 0.035 | - | unsupported | - | 25.475 ± 0.187 | - | 23.474 ± 0.207 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 30.004 ± 0.711 | - | unsupported | - | 30.389 ± 0.982 | - | 30.777 ± 1.239 | 37.554 ± 0.474 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 22.500 ± 0.562 | - | unsupported | - | 23.513 ± 0.713 | - | 34.877 ± 0.990 | 24.010 ± 1.593 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 23.371 ± 0.457 | - | unsupported | - | 23.942 ± 0.798 | - | 23.924 ± 1.267 | 27.802 ± 0.580 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 16.029 ± 0.497 | - | unsupported | - | 16.710 ± 0.964 | - | 27.722 ± 0.359 | 16.782 ± 0.451 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.550 ± 0.004 | unsupported | unsupported | - | 0.904 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 9.151 ± 0.096 | unsupported | unsupported | - | 13.193 ± 0.176 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.568 ± 0.002 | unsupported | unsupported | - | 2.494 ± 0.860 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 6.043 ± 0.124 | unsupported | unsupported | - | 7.029 ± 11.407 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 30.534 ± 1.426 | - | unsupported | - | 31.429 ± 2.101 | - | 30.890 ± 0.905 | 37.383 ± 0.596 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 22.809 ± 0.506 | - | unsupported | - | 22.880 ± 4.005 | - | 34.351 ± 0.747 | 24.514 ± 0.409 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 109.968 ± 2.961 | - | 0.001 ± 0.000 | - | 109.580 ± 1.116 | 109.690 ± 1.350 | 131.391 ± 3.836 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 43.992 ± 0.642 | - | 0.002 ± 0.000 | - | 35.575 ± 0.556 | 56.331 ± 0.366 | 133.434 ± 5.252 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 68.413 ± 1.793 | - | 68.916 ± 2.375 | - | 69.336 ± 1.811 | 71.090 ± 1.084 | 77.332 ± 0.864 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 23.981 ± 0.971 | - | 23.056 ± 0.653 | - | 23.391 ± 0.250 | 36.121 ± 1.016 | 77.421 ± 9.945 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 218.067 ± 3.706 | - | 217.360 ± 1.556 | - | 224.130 ± 3.846 | 220.206 ± 1.782 | 251.592 ± 3.567 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 71.195 ± 0.356 | - | 71.619 ± 1.871 | - | 73.415 ± 1.753 | 113.952 ± 0.950 | 251.965 ± 4.439 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 62.428 ± 0.778 | - | 61.625 ± 2.363 | - | 72.981 ± 1.845 | 68.143 ± 2.130 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.671 ± 0.383 | - | 20.588 ± 0.133 | - | 24.979 ± 0.523 | 36.264 ± 0.425 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 136.810 ± 3.936 | - | 0.001 ± 0.000 | - | 123.853 ± 3.183 | 123.262 ± 3.094 | 154.963 ± 2.825 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 42.080 ± 0.277 | - | 0.001 ± 0.000 | - | 41.357 ± 1.578 | 45.471 ± 0.729 | 156.838 ± 3.699 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 88.342 ± 3.048 | - | 0.001 ± 0.000 | - | 79.818 ± 0.401 | 83.967 ± 0.825 | 214.606 ± 11.858 | 133.776 ± 2.690 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 31.448 ± 1.087 | - | 0.001 ± 0.000 | - | 80.406 ± 0.867 | 45.598 ± 0.913 | 212.692 ± 1.371 | 53.534 ± 3.329 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 60.121 ± 2.086 | - | 59.964 ± 1.490 | - | 65.537 ± 0.340 | 64.679 ± 2.767 | 81.988 ± 2.320 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 21.406 ± 0.344 | - | 21.278 ± 0.199 | - | 24.188 ± 0.670 | 33.636 ± 0.641 | 82.578 ± 1.829 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 60.267 ± 0.944 | - | 59.459 ± 1.225 | - | 64.470 ± 2.237 | 65.412 ± 1.248 | 82.841 ± 2.158 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 20.900 ± 0.205 | - | 20.489 ± 0.362 | - | 23.014 ± 0.422 | 34.446 ± 0.868 | 83.003 ± 3.503 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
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
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.344766 | 521547.88 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.213193 | 263324.56 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.902444 | 243902.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.411487 | 400717.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.211328 | 138208.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.400149 | 150009.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.270738 | 516921.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.119409 | 257463.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.639299 | 289956.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.731869 | 358241.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.395021 | 149688.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.608399 | 163024.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 20.902335 | 1306395.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 22.433622 | 1402101.38 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.238434 | 577402.12 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 10.970597 | 685662.31 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 21.863829 | 1366489.31 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 22.489978 | 1405623.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 14.616101 | 913506.31 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 14.978989 | 936186.81 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 12.238614 | 764913.38 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 8.415029 | 525939.31 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.172204 | 323262.75 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.176342 | 323521.38 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 152.970200 | 9560637.50 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 142.387744 | 8899234.00 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 100.692646 | 6293290.38 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 100.711422 | 6294463.88 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 19.736199 | 1233512.44 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.208752 | 513047.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.936050 | 371003.12 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.655900 | 478493.75 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 155.496270 | 9718516.88 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 92.354296 | 5772143.50 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 66.524853 | 4157803.31 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 73.642328 | 4602645.50 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.562500 | 910156.25 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.153584 | 947099.00 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 311.429750 | 19464359.38 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 308.184613 | 19261538.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.759229 | 922451.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.095918 | 943494.88 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 204.203761 | 12762735.06 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 188.587812 | 11786738.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.575745 | 910984.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.066411 | 941650.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 299.328795 | 18708049.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 303.295821 | 18955988.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 14.514692 | 907168.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 15.123599 | 945224.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 199.370088 | 12460630.50 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 184.251839 | 11515739.94 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.413630 | 147087.97 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.224846 | 159763.22 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.935409 | 139615.77 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.903730 | 139120.78 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.995470 | 140554.22 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.294989 | 1161873.62 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.870586 | 1608823.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 18.494311 | 2311788.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.797019 | 2224627.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.717520 | 2214690.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.403136 | 131299.00 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.924523 | 76945.67 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.174789 | 80856.08 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.327835 | 83247.42 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.427310 | 84801.72 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.666737 | 708342.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.158138 | 1019767.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.237379 | 904672.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.379474 | 922434.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.565281 | 945660.12 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.023351 | 250364.86 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.227231 | 66050.48 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.043755 | 78808.67 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.073360 | 79271.25 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.173828 | 80841.06 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 21.592703 | 2699087.88 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.329682 | 916210.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.717204 | 1339650.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.214576 | 1276822.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.900190 | 1237523.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.373293 | 162082.70 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.289200 | 98268.75 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.976286 | 46504.47 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.811885 | 59560.70 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.099532 | 64055.19 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.963176 | 1120397.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.924769 | 740596.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.569309 | 571163.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.716944 | 589618.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.749645 | 593705.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.585812 | 196653.31 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.431930 | 225498.91 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.732717 | 198948.70 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.668787 | 197949.80 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.729370 | 198896.41 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.636069 | 1829508.62 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.526437 | 4440804.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 26.392213 | 3299026.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.289013 | 3161126.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.966291 | 3120786.38 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.058198 | 141534.34 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.928503 | 108257.86 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.458308 | 85286.06 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.290561 | 98290.02 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.650443 | 103913.17 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.945722 | 993215.25 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.329734 | 1541216.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.554524 | 1194315.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.655493 | 1206936.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.707129 | 1213391.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.089315 | 188895.55 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.581255 | 102832.11 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.412476 | 68944.94 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.422715 | 69104.92 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.503336 | 70364.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.415313 | 1926914.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.260763 | 907595.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.198627 | 524828.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.215538 | 526942.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.266594 | 533324.25 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.700610 | 182822.03 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.507954 | 70436.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.012480 | 62695.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.054397 | 63349.95 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.018808 | 78418.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.526302 | 1190787.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.496961 | 687120.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.582383 | 197797.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.706354 | 213294.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.767640 | 220955.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.753889 | 183654.52 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.800845 | 153138.20 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.811111 | 28298.61 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.790332 | 27973.94 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.859310 | 29051.72 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.046110 | 2005763.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.088491 | 1636061.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.372611 | 546576.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.573758 | 571719.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.133725 | 516715.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.719082 | 183110.66 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.435288 | 163051.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.045194 | 47581.16 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.537463 | 55272.86 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.888809 | 60762.64 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.487406 | 1310925.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.870845 | 1983855.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.384721 | 298090.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.642382 | 330297.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.573754 | 321719.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.353628 | 239900.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.188055 | 81063.36 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.019018 | 78422.16 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.072308 | 79254.81 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.161975 | 80655.86 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.407167 | 2300895.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.101477 | 1262684.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.094038 | 1011754.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.963284 | 995410.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.948456 | 993557.00 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.685355 | 213833.67 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.260101 | 66564.08 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.154622 | 80540.97 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.901916 | 92217.44 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.068848 | 94825.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.994914 | 1374364.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.277007 | 784625.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.838094 | 479761.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.743438 | 467929.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.710205 | 463775.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.444143 | 210064.73 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.499276 | 85926.19 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.392129 | 115502.02 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.514556 | 117414.94 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.466406 | 116662.59 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.857979 | 2357247.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.190636 | 1523829.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.556521 | 1819565.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.692024 | 1836503.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.977820 | 1747227.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.940264 | 202191.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.689606 | 151400.09 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.094759 | 79605.61 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.194312 | 96786.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.336227 | 99003.55 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.842429 | 1355303.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.230634 | 1028829.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.213094 | 901636.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.248169 | 906021.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.293834 | 911729.25 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.013438 | 250209.97 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.204832 | 96950.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.392743 | 99886.61 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.413792 | 100215.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.026599 | 3253324.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.262389 | 1157798.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.301692 | 1162711.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.093173 | 1136646.62 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.770078 | 246407.47 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.750073 | 89844.89 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.388866 | 99826.03 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.662166 | 104096.34 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.181639 | 1897704.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.345020 | 543127.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.169483 | 521185.37 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.207073 | 525884.12 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.010507 | 234539.17 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.667485 | 104179.45 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.882256 | 107535.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.860366 | 107193.22 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.165489 | 3270686.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.891088 | 1736386.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.789799 | 1723724.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.318730 | 1664841.25 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.640718 | 228761.22 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.919042 | 76860.03 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.924939 | 92577.17 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.173803 | 96465.67 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.990221 | 1873777.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.949421 | 868677.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.941417 | 867677.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.969880 | 871235.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.327307 | 67614.17 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.841000 | 13140.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.023982 | 15999.72 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.067853 | 16685.20 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.184360 | 18505.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.813766 | 226720.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.707010 | 88376.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.758526 | 94815.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.808139 | 101017.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.742576 | 92822.00 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.758199 | 43096.86 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.935346 | 14614.78 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.956392 | 30568.62 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.177711 | 49651.73 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.363498 | 52554.66 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.381368 | 172671.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.855076 | 106884.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.942289 | 117786.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.943902 | 117987.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.873270 | 109158.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.178429 | 65287.95 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.927070 | 14485.47 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.744509 | 11632.95 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.795435 | 12428.67 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.877719 | 13714.36 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.235542 | 279442.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.340372 | 167546.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.830600 | 103825.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.781409 | 97676.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.754118 | 94264.75 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.431448 | 37991.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.907103 | 14173.48 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.654238 | 25847.47 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.000050 | 46875.78 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.195074 | 49923.03 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.060046 | 257505.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.762473 | 95309.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.692794 | 86599.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.806826 | 100853.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.951456 | 118932.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.951712 | 171120.50 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.961117 | 46267.45 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.255309 | 35239.20 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.269496 | 35460.88 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.341670 | 36588.59 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.509116 | 1688639.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.549482 | 568685.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.735986 | 341998.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.739564 | 342445.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.723954 | 340494.25 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.134675 | 158354.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.765689 | 105713.89 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.718915 | 42483.05 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.758780 | 43105.94 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.565275 | 55707.42 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.762537 | 1095317.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.032204 | 629025.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.229424 | 153678.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.409852 | 176231.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.421203 | 177650.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.682319 | 166911.23 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.363208 | 99425.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.172758 | 18324.34 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.078664 | 16854.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.210580 | 18915.31 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.336683 | 1667085.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.264897 | 1408112.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.048059 | 381007.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.244516 | 405564.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.792142 | 349017.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.932096 | 170814.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.716761 | 229949.39 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.127161 | 33236.89 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.000585 | 31259.14 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.012924 | 47076.94 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.588271 | 1073533.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 22.607419 | 2825927.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.735429 | 216928.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.949630 | 243703.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.918050 | 239756.25 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.433871 | 178654.23 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.673915 | 119904.92 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.476760 | 54324.38 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.497549 | 54649.20 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.593698 | 56151.53 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.316923 | 1789615.38 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.750107 | 968763.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.367712 | 920964.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.104010 | 888001.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.805052 | 850631.50 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.052619 | 141447.17 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.139080 | 95923.12 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.292900 | 35826.56 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.174735 | 49605.23 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.421566 | 53461.97 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.652805 | 956600.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.627755 | 703469.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.179345 | 397418.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.329535 | 416191.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.372125 | 421515.62 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.904085 | 186001.33 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.831109 | 122361.08 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.599158 | 56236.84 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.632902 | 56764.09 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.726185 | 58221.64 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.075672 | 1759459.00 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.950912 | 993864.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.551716 | 943964.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.372200 | 921525.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.048065 | 881008.12 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.709297 | 136082.77 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.417619 | 100275.30 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.357611 | 36837.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.200364 | 50005.69 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.537603 | 55275.05 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.897151 | 987143.88 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.760823 | 720102.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.310549 | 413818.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.465769 | 433221.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.474475 | 434309.38 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.342978 | 239734.03 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.163088 | 80673.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.362172 | 68158.94 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.342194 | 67846.78 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.505179 | 70393.42 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.672837 | 2209104.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.759598 | 1219949.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.400804 | 925100.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.491273 | 936409.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.312079 | 914009.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.366660 | 208854.06 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.989075 | 62329.30 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.887774 | 76371.47 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.644837 | 88200.58 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.809835 | 90778.67 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.876686 | 1359585.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.854976 | 481872.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.759577 | 469947.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.703783 | 462972.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.669760 | 458720.00 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.397734 | 224964.59 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.242609 | 160040.77 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.594977 | 71796.52 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.136815 | 95887.73 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.443454 | 69428.97 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.896615 | 2237076.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 28.127305 | 3515913.12 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.357055 | 1169631.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.072635 | 1134079.38 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 8.750293 | 1093786.62 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.094305 | 188973.52 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.777414 | 137147.09 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.590201 | 56096.89 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.649499 | 72648.42 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.757971 | 74343.30 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.248119 | 1281014.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.199616 | 1399952.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.695174 | 586896.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.020882 | 627610.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.687089 | 585886.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 21.049139 | 328892.80 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 17.706973 | 276671.45 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.288187 | 192002.92 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.292325 | 192067.58 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.392823 | 193637.86 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 32.264042 | 4033005.25 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 27.568101 | 3446012.62 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 24.687340 | 3085917.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.596340 | 3074542.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.352545 | 3044068.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.623530 | 212867.66 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.040341 | 203755.33 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.397435 | 84334.92 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.143407 | 95990.73 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.570735 | 102667.73 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.891931 | 2111491.38 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.157643 | 1519705.38 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.362265 | 1170283.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.484754 | 1185594.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.548633 | 1193579.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.796242 | 215566.28 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 12.984759 | 202886.86 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 46.845490 | 731960.78 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 49.401570 | 771899.53 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 48.708226 | 761066.03 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.613944 | 2326743.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 46.132902 | 5766612.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 98.876640 | 12359580.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 112.386746 | 14048343.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 104.104027 | 13013003.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.172037 | 158938.08 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 17.013558 | 265836.84 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 59.469274 | 929207.41 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 64.270996 | 1004234.31 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 64.007314 | 1000114.28 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.791978 | 1223997.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.226759 | 2403344.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 66.795309 | 8349413.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 68.600097 | 8575012.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 66.668933 | 8333616.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 21.127365 | 330115.08 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 22.792457 | 356132.14 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 48.328006 | 755125.09 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 51.129836 | 798903.69 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 51.001256 | 796894.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.776917 | 3472114.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 73.051279 | 9131409.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 153.410115 | 19176264.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 153.643250 | 19205406.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 152.684290 | 19085536.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.118353 | 220599.27 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 26.044846 | 406950.72 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 59.397530 | 928086.41 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 64.261468 | 1004085.44 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 64.860186 | 1013440.41 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.427010 | 1803376.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 24.416847 | 3052105.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 73.828937 | 9228617.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 82.663057 | 10332882.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 78.072809 | 9759101.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.470882 | 904430.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.805255 | 550328.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 211.081264 | 13192579.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 146.421992 | 9151374.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 39.906408 | 2494150.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.092411 | 568275.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 112.467965 | 7029247.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 96.685751 | 6042859.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.023704 | 1481.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002665 | 166.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.024435 | 1527.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002485 | 155.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000140 | 8.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022352 | 1397.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007444 | 465.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.022422 | 1401.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007804 | 487.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000121 | 7.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.023123 | 1445.19 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006803 | 425.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000210 | 13.12 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.023624 | 1476.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.007003 | 437.69 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.020639 | 1289.94 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003707 | 231.69 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020227 | 1264.19 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003577 | 223.56 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 24.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 13.4x faster than the slowest successful cell (`pytorch-cpu`, 11.279 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 18.9x faster than the slowest successful cell (`julia-base`, 7.927 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 20.4x faster than the slowest successful cell (`julia-base`, 7.927 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 15.9x faster than the slowest successful cell (`julia-base`, 7.927 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 7.911 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 7.911 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 17.8x faster than the slowest successful cell (`julia-base`, 7.911 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 7.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 7.223 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 12.7x faster than the slowest successful cell (`julia-base`, 8.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 24.1x faster than the slowest successful cell (`julia-base`, 8.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`julia-base`, 8.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 14.0x faster than the slowest successful cell (`julia-base`, 8.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 4162.6x faster than the slowest successful cell (`julia-base`, 6.048 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 9.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 9.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 5587.6x faster than the slowest successful cell (`julia-base`, 9.236 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x8x8`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.015 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`jax-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=1, shape=`4x2x2`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`jax-cpu`, 0.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 16.0x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x4x4,rhs=1`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 2.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 2.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 2.826 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 88004.6x faster than the slowest successful cell (`julia-base`, 131.391 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 88837.7x faster than the slowest successful cell (`julia-base`, 133.434 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 107389.6x faster than the slowest successful cell (`julia-base`, 154.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 106475.2x faster than the slowest successful cell (`julia-base`, 156.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 157567.1x faster than the slowest successful cell (`julia-base`, 214.606 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 167211.0x faster than the slowest successful cell (`julia-base`, 212.692 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 155.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 175.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 180.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 113.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 184.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 210.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 11541.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 115.4x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10144.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 25.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 179796.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1798.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 178718.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 446.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 186026.0 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1860.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 182237.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 455.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 98544.6 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 985.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 105517.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 263.8x faster than the bound.
