# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/public_api/20261212_140410/run.yaml`
- Timestamp: `2026-12-12T05:04:10.244724+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 4 8`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/evo2-zen5-16c/cpu/public_api/20261212_140410`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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

- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261212_140410/cpu_public_api_t4_20261212_140410.csv`
- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261212_140410/cpu_public_api_t8_20261212_140410.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 0.934 ± 0.005 | - | 0.931 ± 0.008 | 1.436 ± 0.009 | 1.175 ± 0.045 | 1.258 ± 0.090 | - |
| cpu/complex | `cholesky` | c64 | 8 | `448x448` | 0.792 ± 0.005 | - | 0.768 ± 0.003 | 0.776 ± 0.005 | 1.455 ± 0.041 | 0.964 ± 0.030 | - |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 17.576 ± 0.265 | - | 17.287 ± 0.201 | 16.515 ± 0.117 | 17.091 ± 0.423 | 65.955 ± 0.416 | 31.444 ± 3.705 |
| cpu/complex | `conj` | c64 | 8 | `16777216` | 11.438 ± 0.152 | - | 11.451 ± 0.132 | 11.483 ± 0.241 | 17.520 ± 0.242 | 66.013 ± 0.672 | 27.032 ± 1.562 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 17.212 ± 0.312 | - | 17.358 ± 0.331 | 16.897 ± 0.159 | 16.787 ± 0.401 | 76.405 ± 0.116 | 27.725 ± 0.420 |
| cpu/complex | `div` | c64 | 8 | `8388608` | 9.496 ± 0.226 | - | 9.531 ± 0.189 | 9.376 ± 0.054 | 15.152 ± 0.151 | 75.017 ± 0.678 | 18.343 ± 0.444 |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 6.272 ± 0.004 | - | 6.282 ± 0.016 | 17.714 ± 0.037 | 16.323 ± 0.142 | 7.933 ± 0.423 | - |
| cpu/complex | `dot_general` | c64 | 8 | `640x640` | 3.221 ± 0.023 | - | 3.208 ± 0.020 | 6.670 ± 0.021 | 8.323 ± 0.191 | 4.242 ± 2.317 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 6.282 ± 0.014 | - | unsupported | 17.827 ± 0.032 | 16.764 ± 0.667 | 7.968 ± 0.425 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 8 | `640x640` | 3.213 ± 0.018 | - | unsupported | 6.814 ± 0.017 | 8.910 ± 0.367 | 4.314 ± 0.336 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 5.672 ± 0.022 | - | 5.706 ± 0.009 | 8.974 ± 0.008 | 10.805 ± 0.029 | 10.997 ± 0.029 | - |
| cpu/complex | `eig` | c64 | 8 | `112x112` | 5.797 ± 0.019 | - | 5.810 ± 0.010 | 8.654 ± 0.020 | 11.503 ± 1.515 | 10.929 ± 0.022 | - |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 17.670 ± 0.018 | - | 17.698 ± 0.013 | 22.261 ± 0.145 | 18.244 ± 0.143 | 55.711 ± 2.829 | 17.554 ± 0.973 |
| cpu/complex | `exp` | c64 | 8 | `4194304` | 8.848 ± 0.025 | - | 8.841 ± 0.019 | 11.705 ± 0.136 | 18.576 ± 0.165 | 55.953 ± 3.418 | 11.793 ± 1.428 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 22.619 ± 0.026 | - | 22.660 ± 0.030 | 29.401 ± 0.138 | 33.747 ± 0.195 | 101.351 ± 0.871 | 28.943 ± 0.930 |
| cpu/complex | `log` | c64 | 8 | `4194304` | 11.377 ± 0.019 | - | 11.393 ± 0.020 | 15.296 ± 0.244 | 17.433 ± 0.141 | 98.585 ± 0.777 | 17.884 ± 0.822 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 10.813 ± 0.311 | - | 10.475 ± 0.126 | 11.040 ± 0.165 | 11.445 ± 0.250 | 37.017 ± 0.089 | 18.314 ± 0.429 |
| cpu/complex | `mul` | c64 | 8 | `8388608` | 8.145 ± 0.080 | - | 8.146 ± 0.114 | 8.034 ± 0.115 | 11.076 ± 0.070 | 35.236 ± 0.171 | 14.485 ± 1.109 |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.385 ± 0.004 | - | 3.991 ± 0.011 | 4.353 ± 0.020 | 1.696 ± 0.210 | 4.247 ± 0.007 | - |
| cpu/complex | `norm_fro` | c64 | 8 | `2048x1536` | 0.705 ± 0.005 | - | 2.069 ± 0.008 | 2.110 ± 0.050 | 1.776 ± 0.517 | 4.256 ± 0.013 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 1.707 ± 0.010 | - | 1.711 ± 0.013 | 3.758 ± 0.022 | 4.232 ± 0.038 | 4.837 ± 0.216 | - |
| cpu/complex | `qr` | c64 | 8 | `256x256` | 1.405 ± 0.009 | - | 1.377 ± 0.008 | 3.025 ± 0.015 | 6.209 ± 0.973 | 4.387 ± 0.089 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 1.350 ± 0.005 | - | 1.283 ± 0.031 | 1.817 ± 0.010 | 1.672 ± 0.031 | 1.538 ± 0.020 | - |
| cpu/complex | `solve` | c64 | 8 | `384x384,rhs=8` | 1.092 ± 0.010 | - | 1.011 ± 0.018 | 1.343 ± 0.012 | 1.919 ± 0.075 | 1.117 ± 0.039 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 3.913 ± 0.015 | - | 3.916 ± 0.013 | 3.298 ± 0.028 | 3.334 ± 0.051 | 3.188 ± 0.207 | - |
| cpu/complex | `svd` | c64 | 8 | `160x160` | 3.905 ± 0.012 | - | 3.903 ± 0.025 | 2.605 ± 0.034 | 3.275 ± 0.028 | 3.069 ± 0.038 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 6.280 ± 0.011 | - | 6.258 ± 0.020 | 17.720 ± 0.031 | 16.351 ± 0.127 | 7.525 ± 0.053 | - |
| cpu/complex | `tensordot` | c64 | 8 | `640x640` | 3.215 ± 0.017 | - | 3.200 ± 0.020 | 6.699 ± 0.012 | 8.338 ± 0.417 | 3.925 ± 0.034 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 6.219 ± 0.008 | - | unsupported | 17.892 ± 0.020 | 13.214 ± 0.252 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 8 | `1024x1024` | 3.183 ± 0.012 | - | unsupported | 10.050 ± 0.035 | 7.153 ± 0.102 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 16.407 ± 0.131 | - | 16.274 ± 0.319 | 16.143 ± 0.097 | 18.471 ± 0.217 | 71.094 ± 0.910 | 39.980 ± 1.275 |
| cpu/elementwise_reduction | `abs` | f64 | 8 | `33554432` | 11.365 ± 0.096 | - | 11.244 ± 0.084 | 11.586 ± 0.198 | 18.748 ± 0.283 | 65.919 ± 1.655 | 24.657 ± 1.174 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 20.496 ± 0.473 | - | 20.240 ± 0.078 | 20.666 ± 0.281 | 22.119 ± 0.224 | 69.254 ± 0.479 | 47.278 ± 1.774 |
| cpu/elementwise_reduction | `add` | f64 | 8 | `33554432` | 15.954 ± 0.164 | - | 15.855 ± 0.095 | 16.086 ± 0.071 | 23.507 ± 1.259 | 71.487 ± 2.026 | 29.079 ± 1.698 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 3.954 ± 0.040 | - | 11.925 ± 0.066 | 13.656 ± 0.173 | 9.717 ± 0.253 | 55.497 ± 3.894 | 15.304 ± 4.975 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 8 | `4194304` | 3.321 ± 0.077 | - | 6.799 ± 0.073 | 8.752 ± 0.418 | 10.213 ± 0.136 | 56.418 ± 3.939 | 8.087 ± 5.256 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 4.175 ± 0.012 | - | 4.431 ± 0.339 | 6.542 ± 0.064 | 7.015 ± 0.133 | 16.858 ± 4.360 | 10.615 ± 5.376 |
| cpu/elementwise_reduction | `clamp` | f64 | 8 | `8388608` | 4.141 ± 0.020 | - | 4.366 ± 0.113 | 5.334 ± 0.104 | 7.180 ± 0.193 | 17.665 ± 5.075 | 7.170 ± 5.201 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 9.330 ± 0.070 | - | 9.368 ± 0.151 | 11.591 ± 0.135 | 11.660 ± 0.178 | 15.366 ± 0.097 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 8 | `33554432` | 9.459 ± 0.130 | - | 9.505 ± 0.126 | 10.173 ± 0.158 | 11.766 ± 0.230 | 15.448 ± 0.047 | - |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 3.024 ± 0.005 | - | 3.069 ± 0.011 | 12.116 ± 0.207 | 25.752 ± 0.150 | 48.631 ± 4.132 | 13.552 ± 6.912 |
| cpu/elementwise_reduction | `cos` | f64 | 8 | `8388608` | 1.806 ± 0.030 | - | 1.820 ± 0.453 | 6.471 ± 0.113 | 26.077 ± 0.229 | 53.479 ± 4.953 | 8.238 ± 7.711 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 20.074 ± 0.041 | - | 19.943 ± 0.075 | 20.183 ± 0.123 | 21.936 ± 0.365 | 81.642 ± 2.691 | 44.907 ± 0.232 |
| cpu/elementwise_reduction | `div` | f64 | 8 | `33554432` | 15.934 ± 0.136 | - | 15.888 ± 0.081 | 16.054 ± 0.089 | 22.031 ± 0.169 | 75.148 ± 0.930 | 28.931 ± 1.016 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 1.879 ± 0.089 | - | 1.905 ± 0.344 | 8.709 ± 0.307 | 5.542 ± 0.193 | 39.818 ± 5.780 | 13.383 ± 7.588 |
| cpu/elementwise_reduction | `exp` | f64 | 8 | `8388608` | 1.804 ± 0.016 | - | 1.893 ± 0.017 | 4.901 ± 0.462 | 5.725 ± 0.210 | 40.350 ± 6.860 | 7.905 ± 6.708 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 2.275 ± 0.018 | - | 2.271 ± 0.005 | 3.882 ± 0.119 | 3.604 ± 0.077 | 24.800 ± 4.228 | 7.259 ± 4.722 |
| cpu/elementwise_reduction | `expm1` | f64 | 8 | `4194304` | 1.150 ± 0.018 | - | 1.139 ± 0.005 | 2.071 ± 0.080 | 3.575 ± 0.114 | 25.209 ± 4.584 | 3.930 ± 6.449 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 2.991 ± 0.012 | - | 3.037 ± 0.009 | 9.922 ± 0.133 | 12.270 ± 0.118 | 50.485 ± 5.402 | 14.261 ± 5.653 |
| cpu/elementwise_reduction | `log` | f64 | 8 | `8388608` | 1.809 ± 0.437 | - | 1.857 ± 0.345 | 5.281 ± 0.067 | 12.359 ± 0.245 | 50.690 ± 6.228 | 7.533 ± 7.624 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 1.581 ± 0.009 | - | 1.579 ± 0.006 | 3.832 ± 0.117 | 6.297 ± 0.057 | 29.590 ± 4.155 | 9.568 ± 5.480 |
| cpu/elementwise_reduction | `log1p` | f64 | 8 | `4194304` | 0.807 ± 0.063 | - | 0.868 ± 0.083 | 2.029 ± 0.137 | 6.130 ± 0.132 | 29.991 ± 4.897 | 4.908 ± 7.471 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.097 ± 0.001 | 0.111 ± 0.001 | unsupported | unsupported | 0.103 ± 0.005 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 8 | `1024x64` | 0.093 ± 0.001 | 0.110 ± 0.001 | unsupported | unsupported | 0.148 ± 0.003 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 20.686 ± 0.102 | - | 20.532 ± 0.147 | 20.705 ± 0.206 | 22.111 ± 0.204 | 80.262 ± 0.310 | 46.555 ± 1.114 |
| cpu/elementwise_reduction | `maximum` | f64 | 8 | `33554432` | 15.997 ± 0.114 | - | 15.879 ± 0.087 | 15.979 ± 0.077 | 22.620 ± 0.257 | 76.024 ± 0.943 | 28.964 ± 0.820 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 20.695 ± 0.153 | - | 20.543 ± 0.140 | 20.821 ± 0.200 | 22.017 ± 0.250 | 79.579 ± 0.803 | 46.716 ± 0.803 |
| cpu/elementwise_reduction | `minimum` | f64 | 8 | `33554432` | 16.070 ± 0.093 | - | 15.957 ± 0.116 | 16.069 ± 0.103 | 22.692 ± 0.208 | 75.916 ± 1.356 | 29.265 ± 0.525 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 20.404 ± 0.332 | - | 20.466 ± 0.273 | 20.396 ± 0.136 | 22.192 ± 0.245 | 79.469 ± 2.604 | 44.915 ± 1.748 |
| cpu/elementwise_reduction | `mul` | f64 | 8 | `33554432` | 16.002 ± 0.140 | - | 15.829 ± 0.073 | 16.105 ± 0.084 | 22.270 ± 0.190 | 73.974 ± 2.273 | 29.270 ± 0.441 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 16.383 ± 0.178 | - | 16.346 ± 0.325 | 16.296 ± 0.237 | 18.442 ± 0.190 | 71.028 ± 1.613 | 39.803 ± 0.253 |
| cpu/elementwise_reduction | `neg` | f64 | 8 | `33554432` | 11.388 ± 0.130 | - | 11.244 ± 0.087 | 11.473 ± 0.182 | 18.676 ± 0.216 | 66.071 ± 2.163 | 24.563 ± 1.083 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 12.346 ± 0.016 | - | 12.325 ± 0.016 | 7.615 ± 0.142 | 14.489 ± 0.271 | 125.050 ± 5.143 | 22.222 ± 5.988 |
| cpu/elementwise_reduction | `pow` | f64 | 8 | `4194304` | 6.210 ± 0.016 | - | 6.298 ± 0.017 | 3.999 ± 0.262 | 14.839 ± 0.164 | 124.912 ± 5.165 | 11.631 ± 5.875 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 4.280 ± 0.026 | - | 4.274 ± 0.035 | 4.224 ± 0.013 | 16.973 ± 0.015 | 11.445 ± 0.299 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 8 | `8192x4096` | 4.256 ± 0.036 | - | 4.243 ± 0.010 | 4.133 ± 0.010 | 16.949 ± 0.025 | 11.526 ± 0.194 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.504 ± 0.014 | - | 0.507 ± 0.027 | 8.231 ± 0.059 | 0.462 ± 0.021 | 1.124 ± 0.131 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 8 | `2048x2048` | 0.253 ± 0.003 | - | 0.259 ± 0.012 | 5.639 ± 0.029 | 0.452 ± 0.063 | 1.214 ± 0.067 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.460 ± 0.009 | - | 0.471 ± 0.007 | 0.787 ± 0.012 | 1.171 ± 0.040 | 0.622 ± 0.036 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 8 | `2048x2048` | 0.332 ± 0.003 | - | 0.273 ± 0.005 | 0.397 ± 0.008 | 1.180 ± 0.037 | 0.594 ± 0.020 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 4.314 ± 0.028 | - | 4.296 ± 0.032 | 4.221 ± 0.007 | 16.952 ± 0.028 | 12.489 ± 0.075 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 8 | `8192x4096` | 4.251 ± 0.019 | - | 4.243 ± 0.019 | 4.118 ± 0.006 | 16.999 ± 0.032 | 12.656 ± 0.050 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.483 ± 0.024 | - | 0.522 ± 0.066 | 8.177 ± 0.144 | 0.485 ± 0.056 | 1.109 ± 0.084 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 8 | `2048x2048` | 0.237 ± 0.004 | - | 0.240 ± 0.006 | 6.321 ± 0.025 | 0.531 ± 0.030 | 1.121 ± 0.127 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 2.525 ± 0.039 | - | 2.583 ± 0.022 | 2.915 ± 0.014 | 4.541 ± 0.103 | 4.537 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 8 | `4096x4096` | 2.091 ± 0.011 | - | 2.134 ± 0.026 | 1.941 ± 0.016 | 4.549 ± 0.093 | 4.500 ± 0.042 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 4.925 ± 0.011 | - | 4.945 ± 0.014 | 4.135 ± 0.019 | 8.680 ± 0.037 | 7.046 ± 0.195 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 8 | `8192x4096` | 4.673 ± 0.004 | - | 4.691 ± 0.003 | 4.204 ± 0.028 | 8.635 ± 0.038 | 7.096 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.178 ± 0.008 | - | 0.170 ± 0.005 | 0.684 ± 0.025 | 0.428 ± 0.045 | 0.590 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 8 | `2048x2048` | 0.094 ± 0.005 | - | 0.099 ± 0.004 | 0.570 ± 0.005 | 0.442 ± 0.074 | 0.611 ± 0.045 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.413 ± 0.006 | - | 0.415 ± 0.006 | 0.168 ± 0.008 | 0.368 ± 0.064 | 0.569 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 8 | `2048x2048` | 0.239 ± 0.004 | - | 0.240 ± 0.004 | 0.096 ± 0.009 | 0.367 ± 0.050 | 0.591 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 4.932 ± 0.016 | - | 4.949 ± 0.012 | 4.165 ± 0.022 | 6.023 ± 0.093 | 6.662 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 8 | `8192x4096` | 4.676 ± 0.004 | - | 4.687 ± 0.003 | 4.238 ± 0.032 | 5.982 ± 0.421 | 7.219 ± 0.110 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.181 ± 0.007 | - | 0.174 ± 0.015 | 0.647 ± 0.010 | 0.454 ± 0.054 | 0.656 ± 0.072 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 8 | `2048x2048` | 0.089 ± 0.005 | - | 0.098 ± 0.004 | 0.431 ± 0.006 | 0.426 ± 0.059 | 0.573 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.410 ± 0.008 | - | 0.413 ± 0.006 | 0.181 ± 0.014 | 0.329 ± 0.032 | 0.577 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 8 | `2048x2048` | 0.240 ± 0.003 | - | 0.246 ± 0.004 | 0.093 ± 0.003 | 0.304 ± 0.045 | 0.591 ± 0.048 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.172 ± 0.002 | 0.166 ± 0.002 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 8 | `2048x2048` | 0.088 ± 0.001 | 0.085 ± 0.004 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 10.084 ± 0.112 | - | 8.666 ± 0.463 | 11.925 ± 0.177 | 14.175 ± 0.583 | 46.655 ± 5.040 | 14.326 ± 5.456 |
| cpu/elementwise_reduction | `rem` | f64 | 8 | `8388608` | 5.240 ± 0.167 | - | 4.572 ± 0.019 | 6.391 ± 0.157 | 14.073 ± 0.593 | 47.116 ± 4.158 | 7.740 ± 7.112 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 17.269 ± 0.063 | - | 17.243 ± 0.189 | 21.311 ± 0.158 | 34.728 ± 0.286 | 186.298 ± 1.599 | 60.760 ± 1.967 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 8 | `33554432` | 11.141 ± 0.050 | - | 11.085 ± 0.107 | 12.427 ± 0.164 | 34.314 ± 0.363 | 183.847 ± 0.267 | 35.208 ± 3.121 |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 21.660 ± 0.097 | - | 21.511 ± 0.111 | 24.999 ± 0.252 | 23.379 ± 0.269 | 82.010 ± 0.800 | - |
| cpu/elementwise_reduction | `select` | f64 | 8 | `33554432` | 17.575 ± 0.085 | - | 17.510 ± 0.082 | 17.182 ± 0.143 | 24.142 ± 0.189 | 75.041 ± 1.337 | - |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 17.022 ± 0.064 | - | 16.905 ± 0.055 | 18.079 ± 0.176 | 18.801 ± 0.269 | 67.101 ± 2.974 | 39.804 ± 0.452 |
| cpu/elementwise_reduction | `sign` | f64 | 8 | `33554432` | 11.531 ± 0.099 | - | 11.482 ± 0.128 | 11.978 ± 0.118 | 19.245 ± 0.253 | 67.249 ± 2.029 | 25.361 ± 0.960 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 2.267 ± 0.008 | - | 2.307 ± 0.234 | 12.846 ± 0.283 | 25.592 ± 0.119 | 46.858 ± 4.208 | 13.164 ± 5.296 |
| cpu/elementwise_reduction | `sin` | f64 | 8 | `8388608` | 1.802 ± 0.017 | - | 1.805 ± 0.215 | 6.623 ± 0.129 | 25.878 ± 0.262 | 50.565 ± 3.993 | 12.071 ± 6.763 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 16.597 ± 0.111 | - | 16.464 ± 0.099 | 31.602 ± 0.183 | 18.365 ± 0.219 | 138.414 ± 0.512 | 51.639 ± 0.297 |
| cpu/elementwise_reduction | `sqrt` | f64 | 8 | `33554432` | 11.129 ± 0.081 | - | 11.062 ± 0.045 | 16.970 ± 0.153 | 18.396 ± 0.170 | 139.519 ± 0.235 | 29.506 ± 1.138 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 20.453 ± 0.286 | - | 20.498 ± 0.178 | 20.763 ± 0.180 | 22.214 ± 0.223 | 76.648 ± 2.713 | 44.105 ± 0.982 |
| cpu/elementwise_reduction | `sub` | f64 | 8 | `33554432` | 16.003 ± 0.101 | - | 15.968 ± 0.097 | 16.072 ± 0.111 | 22.237 ± 0.249 | 73.141 ± 1.521 | 29.203 ± 0.867 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 5.441 ± 0.006 | - | 5.453 ± 0.012 | 16.390 ± 0.630 | 5.397 ± 0.139 | 54.838 ± 5.916 | 16.050 ± 7.082 |
| cpu/elementwise_reduction | `tanh` | f64 | 8 | `8388608` | 2.724 ± 0.029 | - | 2.741 ± 0.022 | 8.758 ± 0.198 | 5.644 ± 0.349 | 54.804 ± 6.295 | 8.147 ± 7.808 |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 21.577 ± 0.101 | 20.964 ± 0.090 | unsupported | 24.757 ± 0.194 | 23.591 ± 0.169 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 8 | `33554432` | 17.420 ± 0.062 | 17.280 ± 0.030 | unsupported | 17.070 ± 0.173 | 24.075 ± 0.191 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.161 ± 0.006 | - | 0.158 ± 0.015 | 0.155 ± 0.006 | 0.642 ± 0.121 | 3.475 ± 1.620 | - |
| cpu/indexing_layout | `concatenate` | f64 | 8 | `1048576+1048576` | 0.092 ± 0.011 | - | 0.110 ± 0.023 | 0.078 ± 0.006 | 0.639 ± 0.152 | 3.404 ± 1.618 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.162 ± 0.006 | - | 0.165 ± 0.012 | 0.147 ± 0.011 | 0.210 ± 0.063 | 0.789 ± 0.212 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 8 | `4194304 -> 2097152` | 0.091 ± 0.007 | - | 0.098 ± 0.002 | 0.071 ± 0.005 | 0.182 ± 0.039 | 3.545 ± 1.593 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.292 ± 0.014 | - | unsupported | 0.276 ± 0.018 | 0.625 ± 0.107 | 3.963 ± 1.262 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 8 | `2097152` | 0.219 ± 0.032 | - | unsupported | 0.186 ± 0.027 | 0.547 ± 0.056 | 4.057 ± 2.576 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.127 ± 0.002 | - | 0.150 ± 0.003 | 0.143 ± 0.004 | 0.100 ± 0.032 | 0.641 ± 0.161 | - |
| cpu/indexing_layout | `gather` | f64 | 8 | `262144` | 0.069 ± 0.001 | - | 0.083 ± 0.002 | 0.071 ± 0.001 | 0.134 ± 0.031 | 0.634 ± 0.359 | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.163 ± 0.008 | - | 0.163 ± 0.004 | 0.236 ± 0.008 | 0.230 ± 0.018 | - | - |
| cpu/indexing_layout | `pad` | f64 | 8 | `2097152` | 0.081 ± 0.007 | - | 0.094 ± 0.009 | 0.121 ± 0.007 | 0.245 ± 0.037 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.152 ± 0.005 | - | 0.150 ± 0.012 | 0.149 ± 0.004 | 0.157 ± 0.031 | 2.723 ± 3.506 | - |
| cpu/indexing_layout | `reverse` | f64 | 8 | `2097152` | 0.085 ± 0.013 | - | 0.096 ± 0.009 | 0.080 ± 0.009 | 0.166 ± 0.047 | 2.299 ± 3.673 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.664 ± 0.005 | - | 0.687 ± 0.003 | 0.249 ± 0.002 | 0.346 ± 0.086 | 0.299 ± 0.471 | - |
| cpu/indexing_layout | `scatter` | f64 | 8 | `262144` | 0.669 ± 0.004 | - | 0.684 ± 0.003 | 0.265 ± 0.004 | 0.324 ± 0.033 | 0.286 ± 0.018 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.498 ± 0.010 | - | 0.002 ± 0.000 | 0.420 ± 0.028 | 0.728 ± 0.132 | 5.159 ± 2.340 | - |
| cpu/indexing_layout | `slice` | f64 | 8 | `4194304 -> 2096128` | 0.358 ± 0.046 | - | 0.002 ± 0.000 | 0.298 ± 0.033 | 0.677 ± 0.152 | 5.159 ± 2.518 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.068 ± 0.000 | - | 0.071 ± 0.000 | 0.036 ± 0.000 | 0.094 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.121 ± 0.000 | - | 0.125 ± 0.001 | 0.055 ± 0.000 | 0.116 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.067 ± 0.000 | - | 0.073 ± 0.000 | 0.173 ± 0.000 | 0.300 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.040 ± 0.000 | - | 0.040 ± 0.001 | 0.109 ± 0.003 | 0.119 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.075 ± 0.000 | - | 0.069 ± 0.001 | 0.792 ± 0.002 | 0.373 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1024x2x2` | 0.069 ± 0.000 | - | 0.071 ± 0.000 | 0.032 ± 0.000 | 0.086 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1024x4x4` | 0.121 ± 0.001 | - | 0.124 ± 0.000 | 0.050 ± 0.000 | 0.127 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1024x8x8` | 0.039 ± 0.000 | - | 0.038 ± 0.000 | 0.163 ± 0.001 | 0.272 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1x128x128` | 0.038 ± 0.001 | - | 0.035 ± 0.000 | 0.099 ± 0.005 | 0.086 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `8x128x128` | 0.041 ± 0.000 | - | 0.043 ± 0.000 | 0.730 ± 0.004 | 0.334 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `8x32x32` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 8 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.115 ± 0.001 | - | 0.118 ± 0.001 | 0.576 ± 0.007 | 0.760 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.542 ± 0.003 | - | 0.541 ± 0.003 | 1.994 ± 0.002 | 2.525 ± 0.857 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.660 ± 0.005 | - | 1.659 ± 0.011 | 6.114 ± 0.007 | 5.572 ± 0.394 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.613 ± 0.006 | - | 1.637 ± 0.031 | 1.278 ± 0.013 | 2.198 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.092 ± 0.001 | - | 0.093 ± 0.001 | 0.103 ± 0.001 | 0.137 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.021 ± 0.001 | - | 0.022 ± 0.000 | 0.023 ± 0.000 | 0.058 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.029 ± 0.000 | 0.042 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 3.274 ± 0.004 | - | 3.257 ± 0.005 | 9.924 ± 0.013 | 10.200 ± 1.940 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.190 ± 0.002 | - | 0.190 ± 0.000 | 0.793 ± 0.002 | 0.563 ± 0.132 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.021 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.053 ± 0.000 | - | 0.055 ± 0.000 | 0.052 ± 0.000 | 0.097 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1024x2x2` | 0.061 ± 0.001 | - | 0.062 ± 0.001 | 0.576 ± 0.004 | 0.775 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1024x4x4` | 0.270 ± 0.003 | - | 0.271 ± 0.004 | 2.006 ± 0.002 | 2.511 ± 0.963 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1024x8x8` | 0.831 ± 0.003 | - | 0.834 ± 0.002 | 6.147 ± 0.004 | 7.459 ± 0.861 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1x128x128` | 1.612 ± 0.005 | - | 1.627 ± 0.035 | 1.073 ± 0.012 | 3.129 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1x32x32` | 0.091 ± 0.001 | - | 0.092 ± 0.000 | 0.104 ± 0.001 | 0.159 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `3x8x8` | 0.021 ± 0.001 | - | 0.022 ± 0.000 | 0.023 ± 0.000 | 0.043 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.029 ± 0.000 | 0.051 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `8x128x128` | 1.659 ± 0.004 | - | 1.650 ± 0.006 | 8.268 ± 0.013 | 6.831 ± 1.333 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `8x32x32` | 0.099 ± 0.000 | - | 0.101 ± 0.001 | 0.798 ± 0.002 | 0.572 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 8 | `8x8x8` | 0.053 ± 0.000 | - | 0.054 ± 0.000 | 0.053 ± 0.000 | 0.094 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.380 ± 0.005 | - | 0.381 ± 0.002 | 0.333 ± 0.003 | 0.301 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.469 ± 0.002 | - | 0.471 ± 0.002 | 1.721 ± 0.005 | 1.205 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.493 ± 0.010 | - | 1.498 ± 0.007 | 5.234 ± 0.006 | 1.978 ± 0.590 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.271 ± 0.009 | - | 1.269 ± 0.009 | 0.731 ± 0.010 | 1.202 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.075 ± 0.003 | - | 0.075 ± 0.000 | 0.073 ± 0.001 | 0.091 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 2.545 ± 0.005 | - | 2.540 ± 0.006 | 5.593 ± 0.023 | 5.308 ± 0.226 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.155 ± 0.001 | - | 0.157 ± 0.001 | 0.555 ± 0.002 | 0.264 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.049 ± 0.000 | 0.045 ± 0.000 | 0.067 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1024x2x2` | 0.377 ± 0.002 | - | 0.379 ± 0.002 | 0.356 ± 0.002 | 0.309 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1024x4x4` | 0.238 ± 0.002 | - | 0.240 ± 0.003 | 1.732 ± 0.003 | 1.227 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1024x8x8` | 0.752 ± 0.002 | - | 0.756 ± 0.004 | 5.278 ± 0.012 | 2.481 ± 0.787 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1x128x128` | 1.263 ± 0.004 | - | 1.265 ± 0.010 | 0.707 ± 0.010 | 1.301 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1x32x32` | 0.074 ± 0.003 | - | 0.077 ± 0.001 | 0.074 ± 0.002 | 0.098 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `4x8x8` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | 0.025 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `8x128x128` | 1.490 ± 0.012 | - | 1.312 ± 0.006 | 5.400 ± 0.009 | 3.994 ± 0.329 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `8x32x32` | 0.081 ± 0.001 | - | 0.082 ± 0.001 | 0.563 ± 0.003 | 0.396 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `8x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 8 | `8x8x8` | 0.047 ± 0.000 | - | 0.049 ± 0.000 | 0.045 ± 0.000 | 0.056 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.266 ± 0.002 | - | 0.263 ± 0.002 | 0.177 ± 0.001 | 0.300 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.378 ± 0.004 | - | 0.380 ± 0.685 | 0.881 ± 0.001 | 1.178 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.189 ± 0.003 | - | 1.197 ± 0.006 | 2.753 ± 0.003 | 3.022 ± 1.291 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.826 ± 0.010 | - | 0.823 ± 0.006 | 0.496 ± 0.004 | 1.399 ± 0.330 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.059 ± 0.002 | - | 0.060 ± 0.000 | 0.035 ± 0.000 | 0.095 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.017 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.654 ± 0.011 | - | 1.657 ± 0.011 | 3.802 ± 0.006 | 5.174 ± 0.400 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.120 ± 0.001 | - | 0.121 ± 0.000 | 0.227 ± 0.000 | 0.311 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.027 ± 0.000 | 0.067 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1024x2x2` | 0.267 ± 0.004 | - | 0.268 ± 0.002 | 0.176 ± 0.001 | 0.301 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1024x4x4` | 0.190 ± 0.001 | - | 0.192 ± 0.001 | 0.881 ± 0.001 | 1.274 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1024x8x8` | 0.595 ± 0.002 | - | 0.599 ± 0.002 | 2.754 ± 0.006 | 3.369 ± 0.748 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1x128x128` | 0.823 ± 0.017 | - | 0.822 ± 0.010 | 0.520 ± 0.003 | 1.258 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1x32x32` | 0.058 ± 0.004 | - | 0.059 ± 0.000 | 0.034 ± 0.000 | 0.095 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `3x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `4x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | 0.017 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `8x128x128` | 0.838 ± 0.007 | - | 0.839 ± 0.005 | 4.011 ± 0.012 | 3.836 ± 0.882 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `8x32x32` | 0.063 ± 0.000 | - | 0.064 ± 0.000 | 0.228 ± 0.000 | 0.318 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 8 | `8x8x8` | 0.038 ± 0.001 | - | 0.040 ± 0.000 | 0.027 ± 0.000 | 0.065 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.107 ± 0.000 | - | 0.108 ± 0.000 | 0.074 ± 0.001 | 0.107 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.201 ± 0.003 | - | 0.201 ± 0.003 | 0.110 ± 0.001 | 0.168 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.162 ± 0.001 | - | 0.164 ± 0.004 | 0.180 ± 0.001 | 0.406 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.111 ± 0.002 | - | 0.110 ± 0.003 | 0.134 ± 0.004 | 0.174 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.224 ± 0.003 | - | 0.223 ± 0.009 | 0.296 ± 0.002 | 0.552 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.033 ± 0.000 | 0.084 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1024x2x2` | 0.106 ± 0.001 | - | 0.107 ± 0.000 | 0.064 ± 0.000 | 0.122 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1024x4x4` | 0.198 ± 0.002 | - | 0.201 ± 0.002 | 0.097 ± 0.001 | 0.171 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1024x8x8` | 0.086 ± 0.001 | - | 0.086 ± 0.001 | 0.145 ± 0.001 | 0.674 ± 0.276 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1x128x128` | 0.100 ± 0.002 | - | 0.110 ± 0.003 | 0.136 ± 0.001 | 0.147 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1x64x24` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `8x128x128` | 0.115 ± 0.003 | - | 0.119 ± 0.007 | 0.208 ± 0.003 | 0.446 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `8x32x32` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.000 | 0.108 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 8 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.213 ± 0.002 | - | 0.214 ± 0.002 | 0.139 ± 0.000 | 0.225 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.146 ± 0.001 | - | 0.147 ± 0.001 | 0.416 ± 0.002 | 0.661 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.435 ± 0.003 | - | 0.437 ± 0.005 | 1.087 ± 0.006 | 0.899 ± 0.111 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.322 ± 0.003 | - | 0.321 ± 0.003 | 0.323 ± 0.005 | 0.546 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.021 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.025 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 0.650 ± 0.004 | - | 0.657 ± 0.017 | 2.380 ± 0.007 | 6.728 ± 0.157 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.050 ± 0.000 | - | 0.052 ± 0.000 | 0.138 ± 0.000 | 0.159 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1024x2x2` | 0.214 ± 0.003 | - | 0.215 ± 0.001 | 0.135 ± 0.000 | 0.226 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1024x4x4` | 0.078 ± 0.000 | - | 0.079 ± 0.001 | 0.410 ± 0.003 | 0.663 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1024x8x8` | 0.227 ± 0.002 | - | 0.226 ± 0.003 | 1.080 ± 0.004 | 0.698 ± 0.068 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1x128x128` | 0.321 ± 0.003 | - | 0.324 ± 0.010 | 0.286 ± 0.006 | 0.594 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1x32x32` | 0.024 ± 0.000 | - | 0.026 ± 0.000 | 0.023 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1x64x24` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.026 ± 0.000 | 0.033 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `4x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `8x128x128` | 0.370 ± 0.005 | - | 0.365 ± 0.024 | 2.108 ± 0.012 | 5.706 ± 0.325 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `8x32x32` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | 0.134 ± 0.001 | 0.116 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `8x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 8 | `8x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.145 ± 0.004 | - | 0.115 ± 0.000 | 0.055 ± 0.001 | 0.240 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.061 ± 0.000 | - | 0.090 ± 0.001 | 0.076 ± 0.000 | 0.345 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.150 ± 0.001 | - | 0.181 ± 0.011 | 0.220 ± 0.001 | 0.921 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.069 ± 0.001 | - | 0.075 ± 0.004 | 0.117 ± 0.001 | 0.118 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.142 ± 0.001 | - | 0.168 ± 0.004 | 0.267 ± 0.002 | 0.653 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.016 ± 0.000 | - | 0.023 ± 0.000 | 0.033 ± 0.000 | 0.085 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.000 | 0.015 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1024x2x2,rhs=1` | 0.144 ± 0.001 | - | 0.116 ± 0.001 | 0.052 ± 0.000 | 0.261 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1024x4x4,rhs=1` | 0.036 ± 0.001 | - | 0.055 ± 0.001 | 0.072 ± 0.000 | 0.352 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1024x8x8,rhs=1` | 0.083 ± 0.002 | - | 0.107 ± 0.004 | 0.197 ± 0.001 | 0.936 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1x128x128,rhs=1` | 0.069 ± 0.001 | - | 0.073 ± 0.005 | 0.116 ± 0.001 | 0.117 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `8x128x128,rhs=1` | 0.078 ± 0.001 | - | 0.114 ± 0.003 | 0.185 ± 0.001 | 0.493 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `8x32x32,rhs=1` | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.028 ± 0.000 | 0.090 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 8 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.282 ± 0.002 | - | 0.283 ± 0.002 | 1.271 ± 0.012 | 1.741 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 0.913 ± 0.001 | - | 0.917 ± 0.006 | 4.609 ± 0.009 | 1.593 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 2.823 ± 0.006 | - | 2.809 ± 0.009 | 14.519 ± 0.012 | 6.858 ± 3.244 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 2.738 ± 0.015 | - | 2.769 ± 0.045 | 3.041 ± 0.009 | 3.338 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.158 ± 0.003 | - | 0.159 ± 0.001 | 0.200 ± 0.002 | 0.185 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.126 ± 0.002 | - | 0.127 ± 0.001 | 0.173 ± 0.002 | 0.188 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.035 ± 0.000 | 0.049 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.063 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 5.487 ± 0.016 | - | 5.502 ± 0.020 | 24.010 ± 0.025 | 15.377 ± 0.658 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.319 ± 0.002 | - | 0.321 ± 0.001 | 1.539 ± 0.001 | 0.433 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.086 ± 0.000 | - | 0.088 ± 0.000 | 0.119 ± 0.000 | 0.121 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1024x2x2` | 0.140 ± 0.001 | - | 0.142 ± 0.001 | 1.281 ± 0.004 | 1.734 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1024x4x4` | 0.459 ± 0.002 | - | 0.459 ± 0.003 | 4.615 ± 0.003 | 1.548 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1024x8x8` | 1.404 ± 0.002 | - | 1.406 ± 0.002 | 14.526 ± 0.009 | 3.555 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1x128x128` | 2.726 ± 0.006 | - | 2.754 ± 0.042 | 2.684 ± 0.014 | 3.307 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1x32x32` | 0.157 ± 0.004 | - | 0.159 ± 0.001 | 0.202 ± 0.003 | 0.178 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1x64x24` | 0.126 ± 0.004 | - | 0.126 ± 0.001 | 0.172 ± 0.002 | 0.172 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `3x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.019 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `3x8x8` | 0.033 ± 0.000 | - | 0.035 ± 0.000 | 0.048 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `4x8x8` | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.064 ± 0.000 | 0.064 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `8x128x128` | 2.796 ± 0.018 | - | 2.792 ± 0.017 | 21.078 ± 0.048 | 12.386 ± 1.563 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `8x32x32` | 0.166 ± 0.001 | - | 0.167 ± 0.003 | 1.558 ± 0.002 | 0.253 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | 0.042 ± 0.000 | 0.046 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 8 | `8x8x8` | 0.086 ± 0.001 | - | 0.088 ± 0.000 | 0.119 ± 0.000 | 0.137 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.843 ± 0.005 | - | 0.849 ± 0.011 | 0.885 ± 0.005 | 1.077 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.778 ± 0.004 | - | 0.779 ± 0.005 | 3.881 ± 0.004 | 1.189 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 2.491 ± 0.006 | - | 2.498 ± 0.007 | 12.721 ± 0.009 | 5.649 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.781 ± 0.038 | - | 1.768 ± 0.033 | 1.822 ± 0.008 | 1.966 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.121 ± 0.003 | - | 0.120 ± 0.001 | 0.139 ± 0.001 | 0.158 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.083 ± 0.003 | - | 0.084 ± 0.001 | 0.107 ± 0.001 | 0.149 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.012 ± 0.002 | - | 0.013 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.030 ± 0.001 | - | 0.032 ± 0.000 | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.041 ± 0.000 | 0.052 ± 0.000 | 0.053 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 3.510 ± 0.007 | - | 3.525 ± 0.014 | 14.264 ± 0.020 | 9.009 ± 0.765 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.240 ± 0.003 | - | 0.241 ± 0.002 | 1.074 ± 0.002 | 0.351 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.078 ± 0.000 | - | 0.079 ± 0.000 | 0.100 ± 0.000 | 0.095 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1024x2x2` | 0.840 ± 0.003 | - | 0.845 ± 0.005 | 0.890 ± 0.005 | 1.078 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1024x4x4` | 0.395 ± 0.003 | - | 0.396 ± 0.003 | 3.894 ± 0.002 | 1.242 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1024x8x8` | 1.259 ± 0.003 | - | 1.258 ± 0.001 | 12.739 ± 0.006 | 2.933 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1x128x128` | 1.756 ± 0.052 | - | 1.752 ± 0.018 | 1.765 ± 0.012 | 1.985 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1x32x32` | 0.120 ± 0.004 | - | 0.120 ± 0.001 | 0.140 ± 0.001 | 0.144 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1x64x24` | 0.082 ± 0.003 | - | 0.083 ± 0.001 | 0.106 ± 0.002 | 0.135 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `1x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `3x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `3x8x8` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `4x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `4x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `8x128x128` | 1.799 ± 0.008 | - | 1.794 ± 0.008 | 13.750 ± 0.033 | 9.092 ± 1.600 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `8x32x32` | 0.125 ± 0.001 | - | 0.127 ± 0.001 | 1.083 ± 0.001 | 0.238 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `8x4x4` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.036 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 8 | `8x8x8` | 0.077 ± 0.000 | - | 0.079 ± 0.000 | 0.100 ± 0.000 | 0.095 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.496 ± 0.003 | - | unsupported | 0.256 ± 0.005 | 0.583 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.466 ± 0.002 | - | unsupported | 1.690 ± 0.002 | 0.767 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.296 ± 0.003 | - | unsupported | 4.576 ± 0.003 | 3.448 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.105 ± 0.009 | - | unsupported | 0.962 ± 0.010 | 1.084 ± 0.696 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.054 ± 0.001 | - | unsupported | 0.049 ± 0.000 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.042 ± 0.001 | - | unsupported | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | 0.023 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.262 ± 0.006 | - | unsupported | 7.528 ± 0.008 | 3.012 ± 1.714 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.109 ± 0.002 | - | unsupported | 0.361 ± 0.002 | 0.176 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | unsupported | 0.040 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1024x2x2` | 0.494 ± 0.004 | - | unsupported | 0.255 ± 0.004 | 0.578 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1024x4x4` | 0.234 ± 0.002 | - | unsupported | 1.697 ± 0.003 | 0.843 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1024x8x8` | 0.651 ± 0.003 | - | unsupported | 4.572 ± 0.005 | 1.572 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1x128x128` | 1.101 ± 0.011 | - | unsupported | 0.965 ± 0.011 | 1.049 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1x32x32` | 0.054 ± 0.001 | - | unsupported | 0.049 ± 0.001 | 0.058 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1x64x24` | 0.042 ± 0.001 | - | unsupported | 0.041 ± 0.001 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `8x128x128` | 1.129 ± 0.004 | - | unsupported | 7.483 ± 0.012 | 6.304 ± 0.811 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `8x32x32` | 0.058 ± 0.001 | - | unsupported | 0.360 ± 0.003 | 0.137 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 8 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | 0.040 ± 0.000 | 0.050 ± 0.000 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.320 ± 0.003 | - | unsupported | 0.253 ± 0.002 | 0.737 ± 0.238 | 1.411 ± 0.508 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.087 ± 0.000 | - | unsupported | 0.029 ± 0.001 | 0.092 ± 0.021 | 0.079 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.151 ± 0.003 | - | unsupported | 0.039 ± 0.001 | 0.164 ± 0.016 | 0.147 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.131 ± 0.002 | - | unsupported | 0.071 ± 0.001 | 0.342 ± 0.304 | 0.516 ± 0.022 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 8 | `1024x16x16,rhs=1` | 0.194 ± 0.002 | - | unsupported | 0.129 ± 0.001 | 1.174 ± 0.087 | 1.647 ± 0.559 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 8 | `1024x2x2,rhs=1` | 0.087 ± 0.000 | - | unsupported | 0.024 ± 0.001 | 0.095 ± 0.023 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 8 | `1024x4x4,rhs=1` | 0.152 ± 0.000 | - | unsupported | 0.035 ± 0.001 | 0.167 ± 0.020 | 0.146 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 8 | `1024x8x8,rhs=1` | 0.081 ± 0.002 | - | unsupported | 0.052 ± 0.000 | 0.613 ± 0.052 | 0.516 ± 0.036 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.167 ± 0.002 | - | unsupported | 0.332 ± 0.005 | 0.584 ± 0.020 | 0.321 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.044 ± 0.000 | - | unsupported | 0.031 ± 0.000 | 0.168 ± 0.030 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.054 ± 0.000 | - | unsupported | 0.040 ± 0.000 | 0.196 ± 0.023 | 0.081 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.066 ± 0.000 | - | unsupported | 0.151 ± 0.001 | 0.325 ± 0.015 | 0.149 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 8 | `1024x16x16,rhs=1` | 0.112 ± 0.001 | - | unsupported | 0.335 ± 0.005 | 0.876 ± 0.184 | 0.321 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 8 | `1024x2x2,rhs=1` | 0.044 ± 0.000 | - | unsupported | 0.031 ± 0.000 | 0.182 ± 0.027 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 8 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | 0.040 ± 0.000 | 0.207 ± 0.024 | 0.083 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 8 | `1024x8x8,rhs=1` | 0.048 ± 0.000 | - | unsupported | 0.150 ± 0.000 | 0.334 ± 0.025 | 0.151 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.072 ± 0.000 | - | 0.072 ± 0.001 | 0.176 ± 0.002 | 0.264 ± 0.039 | 0.187 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | 0.056 ± 0.001 | 0.074 ± 0.000 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.068 ± 0.001 | 0.094 ± 0.001 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.030 ± 0.000 | - | 0.033 ± 0.000 | 0.102 ± 0.001 | 0.161 ± 0.017 | 0.095 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 8 | `1024x16x16,rhs=1` | 0.038 ± 0.000 | - | 0.041 ± 0.000 | 0.173 ± 0.002 | 0.513 ± 0.109 | 0.193 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 8 | `1024x2x2,rhs=1` | 0.032 ± 0.006 | - | 0.033 ± 0.000 | 0.055 ± 0.001 | 0.077 ± 0.000 | 0.039 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 8 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.068 ± 0.001 | 0.096 ± 0.001 | 0.057 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 8 | `1024x8x8,rhs=1` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.101 ± 0.001 | 0.182 ± 0.034 | 0.096 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 7.658 ± 0.031 | - | 7.643 ± 0.153 | 18.375 ± 0.094 | 20.445 ± 2.678 | 21.902 ± 4.346 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 8 | `1536x1536` | 5.303 ± 0.066 | - | 5.366 ± 0.041 | 9.384 ± 0.110 | 17.141 ± 4.610 | 18.556 ± 3.393 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 7.630 ± 1.086 | - | 4.208 ± 0.031 | 5.976 ± 0.011 | 6.290 ± 0.044 | 5.666 ± 0.393 | - |
| cpu/linalg_uncovered | `det` | f64 | 8 | `1024x1024` | 5.260 ± 0.106 | - | 2.996 ± 0.019 | 3.519 ± 0.017 | 5.456 ± 1.584 | 3.490 ± 0.347 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 6.374 ± 0.028 | - | 6.411 ± 0.011 | 6.376 ± 0.006 | 6.442 ± 0.018 | 6.278 ± 0.018 | - |
| cpu/linalg_uncovered | `eig` | f64 | 8 | `160x160` | 6.414 ± 0.013 | - | 6.453 ± 0.017 | 6.319 ± 0.010 | 6.967 ± 0.112 | 6.508 ± 0.028 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 8.242 ± 0.009 | - | 8.256 ± 0.013 | 7.198 ± 0.007 | 8.059 ± 0.009 | 7.915 ± 0.009 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 8 | `192x192` | 8.345 ± 0.017 | - | 8.355 ± 0.018 | 7.124 ± 0.018 | 8.166 ± 0.022 | 7.982 ± 0.008 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 12.441 ± 0.043 | - | 12.266 ± 0.020 | 8.928 ± 0.009 | 22.275 ± 0.081 | 8.026 ± 0.041 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 8 | `512x512` | 11.971 ± 0.022 | - | 12.082 ± 0.034 | 7.662 ± 0.018 | 22.017 ± 0.884 | 8.001 ± 0.368 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.146 ± 0.004 | 0.162 ± 0.000 | unsupported | 0.279 ± 0.009 | 1.129 ± 0.507 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 1.542 ± 0.004 | 1.575 ± 0.004 | unsupported | 3.099 ± 0.020 | 4.616 ± 0.504 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 8 | `256x128` | 0.144 ± 0.005 | 0.160 ± 0.001 | unsupported | 0.262 ± 0.016 | 1.412 ± 0.949 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 8 | `768x384` | 1.377 ± 0.003 | 1.382 ± 0.006 | unsupported | 1.790 ± 0.018 | 6.626 ± 2.285 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 5.871 ± 0.051 | - | 6.132 ± 0.058 | 10.415 ± 0.017 | 8.866 ± 0.061 | 7.125 ± 0.093 | - |
| cpu/linalg_uncovered | `inv` | f64 | 8 | `768x768` | 3.938 ± 0.033 | - | 4.110 ± 0.042 | 5.727 ± 0.024 | 6.620 ± 0.264 | 4.741 ± 0.282 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 3.778 ± 0.007 | 3.728 ± 0.009 | 3.418 ± 0.018 | 31.054 ± 0.279 | 3.175 ± 0.048 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 8 | `768x384,rhs=16` | - | 3.139 ± 0.008 | 3.113 ± 0.007 | 2.031 ± 0.010 | 31.130 ± 8.637 | 3.200 ± 0.169 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 6.492 ± 0.206 | - | 6.332 ± 0.134 | 9.674 ± 0.042 | 11.363 ± 0.045 | 12.734 ± 4.100 | - |
| cpu/linalg_uncovered | `lu` | f64 | 8 | `1024x1024` | 5.370 ± 0.388 | - | 5.174 ± 0.107 | 6.033 ± 0.027 | 11.965 ± 2.530 | 9.452 ± 7.544 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.593 ± 0.004 | - | 0.181 ± 0.022 | 0.911 ± 0.017 | 4.639 ± 0.416 | 2.828 ± 0.003 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 8 | `2048x2048` | 0.302 ± 0.003 | - | 0.104 ± 0.004 | 0.856 ± 0.022 | 4.800 ± 0.290 | 2.834 ± 0.007 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 9.417 ± 0.093 | - | 9.502 ± 0.030 | 11.485 ± 0.026 | 11.823 ± 0.078 | 12.643 ± 0.322 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 8 | `512x256` | 9.337 ± 0.073 | - | 9.377 ± 0.031 | 9.761 ± 0.054 | 12.633 ± 3.035 | 12.302 ± 0.487 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 9.407 ± 0.088 | - | 9.503 ± 0.023 | 11.511 ± 0.178 | 11.785 ± 0.067 | 12.622 ± 0.214 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 8 | `512x256` | 9.436 ± 0.050 | - | 9.370 ± 0.027 | 9.760 ± 0.027 | 11.986 ± 4.807 | 12.144 ± 0.337 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 0.531 ± 0.001 | 0.535 ± 0.003 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 5.577 ± 0.205 | 5.490 ± 0.053 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 8 | `256x128` | 0.529 ± 0.001 | 0.517 ± 0.003 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 8 | `768x384` | 4.284 ± 0.045 | 4.264 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 0.523 ± 0.002 | 0.528 ± 0.002 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 5.573 ± 0.048 | 5.472 ± 0.007 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 8 | `256x128` | 0.524 ± 0.002 | 0.510 ± 0.003 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 8 | `768x384` | 4.215 ± 0.022 | 4.222 ± 0.006 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 7.365 ± 0.953 | - | 4.181 ± 0.023 | 5.975 ± 0.007 | 6.274 ± 0.042 | 5.687 ± 0.422 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 8 | `1024x1024` | 5.505 ± 0.273 | - | 3.000 ± 0.011 | 3.511 ± 0.011 | 5.359 ± 0.058 | 3.450 ± 1.426 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 13.199 ± 0.066 | 13.006 ± 0.067 | 22.527 ± 0.023 | 30.616 ± 0.234 | 31.962 ± 3.234 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 8 | `768x384` | - | 10.779 ± 0.055 | 10.715 ± 0.040 | 19.545 ± 0.059 | 30.290 ± 2.199 | 30.199 ± 1.910 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 7.328 ± 0.027 | - | 7.588 ± 0.059 | 10.396 ± 0.042 | 43.459 ± 1.839 | 8.625 ± 0.348 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 8 | `4096x4096,rhs=64` | 8.267 ± 0.141 | - | 7.534 ± 0.160 | 7.831 ± 0.207 | 42.809 ± 12.754 | 7.536 ± 0.600 | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | unsupported | 0.036 ± 0.002 | 0.030 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.248 ± 0.004 | 0.250 ± 0.004 | unsupported | 0.374 ± 0.005 | 0.272 ± 0.072 | - | - |
| cpu/neural_public_api | `erf` | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.001 | unsupported | 0.022 ± 0.005 | 0.031 ± 0.001 | - | - |
| cpu/neural_public_api | `erf` | f32 | 8 | `4096x256` | 0.130 ± 0.002 | 0.129 ± 0.002 | unsupported | 0.263 ± 0.005 | 0.276 ± 0.018 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | unsupported | 0.038 ± 0.003 | 0.056 ± 0.013 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.117 ± 0.003 | 0.121 ± 0.003 | unsupported | 0.218 ± 0.011 | 0.501 ± 0.015 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 8 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | unsupported | 0.030 ± 0.011 | 0.055 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 8 | `4096x256` | 0.063 ± 0.001 | 0.064 ± 0.002 | unsupported | 0.131 ± 0.004 | 0.310 ± 0.023 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | unsupported | 0.039 ± 0.001 | 0.059 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.415 ± 0.002 | 0.417 ± 0.003 | unsupported | 0.560 ± 0.012 | 0.350 ± 0.020 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | unsupported | 0.024 ± 0.001 | 0.058 ± 0.013 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `4096x256` | 0.210 ± 0.000 | 0.211 ± 0.002 | unsupported | 0.295 ± 0.010 | 0.344 ± 0.011 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.050 ± 0.000 | 0.063 ± 0.001 | unsupported | 0.037 ± 0.001 | 0.084 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.213 ± 0.006 | 0.230 ± 0.005 | unsupported | 0.224 ± 0.004 | 0.404 ± 0.016 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 8 | `1024x64` | 0.051 ± 0.001 | 0.063 ± 0.000 | unsupported | 0.023 ± 0.001 | 0.083 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 8 | `4096x256` | 0.199 ± 0.005 | 0.212 ± 0.004 | unsupported | 0.192 ± 0.010 | 0.550 ± 0.141 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.060 ± 0.002 | 0.070 ± 0.001 | unsupported | 0.021 ± 0.000 | 0.151 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.256 ± 0.005 | 0.278 ± 0.001 | unsupported | 0.139 ± 0.003 | 0.675 ± 0.019 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 8 | `1024x64` | 0.060 ± 0.001 | 0.069 ± 0.001 | unsupported | 0.018 ± 0.001 | 0.147 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 8 | `4096x256` | 0.238 ± 0.008 | 0.242 ± 0.010 | unsupported | 0.155 ± 0.021 | 0.855 ± 0.037 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.074 ± 0.001 | 0.086 ± 0.001 | unsupported | unsupported | 0.166 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.353 ± 0.005 | 0.371 ± 0.012 | unsupported | unsupported | 0.849 ± 0.033 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 8 | `1024x64` | 0.074 ± 0.001 | 0.087 ± 0.001 | unsupported | unsupported | 0.168 ± 0.062 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 8 | `4096x256` | 0.329 ± 0.010 | 0.340 ± 0.011 | unsupported | unsupported | 0.888 ± 0.228 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.010 ± 0.000 | 0.012 ± 0.001 | unsupported | 0.007 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.033 ± 0.001 | 0.033 ± 0.000 | unsupported | 0.019 ± 0.000 | 0.076 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.012 ± 0.000 | unsupported | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 8 | `4096x256` | 0.023 ± 0.001 | 0.026 ± 0.000 | unsupported | 0.012 ± 0.000 | 0.078 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.033 ± 0.000 | unsupported | 0.040 ± 0.002 | 0.072 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.111 ± 0.003 | 0.121 ± 0.003 | unsupported | 0.105 ± 0.001 | 0.384 ± 0.027 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 8 | `1024x64` | 0.026 ± 0.001 | 0.033 ± 0.000 | unsupported | 0.040 ± 0.002 | 0.075 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 8 | `4096x256` | 0.103 ± 0.003 | 0.110 ± 0.002 | unsupported | 0.146 ± 0.010 | 0.494 ± 0.048 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | unsupported | 0.028 ± 0.002 | 0.058 ± 0.020 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.084 ± 0.001 | 0.087 ± 0.002 | unsupported | 0.204 ± 0.005 | 0.294 ± 0.011 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | unsupported | 0.028 ± 0.001 | 0.077 ± 0.014 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `4096x256` | 0.045 ± 0.001 | 0.047 ± 0.001 | unsupported | 0.128 ± 0.009 | 0.353 ± 0.015 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | unsupported | 0.028 ± 0.001 | 0.054 ± 0.007 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.087 ± 0.002 | 0.091 ± 0.002 | unsupported | 0.209 ± 0.007 | 0.312 ± 0.016 | - | - |
| cpu/neural_public_api | `silu` | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.008 ± 0.000 | unsupported | 0.028 ± 0.001 | 0.059 ± 0.017 | - | - |
| cpu/neural_public_api | `silu` | f32 | 8 | `4096x256` | 0.047 ± 0.001 | 0.049 ± 0.002 | unsupported | 0.129 ± 0.008 | 0.360 ± 0.023 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.059 ± 0.000 | 0.070 ± 0.001 | unsupported | 0.025 ± 0.001 | 0.145 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.256 ± 0.003 | 0.276 ± 0.004 | unsupported | 0.171 ± 0.003 | 0.666 ± 0.025 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 8 | `1024x64` | 0.059 ± 0.000 | 0.071 ± 0.000 | unsupported | 0.017 ± 0.000 | 0.144 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 8 | `4096x256` | 0.239 ± 0.015 | 0.247 ± 0.011 | unsupported | 0.089 ± 0.002 | 0.860 ± 0.027 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | unsupported | 0.066 ± 0.002 | 0.125 ± 0.006 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.369 ± 0.003 | 0.371 ± 0.002 | unsupported | 0.513 ± 0.011 | 0.903 ± 0.019 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 8 | `1024x64` | 0.016 ± 0.000 | 0.016 ± 0.000 | unsupported | 0.065 ± 0.001 | 0.127 ± 0.030 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 8 | `4096x256` | 0.187 ± 0.001 | 0.188 ± 0.001 | unsupported | 0.272 ± 0.008 | 0.960 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.240 ± 0.003 | 0.565 ± 0.010 | unsupported | 0.116 ± 0.002 | 0.041 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 3.178 ± 0.027 | 8.718 ± 0.122 | unsupported | 1.089 ± 0.017 | 0.311 ± 0.021 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 8 | `1024x64` | 0.244 ± 0.003 | 0.561 ± 0.003 | unsupported | 0.116 ± 0.002 | 0.055 ± 0.007 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 8 | `4096x256` | 2.475 ± 0.017 | 8.023 ± 0.031 | unsupported | 0.637 ± 0.016 | 0.320 ± 0.036 | - | - |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 13.400 ± 0.016 | - | unsupported | 13.240 ± 0.011 | - | 21.994 ± 0.018 | 20.138 ± 0.152 |
| cpu/output_reuse | `add_into` | f64 | 8 | `33554432` | 13.477 ± 0.016 | - | unsupported | 13.160 ± 0.012 | - | 21.886 ± 0.022 | 15.339 ± 0.204 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 9.271 ± 0.009 | - | unsupported | 8.896 ± 0.052 | - | 14.419 ± 0.094 | 8.800 ± 0.043 |
| cpu/output_reuse | `conj_into` | c64 | 8 | `16777216` | 9.293 ± 0.006 | - | unsupported | 9.005 ± 0.037 | - | 14.315 ± 0.011 | 8.622 ± 0.017 |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 9.103 ± 0.047 | - | unsupported | 8.855 ± 0.089 | - | 10.538 ± 0.028 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 8 | `33554432` | 9.008 ± 0.025 | - | unsupported | 8.926 ± 0.047 | - | 10.816 ± 0.083 | - |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 13.312 ± 0.021 | - | unsupported | 13.171 ± 0.038 | - | 22.175 ± 0.029 | 21.940 ± 0.217 |
| cpu/output_reuse | `div_into` | f64 | 8 | `33554432` | 13.309 ± 0.009 | - | unsupported | 13.110 ± 0.008 | - | 22.164 ± 0.025 | 15.416 ± 0.533 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 6.124 ± 0.010 | - | unsupported | 17.830 ± 0.058 | - | 7.230 ± 0.016 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 8 | `1024x1024` | 3.167 ± 0.015 | - | unsupported | 9.909 ± 0.556 | - | 4.318 ± 0.040 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 6.164 ± 0.011 | - | unsupported | 17.767 ± 0.018 | - | 7.195 ± 0.034 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 8 | `1024x1024` | 3.178 ± 0.006 | - | unsupported | 9.866 ± 0.022 | - | 3.653 ± 0.026 | - |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 13.345 ± 0.011 | - | unsupported | 13.192 ± 0.014 | - | 21.898 ± 0.015 | 20.180 ± 0.101 |
| cpu/output_reuse | `mul_into` | f64 | 8 | `33554432` | 13.414 ± 0.020 | - | unsupported | 13.113 ± 0.011 | - | 21.998 ± 0.012 | 15.405 ± 0.564 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 8.930 ± 0.116 | - | unsupported | 8.851 ± 0.073 | - | 14.406 ± 0.032 | 16.691 ± 0.066 |
| cpu/output_reuse | `neg_into` | f64 | 8 | `33554432` | 9.007 ± 0.024 | - | unsupported | 8.904 ± 0.084 | - | 14.323 ± 0.041 | 10.395 ± 0.176 |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.269 ± 0.001 | unsupported | unsupported | 0.311 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 2.295 ± 0.002 | unsupported | unsupported | 3.542 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 8 | `256x256,rhs=16` | 0.251 ± 0.001 | unsupported | unsupported | 0.300 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 8 | `768x768,rhs=16` | 1.875 ± 0.010 | unsupported | unsupported | 2.056 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 13.337 ± 0.016 | - | unsupported | 13.240 ± 0.024 | - | 21.998 ± 0.025 | 20.246 ± 0.215 |
| cpu/output_reuse | `sub_into` | f64 | 8 | `33554432` | 13.437 ± 0.028 | - | unsupported | 13.163 ± 0.010 | - | 21.886 ± 0.023 | 15.342 ± 1.094 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 18.970 ± 0.118 | - | 0.001 ± 0.000 | 13.639 ± 0.081 | 14.170 ± 0.453 | 63.551 ± 2.006 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 8 | `8192x1 -> 8192x4096` | 10.037 ± 0.088 | - | 0.001 ± 0.000 | 7.822 ± 0.110 | 14.019 ± 0.088 | 62.883 ± 1.040 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 10.536 ± 0.352 | - | 10.383 ± 0.375 | 10.146 ± 0.128 | 11.522 ± 0.286 | 35.255 ± 0.121 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 8 | `33554432` | 8.247 ± 0.090 | - | 8.151 ± 0.117 | 8.067 ± 0.059 | 11.259 ± 0.198 | 32.990 ± 1.464 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 28.652 ± 0.289 | - | 28.415 ± 0.507 | 27.287 ± 0.085 | 28.555 ± 0.618 | 123.123 ± 0.199 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 8 | `8192 -> 8192x8192` | 15.280 ± 0.124 | - | 15.319 ± 0.240 | 15.418 ± 0.275 | 28.052 ± 0.468 | 121.800 ± 0.231 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 8.257 ± 0.220 | - | 8.077 ± 0.193 | 11.237 ± 0.217 | 10.475 ± 0.282 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 8 | `8388608x2x2 -> 8388608x2` | 5.780 ± 0.135 | - | 5.796 ± 0.102 | 8.420 ± 0.201 | 10.493 ± 0.400 | - | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 16.777 ± 0.203 | - | 0.001 ± 0.000 | 16.010 ± 0.164 | 20.895 ± 0.440 | 76.433 ± 0.205 | - |
| cpu/structural_shape | `reshape` | f64 | 8 | `33554432 -> 8192x4096` | 11.481 ± 0.113 | - | 0.002 ± 0.000 | 11.329 ± 0.139 | 13.482 ± 0.163 | 78.257 ± 0.750 | - |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 16.572 ± 0.265 | - | 0.001 ± 0.000 | 40.023 ± 0.184 | 21.624 ± 0.583 | 203.891 ± 0.268 | 34.700 ± 0.636 |
| cpu/structural_shape | `transpose` | f64 | 8 | `4096x4096` | 9.106 ± 0.179 | - | 0.001 ± 0.000 | 40.042 ± 0.167 | 20.502 ± 2.605 | 208.789 ± 0.708 | 22.905 ± 0.650 |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 8.540 ± 0.397 | - | 8.488 ± 0.310 | 10.589 ± 0.194 | 9.487 ± 0.172 | 40.890 ± 0.041 | - |
| cpu/structural_shape | `tril` | f64 | 8 | `4096x4096` | 4.913 ± 0.220 | - | 4.764 ± 0.040 | 5.635 ± 0.523 | 9.547 ± 0.196 | 40.572 ± 0.114 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 8.573 ± 0.187 | - | 8.654 ± 0.257 | 9.143 ± 0.062 | 9.531 ± 0.231 | 41.333 ± 1.680 | - |
| cpu/structural_shape | `triu` | f64 | 8 | `4096x4096` | 4.686 ± 0.031 | - | 4.898 ± 0.337 | 4.750 ± 0.091 | 9.547 ± 0.197 | 40.993 ± 1.021 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 8 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 8 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 8 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 8 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 1.646527 | 102907.94 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 1.551531 | 96970.69 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 1.783244 | 111452.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.365965 | 147872.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 1.491075 | 93192.19 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 1.752627 | 109539.19 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 2.758494 | 172405.88 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 2.654697 | 165918.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 1.403817 | 87738.56 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 1.356149 | 84759.31 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 18.069657 | 1129353.56 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.467047 | 279190.44 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.339657 | 146228.56 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.594948 | 162184.25 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 73.856856 | 4616053.50 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 49.584902 | 3099056.38 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 24.670691 | 1541918.19 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 25.201525 | 1575095.31 |
| householder_qr | f64 | `256x128` | 8 | JAX Python (XLA CPU) (ms) | 16 | 22.590532 | 1411908.25 |
| householder_qr | f64 | `256x128` | 8 | PyTorch Python (ms) | 16 | 4.193779 | 262111.19 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 2.296748 | 143546.75 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 2.558230 | 159889.38 |
| householder_qr | f64 | `768x384` | 8 | JAX Python (XLA CPU) (ms) | 16 | 106.015467 | 6625966.69 |
| householder_qr | f64 | `768x384` | 8 | PyTorch Python (ms) | 16 | 28.647628 | 1790476.75 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 22.030944 | 1376934.00 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 22.109902 | 1381868.88 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.498732 | 531170.75 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.552050 | 534503.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 89.231444 | 5576965.25 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 87.836747 | 5489796.69 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.467497 | 529218.56 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.273002 | 517062.62 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 68.536516 | 4283532.25 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 68.226426 | 4264151.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.370745 | 523171.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.445354 | 527834.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 89.164776 | 5572798.50 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 87.547847 | 5471740.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.376829 | 523551.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.166826 | 510426.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 67.439691 | 4214980.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 67.544987 | 4221561.69 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.925079 | 30079.36 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.320975 | 36265.23 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.314815 | 20543.98 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.355884 | 21185.69 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.173571 | 271696.38 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.993414 | 374176.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.984003 | 248000.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.997682 | 249710.25 |
| erf | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.962929 | 30670.77 |
| erf | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.432455 | 22382.11 |
| erf | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.867503 | 13554.73 |
| erf | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.910741 | 14230.33 |
| erf | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.210341 | 276292.62 |
| erf | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.103825 | 262978.12 |
| erf | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.036278 | 129534.75 |
| erf | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.033648 | 129206.00 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.555518 | 55554.97 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.424163 | 37877.55 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.708176 | 11065.25 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.734935 | 11483.36 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.009504 | 501188.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.744915 | 218114.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.935908 | 116988.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.966437 | 120804.62 |
| gelu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.505961 | 54780.64 |
| gelu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.914890 | 29920.16 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.496205 | 7753.20 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.513864 | 8029.12 |
| gelu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.482812 | 310351.50 |
| gelu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.051887 | 131485.88 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.500265 | 62533.12 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.510264 | 63783.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.791550 | 59242.97 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.495710 | 38995.47 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.898625 | 29666.02 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.925105 | 30079.77 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.800452 | 350056.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.482877 | 560359.62 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.320147 | 415018.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.338856 | 417357.00 |
| gelu_tanh | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.738433 | 58413.02 |
| gelu_tanh | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.530092 | 23907.69 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.085127 | 16955.11 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.106715 | 17292.42 |
| gelu_tanh | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.753514 | 344189.25 |
| gelu_tanh | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.357037 | 294629.62 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.681978 | 210247.25 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.686607 | 210825.88 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.384850 | 84138.28 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.338545 | 36539.77 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.214960 | 50233.75 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.041502 | 63148.47 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.234538 | 404317.25 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.795132 | 224391.50 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.702442 | 212805.25 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.842887 | 230360.88 |
| layer_norm | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.329584 | 83274.75 |
| layer_norm | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.486533 | 23227.08 |
| layer_norm | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.272368 | 51130.75 |
| layer_norm | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 4.005136 | 62580.25 |
| layer_norm | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.398482 | 549810.25 |
| layer_norm | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.537523 | 192190.38 |
| layer_norm | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.590581 | 198822.62 |
| layer_norm | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.696037 | 212004.62 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.663556 | 150993.06 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.371496 | 21429.62 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.830269 | 59847.95 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.459848 | 69685.12 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.398180 | 674772.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.115145 | 139393.12 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.049490 | 256186.25 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.222524 | 277815.50 |
| log_softmax | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.406146 | 146971.03 |
| log_softmax | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.138325 | 17786.33 |
| log_softmax | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.828241 | 59816.27 |
| log_softmax | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 4.446502 | 69476.59 |
| log_softmax | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 6.842816 | 855352.00 |
| log_softmax | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.239182 | 154897.75 |
| log_softmax | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.900071 | 237508.88 |
| log_softmax | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.934140 | 241767.50 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.616116 | 165876.81 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.755818 | 74309.66 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.519232 | 86238.00 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.792765 | 849095.62 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.820814 | 352601.75 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.970609 | 371326.12 |
| masked_softmax | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 10.782493 | 168476.45 |
| masked_softmax | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 4.726603 | 73853.17 |
| masked_softmax | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 5.554438 | 86788.09 |
| masked_softmax | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.106777 | 888347.12 |
| masked_softmax | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.628168 | 328521.00 |
| masked_softmax | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.717355 | 339669.38 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.422475 | 22226.17 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.419977 | 6562.14 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.621529 | 9711.39 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.767714 | 11995.53 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.611401 | 76425.12 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.154215 | 19276.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.267181 | 33397.62 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.264651 | 33081.38 |
| reduce_mean | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.422025 | 22219.14 |
| reduce_mean | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.399558 | 6243.09 |
| reduce_mean | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.616191 | 9627.98 |
| reduce_mean | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.791875 | 12373.05 |
| reduce_mean | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.625600 | 78200.00 |
| reduce_mean | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.095247 | 11905.88 |
| reduce_mean | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.187744 | 23468.00 |
| reduce_mean | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.206044 | 25755.50 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.638084 | 72470.06 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.565678 | 40088.72 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.657284 | 25895.06 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.116428 | 33069.19 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.074844 | 384355.50 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.843793 | 105474.12 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.886270 | 110783.75 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.967707 | 120963.38 |
| rms_norm | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.802550 | 75039.84 |
| rms_norm | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 2.584540 | 40383.44 |
| rms_norm | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.656989 | 25890.45 |
| rms_norm | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 2.088255 | 32628.98 |
| rms_norm | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.949386 | 493673.25 |
| rms_norm | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.167853 | 145981.62 |
| rms_norm | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.821885 | 102735.62 |
| rms_norm | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.881372 | 110171.50 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.709253 | 57957.08 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.771583 | 27680.98 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.570861 | 8919.70 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.597960 | 9343.12 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.349986 | 293748.25 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.630708 | 203838.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.669527 | 83690.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.694466 | 86808.25 |
| sigmoid | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.958795 | 77481.17 |
| sigmoid | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.772335 | 27692.73 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.425837 | 6653.70 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.445236 | 6956.81 |
| sigmoid | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.823872 | 352984.00 |
| sigmoid | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.027318 | 128414.75 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.363969 | 45496.12 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.377518 | 47189.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.465810 | 54153.28 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.785483 | 27898.17 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.584171 | 9127.67 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.608399 | 9506.23 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.492752 | 311594.00 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.672266 | 209033.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.699406 | 87425.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.727026 | 90878.25 |
| silu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.757043 | 58703.80 |
| silu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.761185 | 27518.52 |
| silu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.433966 | 6780.72 |
| silu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.493494 | 7710.84 |
| silu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.880230 | 360028.75 |
| silu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.030438 | 128804.75 |
| silu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.377968 | 47246.00 |
| silu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.392577 | 49072.12 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.281347 | 145021.05 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.568010 | 24500.16 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.792670 | 59260.47 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.453638 | 69588.09 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.331512 | 666439.00 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.365177 | 170647.12 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.046760 | 255845.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.209625 | 276203.12 |
| softmax | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.225362 | 144146.28 |
| softmax | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.062217 | 16597.14 |
| softmax | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.751934 | 58623.97 |
| softmax | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 4.531329 | 70802.02 |
| softmax | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 6.879645 | 859955.62 |
| softmax | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.709118 | 88639.75 |
| softmax | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.911271 | 238908.88 |
| softmax | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.973559 | 246694.88 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.030377 | 125474.64 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.251274 | 66426.16 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.719071 | 26860.48 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.741691 | 27213.92 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.225072 | 903134.00 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.103949 | 512993.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.955949 | 369493.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.971968 | 371496.00 |
| softplus | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 8.155056 | 127422.75 |
| softplus | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.152761 | 64886.89 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.998209 | 15597.02 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.020569 | 15946.39 |
| softplus | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.676451 | 959556.38 |
| softplus | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.175603 | 271950.38 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.495703 | 186962.88 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.507593 | 188449.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.647926 | 41373.84 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.437292 | 116207.69 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.357957 | 239968.08 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 36.154058 | 564907.16 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.484311 | 310538.88 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.712871 | 1089108.88 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 25.423504 | 3177938.00 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 69.742585 | 8717823.12 |
| take_along_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.525200 | 55081.25 |
| take_along_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 7.444428 | 116319.19 |
| take_along_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.599324 | 243739.44 |
| take_along_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 35.920072 | 561251.12 |
| take_along_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.560899 | 320112.38 |
| take_along_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 5.093091 | 636636.38 |
| take_along_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 19.802533 | 2475316.62 |
| take_along_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 64.181482 | 8022685.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.973471 | 310841.94 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.302580 | 268911.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.672168 | 3542010.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 36.715310 | 2294706.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | PyTorch Python (ms) | 16 | 4.801610 | 300100.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 4.012894 | 250805.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | PyTorch Python (ms) | 16 | 32.901496 | 2056343.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 30.005695 | 1875355.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.020020 | 1251.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001830 | 114.38 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.019539 | 1221.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.001710 | 106.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018609 | 1163.06 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007240 | 452.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.017990 | 1124.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.007230 | 451.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000340 | 21.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.019140 | 1196.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005730 | 358.12 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000170 | 10.62 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | PyTorch Python (ms) | 16 | 0.018700 | 1168.75 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | tenferro-rs direct API (ms) | 16 | 0.005350 | 334.38 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017929 | 1120.56 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002990 | 186.88 |
| transpose_view | f64 | `4096x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 8 | PyTorch Python (ms) | 16 | 0.017359 | 1084.94 |
| transpose_view | f64 | `4096x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.003080 | 192.50 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`julia-base`, 55.497 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 56.418 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 48.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`julia-base`, 48.631 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 29.6x faster than the slowest successful cell (`julia-base`, 53.479 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 29.4x faster than the slowest successful cell (`julia-base`, 53.479 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.2x faster than the slowest successful cell (`julia-base`, 39.818 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`julia-base`, 39.818 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 22.4x faster than the slowest successful cell (`julia-base`, 40.350 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 21.3x faster than the slowest successful cell (`julia-base`, 40.350 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 24.800 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`julia-base`, 24.800 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 12.2x faster than the slowest successful cell (`julia-base`, 25.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 21.9x faster than the slowest successful cell (`julia-base`, 25.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 22.1x faster than the slowest successful cell (`julia-base`, 25.209 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`julia-base`, 50.485 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`julia-base`, 50.485 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.0x faster than the slowest successful cell (`julia-base`, 50.690 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.3x faster than the slowest successful cell (`julia-base`, 50.690 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 18.7x faster than the slowest successful cell (`julia-base`, 29.590 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 18.7x faster than the slowest successful cell (`julia-base`, 29.590 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`julia-base`, 29.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 37.2x faster than the slowest successful cell (`julia-base`, 29.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 34.6x faster than the slowest successful cell (`julia-base`, 29.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 16.4x faster than the slowest successful cell (`julia-base`, 125.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 125.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 125.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 31.2x faster than the slowest successful cell (`julia-base`, 124.912 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `strided-jl` is 10.7x faster than the slowest successful cell (`julia-base`, 124.912 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 20.1x faster than the slowest successful cell (`julia-base`, 124.912 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 19.8x faster than the slowest successful cell (`julia-base`, 124.912 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 17.8x faster than the slowest successful cell (`pytorch-cpu`, 8.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.3x faster than the slowest successful cell (`pytorch-cpu`, 8.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 16.2x faster than the slowest successful cell (`pytorch-cpu`, 8.231 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=8, shape=`2048x2048`): `jax-cpu` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 5.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 22.3x faster than the slowest successful cell (`pytorch-cpu`, 5.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 21.7x faster than the slowest successful cell (`pytorch-cpu`, 5.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 8.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 8.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 15.7x faster than the slowest successful cell (`pytorch-cpu`, 8.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=8, shape=`2048x2048`): `jax-cpu` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 6.321 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 26.6x faster than the slowest successful cell (`pytorch-cpu`, 6.321 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 26.4x faster than the slowest successful cell (`pytorch-cpu`, 6.321 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 47.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`julia-base`, 186.298 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`julia-base`, 186.298 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `pytorch-cpu` is 14.8x faster than the slowest successful cell (`julia-base`, 183.847 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`julia-base`, 183.847 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 16.6x faster than the slowest successful cell (`julia-base`, 183.847 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 20.7x faster than the slowest successful cell (`julia-base`, 46.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 20.3x faster than the slowest successful cell (`julia-base`, 46.858 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.1x faster than the slowest successful cell (`julia-base`, 50.565 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 28.0x faster than the slowest successful cell (`julia-base`, 50.565 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`julia-base`, 139.519 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`julia-base`, 139.519 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 54.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 54.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 54.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 20.1x faster than the slowest successful cell (`julia-base`, 54.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 20.0x faster than the slowest successful cell (`julia-base`, 54.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.5x faster than the slowest successful cell (`julia-base`, 3.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.6x faster than the slowest successful cell (`julia-base`, 3.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 22.0x faster than the slowest successful cell (`julia-base`, 3.475 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `pytorch-cpu` is 43.4x faster than the slowest successful cell (`julia-base`, 3.404 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-direct` is 36.9x faster than the slowest successful cell (`julia-base`, 3.404 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-trace` is 31.0x faster than the slowest successful cell (`julia-base`, 3.404 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `jax-cpu` is 19.5x faster than the slowest successful cell (`julia-base`, 3.545 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `pytorch-cpu` is 50.3x faster than the slowest successful cell (`julia-base`, 3.545 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-direct` is 38.9x faster than the slowest successful cell (`julia-base`, 3.545 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-trace` is 36.2x faster than the slowest successful cell (`julia-base`, 3.545 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 14.3x faster than the slowest successful cell (`julia-base`, 3.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`julia-base`, 3.963 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 21.8x faster than the slowest successful cell (`julia-base`, 4.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 18.5x faster than the slowest successful cell (`julia-base`, 4.057 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 17.4x faster than the slowest successful cell (`julia-base`, 2.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 18.3x faster than the slowest successful cell (`julia-base`, 2.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 17.9x faster than the slowest successful cell (`julia-base`, 2.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 18.2x faster than the slowest successful cell (`julia-base`, 2.723 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `jax-cpu` is 13.9x faster than the slowest successful cell (`julia-base`, 2.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 28.8x faster than the slowest successful cell (`julia-base`, 2.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 26.9x faster than the slowest successful cell (`julia-base`, 2.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-trace` is 23.8x faster than the slowest successful cell (`julia-base`, 2.299 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.3x faster than the slowest successful cell (`julia-base`, 5.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 5.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3306.9x faster than the slowest successful cell (`julia-base`, 5.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `pytorch-cpu` is 17.3x faster than the slowest successful cell (`julia-base`, 5.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`julia-base`, 5.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-trace` is 3349.8x faster than the slowest successful cell (`julia-base`, 5.159 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.792 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.792 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`pytorch-cpu`, 0.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 17.2x faster than the slowest successful cell (`pytorch-cpu`, 0.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.775 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`jax-cpu`, 0.775 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 6.728 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 6.728 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`jax-cpu`, 5.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 15.7x faster than the slowest successful cell (`jax-cpu`, 5.706 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=8, shape=`1024x8x8,rhs=1`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.936 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`jax-cpu`, 1.734 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`jax-cpu`, 1.734 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 4.615 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 4.615 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 14.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 14.526 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 12.739 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 12.739 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x16x16,rhs=1`): `pytorch-cpu` is 12.8x faster than the slowest successful cell (`julia-base`, 1.647 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x8x8,rhs=1`): `pytorch-cpu` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.613 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_triangular_solve` (f64, threads=8, shape=`1024x16x16,rhs=1`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.513 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_triangular_solve` (f64, threads=8, shape=`1024x16x16,rhs=1`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`jax-cpu`, 0.513 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `pytorch-cpu` is 15.3x faster than the slowest successful cell (`jax-cpu`, 31.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`jax-cpu`, 31.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 25.6x faster than the slowest successful cell (`jax-cpu`, 4.639 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`jax-cpu`, 4.800 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 46.3x faster than the slowest successful cell (`jax-cpu`, 4.800 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/sigmoid` (f32, threads=8, shape=`1024x64`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/sigmoid` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 11.1x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 13.7x faster than the slowest successful cell (`tenferro-eager`, 0.565 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 28.1x faster than the slowest successful cell (`tenferro-eager`, 8.718 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=8, shape=`1024x64`): `jax-cpu` is 10.2x faster than the slowest successful cell (`tenferro-eager`, 0.561 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=8, shape=`4096x256`): `jax-cpu` is 25.1x faster than the slowest successful cell (`tenferro-eager`, 8.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=8, shape=`4096x256`): `pytorch-cpu` is 12.6x faster than the slowest successful cell (`tenferro-eager`, 8.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 44754.0x faster than the slowest successful cell (`julia-base`, 63.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 43668.4x faster than the slowest successful cell (`julia-base`, 62.883 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 51994.9x faster than the slowest successful cell (`julia-base`, 76.433 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 52171.5x faster than the slowest successful cell (`julia-base`, 78.257 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`julia-base`, 203.891 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 143584.9x faster than the slowest successful cell (`julia-base`, 203.891 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 208.789 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-direct` is 22.9x faster than the slowest successful cell (`julia-base`, 208.789 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-trace` is 155929.1x faster than the slowest successful cell (`julia-base`, 208.789 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 166.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=8, shape=`33554432 -> 8192x4096`): `julia-base` is 140.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 57.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=8, shape=`4194304 -> 2096128`): `julia-base` is 106.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 186.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=8, shape=`4096x4096`): `julia-base` is 180.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10749.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 26.9x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10889.0 GB/s at 0.002 ms. The conservative physical lower bound is 0.021 ms, so the cell is 13.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 189039.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 472.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 186413.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 233.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 182609.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 456.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 178957.0 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 223.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 94519.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 236.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 100237.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 125.3x faster than the bound.
