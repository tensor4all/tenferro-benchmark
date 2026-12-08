# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261208_183626/run.yaml`
- Timestamp: `2026-12-08T18:36:26.356009+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261208_183626`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1018-aws-x86_64-with-glibc2.39`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261208_183626/cpu_public_api_t1_20261208_183626.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261208_183626/cpu_public_api_t4_20261208_183626.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 2.335 ± 0.065 | - | 2.387 ± 0.058 | 2.472 ± 0.122 | 3.331 ± 0.117 | 4.458 ± 1.385 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 1.900 ± 0.052 | - | 1.890 ± 0.058 | 1.396 ± 0.047 | 2.779 ± 0.124 | 3.887 ± 1.697 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 87.031 ± 0.397 | - | 86.383 ± 0.596 | 84.909 ± 0.712 | 89.205 ± 3.006 | 91.773 ± 0.583 | 104.798 ± 1.413 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 34.989 ± 1.136 | - | 34.896 ± 0.637 | 33.907 ± 0.667 | 49.896 ± 0.910 | 87.993 ± 0.274 | 43.290 ± 0.940 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 127.245 ± 1.079 | - | 123.858 ± 3.890 | 117.370 ± 2.987 | 124.266 ± 1.774 | 123.869 ± 1.233 | 133.354 ± 3.075 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 30.891 ± 0.484 | - | 30.654 ± 0.621 | 24.836 ± 3.518 | 64.608 ± 1.255 | 119.499 ± 1.113 | 38.370 ± 0.519 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 23.275 ± 0.353 | - | 23.233 ± 0.055 | 19.338 ± 0.087 | 59.698 ± 0.604 | 23.290 ± 0.337 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 11.755 ± 0.109 | - | 11.811 ± 0.148 | 10.076 ± 0.133 | 33.411 ± 0.758 | 12.321 ± 0.240 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 23.532 ± 0.347 | - | unsupported | 20.301 ± 0.227 | 66.104 ± 0.651 | 24.251 ± 2.660 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 12.024 ± 0.190 | - | unsupported | 10.490 ± 0.081 | 34.475 ± 0.689 | 14.584 ± 2.704 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 5.846 ± 0.096 | - | 5.927 ± 0.142 | 8.238 ± 0.064 | 9.010 ± 0.059 | 8.713 ± 0.109 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 8.307 ± 0.125 | - | 8.233 ± 0.124 | 8.158 ± 0.226 | 12.497 ± 0.354 | 12.558 ± 0.370 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 41.030 ± 0.282 | - | 40.783 ± 0.274 | 85.906 ± 0.369 | 80.036 ± 0.554 | 63.884 ± 10.109 | 61.313 ± 0.830 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 19.464 ± 0.275 | - | 19.471 ± 0.138 | 41.859 ± 0.261 | 42.835 ± 0.555 | 60.931 ± 6.991 | 25.191 ± 1.446 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 74.739 ± 0.804 | - | 75.432 ± 0.461 | 110.488 ± 1.900 | 158.969 ± 0.982 | 90.842 ± 0.396 | 92.916 ± 9.675 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 32.173 ± 0.236 | - | 32.182 ± 0.117 | 43.349 ± 0.306 | 61.510 ± 0.439 | 89.026 ± 0.438 | 41.519 ± 9.473 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 51.415 ± 0.738 | - | 50.424 ± 0.463 | 51.998 ± 0.358 | 52.798 ± 0.871 | 54.780 ± 0.325 | 54.299 ± 0.127 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 20.494 ± 0.592 | - | 20.549 ± 0.231 | 20.081 ± 0.312 | 29.105 ± 0.493 | 52.730 ± 0.259 | 24.426 ± 0.962 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 2.177 ± 0.779 | - | 27.644 ± 0.994 | 26.582 ± 0.629 | 12.879 ± 0.545 | 5.371 ± 0.334 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 0.882 ± 0.011 | - | 7.493 ± 0.137 | 7.992 ± 0.580 | 3.566 ± 1.361 | 2.360 ± 0.141 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 4.174 ± 0.029 | - | 4.173 ± 0.045 | 3.735 ± 0.127 | 4.783 ± 0.138 | 5.164 ± 0.097 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 2.703 ± 0.054 | - | 2.759 ± 0.064 | 2.656 ± 0.063 | 6.284 ± 1.951 | 4.812 ± 0.128 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 2.859 ± 0.028 | - | 2.989 ± 0.024 | 2.576 ± 0.108 | 3.817 ± 0.059 | 3.328 ± 0.084 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 2.488 ± 0.060 | - | 2.475 ± 0.082 | 1.841 ± 0.099 | 3.895 ± 0.982 | 2.690 ± 0.087 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 4.523 ± 0.035 | - | 4.623 ± 0.098 | 2.933 ± 0.084 | 4.068 ± 0.065 | 3.891 ± 0.107 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 4.548 ± 0.087 | - | 4.582 ± 0.041 | 3.124 ± 0.053 | 5.739 ± 0.218 | 5.797 ± 0.263 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 23.548 ± 0.207 | - | 22.896 ± 0.131 | 19.475 ± 0.036 | 60.300 ± 0.515 | 22.087 ± 0.094 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 11.798 ± 0.142 | - | 11.794 ± 0.069 | 10.184 ± 0.081 | 33.255 ± 0.319 | 11.359 ± 0.197 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 22.410 ± 0.047 | - | unsupported | 20.769 ± 0.282 | 53.743 ± 0.937 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 14.239 ± 0.201 | - | unsupported | 10.544 ± 0.148 | 26.906 ± 0.578 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 85.463 ± 0.613 | - | 87.086 ± 1.139 | 87.729 ± 0.718 | 92.449 ± 3.996 | 93.549 ± 0.554 | 110.928 ± 4.408 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 34.124 ± 0.518 | - | 33.949 ± 0.453 | 33.308 ± 0.313 | 51.411 ± 1.193 | 88.830 ± 0.854 | 45.014 ± 1.000 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 94.606 ± 2.388 | - | 95.074 ± 1.552 | 99.226 ± 5.051 | 112.545 ± 1.813 | 101.210 ± 7.860 | 116.939 ± 2.128 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 39.764 ± 0.321 | - | 39.126 ± 0.792 | 40.022 ± 0.234 | 62.385 ± 1.759 | 100.509 ± 3.982 | 50.796 ± 0.582 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 36.814 ± 1.404 | - | 44.824 ± 0.364 | 49.306 ± 0.658 | 44.656 ± 0.374 | 48.779 ± 3.318 | 53.463 ± 6.906 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 7.431 ± 0.318 | - | 18.848 ± 0.387 | 20.781 ± 0.897 | 22.372 ± 0.254 | 48.896 ± 6.010 | 22.399 ± 6.968 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 15.100 ± 0.083 | - | 15.099 ± 0.127 | 28.023 ± 0.492 | 31.984 ± 0.355 | 30.809 ± 3.823 | 35.233 ± 3.298 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.635 ± 0.115 | - | 7.632 ± 0.116 | 11.794 ± 0.180 | 17.707 ± 0.587 | 31.925 ± 4.744 | 11.922 ± 8.536 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 32.192 ± 0.679 | - | 32.482 ± 0.680 | 47.902 ± 2.104 | 40.542 ± 0.350 | 29.904 ± 0.318 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 16.365 ± 0.215 | - | 16.512 ± 0.176 | 20.193 ± 0.780 | 21.574 ± 0.452 | 30.923 ± 1.897 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 18.110 ± 0.898 | - | 17.314 ± 0.451 | 25.867 ± 0.230 | 64.941 ± 0.268 | 51.670 ± 5.510 | 53.017 ± 6.166 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 5.804 ± 0.104 | - | 5.818 ± 0.085 | 9.915 ± 0.174 | 33.625 ± 0.517 | 55.788 ± 4.942 | 20.331 ± 8.085 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 98.373 ± 1.749 | - | 95.507 ± 0.939 | 97.586 ± 1.538 | 132.770 ± 0.927 | 105.524 ± 11.891 | 118.896 ± 0.786 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 39.556 ± 0.349 | - | 38.789 ± 1.003 | 38.796 ± 0.307 | 70.109 ± 0.701 | 102.814 ± 0.474 | 49.917 ± 1.571 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 11.268 ± 0.163 | - | 11.212 ± 0.211 | 24.553 ± 0.093 | 30.612 ± 4.150 | 49.769 ± 4.266 | 46.961 ± 4.793 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 3.986 ± 0.176 | - | 4.021 ± 0.070 | 9.366 ± 0.435 | 21.462 ± 0.318 | 47.875 ± 6.755 | 19.309 ± 8.072 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 25.972 ± 0.511 | - | 25.883 ± 0.384 | 27.777 ± 0.286 | 25.761 ± 0.340 | 30.648 ± 4.287 | 30.263 ± 5.968 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 5.107 ± 0.597 | - | 4.584 ± 0.668 | 8.843 ± 0.509 | 13.639 ± 0.272 | 28.249 ± 5.399 | 11.421 ± 6.111 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 45.890 ± 1.690 | - | 45.675 ± 2.179 | 26.324 ± 0.318 | 62.941 ± 0.477 | 62.230 ± 5.241 | 63.717 ± 6.249 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 6.118 ± 0.101 | - | 6.248 ± 0.087 | 9.778 ± 0.144 | 31.729 ± 0.385 | 61.747 ± 5.324 | 24.191 ± 7.735 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 22.996 ± 0.950 | - | 22.747 ± 1.471 | 24.317 ± 0.316 | 36.624 ± 0.098 | 32.017 ± 3.325 | 33.119 ± 5.028 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 2.976 ± 0.218 | - | 3.081 ± 0.108 | 7.314 ± 0.229 | 18.653 ± 0.515 | 32.514 ± 5.610 | 13.068 ± 6.740 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.175 ± 0.010 | 0.189 ± 0.014 | unsupported | unsupported | 0.384 ± 0.013 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.199 ± 0.020 | 0.222 ± 0.021 | unsupported | unsupported | 0.317 ± 0.032 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 97.276 ± 1.158 | - | 95.294 ± 0.615 | 104.317 ± 5.349 | 117.126 ± 2.212 | 107.439 ± 1.262 | 122.663 ± 1.570 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 39.867 ± 0.531 | - | 39.063 ± 0.394 | 39.872 ± 0.451 | 63.133 ± 2.011 | 105.995 ± 0.460 | 50.228 ± 3.716 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 95.568 ± 0.343 | - | 95.053 ± 0.440 | 99.113 ± 1.087 | 118.082 ± 1.688 | 106.287 ± 1.251 | 123.377 ± 4.153 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 39.465 ± 0.779 | - | 39.226 ± 0.542 | 39.447 ± 0.664 | 63.648 ± 3.091 | 106.252 ± 1.058 | 51.918 ± 1.002 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 97.249 ± 2.188 | - | 96.259 ± 1.751 | 98.253 ± 1.513 | 113.226 ± 2.959 | 101.914 ± 1.555 | 119.681 ± 2.144 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 39.598 ± 0.737 | - | 39.240 ± 1.234 | 39.232 ± 0.251 | 61.583 ± 0.463 | 102.734 ± 0.390 | 49.112 ± 6.710 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 84.794 ± 0.381 | - | 85.739 ± 0.872 | 85.722 ± 0.816 | 86.554 ± 2.318 | 91.301 ± 1.237 | 107.103 ± 0.728 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 34.674 ± 1.066 | - | 33.984 ± 0.535 | 33.255 ± 0.214 | 50.245 ± 0.282 | 89.317 ± 0.310 | 44.240 ± 0.596 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 52.783 ± 0.145 | - | 52.506 ± 0.379 | 29.008 ± 0.690 | 83.612 ± 0.169 | 95.599 ± 0.747 | 69.746 ± 9.809 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 25.498 ± 0.956 | - | 25.639 ± 0.129 | 11.141 ± 0.228 | 31.680 ± 0.343 | 95.582 ± 0.236 | 30.776 ± 12.230 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 22.107 ± 1.127 | - | 23.882 ± 2.681 | 14.785 ± 0.131 | 74.043 ± 0.310 | 27.513 ± 0.430 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.432 ± 0.141 | - | 7.341 ± 0.177 | 6.591 ± 0.130 | 37.766 ± 0.409 | 26.094 ± 0.253 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.723 ± 0.146 | - | 1.725 ± 0.148 | 28.481 ± 1.073 | 1.509 ± 0.070 | 1.434 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.766 ± 0.056 | - | 0.773 ± 0.027 | 13.482 ± 0.464 | 0.903 ± 0.050 | 1.411 ± 0.037 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.208 ± 0.038 | - | 1.197 ± 0.040 | 1.989 ± 0.049 | 4.596 ± 0.145 | 1.190 ± 0.039 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.657 ± 0.025 | - | 0.667 ± 0.029 | 0.965 ± 0.020 | 3.571 ± 1.306 | 1.205 ± 0.073 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 28.314 ± 0.789 | - | 27.923 ± 3.269 | 14.713 ± 0.105 | 73.735 ± 0.103 | 22.093 ± 0.754 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 7.413 ± 0.123 | - | 7.343 ± 0.046 | 6.603 ± 0.113 | 37.562 ± 0.308 | 21.932 ± 0.192 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.707 ± 0.023 | - | 1.756 ± 0.083 | 27.100 ± 1.280 | 1.628 ± 0.140 | 1.411 ± 0.190 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.781 ± 0.022 | - | 0.787 ± 0.020 | 12.908 ± 0.265 | 1.425 ± 0.506 | 1.439 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.221 ± 0.447 | - | 9.847 ± 0.416 | 16.122 ± 3.095 | 35.941 ± 0.759 | 8.259 ± 0.134 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 3.980 ± 0.304 | - | 3.837 ± 0.364 | 4.278 ± 0.159 | 18.356 ± 0.404 | 8.290 ± 0.644 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 16.306 ± 0.188 | - | 16.233 ± 0.149 | 15.362 ± 0.213 | 27.428 ± 0.125 | 16.114 ± 0.131 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 8.077 ± 0.076 | - | 8.540 ± 0.606 | 7.690 ± 4.379 | 14.249 ± 0.302 | 15.889 ± 0.232 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.142 ± 0.010 | - | 1.146 ± 0.013 | 1.626 ± 0.024 | 1.367 ± 0.135 | 1.142 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.596 ± 0.020 | - | 0.603 ± 0.026 | 0.846 ± 0.017 | 1.293 ± 0.614 | 1.143 ± 0.024 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.163 ± 0.026 | - | 1.164 ± 0.015 | 1.169 ± 0.022 | 1.443 ± 0.141 | 1.142 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.634 ± 0.018 | - | 0.655 ± 0.011 | 0.605 ± 0.025 | 0.776 ± 0.108 | 1.148 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 16.152 ± 0.348 | - | 16.247 ± 0.298 | 15.363 ± 0.244 | 19.672 ± 0.147 | 16.121 ± 0.059 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 8.496 ± 0.359 | - | 8.103 ± 0.141 | 7.697 ± 0.157 | 10.062 ± 0.105 | 15.884 ± 0.122 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.152 ± 0.018 | - | 1.156 ± 0.017 | 1.652 ± 0.031 | 1.410 ± 0.098 | 1.141 ± 0.014 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.574 ± 0.018 | - | 0.602 ± 0.026 | 0.858 ± 0.017 | 0.717 ± 0.353 | 1.140 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.165 ± 0.022 | - | 1.164 ± 0.022 | 1.161 ± 0.017 | 1.301 ± 0.179 | 1.138 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.626 ± 0.070 | - | 0.636 ± 0.012 | 0.603 ± 0.021 | 1.257 ± 0.496 | 1.146 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.154 ± 0.005 | 1.154 ± 0.010 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.600 ± 0.004 | 0.596 ± 0.009 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 29.982 ± 0.074 | - | 30.300 ± 0.183 | 63.742 ± 3.139 | 57.702 ± 2.029 | 61.085 ± 11.054 | 64.967 ± 4.535 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 10.912 ± 0.164 | - | 10.884 ± 0.157 | 17.291 ± 0.130 | 37.775 ± 1.560 | 64.797 ± 8.016 | 28.548 ± 12.353 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 114.401 ± 1.495 | - | 112.363 ± 0.827 | 114.472 ± 1.726 | 266.492 ± 1.176 | 187.670 ± 0.571 | 188.191 ± 1.244 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 39.526 ± 0.658 | - | 38.763 ± 0.906 | 38.666 ± 1.249 | 140.878 ± 8.747 | 188.424 ± 0.902 | 73.771 ± 1.220 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 98.425 ± 1.797 | - | 98.455 ± 0.700 | 108.799 ± 0.551 | 104.151 ± 2.503 | 108.230 ± 0.942 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 42.784 ± 1.010 | - | 41.866 ± 0.187 | 41.849 ± 0.640 | 58.676 ± 2.937 | 106.196 ± 1.406 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 89.487 ± 10.465 | - | 86.750 ± 0.402 | 90.711 ± 0.471 | 99.319 ± 1.877 | 94.389 ± 0.793 | 109.858 ± 0.769 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 34.818 ± 0.747 | - | 34.170 ± 0.282 | 34.758 ± 0.273 | 53.769 ± 1.128 | 92.952 ± 0.732 | 45.054 ± 0.427 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 21.185 ± 0.610 | - | 21.506 ± 0.630 | 27.256 ± 0.091 | 65.059 ± 0.428 | 48.917 ± 11.116 | 57.882 ± 4.020 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 4.956 ± 0.070 | - | 4.879 ± 0.098 | 10.208 ± 0.167 | 33.470 ± 0.630 | 50.617 ± 4.024 | 19.658 ± 6.736 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 97.559 ± 1.084 | - | 96.144 ± 0.659 | 97.017 ± 0.476 | 97.841 ± 1.257 | 164.177 ± 1.447 | 167.715 ± 1.340 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 36.282 ± 0.815 | - | 36.702 ± 1.178 | 36.436 ± 1.929 | 55.309 ± 0.966 | 163.742 ± 0.692 | 58.105 ± 1.607 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 95.083 ± 1.872 | - | 95.458 ± 0.882 | 98.672 ± 0.779 | 112.076 ± 1.086 | 104.003 ± 0.731 | 118.398 ± 1.960 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 40.143 ± 0.426 | - | 39.080 ± 1.075 | 40.165 ± 0.321 | 62.566 ± 1.406 | 100.437 ± 0.556 | 50.316 ± 0.585 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 48.655 ± 1.779 | - | 50.169 ± 2.019 | 28.837 ± 0.135 | 27.906 ± 0.405 | 58.058 ± 4.479 | 61.722 ± 4.052 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 12.471 ± 0.238 | - | 12.249 ± 0.199 | 11.476 ± 0.081 | 15.993 ± 0.505 | 58.598 ± 8.607 | 22.961 ± 6.347 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 98.083 ± 0.683 | 97.738 ± 1.059 | unsupported | 108.806 ± 0.382 | 105.946 ± 2.223 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 42.924 ± 0.783 | 41.982 ± 0.581 | unsupported | 41.781 ± 0.170 | 58.051 ± 0.868 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 1.145 ± 0.010 | - | 1.150 ± 0.012 | 1.152 ± 0.013 | 1.162 ± 0.019 | 2.035 ± 4.467 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.591 ± 0.019 | - | 0.601 ± 0.018 | 0.618 ± 0.023 | 1.157 ± 0.012 | 5.786 ± 3.775 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 1.139 ± 0.013 | - | 1.144 ± 0.010 | 1.157 ± 0.016 | 1.169 ± 0.014 | 1.643 ± 1.280 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.588 ± 0.022 | - | 0.598 ± 0.022 | 0.599 ± 0.022 | 0.641 ± 0.039 | 5.991 ± 3.624 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.720 ± 0.015 | - | unsupported | 1.761 ± 0.018 | 1.774 ± 0.026 | 7.220 ± 11.745 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.875 ± 0.007 | - | unsupported | 0.971 ± 5.603 | 1.343 ± 0.077 | 3.747 ± 7.721 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.479 ± 0.021 | - | 0.653 ± 0.023 | 0.763 ± 0.024 | 0.348 ± 0.021 | 0.932 ± 0.119 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.455 ± 0.102 | - | 0.488 ± 0.028 | 0.411 ± 0.026 | 0.484 ± 0.166 | 0.920 ± 0.085 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.240 ± 0.088 | - | 1.141 ± 0.011 | 1.763 ± 0.024 | 1.166 ± 0.013 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.590 ± 0.021 | - | 0.601 ± 0.024 | 0.913 ± 0.011 | 0.642 ± 0.041 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 1.134 ± 0.014 | - | 1.148 ± 0.010 | 1.158 ± 0.012 | 1.173 ± 0.015 | 2.051 ± 8.359 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.590 ± 0.018 | - | 0.599 ± 0.023 | 0.609 ± 0.022 | 0.636 ± 0.023 | 5.245 ± 6.850 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.756 ± 0.016 | - | 1.003 ± 0.009 | 0.796 ± 0.029 | 0.627 ± 0.022 | 1.311 ± 0.029 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.939 ± 0.007 | - | 1.064 ± 0.027 | 0.694 ± 0.019 | 0.829 ± 0.139 | 1.289 ± 0.122 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.726 ± 0.033 | - | 0.001 ± 0.000 | 1.741 ± 0.069 | 1.747 ± 0.040 | 8.013 ± 0.240 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.883 ± 0.019 | - | 0.001 ± 0.000 | 0.897 ± 0.035 | 0.929 ± 0.012 | 5.854 ± 3.274 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.055 ± 0.001 | - | 0.056 ± 0.001 | 0.053 ± 0.004 | 0.102 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.098 ± 0.004 | - | 0.096 ± 0.005 | 0.069 ± 0.004 | 0.119 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.189 ± 0.013 | - | 0.187 ± 0.008 | 0.258 ± 0.019 | 0.217 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.037 ± 0.000 | - | 0.035 ± 0.004 | 0.116 ± 0.010 | 0.070 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.019 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.297 ± 0.026 | - | 0.259 ± 0.034 | 0.922 ± 0.020 | 0.581 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.025 ± 0.000 | 0.036 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.056 ± 0.001 | - | 0.079 ± 0.002 | 0.047 ± 0.001 | 0.056 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.097 ± 0.006 | - | 0.124 ± 0.007 | 0.093 ± 0.001 | 0.136 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.069 ± 0.001 | - | 0.071 ± 0.003 | 0.251 ± 0.014 | 0.277 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.045 ± 0.002 | - | 0.056 ± 0.011 | 0.091 ± 0.006 | 0.096 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.032 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.150 ± 0.008 | - | 0.152 ± 0.004 | 0.613 ± 0.022 | 1.046 ± 0.284 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.036 ± 0.000 | 0.032 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.028 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.346 ± 0.020 | - | 0.340 ± 0.011 | 0.502 ± 0.017 | 0.575 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.624 ± 0.027 | - | 1.628 ± 0.036 | 1.666 ± 0.007 | 1.988 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 5.380 ± 0.053 | - | 5.367 ± 0.030 | 5.360 ± 0.063 | 6.664 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.504 ± 0.030 | - | 1.514 ± 0.055 | 1.309 ± 0.077 | 1.985 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.081 ± 0.000 | - | 0.082 ± 0.009 | 0.077 ± 0.005 | 0.106 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.002 | 0.011 ± 0.002 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.004 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.027 ± 0.002 | 0.042 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 12.280 ± 0.133 | - | 12.437 ± 0.129 | 10.445 ± 0.086 | 15.802 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.653 ± 0.026 | - | 0.649 ± 0.017 | 0.569 ± 0.028 | 0.689 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.042 ± 0.000 | - | 0.044 ± 0.011 | 0.048 ± 0.001 | 0.074 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.152 ± 0.004 | - | 0.156 ± 0.004 | 0.487 ± 0.111 | 0.557 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.601 ± 0.023 | - | 0.607 ± 0.014 | 1.651 ± 0.013 | 2.250 ± 0.252 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.876 ± 0.075 | - | 1.869 ± 0.038 | 6.199 ± 0.122 | 5.355 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.547 ± 0.030 | - | 1.569 ± 0.059 | 1.223 ± 0.028 | 2.908 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.082 ± 0.002 | - | 0.097 ± 0.013 | 0.094 ± 0.012 | 0.121 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.022 ± 0.000 | 0.021 ± 0.000 | 0.065 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.022 ± 0.001 | - | 0.028 ± 0.001 | 0.026 ± 0.000 | 0.056 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 5.216 ± 0.055 | - | 5.242 ± 0.071 | 9.587 ± 0.117 | 26.636 ± 8.796 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.004 ± 0.002 | - | 0.007 ± 0.001 | 0.011 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.246 ± 0.004 | - | 0.249 ± 0.005 | 0.674 ± 0.020 | 0.712 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.018 ± 0.004 | 0.018 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.043 ± 0.001 | - | 0.052 ± 0.007 | 0.046 ± 0.000 | 0.082 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.335 ± 0.011 | - | 0.330 ± 0.014 | 0.336 ± 0.022 | 0.292 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.441 ± 0.016 | - | 1.459 ± 0.020 | 1.337 ± 0.038 | 1.505 ± 0.132 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 4.842 ± 0.041 | - | 4.856 ± 0.055 | 3.955 ± 0.055 | 4.596 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.116 ± 0.176 | - | 1.092 ± 0.028 | 0.717 ± 0.026 | 1.022 ± 0.155 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.009 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.066 ± 0.001 | - | 0.067 ± 0.005 | 0.053 ± 0.003 | 0.105 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.006 ± 0.002 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.015 ± 0.001 | - | 0.017 ± 0.000 | 0.017 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.007 ± 0.003 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.020 ± 0.001 | - | 0.021 ± 0.000 | 0.020 ± 0.004 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 8.936 ± 0.031 | - | 8.768 ± 0.043 | 5.694 ± 0.096 | 7.938 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.513 ± 0.013 | - | 0.521 ± 0.014 | 0.358 ± 0.020 | 0.548 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.035 ± 0.000 | 0.051 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.323 ± 0.015 | - | 0.429 ± 0.011 | 0.419 ± 0.089 | 0.301 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.517 ± 0.021 | - | 0.528 ± 0.013 | 1.317 ± 0.100 | 0.947 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.629 ± 0.040 | - | 1.629 ± 0.035 | 4.608 ± 0.046 | 3.027 ± 0.112 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.093 ± 0.034 | - | 1.111 ± 0.098 | 0.786 ± 0.018 | 1.288 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.067 ± 0.002 | - | 0.074 ± 0.003 | 0.062 ± 0.002 | 0.107 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | 0.020 ± 0.006 | 0.016 ± 0.000 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.020 ± 0.001 | - | 0.025 ± 0.000 | 0.020 ± 0.002 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 4.011 ± 0.044 | - | 3.787 ± 0.052 | 6.106 ± 0.081 | 10.060 ± 1.085 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.004 ± 0.002 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.185 ± 0.008 | - | 0.186 ± 0.017 | 0.430 ± 0.022 | 0.345 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.039 ± 0.001 | - | 0.048 ± 0.004 | 0.035 ± 0.000 | 0.080 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.221 ± 0.015 | - | 0.222 ± 0.003 | 0.146 ± 0.005 | 0.302 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.201 ± 0.031 | - | 1.188 ± 0.011 | 0.740 ± 0.015 | 1.314 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.713 ± 0.101 | - | 3.767 ± 0.068 | 2.265 ± 0.040 | 4.537 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.692 ± 0.009 | - | 0.697 ± 0.013 | 0.358 ± 0.023 | 0.998 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.049 ± 0.001 | - | 0.049 ± 0.000 | 0.029 ± 0.001 | 0.085 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.001 | 0.007 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.013 ± 0.002 | - | 0.014 ± 0.000 | 0.013 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.017 ± 0.001 | - | 0.018 ± 0.000 | 0.015 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 5.544 ± 0.070 | - | 5.559 ± 0.041 | 2.864 ± 0.051 | 7.780 ± 0.328 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.382 ± 0.013 | - | 0.390 ± 0.013 | 0.181 ± 0.005 | 0.506 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | 0.023 ± 0.000 | 0.048 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.226 ± 0.008 | - | 0.312 ± 0.015 | 0.211 ± 0.019 | 0.263 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.423 ± 0.016 | - | 0.433 ± 0.025 | 0.750 ± 0.014 | 0.878 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.290 ± 0.082 | - | 1.302 ± 0.029 | 2.502 ± 0.034 | 2.965 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.711 ± 0.039 | - | 0.771 ± 0.069 | 0.533 ± 0.044 | 1.268 ± 0.768 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.051 ± 0.000 | - | 0.058 ± 0.000 | 0.035 ± 0.004 | 0.087 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.013 ± 0.001 | - | 0.016 ± 0.000 | 0.012 ± 0.001 | 0.021 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | 0.020 ± 0.000 | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.928 ± 0.033 | - | 1.933 ± 0.050 | 4.144 ± 0.038 | 9.477 ± 6.289 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.137 ± 0.007 | - | 0.142 ± 0.004 | 0.193 ± 0.021 | 0.340 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.030 ± 0.000 | - | 0.036 ± 0.000 | 0.023 ± 0.000 | 0.082 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.090 ± 0.001 | - | 0.094 ± 0.004 | 0.127 ± 0.012 | 0.081 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.185 ± 0.010 | - | 0.182 ± 0.006 | 0.175 ± 0.017 | 0.143 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.492 ± 0.017 | - | 0.497 ± 0.017 | 0.573 ± 0.027 | 0.448 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.095 ± 0.004 | - | 0.098 ± 0.003 | 0.102 ± 0.007 | 0.164 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.052 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.003 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.010 ± 0.002 | 0.017 ± 0.000 | 0.058 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.026 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.003 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.755 ± 0.033 | - | 0.733 ± 0.027 | 0.898 ± 0.027 | 0.972 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.048 ± 0.004 | - | 0.048 ± 0.001 | 0.051 ± 0.001 | 0.099 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.026 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.090 ± 0.002 | - | 0.135 ± 0.002 | 0.098 ± 0.001 | 0.110 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.187 ± 0.005 | - | 0.245 ± 0.008 | 0.125 ± 0.002 | 0.172 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.252 ± 0.014 | - | 0.299 ± 0.018 | 0.332 ± 0.027 | 0.669 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.163 ± 0.008 | - | 0.162 ± 0.004 | 0.111 ± 0.002 | 0.167 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.001 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | 0.055 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.009 ± 0.000 | - | 0.012 ± 0.001 | 0.021 ± 0.001 | 0.029 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.002 | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.014 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.339 ± 0.023 | - | 0.360 ± 0.027 | 0.453 ± 0.049 | 0.891 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.029 ± 0.005 | - | 0.029 ± 0.001 | 0.050 ± 0.002 | 0.117 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.000 | 0.056 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.021 ± 0.000 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.219 ± 0.010 | - | 0.216 ± 0.010 | 0.139 ± 0.001 | 0.192 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.547 ± 0.020 | - | 0.552 ± 0.015 | 0.504 ± 0.011 | 0.555 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.643 ± 0.019 | - | 1.741 ± 0.151 | 1.244 ± 0.045 | 1.473 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.333 ± 0.019 | - | 0.342 ± 0.025 | 0.289 ± 0.012 | 0.461 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.001 | - | 0.002 ± 0.000 | 0.003 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.023 ± 0.000 | - | 0.024 ± 0.000 | 0.012 ± 0.000 | 0.035 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.027 ± 0.001 | - | 0.026 ± 0.004 | 0.017 ± 0.001 | 0.039 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.005 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.007 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 2.633 ± 0.052 | - | 2.663 ± 0.065 | 2.363 ± 0.022 | 3.630 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.168 ± 0.017 | - | 0.175 ± 0.011 | 0.073 ± 0.005 | 0.133 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.014 ± 0.002 | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.212 ± 0.014 | - | 0.262 ± 0.012 | 0.195 ± 0.005 | 0.195 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.202 ± 0.012 | - | 0.205 ± 0.012 | 0.645 ± 0.055 | 0.556 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.569 ± 0.015 | - | 0.590 ± 0.084 | 1.345 ± 0.025 | 1.043 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.340 ± 0.013 | - | 0.394 ± 0.012 | 0.276 ± 0.019 | 1.995 ± 0.835 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.024 ± 0.000 | - | 0.030 ± 0.000 | 0.019 ± 0.003 | 0.034 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.025 ± 0.001 | - | 0.032 ± 0.000 | 0.021 ± 0.004 | 0.037 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.008 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.218 ± 0.053 | - | 1.198 ± 0.018 | 2.110 ± 0.018 | 10.990 ± 3.033 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.078 ± 0.002 | - | 0.078 ± 0.002 | 0.099 ± 0.005 | 0.213 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.015 ± 0.002 | - | 0.019 ± 0.000 | 0.020 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.118 ± 0.002 | - | 0.095 ± 0.003 | 0.059 ± 0.006 | 0.218 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.177 ± 0.009 | - | 0.161 ± 0.006 | 0.079 ± 0.000 | 0.260 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.474 ± 0.016 | - | 0.486 ± 0.024 | 0.557 ± 0.029 | 0.578 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.070 ± 0.011 | - | 0.071 ± 0.003 | 0.080 ± 0.001 | 0.140 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | 0.055 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.001 ± 0.000 | - | 0.005 ± 0.002 | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.519 ± 0.026 | - | 0.586 ± 0.010 | 0.622 ± 0.055 | 0.828 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.033 ± 0.001 | - | 0.036 ± 0.000 | 0.051 ± 0.001 | 0.089 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.119 ± 0.005 | - | 0.144 ± 0.003 | 0.088 ± 0.001 | 0.207 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.100 ± 0.001 | - | 0.153 ± 0.003 | 0.139 ± 0.026 | 0.285 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.204 ± 0.014 | - | 0.289 ± 0.005 | 0.387 ± 0.018 | 0.772 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.101 ± 0.003 | - | 0.120 ± 0.011 | 0.090 ± 0.001 | 0.116 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.019 ± 0.001 | 0.061 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.001 | 0.013 ± 0.004 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.008 | 0.016 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.238 ± 0.013 | - | 0.331 ± 0.019 | 0.329 ± 0.025 | 0.689 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.025 ± 0.001 | - | 0.034 ± 0.003 | 0.045 ± 0.002 | 0.112 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.008 ± 0.001 | - | 0.011 ± 0.000 | 0.019 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.784 ± 0.005 | - | 0.785 ± 0.019 | 1.014 ± 0.024 | 1.299 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.930 ± 0.060 | - | 2.928 ± 0.054 | 3.820 ± 0.568 | 3.515 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 9.722 ± 0.117 | - | 9.710 ± 0.046 | 12.450 ± 0.240 | 10.445 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 3.149 ± 0.055 | - | 3.180 ± 0.048 | 2.290 ± 0.057 | 2.951 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.147 ± 0.007 | - | 0.154 ± 0.012 | 0.136 ± 0.016 | 0.202 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.135 ± 0.005 | - | 0.133 ± 0.010 | 0.130 ± 0.017 | 0.144 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.003 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.030 ± 0.001 | - | 0.030 ± 0.000 | 0.045 ± 0.001 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.022 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.057 ± 0.013 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 25.390 ± 0.160 | - | 25.488 ± 0.097 | 17.876 ± 0.179 | 23.793 ± 0.206 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.165 ± 0.023 | - | 1.164 ± 0.005 | 1.026 ± 0.029 | 1.065 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.025 ± 0.001 | - | 0.027 ± 0.001 | 0.038 ± 0.001 | 0.040 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.076 ± 0.005 | - | 0.076 ± 0.002 | 0.104 ± 0.004 | 0.113 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.341 ± 0.010 | - | 0.344 ± 0.019 | 0.975 ± 0.025 | 1.280 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.049 ± 0.014 | - | 1.083 ± 0.006 | 3.838 ± 0.040 | 1.795 ± 0.135 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 3.280 ± 0.061 | - | 3.249 ± 0.098 | 13.510 ± 0.125 | 5.632 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 3.208 ± 0.060 | - | 3.180 ± 0.054 | 2.672 ± 0.082 | 4.768 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.150 ± 0.005 | - | 0.170 ± 0.013 | 0.146 ± 0.016 | 0.154 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.141 ± 0.010 | - | 0.149 ± 0.005 | 0.145 ± 0.015 | 0.179 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.001 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.014 ± 0.001 | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.030 ± 0.002 | - | 0.035 ± 0.000 | 0.042 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.001 | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.039 ± 0.002 | - | 0.046 ± 0.001 | 0.051 ± 0.003 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 11.054 ± 0.147 | - | 11.095 ± 0.128 | 21.172 ± 0.265 | 96.958 ± 57.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.441 ± 0.015 | - | 0.458 ± 0.016 | 1.107 ± 0.051 | 0.578 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.031 ± 0.001 | 0.036 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.079 ± 0.007 | - | 0.087 ± 0.007 | 0.094 ± 0.002 | 0.135 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.671 ± 0.019 | - | 0.675 ± 0.013 | 0.785 ± 0.016 | 0.870 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.551 ± 0.032 | - | 2.550 ± 0.014 | 3.116 ± 0.019 | 2.914 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 8.436 ± 0.096 | - | 8.458 ± 0.040 | 9.206 ± 0.082 | 8.974 ± 0.266 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.829 ± 0.016 | - | 1.850 ± 0.049 | 1.389 ± 0.063 | 1.991 ± 0.100 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.105 ± 0.011 | - | 0.106 ± 0.008 | 0.099 ± 0.008 | 0.139 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.082 ± 0.001 | - | 0.084 ± 0.003 | 0.069 ± 0.005 | 0.142 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.003 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.010 ± 0.001 | - | 0.011 ± 0.000 | 0.016 ± 0.004 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | 0.031 ± 0.001 | 0.036 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.033 ± 0.000 | - | 0.035 ± 0.001 | 0.038 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 14.469 ± 0.071 | - | 14.582 ± 0.104 | 11.046 ± 0.153 | 12.987 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.822 ± 0.020 | - | 0.824 ± 0.008 | 0.682 ± 0.005 | 0.800 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | 0.030 ± 0.001 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.066 ± 0.001 | - | 0.067 ± 0.000 | 0.073 ± 0.012 | 0.111 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.677 ± 0.010 | - | 0.787 ± 0.140 | 0.756 ± 0.028 | 0.868 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.880 ± 0.022 | - | 0.882 ± 0.018 | 3.089 ± 0.026 | 1.647 ± 0.214 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 2.754 ± 0.031 | - | 2.743 ± 0.023 | 10.062 ± 0.087 | 4.614 ± 0.128 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.853 ± 0.062 | - | 1.854 ± 0.092 | 1.488 ± 0.045 | 2.699 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.109 ± 0.004 | - | 0.124 ± 0.005 | 0.093 ± 0.011 | 0.116 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.084 ± 0.004 | - | 0.092 ± 0.003 | 0.079 ± 0.007 | 0.133 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.017 ± 0.004 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.026 ± 0.002 | - | 0.031 ± 0.000 | 0.030 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.002 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | 0.020 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.035 ± 0.000 | - | 0.040 ± 0.001 | 0.039 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 5.965 ± 0.060 | - | 6.013 ± 0.086 | 11.589 ± 0.052 | 21.955 ± 4.973 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.296 ± 0.005 | - | 0.294 ± 0.013 | 0.698 ± 0.014 | 0.422 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.022 ± 0.000 | - | 0.027 ± 0.001 | 0.032 ± 0.001 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.069 ± 0.001 | - | 0.076 ± 0.001 | 0.072 ± 0.001 | 0.114 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.423 ± 0.018 | - | unsupported | 0.219 ± 0.013 | 0.517 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.713 ± 0.027 | - | unsupported | 1.277 ± 0.019 | 1.995 ± 0.208 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 4.851 ± 0.035 | - | unsupported | 3.401 ± 0.018 | 4.618 ± 0.310 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.085 ± 0.026 | - | unsupported | 0.721 ± 0.020 | 0.857 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.052 ± 0.003 | - | unsupported | 0.037 ± 0.002 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.048 ± 0.008 | - | unsupported | 0.029 ± 0.001 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.020 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 8.656 ± 0.061 | - | unsupported | 5.659 ± 0.069 | 6.855 ± 0.146 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.410 ± 0.012 | - | unsupported | 0.249 ± 0.012 | 0.326 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.038 ± 0.000 | - | unsupported | 0.031 ± 0.001 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.427 ± 0.013 | - | unsupported | 0.332 ± 0.012 | 0.506 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.582 ± 0.020 | - | unsupported | 1.270 ± 0.018 | 0.915 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.619 ± 0.091 | - | unsupported | 4.518 ± 0.244 | 2.325 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.120 ± 0.080 | - | unsupported | 0.819 ± 0.007 | 1.535 ± 0.070 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.058 ± 0.001 | - | unsupported | 0.038 ± 0.002 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.055 ± 0.002 | - | unsupported | 0.036 ± 0.002 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.003 ± 0.001 | - | unsupported | 0.008 ± 0.000 | 0.008 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.023 ± 0.001 | - | unsupported | 0.018 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.875 ± 0.060 | - | unsupported | 6.436 ± 0.023 | 15.483 ± 1.789 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.144 ± 0.004 | - | unsupported | 0.259 ± 0.015 | 0.209 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.044 ± 0.002 | - | unsupported | 0.031 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.038 ± 0.034 | - | unsupported | 1.220 ± 0.025 | 2.564 ± 0.043 | 1.941 ± 0.110 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.071 ± 0.001 | - | unsupported | 0.038 ± 0.002 | 0.096 ± 0.010 | 0.086 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.125 ± 0.009 | - | unsupported | 0.047 ± 0.001 | 0.138 ± 0.003 | 0.149 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.300 ± 0.015 | - | unsupported | 0.352 ± 0.019 | 0.342 ± 0.018 | 0.552 ± 0.246 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.503 ± 0.022 | - | unsupported | 0.473 ± 0.044 | 1.126 ± 0.089 | 1.294 ± 1.058 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.100 ± 0.006 | - | unsupported | 0.039 ± 0.003 | 0.104 ± 0.027 | 0.067 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.160 ± 0.019 | - | unsupported | 0.051 ± 0.010 | 0.154 ± 0.008 | 0.116 ± 0.026 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.174 ± 0.024 | - | unsupported | 0.133 ± 0.013 | 0.540 ± 0.115 | 0.496 ± 0.015 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.426 ± 0.025 | - | unsupported | 0.441 ± 0.022 | 0.728 ± 0.023 | 0.280 ± 0.022 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.036 ± 0.001 | - | unsupported | 0.025 ± 0.004 | 0.130 ± 0.015 | 0.043 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.045 ± 0.002 | - | unsupported | 0.033 ± 0.000 | 0.155 ± 0.010 | 0.066 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.142 ± 0.005 | - | unsupported | 0.215 ± 0.011 | 0.260 ± 0.021 | 0.120 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.237 ± 0.020 | - | unsupported | 0.512 ± 0.047 | 1.044 ± 0.061 | 0.270 ± 0.018 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.046 ± 0.008 | - | unsupported | 0.037 ± 0.001 | 0.120 ± 0.010 | 0.044 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.058 ± 0.002 | - | unsupported | 0.055 ± 0.007 | 0.151 ± 0.003 | 0.065 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.087 ± 0.000 | - | unsupported | 0.251 ± 0.010 | 0.285 ± 0.020 | 0.117 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.213 ± 0.007 | - | 0.211 ± 0.021 | 0.210 ± 0.012 | 0.380 ± 0.032 | 0.165 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | 0.050 ± 0.001 | 0.056 ± 0.002 | 0.036 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.032 ± 0.004 | - | 0.033 ± 0.000 | 0.062 ± 0.001 | 0.065 ± 0.011 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.083 ± 0.001 | - | 0.084 ± 0.002 | 0.113 ± 0.016 | 0.112 ± 0.006 | 0.084 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.091 ± 0.003 | - | 0.094 ± 0.002 | 0.255 ± 0.023 | 0.481 ± 0.064 | 0.157 ± 0.014 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.035 ± 0.000 | - | 0.036 ± 0.000 | 0.064 ± 0.001 | 0.056 ± 0.002 | 0.036 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.032 ± 0.001 | - | 0.046 ± 0.001 | 0.086 ± 0.006 | 0.068 ± 0.010 | 0.052 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.044 ± 0.002 | - | 0.045 ± 0.002 | 0.135 ± 0.010 | 0.182 ± 0.004 | 0.083 ± 0.002 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 19.519 ± 0.127 | - | 20.082 ± 0.168 | 42.317 ± 0.358 | 58.759 ± 0.866 | 40.265 ± 10.230 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 15.136 ± 0.147 | - | 15.193 ± 0.097 | 15.898 ± 0.771 | 54.577 ± 1.001 | 31.605 ± 5.547 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 13.050 ± 0.071 | - | 12.766 ± 0.106 | 11.924 ± 0.159 | 15.740 ± 0.381 | 14.669 ± 0.239 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 12.050 ± 0.262 | - | 9.223 ± 0.200 | 5.966 ± 0.149 | 12.078 ± 0.572 | 8.917 ± 0.282 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 6.222 ± 0.117 | - | 6.212 ± 0.054 | 4.704 ± 0.032 | 5.652 ± 0.119 | 5.269 ± 0.092 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 8.919 ± 0.092 | - | 8.750 ± 0.170 | 6.495 ± 0.112 | 8.394 ± 0.622 | 7.816 ± 0.113 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 7.825 ± 0.055 | - | 7.894 ± 0.113 | 5.864 ± 0.030 | 6.707 ± 0.093 | 6.367 ± 0.087 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 11.428 ± 0.150 | - | 11.534 ± 0.243 | 7.322 ± 0.216 | 9.694 ± 0.137 | 9.021 ± 0.044 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 13.358 ± 0.077 | - | 13.205 ± 0.130 | 9.430 ± 0.056 | 22.563 ± 0.307 | 9.197 ± 0.549 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 14.038 ± 0.235 | - | 14.013 ± 0.331 | 9.395 ± 0.072 | 21.649 ± 1.375 | 8.697 ± 0.083 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.289 ± 0.013 | 0.302 ± 0.012 | unsupported | 0.234 ± 0.003 | 0.554 ± 0.028 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 4.359 ± 0.045 | 4.559 ± 0.023 | unsupported | 4.594 ± 0.034 | 6.365 ± 0.038 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.375 ± 0.011 | 0.401 ± 0.011 | unsupported | 0.201 ± 0.062 | 1.602 ± 0.266 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.244 ± 0.074 | 4.389 ± 0.068 | unsupported | 2.703 ± 0.024 | 9.177 ± 0.560 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 18.289 ± 0.182 | - | 18.521 ± 0.201 | 15.714 ± 0.145 | 31.783 ± 0.767 | 19.799 ± 2.018 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 12.831 ± 0.519 | - | 12.103 ± 0.233 | 8.851 ± 1.781 | 19.218 ± 0.160 | 13.179 ± 0.026 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 10.406 ± 0.039 | 10.009 ± 0.057 | 4.290 ± 0.042 | 35.766 ± 0.248 | 4.576 ± 0.047 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 7.557 ± 0.068 | 7.236 ± 0.076 | 2.993 ± 0.116 | 43.425 ± 1.590 | 4.202 ± 0.023 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 13.024 ± 0.193 | - | 13.504 ± 0.213 | 20.904 ± 0.280 | 30.288 ± 0.231 | 22.248 ± 17.660 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 12.013 ± 0.107 | - | 11.758 ± 0.188 | 11.591 ± 0.478 | 25.117 ± 7.350 | 22.412 ± 15.650 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.152 ± 0.017 | - | 1.151 ± 0.011 | 1.170 ± 0.012 | 14.308 ± 0.775 | 1.542 ± 0.142 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.597 ± 0.011 | - | 0.609 ± 0.022 | 1.169 ± 0.029 | 9.607 ± 0.897 | 1.528 ± 0.083 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 10.021 ± 0.062 | - | 9.922 ± 0.032 | 15.920 ± 0.178 | 12.043 ± 0.178 | 13.030 ± 0.354 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 11.221 ± 0.352 | - | 11.305 ± 0.263 | 42.522 ± 0.297 | 16.693 ± 0.239 | 16.511 ± 2.375 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 10.061 ± 0.059 | - | 9.970 ± 0.067 | 15.836 ± 0.284 | 11.920 ± 0.203 | 13.159 ± 0.439 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 11.361 ± 0.159 | - | 11.406 ± 0.180 | 42.010 ± 0.505 | 16.926 ± 0.184 | 16.642 ± 2.263 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.938 ± 0.009 | 0.923 ± 0.012 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 17.536 ± 0.456 | 17.608 ± 0.101 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.217 ± 0.017 | 1.189 ± 0.029 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 13.065 ± 0.252 | 12.938 ± 0.461 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.879 ± 0.008 | 0.857 ± 0.014 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 17.288 ± 0.108 | 17.149 ± 0.079 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.138 ± 0.016 | 1.121 ± 0.017 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 11.989 ± 0.359 | 11.917 ± 1.105 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 13.052 ± 0.083 | - | 12.676 ± 0.106 | 11.861 ± 0.208 | 15.705 ± 0.220 | 14.820 ± 0.232 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 12.156 ± 0.066 | - | 9.293 ± 0.122 | 6.019 ± 0.103 | 12.008 ± 0.147 | 8.909 ± 0.263 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 32.053 ± 0.445 | 31.889 ± 0.248 | 68.292 ± 0.341 | 38.811 ± 0.141 | 42.262 ± 9.070 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 27.031 ± 0.163 | 27.155 ± 0.582 | 153.928 ± 1.917 | 48.248 ± 0.295 | 48.203 ± 3.106 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 19.605 ± 0.329 | - | 20.754 ± 0.287 | 15.110 ± 0.552 | 113.588 ± 4.896 | 19.002 ± 0.189 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 14.138 ± 0.234 | - | 14.373 ± 0.194 | 8.089 ± 0.164 | 107.830 ± 0.645 | 13.427 ± 0.251 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.067 ± 0.001 | 0.064 ± 0.001 | unsupported | 0.071 ± 0.015 | 0.023 ± 0.009 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 1.111 ± 0.019 | 1.085 ± 0.041 | unsupported | 1.162 ± 0.043 | 0.488 ± 0.409 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.036 ± 0.003 | 0.037 ± 0.002 | unsupported | 0.040 ± 0.003 | 0.092 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.482 ± 0.007 | 0.493 ± 0.007 | unsupported | 0.505 ± 0.014 | 0.327 ± 0.260 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.030 ± 0.003 | 0.032 ± 0.001 | unsupported | 0.064 ± 0.005 | 0.174 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.559 ± 0.004 | 0.552 ± 0.041 | unsupported | 0.989 ± 0.054 | 2.032 ± 0.095 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.020 ± 0.001 | unsupported | 0.054 ± 0.018 | 0.103 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.267 ± 0.003 | 0.270 ± 0.004 | unsupported | 0.461 ± 0.029 | 0.822 ± 0.015 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.100 ± 0.001 | 0.107 ± 0.007 | unsupported | 0.143 ± 0.001 | 0.142 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.774 ± 0.068 | 1.612 ± 0.006 | unsupported | 2.388 ± 0.050 | 1.447 ± 0.066 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.050 ± 0.004 | unsupported | 0.067 ± 0.000 | 0.098 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.740 ± 0.015 | 0.743 ± 0.008 | unsupported | 0.998 ± 0.004 | 0.794 ± 0.085 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.043 ± 0.010 | 0.054 ± 0.007 | unsupported | 0.110 ± 0.001 | 0.145 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.961 ± 0.082 | 0.981 ± 0.071 | unsupported | 0.680 ± 0.009 | 1.963 ± 0.037 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.088 ± 0.006 | 0.100 ± 0.003 | unsupported | 0.050 ± 0.002 | 0.166 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.627 ± 0.024 | 0.701 ± 0.028 | unsupported | 0.266 ± 0.003 | 1.456 ± 0.123 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.060 ± 0.012 | 0.067 ± 0.008 | unsupported | 0.071 ± 0.003 | 0.252 ± 0.015 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.286 ± 0.050 | 1.325 ± 0.083 | unsupported | 0.738 ± 0.023 | 3.117 ± 0.033 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.100 ± 0.008 | 0.110 ± 0.003 | unsupported | 0.042 ± 0.001 | 0.221 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.831 ± 0.033 | 0.890 ± 0.012 | unsupported | 0.334 ± 0.007 | 1.809 ± 0.075 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.076 ± 0.010 | 0.092 ± 0.015 | unsupported | unsupported | 0.267 ± 0.015 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.708 ± 0.094 | 1.812 ± 0.112 | unsupported | unsupported | 4.640 ± 0.174 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.133 ± 0.002 | 0.147 ± 0.027 | unsupported | unsupported | 0.268 ± 0.010 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.089 ± 0.063 | 1.197 ± 0.055 | unsupported | unsupported | 2.537 ± 0.179 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.008 ± 0.000 | 0.011 ± 0.000 | unsupported | 0.009 ± 0.000 | 0.048 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.159 ± 0.003 | 0.167 ± 0.004 | unsupported | 0.156 ± 0.003 | 0.230 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.013 ± 0.001 | 0.015 ± 0.000 | unsupported | 0.010 ± 0.000 | 0.020 ± 0.020 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.085 ± 0.007 | 0.093 ± 0.002 | unsupported | 0.054 ± 0.007 | 0.172 ± 0.008 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.025 ± 0.005 | 0.032 ± 0.003 | unsupported | 0.060 ± 0.004 | 0.141 ± 0.019 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.487 ± 0.092 | 0.505 ± 0.089 | unsupported | 0.789 ± 0.051 | 1.777 ± 0.076 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.038 ± 0.012 | 0.047 ± 0.009 | unsupported | 0.066 ± 0.003 | 0.098 ± 0.038 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.295 ± 0.036 | 0.325 ± 0.034 | unsupported | 0.399 ± 0.012 | 1.117 ± 0.046 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.024 ± 0.003 | 0.025 ± 0.001 | unsupported | 0.056 ± 0.002 | 0.113 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.428 ± 0.033 | 0.417 ± 0.041 | unsupported | 1.077 ± 0.015 | 1.371 ± 0.080 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.017 ± 0.002 | 0.017 ± 0.001 | unsupported | 0.050 ± 0.002 | 0.095 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.200 ± 0.013 | 0.199 ± 0.009 | unsupported | 0.452 ± 0.008 | 0.841 ± 0.162 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.025 ± 0.000 | 0.025 ± 0.001 | unsupported | 0.055 ± 0.001 | 0.114 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.452 ± 0.045 | 0.448 ± 0.017 | unsupported | 1.038 ± 0.046 | 1.434 ± 0.081 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.016 ± 0.001 | 0.020 ± 0.012 | unsupported | 0.052 ± 0.004 | 0.097 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.204 ± 0.007 | 0.208 ± 0.014 | unsupported | 0.461 ± 0.007 | 0.799 ± 0.028 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.060 ± 0.008 | 0.073 ± 0.007 | unsupported | 0.077 ± 0.005 | 0.232 ± 0.043 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.267 ± 0.021 | 1.304 ± 0.036 | unsupported | 0.800 ± 0.007 | 2.976 ± 0.089 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.104 ± 0.011 | 0.112 ± 0.021 | unsupported | 0.041 ± 0.003 | 0.205 ± 0.029 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.819 ± 0.111 | 0.878 ± 0.017 | unsupported | 0.322 ± 0.003 | 2.143 ± 0.068 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.072 ± 0.001 | 0.072 ± 0.001 | unsupported | 0.127 ± 0.001 | 0.205 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.306 ± 0.029 | 1.277 ± 0.034 | unsupported | 2.173 ± 0.049 | 3.010 ± 0.163 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.038 ± 0.001 | 0.038 ± 0.001 | unsupported | 0.090 ± 0.002 | 0.145 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.545 ± 0.015 | 0.553 ± 0.011 | unsupported | 0.856 ± 0.005 | 1.466 ± 0.035 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.623 ± 0.002 | 1.058 ± 0.010 | unsupported | 0.264 ± 0.002 | 0.157 ± 0.029 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 10.587 ± 0.263 | 19.595 ± 1.053 | unsupported | 5.958 ± 0.246 | 1.450 ± 0.042 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.453 ± 0.002 | 0.965 ± 0.019 | unsupported | 0.188 ± 0.010 | 0.089 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 5.817 ± 0.126 | 16.409 ± 0.510 | unsupported | 2.363 ± 0.030 | 0.798 ± 0.031 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 44.409 ± 0.106 | - | unsupported | 43.930 ± 0.227 | - | 44.983 ± 0.457 | 44.449 ± 0.209 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 23.575 ± 0.452 | - | unsupported | 23.611 ± 0.415 | - | 42.608 ± 0.215 | 22.677 ± 0.309 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 34.197 ± 0.647 | - | unsupported | 29.082 ± 0.292 | - | 31.489 ± 0.169 | 31.487 ± 0.282 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 16.244 ± 0.303 | - | unsupported | 16.377 ± 2.412 | - | 30.791 ± 1.247 | 14.323 ± 0.228 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 19.978 ± 0.450 | - | unsupported | 28.975 ± 0.252 | - | 20.723 ± 0.078 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 16.181 ± 0.526 | - | unsupported | 16.049 ± 0.185 | - | 19.556 ± 0.261 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 43.284 ± 0.149 | - | unsupported | 43.064 ± 0.259 | - | 43.859 ± 0.789 | 44.234 ± 0.085 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 23.561 ± 0.368 | - | unsupported | 23.497 ± 0.340 | - | 41.328 ± 0.428 | 22.445 ± 0.373 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 22.511 ± 0.070 | - | unsupported | 20.644 ± 0.131 | - | 23.456 ± 0.197 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 14.266 ± 0.162 | - | unsupported | 10.536 ± 0.140 | - | 11.898 ± 0.043 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 22.654 ± 0.106 | - | unsupported | 20.832 ± 0.140 | - | 23.208 ± 0.100 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 14.260 ± 0.183 | - | unsupported | 10.434 ± 0.096 | - | 11.723 ± 0.034 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 44.119 ± 0.256 | - | unsupported | 43.292 ± 0.223 | - | 44.156 ± 0.493 | 44.266 ± 0.482 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 23.997 ± 0.308 | - | unsupported | 23.771 ± 4.455 | - | 42.235 ± 0.378 | 22.938 ± 0.365 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 31.402 ± 0.152 | - | unsupported | 28.729 ± 0.276 | - | 29.069 ± 0.198 | 30.060 ± 0.185 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 16.287 ± 0.560 | - | unsupported | 15.983 ± 0.207 | - | 28.079 ± 1.450 | 15.745 ± 3.020 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.328 ± 0.008 | unsupported | unsupported | 0.360 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 5.458 ± 0.041 | unsupported | unsupported | 6.333 ± 0.050 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.476 ± 0.006 | unsupported | unsupported | 0.326 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 4.702 ± 0.033 | unsupported | unsupported | 3.449 ± 0.083 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 44.428 ± 0.572 | - | unsupported | 43.590 ± 0.357 | - | 44.621 ± 0.240 | 44.152 ± 0.670 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 23.646 ± 0.519 | - | unsupported | 23.788 ± 0.810 | - | 41.658 ± 1.090 | 22.718 ± 0.271 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 75.701 ± 0.318 | - | 0.001 ± 0.000 | 74.295 ± 0.280 | 75.394 ± 0.794 | 87.505 ± 2.841 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 34.779 ± 0.306 | - | 0.001 ± 0.000 | 27.742 ± 0.533 | 44.026 ± 1.533 | 85.528 ± 1.350 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 51.889 ± 1.430 | - | 51.438 ± 0.278 | 54.807 ± 0.243 | 54.711 ± 0.183 | 57.543 ± 1.535 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 21.274 ± 0.176 | - | 21.662 ± 0.589 | 21.515 ± 0.460 | 30.013 ± 0.184 | 56.101 ± 1.346 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 149.952 ± 0.988 | - | 150.539 ± 0.575 | 151.565 ± 2.093 | 151.837 ± 3.012 | 166.939 ± 1.730 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 55.777 ± 1.097 | - | 55.629 ± 2.641 | 53.542 ± 1.431 | 86.123 ± 2.163 | 169.147 ± 7.887 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 41.719 ± 0.389 | - | 41.954 ± 0.237 | 54.184 ± 0.644 | 46.892 ± 0.863 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.204 ± 0.500 | - | 16.916 ± 0.237 | 22.812 ± 0.753 | 27.713 ± 0.797 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 142.670 ± 2.111 | - | 0.001 ± 0.000 | 87.008 ± 0.486 | 96.535 ± 1.461 | 151.450 ± 2.100 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 34.538 ± 0.303 | - | 0.001 ± 0.000 | 33.768 ± 0.970 | 38.518 ± 0.526 | 148.460 ± 1.388 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 83.348 ± 3.314 | - | 0.001 ± 0.000 | 59.457 ± 0.486 | 76.328 ± 0.335 | 197.614 ± 10.952 | 75.200 ± 1.418 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 38.565 ± 0.911 | - | 0.001 ± 0.000 | 61.332 ± 0.588 | 40.756 ± 0.931 | 193.697 ± 3.806 | 36.190 ± 2.283 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 40.825 ± 0.138 | - | 40.937 ± 0.125 | 48.909 ± 0.540 | 45.224 ± 1.674 | 62.934 ± 0.467 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 17.437 ± 0.348 | - | 17.728 ± 0.401 | 19.513 ± 0.518 | 26.439 ± 0.552 | 61.017 ± 0.875 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 40.861 ± 0.183 | - | 41.060 ± 0.199 | 44.951 ± 0.258 | 44.120 ± 1.440 | 62.092 ± 1.297 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 17.917 ± 0.440 | - | 18.071 ± 0.151 | 17.158 ± 0.366 | 26.461 ± 0.238 | 60.515 ± 0.480 | - |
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
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.145442 | 384090.12 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.798761 | 174922.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.031728 | 189483.00 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.073804 | 317112.75 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 3.186397 | 199149.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 3.553300 | 222081.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 18.465319 | 1154082.44 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 18.466238 | 1154139.88 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.600276 | 600017.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.536217 | 596013.56 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.857831 | 553614.44 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 3.736863 | 233553.94 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 4.625420 | 289088.75 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 4.834625 | 302164.06 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 101.838846 | 6364927.88 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 73.506124 | 4594132.75 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 69.742300 | 4358893.75 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 72.939209 | 4558700.56 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 25.639397 | 1602462.31 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.214472 | 200904.50 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.997766 | 374860.38 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.415697 | 400981.06 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 146.838867 | 9177429.19 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 43.243143 | 2702696.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 67.897887 | 4243617.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 70.219262 | 4388703.88 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.012747 | 938296.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.771735 | 923233.44 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 280.575073 | 17535942.06 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 281.726385 | 17607899.06 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 19.473639 | 1217102.44 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 19.031080 | 1189442.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 209.035531 | 13064720.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 207.002988 | 12937686.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 14.069828 | 879364.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 13.706570 | 856660.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 276.609441 | 17288090.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 274.376500 | 17148531.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 18.214984 | 1138436.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.936013 | 1121000.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 191.818259 | 11988641.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 190.669989 | 11916874.31 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.464661 | 22885.33 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.552552 | 71133.62 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.308214 | 67315.84 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.108261 | 64191.58 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 3.907203 | 488400.38 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.297808 | 1162226.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.884704 | 1110588.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.682754 | 1085344.25 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.907457 | 92304.02 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.549391 | 39834.23 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.319185 | 36237.27 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.381995 | 37218.67 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.615397 | 326924.62 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.042438 | 505304.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.857988 | 482248.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.942355 | 492794.38 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.163771 | 174433.92 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.080863 | 63763.48 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.933653 | 30213.33 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.027206 | 31675.09 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.255903 | 2031987.88 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.915913 | 989489.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.472714 | 559089.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.416003 | 552000.38 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.597370 | 103083.91 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.453014 | 53953.34 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.300165 | 20315.08 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.306796 | 20418.69 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.574543 | 821817.88 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.687221 | 460902.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.134785 | 266848.12 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.156269 | 269533.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.074070 | 141782.34 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.179488 | 143429.50 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.383143 | 99736.61 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.821807 | 106590.73 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.576591 | 1447073.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.104086 | 2388010.75 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.188434 | 1773554.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.898608 | 1612326.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.254707 | 97729.80 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.296598 | 67134.34 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.102293 | 48473.33 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.203776 | 50059.00 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.348940 | 793617.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.986599 | 998324.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.916217 | 739527.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.940601 | 742575.12 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.276198 | 144940.59 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.044237 | 110066.20 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.754093 | 43032.70 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.485726 | 54464.47 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.704096 | 1963012.00 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.442509 | 680313.62 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.687306 | 960913.25 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.845161 | 980645.12 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.613328 | 165833.25 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.176035 | 49625.55 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.648373 | 88255.83 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.385214 | 99768.97 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.651297 | 1456412.12 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.125167 | 265645.88 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.012051 | 626506.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.605831 | 700728.88 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.097261 | 251519.70 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.512142 | 70502.22 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.859762 | 60308.78 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.318937 | 67483.39 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.938983 | 3117372.88 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.900491 | 737561.38 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.284499 | 1285562.38 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.600505 | 1325063.12 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.116000 | 220562.50 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.683472 | 41929.25 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.376178 | 99627.78 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.032301 | 109879.70 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.475365 | 1809420.62 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.675599 | 334449.88 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.649262 | 831157.75 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.117077 | 889634.62 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.065947 | 266655.42 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.840379 | 75630.92 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.876183 | 91815.36 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 37.120950 | 4640118.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.666500 | 1708312.50 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.498850 | 1812356.25 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.181874 | 268466.78 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.502680 | 132854.38 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.423082 | 147235.66 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 20.299856 | 2537482.00 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.714449 | 1089306.12 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.577877 | 1197234.62 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.071984 | 47999.75 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.569173 | 8893.33 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.506030 | 7906.72 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.689333 | 10770.83 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.839119 | 229889.88 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.244020 | 155502.50 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.272055 | 159006.88 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.337336 | 167167.00 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.296629 | 20259.83 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.632732 | 9886.44 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.819501 | 12804.70 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.958781 | 14980.95 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.376968 | 172121.00 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.432520 | 54065.00 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.683740 | 85467.50 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.742028 | 92753.50 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.012999 | 140828.11 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.836423 | 59944.11 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.629783 | 25465.36 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.052677 | 32073.08 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.214483 | 1776810.38 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.314793 | 789349.12 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.897838 | 487229.75 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.037918 | 504739.75 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.249452 | 97647.69 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.230938 | 66108.41 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.404155 | 37564.92 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.025010 | 47265.78 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.933292 | 1116661.50 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.193967 | 399245.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.358793 | 294849.12 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.599676 | 324959.50 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.227437 | 112928.70 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.575740 | 55870.94 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.509436 | 23584.94 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.568535 | 24508.36 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.971831 | 1371478.88 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.617705 | 1077213.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.425776 | 428222.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.333470 | 416683.75 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.080229 | 95003.58 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.204149 | 50064.83 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.056818 | 16512.78 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.057721 | 16526.89 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.729554 | 841194.25 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.616712 | 452089.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.598255 | 199781.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.593651 | 199206.38 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.322500 | 114414.06 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.545832 | 55403.62 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.567975 | 24499.61 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.575808 | 24622.00 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.468505 | 1433563.12 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.303359 | 1037919.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.614443 | 451805.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.583232 | 447904.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.211139 | 97049.05 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.310301 | 51723.45 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.048078 | 16376.22 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.307852 | 20435.19 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.390244 | 798780.50 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.688210 | 461026.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.631057 | 203882.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.661512 | 207689.00 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.867910 | 232311.09 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.903312 | 76614.25 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.866514 | 60414.28 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.686488 | 73226.38 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.806998 | 2975874.75 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.396982 | 799622.75 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.137931 | 1267241.38 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.432171 | 1304021.38 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.132917 | 205201.83 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.635053 | 41172.70 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.641012 | 103765.81 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.189358 | 112333.72 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.146868 | 2143358.50 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.575404 | 321925.50 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.555239 | 819404.88 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.026809 | 878351.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.137419 | 205272.17 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.101232 | 126581.75 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.615460 | 72116.56 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.600463 | 71882.23 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 24.082676 | 3010334.50 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.383398 | 2172924.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.444972 | 1305621.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.218373 | 1277296.62 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.294843 | 145231.92 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.745367 | 89771.36 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.410145 | 37658.52 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.461574 | 38462.09 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.724958 | 1465619.75 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.851784 | 856473.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.356357 | 544544.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.421627 | 552703.38 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.055177 | 157112.14 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.884779 | 263824.67 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 39.840405 | 622506.33 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 67.695855 | 1057747.73 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.597064 | 1449633.00 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 47.667285 | 5958410.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 84.692256 | 10586532.00 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 156.761249 | 19595156.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.673977 | 88655.89 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.025254 | 187894.59 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 28.988014 | 452937.72 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 61.762056 | 965032.12 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.384054 | 798006.75 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.900599 | 2362574.88 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 46.539696 | 5817462.00 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 131.272360 | 16409045.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 5.765237 | 360327.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 5.255435 | 328464.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 101.331559 | 6333222.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 87.323054 | 5457690.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 5.217420 | 326088.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.613626 | 475851.62 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 55.186610 | 3449163.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 75.239427 | 4702464.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013824 | 864.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001583 | 98.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013619 | 851.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001606 | 100.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013384 | 836.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006269 | 391.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000179 | 11.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.013020 | 813.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006284 | 392.75 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000211 | 13.19 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.012964 | 810.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.004575 | 285.94 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.001860 | 116.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.012972 | 810.75 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.005745 | 359.06 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000073 | 4.56 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.012129 | 758.06 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003237 | 202.31 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000096 | 6.00 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.012352 | 772.00 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003446 | 215.38 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`tenferro-trace`, 27.644 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`julia-base`, 47.875 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`julia-base`, 47.875 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 61.747 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 32.514 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`julia-base`, 32.514 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 18.9x faster than the slowest successful cell (`pytorch-cpu`, 28.481 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 19.9x faster than the slowest successful cell (`pytorch-cpu`, 28.481 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 28.481 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 28.481 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 14.9x faster than the slowest successful cell (`pytorch-cpu`, 13.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`pytorch-cpu`, 13.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`pytorch-cpu`, 13.482 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 16.7x faster than the slowest successful cell (`pytorch-cpu`, 27.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 19.2x faster than the slowest successful cell (`pytorch-cpu`, 27.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 27.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 27.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 12.908 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`pytorch-cpu`, 12.908 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 50.617 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`julia-base`, 50.617 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.0x faster than the slowest successful cell (`julia-base`, 5.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 5.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 10.0x faster than the slowest successful cell (`julia-base`, 5.991 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6943.5x faster than the slowest successful cell (`julia-base`, 8.013 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4304.2x faster than the slowest successful cell (`julia-base`, 5.854 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`jax-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`jax-cpu`, 0.056 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `julia-base` is 10.3x faster than the slowest successful cell (`jax-cpu`, 43.425 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 14.5x faster than the slowest successful cell (`jax-cpu`, 43.425 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 12.2x faster than the slowest successful cell (`jax-cpu`, 14.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`jax-cpu`, 14.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 12.4x faster than the slowest successful cell (`jax-cpu`, 14.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`jax-cpu`, 9.607 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`jax-cpu`, 9.607 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 13.3x faster than the slowest successful cell (`jax-cpu`, 107.830 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 13.5x faster than the slowest successful cell (`tenferro-eager`, 19.595 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 10.9x faster than the slowest successful cell (`tenferro-eager`, 0.965 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 20.6x faster than the slowest successful cell (`tenferro-eager`, 16.409 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 84709.7x faster than the slowest successful cell (`julia-base`, 87.505 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 72053.9x faster than the slowest successful cell (`julia-base`, 85.528 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 144100.7x faster than the slowest successful cell (`julia-base`, 151.450 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 114729.7x faster than the slowest successful cell (`julia-base`, 148.460 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 202059.0x faster than the slowest successful cell (`julia-base`, 197.614 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 160080.0x faster than the slowest successful cell (`julia-base`, 193.697 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 119.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 74.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 62.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 151.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 128.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 14531.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 145.3x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12330.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 30.8x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 259860.1 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2598.6x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 226146.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 565.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 255409.6 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2554.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 207446.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 518.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 137236.9 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1372.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 110923.7 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 277.3x faster than the bound.
