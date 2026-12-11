# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261211_185950/run.yaml`
- Timestamp: `2026-12-11T18:59:50.053152+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261211_185950`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261211_185950/cpu_public_api_t1_20261211_185950.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261211_185950/cpu_public_api_t4_20261211_185950.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.855 ± 0.015 | - | 3.729 ± 0.042 | 4.757 ± 0.061 | 4.080 ± 0.024 | 4.140 ± 0.371 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.647 ± 0.018 | - | 2.660 ± 0.012 | 2.316 ± 0.011 | 3.316 ± 0.068 | 4.308 ± 2.875 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 129.625 ± 0.553 | - | 132.090 ± 8.036 | 126.811 ± 4.207 | 124.893 ± 0.921 | 147.636 ± 4.702 | 152.002 ± 5.447 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 44.572 ± 2.388 | - | 43.419 ± 0.770 | 43.212 ± 0.256 | 69.794 ± 5.662 | 147.640 ± 5.970 | 65.052 ± 6.381 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 114.982 ± 8.391 | - | 128.029 ± 10.391 | 102.735 ± 1.793 | 98.757 ± 1.376 | 144.166 ± 3.946 | 153.671 ± 0.791 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 42.332 ± 1.130 | - | 42.229 ± 0.585 | 32.495 ± 0.982 | 53.976 ± 3.611 | 134.716 ± 4.195 | 58.789 ± 0.830 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 51.270 ± 0.182 | - | 50.831 ± 0.705 | 51.397 ± 0.190 | 73.990 ± 0.403 | 51.354 ± 0.231 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 26.150 ± 0.151 | - | 26.261 ± 0.095 | 31.938 ± 0.034 | 32.072 ± 0.291 | 25.876 ± 17.578 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 51.093 ± 0.309 | - | unsupported | 52.007 ± 0.148 | 74.254 ± 0.227 | 51.682 ± 5.538 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 26.157 ± 0.710 | - | unsupported | 32.199 ± 2.293 | 32.576 ± 1.804 | 29.621 ± 4.655 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.780 ± 0.096 | - | 7.790 ± 0.024 | 11.967 ± 0.162 | 12.446 ± 0.043 | 11.890 ± 0.119 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 10.237 ± 0.053 | - | 10.289 ± 0.023 | 14.534 ± 0.044 | 18.695 ± 0.159 | 18.683 ± 0.260 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 72.209 ± 0.420 | - | 72.084 ± 0.431 | 109.670 ± 1.427 | 107.328 ± 0.981 | 85.360 ± 10.762 | 81.506 ± 3.267 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 31.433 ± 0.527 | - | 31.814 ± 0.076 | 44.225 ± 0.352 | 54.217 ± 0.824 | 83.257 ± 6.648 | 37.626 ± 6.324 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 115.878 ± 0.301 | - | 117.049 ± 0.239 | 159.572 ± 1.732 | 176.952 ± 1.579 | 145.477 ± 3.076 | 152.163 ± 11.584 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 50.833 ± 0.960 | - | 50.736 ± 0.226 | 64.498 ± 0.927 | 73.258 ± 2.387 | 145.873 ± 2.543 | 63.657 ± 31.368 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 77.127 ± 4.215 | - | 76.743 ± 4.848 | 74.771 ± 3.286 | 79.025 ± 2.079 | 82.545 ± 0.915 | 87.348 ± 2.206 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 26.378 ± 0.568 | - | 25.203 ± 0.509 | 24.833 ± 2.608 | 36.524 ± 1.273 | 81.214 ± 0.655 | 35.263 ± 0.578 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.466 ± 0.041 | - | 19.782 ± 0.162 | 23.343 ± 0.091 | 18.602 ± 0.246 | 4.463 ± 0.042 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.284 ± 0.016 | - | 9.368 ± 0.065 | 11.105 ± 1.056 | 2.594 ± 0.125 | 4.464 ± 0.018 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 8.161 ± 0.065 | - | 8.075 ± 0.082 | 9.909 ± 0.053 | 8.325 ± 0.060 | 10.071 ± 0.162 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.677 ± 1.939 | - | 4.659 ± 0.064 | 6.070 ± 0.117 | 7.947 ± 2.516 | 7.985 ± 1.500 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 4.918 ± 0.021 | - | 4.929 ± 0.013 | 6.075 ± 1.426 | 5.582 ± 0.047 | 5.147 ± 0.064 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.696 ± 0.030 | - | 3.494 ± 0.063 | 3.533 ± 0.041 | 4.745 ± 0.727 | 4.276 ± 0.045 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.781 ± 0.013 | - | 6.788 ± 0.035 | 7.903 ± 0.088 | 5.591 ± 0.020 | 5.477 ± 0.110 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.799 ± 0.042 | - | 6.797 ± 0.009 | 6.382 ± 0.126 | 6.912 ± 0.020 | 7.197 ± 0.394 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 50.653 ± 0.453 | - | 50.522 ± 0.204 | 51.496 ± 0.210 | 73.804 ± 0.123 | 48.671 ± 0.126 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 26.209 ± 0.393 | - | 26.241 ± 0.068 | 31.989 ± 0.107 | 31.729 ± 0.255 | 24.690 ± 0.156 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 51.134 ± 0.216 | - | unsupported | 55.874 ± 0.425 | 58.703 ± 0.188 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 25.309 ± 0.028 | - | unsupported | 27.922 ± 0.175 | 31.839 ± 0.466 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 129.132 ± 1.278 | - | 131.243 ± 8.422 | 125.003 ± 0.246 | 126.289 ± 4.709 | 145.763 ± 42.630 | 158.694 ± 1.261 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 42.122 ± 0.289 | - | 41.846 ± 2.492 | 42.991 ± 0.910 | 65.534 ± 2.265 | 142.385 ± 4.867 | 69.446 ± 2.684 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 139.784 ± 4.998 | - | 139.276 ± 5.632 | 155.095 ± 5.571 | 145.504 ± 3.127 | 154.427 ± 8.244 | 192.487 ± 9.304 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 47.832 ± 2.074 | - | 46.719 ± 0.525 | 47.095 ± 0.277 | 72.365 ± 2.330 | 155.726 ± 11.375 | 77.933 ± 5.732 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 29.944 ± 1.006 | - | 54.763 ± 0.435 | 74.977 ± 2.253 | 53.417 ± 0.323 | 79.093 ± 10.329 | 86.231 ± 10.828 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 13.101 ± 0.328 | - | 25.003 ± 0.933 | 32.129 ± 0.662 | 26.932 ± 0.310 | 80.896 ± 0.742 | 34.493 ± 10.788 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 9.150 ± 0.144 | - | 9.511 ± 0.361 | 37.792 ± 1.410 | 41.046 ± 0.581 | 41.280 ± 11.151 | 47.655 ± 10.975 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.377 ± 0.061 | - | 6.545 ± 0.028 | 12.989 ± 0.707 | 22.485 ± 0.266 | 47.399 ± 11.384 | 15.755 ± 18.077 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 20.502 ± 0.198 | - | 20.567 ± 0.594 | 49.810 ± 1.132 | 50.980 ± 1.772 | 19.382 ± 0.498 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 14.676 ± 0.042 | - | 14.703 ± 0.093 | 18.772 ± 0.278 | 28.034 ± 0.333 | 19.468 ± 7.044 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 30.227 ± 0.163 | - | 31.896 ± 0.837 | 61.858 ± 0.713 | 117.374 ± 0.070 | 66.023 ± 8.577 | 72.477 ± 11.467 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 12.585 ± 0.032 | - | 13.385 ± 0.075 | 23.291 ± 0.459 | 59.880 ± 0.321 | 65.451 ± 11.617 | 34.795 ± 15.997 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 141.506 ± 16.091 | - | 143.070 ± 5.587 | 135.220 ± 2.711 | 143.954 ± 1.796 | 156.229 ± 3.381 | 186.193 ± 7.990 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 47.202 ± 0.424 | - | 46.562 ± 0.192 | 47.103 ± 1.037 | 80.869 ± 6.516 | 158.354 ± 5.969 | 74.857 ± 1.265 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 20.236 ± 0.127 | - | 27.204 ± 0.075 | 47.652 ± 0.163 | 44.824 ± 0.499 | 61.860 ± 14.645 | 66.879 ± 13.119 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 8.959 ± 0.018 | - | 9.756 ± 0.029 | 17.443 ± 0.237 | 22.860 ± 0.335 | 62.545 ± 16.189 | 28.123 ± 18.717 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 22.477 ± 0.063 | - | 24.583 ± 0.139 | 33.434 ± 1.109 | 29.793 ± 0.682 | 38.332 ± 9.327 | 40.221 ± 11.759 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 8.619 ± 0.373 | - | 8.390 ± 0.027 | 11.883 ± 0.487 | 15.022 ± 0.161 | 38.398 ± 0.334 | 16.378 ± 11.402 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 32.421 ± 0.279 | - | 29.070 ± 0.142 | 51.928 ± 0.132 | 69.384 ± 2.606 | 88.974 ± 13.534 | 84.569 ± 12.666 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 11.288 ± 0.020 | - | 11.895 ± 0.026 | 19.689 ± 0.498 | 34.032 ± 0.772 | 77.475 ± 15.562 | 34.978 ± 15.623 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 15.038 ± 0.124 | - | 16.023 ± 0.134 | 31.002 ± 0.908 | 37.944 ± 0.442 | 44.595 ± 9.224 | 47.337 ± 12.498 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 5.812 ± 0.016 | - | 5.991 ± 0.009 | 11.622 ± 0.255 | 19.283 ± 0.255 | 45.617 ± 0.466 | 20.578 ± 13.320 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.327 ± 0.008 | 0.342 ± 0.007 | unsupported | unsupported | 0.510 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.359 ± 0.007 | 0.414 ± 0.024 | unsupported | unsupported | 0.237 ± 0.013 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 146.287 ± 3.024 | - | 145.973 ± 6.850 | 139.258 ± 2.889 | 143.818 ± 1.739 | 166.514 ± 4.010 | 187.822 ± 1.856 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 46.599 ± 0.326 | - | 45.784 ± 0.419 | 46.287 ± 1.037 | 74.759 ± 7.751 | 163.628 ± 24.114 | 76.301 ± 2.089 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 142.718 ± 6.708 | - | 148.566 ± 6.662 | 139.183 ± 2.162 | 144.283 ± 2.228 | 162.453 ± 1.042 | 190.589 ± 0.377 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 46.925 ± 0.547 | - | 45.939 ± 0.340 | 47.032 ± 1.295 | 73.728 ± 2.557 | 163.863 ± 30.981 | 77.774 ± 0.776 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 134.212 ± 5.634 | - | 139.017 ± 5.243 | 137.545 ± 10.618 | 144.966 ± 2.355 | 156.100 ± 28.947 | 191.107 ± 5.500 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 47.458 ± 0.540 | - | 46.466 ± 0.153 | 47.655 ± 0.573 | 73.453 ± 5.345 | 161.163 ± 11.874 | 80.378 ± 4.692 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 124.872 ± 1.255 | - | 127.158 ± 8.473 | 125.027 ± 3.095 | 126.072 ± 3.958 | 145.970 ± 37.916 | 160.443 ± 0.833 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 44.815 ± 2.807 | - | 43.887 ± 2.303 | 42.868 ± 0.331 | 66.145 ± 2.472 | 145.783 ± 9.183 | 69.921 ± 1.572 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 55.709 ± 0.171 | - | 56.423 ± 0.131 | 65.082 ± 0.831 | 72.799 ± 0.389 | 139.585 ± 12.664 | 123.142 ± 17.443 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 24.795 ± 0.091 | - | 24.808 ± 0.134 | 22.772 ± 0.232 | 37.448 ± 0.997 | 138.725 ± 1.831 | 47.335 ± 20.880 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 14.500 ± 0.139 | - | 14.525 ± 0.104 | 9.514 ± 0.063 | 37.755 ± 0.433 | 8.653 ± 0.160 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 6.928 ± 0.122 | - | 6.850 ± 0.136 | 6.662 ± 0.128 | 19.227 ± 0.094 | 8.437 ± 0.140 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.898 ± 0.043 | - | 1.886 ± 0.006 | 27.423 ± 0.147 | 2.738 ± 0.019 | 0.914 ± 0.142 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.892 ± 0.019 | - | 0.881 ± 0.013 | 12.540 ± 1.001 | 1.920 ± 0.206 | 0.983 ± 0.080 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 3.239 ± 0.310 | - | 3.268 ± 0.237 | 6.006 ± 0.042 | 1.521 ± 0.018 | 1.495 ± 0.105 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.566 ± 0.104 | - | 1.576 ± 0.184 | 3.029 ± 0.010 | 0.839 ± 0.066 | 1.255 ± 0.314 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 14.327 ± 0.036 | - | 14.309 ± 0.057 | 9.519 ± 0.038 | 37.808 ± 0.171 | 8.365 ± 0.095 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 6.773 ± 0.060 | - | 6.819 ± 0.181 | 6.691 ± 0.090 | 19.180 ± 0.330 | 8.419 ± 0.026 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.834 ± 0.011 | - | 1.845 ± 0.008 | 28.065 ± 0.224 | 2.642 ± 0.090 | 0.926 ± 0.149 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.862 ± 0.009 | - | 0.869 ± 0.009 | 11.476 ± 1.064 | 1.896 ± 0.069 | 0.872 ± 0.126 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 16.008 ± 0.389 | - | 16.301 ± 0.341 | 17.992 ± 0.923 | 6.394 ± 0.072 | 9.187 ± 0.173 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 6.396 ± 0.078 | - | 6.528 ± 0.092 | 9.214 ± 12.265 | 3.545 ± 2.772 | 9.143 ± 0.154 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 8.476 ± 0.358 | - | 8.457 ± 0.159 | 7.770 ± 0.163 | 27.817 ± 0.153 | 8.209 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 6.714 ± 0.066 | - | 7.082 ± 0.259 | 7.180 ± 0.034 | 13.943 ± 0.021 | 8.069 ± 0.150 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.885 ± 0.033 | - | 0.876 ± 0.061 | 2.371 ± 0.128 | 1.911 ± 0.008 | 0.891 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.330 ± 0.023 | - | 0.353 ± 0.043 | 1.087 ± 0.099 | 1.130 ± 0.023 | 0.682 ± 0.063 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.804 ± 0.070 | - | 1.881 ± 0.122 | 0.694 ± 0.038 | 2.392 ± 0.063 | 1.100 ± 0.119 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.775 ± 0.026 | - | 0.804 ± 0.049 | 0.289 ± 0.025 | 1.313 ± 0.171 | 1.231 ± 0.224 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 8.433 ± 0.055 | - | 8.404 ± 0.052 | 7.918 ± 0.187 | 27.607 ± 0.292 | 8.171 ± 0.096 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.724 ± 0.073 | - | 6.971 ± 0.207 | 7.177 ± 0.057 | 14.048 ± 0.103 | 8.127 ± 0.192 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.914 ± 0.060 | - | 0.913 ± 0.071 | 2.530 ± 0.186 | 1.918 ± 0.036 | 0.805 ± 0.056 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.332 ± 0.035 | - | 0.357 ± 0.026 | 0.994 ± 0.067 | 1.700 ± 0.904 | 0.686 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.663 ± 0.133 | - | 1.786 ± 0.240 | 0.692 ± 0.025 | 2.369 ± 0.210 | 1.233 ± 0.203 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.744 ± 0.036 | - | 0.821 ± 0.106 | 0.277 ± 0.027 | 1.217 ± 0.092 | 1.069 ± 0.139 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.851 ± 0.021 | 0.874 ± 0.030 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.309 ± 0.012 | 0.302 ± 0.024 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 38.573 ± 0.194 | - | 40.362 ± 0.183 | 62.096 ± 1.062 | 72.711 ± 0.473 | 70.406 ± 17.927 | 80.271 ± 11.064 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 18.405 ± 0.051 | - | 17.416 ± 0.057 | 21.720 ± 0.456 | 37.886 ± 1.806 | 77.729 ± 14.551 | 43.608 ± 16.318 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 147.871 ± 4.361 | - | 150.738 ± 9.348 | 148.688 ± 3.684 | 269.769 ± 4.644 | 286.691 ± 4.498 | 290.843 ± 7.690 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 46.793 ± 0.519 | - | 46.504 ± 0.670 | 47.121 ± 0.731 | 135.458 ± 0.433 | 288.097 ± 4.024 | 120.917 ± 25.223 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 151.845 ± 8.258 | - | 154.662 ± 11.157 | 158.703 ± 6.387 | 181.983 ± 1.014 | 163.514 ± 23.671 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 48.478 ± 2.825 | - | 52.184 ± 3.872 | 54.373 ± 0.885 | 92.839 ± 0.627 | 163.204 ± 2.399 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 137.645 ± 1.043 | - | 137.984 ± 6.703 | 129.990 ± 6.279 | 129.465 ± 4.194 | 146.206 ± 52.084 | 161.618 ± 2.152 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 44.364 ± 3.999 | - | 45.971 ± 0.520 | 44.343 ± 1.521 | 64.578 ± 3.933 | 149.823 ± 5.236 | 68.147 ± 0.946 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 23.463 ± 0.078 | - | 27.951 ± 0.034 | 63.888 ± 0.791 | 117.724 ± 0.400 | 64.669 ± 14.499 | 69.747 ± 12.120 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 10.749 ± 0.035 | - | 11.920 ± 0.568 | 23.383 ± 0.760 | 60.263 ± 0.169 | 70.086 ± 9.864 | 42.732 ± 17.726 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 137.390 ± 4.569 | - | 138.372 ± 11.087 | 187.200 ± 3.444 | 139.336 ± 7.741 | 224.702 ± 4.174 | 228.872 ± 9.963 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 43.200 ± 0.148 | - | 43.266 ± 1.379 | 68.373 ± 1.314 | 69.678 ± 1.279 | 228.077 ± 9.263 | 95.460 ± 21.292 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 139.188 ± 5.549 | - | 139.207 ± 5.604 | 156.328 ± 2.058 | 145.376 ± 4.068 | 154.639 ± 12.469 | 190.089 ± 4.360 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 47.262 ± 0.981 | - | 46.478 ± 0.381 | 47.267 ± 0.696 | 73.659 ± 7.108 | 160.015 ± 5.539 | 77.432 ± 1.767 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 56.809 ± 1.479 | - | 59.532 ± 0.111 | 84.553 ± 1.110 | 41.041 ± 0.173 | 87.723 ± 17.233 | 83.787 ± 15.112 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 21.260 ± 0.047 | - | 22.576 ± 0.024 | 29.348 ± 0.815 | 20.970 ± 0.084 | 76.486 ± 14.745 | 34.054 ± 17.036 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 152.145 ± 6.727 | 157.832 ± 11.324 | unsupported | 164.300 ± 1.992 | 179.668 ± 0.568 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 48.031 ± 3.639 | 50.170 ± 2.721 | unsupported | 54.199 ± 0.880 | 93.559 ± 1.227 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.880 ± 0.040 | - | 1.027 ± 0.065 | 0.717 ± 0.041 | 0.735 ± 0.020 | 7.933 ± 4.970 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.331 ± 0.026 | - | 0.357 ± 0.027 | 0.325 ± 0.017 | 0.719 ± 0.037 | 8.318 ± 5.423 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.785 ± 0.135 | - | 0.767 ± 0.103 | 0.737 ± 0.037 | 1.010 ± 0.114 | 8.277 ± 4.869 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.309 ± 0.139 | - | 0.327 ± 0.043 | 0.303 ± 0.023 | 0.468 ± 0.138 | 1.104 ± 1.331 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.346 ± 0.055 | - | unsupported | 1.051 ± 0.073 | 1.107 ± 0.102 | 4.162 ± 12.367 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.559 ± 0.112 | - | unsupported | 0.556 ± 0.131 | 0.852 ± 0.101 | 6.458 ± 5.056 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.353 ± 0.016 | - | 0.423 ± 0.028 | 0.831 ± 0.025 | 0.400 ± 0.049 | 1.422 ± 0.218 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.384 ± 0.038 | - | 0.430 ± 0.006 | 0.409 ± 0.020 | 0.410 ± 0.023 | 1.341 ± 0.154 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.770 ± 0.073 | - | 0.844 ± 0.111 | 0.980 ± 0.021 | 0.912 ± 0.027 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.328 ± 0.137 | - | 0.334 ± 0.034 | 0.453 ± 0.045 | 0.600 ± 0.016 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.878 ± 0.039 | - | 0.827 ± 0.032 | 0.928 ± 0.064 | 0.822 ± 0.071 | 9.551 ± 13.348 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.304 ± 0.049 | - | 0.328 ± 0.082 | 0.331 ± 0.044 | 0.457 ± 0.050 | 8.494 ± 8.993 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.763 ± 0.024 | - | 0.848 ± 0.068 | 0.387 ± 0.027 | 0.359 ± 0.014 | 1.465 ± 0.061 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.083 ± 0.016 | - | 1.150 ± 0.016 | 0.497 ± 0.034 | 0.404 ± 0.040 | 1.482 ± 0.076 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.655 ± 0.050 | - | 0.002 ± 0.000 | 1.508 ± 0.028 | 1.349 ± 0.022 | 10.033 ± 1.708 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.644 ± 0.068 | - | 0.002 ± 0.000 | 0.732 ± 0.158 | 1.013 ± 0.266 | 10.445 ± 1.602 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.080 ± 0.001 | - | 0.083 ± 0.000 | 0.075 ± 0.002 | 0.085 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.146 ± 0.001 | - | 0.145 ± 0.001 | 0.104 ± 0.000 | 0.147 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.270 ± 0.017 | - | 0.271 ± 0.012 | 0.299 ± 0.029 | 0.325 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.052 ± 0.001 | - | 0.055 ± 0.000 | 0.144 ± 0.003 | 0.106 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.005 ± 0.001 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.424 ± 0.012 | - | 0.393 ± 0.014 | 1.182 ± 0.009 | 0.627 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.040 ± 0.001 | 0.051 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.081 ± 0.000 | - | 0.117 ± 0.002 | 0.089 ± 0.000 | 0.077 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.141 ± 0.002 | - | 0.185 ± 0.002 | 0.128 ± 0.001 | 0.138 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.268 ± 0.012 | - | 0.358 ± 0.012 | 0.315 ± 0.012 | 0.337 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.059 ± 0.000 | - | 0.091 ± 0.002 | 0.181 ± 0.004 | 0.116 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.007 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.000 | 0.016 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.223 ± 0.013 | - | 0.216 ± 0.015 | 1.434 ± 0.026 | 1.996 ± 0.952 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.020 ± 0.000 | - | 0.034 ± 0.000 | 0.058 ± 0.001 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.006 ± 0.002 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.475 ± 0.013 | - | 0.479 ± 0.014 | 0.689 ± 0.015 | 0.833 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.271 ± 0.004 | - | 2.249 ± 0.011 | 2.188 ± 0.033 | 2.669 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.877 ± 0.034 | - | 6.896 ± 0.081 | 6.635 ± 0.011 | 9.147 ± 0.117 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.559 ± 0.013 | - | 2.608 ± 0.061 | 3.391 ± 0.051 | 2.763 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.112 ± 0.004 | - | 0.113 ± 0.003 | 0.120 ± 0.004 | 0.153 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.032 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | 0.027 ± 0.001 | 0.058 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | 0.034 ± 0.001 | 0.068 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 20.525 ± 0.037 | - | 20.527 ± 0.124 | 26.902 ± 0.123 | 21.850 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.876 ± 0.005 | - | 0.879 ± 0.015 | 0.889 ± 0.006 | 0.989 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | 0.035 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.056 ± 0.000 | - | 0.058 ± 0.001 | 0.060 ± 0.001 | 0.103 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.519 ± 0.020 | - | 0.807 ± 0.006 | 1.033 ± 0.365 | 0.848 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.878 ± 0.004 | - | 0.882 ± 0.003 | 2.167 ± 0.005 | 2.495 ± 0.212 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.443 ± 0.012 | - | 2.454 ± 0.018 | 9.580 ± 0.092 | 6.213 ± 0.119 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.523 ± 0.019 | - | 2.560 ± 0.014 | 2.516 ± 0.032 | 3.782 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.111 ± 0.002 | - | 0.151 ± 0.004 | 0.179 ± 0.002 | 0.155 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.023 ± 0.000 | - | 0.032 ± 0.000 | 0.027 ± 0.001 | 0.048 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.014 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.030 ± 0.000 | - | 0.041 ± 0.002 | 0.033 ± 0.000 | 0.074 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 8.252 ± 0.059 | - | 8.168 ± 0.022 | 19.632 ± 0.087 | 32.760 ± 8.793 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.018 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.353 ± 0.017 | - | 0.356 ± 0.010 | 1.343 ± 0.011 | 2.000 ± 2.999 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.021 ± 0.000 | - | 0.029 ± 0.003 | 0.024 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.058 ± 0.001 | - | 0.075 ± 0.003 | 0.060 ± 0.000 | 0.113 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.443 ± 0.010 | - | 0.450 ± 0.009 | 0.425 ± 0.012 | 0.359 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 2.020 ± 0.019 | - | 2.006 ± 0.003 | 1.904 ± 0.045 | 1.828 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.556 ± 0.022 | - | 6.557 ± 0.012 | 5.632 ± 0.006 | 6.420 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.863 ± 0.007 | - | 1.786 ± 0.013 | 1.385 ± 0.011 | 1.546 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.089 ± 0.001 | - | 0.092 ± 0.002 | 0.085 ± 0.003 | 0.122 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.024 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.000 | 0.020 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.029 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 14.870 ± 0.067 | - | 17.552 ± 0.088 | 10.855 ± 0.034 | 12.104 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.707 ± 0.009 | - | 0.716 ± 0.011 | 0.620 ± 0.013 | 0.831 ± 0.087 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.017 ± 0.001 | - | 0.019 ± 0.000 | 0.021 ± 0.001 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.053 ± 0.001 | - | 0.056 ± 0.001 | 0.051 ± 0.000 | 0.081 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.449 ± 0.012 | - | 0.717 ± 0.013 | 0.692 ± 0.014 | 0.346 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 2.001 ± 0.016 | - | 2.023 ± 0.131 | 1.879 ± 0.003 | 1.217 ± 0.714 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.225 ± 0.010 | - | 2.223 ± 0.009 | 8.014 ± 0.017 | 3.770 ± 0.379 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.769 ± 0.019 | - | 1.837 ± 0.427 | 1.289 ± 0.047 | 1.919 ± 0.145 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.005 ± 0.002 | - | 0.007 ± 0.001 | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.089 ± 0.003 | - | 0.117 ± 0.001 | 0.126 ± 0.003 | 0.111 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.013 ± 0.005 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.030 ± 0.000 | 0.024 ± 0.001 | 0.033 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.020 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.028 ± 0.000 | - | 0.038 ± 0.002 | 0.029 ± 0.001 | 0.057 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 5.927 ± 0.058 | - | 5.316 ± 0.020 | 9.940 ± 0.103 | 15.461 ± 3.877 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.273 ± 0.006 | - | 0.276 ± 0.014 | 0.931 ± 0.006 | 0.436 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.018 ± 0.009 | - | 0.026 ± 0.000 | 0.031 ± 0.002 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.054 ± 0.001 | - | 0.070 ± 0.002 | 0.051 ± 0.001 | 0.069 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.314 ± 0.008 | - | 0.318 ± 0.011 | 0.222 ± 0.016 | 0.368 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.632 ± 0.012 | - | 1.632 ± 0.011 | 0.928 ± 0.006 | 1.825 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 5.111 ± 0.010 | - | 5.126 ± 0.008 | 2.948 ± 0.036 | 6.446 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.954 ± 0.020 | - | 0.953 ± 0.007 | 0.569 ± 0.008 | 1.531 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.065 ± 0.001 | - | 0.067 ± 0.001 | 0.040 ± 0.001 | 0.119 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.003 | 0.008 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.018 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.020 ± 0.001 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 7.480 ± 0.103 | - | 7.469 ± 0.050 | 4.475 ± 0.850 | 11.922 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.508 ± 0.010 | - | 0.518 ± 0.008 | 0.251 ± 0.010 | 0.748 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.015 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.041 ± 0.000 | - | 0.044 ± 0.001 | 0.031 ± 0.000 | 0.080 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.326 ± 0.011 | - | 0.537 ± 0.013 | 0.363 ± 0.013 | 0.352 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 1.638 ± 0.011 | - | 1.647 ± 0.502 | 0.928 ± 0.015 | 1.722 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.729 ± 0.012 | - | 1.736 ± 0.016 | 3.553 ± 0.011 | 3.748 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.935 ± 0.005 | - | 1.145 ± 0.014 | 0.758 ± 0.008 | 1.992 ± 0.313 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.002 | 0.011 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.066 ± 0.001 | - | 0.083 ± 0.003 | 0.050 ± 0.002 | 0.128 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.029 ± 0.000 | 0.020 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.478 ± 0.011 | - | 2.510 ± 0.028 | 5.779 ± 0.273 | 14.616 ± 0.821 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.005 ± 0.003 | - | 0.009 ± 0.001 | 0.013 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.180 ± 0.005 | - | 0.187 ± 0.016 | 0.314 ± 0.014 | 0.433 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.020 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | 0.054 ± 0.002 | 0.031 ± 0.001 | 0.068 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.128 ± 0.001 | - | 0.130 ± 0.001 | 0.188 ± 0.010 | 0.109 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.261 ± 0.008 | - | 0.257 ± 0.013 | 0.260 ± 0.014 | 0.199 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.725 ± 0.014 | - | 0.733 ± 0.019 | 0.541 ± 0.005 | 0.574 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.132 ± 0.002 | - | 0.135 ± 0.002 | 0.173 ± 0.001 | 0.191 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.011 ± 0.001 | - | 0.013 ± 0.000 | 0.020 ± 0.001 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.021 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.036 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.027 ± 0.021 | - | 1.020 ± 0.024 | 1.291 ± 0.016 | 1.239 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.064 ± 0.001 | - | 0.065 ± 0.001 | 0.079 ± 0.002 | 0.113 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.000 | 0.035 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.129 ± 0.002 | - | 0.227 ± 0.015 | 0.159 ± 0.001 | 0.103 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.253 ± 0.027 | - | 0.417 ± 0.014 | 0.213 ± 0.006 | 0.188 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.312 ± 0.014 | - | 0.315 ± 0.016 | 0.359 ± 0.014 | 0.646 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.210 ± 0.018 | - | 0.216 ± 1.140 | 0.213 ± 0.007 | 0.183 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.020 ± 0.002 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.012 ± 0.000 | - | 0.019 ± 0.001 | 0.031 ± 0.000 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.013 ± 0.000 | - | 0.021 ± 0.000 | 0.034 ± 0.002 | 0.034 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.001 | 0.018 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.023 ± 0.000 | 0.021 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.021 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.021 ± 0.001 | 0.015 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.002 | 0.023 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.496 ± 0.013 | - | 0.505 ± 0.016 | 0.621 ± 0.018 | 0.925 ± 0.152 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.023 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.064 ± 0.001 | - | 0.102 ± 0.004 | 0.069 ± 0.003 | 0.141 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.000 | 0.014 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.027 ± 0.000 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.243 ± 0.009 | - | 0.240 ± 0.014 | 0.219 ± 0.010 | 0.304 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.669 ± 0.023 | - | 0.680 ± 0.011 | 0.535 ± 0.010 | 0.801 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.148 ± 0.006 | - | 2.153 ± 0.006 | 1.337 ± 0.011 | 2.095 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.485 ± 0.012 | - | 0.488 ± 0.006 | 0.585 ± 0.006 | 0.628 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.032 ± 0.000 | - | 0.034 ± 0.001 | 0.025 ± 0.001 | 0.054 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.027 ± 0.001 | - | 0.029 ± 0.000 | 0.028 ± 0.001 | 0.067 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.009 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 3.877 ± 0.032 | - | 3.908 ± 0.103 | 4.417 ± 0.043 | 4.858 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.233 ± 0.010 | - | 0.239 ± 0.002 | 0.163 ± 0.001 | 0.200 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.015 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.241 ± 0.018 | - | 0.345 ± 0.011 | 0.318 ± 0.011 | 0.294 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.676 ± 0.020 | - | 0.917 ± 0.002 | 0.758 ± 0.013 | 0.781 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.791 ± 0.010 | - | 0.795 ± 0.019 | 1.970 ± 0.031 | 1.290 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.477 ± 0.012 | - | 0.705 ± 0.014 | 0.528 ± 0.017 | 1.996 ± 0.272 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.033 ± 0.000 | - | 0.049 ± 0.002 | 0.042 ± 0.001 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.028 ± 0.001 | - | 0.042 ± 0.003 | 0.044 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.006 ± 0.001 | - | 0.008 ± 0.003 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.777 ± 0.012 | - | 1.785 ± 0.450 | 4.000 ± 0.014 | 11.984 ± 3.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.119 ± 0.002 | - | 0.122 ± 0.001 | 0.274 ± 0.013 | 0.190 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.020 ± 0.000 | - | 0.028 ± 0.000 | 0.024 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.179 ± 0.010 | - | 0.141 ± 0.002 | 0.097 ± 0.001 | 0.232 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.283 ± 0.011 | - | 0.249 ± 0.011 | 0.149 ± 0.004 | 0.371 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.751 ± 0.023 | - | 0.736 ± 0.017 | 0.441 ± 0.012 | 0.780 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.100 ± 0.001 | - | 0.106 ± 0.010 | 0.142 ± 0.002 | 0.165 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | 0.040 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.005 ± 0.004 | - | 0.009 ± 0.000 | 0.017 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.006 | 0.015 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.773 ± 0.018 | - | 0.783 ± 0.027 | 1.034 ± 0.020 | 1.018 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.016 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.051 ± 0.002 | - | 0.057 ± 0.001 | 0.072 ± 0.003 | 0.111 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.178 ± 0.023 | - | 0.249 ± 0.012 | 0.126 ± 0.002 | 0.248 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.278 ± 0.013 | - | 0.386 ± 0.012 | 0.171 ± 0.002 | 0.347 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.300 ± 0.011 | - | 0.347 ± 0.013 | 0.396 ± 0.011 | 0.877 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.144 ± 0.003 | - | 0.155 ± 0.004 | 0.186 ± 0.008 | 0.155 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.011 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.021 ± 0.000 | 0.033 ± 0.003 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.002 | 0.013 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.024 ± 0.003 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.004 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.363 ± 0.013 | - | 0.409 ± 0.024 | 0.561 ± 0.020 | 0.743 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.014 ± 0.000 | 0.025 ± 0.003 | 0.014 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.051 ± 0.000 | - | 0.084 ± 0.000 | 0.061 ± 0.004 | 0.169 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.015 ± 0.000 | 0.025 ± 0.001 | 0.017 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.020 ± 0.000 | 0.028 ± 0.003 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.156 ± 0.005 | - | 1.150 ± 0.004 | 1.538 ± 0.033 | 2.009 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.670 ± 0.011 | - | 3.693 ± 1.113 | 5.114 ± 0.033 | 5.192 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 12.753 ± 0.181 | - | 11.352 ± 0.030 | 15.577 ± 0.035 | 15.502 ± 0.164 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.434 ± 0.029 | - | 4.462 ± 0.032 | 5.906 ± 0.009 | 4.454 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.192 ± 0.005 | - | 0.194 ± 0.003 | 0.230 ± 0.013 | 0.228 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.160 ± 0.023 | - | 0.164 ± 0.003 | 0.205 ± 0.005 | 0.211 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | 0.026 ± 0.009 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.001 | 0.024 ± 0.000 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.035 ± 0.001 | - | 0.038 ± 0.000 | 0.057 ± 0.002 | 0.062 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.029 ± 0.001 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.046 ± 0.001 | - | 0.049 ± 0.000 | 0.072 ± 0.000 | 0.081 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 35.671 ± 0.081 | - | 35.634 ± 0.093 | 46.708 ± 0.290 | 35.235 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.514 ± 0.021 | - | 1.519 ± 0.012 | 1.708 ± 0.005 | 1.588 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.032 ± 0.001 | - | 0.034 ± 0.001 | 0.049 ± 0.001 | 0.057 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.089 ± 0.000 | - | 0.091 ± 0.001 | 0.133 ± 0.003 | 0.160 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 1.147 ± 0.003 | - | 1.431 ± 0.588 | 1.487 ± 0.045 | 2.014 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.382 ± 0.010 | - | 1.378 ± 0.015 | 5.099 ± 0.065 | 2.607 ± 0.128 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 3.982 ± 0.015 | - | 3.981 ± 0.039 | 18.533 ± 0.036 | 8.927 ± 1.935 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.418 ± 0.023 | - | 4.473 ± 0.026 | 5.179 ± 0.028 | 5.733 ± 0.097 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.194 ± 0.020 | - | 0.267 ± 0.012 | 0.344 ± 0.023 | 0.259 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.159 ± 0.020 | - | 0.224 ± 0.012 | 0.297 ± 0.015 | 0.204 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.015 ± 0.000 | - | 0.021 ± 0.001 | 0.025 ± 0.002 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.036 ± 0.004 | - | 0.049 ± 0.002 | 0.056 ± 0.001 | 0.062 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.014 ± 0.004 | 0.020 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.018 ± 0.000 | - | 0.026 ± 0.002 | 0.029 ± 0.001 | 0.039 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.047 ± 0.000 | - | 0.064 ± 0.003 | 0.073 ± 0.002 | 0.080 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 15.586 ± 0.029 | - | 15.603 ± 0.076 | 40.106 ± 0.412 | 68.987 ± 40.068 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.013 ± 0.000 | - | 0.020 ± 0.000 | 0.028 ± 0.000 | 0.033 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.617 ± 0.014 | - | 0.615 ± 3.012 | 2.558 ± 0.009 | 0.868 ± 0.119 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.032 ± 0.001 | - | 0.046 ± 0.002 | 0.049 ± 0.001 | 0.057 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.090 ± 0.001 | - | 0.121 ± 0.001 | 0.132 ± 0.001 | 0.164 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.923 ± 0.007 | - | 0.923 ± 0.005 | 1.076 ± 0.008 | 1.178 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.261 ± 0.016 | - | 3.270 ± 0.006 | 4.305 ± 0.130 | 3.902 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.891 ± 0.069 | - | 10.904 ± 0.014 | 13.451 ± 0.063 | 12.292 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.423 ± 0.025 | - | 2.427 ± 0.033 | 2.572 ± 0.007 | 2.587 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.144 ± 0.004 | - | 0.147 ± 0.011 | 0.160 ± 0.006 | 0.205 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.099 ± 0.001 | - | 0.102 ± 0.001 | 0.126 ± 0.004 | 0.154 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.023 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.022 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.033 ± 0.000 | - | 0.036 ± 0.000 | 0.047 ± 0.002 | 0.050 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.025 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.044 ± 0.000 | - | 0.047 ± 0.001 | 0.059 ± 0.001 | 0.064 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 19.316 ± 0.030 | - | 19.307 ± 0.034 | 20.185 ± 0.051 | 20.020 ± 0.159 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.120 ± 0.005 | - | 1.127 ± 0.003 | 1.179 ± 0.032 | 1.218 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.028 ± 0.000 | - | 0.031 ± 0.000 | 0.043 ± 0.001 | 0.046 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.086 ± 0.002 | - | 0.089 ± 0.001 | 0.111 ± 0.002 | 0.145 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.927 ± 0.006 | - | 1.415 ± 0.462 | 1.025 ± 0.504 | 1.159 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 3.243 ± 0.015 | - | 3.245 ± 0.024 | 4.243 ± 0.008 | 2.008 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.653 ± 0.478 | - | 3.652 ± 0.036 | 16.674 ± 0.095 | 7.953 ± 1.488 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.408 ± 0.008 | - | 2.452 ± 0.047 | 3.037 ± 0.021 | 3.473 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.145 ± 0.005 | - | 0.191 ± 0.004 | 0.245 ± 0.013 | 0.192 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.001 | 0.020 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.102 ± 0.004 | - | 0.146 ± 0.006 | 0.190 ± 0.014 | 0.142 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.020 ± 0.001 | 0.023 ± 0.001 | 0.030 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.016 ± 0.002 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.021 ± 0.001 | 0.029 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.035 ± 0.001 | - | 0.046 ± 0.003 | 0.047 ± 0.004 | 0.051 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.017 ± 0.005 | - | 0.024 ± 0.000 | 0.025 ± 0.000 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.046 ± 0.001 | - | 0.060 ± 0.002 | 0.060 ± 0.001 | 0.066 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 8.294 ± 0.027 | - | 8.288 ± 0.021 | 23.550 ± 0.065 | 27.979 ± 7.054 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.023 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.443 ± 0.015 | - | 0.442 ± 0.017 | 1.822 ± 0.008 | 0.682 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.030 ± 0.001 | - | 0.041 ± 0.002 | 0.042 ± 0.000 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.088 ± 0.001 | - | 0.113 ± 0.001 | 0.111 ± 0.001 | 0.114 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.580 ± 0.010 | - | unsupported | 0.337 ± 0.010 | 0.688 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 2.027 ± 0.006 | - | unsupported | 1.839 ± 0.031 | 2.519 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.689 ± 0.008 | - | unsupported | 5.078 ± 0.029 | 6.600 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.302 ± 0.011 | - | unsupported | 1.170 ± 0.012 | 1.176 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.062 ± 0.001 | - | unsupported | 0.061 ± 0.004 | 0.070 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.049 ± 0.001 | - | unsupported | 0.052 ± 0.004 | 0.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.009 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.023 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | 0.028 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 10.495 ± 0.085 | - | unsupported | 9.159 ± 0.092 | 9.153 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.489 ± 0.011 | - | unsupported | 0.420 ± 0.012 | 0.479 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | unsupported | 0.021 ± 0.000 | 0.030 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.045 ± 0.000 | - | unsupported | 0.048 ± 0.000 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.593 ± 0.026 | - | unsupported | 0.531 ± 0.013 | 0.670 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 2.023 ± 0.013 | - | unsupported | 1.818 ± 0.006 | 1.342 ± 0.229 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.896 ± 0.007 | - | unsupported | 7.238 ± 0.094 | 3.382 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.479 ± 0.125 | - | unsupported | 1.524 ± 0.015 | 1.793 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | 0.011 ± 0.003 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.077 ± 0.004 | - | unsupported | 0.084 ± 0.006 | 0.073 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.064 ± 0.003 | - | unsupported | 0.071 ± 0.003 | 0.063 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.019 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | unsupported | 0.023 ± 0.001 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.021 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | unsupported | 0.028 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.410 ± 0.027 | - | unsupported | 11.840 ± 0.069 | 14.755 ± 0.774 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.171 ± 0.002 | - | unsupported | 0.426 ± 0.021 | 0.298 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | unsupported | 0.032 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.046 ± 0.000 | - | unsupported | 0.048 ± 0.000 | 0.064 ± 0.006 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.453 ± 0.009 | - | unsupported | 1.000 ± 0.006 | 3.529 ± 0.020 | 2.701 ± 0.030 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.102 ± 0.001 | - | unsupported | 0.061 ± 0.001 | 0.110 ± 0.007 | 0.134 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.196 ± 0.019 | - | unsupported | 0.089 ± 0.002 | 0.187 ± 0.003 | 0.216 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.545 ± 0.021 | - | unsupported | 0.259 ± 0.012 | 0.480 ± 0.021 | 0.811 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.610 ± 0.022 | - | unsupported | 0.499 ± 0.016 | 1.080 ± 0.058 | 2.664 ± 0.296 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.172 ± 0.001 | - | unsupported | 0.061 ± 0.009 | 0.089 ± 0.006 | 0.102 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.300 ± 0.011 | - | unsupported | 0.076 ± 0.001 | 0.163 ± 0.004 | 0.174 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.217 ± 0.002 | - | unsupported | 0.153 ± 0.002 | 0.535 ± 0.024 | 0.757 ± 0.040 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.592 ± 0.016 | - | unsupported | 0.390 ± 0.012 | 0.846 ± 0.011 | 0.448 ± 0.013 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.054 ± 0.001 | - | unsupported | 0.042 ± 0.001 | 0.166 ± 0.015 | 0.074 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.067 ± 0.001 | - | unsupported | 0.064 ± 0.001 | 0.215 ± 0.011 | 0.122 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.215 ± 0.002 | - | unsupported | 0.178 ± 0.007 | 0.405 ± 0.019 | 0.222 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.324 ± 0.016 | - | unsupported | 0.563 ± 0.011 | 0.931 ± 0.080 | 0.451 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.094 ± 0.002 | - | unsupported | 0.072 ± 0.004 | 0.179 ± 0.022 | 0.073 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.118 ± 0.001 | - | unsupported | 0.097 ± 0.016 | 0.230 ± 0.023 | 0.121 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.338 ± 0.013 | - | unsupported | 0.232 ± 0.014 | 0.397 ± 0.020 | 0.220 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.326 ± 0.011 | - | 0.323 ± 0.021 | 0.211 ± 0.012 | 0.429 ± 0.022 | 0.267 ± 0.012 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.043 ± 0.002 | 0.073 ± 0.002 | 0.072 ± 0.002 | 0.056 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.047 ± 0.001 | - | 0.050 ± 0.000 | 0.089 ± 0.003 | 0.093 ± 0.003 | 0.086 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.131 ± 0.001 | - | 0.133 ± 0.001 | 0.124 ± 0.003 | 0.177 ± 0.013 | 0.145 ± 0.010 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.145 ± 0.001 | - | 0.151 ± 0.002 | 0.266 ± 0.014 | 0.443 ± 0.092 | 0.275 ± 0.017 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.068 ± 0.002 | - | 0.073 ± 0.002 | 0.123 ± 0.004 | 0.075 ± 0.001 | 0.056 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.048 ± 0.000 | - | 0.088 ± 0.003 | 0.139 ± 0.001 | 0.095 ± 0.003 | 0.116 ± 0.019 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.132 ± 0.005 | - | 0.209 ± 0.005 | 0.180 ± 0.012 | 0.191 ± 0.013 | 0.144 ± 0.018 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 42.229 ± 0.358 | - | 49.276 ± 1.847 | 69.421 ± 0.781 | 69.160 ± 0.380 | 42.585 ± 28.505 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 23.627 ± 0.222 | - | 23.702 ± 0.280 | 24.486 ± 0.179 | 56.980 ± 6.991 | 46.374 ± 13.610 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 23.591 ± 0.103 | - | 22.110 ± 0.528 | 27.128 ± 0.160 | 23.399 ± 0.045 | 21.952 ± 2.297 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 18.117 ± 0.459 | - | 13.576 ± 0.267 | 11.807 ± 0.162 | 15.178 ± 0.615 | 12.878 ± 0.357 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.692 ± 0.072 | - | 7.754 ± 0.050 | 8.254 ± 0.028 | 8.419 ± 1.238 | 8.438 ± 0.361 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 10.279 ± 0.029 | - | 10.307 ± 0.069 | 11.686 ± 0.063 | 12.077 ± 0.101 | 11.844 ± 0.244 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 9.434 ± 0.026 | - | 9.465 ± 0.015 | 9.079 ± 0.045 | 9.606 ± 0.038 | 9.377 ± 0.049 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 13.087 ± 0.019 | - | 13.144 ± 0.022 | 12.418 ± 0.063 | 14.090 ± 0.049 | 13.542 ± 0.097 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 18.993 ± 0.096 | - | 18.956 ± 0.040 | 19.766 ± 0.084 | 42.998 ± 0.112 | 13.878 ± 0.478 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 19.060 ± 0.069 | - | 19.215 ± 0.089 | 15.629 ± 0.302 | 34.563 ± 0.516 | 11.664 ± 0.535 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.344 ± 0.007 | 0.362 ± 0.003 | unsupported | 0.623 ± 0.003 | 0.728 ± 0.011 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.701 ± 0.147 | 6.732 ± 0.161 | unsupported | 9.021 ± 0.049 | 10.265 ± 0.048 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.363 ± 0.004 | 0.380 ± 0.008 | unsupported | 0.515 ± 0.004 | 1.737 ± 0.124 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.277 ± 0.614 | 4.252 ± 1.151 | unsupported | 5.804 ± 0.505 | 12.141 ± 0.450 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 34.399 ± 0.301 | - | 34.231 ± 0.486 | 46.236 ± 0.390 | 34.763 ± 0.175 | 29.084 ± 0.379 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 19.862 ± 0.201 | - | 19.426 ± 0.120 | 22.565 ± 0.110 | 20.031 ± 1.063 | 17.214 ± 0.625 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 16.769 ± 0.099 | 16.579 ± 0.148 | 9.324 ± 0.062 | 60.417 ± 0.119 | 10.457 ± 0.242 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.406 ± 0.070 | 10.267 ± 0.015 | 6.387 ± 0.035 | 59.003 ± 2.242 | 9.637 ± 3.434 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 23.507 ± 0.169 | - | 23.722 ± 0.079 | 36.004 ± 0.522 | 32.529 ± 0.315 | 28.442 ± 6.866 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 17.769 ± 0.169 | - | 17.503 ± 0.294 | 16.943 ± 0.279 | 23.842 ± 6.660 | 20.554 ± 8.519 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.808 ± 0.053 | - | 0.829 ± 0.033 | 1.178 ± 0.019 | 4.310 ± 0.072 | 2.974 ± 0.019 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.604 ± 0.015 | - | 0.329 ± 0.085 | 1.178 ± 0.030 | 3.400 ± 0.759 | 2.978 ± 0.013 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 16.826 ± 0.067 | - | 17.767 ± 0.130 | 21.590 ± 0.080 | 21.394 ± 0.120 | 21.045 ± 0.529 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 19.327 ± 0.098 | - | 19.590 ± 0.071 | 17.359 ± 0.069 | 24.036 ± 0.418 | 22.659 ± 0.402 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 17.176 ± 0.282 | - | 17.810 ± 0.266 | 21.610 ± 0.113 | 21.529 ± 0.074 | 21.012 ± 0.283 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 19.358 ± 0.065 | - | 19.560 ± 0.063 | 17.345 ± 0.139 | 23.667 ± 0.890 | 22.672 ± 3.187 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.010 ± 0.017 | 1.180 ± 0.026 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 21.686 ± 1.879 | 21.087 ± 0.470 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.123 ± 0.052 | 1.031 ± 0.004 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 14.654 ± 0.597 | 14.158 ± 1.166 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.049 ± 0.057 | 1.004 ± 0.010 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 21.772 ± 0.306 | 23.073 ± 0.464 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.120 ± 0.016 | 1.167 ± 0.006 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 14.220 ± 0.878 | 13.967 ± 1.199 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 23.503 ± 0.384 | - | 22.221 ± 0.585 | 27.392 ± 0.076 | 23.394 ± 0.093 | 21.908 ± 0.302 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 17.853 ± 0.160 | - | 13.341 ± 0.279 | 11.739 ± 0.280 | 15.227 ± 0.389 | 12.770 ± 5.807 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 55.945 ± 0.357 | 55.980 ± 0.452 | 64.551 ± 0.515 | 65.849 ± 0.180 | 64.847 ± 1.553 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 56.186 ± 0.506 | 56.701 ± 0.255 | 40.094 ± 2.043 | 85.062 ± 57.846 | 59.445 ± 13.627 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 38.386 ± 0.134 | - | 39.412 ± 0.182 | 31.762 ± 0.161 | 130.912 ± 2.730 | 33.561 ± 0.424 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 19.990 ± 0.120 | - | 20.749 ± 2.956 | 24.091 ± 1.107 | 127.214 ± 10.899 | 21.466 ± 0.235 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.149 ± 0.000 | 0.150 ± 0.001 | unsupported | 0.166 ± 0.004 | 0.147 ± 0.017 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 2.380 ± 0.012 | 2.363 ± 0.008 | unsupported | 2.549 ± 0.018 | 0.654 ± 0.649 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.083 ± 0.001 | 0.084 ± 0.000 | unsupported | 0.077 ± 0.005 | 0.117 ± 0.016 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.921 ± 0.003 | 1.007 ± 0.051 | unsupported | 1.052 ± 0.030 | 0.240 ± 0.347 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.084 ± 0.000 | 0.085 ± 0.000 | unsupported | 0.128 ± 0.014 | 0.246 ± 0.020 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 1.340 ± 0.007 | 1.327 ± 0.006 | unsupported | 1.886 ± 0.011 | 2.877 ± 0.010 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.050 ± 0.002 | unsupported | 0.104 ± 0.043 | 0.150 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.567 ± 0.008 | 0.633 ± 0.002 | unsupported | 0.744 ± 0.017 | 1.154 ± 0.019 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.211 ± 0.000 | 0.212 ± 0.001 | unsupported | 0.217 ± 0.000 | 0.188 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 3.364 ± 0.012 | 3.360 ± 0.009 | unsupported | 4.329 ± 0.199 | 1.960 ± 0.109 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.094 ± 0.000 | 0.094 ± 0.000 | unsupported | 0.113 ± 0.001 | 0.130 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.305 ± 0.008 | 1.340 ± 0.002 | unsupported | 1.610 ± 0.403 | 1.041 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.059 ± 0.006 | 0.072 ± 0.008 | unsupported | 0.106 ± 0.000 | 0.186 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.686 ± 0.014 | 0.716 ± 0.036 | unsupported | 0.896 ± 0.031 | 1.851 ± 0.055 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.143 ± 0.005 | 0.164 ± 0.003 | unsupported | 0.070 ± 0.011 | 0.181 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.490 ± 0.008 | 0.512 ± 0.028 | unsupported | 0.360 ± 0.055 | 1.319 ± 0.191 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.137 ± 0.008 | 0.144 ± 0.003 | unsupported | 0.072 ± 0.000 | 0.230 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.851 ± 0.033 | 1.913 ± 0.103 | unsupported | 1.221 ± 0.020 | 2.351 ± 0.023 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.215 ± 0.007 | 0.234 ± 0.002 | unsupported | 0.063 ± 0.001 | 0.213 ± 0.003 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.010 ± 0.015 | 1.072 ± 0.043 | unsupported | 0.498 ± 0.003 | 1.334 ± 0.027 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.154 ± 0.010 | 0.167 ± 0.005 | unsupported | unsupported | 0.251 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 2.060 ± 0.006 | 2.116 ± 0.011 | unsupported | unsupported | 3.247 ± 0.305 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.251 ± 0.004 | 0.282 ± 0.004 | unsupported | unsupported | 0.259 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.182 ± 0.015 | 1.248 ± 0.030 | unsupported | unsupported | 1.890 ± 0.097 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.010 ± 0.000 | 0.013 ± 0.000 | unsupported | 0.012 ± 0.000 | 0.044 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.100 ± 0.001 | 0.106 ± 0.002 | unsupported | 0.078 ± 0.004 | 0.234 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.032 ± 0.001 | unsupported | 0.014 ± 0.000 | 0.038 ± 0.009 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.086 ± 0.002 | 0.082 ± 0.001 | unsupported | 0.050 ± 0.002 | 0.158 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.028 ± 0.007 | 0.040 ± 0.005 | unsupported | 0.038 ± 0.001 | 0.191 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.450 ± 0.104 | 0.396 ± 0.023 | unsupported | 0.582 ± 0.014 | 1.767 ± 0.039 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.069 ± 0.002 | 0.082 ± 0.002 | unsupported | 0.111 ± 0.000 | 0.145 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.257 ± 0.029 | 0.262 ± 0.012 | unsupported | 0.228 ± 0.006 | 1.068 ± 0.071 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.058 ± 0.000 | 0.059 ± 0.001 | unsupported | 0.113 ± 0.001 | 0.192 ± 0.002 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.962 ± 0.002 | 0.931 ± 0.007 | unsupported | 1.788 ± 0.025 | 1.780 ± 0.054 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.037 ± 0.001 | 0.037 ± 0.001 | unsupported | 0.096 ± 0.001 | 0.129 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.392 ± 0.002 | 0.441 ± 0.007 | unsupported | 0.718 ± 0.010 | 0.966 ± 0.394 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.061 ± 0.001 | 0.061 ± 0.001 | unsupported | 0.121 ± 0.005 | 0.178 ± 0.017 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 1.010 ± 0.003 | 0.973 ± 0.017 | unsupported | 1.811 ± 0.009 | 1.816 ± 0.032 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.038 ± 0.001 | 0.038 ± 0.000 | unsupported | 0.097 ± 0.002 | 0.128 ± 0.008 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.410 ± 0.002 | 0.432 ± 0.003 | unsupported | 0.744 ± 0.014 | 0.995 ± 0.037 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.132 ± 0.002 | 0.148 ± 0.005 | unsupported | 0.078 ± 0.001 | 0.229 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.846 ± 0.036 | 1.913 ± 0.065 | unsupported | 1.259 ± 0.005 | 2.301 ± 0.042 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.209 ± 0.001 | 0.232 ± 0.134 | unsupported | 0.062 ± 0.002 | 0.208 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.037 ± 0.078 | 1.056 ± 0.020 | unsupported | 0.475 ± 0.003 | 1.299 ± 0.051 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.197 ± 0.001 | 0.198 ± 0.003 | unsupported | 0.261 ± 0.001 | 0.362 ± 0.002 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 3.149 ± 0.009 | 3.149 ± 0.010 | unsupported | 4.115 ± 0.023 | 4.557 ± 0.041 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.087 ± 0.000 | 0.088 ± 0.001 | unsupported | 0.202 ± 0.003 | 0.214 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 1.200 ± 0.011 | 1.212 ± 0.157 | unsupported | 1.569 ± 0.011 | 2.336 ± 0.066 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.694 ± 0.001 | 1.381 ± 0.012 | unsupported | 0.226 ± 0.007 | 0.218 ± 0.017 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 13.031 ± 0.089 | 23.090 ± 0.698 | unsupported | 5.874 ± 0.088 | 2.490 ± 0.464 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.919 ± 0.028 | 1.942 ± 0.790 | unsupported | 0.306 ± 0.010 | 0.152 ± 0.008 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 10.046 ± 0.251 | 20.608 ± 1.634 | unsupported | 2.370 ± 0.066 | 1.309 ± 0.042 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 23.718 ± 0.151 | - | unsupported | 22.609 ± 0.361 | - | 23.948 ± 0.401 | 35.984 ± 0.081 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 20.008 ± 0.232 | - | unsupported | 20.202 ± 4.484 | - | 24.197 ± 0.309 | 21.928 ± 3.477 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 17.255 ± 0.686 | - | unsupported | 15.612 ± 0.081 | - | 16.783 ± 0.100 | 17.664 ± 0.076 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 13.604 ± 0.255 | - | unsupported | 14.205 ± 0.258 | - | 16.531 ± 0.116 | 13.704 ± 0.229 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 19.074 ± 0.323 | - | unsupported | 15.996 ± 0.249 | - | 18.774 ± 0.355 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 13.847 ± 1.929 | - | unsupported | 13.986 ± 0.281 | - | 19.043 ± 0.284 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 23.708 ± 0.400 | - | unsupported | 23.639 ± 0.466 | - | 25.946 ± 0.193 | 36.497 ± 0.270 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 20.046 ± 0.182 | - | unsupported | 20.205 ± 0.136 | - | 24.143 ± 0.468 | 21.695 ± 2.049 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 51.393 ± 0.621 | - | unsupported | 55.403 ± 0.732 | - | 53.954 ± 0.122 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 25.122 ± 0.109 | - | unsupported | 27.884 ± 0.196 | - | 25.967 ± 0.123 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 52.053 ± 0.815 | - | unsupported | 55.544 ± 0.557 | - | 53.641 ± 0.238 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 25.141 ± 0.046 | - | unsupported | 27.711 ± 0.093 | - | 25.611 ± 0.149 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 23.749 ± 0.305 | - | unsupported | 23.070 ± 0.334 | - | 24.677 ± 0.319 | 35.777 ± 0.260 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 20.082 ± 0.055 | - | unsupported | 20.239 ± 0.071 | - | 24.110 ± 0.854 | 21.116 ± 0.184 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 18.730 ± 1.023 | - | unsupported | 15.797 ± 0.488 | - | 17.769 ± 1.463 | 22.156 ± 0.157 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 13.843 ± 0.055 | - | unsupported | 14.124 ± 0.031 | - | 17.859 ± 1.871 | 13.620 ± 0.281 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.576 ± 0.003 | unsupported | unsupported | 0.981 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 9.874 ± 0.168 | unsupported | unsupported | 14.032 ± 0.059 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.652 ± 0.028 | unsupported | unsupported | 0.655 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 6.943 ± 0.082 | unsupported | unsupported | 6.780 ± 0.082 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 23.769 ± 0.245 | - | unsupported | 22.486 ± 0.141 | - | 24.044 ± 0.203 | 35.835 ± 0.131 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 19.976 ± 0.120 | - | unsupported | 20.239 ± 0.264 | - | 24.522 ± 0.664 | 21.056 ± 0.185 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 113.859 ± 9.006 | - | 0.002 ± 0.000 | 110.179 ± 1.458 | 111.795 ± 4.418 | 139.470 ± 4.690 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 51.526 ± 0.367 | - | 0.002 ± 0.000 | 35.854 ± 1.471 | 60.067 ± 7.161 | 140.435 ± 15.774 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 76.141 ± 1.506 | - | 76.012 ± 5.001 | 71.480 ± 0.744 | 79.564 ± 0.636 | 82.328 ± 3.124 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 25.844 ± 0.619 | - | 26.605 ± 1.699 | 24.344 ± 0.731 | 40.236 ± 1.703 | 83.096 ± 0.747 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 227.858 ± 2.671 | - | 229.160 ± 1.255 | 232.599 ± 5.465 | 221.461 ± 2.083 | 257.525 ± 10.392 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 72.387 ± 1.105 | - | 72.511 ± 3.590 | 71.122 ± 2.114 | 113.496 ± 6.087 | 255.867 ± 2.816 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 66.611 ± 5.272 | - | 66.622 ± 6.402 | 74.843 ± 4.091 | 74.823 ± 6.653 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 21.526 ± 0.715 | - | 21.431 ± 0.992 | 25.937 ± 1.030 | 37.188 ± 0.434 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 147.797 ± 10.896 | - | 0.002 ± 0.000 | 126.679 ± 7.321 | 124.781 ± 0.351 | 158.536 ± 6.970 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 46.745 ± 4.577 | - | 0.002 ± 0.000 | 45.284 ± 3.963 | 45.555 ± 7.594 | 159.158 ± 2.730 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 107.958 ± 2.028 | - | 0.002 ± 0.000 | 89.161 ± 0.446 | 82.956 ± 0.630 | 230.344 ± 13.896 | 135.735 ± 2.029 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 30.802 ± 0.442 | - | 0.002 ± 0.000 | 88.991 ± 0.328 | 42.633 ± 0.832 | 230.998 ± 2.119 | 54.078 ± 3.416 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 65.701 ± 2.843 | - | 64.033 ± 1.959 | 74.126 ± 0.883 | 63.663 ± 1.709 | 84.253 ± 2.500 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 24.778 ± 0.087 | - | 24.744 ± 0.160 | 24.198 ± 0.544 | 33.182 ± 0.595 | 81.359 ± 3.655 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 63.530 ± 2.543 | - | 63.074 ± 2.109 | 67.442 ± 1.356 | 63.989 ± 2.082 | 84.381 ± 7.481 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 23.598 ± 1.081 | - | 23.438 ± 0.128 | 22.575 ± 0.394 | 32.946 ± 1.937 | 85.366 ± 4.031 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.158909 | 509931.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.239522 | 327470.12 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.474507 | 342156.69 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.794161 | 237135.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 5.736712 | 358544.50 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 6.620660 | 413791.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 13.616932 | 851058.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 13.983572 | 873973.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 4.951998 | 309499.88 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 4.834124 | 302132.75 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.650150 | 728134.38 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.970186 | 623136.62 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.511031 | 344439.44 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.793417 | 362088.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 164.238197 | 10264887.31 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 144.338240 | 9021140.00 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 107.213370 | 6700835.62 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 107.717672 | 6732354.50 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 27.788633 | 1736789.56 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.240119 | 515007.44 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.813972 | 363373.25 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.084240 | 380265.00 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 194.249477 | 12140592.31 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 92.862773 | 5803923.31 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 68.436290 | 4277268.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 68.028059 | 4251753.69 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.165072 | 1010317.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 18.886889 | 1180430.56 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 346.977373 | 21686085.81 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 337.387597 | 21086724.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.968101 | 1123006.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 16.489527 | 1030595.44 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 234.457196 | 14653574.75 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 226.535481 | 14158467.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.782171 | 1048885.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 16.066026 | 1004126.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 348.351154 | 21771947.12 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 369.174798 | 23073424.88 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.917767 | 1119860.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 18.672077 | 1167004.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 227.525068 | 14220316.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 223.465483 | 13966592.69 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.386941 | 146670.95 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.627073 | 166048.02 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.539072 | 149048.00 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.584779 | 149762.17 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.228713 | 653589.12 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.388891 | 2548611.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 19.039718 | 2379964.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 18.905540 | 2363192.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.494309 | 117098.58 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.935100 | 77110.94 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.292320 | 82692.50 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.376984 | 84015.38 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.917740 | 239717.50 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.417686 | 1052210.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.365020 | 920627.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.056929 | 1007116.12 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.721479 | 245648.11 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.189545 | 127961.64 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.362644 | 83791.31 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.431125 | 84861.33 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 23.013828 | 2876728.50 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 15.090363 | 1886295.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.723175 | 1340396.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.613892 | 1326736.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.620556 | 150321.19 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.636700 | 103698.44 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.033990 | 47406.09 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.170540 | 49539.69 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.230573 | 1153821.62 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.954248 | 744281.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.537963 | 567245.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.064077 | 633009.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.022488 | 187851.38 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.894863 | 217107.23 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 13.481726 | 210651.97 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 13.554093 | 211782.70 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.679568 | 1959946.00 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.628552 | 4328569.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 26.910279 | 3363784.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 26.878171 | 3359771.38 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.288468 | 129507.31 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.223102 | 112860.97 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.984947 | 93514.80 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.046618 | 94478.41 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.325322 | 1040665.25 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.881434 | 1610179.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.439553 | 1304944.12 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 10.719514 | 1339939.25 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.925976 | 186343.38 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.779429 | 105928.58 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.776279 | 59004.36 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.583157 | 71611.83 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.807548 | 1850943.50 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.166689 | 895836.12 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.490852 | 686356.50 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.731396 | 716424.50 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.565526 | 180711.34 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.457919 | 69654.98 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.157391 | 143084.23 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 10.509198 | 164206.22 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.551234 | 1318904.25 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.881523 | 360190.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.923310 | 490413.75 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.093109 | 511638.62 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.747847 | 230435.11 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.616084 | 72126.31 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.790320 | 137348.75 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.239501 | 144367.20 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.811612 | 2351451.50 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.764794 | 1220599.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.807926 | 1850990.75 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.305137 | 1913142.12 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.651623 | 213306.61 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.032044 | 63000.69 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.741780 | 214715.31 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 14.973740 | 233964.69 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.675668 | 1334458.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.984423 | 498052.88 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.080273 | 1010034.12 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.574850 | 1071856.25 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.066487 | 251038.86 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.848137 | 153877.14 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.678690 | 166854.53 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.972054 | 3246506.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 16.480297 | 2060037.12 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 16.929639 | 2116204.88 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 16.582172 | 259096.44 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 16.084593 | 251321.77 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 18.032146 | 281752.28 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.121034 | 1890129.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.457308 | 1182163.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.983382 | 1247922.75 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.800220 | 43753.44 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.784725 | 12261.33 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.651118 | 10173.72 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.853967 | 13343.23 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.870382 | 233797.75 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.620774 | 77596.75 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.803342 | 100417.75 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.844403 | 105550.38 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.445316 | 38208.06 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.875456 | 13679.00 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.738495 | 27163.98 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.036294 | 31817.09 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.266002 | 158250.25 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.397043 | 49630.38 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.686970 | 85871.25 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.659940 | 82492.50 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.232537 | 191133.39 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.402386 | 37537.28 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.802533 | 28164.58 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.553700 | 39901.56 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.139626 | 1767453.25 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.655433 | 581929.12 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.603024 | 450378.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.165289 | 395661.12 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.278333 | 144973.95 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.100531 | 110945.80 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.419627 | 69056.67 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.258549 | 82164.83 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.543953 | 1067994.12 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.826624 | 228328.00 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.055603 | 256950.38 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.092147 | 261518.38 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.281599 | 191899.98 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.263792 | 113496.75 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.718774 | 58105.84 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.769419 | 58897.17 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.242464 | 1780308.00 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.302582 | 1787822.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.696490 | 962061.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.445290 | 930661.25 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.282639 | 129416.23 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.113251 | 95519.55 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.338327 | 36536.36 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.392036 | 37375.56 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.731368 | 966421.00 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.745791 | 718223.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.135441 | 391930.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.524473 | 440559.12 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.403237 | 178175.58 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.725051 | 120703.92 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.890177 | 60784.02 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.927221 | 61362.83 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.525570 | 1815696.25 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.486804 | 1810850.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.081206 | 1010150.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.787454 | 973431.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.163864 | 127560.38 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.226888 | 97295.12 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.414880 | 37732.50 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.452795 | 38324.92 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.962588 | 995323.50 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.948059 | 743507.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.281656 | 410207.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.454721 | 431840.12 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.667049 | 229172.64 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.960421 | 77506.58 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.447595 | 131993.67 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.473345 | 148021.02 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.407093 | 2300886.62 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.075370 | 1259421.25 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.764742 | 1845592.75 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.303354 | 1912919.25 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.282811 | 207543.92 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.966978 | 61984.03 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 13.397373 | 209333.95 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 14.871721 | 232370.64 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.393653 | 1299206.62 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.799121 | 474890.12 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.298183 | 1037272.88 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.444729 | 1055591.12 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 23.195726 | 362433.22 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.728875 | 261388.67 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.620498 | 197195.28 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.669891 | 197967.05 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 36.455163 | 4556895.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 32.923422 | 4115427.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.191664 | 3148958.00 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.192475 | 3149059.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.725332 | 214458.31 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.931007 | 202046.98 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.568466 | 87007.28 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.633050 | 88016.41 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 18.687668 | 2335958.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.555656 | 1569457.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.602602 | 1200325.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.696399 | 1212049.88 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.978175 | 218408.98 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.449729 | 225777.02 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 44.435923 | 694311.30 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 88.369065 | 1380766.64 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.921496 | 2490187.00 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 46.992020 | 5874002.50 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 104.248111 | 13031013.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 184.723572 | 23090446.50 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.719081 | 151860.64 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 19.552735 | 305511.48 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 58.784318 | 918504.97 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 124.308327 | 1942317.61 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.475713 | 1309464.12 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.960255 | 2370031.88 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 80.370372 | 10046296.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 164.863898 | 20607987.25 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 15.688152 | 980509.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 9.212099 | 575756.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 224.518292 | 14032393.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 157.981827 | 9873864.19 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 10.483622 | 655226.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 10.428548 | 651784.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 108.472450 | 6779528.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 111.090430 | 6943151.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.024005 | 1500.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002604 | 162.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.024586 | 1536.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002835 | 177.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.021492 | 1343.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.010085 | 630.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000220 | 13.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.021372 | 1335.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.009013 | 563.31 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.021963 | 1372.69 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006931 | 433.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000320 | 20.00 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022924 | 1432.75 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006870 | 429.38 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000150 | 9.38 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.020080 | 1255.00 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004386 | 274.12 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020580 | 1286.25 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004086 | 255.38 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 15.9x faster than the slowest successful cell (`pytorch-cpu`, 23.343 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 27.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 30.0x faster than the slowest successful cell (`pytorch-cpu`, 27.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 27.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 14.5x faster than the slowest successful cell (`pytorch-cpu`, 27.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 12.540 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`pytorch-cpu`, 12.540 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 12.540 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 28.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 30.3x faster than the slowest successful cell (`pytorch-cpu`, 28.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 28.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 28.065 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 11.476 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 11.476 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`pytorch-cpu`, 11.476 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `jax-cpu` is 10.8x faster than the slowest successful cell (`julia-base`, 7.933 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=1, shape=`1048576+1048576`): `pytorch-cpu` is 11.1x faster than the slowest successful cell (`julia-base`, 7.933 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `jax-cpu` is 11.6x faster than the slowest successful cell (`julia-base`, 8.318 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 25.6x faster than the slowest successful cell (`julia-base`, 8.318 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 25.1x faster than the slowest successful cell (`julia-base`, 8.318 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 23.3x faster than the slowest successful cell (`julia-base`, 8.318 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 11.2x faster than the slowest successful cell (`julia-base`, 8.277 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 8.277 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`julia-base`, 8.277 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 11.6x faster than the slowest successful cell (`julia-base`, 6.458 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`julia-base`, 6.458 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `jax-cpu` is 11.6x faster than the slowest successful cell (`julia-base`, 9.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `pytorch-cpu` is 10.3x faster than the slowest successful cell (`julia-base`, 9.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 9.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=1, shape=`2097152`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`julia-base`, 9.551 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 18.6x faster than the slowest successful cell (`julia-base`, 8.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 25.7x faster than the slowest successful cell (`julia-base`, 8.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 27.9x faster than the slowest successful cell (`julia-base`, 8.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 25.9x faster than the slowest successful cell (`julia-base`, 8.494 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5414.5x faster than the slowest successful cell (`julia-base`, 10.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 10.3x faster than the slowest successful cell (`julia-base`, 10.445 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 14.3x faster than the slowest successful cell (`julia-base`, 10.445 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 16.2x faster than the slowest successful cell (`julia-base`, 10.445 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4257.9x faster than the slowest successful cell (`julia-base`, 10.445 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 3.400 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 12.8x faster than the slowest successful cell (`tenferro-eager`, 1.942 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 15.7x faster than the slowest successful cell (`tenferro-eager`, 20.608 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 81944.8x faster than the slowest successful cell (`julia-base`, 139.470 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 61486.5x faster than the slowest successful cell (`julia-base`, 140.435 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 87929.0x faster than the slowest successful cell (`julia-base`, 158.536 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 68513.9x faster than the slowest successful cell (`julia-base`, 159.158 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 139348.8x faster than the slowest successful cell (`julia-base`, 230.344 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 107291.2x faster than the slowest successful cell (`julia-base`, 230.998 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 111.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 95.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 171.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 71.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 139.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 183.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 9049.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 90.5x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 6836.1 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 17.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 157717.7 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1577.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 117528.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 293.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 148882.7 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1488.8x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 115555.5 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 288.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 81196.4 GB/s at 0.002 ms. The conservative physical lower bound is 1.342 ms, so the cell is 812.0x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 62339.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 155.8x faster than the bound.
