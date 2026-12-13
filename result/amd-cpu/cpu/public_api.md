# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261213_184836/run.yaml`
- Timestamp: `2026-12-13T18:48:36.851476+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261213_184836`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261213_184836/cpu_public_api_t1_20261213_184836.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261213_184836/cpu_public_api_t4_20261213_184836.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 2.328 ± 0.110 | - | 2.439 ± 0.063 | 2.658 ± 0.070 | 3.126 ± 0.141 | 3.411 ± 0.091 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 1.911 ± 0.156 | - | 1.988 ± 0.176 | 1.458 ± 0.066 | 3.560 ± 1.365 | 2.826 ± 0.397 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 120.091 ± 0.972 | - | 121.548 ± 4.143 | 124.680 ± 3.193 | 119.773 ± 2.678 | 126.919 ± 4.316 | 146.499 ± 3.347 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 43.549 ± 0.880 | - | 45.089 ± 1.053 | 44.773 ± 0.579 | 64.052 ± 0.585 | 125.875 ± 1.403 | 57.952 ± 14.604 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 89.184 ± 2.495 | - | 93.278 ± 3.104 | 81.716 ± 2.033 | 87.746 ± 0.727 | 99.323 ± 4.846 | 102.906 ± 1.446 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 39.698 ± 2.056 | - | 37.970 ± 1.338 | 29.454 ± 1.087 | 46.777 ± 1.604 | 101.697 ± 6.620 | 47.689 ± 2.105 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 24.922 ± 2.642 | - | 25.035 ± 0.772 | 21.746 ± 2.367 | 63.981 ± 1.344 | 24.498 ± 2.850 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 12.091 ± 1.011 | - | 12.160 ± 0.846 | 10.598 ± 0.434 | 31.957 ± 1.134 | 13.353 ± 15.963 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 23.860 ± 1.025 | - | unsupported | 21.399 ± 0.564 | 75.720 ± 1.788 | 25.385 ± 4.376 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 12.186 ± 0.595 | - | unsupported | 11.073 ± 0.654 | 34.819 ± 2.213 | 15.618 ± 3.260 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 6.433 ± 0.373 | - | 6.420 ± 0.364 | 9.422 ± 0.890 | 11.078 ± 0.114 | 9.852 ± 0.129 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 8.695 ± 0.140 | - | 9.216 ± 1.252 | 9.525 ± 0.973 | 16.395 ± 0.181 | 17.350 ± 1.239 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 46.305 ± 2.230 | - | 47.380 ± 2.171 | 90.624 ± 1.353 | 89.240 ± 2.672 | 67.175 ± 12.631 | 67.624 ± 4.255 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 21.766 ± 0.724 | - | 22.126 ± 1.030 | 40.630 ± 0.534 | 45.727 ± 1.487 | 67.052 ± 7.834 | 33.656 ± 5.866 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 80.882 ± 3.706 | - | 81.739 ± 3.320 | 120.326 ± 5.411 | 179.714 ± 1.984 | 104.590 ± 7.014 | 109.166 ± 14.055 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 36.174 ± 3.662 | - | 36.270 ± 3.227 | 50.250 ± 1.274 | 71.042 ± 1.294 | 104.480 ± 7.783 | 44.910 ± 9.450 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 69.372 ± 2.660 | - | 67.629 ± 1.331 | 69.310 ± 3.386 | 73.074 ± 0.660 | 72.691 ± 3.234 | 75.386 ± 3.225 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 27.115 ± 0.952 | - | 27.341 ± 0.932 | 26.075 ± 1.204 | 39.923 ± 1.329 | 75.120 ± 2.745 | 35.092 ± 1.539 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.697 ± 0.066 | - | 15.045 ± 0.117 | 14.014 ± 0.864 | 9.755 ± 0.500 | 2.508 ± 0.168 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 0.846 ± 0.025 | - | 6.726 ± 0.683 | 7.008 ± 0.590 | 2.294 ± 0.019 | 2.646 ± 0.174 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 4.556 ± 0.573 | - | 4.437 ± 0.348 | 3.912 ± 0.120 | 4.612 ± 0.224 | 5.535 ± 0.292 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 2.914 ± 0.080 | - | 2.871 ± 0.296 | 2.665 ± 0.485 | 6.188 ± 0.366 | 5.723 ± 0.557 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 2.981 ± 0.299 | - | 3.097 ± 0.085 | 2.736 ± 0.468 | 3.618 ± 0.290 | 3.632 ± 0.197 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 2.446 ± 0.292 | - | 2.487 ± 0.064 | 1.817 ± 0.041 | 3.095 ± 0.133 | 3.081 ± 0.217 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 4.802 ± 0.241 | - | 4.986 ± 0.601 | 3.172 ± 0.137 | 4.203 ± 0.126 | 4.579 ± 0.275 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 5.614 ± 0.167 | - | 4.898 ± 0.075 | 3.311 ± 0.464 | 6.129 ± 0.078 | 6.511 ± 0.282 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 24.067 ± 2.892 | - | 24.013 ± 1.185 | 20.654 ± 0.674 | 63.825 ± 3.895 | 21.924 ± 0.883 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 13.579 ± 1.017 | - | 13.556 ± 0.799 | 10.712 ± 0.050 | 31.986 ± 0.986 | 11.628 ± 0.755 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 22.978 ± 1.975 | - | unsupported | 21.327 ± 0.820 | 60.477 ± 2.161 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 13.931 ± 0.656 | - | unsupported | 10.913 ± 0.526 | 29.167 ± 1.918 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 119.165 ± 1.394 | - | 119.900 ± 2.268 | 122.181 ± 3.761 | 127.508 ± 5.131 | 130.211 ± 4.305 | 146.881 ± 2.889 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 43.888 ± 1.304 | - | 43.308 ± 0.777 | 44.612 ± 1.450 | 67.504 ± 1.341 | 129.331 ± 6.372 | 60.109 ± 4.450 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 139.032 ± 1.855 | - | 136.807 ± 0.993 | 145.118 ± 3.680 | 149.608 ± 1.224 | 144.769 ± 14.176 | 161.499 ± 2.537 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 54.928 ± 1.470 | - | 53.077 ± 4.023 | 53.457 ± 1.496 | 81.833 ± 1.306 | 148.362 ± 7.862 | 66.444 ± 2.782 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 15.849 ± 0.367 | - | 47.791 ± 2.535 | 35.330 ± 1.321 | 52.213 ± 1.583 | 59.167 ± 6.531 | 61.022 ± 5.060 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 6.633 ± 0.130 | - | 18.757 ± 0.728 | 23.581 ± 1.313 | 26.312 ± 1.102 | 64.022 ± 7.090 | 25.562 ± 4.852 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 14.906 ± 1.704 | - | 14.637 ± 1.945 | 34.416 ± 3.195 | 42.179 ± 1.102 | 39.275 ± 4.182 | 41.843 ± 3.354 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 5.938 ± 0.284 | - | 6.298 ± 0.912 | 13.048 ± 1.022 | 21.533 ± 0.572 | 41.607 ± 5.317 | 15.631 ± 12.176 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 46.695 ± 1.022 | - | 46.464 ± 1.048 | 75.022 ± 1.962 | 56.819 ± 0.639 | 44.487 ± 1.268 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 23.303 ± 0.697 | - | 23.354 ± 4.265 | 28.020 ± 1.491 | 27.995 ± 0.542 | 43.969 ± 0.943 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 12.695 ± 0.593 | - | 12.637 ± 0.616 | 27.176 ± 2.744 | 66.639 ± 1.655 | 54.069 ± 3.267 | 60.263 ± 1.914 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 5.862 ± 0.298 | - | 6.013 ± 0.615 | 11.533 ± 0.302 | 37.171 ± 1.012 | 58.194 ± 7.417 | 25.937 ± 7.600 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 139.121 ± 1.149 | - | 139.205 ± 2.676 | 141.844 ± 2.274 | 172.034 ± 4.414 | 149.563 ± 2.639 | 163.276 ± 2.528 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 56.829 ± 6.198 | - | 52.997 ± 0.470 | 53.072 ± 2.491 | 88.851 ± 2.048 | 147.534 ± 1.187 | 65.457 ± 1.055 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 8.907 ± 0.905 | - | 8.019 ± 0.636 | 20.903 ± 2.050 | 28.885 ± 1.725 | 53.076 ± 5.018 | 56.356 ± 7.139 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 3.877 ± 0.462 | - | 3.770 ± 0.108 | 10.490 ± 0.361 | 18.563 ± 0.675 | 52.308 ± 6.929 | 23.727 ± 13.633 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 10.612 ± 0.268 | - | 10.748 ± 0.584 | 17.237 ± 0.422 | 15.132 ± 0.226 | 29.209 ± 0.909 | 32.619 ± 2.921 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 4.709 ± 0.200 | - | 5.023 ± 0.345 | 8.682 ± 0.342 | 11.041 ± 0.710 | 28.765 ± 5.620 | 14.326 ± 6.847 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 13.369 ± 0.275 | - | 13.476 ± 0.391 | 26.102 ± 0.728 | 61.620 ± 2.310 | 69.869 ± 6.739 | 73.453 ± 3.777 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 6.108 ± 0.164 | - | 6.241 ± 0.224 | 11.229 ± 0.625 | 34.040 ± 0.912 | 66.728 ± 9.673 | 29.526 ± 13.487 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 6.543 ± 0.511 | - | 6.791 ± 0.465 | 15.283 ± 0.369 | 37.644 ± 2.449 | 35.719 ± 5.865 | 43.162 ± 10.362 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 3.076 ± 0.234 | - | 3.047 ± 0.107 | 8.074 ± 0.713 | 21.615 ± 0.590 | 36.217 ± 6.686 | 17.110 ± 8.256 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.171 ± 0.046 | 0.192 ± 0.058 | unsupported | unsupported | 0.469 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.179 ± 0.018 | 0.212 ± 0.016 | unsupported | unsupported | 0.356 ± 0.030 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 137.620 ± 2.580 | - | 138.517 ± 1.820 | 144.896 ± 1.866 | 155.756 ± 6.000 | 151.405 ± 2.507 | 162.046 ± 2.465 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 53.611 ± 1.492 | - | 53.540 ± 0.608 | 53.820 ± 1.072 | 83.293 ± 2.278 | 154.140 ± 20.386 | 67.158 ± 2.607 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 138.828 ± 1.945 | - | 137.832 ± 2.549 | 144.598 ± 1.382 | 152.967 ± 1.688 | 148.008 ± 1.896 | 161.116 ± 0.612 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 53.769 ± 0.615 | - | 53.953 ± 2.364 | 52.753 ± 1.383 | 81.731 ± 1.513 | 152.375 ± 3.079 | 66.179 ± 3.738 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 138.170 ± 1.667 | - | 139.265 ± 3.187 | 140.866 ± 1.925 | 151.731 ± 1.259 | 146.483 ± 3.716 | 164.436 ± 2.220 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 53.449 ± 1.201 | - | 52.852 ± 0.680 | 51.599 ± 0.468 | 80.615 ± 0.961 | 149.966 ± 1.468 | 66.178 ± 1.134 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 120.585 ± 1.897 | - | 120.681 ± 2.162 | 122.416 ± 2.247 | 128.773 ± 3.185 | 128.948 ± 2.858 | 148.344 ± 0.934 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 43.988 ± 1.602 | - | 44.464 ± 3.118 | 43.243 ± 0.509 | 67.568 ± 1.901 | 132.976 ± 4.953 | 57.495 ± 8.171 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 60.141 ± 3.632 | - | 61.013 ± 1.184 | 31.287 ± 1.523 | 69.186 ± 2.215 | 109.984 ± 1.490 | 82.456 ± 9.095 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 25.102 ± 0.675 | - | 25.386 ± 1.661 | 12.911 ± 0.473 | 36.698 ± 1.727 | 108.788 ± 14.799 | 34.867 ± 13.091 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 42.709 ± 5.843 | - | 42.958 ± 1.326 | 28.299 ± 2.308 | 84.933 ± 2.673 | 35.219 ± 1.896 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 10.953 ± 0.672 | - | 11.539 ± 1.256 | 8.703 ± 0.891 | 43.426 ± 1.514 | 36.538 ± 2.005 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.825 ± 0.079 | - | 1.842 ± 0.067 | 16.020 ± 0.737 | 1.580 ± 0.010 | 1.433 ± 0.026 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.812 ± 0.008 | - | 0.910 ± 0.040 | 10.945 ± 0.236 | 0.875 ± 0.033 | 1.278 ± 0.016 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.028 ± 0.005 | - | 1.028 ± 0.006 | 2.487 ± 0.058 | 4.553 ± 0.210 | 1.126 ± 0.005 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.541 ± 0.014 | - | 0.612 ± 0.021 | 1.966 ± 0.622 | 2.490 ± 1.222 | 1.082 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 41.219 ± 1.658 | - | 40.406 ± 0.464 | 28.401 ± 0.387 | 87.703 ± 2.595 | 33.523 ± 0.847 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 11.513 ± 0.336 | - | 11.317 ± 1.050 | 9.312 ± 7.580 | 64.652 ± 25.311 | 34.021 ± 1.142 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.805 ± 0.029 | - | 1.964 ± 0.156 | 15.745 ± 0.178 | 1.577 ± 0.124 | 1.457 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.811 ± 0.061 | - | 0.836 ± 0.004 | 11.550 ± 0.938 | 0.888 ± 0.012 | 1.315 ± 0.012 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 5.402 ± 0.951 | - | 5.893 ± 1.126 | 17.145 ± 1.330 | 19.183 ± 1.284 | 5.210 ± 0.688 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 2.352 ± 0.145 | - | 2.158 ± 0.063 | 7.626 ± 1.000 | 11.508 ± 4.377 | 5.692 ± 1.595 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 12.891 ± 0.628 | - | 14.880 ± 0.968 | 15.756 ± 2.813 | 39.867 ± 1.200 | 17.295 ± 3.802 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 5.872 ± 0.303 | - | 6.126 ± 1.118 | 6.039 ± 1.442 | 19.993 ± 0.800 | 16.801 ± 3.104 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 1.101 ± 0.059 | - | 1.062 ± 0.025 | 1.230 ± 0.040 | 1.128 ± 0.007 | 1.096 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.574 ± 0.014 | - | 0.578 ± 0.013 | 0.791 ± 0.031 | 1.019 ± 0.285 | 1.043 ± 0.006 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.046 ± 0.007 | - | 1.155 ± 0.121 | 1.056 ± 0.001 | 1.231 ± 0.024 | 1.062 ± 0.009 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.587 ± 0.030 | - | 0.567 ± 0.053 | 0.568 ± 0.012 | 1.003 ± 0.362 | 1.036 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 14.794 ± 2.494 | - | 13.426 ± 2.809 | 15.365 ± 0.911 | 23.314 ± 2.640 | 16.381 ± 1.351 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 6.938 ± 1.075 | - | 6.461 ± 0.772 | 6.826 ± 1.520 | 11.563 ± 1.140 | 22.237 ± 1.586 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 1.039 ± 0.025 | - | 1.043 ± 0.035 | 1.183 ± 0.066 | 1.122 ± 0.004 | 1.144 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.507 ± 0.011 | - | 0.568 ± 0.012 | 0.732 ± 0.006 | 1.136 ± 0.495 | 1.104 ± 0.010 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.126 ± 0.031 | - | 1.006 ± 0.013 | 1.069 ± 0.023 | 1.128 ± 0.023 | 1.081 ± 0.007 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.508 ± 0.008 | - | 0.581 ± 0.015 | 0.570 ± 0.016 | 0.731 ± 0.026 | 1.044 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 1.067 ± 0.051 | 1.074 ± 0.057 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.529 ± 0.036 | 0.574 ± 0.006 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 35.814 ± 1.361 | - | 35.291 ± 1.150 | 51.793 ± 2.075 | 67.466 ± 1.156 | 63.418 ± 12.495 | 67.428 ± 5.947 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 12.974 ± 0.763 | - | 12.846 ± 0.375 | 20.379 ± 0.409 | 35.332 ± 2.792 | 66.309 ± 12.772 | 36.579 ± 7.584 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 150.726 ± 3.820 | - | 152.801 ± 1.633 | 150.546 ± 2.110 | 208.453 ± 2.033 | 205.903 ± 4.687 | 205.577 ± 2.481 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 47.761 ± 0.681 | - | 48.868 ± 1.590 | 46.215 ± 1.141 | 108.705 ± 1.374 | 217.237 ± 5.694 | 87.619 ± 4.435 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 146.737 ± 1.809 | - | 144.823 ± 1.505 | 158.570 ± 2.254 | 151.151 ± 2.153 | 147.336 ± 1.154 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 59.411 ± 0.853 | - | 58.615 ± 1.635 | 56.058 ± 0.668 | 80.679 ± 2.899 | 151.296 ± 1.617 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 124.484 ± 2.665 | - | 123.776 ± 1.659 | 126.584 ± 0.856 | 135.958 ± 1.808 | 131.562 ± 2.945 | 150.181 ± 2.057 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 45.003 ± 0.930 | - | 45.310 ± 1.047 | 46.107 ± 0.443 | 71.388 ± 0.584 | 131.718 ± 2.800 | 60.270 ± 7.573 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 10.838 ± 0.723 | - | 11.370 ± 6.785 | 28.646 ± 0.938 | 67.957 ± 1.034 | 57.424 ± 11.208 | 55.936 ± 3.993 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 4.663 ± 0.192 | - | 4.693 ± 0.113 | 11.912 ± 0.462 | 38.221 ± 2.232 | 56.948 ± 6.765 | 28.832 ± 7.360 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 132.288 ± 1.103 | - | 131.127 ± 2.181 | 133.835 ± 2.927 | 136.113 ± 2.434 | 165.700 ± 3.036 | 165.635 ± 3.272 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 45.537 ± 0.346 | - | 45.636 ± 0.301 | 46.062 ± 1.402 | 71.834 ± 3.048 | 169.810 ± 3.848 | 69.316 ± 2.322 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 138.434 ± 1.062 | - | 138.781 ± 2.054 | 144.882 ± 1.707 | 155.080 ± 14.450 | 147.778 ± 3.482 | 162.166 ± 3.984 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 78.137 ± 27.815 | - | 53.607 ± 1.814 | 52.973 ± 1.142 | 80.263 ± 1.651 | 150.730 ± 8.321 | 68.074 ± 7.241 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 29.055 ± 0.445 | - | 29.371 ± 0.787 | 31.313 ± 2.696 | 24.976 ± 2.298 | 64.267 ± 8.208 | 67.967 ± 5.535 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 12.686 ± 0.373 | - | 12.670 ± 1.355 | 13.768 ± 1.676 | 18.098 ± 0.946 | 63.339 ± 7.657 | 28.773 ± 12.605 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 144.332 ± 1.485 | 145.667 ± 1.383 | unsupported | 161.339 ± 3.509 | 152.497 ± 1.975 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 58.445 ± 0.604 | 57.723 ± 1.242 | unsupported | 56.231 ± 0.679 | 81.745 ± 0.513 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 1.167 ± 0.011 | - | 1.112 ± 0.060 | 1.091 ± 0.013 | 1.094 ± 0.010 | 6.017 ± 5.328 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.572 ± 0.007 | - | 0.585 ± 0.014 | 0.599 ± 0.044 | 1.194 ± 0.062 | 5.686 ± 4.587 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 1.124 ± 0.085 | - | 1.173 ± 0.074 | 1.060 ± 0.027 | 1.104 ± 0.064 | 5.705 ± 4.825 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.571 ± 0.011 | - | 0.570 ± 0.009 | 0.581 ± 0.010 | 0.626 ± 0.078 | 1.411 ± 0.067 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.720 ± 0.093 | - | unsupported | 1.626 ± 0.016 | 1.593 ± 0.023 | 6.315 ± 8.339 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.861 ± 0.002 | - | unsupported | 0.888 ± 0.014 | 1.322 ± 0.349 | 6.110 ± 5.243 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.481 ± 0.012 | - | 0.655 ± 0.017 | 0.801 ± 0.025 | 0.381 ± 0.037 | 1.246 ± 0.135 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.361 ± 0.032 | - | 0.466 ± 0.014 | 0.421 ± 0.018 | 0.389 ± 0.021 | 1.304 ± 0.142 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 1.112 ± 0.064 | - | 1.183 ± 0.004 | 1.644 ± 0.043 | 1.091 ± 0.026 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.580 ± 0.020 | - | 0.585 ± 0.010 | 0.890 ± 0.011 | 0.606 ± 0.045 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 1.166 ± 0.010 | - | 1.167 ± 0.007 | 1.081 ± 0.008 | 1.087 ± 0.009 | 2.687 ± 13.879 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.609 ± 0.013 | - | 0.613 ± 0.012 | 0.616 ± 0.017 | 0.624 ± 0.018 | 5.471 ± 8.013 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.748 ± 0.007 | - | 0.975 ± 0.004 | 1.272 ± 0.011 | 0.739 ± 0.048 | 2.418 ± 0.194 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.910 ± 0.007 | - | 1.039 ± 0.025 | 1.123 ± 0.066 | 0.692 ± 0.026 | 2.389 ± 0.201 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.610 ± 0.026 | - | 0.001 ± 0.000 | 1.591 ± 0.027 | 1.610 ± 0.031 | 7.671 ± 5.861 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.844 ± 0.014 | - | 0.002 ± 0.000 | 0.845 ± 0.025 | 0.856 ± 0.053 | 6.665 ± 2.627 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.062 ± 0.001 | - | 0.063 ± 0.001 | 0.071 ± 0.001 | 0.094 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.113 ± 0.003 | - | 0.112 ± 0.002 | 0.084 ± 0.003 | 0.123 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.215 ± 0.006 | - | 0.207 ± 0.005 | 0.289 ± 0.010 | 0.249 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.038 ± 0.005 | - | 0.039 ± 0.000 | 0.140 ± 0.006 | 0.128 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.039 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.294 ± 0.015 | - | 0.325 ± 0.015 | 0.949 ± 0.008 | 0.620 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.032 ± 0.000 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.043 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.061 ± 0.001 | - | 0.083 ± 0.004 | 0.059 ± 0.002 | 0.075 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.112 ± 0.003 | - | 0.154 ± 0.020 | 0.094 ± 0.001 | 0.110 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.090 ± 0.008 | - | 0.080 ± 0.001 | 0.312 ± 0.011 | 0.283 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.061 ± 0.002 | - | 0.071 ± 0.000 | 0.109 ± 0.002 | 0.140 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.003 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.174 ± 0.026 | - | 0.172 ± 0.014 | 0.780 ± 0.020 | 1.200 ± 0.226 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.015 ± 0.001 | - | 0.019 ± 0.000 | 0.045 ± 0.001 | 0.062 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.005 ± 0.003 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.019 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.395 ± 0.008 | - | 0.395 ± 0.005 | 0.636 ± 0.013 | 0.677 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.852 ± 0.007 | - | 1.855 ± 0.100 | 1.965 ± 0.052 | 2.301 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 6.279 ± 0.418 | - | 6.130 ± 0.207 | 6.265 ± 0.097 | 7.695 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.675 ± 0.019 | - | 1.882 ± 0.158 | 1.406 ± 0.047 | 2.237 ± 0.115 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.006 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.092 ± 0.004 | - | 0.094 ± 0.010 | 0.086 ± 0.001 | 0.140 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.001 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.001 | 0.014 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.026 ± 0.001 | 0.073 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.009 ± 0.004 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | 0.032 ± 0.001 | 0.078 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 13.451 ± 1.214 | - | 13.378 ± 0.182 | 12.360 ± 0.628 | 16.765 ± 1.228 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.727 ± 0.007 | - | 0.745 ± 0.015 | 0.625 ± 0.012 | 0.811 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.021 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.048 ± 0.006 | - | 0.051 ± 0.000 | 0.057 ± 0.000 | 0.102 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.213 ± 0.007 | - | 0.209 ± 0.007 | 0.653 ± 0.101 | 0.705 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.712 ± 0.046 | - | 0.700 ± 0.011 | 2.107 ± 0.176 | 2.921 ± 0.297 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.159 ± 0.134 | - | 2.251 ± 0.193 | 7.630 ± 0.472 | 6.895 ± 0.436 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.916 ± 0.035 | - | 1.947 ± 0.138 | 1.248 ± 0.009 | 3.385 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.094 ± 0.002 | - | 0.117 ± 0.010 | 0.110 ± 0.001 | 0.165 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.012 ± 0.001 | 0.012 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.002 | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.020 ± 0.001 | - | 0.026 ± 0.000 | 0.024 ± 0.001 | 0.050 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.013 ± 0.002 | 0.015 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.026 ± 0.000 | - | 0.036 ± 0.005 | 0.030 ± 0.000 | 0.056 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 5.603 ± 0.188 | - | 5.598 ± 0.717 | 9.945 ± 0.876 | 30.988 ± 6.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.283 ± 0.008 | - | 0.315 ± 0.045 | 0.789 ± 0.013 | 1.994 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.018 ± 0.001 | - | 0.022 ± 0.000 | 0.023 ± 0.002 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.060 ± 0.009 | 0.053 ± 0.000 | 0.087 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.396 ± 0.048 | - | 0.368 ± 0.006 | 0.398 ± 0.010 | 0.350 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.803 ± 0.013 | - | 1.815 ± 0.020 | 1.542 ± 0.010 | 1.748 ± 0.140 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.493 ± 0.202 | - | 5.434 ± 0.067 | 4.535 ± 0.051 | 5.455 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.220 ± 0.033 | - | 1.234 ± 0.144 | 0.793 ± 0.008 | 1.199 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.070 ± 0.001 | - | 0.075 ± 0.001 | 0.058 ± 0.001 | 0.101 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.002 | 0.007 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.019 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | 0.023 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 9.696 ± 0.257 | - | 9.800 ± 0.204 | 6.323 ± 0.533 | 8.500 ± 0.302 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.662 ± 0.080 | - | 0.630 ± 0.005 | 0.398 ± 0.010 | 0.600 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.003 | 0.017 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.048 ± 0.001 | - | 0.049 ± 0.000 | 0.045 ± 0.012 | 0.078 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.372 ± 0.009 | - | 0.543 ± 0.025 | 0.549 ± 0.208 | 0.333 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.665 ± 0.095 | - | 0.624 ± 0.007 | 1.566 ± 0.063 | 1.127 ± 0.082 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.942 ± 0.014 | - | 2.003 ± 0.170 | 5.585 ± 0.230 | 4.194 ± 0.140 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.203 ± 0.009 | - | 1.206 ± 0.258 | 0.823 ± 0.027 | 1.995 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.075 ± 0.002 | - | 0.088 ± 0.001 | 0.080 ± 0.001 | 0.109 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.003 ± 0.001 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.001 | 0.019 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.002 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.004 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.022 ± 0.001 | - | 0.032 ± 0.000 | 0.023 ± 0.002 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 3.973 ± 0.040 | - | 3.757 ± 0.284 | 6.367 ± 0.373 | 12.049 ± 3.844 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.211 ± 0.009 | - | 0.220 ± 0.009 | 0.552 ± 0.014 | 0.454 ± 0.095 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.020 ± 0.000 | 0.017 ± 0.000 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.049 ± 0.000 | - | 0.057 ± 0.000 | 0.041 ± 0.000 | 0.067 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.296 ± 0.011 | - | 0.288 ± 0.023 | 0.219 ± 0.010 | 0.366 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.376 ± 0.013 | - | 1.373 ± 0.012 | 0.843 ± 0.079 | 1.650 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 4.319 ± 0.010 | - | 4.717 ± 0.091 | 2.573 ± 0.216 | 5.497 ± 0.400 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.895 ± 0.009 | - | 0.891 ± 0.008 | 0.415 ± 0.033 | 1.085 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.055 ± 0.001 | - | 0.061 ± 0.000 | 0.033 ± 0.003 | 0.100 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.005 ± 0.002 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.004 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.000 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.012 ± 0.004 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.002 | 0.016 ± 0.001 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 6.646 ± 0.511 | - | 6.458 ± 0.599 | 3.184 ± 0.057 | 8.478 ± 0.235 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.475 ± 0.006 | - | 0.479 ± 0.008 | 0.221 ± 0.025 | 0.627 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | 0.026 ± 0.000 | 0.078 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.254 ± 0.014 | - | 0.383 ± 0.022 | 0.267 ± 0.009 | 0.358 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.545 ± 0.008 | - | 0.531 ± 0.013 | 0.861 ± 0.050 | 1.617 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.557 ± 0.029 | - | 1.751 ± 0.145 | 2.840 ± 0.004 | 3.823 ± 0.312 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.803 ± 0.010 | - | 0.915 ± 0.122 | 0.605 ± 0.046 | 1.666 ± 0.370 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.061 ± 0.001 | - | 0.065 ± 0.000 | 0.037 ± 0.002 | 0.100 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.001 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.001 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.005 ± 0.002 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.007 ± 0.001 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.018 ± 0.000 | - | 0.023 ± 0.000 | 0.018 ± 0.000 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.157 ± 0.012 | - | 2.191 ± 0.031 | 4.578 ± 0.301 | 12.996 ± 1.540 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.158 ± 0.004 | - | 0.159 ± 0.002 | 0.225 ± 0.028 | 0.437 ± 0.116 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | 0.018 ± 0.002 | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.035 ± 0.001 | - | 0.043 ± 0.000 | 0.027 ± 0.000 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.105 ± 0.003 | - | 0.105 ± 0.002 | 0.154 ± 0.003 | 0.115 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.208 ± 0.012 | - | 0.216 ± 0.008 | 0.198 ± 0.004 | 0.174 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.567 ± 0.022 | - | 0.568 ± 0.026 | 0.658 ± 0.057 | 0.536 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.120 ± 0.023 | - | 0.112 ± 0.010 | 0.115 ± 0.007 | 0.180 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.009 ± 0.001 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.056 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.010 ± 0.001 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.046 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.012 ± 0.004 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.001 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.885 ± 0.067 | - | 0.852 ± 0.066 | 0.990 ± 0.013 | 1.172 ± 0.125 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.046 ± 0.001 | - | 0.048 ± 0.003 | 0.059 ± 0.000 | 0.093 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.024 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.001 | 0.014 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.114 ± 0.004 | - | 0.178 ± 0.004 | 0.128 ± 0.005 | 0.106 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.224 ± 0.024 | - | 0.323 ± 0.014 | 0.168 ± 0.012 | 0.169 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.299 ± 0.008 | - | 0.241 ± 0.011 | 0.373 ± 0.039 | 0.702 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.190 ± 0.003 | - | 0.171 ± 0.007 | 0.126 ± 0.001 | 0.166 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.001 | - | 0.013 ± 0.000 | 0.022 ± 0.002 | 0.035 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.012 ± 0.001 | - | 0.018 ± 0.001 | 0.024 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.021 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.001 | 0.023 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.390 ± 0.032 | - | 0.437 ± 0.016 | 0.519 ± 0.082 | 0.858 ± 0.223 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.032 ± 0.000 | - | 0.043 ± 0.005 | 0.056 ± 0.006 | 0.124 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.005 ± 0.003 | - | 0.008 ± 0.000 | 0.019 ± 0.000 | 0.017 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.022 ± 0.000 | 0.033 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.231 ± 0.004 | - | 0.234 ± 0.005 | 0.172 ± 0.004 | 0.278 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.643 ± 0.033 | - | 0.639 ± 0.017 | 0.585 ± 0.035 | 0.643 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 1.861 ± 0.065 | - | 1.854 ± 0.069 | 1.335 ± 0.075 | 1.740 ± 0.111 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.372 ± 0.006 | - | 0.377 ± 0.018 | 0.315 ± 0.009 | 0.526 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | 0.014 ± 0.001 | 0.052 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | 0.015 ± 0.002 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.006 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.006 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.009 | 0.010 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 2.984 ± 0.160 | - | 3.422 ± 0.381 | 2.543 ± 0.092 | 4.050 ± 0.267 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.190 ± 0.016 | - | 0.191 ± 0.022 | 0.081 ± 0.005 | 0.165 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.016 ± 0.006 | - | 0.017 ± 0.000 | 0.016 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.266 ± 0.015 | - | 0.338 ± 0.008 | 0.233 ± 0.010 | 0.233 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.270 ± 0.015 | - | 0.272 ± 0.010 | 0.745 ± 0.007 | 0.630 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.731 ± 0.061 | - | 0.677 ± 0.024 | 1.820 ± 0.013 | 1.108 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.389 ± 0.049 | - | 0.457 ± 0.009 | 0.327 ± 0.016 | 1.154 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.026 ± 0.001 | - | 0.035 ± 0.000 | 0.024 ± 0.001 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.033 ± 0.000 | - | 0.041 ± 0.000 | 0.027 ± 0.002 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.007 ± 0.003 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.202 ± 0.064 | - | 1.282 ± 0.053 | 2.439 ± 0.132 | 10.056 ± 2.774 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.006 ± 0.002 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.095 ± 0.002 | - | 0.094 ± 0.002 | 0.124 ± 0.001 | 0.164 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.018 ± 0.000 | - | 0.024 ± 0.000 | 0.022 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.134 ± 0.006 | - | 0.112 ± 0.007 | 0.074 ± 0.002 | 0.240 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.211 ± 0.024 | - | 0.186 ± 0.004 | 0.098 ± 0.002 | 0.299 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.553 ± 0.004 | - | 0.531 ± 0.010 | 0.651 ± 0.050 | 0.710 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.070 ± 0.008 | - | 0.074 ± 0.006 | 0.091 ± 0.007 | 0.135 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.001 | - | 0.010 ± 0.000 | 0.021 ± 0.004 | 0.056 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.564 ± 0.025 | - | 0.623 ± 0.008 | 0.661 ± 0.061 | 0.975 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.035 ± 0.002 | - | 0.039 ± 0.001 | 0.056 ± 0.000 | 0.094 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.143 ± 0.002 | - | 0.183 ± 0.010 | 0.111 ± 0.002 | 0.235 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.135 ± 0.006 | - | 0.143 ± 0.028 | 0.166 ± 0.016 | 0.305 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.271 ± 0.007 | - | 0.275 ± 0.027 | 0.466 ± 0.009 | 0.875 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.120 ± 0.003 | - | 0.141 ± 0.016 | 0.105 ± 0.006 | 0.125 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.027 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.010 ± 0.000 | 0.018 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.021 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.022 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.245 ± 0.009 | - | 0.332 ± 0.021 | 0.387 ± 0.011 | 0.763 ± 0.092 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.021 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.027 ± 0.002 | - | 0.040 ± 0.002 | 0.054 ± 0.006 | 0.114 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.022 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.951 ± 0.008 | - | 1.014 ± 0.031 | 1.290 ± 0.044 | 1.645 ± 0.105 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.655 ± 0.063 | - | 3.593 ± 0.148 | 4.705 ± 0.301 | 4.326 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 11.243 ± 0.514 | - | 11.191 ± 0.056 | 13.940 ± 0.711 | 12.888 ± 0.340 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 3.418 ± 0.138 | - | 3.457 ± 0.351 | 2.614 ± 0.247 | 3.657 ± 0.366 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.191 ± 0.007 | - | 0.190 ± 0.007 | 0.155 ± 0.005 | 0.201 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.148 ± 0.007 | - | 0.151 ± 0.006 | 0.115 ± 0.006 | 0.206 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.002 | 0.023 ± 0.000 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.000 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.034 ± 0.010 | - | 0.035 ± 0.003 | 0.050 ± 0.001 | 0.051 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.026 ± 0.000 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.044 ± 0.000 | - | 0.045 ± 0.004 | 0.064 ± 0.000 | 0.062 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 27.408 ± 1.160 | - | 27.055 ± 1.764 | 19.225 ± 0.670 | 26.479 ± 1.714 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.003 | 0.018 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.324 ± 0.042 | - | 1.410 ± 0.115 | 1.277 ± 0.151 | 1.391 ± 0.214 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | 0.045 ± 0.001 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.086 ± 0.001 | - | 0.087 ± 0.002 | 0.108 ± 0.002 | 0.144 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.424 ± 0.011 | - | 0.431 ± 0.045 | 1.252 ± 0.058 | 1.549 ± 0.101 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.262 ± 0.064 | - | 1.269 ± 0.037 | 4.317 ± 0.026 | 2.582 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 3.798 ± 0.178 | - | 3.800 ± 0.370 | 15.356 ± 0.261 | 6.558 ± 0.500 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 3.432 ± 0.103 | - | 3.430 ± 0.059 | 3.073 ± 0.210 | 5.293 ± 13.665 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.193 ± 0.006 | - | 0.217 ± 0.009 | 0.155 ± 0.014 | 0.175 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.151 ± 0.009 | - | 0.175 ± 0.014 | 0.153 ± 0.005 | 0.172 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | 0.021 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.015 ± 0.002 | - | 0.017 ± 0.001 | 0.020 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.038 ± 0.004 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | 0.051 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.022 ± 0.001 | 0.024 ± 0.000 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.046 ± 0.000 | - | 0.055 ± 0.000 | 0.061 ± 0.003 | 0.067 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 12.058 ± 1.015 | - | 11.484 ± 0.263 | 22.117 ± 1.711 | 79.801 ± 55.659 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.023 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.554 ± 0.065 | - | 0.500 ± 0.008 | 1.189 ± 0.133 | 0.573 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.028 ± 0.000 | - | 0.037 ± 0.000 | 0.040 ± 0.000 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.089 ± 0.001 | - | 0.102 ± 0.000 | 0.118 ± 0.016 | 0.133 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.800 ± 0.007 | - | 0.788 ± 0.006 | 0.924 ± 0.048 | 1.012 ± 0.088 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.893 ± 0.058 | - | 2.927 ± 0.081 | 3.840 ± 0.260 | 3.495 ± 0.300 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 9.646 ± 0.895 | - | 10.532 ± 0.689 | 10.613 ± 0.046 | 10.804 ± 0.259 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.974 ± 0.038 | - | 1.994 ± 0.015 | 1.504 ± 0.040 | 1.884 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.001 | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.131 ± 0.003 | - | 0.130 ± 0.001 | 0.117 ± 0.008 | 0.162 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.092 ± 0.003 | - | 0.094 ± 0.002 | 0.076 ± 0.007 | 0.130 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.004 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.001 | 0.019 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.028 ± 0.000 | - | 0.031 ± 0.000 | 0.035 ± 0.001 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.015 ± 0.001 | - | 0.015 ± 0.000 | 0.021 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.037 ± 0.001 | - | 0.040 ± 0.000 | 0.044 ± 0.001 | 0.049 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 16.164 ± 0.649 | - | 15.697 ± 0.448 | 12.231 ± 0.849 | 14.259 ± 0.279 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.017 ± 0.006 | - | 0.926 ± 0.007 | 0.864 ± 0.078 | 0.891 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.026 ± 0.003 | 0.035 ± 0.001 | 0.039 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.073 ± 0.000 | - | 0.074 ± 0.002 | 0.092 ± 0.002 | 0.130 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.787 ± 0.009 | - | 0.847 ± 0.234 | 0.978 ± 0.027 | 0.991 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 1.170 ± 0.086 | - | 1.081 ± 0.009 | 3.608 ± 0.052 | 1.858 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.192 ± 0.088 | - | 3.196 ± 0.096 | 11.689 ± 0.134 | 5.605 ± 0.292 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.990 ± 0.014 | - | 2.265 ± 0.068 | 1.645 ± 0.030 | 3.204 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.120 ± 0.003 | - | 0.136 ± 0.003 | 0.102 ± 0.006 | 0.145 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.011 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.092 ± 0.007 | - | 0.107 ± 0.003 | 0.091 ± 0.004 | 0.131 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.011 ± 0.001 | - | 0.016 ± 0.000 | 0.019 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.029 ± 0.000 | - | 0.035 ± 0.000 | 0.037 ± 0.000 | 0.040 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.037 ± 0.000 | - | 0.047 ± 0.000 | 0.047 ± 0.001 | 0.049 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 7.086 ± 0.741 | - | 6.365 ± 0.088 | 12.945 ± 0.036 | 24.985 ± 7.569 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.326 ± 0.006 | - | 0.330 ± 0.005 | 0.761 ± 0.002 | 0.495 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.025 ± 0.000 | - | 0.032 ± 0.000 | 0.038 ± 0.000 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.078 ± 0.001 | - | 0.093 ± 0.006 | 0.083 ± 0.003 | 0.107 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.498 ± 0.019 | - | unsupported | 0.272 ± 0.008 | 0.643 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.960 ± 0.095 | - | unsupported | 1.527 ± 0.041 | 2.186 ± 0.158 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 5.576 ± 0.187 | - | unsupported | 3.803 ± 0.004 | 5.093 ± 0.091 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.210 ± 0.012 | - | unsupported | 0.805 ± 0.002 | 0.935 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.059 ± 0.002 | - | unsupported | 0.040 ± 0.001 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.052 ± 0.002 | - | unsupported | 0.034 ± 0.013 | 0.046 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | 0.021 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 10.611 ± 0.628 | - | unsupported | 6.524 ± 0.593 | 8.108 ± 1.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.455 ± 0.009 | - | unsupported | 0.273 ± 0.009 | 0.418 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.044 ± 0.000 | - | unsupported | 0.035 ± 0.000 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.546 ± 0.061 | - | unsupported | 0.408 ± 0.014 | 0.577 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.784 ± 1.845 | - | unsupported | 1.478 ± 0.054 | 1.210 ± 0.213 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.955 ± 0.421 | - | unsupported | 5.801 ± 0.908 | 2.899 ± 0.474 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.230 ± 0.093 | - | unsupported | 0.917 ± 0.034 | 1.629 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.077 ± 0.004 | - | unsupported | 0.048 ± 0.004 | 0.056 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.063 ± 0.001 | - | unsupported | 0.039 ± 0.001 | 0.070 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | unsupported | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | unsupported | 0.017 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | unsupported | 0.021 ± 0.004 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 3.145 ± 0.048 | - | unsupported | 7.135 ± 0.232 | 13.993 ± 4.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.173 ± 0.020 | - | unsupported | 0.329 ± 0.015 | 0.241 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.051 ± 0.001 | - | unsupported | 0.035 ± 0.000 | 0.052 ± 0.009 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.110 ± 0.088 | - | unsupported | 1.341 ± 0.035 | 3.292 ± 0.086 | 2.312 ± 0.170 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.081 ± 0.002 | - | unsupported | 0.043 ± 0.004 | 0.095 ± 0.001 | 0.108 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.140 ± 0.004 | - | unsupported | 0.057 ± 0.006 | 0.160 ± 0.012 | 0.176 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.328 ± 0.007 | - | unsupported | 0.422 ± 0.080 | 0.402 ± 0.022 | 0.411 ± 0.205 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.570 ± 0.016 | - | unsupported | 0.497 ± 0.041 | 1.223 ± 0.143 | 2.342 ± 0.104 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.118 ± 0.003 | - | unsupported | 0.047 ± 0.002 | 0.086 ± 0.010 | 0.086 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.189 ± 0.021 | - | unsupported | 0.066 ± 0.002 | 0.140 ± 0.030 | 0.148 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.156 ± 0.002 | - | unsupported | 0.151 ± 0.008 | 0.640 ± 0.053 | 0.627 ± 0.102 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.452 ± 0.011 | - | unsupported | 0.468 ± 0.018 | 0.859 ± 0.007 | 0.284 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.040 ± 0.001 | - | unsupported | 0.029 ± 0.001 | 0.168 ± 0.005 | 0.047 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.051 ± 0.000 | - | unsupported | 0.037 ± 0.001 | 0.207 ± 0.008 | 0.070 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.160 ± 0.002 | - | unsupported | 0.232 ± 0.008 | 0.343 ± 0.012 | 0.125 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.252 ± 0.011 | - | unsupported | 0.563 ± 0.044 | 1.126 ± 0.080 | 0.309 ± 0.013 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.054 ± 0.001 | - | unsupported | 0.052 ± 0.001 | 0.150 ± 0.012 | 0.052 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.069 ± 0.001 | - | unsupported | 0.063 ± 0.001 | 0.185 ± 0.011 | 0.077 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.120 ± 0.007 | - | unsupported | 0.270 ± 0.008 | 0.308 ± 0.008 | 0.135 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.243 ± 0.004 | - | 0.227 ± 0.013 | 0.242 ± 0.011 | 0.397 ± 0.015 | 0.169 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.028 ± 0.000 | - | 0.031 ± 0.000 | 0.061 ± 0.001 | 0.073 ± 0.008 | 0.040 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.035 ± 0.000 | - | 0.037 ± 0.001 | 0.068 ± 0.001 | 0.087 ± 0.003 | 0.057 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.098 ± 0.004 | - | 0.094 ± 0.004 | 0.126 ± 0.004 | 0.139 ± 0.029 | 0.092 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.100 ± 0.002 | - | 0.103 ± 0.005 | 0.304 ± 0.017 | 0.562 ± 0.114 | 0.193 ± 0.015 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.040 ± 0.002 | - | 0.047 ± 0.000 | 0.082 ± 0.009 | 0.072 ± 0.001 | 0.044 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.040 ± 0.000 | - | 0.052 ± 0.001 | 0.102 ± 0.002 | 0.083 ± 0.003 | 0.063 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.052 ± 0.001 | - | 0.056 ± 0.005 | 0.157 ± 0.004 | 0.157 ± 0.007 | 0.100 ± 0.002 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 20.216 ± 1.313 | - | 21.767 ± 1.233 | 34.650 ± 2.253 | 44.340 ± 2.432 | 32.882 ± 24.343 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 16.349 ± 0.880 | - | 17.135 ± 1.557 | 16.581 ± 1.280 | 40.625 ± 1.363 | 34.442 ± 7.908 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 14.864 ± 1.013 | - | 14.096 ± 1.277 | 12.209 ± 1.072 | 16.396 ± 1.795 | 14.958 ± 1.992 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 11.526 ± 1.134 | - | 8.874 ± 0.240 | 5.899 ± 0.694 | 11.994 ± 1.537 | 9.569 ± 3.147 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 7.181 ± 0.415 | - | 6.977 ± 0.081 | 6.252 ± 0.900 | 6.076 ± 0.176 | 6.108 ± 0.347 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 9.401 ± 0.335 | - | 9.942 ± 0.521 | 7.882 ± 0.761 | 10.022 ± 0.416 | 11.308 ± 0.620 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 9.847 ± 0.241 | - | 9.289 ± 0.946 | 6.406 ± 0.027 | 8.094 ± 0.749 | 8.042 ± 1.192 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 12.388 ± 0.576 | - | 12.159 ± 0.611 | 8.458 ± 0.428 | 13.084 ± 1.351 | 12.091 ± 0.379 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 16.046 ± 0.865 | - | 14.774 ± 0.370 | 11.259 ± 0.882 | 23.334 ± 1.358 | 9.981 ± 0.377 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 15.158 ± 0.724 | - | 15.885 ± 1.108 | 11.016 ± 0.649 | 21.652 ± 1.947 | 10.857 ± 0.142 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.315 ± 0.012 | 0.327 ± 0.014 | unsupported | 0.251 ± 0.012 | 0.635 ± 0.027 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 4.517 ± 0.372 | 4.715 ± 0.881 | unsupported | 4.387 ± 0.152 | 6.476 ± 0.358 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.390 ± 0.031 | 0.411 ± 0.025 | unsupported | 0.194 ± 0.010 | 1.642 ± 1.795 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 4.541 ± 0.281 | 4.507 ± 0.650 | unsupported | 2.914 ± 0.204 | 9.503 ± 0.396 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 20.235 ± 1.711 | - | 20.276 ± 0.436 | 16.366 ± 0.966 | 34.589 ± 1.622 | 21.077 ± 2.766 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 12.313 ± 0.579 | - | 11.864 ± 0.199 | 9.775 ± 0.142 | 19.545 ± 0.611 | 14.424 ± 1.011 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 10.898 ± 0.313 | 10.458 ± 0.621 | 4.534 ± 0.136 | 37.223 ± 0.634 | 4.752 ± 0.090 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 8.499 ± 0.173 | 7.367 ± 0.470 | 3.160 ± 0.293 | 44.990 ± 11.333 | 5.383 ± 0.263 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 14.909 ± 1.225 | - | 15.176 ± 0.897 | 18.279 ± 0.542 | 24.359 ± 0.495 | 25.904 ± 22.831 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 11.481 ± 1.768 | - | 11.717 ± 0.420 | 10.486 ± 0.760 | 18.988 ± 1.333 | 22.812 ± 7.469 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 1.057 ± 0.004 | - | 1.201 ± 0.043 | 1.134 ± 0.042 | 5.398 ± 0.257 | 1.514 ± 0.013 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.516 ± 0.014 | - | 0.573 ± 0.015 | 1.048 ± 0.159 | 12.916 ± 1.283 | 1.730 ± 0.136 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 11.576 ± 1.037 | - | 11.267 ± 0.425 | 17.318 ± 0.521 | 12.553 ± 0.809 | 14.136 ± 0.483 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 11.723 ± 1.265 | - | 11.494 ± 0.324 | 45.838 ± 1.348 | 17.441 ± 2.390 | 19.716 ± 2.148 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 10.729 ± 0.492 | - | 10.912 ± 0.585 | 17.258 ± 0.320 | 12.370 ± 1.406 | 13.803 ± 0.458 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 11.646 ± 0.185 | - | 11.677 ± 0.592 | 46.967 ± 1.700 | 18.179 ± 1.250 | 17.993 ± 1.937 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.034 ± 0.116 | 1.074 ± 0.062 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 19.028 ± 1.536 | 19.885 ± 0.428 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.186 ± 0.032 | 1.220 ± 0.065 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 14.165 ± 0.607 | 13.877 ± 0.448 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.970 ± 0.069 | 0.979 ± 0.027 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 19.363 ± 1.313 | 18.723 ± 0.852 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.131 ± 0.053 | 1.126 ± 0.068 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 13.152 ± 0.506 | 12.831 ± 0.842 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 14.931 ± 0.460 | - | 13.841 ± 1.015 | 12.020 ± 0.378 | 16.753 ± 1.710 | 14.740 ± 1.606 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 11.399 ± 0.896 | - | 9.105 ± 0.931 | 6.260 ± 0.575 | 10.761 ± 0.752 | 10.129 ± 4.067 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 34.834 ± 1.415 | 35.113 ± 3.100 | 75.564 ± 3.654 | 41.956 ± 2.770 | 43.453 ± 0.663 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 26.202 ± 3.270 | 24.876 ± 0.883 | 174.897 ± 13.257 | 46.282 ± 3.228 | 52.112 ± 10.037 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 18.872 ± 1.069 | - | 19.955 ± 1.341 | 14.426 ± 0.221 | 135.322 ± 7.721 | 17.987 ± 0.522 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 12.046 ± 0.783 | - | 12.033 ± 0.568 | 8.296 ± 7.731 | 152.081 ± 5.719 | 13.058 ± 0.127 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.074 ± 0.002 | 0.071 ± 0.003 | unsupported | 0.074 ± 0.025 | 0.090 ± 0.036 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 1.112 ± 0.042 | 1.196 ± 0.108 | unsupported | 0.563 ± 0.071 | 0.887 ± 0.075 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.040 ± 0.003 | 0.044 ± 0.005 | unsupported | 0.054 ± 0.005 | 0.120 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.526 ± 0.014 | 0.534 ± 0.009 | unsupported | 0.588 ± 0.049 | 0.644 ± 0.302 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.034 ± 0.003 | 0.035 ± 0.001 | unsupported | 0.079 ± 0.024 | 0.202 ± 0.009 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.592 ± 0.022 | 0.544 ± 0.091 | unsupported | 0.972 ± 0.057 | 2.237 ± 0.083 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.023 ± 0.001 | 0.025 ± 0.003 | unsupported | 0.069 ± 0.029 | 0.144 ± 0.014 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.301 ± 0.022 | 0.300 ± 0.017 | unsupported | 0.521 ± 0.036 | 0.971 ± 0.059 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.119 ± 0.012 | 0.116 ± 0.007 | unsupported | 0.161 ± 0.002 | 0.159 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.899 ± 0.036 | 1.769 ± 0.073 | unsupported | 2.537 ± 0.095 | 1.617 ± 0.086 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.054 ± 0.003 | 0.055 ± 0.004 | unsupported | 0.084 ± 0.002 | 0.128 ± 0.011 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.817 ± 0.060 | 0.813 ± 0.069 | unsupported | 1.183 ± 0.085 | 1.034 ± 0.142 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.047 ± 0.002 | 0.056 ± 0.004 | unsupported | 0.119 ± 0.010 | 0.148 ± 0.026 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.916 ± 0.216 | 0.924 ± 0.141 | unsupported | 0.811 ± 0.029 | 2.423 ± 0.246 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.091 ± 0.004 | 0.107 ± 0.008 | unsupported | 0.060 ± 0.003 | 0.159 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.575 ± 0.076 | 0.639 ± 0.140 | unsupported | 0.733 ± 0.012 | 1.482 ± 0.084 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.064 ± 0.004 | 0.078 ± 0.007 | unsupported | 0.081 ± 0.008 | 0.230 ± 0.017 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.217 ± 0.170 | 1.346 ± 0.078 | unsupported | 0.744 ± 0.007 | 3.567 ± 0.183 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.115 ± 0.005 | 0.123 ± 0.004 | unsupported | 0.050 ± 0.002 | 0.239 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.738 ± 0.048 | 0.814 ± 0.066 | unsupported | 0.342 ± 0.001 | 2.194 ± 0.156 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.085 ± 0.004 | 0.095 ± 0.005 | unsupported | unsupported | 0.241 ± 0.019 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.600 ± 0.169 | 1.682 ± 0.233 | unsupported | unsupported | 4.487 ± 0.611 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.135 ± 0.011 | 0.152 ± 0.006 | unsupported | unsupported | 0.269 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.985 ± 0.124 | 1.048 ± 0.298 | unsupported | unsupported | 2.856 ± 0.321 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.009 ± 0.000 | 0.012 ± 0.001 | unsupported | 0.011 ± 0.002 | 0.044 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.144 ± 0.009 | 0.164 ± 0.013 | unsupported | 0.151 ± 0.010 | 0.259 ± 0.007 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.014 ± 0.001 | 0.018 ± 0.000 | unsupported | 0.012 ± 0.001 | 0.036 ± 0.011 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.078 ± 0.006 | 0.083 ± 0.003 | unsupported | 0.052 ± 0.005 | 0.218 ± 0.018 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.027 ± 0.002 | 0.035 ± 0.004 | unsupported | 0.064 ± 0.001 | 0.127 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.454 ± 0.204 | 0.459 ± 0.221 | unsupported | 0.806 ± 0.055 | 2.127 ± 0.223 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.049 ± 0.003 | 0.057 ± 0.006 | unsupported | 0.090 ± 0.003 | 0.130 ± 0.025 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.288 ± 0.066 | 0.314 ± 0.075 | unsupported | 0.765 ± 0.152 | 1.439 ± 0.057 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.025 ± 0.001 | 0.026 ± 0.001 | unsupported | 0.067 ± 0.003 | 0.165 ± 0.005 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.492 ± 0.046 | 0.414 ± 0.068 | unsupported | 1.077 ± 0.036 | 1.590 ± 0.184 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.020 ± 0.001 | unsupported | 0.065 ± 0.003 | 0.119 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.240 ± 0.001 | 0.219 ± 0.020 | unsupported | 0.547 ± 0.058 | 0.959 ± 0.043 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.029 ± 0.000 | 0.028 ± 0.001 | unsupported | 0.060 ± 0.003 | 0.159 ± 0.008 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.472 ± 0.037 | 0.444 ± 0.019 | unsupported | 1.074 ± 0.015 | 1.602 ± 0.129 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.019 ± 0.002 | 0.020 ± 0.001 | unsupported | 0.069 ± 0.005 | 0.128 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.232 ± 0.001 | 0.246 ± 0.034 | unsupported | 0.564 ± 0.029 | 0.942 ± 0.031 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.067 ± 0.002 | 0.088 ± 0.011 | unsupported | 0.085 ± 0.005 | 0.252 ± 0.024 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.220 ± 0.051 | 1.254 ± 0.079 | unsupported | 0.791 ± 0.035 | 3.472 ± 0.368 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.109 ± 0.003 | 0.118 ± 0.002 | unsupported | 0.052 ± 0.002 | 0.234 ± 0.007 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.802 ± 0.236 | 0.769 ± 0.025 | unsupported | 0.369 ± 0.040 | 2.132 ± 0.267 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.080 ± 0.004 | 0.081 ± 0.006 | unsupported | 0.134 ± 0.003 | 0.261 ± 0.005 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.356 ± 0.041 | 1.305 ± 0.039 | unsupported | 2.228 ± 0.066 | 3.302 ± 0.177 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.047 ± 0.004 | 0.048 ± 0.006 | unsupported | 0.120 ± 0.003 | 0.185 ± 0.019 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.667 ± 0.020 | 0.661 ± 0.009 | unsupported | 0.989 ± 0.093 | 1.794 ± 0.026 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.676 ± 0.013 | 1.177 ± 0.035 | unsupported | 0.324 ± 0.026 | 0.159 ± 0.021 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 11.201 ± 0.324 | 18.415 ± 0.954 | unsupported | 5.275 ± 0.587 | 1.594 ± 0.047 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.503 ± 0.047 | 1.107 ± 0.072 | unsupported | 0.329 ± 0.013 | 0.124 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 6.207 ± 0.148 | 14.665 ± 0.755 | unsupported | 4.643 ± 1.929 | 0.948 ± 0.041 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 77.028 ± 0.759 | - | unsupported | 72.419 ± 0.839 | - | 74.465 ± 0.838 | 77.732 ± 0.804 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 34.594 ± 0.641 | - | unsupported | 34.562 ± 0.774 | - | 76.533 ± 1.310 | 37.369 ± 0.562 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 59.582 ± 0.796 | - | unsupported | 52.013 ± 0.290 | - | 53.375 ± 1.018 | 56.944 ± 0.916 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 25.000 ± 0.962 | - | unsupported | 22.579 ± 0.700 | - | 53.170 ± 0.670 | 25.171 ± 1.474 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 23.021 ± 2.637 | - | unsupported | 56.094 ± 10.741 | - | 19.516 ± 1.140 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 24.534 ± 1.241 | - | unsupported | 25.531 ± 4.755 | - | 21.487 ± 2.955 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 75.810 ± 0.696 | - | unsupported | 72.072 ± 0.834 | - | 73.026 ± 1.309 | 77.486 ± 1.333 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 33.455 ± 0.623 | - | unsupported | 32.369 ± 0.606 | - | 72.469 ± 0.951 | 36.477 ± 1.731 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 22.321 ± 0.485 | - | unsupported | 22.328 ± 2.053 | - | 22.721 ± 0.469 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 13.612 ± 0.583 | - | unsupported | 10.889 ± 0.499 | - | 11.651 ± 0.762 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 22.498 ± 0.926 | - | unsupported | 21.215 ± 0.783 | - | 22.562 ± 0.415 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 14.365 ± 1.427 | - | unsupported | 11.431 ± 1.002 | - | 11.811 ± 0.946 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 75.457 ± 0.337 | - | unsupported | 71.689 ± 0.500 | - | 73.283 ± 0.501 | 76.740 ± 0.722 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 32.431 ± 0.176 | - | unsupported | 31.977 ± 0.244 | - | 72.353 ± 0.563 | 35.317 ± 1.302 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 54.558 ± 0.424 | - | unsupported | 52.390 ± 0.512 | - | 52.520 ± 1.681 | 53.156 ± 0.627 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 22.722 ± 0.906 | - | unsupported | 22.341 ± 5.239 | - | 52.083 ± 1.683 | 23.878 ± 0.953 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.335 ± 0.024 | unsupported | unsupported | 0.385 ± 0.012 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 5.536 ± 0.143 | unsupported | unsupported | 6.542 ± 0.076 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.499 ± 0.013 | unsupported | unsupported | 0.378 ± 0.027 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 4.815 ± 0.220 | unsupported | unsupported | 3.482 ± 0.215 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 76.078 ± 0.705 | - | unsupported | 70.713 ± 0.458 | - | 73.059 ± 1.046 | 76.298 ± 0.840 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 33.186 ± 0.901 | - | unsupported | 33.269 ± 2.793 | - | 74.089 ± 0.708 | 35.646 ± 0.826 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 107.162 ± 1.429 | - | 0.001 ± 0.000 | 100.222 ± 1.501 | 106.104 ± 4.016 | 114.278 ± 2.716 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 42.923 ± 0.893 | - | 0.001 ± 0.000 | 34.148 ± 0.743 | 56.402 ± 1.508 | 118.983 ± 5.693 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 67.505 ± 2.127 | - | 70.123 ± 1.688 | 72.462 ± 1.362 | 75.215 ± 1.170 | 75.761 ± 4.004 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 27.659 ± 0.985 | - | 27.373 ± 0.930 | 27.224 ± 0.621 | 40.050 ± 0.434 | 80.322 ± 2.770 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 211.429 ± 2.771 | - | 212.435 ± 3.259 | 210.317 ± 0.900 | 214.186 ± 3.035 | 225.648 ± 2.238 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 72.332 ± 1.886 | - | 72.704 ± 0.956 | 69.702 ± 1.858 | 111.242 ± 4.330 | 230.801 ± 2.240 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 54.605 ± 1.129 | - | 55.014 ± 1.379 | 80.198 ± 1.192 | 66.229 ± 2.817 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.603 ± 1.283 | - | 20.310 ± 0.865 | 29.151 ± 0.658 | 37.140 ± 0.984 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 204.169 ± 1.893 | - | 0.001 ± 0.000 | 123.006 ± 2.778 | 133.017 ± 0.815 | 209.934 ± 1.742 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 44.557 ± 2.121 | - | 0.002 ± 0.000 | 42.467 ± 1.015 | 51.023 ± 7.910 | 217.161 ± 3.703 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 99.962 ± 7.646 | - | 0.001 ± 0.000 | 74.884 ± 0.247 | 84.356 ± 1.751 | 228.988 ± 17.192 | 90.942 ± 4.790 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 36.942 ± 2.635 | - | 0.001 ± 0.000 | 74.674 ± 2.178 | 42.663 ± 3.745 | 235.956 ± 6.760 | 37.724 ± 1.460 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 55.946 ± 4.841 | - | 53.032 ± 2.015 | 63.984 ± 1.086 | 63.388 ± 1.186 | 71.228 ± 6.935 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 21.451 ± 0.455 | - | 20.891 ± 1.078 | 22.232 ± 1.196 | 31.466 ± 1.468 | 74.503 ± 3.310 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 56.875 ± 1.692 | - | 55.678 ± 2.851 | 57.456 ± 1.323 | 61.352 ± 0.887 | 74.663 ± 14.133 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 21.170 ± 0.739 | - | 21.178 ± 0.346 | 21.227 ± 0.430 | 31.810 ± 2.025 | 75.356 ± 4.572 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.001 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 7.510881 | 469430.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.743899 | 171493.69 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.065888 | 191618.00 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.701401 | 356337.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.866025 | 179126.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 3.398288 | 212393.00 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 17.072404 | 1067025.25 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 17.180704 | 1073794.00 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 8.461820 | 528863.75 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 9.176031 | 573501.94 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 10.152914 | 634557.12 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 4.022856 | 251428.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.038429 | 314901.81 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.231001 | 326937.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 103.612168 | 6475760.50 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 70.188135 | 4386758.44 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 72.275449 | 4517215.56 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 75.436017 | 4714751.06 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 26.266920 | 1641682.50 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 3.099967 | 193747.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 6.243562 | 390222.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 6.570970 | 410685.62 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 152.051240 | 9503202.50 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 46.625863 | 2914116.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 72.659698 | 4541231.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 72.107282 | 4506705.12 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 16.539157 | 1033697.31 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 17.186140 | 1074133.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 304.443054 | 19027690.88 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 318.161282 | 19885080.12 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 18.978678 | 1186167.38 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 19.524402 | 1220275.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 226.636285 | 14164767.81 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 222.025303 | 13876581.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.512672 | 969542.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.659173 | 978698.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 309.806764 | 19362922.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 299.560092 | 18722505.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 18.093657 | 1130853.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 18.011959 | 1125747.44 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 210.438531 | 13152408.19 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 205.288901 | 12830556.31 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.763853 | 90060.20 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.704745 | 73511.64 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.731907 | 73936.05 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.559267 | 71238.55 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 7.093801 | 886725.12 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.504640 | 563080.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.893914 | 1111739.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.568370 | 1196046.25 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.650234 | 119534.91 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.441173 | 53768.33 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.551577 | 39868.39 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.840748 | 44386.69 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.150134 | 643766.75 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.700694 | 587586.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.205297 | 525662.12 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.272686 | 534085.75 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.907583 | 201680.98 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.040014 | 78750.22 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.194587 | 34290.42 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.237730 | 34964.53 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.892666 | 2236583.25 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.777407 | 972175.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.737133 | 592141.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.349878 | 543734.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.201870 | 143779.22 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.389304 | 68582.88 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.476234 | 23066.16 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.575432 | 24616.12 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.770434 | 971304.25 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.167282 | 520910.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.411288 | 301411.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.401765 | 300220.62 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.157137 | 158705.27 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.316293 | 161192.08 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.629714 | 119214.28 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.434238 | 116159.97 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.934925 | 1616865.62 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.298196 | 2537274.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.192891 | 1899111.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 14.149335 | 1768666.88 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.205485 | 128210.70 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.361777 | 83777.77 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.466172 | 54158.94 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.535215 | 55237.73 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.275386 | 1034423.25 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.466816 | 1183352.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.535871 | 816983.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.506771 | 813346.38 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.478442 | 148100.66 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.619050 | 119047.66 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.980789 | 46574.83 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.601745 | 56277.27 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.386654 | 2423331.75 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.485212 | 810651.50 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.331019 | 916377.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.395740 | 924467.50 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.172132 | 158939.56 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.828949 | 59827.33 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.848153 | 91377.39 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.858217 | 107159.64 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.856809 | 1482101.12 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.865714 | 733214.25 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.597617 | 574702.12 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.112705 | 639088.12 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.700978 | 229702.78 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.197786 | 81215.41 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.123027 | 64422.30 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.972491 | 77695.17 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 28.537040 | 3567130.00 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.955255 | 744406.88 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.739938 | 1217492.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.771429 | 1346428.62 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.313245 | 239269.45 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.214038 | 50219.34 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.367776 | 115121.50 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.876199 | 123065.61 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.555188 | 2194398.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.734891 | 341861.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.907366 | 738420.75 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.511524 | 813940.50 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.453177 | 241455.89 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.417036 | 84641.19 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.049590 | 94524.84 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 35.895095 | 4486886.88 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 12.797359 | 1599669.88 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.457814 | 1682226.75 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.226918 | 269170.59 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.639673 | 134994.89 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.701860 | 151591.56 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 22.848982 | 2856122.75 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.883648 | 985456.00 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.380551 | 1047568.88 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.838871 | 44357.36 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.708461 | 11069.70 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.556692 | 8698.31 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.776390 | 12131.09 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.072737 | 259092.12 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.210304 | 151288.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.149567 | 143695.88 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.314355 | 164294.38 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.313543 | 36149.11 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.779191 | 12174.86 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.881642 | 13775.66 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.134615 | 17728.36 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.741237 | 217654.62 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.413777 | 51722.12 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.626071 | 78258.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.662408 | 82801.00 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.147719 | 127308.11 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.092087 | 63938.86 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.703228 | 26612.94 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.217973 | 34655.83 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.013701 | 2126712.62 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.444607 | 805575.88 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.629755 | 453719.38 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.671526 | 458940.75 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.341205 | 130331.33 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.784575 | 90383.98 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.160492 | 49382.69 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.647256 | 56988.38 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.511267 | 1438908.38 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.116959 | 764619.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.307271 | 288408.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.510007 | 313750.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.545552 | 164774.25 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.275346 | 66802.28 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.625230 | 25394.22 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.691977 | 26437.14 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.719435 | 1589929.38 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.618393 | 1077299.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.939617 | 492452.12 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.313412 | 414176.50 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.587825 | 118559.77 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.169214 | 65143.97 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.285573 | 20087.08 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.281546 | 20024.16 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.673642 | 959205.25 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.374134 | 546766.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.923112 | 240389.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.753680 | 219210.00 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.160498 | 158757.78 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.867518 | 60429.97 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.866250 | 29160.16 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.809441 | 28272.52 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.817022 | 1602127.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.595781 | 1074472.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.777912 | 472239.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.550078 | 443759.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.172753 | 127699.27 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.397403 | 68709.42 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.217353 | 19021.14 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.298016 | 20281.50 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.536774 | 942096.75 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.515585 | 564448.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.857621 | 232202.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.970860 | 246357.50 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.127283 | 251988.80 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.420808 | 84700.12 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.279254 | 66863.34 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.629170 | 87955.78 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.772757 | 3471594.62 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.326743 | 790842.88 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.762057 | 1220257.12 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.029532 | 1253691.50 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.975018 | 233984.66 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.347991 | 52312.36 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.982695 | 109104.61 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.531969 | 117687.02 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 17.057043 | 2132130.38 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.950329 | 368791.12 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.417739 | 802217.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.149909 | 768738.62 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.703166 | 260986.97 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 8.574556 | 133977.44 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.122742 | 80042.84 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.166524 | 80726.94 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.414115 | 3301764.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.820943 | 2227617.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.849130 | 1356141.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.439940 | 1304992.50 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.849866 | 185154.16 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.691898 | 120185.91 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.997402 | 46834.41 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.055223 | 47737.86 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.348026 | 1793503.25 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.910081 | 988760.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.337202 | 667150.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.290822 | 661352.75 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.150743 | 158605.36 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 20.743922 | 324123.78 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 43.265525 | 676023.83 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 75.353835 | 1177403.67 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.748079 | 1593509.88 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 42.197629 | 5274703.62 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 89.604743 | 11200592.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 147.319910 | 18414988.75 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.957967 | 124343.23 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 21.067445 | 329178.83 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 32.202870 | 503169.84 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 70.857353 | 1107146.14 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.580303 | 947537.88 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 37.143137 | 4642892.12 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 49.656040 | 6207005.00 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 117.319905 | 14664988.12 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 6.166934 | 385433.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 5.366240 | 335390.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 104.667432 | 6541714.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 88.568552 | 5535534.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 6.042144 | 377634.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.990525 | 499407.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 55.713590 | 3482099.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 77.047063 | 4815441.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.015561 | 972.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.001905 | 119.06 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016344 | 1021.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001972 | 123.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000192 | 12.00 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017007 | 1062.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.009642 | 602.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000600 | 37.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016755 | 1047.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.009248 | 578.00 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000424 | 26.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.015951 | 996.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006369 | 398.06 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.001066 | 66.62 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.015451 | 965.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006247 | 390.44 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000454 | 28.38 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015379 | 961.19 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.005302 | 331.38 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000482 | 30.12 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.015655 | 978.44 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.004959 | 309.94 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`julia-base`, 52.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`julia-base`, 52.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 66.728 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`julia-base`, 66.728 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`julia-base`, 36.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`julia-base`, 36.217 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 16.020 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 16.020 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 10.945 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 13.5x faster than the slowest successful cell (`pytorch-cpu`, 10.945 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 10.945 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 15.745 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 13.0x faster than the slowest successful cell (`pytorch-cpu`, 11.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 11.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 11.550 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`julia-base`, 56.948 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`julia-base`, 56.948 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5927.9x faster than the slowest successful cell (`julia-base`, 7.671 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4170.6x faster than the slowest successful cell (`julia-base`, 6.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 13.9x faster than the slowest successful cell (`jax-cpu`, 0.039 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`jax-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 16.6x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 14.2x faster than the slowest successful cell (`jax-cpu`, 44.990 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `pytorch-cpu` is 12.3x faster than the slowest successful cell (`jax-cpu`, 12.916 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 25.1x faster than the slowest successful cell (`jax-cpu`, 12.916 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 22.5x faster than the slowest successful cell (`jax-cpu`, 12.916 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `julia-base` is 11.6x faster than the slowest successful cell (`jax-cpu`, 152.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 18.3x faster than the slowest successful cell (`jax-cpu`, 152.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`jax-cpu`, 152.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 152.081 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 11.6x faster than the slowest successful cell (`tenferro-eager`, 18.415 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 15.5x faster than the slowest successful cell (`tenferro-eager`, 14.665 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 96764.2x faster than the slowest successful cell (`julia-base`, 114.278 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 83146.4x faster than the slowest successful cell (`julia-base`, 118.983 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 177609.2x faster than the slowest successful cell (`julia-base`, 209.934 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 144006.1x faster than the slowest successful cell (`julia-base`, 217.161 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 182897.7x faster than the slowest successful cell (`julia-base`, 228.988 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 173497.0x faster than the slowest successful cell (`julia-base`, 235.956 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 88.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 27.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 38.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 14.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 34.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 32.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12959.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 129.6x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10493.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 26.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 227295.1 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2273.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 187585.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 469.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 227102.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2271.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 178007.6 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 445.0x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 107202.7 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1072.0x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 98689.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 246.7x faster than the bound.
