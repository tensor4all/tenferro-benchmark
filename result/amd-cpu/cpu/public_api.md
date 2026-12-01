# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261201_185136/run.yaml`
- Timestamp: `2026-12-01T18:51:36.356768+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261201_185136`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

## CPU Information

- Model: `Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz`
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

- CSV: `data/results/amd-cpu/cpu/public_api/20261201_185136/cpu_public_api_t1_20261201_185136.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261201_185136/cpu_public_api_t4_20261201_185136.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 3.210 ± 0.121 | - | 3.238 ± 0.472 | 3.637 ± 1.206 | 4.615 ± 0.093 | 5.068 ± 1.025 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.777 ± 0.206 | - | 2.803 ± 0.520 | 1.680 ± 0.038 | 4.156 ± 1.068 | 3.762 ± 0.361 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 101.536 ± 2.245 | - | 103.258 ± 5.030 | 98.730 ± 2.046 | 104.397 ± 0.836 | 107.312 ± 1.135 | 117.820 ± 1.312 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 38.712 ± 0.609 | - | 38.765 ± 0.426 | 37.703 ± 0.851 | 56.060 ± 0.476 | 106.732 ± 0.866 | 51.188 ± 0.944 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 91.394 ± 2.024 | - | 91.214 ± 0.928 | 77.086 ± 0.976 | 78.850 ± 1.393 | 102.377 ± 0.680 | 103.207 ± 0.367 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 44.659 ± 2.473 | - | 44.428 ± 0.724 | 29.907 ± 0.201 | 41.008 ± 0.356 | 106.044 ± 1.890 | 54.867 ± 0.621 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 30.197 ± 0.808 | - | 29.642 ± 0.752 | 25.140 ± 0.769 | 83.559 ± 0.725 | 35.396 ± 0.648 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 14.641 ± 0.291 | - | 14.755 ± 0.225 | 13.727 ± 0.416 | 41.666 ± 0.540 | 17.839 ± 0.489 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 29.229 ± 0.915 | - | unsupported | 26.564 ± 0.187 | 89.152 ± 0.529 | 37.740 ± 4.073 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 14.902 ± 0.188 | - | unsupported | 14.266 ± 0.312 | 42.255 ± 1.360 | 21.039 ± 4.809 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 7.929 ± 1.340 | - | 7.919 ± 0.167 | 11.897 ± 0.359 | 16.316 ± 0.561 | 15.483 ± 0.212 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 11.640 ± 0.208 | - | 11.598 ± 0.319 | 13.164 ± 0.397 | 24.017 ± 0.572 | 24.138 ± 0.713 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 64.048 ± 0.243 | - | 71.725 ± 0.244 | 94.085 ± 0.335 | 84.068 ± 0.667 | 73.071 ± 11.538 | 72.250 ± 2.312 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 35.792 ± 0.284 | - | 35.945 ± 0.325 | 50.578 ± 0.233 | 42.725 ± 1.047 | 73.127 ± 6.893 | 37.393 ± 0.850 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 106.946 ± 0.269 | - | 106.737 ± 0.541 | 128.896 ± 1.221 | 168.255 ± 0.716 | 127.558 ± 0.145 | 132.007 ± 22.410 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 51.649 ± 0.079 | - | 51.732 ± 0.866 | 62.636 ± 0.479 | 79.561 ± 0.400 | 130.163 ± 1.641 | 64.752 ± 7.851 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 58.599 ± 0.438 | - | 56.978 ± 0.346 | 58.272 ± 1.599 | 60.789 ± 1.696 | 62.437 ± 0.855 | 63.294 ± 0.323 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 22.942 ± 1.102 | - | 23.153 ± 0.436 | 21.993 ± 0.645 | 32.928 ± 0.860 | 64.036 ± 0.445 | 28.417 ± 1.263 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 4.527 ± 0.148 | - | 18.345 ± 0.076 | 20.598 ± 0.075 | 17.073 ± 0.142 | 4.689 ± 0.092 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.784 ± 0.026 | - | 9.292 ± 0.356 | 11.104 ± 0.032 | 4.572 ± 0.184 | 4.845 ± 0.042 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 5.971 ± 0.089 | - | 5.917 ± 0.269 | 5.541 ± 0.116 | 7.695 ± 0.182 | 8.039 ± 0.177 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 4.008 ± 0.104 | - | 3.992 ± 0.021 | 3.622 ± 0.061 | 8.298 ± 0.378 | 7.575 ± 0.656 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 3.951 ± 0.120 | - | 4.142 ± 0.278 | 3.430 ± 0.061 | 5.433 ± 0.314 | 4.781 ± 0.169 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 3.155 ± 0.085 | - | 3.248 ± 0.062 | 2.730 ± 0.324 | 4.984 ± 0.213 | 3.851 ± 0.222 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 6.620 ± 0.160 | - | 6.659 ± 0.184 | 4.632 ± 0.245 | 6.720 ± 0.169 | 6.096 ± 0.061 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 6.965 ± 0.055 | - | 6.950 ± 0.079 | 4.478 ± 0.181 | 8.073 ± 0.197 | 7.579 ± 1.274 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 29.333 ± 0.585 | - | 30.534 ± 0.439 | 25.526 ± 0.338 | 83.470 ± 0.223 | 33.600 ± 0.392 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 14.877 ± 0.453 | - | 14.766 ± 0.110 | 13.926 ± 0.231 | 41.702 ± 0.367 | 16.562 ± 8.288 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 31.720 ± 0.567 | - | unsupported | 27.152 ± 0.362 | 86.762 ± 0.679 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 19.379 ± 0.398 | - | unsupported | 13.768 ± 0.410 | 43.120 ± 0.517 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 100.286 ± 0.661 | - | 98.284 ± 0.637 | 101.591 ± 3.378 | 105.275 ± 1.470 | 109.960 ± 0.995 | 169.703 ± 3.162 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 39.412 ± 0.660 | - | 38.292 ± 0.865 | 37.305 ± 0.466 | 56.165 ± 0.361 | 110.718 ± 3.260 | 82.476 ± 1.964 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 115.003 ± 1.978 | - | 114.725 ± 1.021 | 114.090 ± 1.872 | 132.634 ± 1.015 | 121.729 ± 8.397 | 243.407 ± 1.190 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 45.817 ± 0.751 | - | 44.394 ± 1.245 | 44.183 ± 0.457 | 71.831 ± 0.732 | 119.974 ± 4.680 | 97.135 ± 5.075 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 22.613 ± 0.583 | - | 60.203 ± 0.712 | 51.642 ± 0.328 | 51.923 ± 0.419 | 69.781 ± 5.362 | 74.953 ± 7.329 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 10.321 ± 0.108 | - | 26.457 ± 0.545 | 25.017 ± 0.728 | 26.380 ± 0.223 | 69.900 ± 5.997 | 33.941 ± 5.925 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 17.820 ± 0.201 | - | 17.633 ± 0.276 | 32.564 ± 0.277 | 38.386 ± 1.539 | 32.319 ± 3.826 | 74.005 ± 4.057 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 8.558 ± 0.089 | - | 8.637 ± 0.256 | 12.469 ± 0.460 | 20.134 ± 0.542 | 38.517 ± 5.873 | 29.226 ± 10.831 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 39.185 ± 1.352 | - | 39.182 ± 0.579 | 51.355 ± 1.167 | 50.944 ± 0.647 | 41.027 ± 0.887 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 19.652 ± 0.289 | - | 19.477 ± 0.374 | 20.561 ± 0.468 | 25.887 ± 0.545 | 40.074 ± 0.984 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 17.992 ± 0.301 | - | 18.117 ± 0.133 | 33.671 ± 0.684 | 72.608 ± 0.366 | 58.259 ± 4.342 | 65.027 ± 5.132 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 7.743 ± 0.100 | - | 7.734 ± 0.035 | 13.379 ± 0.381 | 37.383 ± 0.303 | 64.539 ± 6.205 | 32.556 ± 10.769 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 117.009 ± 1.368 | - | 112.644 ± 1.220 | 116.044 ± 1.025 | 153.560 ± 0.646 | 127.852 ± 4.629 | 269.039 ± 1.135 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 44.358 ± 0.748 | - | 44.186 ± 0.647 | 42.869 ± 0.891 | 81.584 ± 1.144 | 122.630 ± 14.063 | 101.518 ± 1.151 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 12.659 ± 0.205 | - | 12.717 ± 0.123 | 30.623 ± 0.493 | 33.024 ± 0.145 | 58.934 ± 12.149 | 59.525 ± 6.082 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 5.282 ± 0.065 | - | 5.333 ± 0.100 | 11.623 ± 0.231 | 17.514 ± 0.670 | 54.523 ± 8.288 | 31.059 ± 9.918 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 14.629 ± 0.198 | - | 14.622 ± 0.258 | 25.095 ± 0.307 | 22.553 ± 0.820 | 32.427 ± 5.496 | 36.351 ± 7.263 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 6.244 ± 0.059 | - | 6.207 ± 0.102 | 10.025 ± 0.464 | 11.838 ± 0.637 | 32.066 ± 5.853 | 17.466 ± 6.692 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 19.400 ± 0.307 | - | 19.486 ± 0.127 | 33.018 ± 0.352 | 62.256 ± 0.526 | 76.283 ± 6.006 | 84.311 ± 6.068 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 8.237 ± 0.098 | - | 8.315 ± 0.163 | 12.653 ± 0.252 | 32.004 ± 0.209 | 77.651 ± 7.730 | 37.905 ± 7.324 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 9.287 ± 0.316 | - | 9.338 ± 0.294 | 20.461 ± 0.138 | 35.642 ± 0.873 | 42.117 ± 7.040 | 46.734 ± 6.428 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 4.221 ± 0.136 | - | 4.214 ± 0.118 | 9.242 ± 0.295 | 18.182 ± 0.079 | 42.516 ± 6.633 | 21.793 ± 6.659 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.323 ± 0.011 | 0.344 ± 0.031 | unsupported | unsupported | 0.508 ± 0.015 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.272 ± 0.010 | 0.310 ± 0.021 | unsupported | unsupported | 0.236 ± 0.012 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 111.340 ± 0.575 | - | 111.237 ± 1.093 | 116.728 ± 1.420 | 137.521 ± 2.407 | 120.751 ± 1.424 | 239.931 ± 0.964 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 45.591 ± 2.142 | - | 44.579 ± 2.096 | 43.428 ± 0.758 | 72.482 ± 1.225 | 127.365 ± 6.990 | 96.649 ± 20.511 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 111.554 ± 0.789 | - | 110.904 ± 0.593 | 117.567 ± 2.652 | 137.726 ± 0.822 | 121.943 ± 1.266 | 240.913 ± 0.905 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 45.178 ± 0.645 | - | 43.922 ± 0.361 | 43.324 ± 2.625 | 72.689 ± 0.635 | 124.551 ± 0.974 | 97.710 ± 0.360 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 115.429 ± 1.735 | - | 113.105 ± 0.864 | 114.270 ± 4.604 | 132.719 ± 2.392 | 123.646 ± 1.932 | 247.084 ± 1.700 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 45.438 ± 0.743 | - | 45.195 ± 1.146 | 44.155 ± 0.314 | 70.780 ± 0.358 | 129.166 ± 0.627 | 94.136 ± 7.448 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 100.299 ± 0.685 | - | 102.656 ± 1.135 | 101.171 ± 2.144 | 105.383 ± 2.336 | 108.729 ± 1.604 | 166.891 ± 1.061 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 38.693 ± 0.268 | - | 38.425 ± 0.382 | 37.344 ± 0.965 | 56.412 ± 0.583 | 110.108 ± 2.410 | 82.602 ± 13.505 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 65.195 ± 0.138 | - | 64.882 ± 0.231 | 39.930 ± 0.113 | 77.437 ± 0.225 | 110.383 ± 0.629 | 101.998 ± 13.070 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 27.517 ± 0.114 | - | 28.540 ± 0.124 | 15.841 ± 1.636 | 39.290 ± 0.686 | 110.464 ± 10.099 | 45.598 ± 11.856 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 27.707 ± 0.269 | - | 26.848 ± 0.878 | 25.484 ± 0.394 | 78.598 ± 0.171 | 24.599 ± 0.526 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 10.492 ± 0.228 | - | 10.100 ± 0.149 | 8.877 ± 0.228 | 39.614 ± 0.124 | 23.692 ± 0.476 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 3.424 ± 0.090 | - | 3.441 ± 0.087 | 18.342 ± 0.214 | 2.241 ± 0.061 | 2.987 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 1.196 ± 0.036 | - | 1.243 ± 0.146 | 13.970 ± 0.480 | 1.086 ± 0.158 | 2.994 ± 0.181 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 2.511 ± 0.072 | - | 2.654 ± 0.110 | 4.537 ± 0.056 | 5.809 ± 0.074 | 2.440 ± 0.178 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 0.917 ± 0.052 | - | 0.939 ± 0.055 | 1.998 ± 0.026 | 3.030 ± 0.073 | 2.573 ± 0.158 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 27.408 ± 1.046 | - | 26.841 ± 1.273 | 25.453 ± 0.360 | 78.631 ± 0.389 | 24.673 ± 0.143 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 10.143 ± 0.064 | - | 10.085 ± 0.145 | 8.905 ± 0.197 | 39.632 ± 0.089 | 24.296 ± 0.493 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 3.369 ± 0.043 | - | 3.617 ± 0.127 | 18.568 ± 0.153 | 2.219 ± 0.066 | 2.894 ± 0.168 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 1.129 ± 0.047 | - | 1.203 ± 0.113 | 13.477 ± 0.454 | 1.195 ± 0.703 | 3.043 ± 0.099 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 11.746 ± 0.162 | - | 11.934 ± 0.317 | 17.682 ± 0.252 | 23.316 ± 0.124 | 11.601 ± 0.292 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 4.642 ± 0.012 | - | 4.771 ± 0.128 | 8.106 ± 0.260 | 11.732 ± 0.101 | 12.023 ± 0.215 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 20.754 ± 0.588 | - | 20.685 ± 0.665 | 20.754 ± 0.341 | 39.050 ± 0.114 | 19.937 ± 0.674 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 9.338 ± 0.289 | - | 9.269 ± 0.213 | 9.807 ± 0.199 | 19.779 ± 0.063 | 20.533 ± 0.355 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 2.383 ± 0.107 | - | 2.295 ± 0.119 | 3.069 ± 0.140 | 2.170 ± 0.178 | 2.132 ± 0.116 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.825 ± 0.138 | - | 0.889 ± 0.099 | 1.090 ± 0.102 | 1.988 ± 0.059 | 2.274 ± 0.261 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 2.303 ± 0.123 | - | 2.302 ± 0.091 | 2.089 ± 0.411 | 3.093 ± 0.084 | 2.093 ± 0.065 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.895 ± 0.071 | - | 0.968 ± 0.100 | 0.707 ± 0.036 | 1.578 ± 0.631 | 2.219 ± 0.194 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 20.687 ± 0.196 | - | 20.511 ± 0.457 | 21.470 ± 0.282 | 37.719 ± 0.128 | 20.285 ± 0.428 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 9.250 ± 0.137 | - | 9.350 ± 0.161 | 10.027 ± 0.185 | 19.101 ± 0.048 | 20.705 ± 0.793 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 2.218 ± 0.132 | - | 2.413 ± 0.046 | 2.423 ± 0.139 | 2.109 ± 0.143 | 2.277 ± 0.082 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.738 ± 0.067 | - | 0.794 ± 0.116 | 1.079 ± 0.099 | 1.020 ± 0.141 | 2.284 ± 0.116 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 2.243 ± 0.082 | - | 2.285 ± 0.080 | 1.770 ± 0.155 | 3.217 ± 0.171 | 2.267 ± 0.085 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.908 ± 0.076 | - | 0.982 ± 0.087 | 0.684 ± 0.014 | 1.577 ± 0.029 | 2.055 ± 0.095 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 2.355 ± 0.227 | 2.372 ± 0.116 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.717 ± 0.010 | 0.740 ± 0.044 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 39.526 ± 0.179 | - | 39.513 ± 0.144 | 57.906 ± 0.204 | 66.840 ± 0.768 | 59.696 ± 12.645 | 67.596 ± 4.260 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 22.889 ± 0.027 | - | 22.975 ± 0.129 | 22.839 ± 0.215 | 35.012 ± 0.919 | 66.123 ± 9.204 | 42.841 ± 5.908 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 136.133 ± 2.258 | - | 133.495 ± 0.865 | 134.831 ± 0.718 | 186.530 ± 1.719 | 193.159 ± 1.648 | 193.788 ± 1.905 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 49.027 ± 0.480 | - | 48.779 ± 0.328 | 45.321 ± 0.672 | 98.991 ± 0.975 | 193.431 ± 0.496 | 81.887 ± 21.401 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 115.988 ± 0.746 | - | 115.446 ± 0.689 | 129.607 ± 1.349 | 127.654 ± 4.003 | 128.594 ± 5.740 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 48.253 ± 0.491 | - | 47.875 ± 1.045 | 48.721 ± 0.662 | 67.345 ± 0.882 | 124.306 ± 0.843 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 101.135 ± 1.492 | - | 98.651 ± 1.355 | 105.248 ± 2.036 | 108.665 ± 1.120 | 112.051 ± 2.311 | 184.883 ± 5.301 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 39.095 ± 0.758 | - | 38.927 ± 0.629 | 38.985 ± 0.434 | 58.159 ± 0.485 | 119.315 ± 5.290 | 86.261 ± 7.724 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 15.358 ± 0.157 | - | 15.219 ± 0.234 | 34.326 ± 0.642 | 72.425 ± 11.124 | 56.750 ± 12.946 | 62.520 ± 4.357 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 6.444 ± 0.047 | - | 6.482 ± 0.133 | 12.988 ± 0.074 | 37.298 ± 0.654 | 62.818 ± 5.115 | 39.354 ± 7.944 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 116.614 ± 17.714 | - | 113.276 ± 0.856 | 110.230 ± 2.026 | 117.029 ± 2.503 | 150.245 ± 0.922 | 155.956 ± 5.974 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 40.994 ± 0.885 | - | 40.936 ± 0.620 | 39.287 ± 0.800 | 63.769 ± 0.800 | 152.578 ± 1.033 | 68.195 ± 14.201 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 115.972 ± 1.222 | - | 113.710 ± 0.759 | 114.196 ± 1.434 | 133.107 ± 0.749 | 122.216 ± 1.613 | 246.373 ± 1.525 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 45.696 ± 1.194 | - | 44.490 ± 0.623 | 45.080 ± 1.157 | 70.905 ± 1.256 | 120.806 ± 0.788 | 97.136 ± 0.745 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 37.393 ± 0.797 | - | 36.746 ± 0.675 | 34.290 ± 0.584 | 33.482 ± 0.506 | 73.695 ± 7.204 | 75.402 ± 6.181 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 16.169 ± 0.369 | - | 16.674 ± 0.676 | 13.040 ± 0.260 | 18.231 ± 0.654 | 68.606 ± 7.255 | 34.577 ± 7.531 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 114.729 ± 1.061 | 114.081 ± 1.933 | unsupported | 124.342 ± 1.817 | 125.831 ± 2.057 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 47.786 ± 0.432 | 47.298 ± 1.295 | unsupported | 48.786 ± 4.651 | 67.763 ± 0.845 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 2.307 ± 0.111 | - | 2.274 ± 0.093 | 1.527 ± 0.250 | 2.178 ± 0.138 | 2.473 ± 0.119 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.820 ± 0.128 | - | 0.794 ± 0.114 | 0.837 ± 0.043 | 2.145 ± 0.072 | 8.100 ± 4.134 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 2.037 ± 0.227 | - | 2.055 ± 0.295 | 2.108 ± 0.038 | 2.346 ± 0.302 | 2.633 ± 0.957 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.692 ± 0.132 | - | 0.766 ± 0.155 | 0.762 ± 0.026 | 1.064 ± 0.124 | 2.637 ± 0.993 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 3.094 ± 0.169 | - | unsupported | 3.237 ± 0.067 | 3.273 ± 0.268 | 8.959 ± 11.859 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 1.242 ± 0.041 | - | unsupported | 1.318 ± 0.093 | 2.121 ± 0.158 | 5.132 ± 7.647 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.486 ± 0.029 | - | 0.652 ± 0.015 | 0.895 ± 0.009 | 0.401 ± 0.032 | 1.106 ± 0.048 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.598 ± 0.058 | - | 0.657 ± 0.023 | 0.613 ± 0.028 | 0.577 ± 0.013 | 1.088 ± 0.054 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 2.077 ± 0.285 | - | 2.076 ± 0.113 | 2.720 ± 0.291 | 2.452 ± 0.017 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.681 ± 0.117 | - | 0.781 ± 0.109 | 1.171 ± 0.029 | 1.132 ± 0.179 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 2.173 ± 0.088 | - | 2.244 ± 0.148 | 2.103 ± 0.066 | 2.224 ± 0.060 | 7.327 ± 11.368 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.745 ± 0.077 | - | 0.752 ± 0.099 | 0.938 ± 0.137 | 1.021 ± 0.173 | 7.653 ± 7.919 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.858 ± 0.014 | - | 1.115 ± 0.039 | 1.345 ± 0.011 | 0.849 ± 0.029 | 1.851 ± 0.144 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 1.431 ± 0.025 | - | 1.526 ± 0.053 | 1.046 ± 0.027 | 0.920 ± 0.069 | 1.908 ± 0.057 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 3.793 ± 0.066 | - | 0.001 ± 0.000 | 3.722 ± 0.171 | 4.022 ± 0.160 | 9.093 ± 0.476 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 1.376 ± 0.030 | - | 0.002 ± 0.000 | 1.408 ± 0.087 | 2.043 ± 0.071 | 8.714 ± 1.397 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.077 ± 0.001 | - | 0.078 ± 0.001 | 0.073 ± 0.000 | 0.102 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.127 ± 0.003 | - | 0.128 ± 0.002 | 0.101 ± 0.002 | 0.162 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.244 ± 0.006 | - | 0.242 ± 0.003 | 0.350 ± 0.008 | 0.341 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.056 ± 0.000 | - | 0.059 ± 0.001 | 0.168 ± 0.008 | 0.126 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.040 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.481 ± 0.012 | - | 0.380 ± 0.011 | 1.409 ± 0.075 | 0.805 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.020 ± 0.000 | - | 0.025 ± 0.004 | 0.037 ± 0.001 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.034 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.077 ± 0.001 | - | 0.118 ± 0.006 | 0.090 ± 0.001 | 0.083 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.121 ± 0.004 | - | 0.183 ± 0.001 | 0.110 ± 0.001 | 0.151 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.118 ± 0.001 | - | 0.123 ± 0.001 | 0.404 ± 0.075 | 0.351 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.070 ± 0.004 | - | 0.081 ± 0.002 | 0.116 ± 0.022 | 0.150 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.248 ± 0.017 | - | 0.261 ± 0.015 | 1.003 ± 0.008 | 1.976 ± 0.419 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.018 ± 0.001 | - | 0.020 ± 0.010 | 0.051 ± 0.001 | 0.054 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.512 ± 0.014 | - | 0.517 ± 0.008 | 0.802 ± 0.037 | 0.989 ± 0.358 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 2.277 ± 0.011 | - | 2.279 ± 0.027 | 2.484 ± 0.029 | 3.061 ± 0.208 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 7.123 ± 0.017 | - | 7.116 ± 0.020 | 7.477 ± 0.027 | 9.882 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 2.343 ± 0.075 | - | 2.322 ± 0.053 | 2.014 ± 0.144 | 3.367 ± 0.445 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.019 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.105 ± 0.001 | - | 0.106 ± 0.001 | 0.116 ± 0.004 | 0.189 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.019 ± 0.003 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | 0.033 ± 0.001 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.015 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | 0.039 ± 0.001 | 0.074 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 18.655 ± 0.099 | - | 18.454 ± 0.340 | 16.243 ± 0.415 | 26.692 ± 0.959 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.824 ± 0.012 | - | 0.833 ± 0.022 | 0.864 ± 0.026 | 1.112 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.019 ± 0.000 | - | 0.022 ± 0.000 | 0.029 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.056 ± 0.000 | - | 0.059 ± 0.000 | 0.068 ± 0.000 | 0.108 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.293 ± 0.011 | - | 0.450 ± 0.166 | 0.787 ± 0.025 | 0.981 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.963 ± 0.012 | - | 0.967 ± 0.015 | 2.485 ± 0.015 | 2.958 ± 0.124 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 2.825 ± 0.020 | - | 2.823 ± 0.073 | 9.230 ± 0.015 | 7.393 ± 0.164 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 2.286 ± 0.029 | - | 2.306 ± 0.095 | 1.651 ± 0.076 | 5.973 ± 1.379 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.107 ± 0.001 | - | 0.142 ± 0.002 | 0.167 ± 0.007 | 0.250 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.020 ± 0.004 | 0.017 ± 0.001 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.023 ± 0.000 | - | 0.032 ± 0.000 | 0.032 ± 0.000 | 0.063 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | 0.018 ± 0.005 | 0.019 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.030 ± 0.000 | - | 0.041 ± 0.000 | 0.038 ± 0.000 | 0.061 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 7.788 ± 0.217 | - | 7.706 ± 0.214 | 12.780 ± 0.194 | 37.202 ± 3.772 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.410 ± 0.007 | - | 0.425 ± 0.016 | 1.234 ± 0.013 | 3.617 ± 2.628 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.020 ± 0.000 | - | 0.029 ± 0.000 | 0.028 ± 0.000 | 0.041 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.058 ± 0.000 | - | 0.077 ± 0.000 | 0.067 ± 0.001 | 0.100 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.484 ± 0.010 | - | 0.488 ± 0.015 | 0.598 ± 0.014 | 0.438 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 2.070 ± 0.014 | - | 2.068 ± 0.007 | 2.018 ± 0.013 | 2.152 ± 0.186 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 6.354 ± 0.018 | - | 6.361 ± 0.042 | 5.594 ± 0.018 | 6.719 ± 0.097 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.760 ± 0.044 | - | 1.657 ± 0.057 | 1.141 ± 0.019 | 1.525 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.082 ± 0.000 | - | 0.084 ± 0.003 | 0.087 ± 0.003 | 0.160 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.015 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.026 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.002 | 0.014 ± 0.003 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.031 ± 0.001 | 0.041 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 14.470 ± 0.241 | - | 14.351 ± 0.198 | 8.969 ± 0.162 | 17.241 ± 0.535 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.008 ± 0.002 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.648 ± 0.011 | - | 0.653 ± 0.013 | 0.588 ± 0.020 | 0.855 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | 0.053 ± 0.001 | 0.052 ± 0.001 | 0.098 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.485 ± 0.009 | - | 0.769 ± 0.011 | 0.520 ± 0.281 | 0.415 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.865 ± 0.008 | - | 0.888 ± 0.015 | 2.003 ± 0.006 | 1.381 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 2.511 ± 0.030 | - | 2.520 ± 0.031 | 7.169 ± 0.036 | 4.178 ± 0.555 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.750 ± 0.060 | - | 1.809 ± 0.047 | 1.098 ± 0.017 | 2.207 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.083 ± 0.002 | - | 0.110 ± 0.001 | 0.111 ± 0.003 | 0.137 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.010 ± 0.002 | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.001 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | 0.015 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.029 ± 0.000 | 0.025 ± 0.001 | 0.036 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.002 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.037 ± 0.000 | 0.031 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 6.791 ± 0.154 | - | 6.832 ± 0.231 | 8.407 ± 0.182 | 16.908 ± 1.994 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.279 ± 0.013 | - | 0.279 ± 0.012 | 0.764 ± 0.013 | 0.548 ± 0.068 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.026 ± 0.000 | 0.024 ± 0.000 | 0.032 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.052 ± 0.000 | - | 0.069 ± 0.000 | 0.052 ± 0.001 | 0.073 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.343 ± 0.009 | - | 0.344 ± 0.018 | 0.228 ± 0.009 | 0.413 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.643 ± 0.005 | - | 1.642 ± 0.008 | 0.998 ± 0.001 | 2.066 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 5.012 ± 0.012 | - | 5.041 ± 0.102 | 2.991 ± 0.017 | 6.693 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 1.062 ± 0.055 | - | 1.108 ± 0.091 | 0.587 ± 0.016 | 1.516 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.062 ± 0.001 | - | 0.064 ± 0.000 | 0.045 ± 0.001 | 0.154 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.020 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.003 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.023 ± 0.001 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 8.708 ± 0.785 | - | 8.357 ± 0.409 | 4.750 ± 0.094 | 11.706 ± 0.175 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.491 ± 0.007 | - | 0.489 ± 0.009 | 0.265 ± 0.008 | 0.887 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.018 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.040 ± 0.000 | - | 0.042 ± 0.000 | 0.034 ± 0.000 | 0.096 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.344 ± 0.009 | - | 0.567 ± 0.009 | 0.403 ± 0.008 | 0.402 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.690 ± 0.010 | - | 0.704 ± 0.013 | 0.998 ± 0.001 | 1.381 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.967 ± 0.033 | - | 1.987 ± 0.022 | 3.510 ± 0.061 | 4.236 ± 0.124 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 1.052 ± 0.086 | - | 1.140 ± 0.258 | 0.720 ± 0.019 | 2.992 ± 1.057 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.064 ± 0.001 | - | 0.082 ± 0.000 | 0.056 ± 0.006 | 0.117 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.013 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.018 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.014 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.020 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.004 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.008 ± 0.003 | - | 0.013 ± 0.000 | 0.014 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | 0.030 ± 0.000 | 0.022 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 3.377 ± 0.777 | - | 3.289 ± 0.140 | 5.615 ± 0.113 | 16.429 ± 0.418 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.202 ± 0.009 | - | 0.205 ± 0.009 | 0.294 ± 0.026 | 0.525 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.021 ± 0.000 | 0.018 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.041 ± 0.000 | - | 0.055 ± 0.000 | 0.034 ± 0.001 | 0.071 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.151 ± 0.001 | - | 0.150 ± 0.003 | 0.174 ± 0.002 | 0.131 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.285 ± 0.009 | - | 0.284 ± 0.011 | 0.236 ± 0.011 | 0.232 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.696 ± 0.015 | - | 0.694 ± 0.015 | 0.756 ± 0.003 | 0.640 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.165 ± 0.008 | - | 0.162 ± 0.005 | 0.156 ± 0.037 | 0.210 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.022 ± 0.001 | 0.062 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.001 | 0.018 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.039 ± 0.001 | 0.051 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.001 | 0.018 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.045 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.018 ± 0.003 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 1.233 ± 0.041 | - | 1.259 ± 0.029 | 1.385 ± 0.187 | 1.862 ± 0.131 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.066 ± 0.000 | - | 0.066 ± 0.001 | 0.084 ± 0.005 | 0.134 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.000 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.149 ± 0.003 | - | 0.256 ± 0.009 | 0.160 ± 0.002 | 0.120 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.285 ± 0.024 | - | 0.473 ± 0.010 | 0.219 ± 0.010 | 0.233 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.352 ± 0.011 | - | 0.367 ± 0.363 | 0.468 ± 0.018 | 0.837 ± 0.099 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.215 ± 0.009 | - | 0.213 ± 0.011 | 0.168 ± 0.005 | 0.199 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.001 | 0.016 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.015 ± 0.004 | - | 0.018 ± 0.002 | 0.029 ± 0.000 | 0.036 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.019 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.016 ± 0.000 | - | 0.024 ± 0.008 | 0.047 ± 0.002 | 0.055 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.022 ± 0.003 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.022 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.024 ± 0.002 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.022 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.025 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.550 ± 0.013 | - | 0.548 ± 0.043 | 0.646 ± 0.031 | 1.179 ± 0.423 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.023 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.042 ± 0.000 | - | 0.044 ± 0.001 | 0.080 ± 0.003 | 0.166 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.024 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.003 | 0.028 ± 0.001 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.264 ± 0.006 | - | 0.266 ± 0.011 | 0.229 ± 0.008 | 0.370 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.716 ± 0.005 | - | 0.721 ± 0.008 | 0.665 ± 0.003 | 0.970 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.094 ± 0.008 | - | 2.086 ± 0.012 | 1.567 ± 0.013 | 2.572 ± 0.181 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.543 ± 0.012 | - | 0.525 ± 0.024 | 0.464 ± 0.013 | 0.766 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.063 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.035 ± 0.001 | - | 0.038 ± 0.001 | 0.027 ± 0.001 | 0.061 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.005 ± 0.002 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 4.219 ± 0.094 | - | 4.198 ± 0.126 | 4.072 ± 0.094 | 5.982 ± 0.098 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.002 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.225 ± 0.009 | - | 0.228 ± 0.003 | 0.141 ± 0.002 | 0.222 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.018 ± 0.000 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.266 ± 0.009 | - | 0.424 ± 0.014 | 0.357 ± 0.008 | 0.346 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.347 ± 0.005 | - | 0.347 ± 0.011 | 0.935 ± 0.003 | 0.977 ± 0.173 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.968 ± 0.009 | - | 0.971 ± 0.025 | 2.154 ± 0.011 | 1.959 ± 0.173 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.514 ± 0.021 | - | 0.677 ± 0.038 | 0.379 ± 0.012 | 1.991 ± 1.616 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.031 ± 0.000 | - | 0.047 ± 0.000 | 0.033 ± 0.005 | 0.084 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.038 ± 0.000 | - | 0.055 ± 0.000 | 0.039 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.007 ± 0.003 | - | 0.009 ± 0.000 | 0.012 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.002 | - | 0.008 ± 0.001 | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.001 | - | 0.018 ± 0.000 | 0.018 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.977 ± 0.041 | - | 1.958 ± 0.071 | 2.830 ± 0.035 | 11.040 ± 0.441 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.120 ± 0.003 | - | 0.121 ± 0.003 | 0.185 ± 0.007 | 0.347 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.008 ± 0.001 | - | 0.014 ± 0.000 | 0.016 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.030 ± 0.001 | 0.026 ± 0.000 | 0.037 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.188 ± 0.001 | - | 0.151 ± 0.002 | 0.088 ± 0.002 | 0.281 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.287 ± 0.006 | - | 0.249 ± 0.007 | 0.122 ± 0.005 | 0.400 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.692 ± 0.006 | - | 0.696 ± 0.015 | 0.719 ± 0.006 | 0.830 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.107 ± 0.007 | - | 0.103 ± 0.005 | 0.124 ± 0.001 | 0.220 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.018 ± 0.001 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.031 ± 0.003 | 0.065 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.018 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.019 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.019 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.021 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.827 ± 0.025 | - | 0.881 ± 0.045 | 0.888 ± 0.022 | 1.298 ± 0.090 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.046 ± 0.000 | - | 0.052 ± 0.000 | 0.082 ± 0.003 | 0.133 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.019 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.024 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.189 ± 0.002 | - | 0.269 ± 0.010 | 0.120 ± 0.002 | 0.274 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.184 ± 0.009 | - | 0.202 ± 0.006 | 0.162 ± 0.003 | 0.386 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.400 ± 0.011 | - | 0.418 ± 0.012 | 0.524 ± 0.017 | 0.954 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.138 ± 0.003 | - | 0.169 ± 0.011 | 0.150 ± 0.003 | 0.213 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.024 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.035 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.023 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.025 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.025 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.028 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.024 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.014 ± 0.000 | 0.028 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.392 ± 0.012 | - | 0.494 ± 0.012 | 0.539 ± 0.017 | 0.986 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.026 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.035 ± 0.001 | - | 0.047 ± 0.001 | 0.077 ± 0.001 | 0.189 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.026 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.018 ± 0.000 | 0.032 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 1.227 ± 0.015 | - | 1.234 ± 0.005 | 1.651 ± 0.020 | 2.172 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.999 ± 0.020 | - | 4.003 ± 0.012 | 5.433 ± 0.053 | 5.418 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 12.546 ± 0.046 | - | 12.491 ± 0.031 | 16.685 ± 0.035 | 15.331 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 4.659 ± 0.090 | - | 4.695 ± 0.220 | 3.461 ± 0.067 | 4.757 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.186 ± 0.003 | - | 0.188 ± 0.019 | 0.221 ± 0.013 | 0.292 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.001 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.186 ± 0.003 | - | 0.190 ± 0.021 | 0.176 ± 0.011 | 0.270 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | 0.030 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.002 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.028 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.062 ± 0.001 | 0.063 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.012 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.002 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.033 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.050 ± 0.000 | - | 0.052 ± 0.000 | 0.077 ± 0.001 | 0.079 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 37.078 ± 0.561 | - | 36.910 ± 0.958 | 27.799 ± 0.561 | 37.043 ± 0.343 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.025 ± 0.000 | 0.037 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.467 ± 0.008 | - | 1.468 ± 0.010 | 1.648 ± 0.113 | 1.809 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | 0.056 ± 0.001 | 0.061 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.097 ± 0.000 | - | 0.099 ± 0.000 | 0.141 ± 0.003 | 0.170 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.589 ± 0.032 | - | 0.586 ± 0.013 | 1.622 ± 0.008 | 2.125 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.677 ± 0.009 | - | 1.694 ± 0.011 | 5.457 ± 0.062 | 3.160 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 4.922 ± 0.052 | - | 4.968 ± 0.067 | 18.508 ± 0.112 | 8.173 ± 0.130 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 4.683 ± 0.115 | - | 4.530 ± 0.100 | 3.569 ± 0.031 | 6.394 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.020 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.193 ± 0.003 | - | 0.258 ± 0.011 | 0.230 ± 0.012 | 0.240 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.184 ± 0.009 | - | 0.260 ± 0.005 | 0.233 ± 0.013 | 0.252 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.029 ± 0.002 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.022 ± 0.006 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.015 ± 0.000 | - | 0.022 ± 0.000 | 0.028 ± 0.001 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.038 ± 0.000 | - | 0.052 ± 0.001 | 0.061 ± 0.000 | 0.063 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.024 ± 0.001 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.018 ± 0.000 | - | 0.027 ± 0.001 | 0.033 ± 0.001 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.050 ± 0.011 | - | 0.068 ± 0.005 | 0.077 ± 0.001 | 0.079 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 17.227 ± 1.574 | - | 17.209 ± 0.601 | 28.009 ± 4.081 | 76.843 ± 61.261 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.020 ± 0.000 | 0.033 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.756 ± 0.252 | - | 0.899 ± 0.367 | 1.701 ± 0.073 | 1.067 ± 0.227 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.034 ± 0.001 | - | 0.048 ± 0.001 | 0.056 ± 0.001 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.098 ± 0.001 | - | 0.129 ± 0.001 | 0.141 ± 0.012 | 0.157 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.978 ± 0.006 | - | 0.981 ± 0.004 | 1.137 ± 0.007 | 1.303 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 3.359 ± 0.003 | - | 3.366 ± 0.015 | 4.514 ± 0.021 | 4.313 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 10.657 ± 0.053 | - | 10.690 ± 0.046 | 13.020 ± 0.097 | 12.980 ± 0.285 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 2.772 ± 0.091 | - | 2.752 ± 0.254 | 2.062 ± 0.021 | 2.631 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.134 ± 0.003 | - | 0.136 ± 0.001 | 0.163 ± 0.006 | 0.197 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.119 ± 0.001 | - | 0.122 ± 0.001 | 0.116 ± 0.002 | 0.181 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.026 ± 0.002 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.026 ± 0.001 | 0.031 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.032 ± 0.000 | - | 0.035 ± 0.000 | 0.048 ± 0.001 | 0.055 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.017 ± 0.004 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.030 ± 0.000 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.043 ± 0.000 | - | 0.045 ± 0.000 | 0.059 ± 0.001 | 0.067 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 22.080 ± 0.925 | - | 22.117 ± 0.927 | 16.829 ± 0.149 | 20.773 ± 0.380 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.021 ± 0.000 | 0.028 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 1.050 ± 0.011 | - | 1.051 ± 0.001 | 1.168 ± 0.029 | 1.320 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | 0.047 ± 0.002 | 0.053 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.084 ± 0.000 | - | 0.086 ± 0.001 | 0.108 ± 0.002 | 0.133 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.975 ± 0.008 | - | 0.986 ± 0.400 | 1.117 ± 0.003 | 1.290 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 1.459 ± 0.015 | - | 1.472 ± 0.012 | 4.480 ± 0.072 | 2.566 ± 0.412 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 4.325 ± 0.104 | - | 4.284 ± 0.059 | 14.736 ± 0.107 | 6.686 ± 0.195 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 2.723 ± 0.124 | - | 2.699 ± 0.211 | 2.384 ± 0.082 | 3.662 ± 0.069 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.019 ± 0.001 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.136 ± 0.003 | - | 0.185 ± 0.025 | 0.152 ± 0.014 | 0.211 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.017 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.116 ± 0.001 | - | 0.156 ± 0.002 | 0.148 ± 0.004 | 0.160 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.029 ± 0.000 | 0.025 ± 0.002 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.021 ± 0.001 | - | 0.020 ± 0.001 | 0.025 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.033 ± 0.000 | - | 0.046 ± 0.001 | 0.047 ± 0.001 | 0.054 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.025 ± 0.004 | 0.030 ± 0.000 | 0.035 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.044 ± 0.001 | - | 0.059 ± 0.000 | 0.059 ± 0.001 | 0.066 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 10.183 ± 0.393 | - | 10.217 ± 1.614 | 18.645 ± 0.296 | 30.962 ± 2.145 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.020 ± 0.003 | 0.027 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.439 ± 0.016 | - | 0.445 ± 0.009 | 1.202 ± 0.047 | 0.716 ± 0.127 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.029 ± 0.000 | - | 0.043 ± 0.000 | 0.047 ± 0.007 | 0.052 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.085 ± 0.000 | - | 0.113 ± 0.001 | 0.107 ± 0.002 | 0.118 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.598 ± 0.008 | - | unsupported | 0.349 ± 0.014 | 0.767 ± 0.138 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 2.241 ± 0.008 | - | unsupported | 1.982 ± 0.023 | 2.702 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 6.320 ± 0.029 | - | unsupported | 4.922 ± 0.026 | 7.043 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.695 ± 0.192 | - | unsupported | 1.134 ± 0.041 | 1.270 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.068 ± 0.001 | - | unsupported | 0.068 ± 0.001 | 0.072 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.069 ± 0.000 | - | unsupported | 0.051 ± 0.008 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.015 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | 0.014 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | unsupported | 0.026 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.010 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | unsupported | 0.031 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 13.458 ± 0.337 | - | unsupported | 9.310 ± 0.204 | 10.044 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | unsupported | 0.014 ± 0.003 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.530 ± 0.008 | - | unsupported | 0.413 ± 0.011 | 0.482 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.019 ± 0.000 | - | unsupported | 0.026 ± 0.013 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.051 ± 0.000 | - | unsupported | 0.049 ± 0.001 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.597 ± 0.010 | - | unsupported | 0.547 ± 0.276 | 0.747 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.916 ± 0.007 | - | unsupported | 1.979 ± 0.009 | 1.643 ± 0.249 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 2.438 ± 0.018 | - | unsupported | 6.612 ± 0.023 | 3.684 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.682 ± 0.123 | - | unsupported | 1.336 ± 0.039 | 2.062 ± 0.348 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.086 ± 0.001 | - | unsupported | 0.066 ± 0.004 | 0.071 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.012 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.093 ± 0.001 | - | unsupported | 0.066 ± 0.001 | 0.061 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | unsupported | 0.015 ± 0.001 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | unsupported | 0.016 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | unsupported | 0.025 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | unsupported | 0.017 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.011 ± 0.000 | - | unsupported | 0.018 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.034 ± 0.001 | - | unsupported | 0.030 ± 0.000 | 0.040 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 4.803 ± 0.115 | - | unsupported | 10.425 ± 0.242 | 14.293 ± 0.813 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | unsupported | 0.017 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.208 ± 0.011 | - | unsupported | 0.442 ± 0.008 | 0.276 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.019 ± 0.000 | - | unsupported | 0.025 ± 0.000 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.065 ± 0.001 | - | unsupported | 0.049 ± 0.001 | 0.066 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.357 ± 0.009 | - | unsupported | 1.483 ± 0.032 | 3.736 ± 0.090 | 3.152 ± 0.161 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.101 ± 0.001 | - | unsupported | 0.056 ± 0.001 | 0.129 ± 0.007 | 0.125 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.177 ± 0.004 | - | unsupported | 0.078 ± 0.002 | 0.186 ± 0.005 | 0.213 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.411 ± 0.010 | - | unsupported | 0.443 ± 0.028 | 0.485 ± 0.013 | 0.758 ± 0.026 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.777 ± 0.008 | - | unsupported | 0.650 ± 0.020 | 1.585 ± 0.156 | 3.108 ± 0.104 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.194 ± 0.003 | - | unsupported | 0.061 ± 0.003 | 0.103 ± 0.001 | 0.099 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.319 ± 0.005 | - | unsupported | 0.078 ± 0.001 | 0.175 ± 0.010 | 0.183 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.231 ± 0.006 | - | unsupported | 0.233 ± 0.054 | 0.654 ± 0.050 | 0.697 ± 0.021 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.573 ± 0.011 | - | unsupported | 0.542 ± 0.012 | 0.978 ± 0.217 | 0.326 ± 0.009 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.051 ± 0.000 | - | unsupported | 0.048 ± 0.006 | 0.193 ± 0.002 | 0.063 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.065 ± 0.000 | - | unsupported | 0.050 ± 0.002 | 0.243 ± 0.007 | 0.094 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.212 ± 0.007 | - | unsupported | 0.275 ± 0.018 | 0.378 ± 0.015 | 0.160 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.406 ± 0.011 | - | unsupported | 0.682 ± 0.120 | 1.208 ± 0.185 | 0.322 ± 0.017 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.093 ± 0.001 | - | unsupported | 0.068 ± 0.001 | 0.179 ± 0.007 | 0.067 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.115 ± 0.004 | - | unsupported | 0.086 ± 0.001 | 0.236 ± 0.016 | 0.097 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.163 ± 0.001 | - | unsupported | 0.328 ± 0.007 | 0.392 ± 0.015 | 0.180 ± 0.009 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.284 ± 0.005 | - | 0.283 ± 0.014 | 0.270 ± 0.008 | 0.478 ± 0.042 | 0.216 ± 0.013 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.001 | - | 0.042 ± 0.006 | 0.073 ± 0.002 | 0.084 ± 0.004 | 0.049 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.046 ± 0.001 | - | 0.049 ± 0.001 | 0.091 ± 0.004 | 0.100 ± 0.002 | 0.066 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.124 ± 0.002 | - | 0.126 ± 0.002 | 0.148 ± 0.008 | 0.172 ± 0.018 | 0.104 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.167 ± 0.013 | - | 0.173 ± 0.011 | 0.347 ± 0.010 | 0.520 ± 0.028 | 0.235 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.071 ± 0.000 | - | 0.072 ± 0.000 | 0.125 ± 0.005 | 0.084 ± 0.002 | 0.049 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.001 | - | 0.085 ± 0.000 | 0.151 ± 0.003 | 0.102 ± 0.004 | 0.067 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.078 ± 0.001 | - | 0.083 ± 0.002 | 0.207 ± 0.010 | 0.198 ± 0.007 | 0.108 ± 0.003 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 33.635 ± 0.544 | - | 34.623 ± 0.861 | 37.983 ± 0.396 | 75.431 ± 1.623 | 57.303 ± 13.721 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 27.597 ± 1.078 | - | 26.793 ± 0.435 | 18.408 ± 0.492 | 66.987 ± 0.200 | 45.769 ± 3.784 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 20.902 ± 0.701 | - | 19.808 ± 0.667 | 17.157 ± 1.897 | 25.252 ± 0.738 | 23.335 ± 1.629 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 16.574 ± 0.206 | - | 12.054 ± 0.732 | 8.119 ± 0.197 | 17.982 ± 1.057 | 14.643 ± 0.430 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 9.182 ± 0.209 | - | 9.273 ± 0.152 | 7.519 ± 0.123 | 9.366 ± 0.419 | 9.020 ± 0.278 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 13.212 ± 0.218 | - | 13.144 ± 0.228 | 10.692 ± 0.160 | 15.983 ± 0.761 | 15.313 ± 0.233 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 11.619 ± 0.292 | - | 11.661 ± 0.075 | 9.541 ± 0.246 | 11.092 ± 0.345 | 10.711 ± 0.064 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 17.073 ± 0.423 | - | 17.243 ± 0.411 | 13.080 ± 0.220 | 19.799 ± 0.298 | 19.343 ± 0.140 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 23.070 ± 0.272 | - | 21.913 ± 0.173 | 17.992 ± 0.450 | 34.872 ± 0.211 | 13.988 ± 0.888 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 20.115 ± 1.642 | - | 19.821 ± 0.227 | 15.467 ± 0.290 | 32.659 ± 0.472 | 12.827 ± 0.388 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.427 ± 0.014 | 0.453 ± 0.014 | unsupported | 0.425 ± 0.014 | 0.920 ± 0.035 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 6.350 ± 0.038 | 6.829 ± 0.130 | unsupported | 7.828 ± 0.133 | 10.050 ± 0.120 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.498 ± 0.008 | 0.546 ± 0.019 | unsupported | 0.334 ± 0.003 | 1.793 ± 0.165 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 5.537 ± 0.121 | 5.894 ± 0.468 | unsupported | 6.034 ± 0.055 | 11.619 ± 0.265 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 25.428 ± 0.391 | - | 26.532 ± 0.418 | 23.816 ± 0.497 | 55.658 ± 0.704 | 32.180 ± 3.547 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 16.384 ± 0.449 | - | 15.618 ± 0.338 | 12.169 ± 0.188 | 32.691 ± 0.318 | 20.596 ± 1.031 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 14.415 ± 0.463 | 13.529 ± 0.200 | 8.570 ± 0.197 | 54.882 ± 0.636 | 6.892 ± 0.128 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 10.860 ± 0.571 | 10.516 ± 0.336 | 6.663 ± 0.192 | 58.196 ± 2.636 | 6.872 ± 0.125 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 20.201 ± 0.439 | - | 21.096 ± 0.442 | 28.504 ± 0.976 | 34.999 ± 0.525 | 30.824 ± 2.049 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 16.379 ± 0.389 | - | 16.658 ± 0.614 | 15.042 ± 0.339 | 28.028 ± 8.619 | 25.700 ± 5.569 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 2.738 ± 0.208 | - | 2.368 ± 0.236 | 2.385 ± 0.106 | 19.175 ± 0.547 | 3.229 ± 0.163 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 1.134 ± 0.090 | - | 0.903 ± 0.145 | 2.291 ± 0.200 | 11.647 ± 2.338 | 3.392 ± 0.060 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 17.588 ± 0.327 | - | 17.056 ± 0.160 | 23.428 ± 0.653 | 18.928 ± 0.448 | 19.970 ± 0.637 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 17.718 ± 0.360 | - | 17.602 ± 0.605 | 54.644 ± 0.984 | 23.293 ± 1.408 | 22.185 ± 3.745 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 17.412 ± 0.299 | - | 17.001 ± 0.079 | 23.315 ± 0.392 | 18.935 ± 0.344 | 19.998 ± 2.192 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 17.872 ± 0.303 | - | 17.462 ± 0.279 | 54.494 ± 0.564 | 22.727 ± 0.636 | 22.954 ± 0.818 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 1.361 ± 0.181 | 1.524 ± 0.079 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 27.576 ± 2.843 | 29.527 ± 0.278 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 1.530 ± 0.112 | 1.535 ± 0.025 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 19.415 ± 0.495 | 19.471 ± 0.654 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 1.246 ± 0.177 | 1.328 ± 0.037 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 27.461 ± 0.082 | 28.624 ± 0.456 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 1.485 ± 0.111 | 1.460 ± 0.014 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 17.747 ± 0.339 | 18.580 ± 0.414 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 20.912 ± 0.768 | - | 19.488 ± 1.241 | 16.897 ± 0.551 | 25.031 ± 0.592 | 23.215 ± 0.917 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 16.435 ± 0.275 | - | 11.866 ± 0.656 | 8.231 ± 0.290 | 18.200 ± 0.538 | 14.763 ± 1.796 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 50.465 ± 0.527 | 50.806 ± 0.915 | 93.569 ± 1.446 | 63.002 ± 0.471 | 66.267 ± 9.030 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 34.510 ± 1.049 | 34.768 ± 0.458 | 196.434 ± 3.055 | 60.814 ± 1.895 | 65.331 ± 7.451 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 26.312 ± 0.610 | - | 27.654 ± 0.441 | 20.272 ± 0.156 | 157.620 ± 6.492 | 27.956 ± 0.495 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 19.573 ± 0.179 | - | 19.704 ± 0.454 | 10.829 ± 0.336 | 143.788 ± 6.273 | 20.945 ± 0.342 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.092 ± 0.002 | 0.093 ± 0.002 | unsupported | 0.100 ± 0.003 | 0.037 ± 0.005 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 1.656 ± 0.045 | 1.529 ± 0.024 | unsupported | 0.754 ± 0.009 | 0.600 ± 0.423 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.052 ± 0.002 | 0.054 ± 0.001 | unsupported | 0.059 ± 0.008 | 0.111 ± 0.008 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.676 ± 0.011 | 0.686 ± 0.023 | unsupported | 0.386 ± 0.010 | 0.326 ± 0.114 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.046 ± 0.002 | 0.046 ± 0.002 | unsupported | 0.120 ± 0.031 | 0.206 ± 0.010 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.785 ± 0.021 | 0.812 ± 0.063 | unsupported | 1.380 ± 0.025 | 2.375 ± 0.104 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.030 ± 0.001 | 0.030 ± 0.002 | unsupported | 0.074 ± 0.004 | 0.150 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.348 ± 0.004 | 0.375 ± 0.014 | unsupported | 0.577 ± 0.011 | 1.091 ± 0.038 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.148 ± 0.006 | 0.156 ± 0.005 | unsupported | 0.212 ± 0.004 | 0.169 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 2.497 ± 0.041 | 2.439 ± 0.063 | unsupported | 3.630 ± 0.110 | 1.672 ± 0.109 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.070 ± 0.002 | 0.072 ± 0.003 | unsupported | 0.099 ± 0.013 | 0.122 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 1.027 ± 0.023 | 1.021 ± 0.178 | unsupported | 1.403 ± 0.031 | 0.910 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.097 ± 0.004 | 0.112 ± 0.005 | unsupported | 0.146 ± 0.001 | 0.193 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 1.379 ± 0.032 | 1.394 ± 0.048 | unsupported | 1.046 ± 0.004 | 2.513 ± 0.114 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.128 ± 0.004 | 0.163 ± 0.012 | unsupported | 0.069 ± 0.002 | 0.182 ± 0.007 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.881 ± 0.034 | 0.898 ± 0.030 | unsupported | 0.438 ± 0.002 | 1.513 ± 0.057 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.118 ± 0.005 | 0.122 ± 0.005 | unsupported | 0.113 ± 0.003 | 0.281 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.894 ± 0.038 | 2.039 ± 0.133 | unsupported | 1.133 ± 0.013 | 3.984 ± 0.087 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.153 ± 0.003 | 0.179 ± 0.003 | unsupported | 0.061 ± 0.002 | 0.278 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 1.093 ± 0.048 | 1.114 ± 0.073 | unsupported | 0.509 ± 0.011 | 2.536 ± 0.294 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.145 ± 0.003 | 0.165 ± 0.009 | unsupported | unsupported | 0.291 ± 0.025 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 2.614 ± 0.128 | 2.630 ± 0.129 | unsupported | unsupported | 4.888 ± 0.112 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.184 ± 0.004 | 0.220 ± 0.005 | unsupported | unsupported | 0.319 ± 0.018 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 1.443 ± 0.045 | 1.473 ± 0.042 | unsupported | unsupported | 2.836 ± 0.205 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.013 ± 0.000 | 0.016 ± 0.000 | unsupported | 0.014 ± 0.000 | 0.062 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.164 ± 0.002 | 0.171 ± 0.002 | unsupported | 0.149 ± 0.003 | 0.351 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.020 ± 0.001 | 0.026 ± 0.002 | unsupported | 0.014 ± 0.001 | 0.044 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.113 ± 0.001 | 0.139 ± 0.006 | unsupported | 0.088 ± 0.003 | 0.229 ± 0.015 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.059 ± 0.002 | 0.064 ± 0.004 | unsupported | 0.116 ± 0.002 | 0.156 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.807 ± 0.016 | 0.834 ± 0.014 | unsupported | 1.369 ± 0.049 | 2.153 ± 0.037 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.069 ± 0.002 | 0.086 ± 0.020 | unsupported | 0.095 ± 0.001 | 0.146 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.469 ± 0.017 | 0.484 ± 0.008 | unsupported | 0.626 ± 0.027 | 1.418 ± 0.134 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.033 ± 0.003 | 0.034 ± 0.003 | unsupported | 0.078 ± 0.003 | 0.169 ± 0.023 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.589 ± 0.011 | 0.596 ± 0.015 | unsupported | 1.416 ± 0.052 | 1.539 ± 0.036 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.021 ± 0.002 | 0.021 ± 0.005 | unsupported | 0.066 ± 0.005 | 0.119 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.267 ± 0.011 | 0.276 ± 0.019 | unsupported | 0.558 ± 0.034 | 0.873 ± 0.034 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.034 ± 0.001 | 0.034 ± 0.001 | unsupported | 0.082 ± 0.001 | 0.177 ± 0.012 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.599 ± 0.011 | 0.603 ± 0.011 | unsupported | 1.417 ± 0.031 | 1.634 ± 0.107 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.021 ± 0.001 | 0.026 ± 0.003 | unsupported | 0.065 ± 0.006 | 0.117 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.275 ± 0.015 | 0.281 ± 0.006 | unsupported | 0.579 ± 0.030 | 1.092 ± 0.216 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.107 ± 0.003 | 0.132 ± 0.012 | unsupported | 0.104 ± 0.001 | 0.276 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 1.917 ± 0.148 | 1.926 ± 0.054 | unsupported | 1.027 ± 0.023 | 3.739 ± 0.181 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.146 ± 0.004 | 0.173 ± 0.010 | unsupported | 0.059 ± 0.002 | 0.268 ± 0.011 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 1.122 ± 0.135 | 1.132 ± 0.080 | unsupported | 0.412 ± 0.003 | 2.304 ± 0.117 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.102 ± 0.000 | 0.103 ± 0.003 | unsupported | 0.165 ± 0.001 | 0.291 ± 0.007 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.771 ± 0.006 | 1.686 ± 0.013 | unsupported | 2.761 ± 0.041 | 3.737 ± 0.113 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.060 ± 0.002 | 0.062 ± 0.029 | unsupported | 0.120 ± 0.007 | 0.181 ± 0.019 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.845 ± 0.009 | 0.865 ± 0.025 | unsupported | 1.148 ± 0.078 | 1.965 ± 0.146 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.893 ± 0.023 | 1.480 ± 0.018 | unsupported | 0.316 ± 0.003 | 0.161 ± 0.021 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 17.168 ± 0.199 | 28.804 ± 0.365 | unsupported | 6.435 ± 0.045 | 1.865 ± 0.123 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.807 ± 0.004 | 1.521 ± 0.024 | unsupported | 0.232 ± 0.010 | 0.128 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 11.321 ± 0.122 | 23.879 ± 0.297 | unsupported | 2.742 ± 0.122 | 0.990 ± 0.199 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 57.105 ± 1.106 | - | unsupported | 56.081 ± 0.694 | - | 58.350 ± 0.758 | 151.334 ± 0.283 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 26.591 ± 0.238 | - | unsupported | 26.456 ± 0.436 | - | 56.219 ± 0.424 | 54.913 ± 2.265 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 41.013 ± 0.442 | - | unsupported | 38.516 ± 0.631 | - | 39.816 ± 0.549 | 41.752 ± 0.545 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 18.686 ± 0.226 | - | unsupported | 17.629 ± 0.287 | - | 40.006 ± 0.540 | 16.890 ± 0.442 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 22.782 ± 0.138 | - | unsupported | 38.484 ± 0.438 | - | 22.020 ± 0.136 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 18.689 ± 0.330 | - | unsupported | 17.508 ± 0.319 | - | 22.778 ± 0.045 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 55.784 ± 0.942 | - | unsupported | 56.074 ± 0.402 | - | 55.750 ± 0.748 | 171.604 ± 0.493 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 26.070 ± 0.340 | - | unsupported | 26.503 ± 0.169 | - | 56.068 ± 0.780 | 59.166 ± 2.281 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 30.552 ± 0.233 | - | unsupported | 27.206 ± 0.477 | - | 30.221 ± 0.986 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 18.654 ± 0.611 | - | unsupported | 13.851 ± 0.071 | - | 15.923 ± 0.124 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 30.625 ± 0.438 | - | unsupported | 26.993 ± 0.504 | - | 29.363 ± 0.222 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 18.848 ± 0.716 | - | unsupported | 14.030 ± 0.170 | - | 15.711 ± 0.132 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 56.752 ± 0.575 | - | unsupported | 56.642 ± 0.941 | - | 58.286 ± 0.617 | 151.213 ± 0.249 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 26.867 ± 0.421 | - | unsupported | 26.646 ± 0.201 | - | 58.559 ± 1.048 | 54.875 ± 0.553 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 40.048 ± 1.024 | - | unsupported | 38.695 ± 0.419 | - | 38.711 ± 0.275 | 72.669 ± 0.423 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 18.954 ± 0.405 | - | unsupported | 17.416 ± 0.060 | - | 38.077 ± 0.584 | 30.597 ± 0.616 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.471 ± 0.015 | unsupported | unsupported | 0.564 ± 0.013 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 7.746 ± 0.237 | unsupported | unsupported | 9.143 ± 0.114 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.573 ± 0.006 | unsupported | unsupported | 0.510 ± 0.021 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 5.894 ± 0.090 | unsupported | unsupported | 4.935 ± 0.099 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 56.831 ± 0.293 | - | unsupported | 56.823 ± 0.726 | - | 58.362 ± 0.421 | 151.465 ± 0.435 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 26.609 ± 0.217 | - | unsupported | 26.555 ± 1.551 | - | 58.269 ± 0.906 | 54.924 ± 3.788 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 94.519 ± 1.484 | - | 0.001 ± 0.000 | 92.620 ± 0.413 | 88.652 ± 0.889 | 105.215 ± 0.591 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 42.111 ± 0.168 | - | 0.002 ± 0.000 | 32.253 ± 0.311 | 49.229 ± 1.124 | 106.941 ± 3.083 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 67.537 ± 0.613 | - | 67.562 ± 0.669 | 60.180 ± 1.035 | 68.773 ± 2.661 | 68.401 ± 0.586 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 26.366 ± 0.669 | - | 26.296 ± 0.947 | 23.058 ± 0.379 | 35.749 ± 0.671 | 68.599 ± 2.258 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 179.287 ± 0.699 | - | 180.943 ± 0.554 | 177.730 ± 2.014 | 181.007 ± 4.283 | 189.827 ± 0.717 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 66.885 ± 0.977 | - | 66.946 ± 1.400 | 65.378 ± 0.611 | 100.985 ± 5.793 | 198.614 ± 2.738 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 49.902 ± 0.171 | - | 49.257 ± 0.264 | 64.466 ± 0.895 | 61.673 ± 0.687 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 19.503 ± 0.595 | - | 19.286 ± 0.101 | 25.616 ± 0.701 | 32.163 ± 1.169 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 138.386 ± 2.294 | - | 0.001 ± 0.000 | 102.790 ± 2.700 | 123.673 ± 3.498 | 147.833 ± 3.127 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 39.005 ± 1.396 | - | 0.002 ± 0.000 | 37.291 ± 0.924 | 53.845 ± 6.764 | 148.377 ± 3.615 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 103.340 ± 5.848 | - | 0.001 ± 0.000 | 74.374 ± 1.300 | 82.353 ± 0.579 | 218.053 ± 13.950 | 102.292 ± 0.869 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 36.892 ± 0.369 | - | 0.002 ± 0.000 | 71.814 ± 0.962 | 43.400 ± 0.483 | 205.458 ± 2.322 | 46.645 ± 10.662 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 49.674 ± 0.371 | - | 48.732 ± 0.382 | 56.479 ± 1.212 | 51.299 ± 0.826 | 78.788 ± 0.269 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 20.824 ± 0.304 | - | 20.457 ± 0.375 | 22.319 ± 1.198 | 27.947 ± 1.790 | 80.066 ± 1.039 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 49.589 ± 0.299 | - | 49.253 ± 0.904 | 54.046 ± 1.058 | 51.395 ± 1.372 | 79.095 ± 0.360 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 20.695 ± 0.196 | - | 20.582 ± 0.362 | 20.512 ± 0.688 | 27.709 ± 0.260 | 80.588 ± 7.833 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.120057 | 507503.56 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.173371 | 323335.69 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.497027 | 343564.19 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 3.772399 | 235774.94 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 4.347957 | 271747.31 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 4.965969 | 310373.06 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 37.683130 | 2355195.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 37.957439 | 2372339.94 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 11.478746 | 717421.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 11.841244 | 740077.75 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 14.723662 | 920228.88 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 6.806345 | 425396.56 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 6.832167 | 427010.44 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 7.241700 | 452606.25 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 160.806307 | 10050394.19 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 125.245327 | 7827832.94 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 101.606635 | 6350414.69 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 109.256579 | 6828536.19 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 28.687731 | 1792983.19 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.343970 | 333998.12 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.971223 | 498201.44 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.728986 | 545561.62 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 185.911059 | 11619441.19 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 96.549390 | 6034336.88 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 88.590588 | 5536911.75 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 94.301007 | 5893812.94 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 21.771527 | 1360720.44 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 24.388739 | 1524296.19 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 441.220495 | 27576280.94 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 472.427936 | 29526746.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 24.472931 | 1529558.19 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 24.566021 | 1535376.31 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 310.636784 | 19414799.00 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 311.536109 | 19471006.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 19.941603 | 1246350.19 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 21.250097 | 1328131.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 439.368570 | 27460535.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 457.987076 | 28624192.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 23.763347 | 1485209.19 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 23.364399 | 1460274.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 283.954347 | 17747146.69 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 297.281822 | 18580113.88 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.346833 | 36669.27 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.411942 | 100186.59 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.900723 | 92198.80 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.966722 | 93230.03 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.799522 | 599940.25 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.035054 | 754381.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.248909 | 1656113.62 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 12.234136 | 1529267.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.120694 | 111260.84 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.790931 | 59233.30 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.347232 | 52300.50 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.470288 | 54223.25 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.608057 | 326007.12 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.086092 | 385761.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.408722 | 676090.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.484027 | 685503.38 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.161087 | 205641.98 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.702322 | 120348.78 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.945471 | 46022.98 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.937952 | 45905.50 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.997489 | 2374686.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.039303 | 1379912.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.278139 | 784767.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.492838 | 811604.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.586155 | 149783.67 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.759634 | 74369.28 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.890282 | 29535.66 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.931190 | 30174.84 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.728202 | 1091025.25 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.619452 | 577431.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.785175 | 348146.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.996392 | 374549.00 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.800864 | 168763.50 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.552972 | 211765.19 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.473374 | 148021.47 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.989335 | 156083.36 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.378022 | 1672252.75 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 29.036818 | 3629602.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 19.977810 | 2497226.25 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 19.508013 | 2438501.62 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.833184 | 122393.50 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.329918 | 98904.97 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.496467 | 70257.30 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.615587 | 72118.55 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.282591 | 910323.88 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.221468 | 1402683.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.218680 | 1027335.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.170650 | 1021331.25 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.338798 | 192793.72 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.353636 | 146150.56 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.218744 | 97167.88 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.174200 | 112096.88 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.100497 | 2512562.12 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.368003 | 1046000.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.032491 | 1379061.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.149022 | 1393627.75 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.637692 | 181838.94 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.428636 | 69197.44 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.166985 | 127609.14 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 10.405169 | 162580.77 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.105031 | 1513128.88 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.502126 | 437765.75 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.050684 | 881335.50 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.185211 | 898151.38 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.958859 | 280607.17 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.225740 | 112902.19 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.531519 | 117679.98 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.839923 | 122498.80 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 31.874235 | 3984279.38 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.060708 | 1132588.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.155438 | 1894429.75 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 16.312159 | 2039019.88 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.769975 | 277655.86 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.913645 | 61150.70 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.823198 | 153487.47 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.484258 | 179441.53 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 20.290208 | 2536276.00 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.073220 | 509152.50 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.743179 | 1092897.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.912692 | 1114086.50 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 18.641044 | 291266.31 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 9.263994 | 144749.91 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 10.570008 | 165156.38 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 39.106966 | 4888370.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 20.913794 | 2614224.25 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 21.038695 | 2629836.88 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 20.447125 | 319486.33 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 11.752958 | 183639.97 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 14.100366 | 220318.22 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 22.689712 | 2836214.00 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 11.547554 | 1443444.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 11.780151 | 1472518.88 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.969294 | 62020.22 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.874320 | 13661.25 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.848795 | 13262.42 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.055744 | 16496.00 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.810997 | 351374.62 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.191321 | 148915.12 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 1.309685 | 163710.62 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 1.364298 | 170537.25 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.845729 | 44464.52 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.911946 | 14249.16 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.268971 | 19827.67 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.652827 | 25825.42 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.831868 | 228983.50 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.706856 | 88357.00 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.907834 | 113479.25 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.108388 | 138548.50 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.990983 | 156109.11 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.445801 | 116340.64 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.768225 | 58878.52 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.101249 | 64082.02 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.224227 | 2153028.38 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.955375 | 1369421.88 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.458865 | 807358.12 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.668483 | 833560.38 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.326855 | 145732.11 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.098502 | 95289.09 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.433371 | 69271.42 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.521968 | 86280.75 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.344823 | 1418102.88 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.008512 | 626064.00 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.750775 | 468846.88 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.872135 | 484016.88 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.819053 | 169047.70 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.980958 | 77827.47 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.117747 | 33089.80 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.172408 | 33943.88 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.310304 | 1538788.00 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.329015 | 1416126.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.709918 | 588739.75 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.766288 | 595786.00 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.624354 | 119130.53 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.202373 | 65662.08 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.372759 | 21449.36 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.375780 | 21496.56 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.984481 | 873060.12 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.463776 | 557972.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.133729 | 266716.12 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.211049 | 276381.12 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.350491 | 177351.42 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.254797 | 82106.20 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.193744 | 34277.25 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.186048 | 34157.00 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.074716 | 1634339.50 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.338103 | 1417262.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.794150 | 599268.75 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.820657 | 602582.12 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.496338 | 117130.28 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.152467 | 64882.30 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.339478 | 20929.34 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.676342 | 26192.84 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.732714 | 1091589.25 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.628858 | 578607.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.201686 | 275210.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.248969 | 281121.12 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.685435 | 276334.92 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.646611 | 103853.30 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.850511 | 107039.23 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.469766 | 132340.09 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 29.912308 | 3739038.50 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 8.212653 | 1026581.62 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 15.336664 | 1917083.00 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 15.409997 | 1926249.62 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 17.156464 | 268069.75 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.745279 | 58519.98 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.352574 | 146133.97 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.097825 | 173403.52 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 18.430897 | 2303862.12 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.298499 | 412312.38 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.979632 | 1122454.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.054879 | 1131859.88 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 18.638069 | 291219.83 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.561007 | 165015.73 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.534261 | 102097.83 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.616355 | 103380.55 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 29.892364 | 3736545.50 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 22.087546 | 2760943.25 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 14.165923 | 1770740.38 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.491001 | 1686375.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.613352 | 181458.62 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.688921 | 120139.39 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.864438 | 60381.84 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.958240 | 61847.50 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.717189 | 1964648.62 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.180746 | 1147593.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.756207 | 844525.88 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.918607 | 864825.88 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.323647 | 161306.98 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 20.254298 | 316473.41 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 57.163786 | 893184.16 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 94.690214 | 1479534.59 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.919166 | 1864895.75 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 51.481758 | 6435219.75 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 137.343211 | 17167901.38 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 230.434814 | 28804351.75 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.221565 | 128461.95 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.823033 | 231609.89 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 51.633856 | 806779.00 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 97.337729 | 1520902.02 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.916329 | 989541.12 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 21.932108 | 2741513.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 90.564271 | 11320533.88 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 191.033396 | 23879174.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 9.017501 | 563593.81 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 7.534374 | 470898.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 146.294812 | 9143425.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 123.937912 | 7746119.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.163778 | 510236.13 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 9.167863 | 572991.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 78.962900 | 4935181.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 94.309636 | 5894352.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.027258 | 1703.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002348 | 146.75 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.027312 | 1707.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002294 | 143.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000602 | 37.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.025884 | 1617.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006167 | 385.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000293 | 18.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.024679 | 1542.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006310 | 394.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000417 | 26.06 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.027481 | 1717.56 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.004231 | 264.44 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000506 | 31.63 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.026555 | 1659.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.004904 | 306.50 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000128 | 8.00 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.024257 | 1516.06 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003270 | 204.38 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000280 | 17.50 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.022356 | 1397.25 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003158 | 197.38 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 54.523 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 54.523 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 42.516 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 42.516 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 13.970 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 13.970 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 13.970 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `jax-cpu` is 11.3x faster than the slowest successful cell (`pytorch-cpu`, 13.477 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 13.477 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 13.477 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 8.100 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 7.653 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 7.653 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6801.3x faster than the slowest successful cell (`julia-base`, 9.093 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4045.3x faster than the slowest successful cell (`julia-base`, 8.714 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`jax-cpu`, 0.040 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`jax-cpu`, 11.647 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.9x faster than the slowest successful cell (`jax-cpu`, 11.647 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/triangular_solve` (f64, threads=4, shape=`4096x4096,rhs=64`): `pytorch-cpu` is 13.3x faster than the slowest successful cell (`jax-cpu`, 143.788 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 15.4x faster than the slowest successful cell (`tenferro-eager`, 28.804 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 11.8x faster than the slowest successful cell (`tenferro-eager`, 1.521 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 24.1x faster than the slowest successful cell (`tenferro-eager`, 23.879 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 84104.7x faster than the slowest successful cell (`julia-base`, 105.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 50562.9x faster than the slowest successful cell (`julia-base`, 106.941 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 107281.0x faster than the slowest successful cell (`julia-base`, 147.833 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 70254.1x faster than the slowest successful cell (`julia-base`, 148.377 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 169164.1x faster than the slowest successful cell (`julia-base`, 218.053 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 104665.5x faster than the slowest successful cell (`julia-base`, 205.458 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 42.6x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 85.7x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 66.1x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 51.9x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 189.5x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 77.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12542.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 125.4x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 7785.1 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 19.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 214576.7 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2145.8x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 126919.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 317.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194800.8 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1948.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 127100.1 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 317.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 104125.5 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1041.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 68373.8 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 170.9x faster than the bound.
