# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261212_184725/run.yaml`
- Timestamp: `2026-12-12T18:47:25.606811+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261212_184725`.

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261212_184725/cpu_public_api_t1_20261212_184725.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261212_184725/cpu_public_api_t4_20261212_184725.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 2.964 ± 0.004 | - | 2.976 ± 0.047 | 3.746 ± 0.056 | 3.585 ± 0.045 | 3.692 ± 0.065 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 1.951 ± 0.015 | - | 2.014 ± 0.018 | 1.903 ± 0.016 | 2.622 ± 0.063 | 4.921 ± 2.394 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 107.076 ± 4.845 | - | 105.715 ± 3.640 | 101.069 ± 1.903 | 103.751 ± 5.483 | 115.578 ± 6.453 | 123.602 ± 9.135 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 37.333 ± 1.863 | - | 36.378 ± 3.445 | 35.803 ± 0.349 | 52.747 ± 5.188 | 116.280 ± 5.016 | 54.503 ± 13.392 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 91.316 ± 1.139 | - | 99.055 ± 2.764 | 83.476 ± 3.175 | 75.712 ± 2.240 | 119.605 ± 4.168 | 127.504 ± 6.361 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 33.848 ± 0.563 | - | 33.217 ± 0.676 | 26.450 ± 3.310 | 40.810 ± 1.768 | 101.186 ± 2.903 | 45.854 ± 0.538 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 38.047 ± 0.193 | - | 37.960 ± 0.142 | 40.076 ± 0.110 | 57.521 ± 0.178 | 43.258 ± 0.164 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 19.851 ± 0.056 | - | 19.777 ± 0.168 | 25.979 ± 0.127 | 25.743 ± 0.193 | 21.047 ± 16.908 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 37.958 ± 0.156 | - | unsupported | 40.552 ± 0.063 | 58.157 ± 0.363 | 46.866 ± 5.251 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 19.832 ± 0.122 | - | unsupported | 26.412 ± 0.097 | 27.019 ± 1.253 | 24.193 ± 3.678 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 6.037 ± 0.031 | - | 6.028 ± 0.012 | 9.557 ± 0.013 | 9.779 ± 0.055 | 9.549 ± 0.101 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 8.177 ± 0.046 | - | 8.225 ± 0.038 | 11.755 ± 0.042 | 14.737 ± 0.041 | 14.678 ± 0.029 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 56.108 ± 0.305 | - | 56.450 ± 0.442 | 93.076 ± 2.160 | 83.617 ± 0.757 | 64.903 ± 10.423 | 64.281 ± 2.156 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 25.865 ± 0.033 | - | 25.889 ± 0.448 | 36.989 ± 0.293 | 41.600 ± 0.296 | 63.299 ± 9.775 | 29.744 ± 1.475 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 93.907 ± 0.307 | - | 91.688 ± 0.528 | 125.659 ± 0.814 | 141.278 ± 1.768 | 113.582 ± 1.223 | 118.892 ± 11.195 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 38.890 ± 0.550 | - | 38.843 ± 0.365 | 52.901 ± 1.157 | 58.876 ± 1.346 | 112.572 ± 1.699 | 51.152 ± 8.557 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 60.384 ± 0.893 | - | 61.562 ± 3.074 | 59.657 ± 1.912 | 64.274 ± 2.733 | 65.828 ± 0.956 | 72.261 ± 4.493 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 20.789 ± 0.423 | - | 20.502 ± 0.205 | 21.075 ± 0.623 | 31.859 ± 0.381 | 67.110 ± 3.195 | 30.507 ± 10.194 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.376 ± 0.038 | - | 15.583 ± 0.047 | 18.275 ± 0.055 | 16.740 ± 1.053 | 3.476 ± 0.012 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.186 ± 0.018 | - | 8.382 ± 0.026 | 9.075 ± 0.054 | 3.054 ± 0.129 | 3.468 ± 0.018 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 6.026 ± 0.027 | - | 5.962 ± 0.027 | 7.650 ± 0.025 | 6.652 ± 0.083 | 8.141 ± 0.101 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 3.616 ± 0.033 | - | 3.650 ± 0.019 | 4.963 ± 0.025 | 6.381 ± 0.042 | 6.503 ± 1.172 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 3.666 ± 0.013 | - | 3.745 ± 0.063 | 4.784 ± 0.029 | 4.545 ± 0.038 | 4.270 ± 0.029 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 2.646 ± 0.036 | - | 2.587 ± 0.042 | 2.940 ± 0.028 | 3.359 ± 0.057 | 3.022 ± 0.333 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 4.997 ± 0.048 | - | 4.998 ± 0.047 | 6.373 ± 0.131 | 4.395 ± 0.042 | 4.381 ± 0.070 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 5.059 ± 0.039 | - | 5.009 ± 0.045 | 5.117 ± 0.030 | 5.448 ± 0.019 | 6.287 ± 0.798 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 37.986 ± 0.155 | - | 38.048 ± 0.182 | 40.276 ± 0.143 | 57.981 ± 0.223 | 41.194 ± 0.161 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 19.833 ± 0.037 | - | 19.876 ± 0.069 | 25.681 ± 0.102 | 25.660 ± 0.251 | 20.487 ± 0.574 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 39.526 ± 0.066 | - | unsupported | 44.742 ± 0.258 | 46.005 ± 0.372 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 19.227 ± 0.550 | - | unsupported | 22.964 ± 0.148 | 26.744 ± 0.560 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 102.107 ± 9.480 | - | 106.409 ± 5.775 | 102.125 ± 3.492 | 108.151 ± 4.948 | 116.671 ± 19.475 | 149.752 ± 6.356 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 36.743 ± 2.843 | - | 36.461 ± 2.369 | 36.348 ± 3.903 | 59.250 ± 3.448 | 113.796 ± 2.015 | 64.013 ± 4.428 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 118.402 ± 5.298 | - | 118.185 ± 6.559 | 123.474 ± 3.351 | 119.541 ± 3.555 | 134.157 ± 11.054 | 181.679 ± 14.273 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 40.193 ± 0.238 | - | 40.233 ± 0.573 | 45.648 ± 1.831 | 63.999 ± 3.633 | 131.958 ± 6.772 | 71.283 ± 3.297 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 14.200 ± 0.226 | - | 42.355 ± 8.181 | 55.114 ± 1.345 | 43.768 ± 0.320 | 63.524 ± 7.179 | 70.507 ± 8.487 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 8.012 ± 0.075 | - | 18.931 ± 0.487 | 25.130 ± 1.348 | 23.563 ± 0.125 | 62.795 ± 6.530 | 27.220 ± 10.099 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 8.203 ± 0.036 | - | 8.655 ± 0.088 | 31.038 ± 1.495 | 33.921 ± 0.224 | 32.719 ± 8.974 | 44.191 ± 5.480 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 6.639 ± 0.052 | - | 6.941 ± 0.159 | 11.184 ± 0.302 | 17.507 ± 0.727 | 32.567 ± 9.037 | 17.042 ± 14.913 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 17.734 ± 0.119 | - | 17.754 ± 0.711 | 41.963 ± 0.584 | 40.213 ± 0.411 | 18.870 ± 0.059 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 15.766 ± 0.110 | - | 15.820 ± 0.135 | 17.323 ± 0.242 | 22.303 ± 0.388 | 19.242 ± 0.079 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 13.419 ± 0.071 | - | 13.617 ± 0.021 | 49.789 ± 1.696 | 92.613 ± 0.481 | 52.010 ± 7.653 | 62.341 ± 6.095 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 5.904 ± 0.030 | - | 6.017 ± 0.035 | 19.209 ± 0.756 | 47.316 ± 0.153 | 52.049 ± 13.043 | 25.418 ± 15.639 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 119.518 ± 6.247 | - | 118.492 ± 7.279 | 108.625 ± 3.415 | 128.917 ± 3.362 | 133.555 ± 4.821 | 172.795 ± 7.619 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 40.274 ± 0.457 | - | 39.862 ± 0.499 | 39.520 ± 0.893 | 65.720 ± 2.594 | 127.909 ± 0.656 | 71.209 ± 9.930 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 7.980 ± 0.012 | - | 8.064 ± 0.008 | 39.824 ± 1.607 | 31.642 ± 0.466 | 49.205 ± 11.741 | 53.794 ± 10.311 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 3.857 ± 0.019 | - | 3.950 ± 0.027 | 14.638 ± 0.657 | 16.172 ± 0.326 | 51.293 ± 13.114 | 22.271 ± 17.626 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 11.064 ± 0.030 | - | 10.862 ± 0.033 | 21.718 ± 0.986 | 20.001 ± 0.458 | 29.487 ± 7.019 | 32.722 ± 9.671 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 4.639 ± 0.020 | - | 4.688 ± 0.120 | 7.409 ± 0.161 | 10.210 ± 0.136 | 29.930 ± 1.329 | 12.719 ± 10.586 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 13.797 ± 0.045 | - | 13.987 ± 0.047 | 41.771 ± 0.380 | 54.798 ± 1.438 | 62.492 ± 9.359 | 67.300 ± 12.695 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 6.888 ± 0.045 | - | 6.894 ± 0.030 | 15.924 ± 2.051 | 27.467 ± 0.137 | 61.344 ± 10.376 | 34.162 ± 51.781 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 7.031 ± 0.017 | - | 7.003 ± 0.152 | 18.598 ± 1.014 | 30.253 ± 0.631 | 35.773 ± 8.605 | 36.963 ± 7.793 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 3.424 ± 0.015 | - | 3.434 ± 0.010 | 6.998 ± 0.108 | 15.783 ± 0.270 | 36.224 ± 9.029 | 15.502 ± 10.701 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.169 ± 0.006 | 0.181 ± 0.004 | unsupported | unsupported | 0.399 ± 0.007 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.221 ± 0.015 | 0.238 ± 0.010 | unsupported | unsupported | 0.289 ± 0.026 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 118.449 ± 4.781 | - | 120.978 ± 7.793 | 116.552 ± 1.523 | 115.334 ± 5.369 | 133.305 ± 2.207 | 179.471 ± 7.476 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 39.402 ± 0.170 | - | 38.472 ± 0.093 | 41.783 ± 1.763 | 63.616 ± 5.050 | 130.319 ± 2.057 | 73.254 ± 3.264 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 118.701 ± 5.361 | - | 120.659 ± 7.045 | 117.106 ± 1.473 | 115.953 ± 2.042 | 132.753 ± 6.961 | 179.873 ± 1.014 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 39.094 ± 0.555 | - | 38.870 ± 0.370 | 39.963 ± 1.153 | 63.272 ± 3.279 | 130.549 ± 3.224 | 70.322 ± 2.623 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 113.405 ± 7.016 | - | 118.056 ± 7.097 | 110.309 ± 3.038 | 124.309 ± 4.070 | 132.869 ± 6.955 | 176.881 ± 3.408 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 40.374 ± 0.314 | - | 39.905 ± 0.484 | 40.048 ± 0.932 | 65.675 ± 1.960 | 128.332 ± 0.650 | 71.640 ± 1.617 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 104.760 ± 5.808 | - | 102.405 ± 0.696 | 101.604 ± 1.136 | 105.046 ± 7.857 | 117.561 ± 24.147 | 154.555 ± 4.412 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 36.428 ± 3.280 | - | 36.165 ± 0.873 | 36.737 ± 1.922 | 58.073 ± 5.334 | 119.537 ± 19.389 | 64.417 ± 2.688 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 44.121 ± 0.264 | - | 43.729 ± 0.169 | 34.013 ± 0.729 | 57.948 ± 0.197 | 108.189 ± 1.644 | 96.886 ± 16.726 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 20.235 ± 0.403 | - | 20.371 ± 0.341 | 12.795 ± 2.519 | 29.738 ± 0.139 | 107.437 ± 1.437 | 37.186 ± 16.111 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 11.236 ± 0.094 | - | 11.294 ± 0.056 | 8.437 ± 0.056 | 37.663 ± 0.052 | 8.340 ± 0.110 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.409 ± 0.286 | - | 7.278 ± 0.361 | 7.506 ± 0.160 | 18.944 ± 0.018 | 8.344 ± 0.057 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.495 ± 0.156 | - | 1.646 ± 0.617 | 22.512 ± 0.069 | 2.138 ± 0.014 | 0.944 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.700 ± 0.013 | - | 0.704 ± 0.015 | 9.773 ± 0.207 | 1.156 ± 0.022 | 0.935 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.794 ± 0.041 | - | 1.767 ± 0.027 | 4.647 ± 0.019 | 3.426 ± 0.012 | 1.084 ± 0.343 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.122 ± 0.035 | - | 1.119 ± 0.050 | 2.358 ± 0.033 | 2.555 ± 0.564 | 1.077 ± 0.462 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 11.088 ± 0.047 | - | 11.115 ± 0.180 | 8.443 ± 0.108 | 37.679 ± 0.088 | 8.784 ± 0.222 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 7.191 ± 0.103 | - | 7.289 ± 0.147 | 7.479 ± 3.687 | 18.961 ± 0.041 | 8.321 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.444 ± 0.013 | - | 1.442 ± 0.014 | 22.307 ± 0.077 | 2.132 ± 0.018 | 0.939 ± 0.031 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.691 ± 0.022 | - | 0.696 ± 0.016 | 9.884 ± 0.289 | 1.149 ± 0.050 | 0.954 ± 0.027 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 10.646 ± 3.178 | - | 10.004 ± 1.457 | 13.951 ± 0.082 | 13.519 ± 0.047 | 7.555 ± 0.111 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 4.622 ± 0.038 | - | 4.869 ± 0.085 | 7.047 ± 0.148 | 9.990 ± 3.229 | 7.520 ± 0.185 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 8.070 ± 0.075 | - | 8.177 ± 0.102 | 8.326 ± 0.070 | 27.516 ± 0.136 | 8.345 ± 0.265 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 7.701 ± 0.081 | - | 7.899 ± 0.063 | 7.788 ± 0.133 | 14.103 ± 0.028 | 8.453 ± 0.200 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.666 ± 0.021 | - | 0.692 ± 0.135 | 2.387 ± 0.090 | 1.714 ± 0.009 | 0.699 ± 0.069 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.485 ± 0.210 | - | 0.419 ± 0.074 | 0.991 ± 0.027 | 0.961 ± 0.041 | 0.658 ± 0.013 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.524 ± 0.202 | - | 1.507 ± 0.218 | 0.667 ± 0.017 | 1.096 ± 0.011 | 0.916 ± 0.097 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.887 ± 0.074 | - | 0.870 ± 0.055 | 0.287 ± 0.014 | 0.677 ± 0.104 | 0.874 ± 0.096 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 9.883 ± 0.436 | - | 9.630 ± 0.193 | 8.249 ± 0.129 | 27.400 ± 0.047 | 8.155 ± 0.080 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.814 ± 0.127 | - | 7.890 ± 0.246 | 7.615 ± 0.140 | 13.934 ± 0.023 | 8.202 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.692 ± 0.106 | - | 0.701 ± 0.098 | 2.533 ± 0.146 | 1.701 ± 0.011 | 0.667 ± 0.080 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.461 ± 0.112 | - | 0.346 ± 0.103 | 1.012 ± 0.049 | 0.940 ± 0.043 | 0.737 ± 0.061 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.489 ± 0.197 | - | 1.560 ± 0.200 | 0.666 ± 0.022 | 1.103 ± 0.018 | 0.828 ± 0.052 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.815 ± 0.084 | - | 0.904 ± 0.049 | 0.272 ± 0.048 | 0.660 ± 0.130 | 0.955 ± 0.045 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.671 ± 0.009 | 0.671 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.322 ± 0.027 | 0.313 ± 0.007 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 34.179 ± 0.274 | - | 31.245 ± 0.159 | 50.417 ± 0.700 | 59.095 ± 1.725 | 55.379 ± 14.678 | 61.678 ± 7.041 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 15.009 ± 0.058 | - | 13.941 ± 0.073 | 18.243 ± 0.731 | 31.790 ± 0.674 | 56.125 ± 13.026 | 29.971 ± 9.065 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 112.027 ± 1.491 | - | 115.887 ± 8.474 | 118.115 ± 0.898 | 200.709 ± 13.154 | 225.905 ± 7.752 | 229.129 ± 6.106 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 36.883 ± 1.045 | - | 36.791 ± 0.318 | 37.715 ± 1.478 | 84.188 ± 0.653 | 223.510 ± 0.575 | 92.572 ± 4.854 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 121.007 ± 4.907 | - | 119.275 ± 7.065 | 132.588 ± 5.040 | 142.259 ± 1.242 | 134.714 ± 1.569 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 41.391 ± 1.432 | - | 40.708 ± 0.195 | 44.780 ± 1.026 | 77.877 ± 3.022 | 134.005 ± 19.765 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 110.383 ± 5.943 | - | 108.370 ± 6.380 | 106.957 ± 4.218 | 99.199 ± 2.393 | 120.186 ± 23.550 | 157.435 ± 1.497 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 35.028 ± 0.190 | - | 35.261 ± 1.871 | 37.441 ± 1.489 | 57.423 ± 4.319 | 116.328 ± 25.549 | 65.532 ± 8.378 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 10.810 ± 0.031 | - | 11.032 ± 0.052 | 52.242 ± 1.531 | 93.281 ± 0.347 | 50.914 ± 14.003 | 54.953 ± 7.228 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 5.004 ± 0.014 | - | 5.109 ± 0.015 | 20.023 ± 1.309 | 47.235 ± 0.516 | 57.406 ± 7.411 | 34.024 ± 11.669 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 103.904 ± 0.550 | - | 107.095 ± 8.024 | 152.688 ± 0.618 | 111.138 ± 0.780 | 174.857 ± 5.057 | 181.363 ± 1.559 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 35.011 ± 0.448 | - | 35.034 ± 0.173 | 55.621 ± 2.863 | 58.103 ± 2.462 | 179.388 ± 7.980 | 71.330 ± 4.472 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 118.770 ± 4.846 | - | 117.793 ± 6.790 | 123.196 ± 2.605 | 124.632 ± 2.971 | 132.026 ± 8.011 | 179.976 ± 11.226 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 40.111 ± 0.471 | - | 39.594 ± 0.195 | 43.749 ± 6.081 | 64.474 ± 4.577 | 133.069 ± 8.955 | 70.979 ± 2.168 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 27.083 ± 0.059 | - | 27.341 ± 0.051 | 67.934 ± 1.344 | 31.345 ± 0.695 | 60.508 ± 10.514 | 65.817 ± 9.383 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 11.873 ± 0.020 | - | 11.928 ± 0.053 | 24.543 ± 0.548 | 16.028 ± 1.257 | 62.045 ± 12.428 | 26.671 ± 12.110 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 112.995 ± 7.083 | 113.216 ± 6.597 | unsupported | 136.985 ± 4.244 | 145.331 ± 0.876 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 41.023 ± 0.429 | 40.826 ± 2.557 | unsupported | 45.461 ± 1.470 | 71.338 ± 1.292 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.780 ± 0.045 | - | 0.782 ± 0.082 | 0.739 ± 0.078 | 0.760 ± 0.210 | 6.448 ± 3.553 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.329 ± 0.086 | - | 0.336 ± 0.110 | 0.278 ± 0.020 | 0.671 ± 0.078 | 6.082 ± 3.695 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.713 ± 0.070 | - | 0.748 ± 0.074 | 0.663 ± 0.023 | 0.694 ± 0.111 | 7.082 ± 4.198 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.423 ± 0.186 | - | 0.428 ± 0.124 | 0.300 ± 0.042 | 0.578 ± 0.155 | 1.306 ± 0.971 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.382 ± 0.207 | - | unsupported | 1.179 ± 0.149 | 0.993 ± 0.080 | 6.908 ± 3.810 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.627 ± 0.216 | - | unsupported | 0.741 ± 0.287 | 0.914 ± 0.166 | 6.380 ± 3.288 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.275 ± 0.016 | - | 0.332 ± 0.028 | 0.657 ± 0.020 | 0.248 ± 0.007 | 1.022 ± 0.116 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.287 ± 0.014 | - | 0.329 ± 0.009 | 0.314 ± 0.017 | 0.157 ± 0.007 | 1.142 ± 0.111 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.718 ± 0.067 | - | 0.789 ± 0.138 | 1.042 ± 0.090 | 0.924 ± 0.026 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.362 ± 0.087 | - | 0.458 ± 0.131 | 0.468 ± 0.052 | 0.560 ± 0.115 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.769 ± 0.021 | - | 0.750 ± 0.056 | 0.839 ± 0.072 | 0.883 ± 0.200 | 1.182 ± 11.795 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.304 ± 0.037 | - | 0.370 ± 0.179 | 0.345 ± 0.093 | 0.511 ± 0.161 | 6.740 ± 8.100 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.609 ± 0.015 | - | 0.661 ± 0.010 | 0.303 ± 0.009 | 0.286 ± 0.011 | 1.169 ± 0.105 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.854 ± 0.007 | - | 0.910 ± 0.009 | 0.364 ± 0.011 | 0.323 ± 0.235 | 1.188 ± 0.088 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.297 ± 0.014 | - | 0.002 ± 0.000 | 1.357 ± 0.031 | 1.274 ± 0.059 | 8.780 ± 1.979 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.791 ± 0.154 | - | 0.002 ± 0.000 | 0.826 ± 0.187 | 0.954 ± 0.134 | 8.721 ± 1.133 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.063 ± 0.000 | - | 0.065 ± 0.000 | 0.058 ± 0.001 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.112 ± 0.001 | - | 0.114 ± 0.000 | 0.081 ± 0.001 | 0.118 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.243 ± 0.010 | - | 0.216 ± 0.009 | 0.232 ± 0.001 | 0.254 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.042 ± 0.003 | - | 0.044 ± 0.000 | 0.115 ± 0.003 | 0.104 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.331 ± 0.009 | - | 0.293 ± 0.010 | 0.876 ± 0.007 | 0.593 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.031 ± 0.000 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.034 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.064 ± 0.000 | - | 0.094 ± 0.001 | 0.070 ± 0.000 | 0.060 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.112 ± 0.001 | - | 0.146 ± 0.001 | 0.100 ± 0.000 | 0.106 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.089 ± 0.000 | - | 0.085 ± 0.001 | 0.247 ± 0.012 | 0.259 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.064 ± 0.003 | - | 0.063 ± 0.000 | 0.142 ± 0.003 | 0.109 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.001 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.168 ± 0.001 | - | 0.180 ± 0.006 | 1.138 ± 0.018 | 1.990 ± 1.997 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | 0.046 ± 0.001 | 0.045 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.374 ± 0.020 | - | 0.376 ± 0.010 | 0.540 ± 0.009 | 0.636 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.791 ± 0.002 | - | 1.806 ± 0.010 | 1.714 ± 0.008 | 2.100 ± 0.159 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 5.680 ± 0.014 | - | 5.677 ± 0.030 | 5.188 ± 0.056 | 7.083 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.895 ± 0.007 | - | 1.903 ± 0.005 | 2.697 ± 0.007 | 2.117 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.085 ± 0.001 | - | 0.088 ± 0.000 | 0.094 ± 0.002 | 0.116 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.022 ± 0.001 | 0.046 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.026 ± 0.000 | 0.052 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 15.223 ± 0.042 | - | 15.234 ± 0.168 | 21.300 ± 0.136 | 17.015 ± 0.168 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.679 ± 0.020 | - | 0.680 ± 0.011 | 0.697 ± 0.009 | 0.750 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | 0.019 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.047 ± 0.001 | - | 0.048 ± 0.000 | 0.047 ± 0.001 | 0.081 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.178 ± 0.000 | - | 0.182 ± 0.004 | 0.801 ± 0.212 | 0.676 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.691 ± 0.009 | - | 0.698 ± 0.011 | 1.681 ± 0.009 | 2.023 ± 0.199 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.982 ± 0.004 | - | 1.989 ± 0.009 | 7.400 ± 0.019 | 5.097 ± 0.126 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.888 ± 0.009 | - | 1.913 ± 0.113 | 1.987 ± 0.070 | 2.993 ± 1.106 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.089 ± 0.003 | - | 0.113 ± 0.001 | 0.138 ± 0.007 | 0.136 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.025 ± 0.000 | 0.021 ± 0.001 | 0.050 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.013 ± 0.004 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | 0.032 ± 0.002 | 0.026 ± 0.001 | 0.059 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 5.955 ± 0.010 | - | 5.991 ± 0.031 | 15.512 ± 0.066 | 26.932 ± 7.988 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.274 ± 0.017 | - | 0.275 ± 0.011 | 1.047 ± 0.002 | 1.130 ± 2.348 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | 0.023 ± 0.000 | 0.018 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.047 ± 0.001 | - | 0.060 ± 0.002 | 0.047 ± 0.000 | 0.087 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.349 ± 0.010 | - | 0.357 ± 0.014 | 0.329 ± 0.008 | 0.290 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.588 ± 0.012 | - | 1.593 ± 0.005 | 1.483 ± 0.013 | 1.444 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.542 ± 0.004 | - | 5.549 ± 0.019 | 4.373 ± 0.005 | 5.038 ± 0.103 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.381 ± 0.011 | - | 1.463 ± 0.008 | 1.087 ± 0.010 | 1.125 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.071 ± 0.001 | - | 0.072 ± 0.001 | 0.067 ± 0.002 | 0.093 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.019 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.001 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.023 ± 0.001 | 0.031 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 11.015 ± 0.082 | - | 11.259 ± 2.002 | 8.500 ± 0.010 | 8.987 ± 0.590 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.558 ± 0.011 | - | 0.556 ± 0.014 | 0.486 ± 0.009 | 0.577 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.016 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.045 ± 0.000 | - | 0.047 ± 0.000 | 0.040 ± 0.000 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.350 ± 0.009 | - | 0.555 ± 0.008 | 0.534 ± 0.010 | 0.282 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.597 ± 0.011 | - | 0.595 ± 0.009 | 1.533 ± 0.007 | 1.340 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.863 ± 0.015 | - | 1.863 ± 0.012 | 6.299 ± 0.009 | 2.987 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.374 ± 0.013 | - | 1.416 ± 0.262 | 1.057 ± 0.034 | 1.339 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.071 ± 0.001 | - | 0.089 ± 0.004 | 0.097 ± 0.003 | 0.086 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.024 ± 0.000 | 0.019 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.002 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | 0.031 ± 0.002 | 0.023 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 3.998 ± 0.011 | - | 4.399 ± 0.031 | 8.003 ± 0.262 | 11.980 ± 9.358 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.210 ± 0.001 | - | 0.215 ± 0.012 | 0.722 ± 0.010 | 0.325 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.021 ± 0.001 | 0.024 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.046 ± 0.000 | - | 0.058 ± 0.002 | 0.041 ± 0.000 | 0.068 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.249 ± 0.008 | - | 0.253 ± 0.003 | 0.169 ± 0.002 | 0.287 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.269 ± 0.012 | - | 1.276 ± 0.010 | 0.720 ± 0.011 | 1.462 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.986 ± 0.012 | - | 3.988 ± 0.009 | 2.273 ± 0.011 | 5.048 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.743 ± 0.008 | - | 0.746 ± 0.009 | 0.442 ± 0.008 | 1.145 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.004 ± 0.002 | 0.006 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.052 ± 0.001 | - | 0.054 ± 0.001 | 0.031 ± 0.000 | 0.107 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.007 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.001 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 5.848 ± 0.007 | - | 5.877 ± 0.026 | 3.475 ± 0.011 | 8.771 ± 0.770 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.402 ± 0.010 | - | 0.407 ± 0.007 | 0.196 ± 0.008 | 0.598 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | 0.024 ± 0.000 | 0.074 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.249 ± 0.010 | - | 0.409 ± 0.011 | 0.283 ± 0.009 | 0.294 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.473 ± 0.008 | - | 0.479 ± 0.014 | 0.720 ± 0.005 | 1.386 ± 0.274 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.352 ± 0.014 | - | 1.354 ± 0.015 | 2.769 ± 0.027 | 2.916 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.764 ± 0.008 | - | 0.910 ± 0.004 | 0.597 ± 0.018 | 1.349 ± 0.666 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.053 ± 0.000 | - | 0.066 ± 0.002 | 0.040 ± 0.002 | 0.100 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.014 ± 0.003 | - | 0.019 ± 0.000 | 0.013 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 2.013 ± 0.015 | - | 2.003 ± 0.014 | 4.592 ± 0.042 | 10.984 ± 1.999 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.147 ± 0.007 | - | 0.149 ± 0.007 | 0.244 ± 0.007 | 0.330 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.012 ± 0.005 | - | 0.017 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.033 ± 0.000 | - | 0.043 ± 0.002 | 0.024 ± 0.001 | 0.055 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.107 ± 0.000 | - | 0.108 ± 0.001 | 0.145 ± 0.002 | 0.103 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.207 ± 0.008 | - | 0.208 ± 0.010 | 0.202 ± 0.010 | 0.180 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.579 ± 0.011 | - | 0.589 ± 0.010 | 0.422 ± 0.011 | 0.452 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.101 ± 0.002 | - | 0.103 ± 0.002 | 0.135 ± 0.004 | 0.155 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.010 ± 0.001 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.034 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.775 ± 0.005 | - | 0.775 ± 0.007 | 1.030 ± 0.012 | 0.999 ± 0.154 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.050 ± 0.003 | - | 0.050 ± 0.001 | 0.061 ± 0.001 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.034 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.108 ± 0.001 | - | 0.186 ± 0.014 | 0.124 ± 0.002 | 0.101 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.216 ± 0.020 | - | 0.339 ± 0.009 | 0.167 ± 0.001 | 0.180 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.253 ± 0.013 | - | 0.264 ± 0.010 | 0.290 ± 0.012 | 0.492 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.161 ± 0.013 | - | 0.161 ± 0.005 | 0.167 ± 0.001 | 0.170 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.010 ± 0.000 | - | 0.015 ± 0.000 | 0.024 ± 0.001 | 0.035 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.010 ± 0.000 | - | 0.017 ± 0.002 | 0.027 ± 0.002 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.001 | 0.015 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.002 | - | 0.007 ± 0.000 | 0.016 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.003 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.389 ± 0.015 | - | 0.394 ± 0.014 | 0.484 ± 0.023 | 0.714 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.003 | 0.018 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.036 ± 0.001 | - | 0.036 ± 0.001 | 0.052 ± 0.001 | 0.121 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.012 ± 0.004 | - | 0.013 ± 0.000 | 0.021 ± 0.000 | 0.026 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.188 ± 0.001 | - | 0.189 ± 0.001 | 0.172 ± 0.001 | 0.240 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.521 ± 0.009 | - | 0.517 ± 0.008 | 0.410 ± 0.008 | 0.618 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.046 ± 0.010 | - | 2.054 ± 0.013 | 1.043 ± 0.007 | 1.667 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.338 ± 0.011 | - | 0.346 ± 0.010 | 0.447 ± 0.015 | 0.495 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.025 ± 0.000 | - | 0.027 ± 0.001 | 0.019 ± 0.000 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | 0.022 ± 0.000 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 2.682 ± 0.019 | - | 2.710 ± 0.046 | 3.523 ± 0.009 | 3.777 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.184 ± 0.007 | - | 0.185 ± 0.008 | 0.128 ± 0.002 | 0.154 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.012 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.189 ± 0.001 | - | 0.273 ± 0.008 | 0.246 ± 0.008 | 0.216 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.200 ± 0.009 | - | 0.207 ± 0.012 | 0.584 ± 0.008 | 0.600 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.737 ± 0.011 | - | 0.750 ± 0.019 | 1.530 ± 0.009 | 0.990 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.338 ± 0.010 | - | 0.456 ± 0.012 | 0.417 ± 0.019 | 0.995 ± 0.080 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.026 ± 0.001 | - | 0.038 ± 0.002 | 0.032 ± 0.000 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.022 ± 0.000 | - | 0.031 ± 0.001 | 0.036 ± 0.001 | 0.044 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | 0.017 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.267 ± 2.505 | - | 1.252 ± 0.011 | 3.181 ± 0.024 | 8.256 ± 1.081 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.091 ± 0.002 | - | 0.095 ± 0.001 | 0.209 ± 0.001 | 0.223 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.001 | - | 0.026 ± 0.000 | 0.019 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.141 ± 0.002 | - | 0.114 ± 0.001 | 0.075 ± 0.002 | 0.184 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.217 ± 0.002 | - | 0.195 ± 0.011 | 0.116 ± 0.002 | 0.285 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.590 ± 0.014 | - | 0.596 ± 0.024 | 0.339 ± 0.010 | 0.603 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.077 ± 0.002 | - | 0.079 ± 0.001 | 0.112 ± 0.002 | 0.151 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.001 | 0.031 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.576 ± 0.011 | - | 0.621 ± 0.010 | 0.814 ± 0.011 | 0.858 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.040 ± 0.004 | - | 0.046 ± 0.002 | 0.057 ± 0.001 | 0.078 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.012 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.142 ± 0.001 | - | 0.196 ± 0.002 | 0.098 ± 0.001 | 0.184 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.107 ± 0.002 | - | 0.128 ± 0.005 | 0.134 ± 0.003 | 0.269 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.251 ± 0.012 | - | 0.292 ± 0.014 | 0.308 ± 0.010 | 0.652 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.110 ± 0.007 | - | 0.130 ± 0.003 | 0.149 ± 0.004 | 0.124 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.002 | 0.009 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.017 ± 0.000 | 0.026 ± 0.003 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.004 ± 0.001 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.002 | 0.013 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.282 ± 0.010 | - | 0.337 ± 0.013 | 0.437 ± 0.015 | 0.604 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.030 ± 0.001 | - | 0.038 ± 0.001 | 0.048 ± 0.000 | 0.096 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.022 ± 0.003 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.911 ± 0.002 | - | 0.914 ± 0.002 | 1.182 ± 0.007 | 1.575 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 2.975 ± 0.017 | - | 2.996 ± 0.014 | 4.278 ± 0.280 | 4.020 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 9.592 ± 0.053 | - | 9.618 ± 0.022 | 12.250 ± 0.028 | 11.890 ± 2.114 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 3.204 ± 0.019 | - | 3.201 ± 0.015 | 4.684 ± 0.021 | 3.442 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.149 ± 0.004 | - | 0.153 ± 0.010 | 0.178 ± 0.010 | 0.202 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.125 ± 0.002 | - | 0.127 ± 0.003 | 0.162 ± 0.006 | 0.165 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | 0.045 ± 0.002 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.023 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.001 | 0.057 ± 0.000 | 0.060 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 25.739 ± 0.079 | - | 25.837 ± 0.117 | 37.091 ± 0.322 | 27.324 ± 0.182 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.145 ± 0.002 | - | 1.159 ± 0.007 | 1.340 ± 0.005 | 1.238 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | 0.040 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.075 ± 0.001 | - | 0.078 ± 0.000 | 0.105 ± 0.002 | 0.119 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.405 ± 0.011 | - | 1.178 ± 1.450 | 1.175 ± 0.009 | 1.577 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.105 ± 0.008 | - | 1.109 ± 0.003 | 3.929 ± 0.012 | 2.031 ± 0.363 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 3.216 ± 0.004 | - | 3.226 ± 0.056 | 14.428 ± 0.082 | 6.037 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 3.213 ± 0.043 | - | 3.209 ± 0.029 | 4.064 ± 0.017 | 4.623 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.150 ± 0.009 | - | 0.206 ± 0.012 | 0.270 ± 0.011 | 0.165 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.126 ± 0.009 | - | 0.169 ± 0.016 | 0.234 ± 0.007 | 0.155 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.017 ± 0.004 | 0.020 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.017 ± 0.000 | 0.018 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.031 ± 0.000 | - | 0.040 ± 0.002 | 0.043 ± 0.000 | 0.048 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.053 ± 0.003 | 0.057 ± 0.007 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 11.914 ± 0.040 | - | 11.869 ± 0.048 | 31.683 ± 0.221 | 49.035 ± 26.989 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.022 ± 0.002 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.476 ± 0.016 | - | 0.482 ± 0.017 | 2.010 ± 0.013 | 0.595 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.027 ± 0.000 | - | 0.037 ± 0.002 | 0.038 ± 0.001 | 0.045 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.077 ± 0.001 | - | 0.098 ± 0.001 | 0.103 ± 0.001 | 0.111 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.738 ± 0.005 | - | 0.737 ± 0.003 | 0.830 ± 0.002 | 0.986 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.556 ± 0.013 | - | 2.549 ± 0.006 | 3.358 ± 0.019 | 3.100 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 9.303 ± 0.016 | - | 9.371 ± 0.386 | 10.453 ± 0.057 | 9.659 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.795 ± 0.012 | - | 1.798 ± 0.008 | 2.011 ± 0.013 | 1.956 ± 0.299 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.111 ± 0.003 | - | 0.114 ± 0.003 | 0.124 ± 0.010 | 0.158 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.078 ± 0.002 | - | 0.080 ± 0.002 | 0.098 ± 0.002 | 0.119 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.001 | 0.022 ± 0.010 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.017 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.029 ± 0.001 | - | 0.031 ± 0.001 | 0.038 ± 0.005 | 0.039 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | 0.047 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 14.385 ± 0.059 | - | 14.378 ± 0.031 | 15.910 ± 0.043 | 14.348 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.871 ± 0.007 | - | 0.865 ± 0.005 | 0.915 ± 0.006 | 0.942 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.023 ± 0.000 | - | 0.024 ± 0.000 | 0.033 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.074 ± 0.000 | - | 0.077 ± 0.001 | 0.086 ± 0.000 | 0.117 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.736 ± 0.008 | - | 1.092 ± 0.343 | 0.808 ± 0.375 | 0.958 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.941 ± 0.004 | - | 0.942 ± 0.007 | 3.333 ± 0.012 | 1.527 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.048 ± 0.008 | - | 3.047 ± 0.002 | 12.980 ± 0.029 | 4.893 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.796 ± 0.016 | - | 1.835 ± 0.107 | 2.405 ± 0.004 | 2.584 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.115 ± 0.002 | - | 0.154 ± 0.015 | 0.191 ± 0.006 | 0.151 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.080 ± 0.002 | - | 0.109 ± 0.001 | 0.145 ± 0.009 | 0.141 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.016 ± 0.001 | 0.017 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.030 ± 0.001 | - | 0.039 ± 0.002 | 0.036 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.019 ± 0.002 | 0.020 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.039 ± 0.000 | - | 0.049 ± 0.002 | 0.046 ± 0.001 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 6.220 ± 0.022 | - | 6.217 ± 0.032 | 18.850 ± 0.091 | 21.984 ± 5.505 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.340 ± 0.012 | - | 0.342 ± 0.009 | 1.413 ± 0.026 | 0.506 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.024 ± 0.001 | - | 0.033 ± 0.002 | 0.033 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.076 ± 0.001 | - | 0.095 ± 0.002 | 0.087 ± 0.001 | 0.090 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.458 ± 0.014 | - | unsupported | 0.265 ± 0.018 | 0.530 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.627 ± 0.010 | - | unsupported | 1.431 ± 0.006 | 2.003 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 4.561 ± 0.010 | - | unsupported | 3.937 ± 0.008 | 5.211 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.039 ± 0.002 | - | unsupported | 0.923 ± 0.015 | 0.928 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.053 ± 0.003 | - | unsupported | 0.050 ± 0.003 | 0.054 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.040 ± 0.001 | - | unsupported | 0.041 ± 0.004 | 0.047 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | 0.018 ± 0.002 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | 0.012 ± 0.005 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | 0.022 ± 0.001 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 8.298 ± 0.031 | - | unsupported | 8.791 ± 1.909 | 7.360 ± 0.131 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.397 ± 0.009 | - | unsupported | 0.329 ± 0.009 | 0.379 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.037 ± 0.001 | - | unsupported | 0.038 ± 0.001 | 0.048 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.473 ± 0.041 | - | unsupported | 0.396 ± 0.014 | 0.552 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.570 ± 0.007 | - | unsupported | 1.408 ± 0.010 | 1.026 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.505 ± 0.063 | - | unsupported | 5.626 ± 0.019 | 2.690 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.145 ± 0.034 | - | unsupported | 1.185 ± 0.013 | 1.400 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.009 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.063 ± 0.003 | - | unsupported | 0.064 ± 0.003 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.010 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.051 ± 0.002 | - | unsupported | 0.056 ± 0.004 | 0.063 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.005 ± 0.002 | - | unsupported | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.014 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.016 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.025 ± 0.002 | - | unsupported | 0.022 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.711 ± 0.050 | - | unsupported | 9.254 ± 0.045 | 11.327 ± 0.232 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.140 ± 0.001 | - | unsupported | 0.331 ± 0.011 | 0.241 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | 0.025 ± 0.002 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.046 ± 0.002 | - | unsupported | 0.037 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.175 ± 0.013 | - | unsupported | 0.780 ± 0.002 | 2.847 ± 0.107 | 2.059 ± 0.154 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.081 ± 0.003 | - | unsupported | 0.047 ± 0.001 | 0.078 ± 0.003 | 0.109 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.154 ± 0.003 | - | unsupported | 0.070 ± 0.001 | 0.134 ± 0.003 | 0.175 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.445 ± 0.018 | - | unsupported | 0.202 ± 0.006 | 0.366 ± 0.011 | 0.673 ± 0.039 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.489 ± 0.008 | - | unsupported | 0.385 ± 0.011 | 0.809 ± 0.117 | 2.154 ± 0.913 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.142 ± 0.001 | - | unsupported | 0.047 ± 0.001 | 0.072 ± 0.009 | 0.082 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.249 ± 0.007 | - | unsupported | 0.059 ± 0.001 | 0.127 ± 0.004 | 0.144 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.191 ± 0.020 | - | unsupported | 0.118 ± 0.002 | 0.399 ± 0.025 | 0.611 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.526 ± 0.006 | - | unsupported | 0.301 ± 0.008 | 0.660 ± 0.031 | 0.292 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.042 ± 0.000 | - | unsupported | 0.033 ± 0.000 | 0.130 ± 0.004 | 0.054 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.052 ± 0.000 | - | unsupported | 0.050 ± 0.000 | 0.161 ± 0.004 | 0.084 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.166 ± 0.008 | - | unsupported | 0.138 ± 0.002 | 0.295 ± 0.013 | 0.145 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.285 ± 0.359 | - | unsupported | 0.437 ± 0.009 | 0.753 ± 0.070 | 0.290 ± 0.008 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.072 ± 0.002 | - | unsupported | 0.054 ± 0.001 | 0.139 ± 0.009 | 0.055 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.090 ± 0.002 | - | unsupported | 0.076 ± 0.002 | 0.171 ± 0.004 | 0.084 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.110 ± 0.000 | - | unsupported | 0.180 ± 0.012 | 0.268 ± 0.013 | 0.145 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.286 ± 0.008 | - | 0.265 ± 0.009 | 0.163 ± 0.003 | 0.285 ± 0.010 | 0.218 ± 0.025 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | 0.056 ± 0.001 | 0.056 ± 0.002 | 0.042 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.036 ± 0.000 | - | 0.039 ± 0.000 | 0.068 ± 0.001 | 0.068 ± 0.001 | 0.060 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.103 ± 0.002 | - | 0.102 ± 0.002 | 0.097 ± 0.003 | 0.124 ± 0.024 | 0.096 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.119 ± 0.000 | - | 0.124 ± 0.001 | 0.208 ± 0.011 | 0.395 ± 0.079 | 0.165 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.052 ± 0.005 | - | 0.057 ± 0.002 | 0.095 ± 0.014 | 0.058 ± 0.001 | 0.043 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.067 ± 0.002 | 0.110 ± 0.002 | 0.074 ± 0.015 | 0.060 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.054 ± 0.000 | - | 0.057 ± 0.001 | 0.140 ± 0.002 | 0.143 ± 0.014 | 0.095 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 28.425 ± 0.533 | - | 29.512 ± 0.126 | 54.351 ± 0.188 | 62.350 ± 0.463 | 45.632 ± 4.951 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 15.554 ± 0.046 | - | 15.641 ± 0.510 | 20.100 ± 0.132 | 44.237 ± 11.126 | 39.068 ± 11.226 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 18.415 ± 0.215 | - | 17.248 ± 0.426 | 21.645 ± 0.332 | 20.924 ± 0.685 | 18.691 ± 0.271 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 13.389 ± 0.062 | - | 9.992 ± 0.280 | 9.611 ± 0.172 | 12.413 ± 0.140 | 10.934 ± 2.016 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 6.135 ± 0.017 | - | 6.170 ± 0.014 | 6.544 ± 0.025 | 6.040 ± 0.040 | 6.247 ± 0.177 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 8.438 ± 0.037 | - | 8.460 ± 0.048 | 9.107 ± 0.152 | 8.988 ± 0.978 | 8.582 ± 0.154 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 7.761 ± 0.025 | - | 7.560 ± 0.047 | 7.165 ± 0.012 | 7.305 ± 0.036 | 7.170 ± 0.302 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 11.201 ± 0.108 | - | 11.232 ± 0.033 | 9.720 ± 0.031 | 10.781 ± 0.046 | 10.402 ± 0.028 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 17.039 ± 0.026 | - | 16.705 ± 0.081 | 15.608 ± 0.116 | 32.677 ± 0.158 | 10.954 ± 0.790 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 14.992 ± 0.136 | - | 14.395 ± 0.081 | 12.921 ± 0.370 | 26.994 ± 0.459 | 9.337 ± 0.059 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.250 ± 0.006 | 0.257 ± 0.006 | unsupported | 0.495 ± 0.006 | 0.605 ± 0.017 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 4.628 ± 0.016 | 4.694 ± 0.030 | unsupported | 7.217 ± 0.049 | 7.864 ± 0.131 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.274 ± 0.003 | 0.300 ± 0.006 | unsupported | 0.412 ± 0.064 | 1.398 ± 1.942 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 3.272 ± 0.227 | 3.380 ± 0.957 | unsupported | 4.673 ± 0.019 | 8.958 ± 0.614 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 26.332 ± 0.185 | - | 26.837 ± 0.175 | 37.213 ± 0.644 | 35.823 ± 0.372 | 26.204 ± 1.843 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 14.897 ± 0.119 | - | 14.634 ± 0.186 | 18.895 ± 0.209 | 20.010 ± 0.147 | 14.564 ± 1.274 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 13.200 ± 0.298 | 12.941 ± 0.154 | 7.398 ± 0.018 | 46.749 ± 0.881 | 6.270 ± 0.085 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 8.167 ± 0.049 | 7.993 ± 0.104 | 5.149 ± 0.151 | 44.162 ± 1.181 | 4.763 ± 0.078 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 18.593 ± 0.071 | - | 18.477 ± 0.134 | 28.505 ± 0.382 | 28.794 ± 0.249 | 24.099 ± 10.136 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 13.268 ± 0.308 | - | 13.263 ± 0.125 | 14.015 ± 0.064 | 20.127 ± 0.966 | 20.568 ± 11.602 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.794 ± 0.030 | - | 0.690 ± 0.113 | 0.952 ± 0.018 | 5.099 ± 0.123 | 2.321 ± 0.022 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.641 ± 0.011 | - | 0.385 ± 0.163 | 0.954 ± 0.013 | 3.369 ± 0.201 | 2.309 ± 0.013 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 13.422 ± 0.127 | - | 13.189 ± 0.214 | 17.544 ± 0.056 | 16.316 ± 0.080 | 15.880 ± 0.214 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 14.463 ± 0.122 | - | 14.212 ± 0.284 | 14.458 ± 0.082 | 17.560 ± 0.577 | 17.023 ± 2.498 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 13.495 ± 0.078 | - | 13.213 ± 0.052 | 17.505 ± 0.139 | 16.527 ± 0.242 | 15.877 ± 0.095 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 14.358 ± 0.137 | - | 14.282 ± 0.118 | 14.512 ± 0.092 | 17.220 ± 0.653 | 17.105 ± 1.731 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.807 ± 0.009 | 0.877 ± 0.004 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 18.602 ± 1.077 | 16.752 ± 0.305 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 0.823 ± 0.013 | 0.795 ± 0.031 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 11.573 ± 0.816 | 10.547 ± 1.128 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.801 ± 0.008 | 0.824 ± 0.005 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 17.728 ± 0.046 | 17.061 ± 0.232 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 0.819 ± 0.015 | 0.803 ± 0.007 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 11.031 ± 0.288 | 10.475 ± 1.036 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 18.340 ± 0.171 | - | 17.348 ± 0.128 | 21.887 ± 0.296 | 21.378 ± 0.216 | 18.589 ± 0.216 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 13.384 ± 0.182 | - | 10.007 ± 0.156 | 9.726 ± 0.118 | 12.642 ± 0.345 | 10.973 ± 0.252 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 43.317 ± 0.119 | 43.437 ± 0.269 | 51.205 ± 0.223 | 50.573 ± 0.675 | 49.525 ± 0.847 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 26.906 ± 0.314 | 26.861 ± 5.034 | 32.842 ± 0.324 | 43.572 ± 0.311 | 45.142 ± 6.853 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 26.525 ± 0.194 | - | 27.281 ± 0.718 | 25.724 ± 0.230 | 133.436 ± 2.586 | 26.914 ± 0.225 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 15.043 ± 0.187 | - | 14.778 ± 0.133 | 21.339 ± 11.258 | 121.257 ± 18.296 | 17.397 ± 0.130 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.079 ± 0.001 | unsupported | 0.084 ± 0.007 | 0.029 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 1.262 ± 0.017 | 1.265 ± 0.003 | unsupported | 2.044 ± 0.161 | 0.526 ± 0.529 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.048 ± 0.000 | 0.049 ± 0.000 | unsupported | 0.064 ± 0.004 | 0.099 ± 0.018 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.574 ± 0.003 | 0.577 ± 0.009 | unsupported | 0.865 ± 0.010 | 0.558 ± 0.285 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.038 ± 0.000 | 0.038 ± 0.001 | unsupported | 0.037 ± 0.001 | 0.177 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.628 ± 0.002 | 0.601 ± 0.008 | unsupported | 1.308 ± 0.206 | 2.041 ± 0.050 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.013 | unsupported | 0.063 ± 0.018 | 0.116 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.291 ± 0.002 | 0.294 ± 0.002 | unsupported | 0.501 ± 0.025 | 0.901 ± 0.050 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.106 ± 0.001 | 0.106 ± 0.001 | unsupported | 0.111 ± 0.000 | 0.143 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.693 ± 0.006 | 1.687 ± 0.152 | unsupported | 2.667 ± 0.495 | 1.518 ± 0.056 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.086 ± 0.029 | 0.058 ± 0.000 | unsupported | 0.072 ± 0.023 | 0.097 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.772 ± 0.005 | 0.774 ± 0.006 | unsupported | 2.030 ± 1.875 | 0.791 ± 0.115 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.052 ± 0.004 | 0.066 ± 0.003 | unsupported | 0.084 ± 0.000 | 0.153 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.605 ± 0.015 | 0.649 ± 0.034 | unsupported | 0.688 ± 0.015 | 1.674 ± 0.038 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.114 ± 0.003 | 0.135 ± 0.004 | unsupported | 0.054 ± 0.001 | 0.149 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.424 ± 0.004 | 0.466 ± 0.546 | unsupported | 0.326 ± 0.011 | 0.953 ± 0.027 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.074 ± 0.007 | 0.077 ± 0.001 | unsupported | 0.049 ± 0.001 | 0.217 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 1.027 ± 0.976 | 0.971 ± 0.032 | unsupported | 0.743 ± 0.015 | 2.494 ± 0.035 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.142 ± 0.003 | 0.152 ± 0.004 | unsupported | 0.046 ± 0.000 | 0.191 ± 0.009 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.567 ± 0.006 | 0.603 ± 0.012 | unsupported | 0.345 ± 0.016 | 1.386 ± 0.094 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.090 ± 0.002 | 0.102 ± 0.002 | unsupported | unsupported | 0.230 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.179 ± 0.010 | 1.479 ± 0.330 | unsupported | unsupported | 3.333 ± 0.039 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.171 ± 0.005 | 0.193 ± 0.005 | unsupported | unsupported | 0.224 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.727 ± 0.012 | 0.790 ± 0.047 | unsupported | unsupported | 1.827 ± 0.173 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.008 ± 0.000 | 0.011 ± 0.000 | unsupported | 0.010 ± 0.000 | 0.036 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.078 ± 0.003 | 0.079 ± 0.002 | unsupported | 0.061 ± 0.003 | 0.255 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.023 ± 0.016 | unsupported | 0.011 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.067 ± 0.003 | 0.067 ± 0.003 | unsupported | 0.038 ± 0.003 | 0.226 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.030 ± 0.006 | 0.038 ± 0.004 | unsupported | 0.035 ± 0.001 | 0.157 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.345 ± 0.019 | 0.369 ± 0.016 | unsupported | 0.438 ± 0.008 | 1.501 ± 0.029 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.059 ± 0.001 | 0.070 ± 0.001 | unsupported | 0.087 ± 0.002 | 0.125 ± 0.011 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.234 ± 0.002 | 0.258 ± 0.003 | unsupported | 0.267 ± 0.031 | 0.877 ± 0.040 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.026 ± 0.001 | 0.027 ± 0.001 | unsupported | 0.029 ± 0.001 | 0.153 ± 0.021 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.448 ± 0.005 | 0.412 ± 0.002 | unsupported | 1.177 ± 0.010 | 1.364 ± 0.018 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.022 ± 0.001 | 0.022 ± 0.001 | unsupported | 0.060 ± 0.002 | 0.105 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.202 ± 0.002 | 0.209 ± 0.002 | unsupported | 0.465 ± 0.012 | 0.732 ± 0.109 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | unsupported | 0.030 ± 0.001 | 0.141 ± 0.007 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.465 ± 0.002 | 0.429 ± 0.004 | unsupported | 1.205 ± 0.010 | 1.431 ± 0.043 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.023 ± 0.002 | 0.023 ± 0.000 | unsupported | 0.062 ± 0.001 | 0.097 ± 0.002 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.209 ± 0.003 | 0.218 ± 0.005 | unsupported | 0.473 ± 0.011 | 0.760 ± 0.089 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.069 ± 0.004 | 0.080 ± 0.001 | unsupported | 0.051 ± 0.001 | 0.197 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 0.922 ± 0.020 | 0.940 ± 0.035 | unsupported | 0.734 ± 0.001 | 2.431 ± 0.065 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.135 ± 0.000 | 0.151 ± 0.003 | unsupported | 0.045 ± 0.001 | 0.180 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.581 ± 0.019 | 0.615 ± 0.023 | unsupported | 0.326 ± 0.242 | 1.715 ± 0.123 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.092 ± 0.000 | 0.092 ± 0.000 | unsupported | 0.100 ± 0.001 | 0.259 ± 0.002 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.477 ± 0.003 | 1.465 ± 0.007 | unsupported | 2.327 ± 0.023 | 3.382 ± 0.052 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.048 ± 0.000 | 0.049 ± 0.062 | unsupported | 0.117 ± 0.002 | 0.158 ± 0.007 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.622 ± 0.436 | 0.618 ± 0.010 | unsupported | 0.903 ± 0.005 | 1.754 ± 0.020 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.533 ± 0.006 | 1.079 ± 0.016 | unsupported | 0.180 ± 0.004 | 0.157 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 11.112 ± 0.081 | 20.670 ± 0.689 | unsupported | 4.810 ± 0.149 | 1.601 ± 0.209 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.470 ± 0.005 | 1.145 ± 0.019 | unsupported | 0.216 ± 0.002 | 0.098 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 7.693 ± 0.199 | 17.899 ± 0.966 | unsupported | 2.007 ± 0.035 | 0.749 ± 0.044 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 26.927 ± 1.263 | - | unsupported | 23.161 ± 0.353 | - | 27.839 ± 0.407 | 72.358 ± 0.412 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 20.581 ± 0.322 | - | unsupported | 20.994 ± 0.505 | - | 27.915 ± 0.908 | 29.028 ± 1.894 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 18.725 ± 0.094 | - | unsupported | 17.047 ± 0.245 | - | 19.864 ± 0.301 | 16.456 ± 0.121 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 13.958 ± 0.063 | - | unsupported | 14.039 ± 0.243 | - | 19.802 ± 0.556 | 13.919 ± 0.073 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 18.608 ± 0.279 | - | unsupported | 17.682 ± 0.113 | - | 19.268 ± 0.138 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 14.048 ± 0.364 | - | unsupported | 13.967 ± 0.146 | - | 18.950 ± 0.166 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 23.864 ± 1.208 | - | unsupported | 24.449 ± 0.237 | - | 25.212 ± 0.396 | 74.147 ± 0.469 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 21.541 ± 0.191 | - | unsupported | 20.696 ± 1.267 | - | 25.462 ± 0.628 | 27.415 ± 2.379 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 39.384 ± 0.164 | - | unsupported | 44.426 ± 0.252 | - | 40.138 ± 0.058 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 19.287 ± 0.057 | - | unsupported | 23.569 ± 6.264 | - | 19.864 ± 0.118 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 39.807 ± 0.249 | - | unsupported | 44.194 ± 0.218 | - | 40.112 ± 0.102 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 19.249 ± 0.074 | - | unsupported | 22.675 ± 0.831 | - | 19.662 ± 0.149 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 25.717 ± 0.370 | - | unsupported | 23.800 ± 0.090 | - | 27.810 ± 1.024 | 72.077 ± 0.418 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 20.592 ± 0.516 | - | unsupported | 20.568 ± 1.486 | - | 26.767 ± 0.824 | 27.925 ± 6.829 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 19.099 ± 0.128 | - | unsupported | 17.521 ± 0.324 | - | 20.257 ± 0.424 | 57.541 ± 0.623 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 14.333 ± 0.300 | - | unsupported | 14.004 ± 0.133 | - | 20.424 ± 1.074 | 20.563 ± 0.081 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.432 ± 0.004 | unsupported | unsupported | 0.764 ± 0.007 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 7.473 ± 0.041 | unsupported | unsupported | 11.472 ± 0.281 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.483 ± 0.005 | unsupported | unsupported | 0.520 ± 0.008 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 5.008 ± 0.036 | unsupported | unsupported | 5.581 ± 0.111 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 26.930 ± 1.107 | - | unsupported | 23.209 ± 0.073 | - | 27.546 ± 0.256 | 72.604 ± 1.133 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 20.652 ± 0.080 | - | unsupported | 20.939 ± 0.551 | - | 27.288 ± 0.311 | 27.595 ± 0.527 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 89.687 ± 6.649 | - | 0.001 ± 0.000 | 88.744 ± 1.713 | 88.438 ± 1.284 | 110.002 ± 4.471 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 42.767 ± 0.434 | - | 0.002 ± 0.000 | 29.333 ± 1.807 | 51.660 ± 0.361 | 115.294 ± 3.747 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 57.282 ± 3.052 | - | 59.099 ± 3.218 | 61.374 ± 0.892 | 63.382 ± 3.187 | 70.551 ± 3.840 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 21.224 ± 0.640 | - | 20.928 ± 0.649 | 20.711 ± 0.278 | 32.151 ± 0.505 | 71.249 ± 6.861 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 175.573 ± 0.374 | - | 175.523 ± 0.341 | 180.448 ± 0.900 | 179.251 ± 4.024 | 203.144 ± 3.119 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 59.436 ± 0.360 | - | 59.345 ± 0.290 | 58.082 ± 1.518 | 92.749 ± 13.000 | 204.878 ± 3.628 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 53.166 ± 3.675 | - | 52.813 ± 4.330 | 59.000 ± 6.942 | 63.848 ± 2.562 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 17.913 ± 0.487 | - | 17.753 ± 0.584 | 21.874 ± 0.060 | 33.063 ± 0.313 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 116.527 ± 6.435 | - | 0.002 ± 0.000 | 101.506 ± 0.950 | 101.777 ± 1.403 | 130.130 ± 5.293 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 35.885 ± 0.877 | - | 0.002 ± 0.000 | 35.108 ± 0.132 | 37.523 ± 5.375 | 139.003 ± 2.111 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 76.363 ± 3.324 | - | 0.001 ± 0.000 | 73.849 ± 0.641 | 67.657 ± 1.947 | 178.239 ± 13.885 | 119.095 ± 3.820 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 25.983 ± 0.989 | - | 0.002 ± 0.000 | 72.593 ± 0.341 | 44.672 ± 4.389 | 177.787 ± 2.367 | 44.922 ± 1.115 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 49.103 ± 2.349 | - | 49.361 ± 1.946 | 59.048 ± 1.968 | 54.581 ± 2.630 | 71.715 ± 9.742 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 20.407 ± 0.209 | - | 20.484 ± 0.146 | 19.806 ± 0.660 | 28.915 ± 2.503 | 68.252 ± 4.175 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 49.977 ± 2.870 | - | 48.199 ± 2.207 | 54.245 ± 1.872 | 55.360 ± 2.267 | 74.587 ± 7.380 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 18.981 ± 0.317 | - | 18.951 ± 0.176 | 18.577 ± 0.296 | 28.678 ± 0.845 | 69.363 ± 3.250 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.001 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.378467 | 398654.19 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.700765 | 168797.81 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.888347 | 180521.69 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 4.617152 | 288572.00 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 3.535288 | 220955.50 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 3.804472 | 237779.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 10.729379 | 670586.19 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 10.731042 | 670690.12 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 5.151895 | 321993.44 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 5.014218 | 313388.62 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.681956 | 605122.25 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 7.922224 | 495139.00 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 3.994888 | 249680.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 4.114527 | 257157.94 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 125.828730 | 7864295.62 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 115.474552 | 7217159.50 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 74.044270 | 4627766.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 75.108808 | 4694300.50 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 22.374193 | 1398387.06 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.592128 | 412008.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.387567 | 274222.94 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 4.802561 | 300160.06 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 143.329018 | 8958063.62 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 74.772287 | 4673267.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 52.353926 | 3272120.38 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 54.084684 | 3380292.75 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.915912 | 807244.50 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 14.029654 | 876853.38 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 297.625870 | 18601616.88 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 268.031197 | 16751949.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.172447 | 823277.94 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.713318 | 794582.38 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 185.162499 | 11572656.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 168.753831 | 10547114.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.823163 | 801447.69 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 13.176143 | 823508.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 283.655866 | 17728491.62 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 272.977826 | 17061114.12 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.105777 | 819111.06 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.842101 | 802631.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 176.496056 | 11031003.50 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 167.600130 | 10475008.12 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.883248 | 29425.75 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.382501 | 84101.58 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.001590 | 78149.84 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.043812 | 78809.56 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.211504 | 526438.00 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 16.348424 | 2043553.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.094826 | 1261853.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.117771 | 1264721.38 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.325738 | 98839.66 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.089791 | 63902.98 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.055467 | 47741.67 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.116809 | 48700.14 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.462891 | 557861.38 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.918507 | 864813.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.590302 | 573787.75 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.614037 | 576754.62 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.303312 | 176614.25 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.373884 | 37091.94 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.402417 | 37537.77 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.442778 | 38168.41 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.329207 | 2041150.88 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.462297 | 1307787.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.024013 | 628001.62 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.804714 | 600589.25 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.453191 | 116456.11 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.053295 | 63332.73 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.767033 | 27609.89 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.802326 | 28161.34 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.204096 | 900512.00 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.006726 | 500840.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.330799 | 291349.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.352361 | 294045.12 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.182888 | 143482.62 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.103574 | 110993.34 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.760671 | 105635.48 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.776845 | 105888.20 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.146858 | 1518357.25 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 21.338185 | 2667273.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.545587 | 1693198.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.493599 | 1686699.88 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.204636 | 96947.44 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.590162 | 71721.28 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.473938 | 85530.28 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.727998 | 58249.97 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.324285 | 790535.62 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.237399 | 2029674.88 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.174400 | 771800.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.189062 | 773632.75 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.816899 | 153389.05 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.343973 | 83499.58 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.349319 | 52333.11 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.234107 | 66157.92 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.390044 | 1673755.50 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.506547 | 688318.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.838244 | 604780.50 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.189802 | 648725.25 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.525542 | 148836.59 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.459414 | 54053.34 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.273751 | 113652.36 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.632341 | 134880.33 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.624899 | 953112.38 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.607595 | 325949.38 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.391152 | 423894.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.731022 | 466377.75 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.866359 | 216661.86 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.119534 | 48742.72 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.738274 | 74035.53 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.922261 | 76910.33 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.948982 | 2493622.75 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.945916 | 743239.50 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.218810 | 1027351.25 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.771899 | 971487.38 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.240828 | 191262.94 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.928216 | 45753.38 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.088446 | 142006.97 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.710029 | 151719.20 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.090852 | 1386356.50 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.759223 | 344902.88 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.538364 | 567295.50 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.827598 | 603449.75 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.732750 | 230199.22 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.745767 | 89777.61 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.536173 | 102127.70 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 26.661510 | 3332688.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.429487 | 1178685.88 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.832615 | 1479076.88 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.344848 | 224138.25 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 10.959254 | 171238.34 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 12.349321 | 192958.14 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.614312 | 1826789.00 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.819337 | 727417.12 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.318507 | 789813.38 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.287365 | 35740.08 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.618469 | 9663.58 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.524929 | 8202.02 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.710136 | 11095.88 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.036117 | 254514.62 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.484447 | 60555.88 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.623827 | 77978.38 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.629055 | 78631.88 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.825060 | 28516.56 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.686411 | 10725.17 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.288835 | 20138.05 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.467453 | 22928.95 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.810929 | 226366.12 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.306209 | 38276.12 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.536846 | 67105.75 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.539290 | 67411.25 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.075637 | 157431.83 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.224419 | 34756.55 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.910318 | 29848.72 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.447374 | 38240.22 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.004464 | 1500558.00 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.505503 | 438187.88 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.763850 | 345481.25 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.949428 | 368678.50 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.982255 | 124722.73 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.539547 | 86555.42 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.798062 | 59344.72 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.500677 | 70323.08 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.019248 | 877406.00 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.139993 | 267499.12 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.874174 | 234271.75 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.062036 | 257754.50 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.763239 | 152550.61 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.886542 | 29477.22 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.662036 | 25969.31 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.716087 | 26813.86 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.911894 | 1363986.75 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.412250 | 1176531.25 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.583240 | 447905.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.298693 | 412336.62 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.692939 | 104577.17 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.847077 | 60110.58 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.410587 | 22040.42 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.423327 | 22239.48 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.853278 | 731659.75 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.718283 | 464785.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.619051 | 202381.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.669927 | 208740.88 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.033834 | 141153.66 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.914064 | 29907.25 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.720744 | 26886.62 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.759853 | 27497.70 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.447408 | 1430926.00 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.639472 | 1204934.00 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.723811 | 465476.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.433545 | 429193.12 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.232227 | 97378.55 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.949170 | 61705.78 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.452631 | 22697.36 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.460332 | 22817.69 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.078166 | 759770.75 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.781478 | 472684.75 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.674895 | 209361.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.744249 | 218031.12 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.582642 | 196603.78 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.267245 | 51050.70 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.405154 | 68830.53 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.112306 | 79879.78 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.445455 | 2430681.88 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.870363 | 733795.38 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.373921 | 921740.12 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.522774 | 940346.75 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.543351 | 180364.86 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.868036 | 44813.06 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.613162 | 134580.66 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.653454 | 150835.22 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.722593 | 1715324.12 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.609488 | 326186.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.649350 | 581168.75 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.919156 | 614894.50 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 16.600094 | 259376.47 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.369893 | 99529.58 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.861631 | 91587.98 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.919337 | 92489.64 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.059668 | 3382458.50 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.618793 | 2327349.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.815740 | 1476967.50 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.720286 | 1465035.75 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.143770 | 158496.41 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.464227 | 116628.55 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.071962 | 47999.41 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.116380 | 48693.44 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.033831 | 1754228.88 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.225088 | 903136.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.973157 | 621644.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.946366 | 618295.75 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.060255 | 157191.48 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 11.551713 | 180495.52 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 34.118485 | 533101.33 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 69.041779 | 1078777.80 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.808461 | 1601057.62 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 38.477196 | 4809649.50 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 88.895455 | 11111931.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 165.363922 | 20670490.25 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.273419 | 98022.17 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.825518 | 216023.72 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 30.092692 | 470198.31 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 73.283380 | 1145052.81 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.988871 | 748608.88 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.054946 | 2006868.25 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 61.544134 | 7693016.75 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 143.193163 | 17899145.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 12.228629 | 764289.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 6.911297 | 431956.06 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 183.559408 | 11472463.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 119.565366 | 7472835.38 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.319721 | 519982.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.726701 | 482918.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 89.302002 | 5581375.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 80.134105 | 5008381.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017746 | 1109.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002084 | 130.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.017787 | 1111.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002153 | 134.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000111 | 6.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.017737 | 1108.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007401 | 462.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000581 | 36.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016505 | 1031.56 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007501 | 468.81 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000200 | 12.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.017186 | 1074.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005769 | 360.56 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000271 | 16.94 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.017016 | 1063.50 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006179 | 386.19 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000081 | 5.06 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.015584 | 974.00 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003265 | 204.06 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000081 | 5.06 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.015403 | 962.69 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003565 | 222.81 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`pytorch-cpu`, 18.275 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.3x faster than the slowest successful cell (`julia-base`, 51.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 13.0x faster than the slowest successful cell (`julia-base`, 51.293 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`julia-base`, 36.224 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 36.224 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 22.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.9x faster than the slowest successful cell (`pytorch-cpu`, 22.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 22.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 13.7x faster than the slowest successful cell (`pytorch-cpu`, 22.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 9.773 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 9.773 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 13.9x faster than the slowest successful cell (`pytorch-cpu`, 9.773 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 22.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.8x faster than the slowest successful cell (`pytorch-cpu`, 22.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 22.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 22.307 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 9.884 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`pytorch-cpu`, 9.884 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 14.2x faster than the slowest successful cell (`pytorch-cpu`, 9.884 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`julia-base`, 57.406 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`julia-base`, 57.406 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 6.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 18.5x faster than the slowest successful cell (`julia-base`, 6.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 18.1x faster than the slowest successful cell (`julia-base`, 6.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 7.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.7x faster than the slowest successful cell (`julia-base`, 7.082 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 6.380 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 13.2x faster than the slowest successful cell (`julia-base`, 6.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 19.6x faster than the slowest successful cell (`julia-base`, 6.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 22.2x faster than the slowest successful cell (`julia-base`, 6.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 18.2x faster than the slowest successful cell (`julia-base`, 6.740 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5477.4x faster than the slowest successful cell (`julia-base`, 8.780 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 8.721 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`julia-base`, 8.721 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4398.1x faster than the slowest successful cell (`julia-base`, 8.721 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.023 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`jax-cpu`, 1.990 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`jax-cpu`, 1.990 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 12.9x faster than the slowest successful cell (`tenferro-eager`, 20.670 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 11.7x faster than the slowest successful cell (`tenferro-eager`, 1.145 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 23.9x faster than the slowest successful cell (`tenferro-eager`, 17.899 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 81362.2x faster than the slowest successful cell (`julia-base`, 110.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 63243.9x faster than the slowest successful cell (`julia-base`, 115.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 86064.9x faster than the slowest successful cell (`julia-base`, 130.130 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 73430.1x faster than the slowest successful cell (`julia-base`, 139.003 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 133813.3x faster than the slowest successful cell (`julia-base`, 178.239 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 103184.7x faster than the slowest successful cell (`julia-base`, 177.787 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 158.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 28.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 89.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 62.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 194.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 192.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10461.0 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 104.6x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 8456.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 21.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 198546.9 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1985.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 147249.3 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 368.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 177536.7 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1775.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 141804.3 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 354.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 100764.1 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1007.6x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 77897.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 194.7x faster than the bound.
