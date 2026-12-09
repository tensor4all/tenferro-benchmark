# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261209_184656/run.yaml`
- Timestamp: `2026-12-09T18:46:56.828028+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261209_184656`.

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261209_184656/cpu_public_api_t1_20261209_184656.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261209_184656/cpu_public_api_t4_20261209_184656.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | c64 | 1 | `448x448` | 2.950 ± 0.015 | - | 2.962 ± 0.012 | 3.716 ± 0.019 | 3.633 ± 0.032 | 5.633 ± 2.061 | - |
| cpu/complex | `cholesky` | c64 | 4 | `448x448` | 2.028 ± 0.608 | - | 2.014 ± 0.013 | 1.893 ± 0.016 | 3.295 ± 2.952 | 3.020 ± 2.099 | - |
| cpu/complex | `conj` | c64 | 1 | `16777216` | 107.042 ± 7.112 | - | 106.904 ± 6.415 | 100.023 ± 4.226 | 103.604 ± 5.312 | 114.587 ± 4.315 | 120.100 ± 15.339 |
| cpu/complex | `conj` | c64 | 4 | `16777216` | 36.626 ± 1.692 | - | 36.701 ± 0.882 | 35.656 ± 3.303 | 57.714 ± 5.660 | 113.848 ± 4.256 | 51.119 ± 0.610 |
| cpu/complex | `div` | c64 | 1 | `8388608` | 90.521 ± 5.749 | - | 104.242 ± 5.240 | 83.452 ± 1.883 | 79.047 ± 2.109 | 116.886 ± 22.040 | 122.160 ± 1.915 |
| cpu/complex | `div` | c64 | 4 | `8388608` | 33.602 ± 0.453 | - | 33.651 ± 0.584 | 26.453 ± 0.215 | 39.761 ± 1.177 | 100.521 ± 1.701 | 48.601 ± 1.695 |
| cpu/complex | `dot_general` | c64 | 1 | `640x640` | 37.750 ± 0.443 | - | 37.589 ± 0.466 | 39.891 ± 0.122 | 57.803 ± 0.140 | 42.581 ± 0.232 | - |
| cpu/complex | `dot_general` | c64 | 4 | `640x640` | 19.901 ± 0.154 | - | 19.953 ± 0.429 | 25.989 ± 0.051 | 25.681 ± 0.287 | 21.380 ± 0.043 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 1 | `640x640` | 37.931 ± 0.070 | - | unsupported | 40.271 ± 0.130 | 58.140 ± 0.077 | 43.306 ± 4.648 | - |
| cpu/complex | `dot_general_with_conj` | c64 | 4 | `640x640` | 19.902 ± 0.182 | - | unsupported | 26.424 ± 0.119 | 26.224 ± 3.075 | 24.480 ± 3.686 | - |
| cpu/complex | `eig` | c64 | 1 | `112x112` | 6.011 ± 0.094 | - | 6.041 ± 0.034 | 9.479 ± 0.055 | 9.692 ± 0.039 | 9.507 ± 0.096 | - |
| cpu/complex | `eig` | c64 | 4 | `112x112` | 8.150 ± 0.012 | - | 8.156 ± 0.023 | 11.775 ± 0.046 | 14.758 ± 0.038 | 14.774 ± 0.056 | - |
| cpu/complex | `exp` | c64 | 1 | `4194304` | 59.349 ± 0.381 | - | 61.781 ± 0.195 | 93.667 ± 1.909 | 82.387 ± 0.736 | 65.863 ± 13.127 | 64.385 ± 2.059 |
| cpu/complex | `exp` | c64 | 4 | `4194304` | 25.874 ± 0.116 | - | 25.563 ± 0.124 | 36.947 ± 0.371 | 42.155 ± 0.764 | 64.566 ± 3.639 | 31.508 ± 3.002 |
| cpu/complex | `log` | c64 | 1 | `4194304` | 87.666 ± 0.105 | - | 87.946 ± 0.187 | 125.161 ± 3.080 | 139.016 ± 1.068 | 115.583 ± 11.007 | 118.092 ± 10.183 |
| cpu/complex | `log` | c64 | 4 | `4194304` | 39.297 ± 0.951 | - | 38.921 ± 0.335 | 52.186 ± 0.400 | 59.115 ± 0.997 | 116.426 ± 3.481 | 49.143 ± 12.742 |
| cpu/complex | `mul` | c64 | 1 | `8388608` | 61.546 ± 3.381 | - | 61.465 ± 3.932 | 60.125 ± 2.293 | 61.434 ± 1.736 | 64.319 ± 0.611 | 70.372 ± 4.145 |
| cpu/complex | `mul` | c64 | 4 | `8388608` | 20.619 ± 0.079 | - | 20.549 ± 0.279 | 21.185 ± 0.267 | 31.583 ± 0.400 | 64.694 ± 2.095 | 31.154 ± 2.799 |
| cpu/complex | `norm_fro` | c64 | 1 | `2048x1536` | 1.205 ± 0.088 | - | 15.552 ± 0.066 | 18.177 ± 0.082 | 16.295 ± 0.205 | 3.459 ± 0.013 | - |
| cpu/complex | `norm_fro` | c64 | 4 | `2048x1536` | 1.185 ± 0.037 | - | 8.450 ± 0.255 | 9.037 ± 0.438 | 2.704 ± 0.112 | 3.468 ± 0.012 | - |
| cpu/complex | `qr` | c64 | 1 | `256x256` | 6.048 ± 0.024 | - | 6.012 ± 0.053 | 7.700 ± 0.021 | 6.632 ± 0.046 | 8.148 ± 0.159 | - |
| cpu/complex | `qr` | c64 | 4 | `256x256` | 3.612 ± 0.061 | - | 3.602 ± 0.022 | 4.936 ± 0.037 | 6.217 ± 0.054 | 6.501 ± 1.429 | - |
| cpu/complex | `solve` | c64 | 1 | `384x384,rhs=8` | 3.687 ± 0.020 | - | 3.683 ± 0.047 | 4.756 ± 0.026 | 4.621 ± 0.055 | 4.219 ± 0.010 | - |
| cpu/complex | `solve` | c64 | 4 | `384x384,rhs=8` | 2.714 ± 0.028 | - | 2.588 ± 0.067 | 2.952 ± 0.050 | 3.349 ± 0.069 | 3.095 ± 0.171 | - |
| cpu/complex | `svd` | c64 | 1 | `160x160` | 4.976 ± 0.044 | - | 4.983 ± 0.040 | 6.290 ± 0.024 | 4.366 ± 0.020 | 4.332 ± 0.125 | - |
| cpu/complex | `svd` | c64 | 4 | `160x160` | 4.959 ± 0.014 | - | 4.998 ± 0.015 | 5.069 ± 0.082 | 5.356 ± 0.070 | 6.315 ± 0.802 | - |
| cpu/complex | `tensordot` | c64 | 1 | `640x640` | 37.793 ± 0.358 | - | 37.610 ± 0.067 | 39.961 ± 0.165 | 57.792 ± 0.118 | 40.603 ± 0.119 | - |
| cpu/complex | `tensordot` | c64 | 4 | `640x640` | 19.914 ± 0.040 | - | 19.818 ± 0.109 | 26.394 ± 0.134 | 25.511 ± 0.365 | 20.537 ± 0.756 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 1 | `1024x1024` | 38.783 ± 0.331 | - | unsupported | 44.105 ± 0.332 | 44.912 ± 0.366 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | f64 | 4 | `1024x1024` | 19.364 ± 0.029 | - | unsupported | 22.873 ± 0.428 | 26.815 ± 0.721 | - | - |
| cpu/elementwise_reduction | `abs` | f64 | 1 | `33554432` | 106.053 ± 3.197 | - | 106.755 ± 6.367 | 101.394 ± 2.611 | 109.115 ± 6.237 | 115.215 ± 1.023 | 152.310 ± 1.258 |
| cpu/elementwise_reduction | `abs` | f64 | 4 | `33554432` | 36.338 ± 2.230 | - | 35.745 ± 1.097 | 35.264 ± 1.435 | 57.483 ± 1.350 | 117.173 ± 3.501 | 63.932 ± 5.727 |
| cpu/elementwise_reduction | `add` | f64 | 1 | `33554432` | 118.832 ± 5.271 | - | 117.899 ± 7.050 | 114.736 ± 3.034 | 117.329 ± 11.904 | 133.858 ± 11.190 | 172.859 ± 4.060 |
| cpu/elementwise_reduction | `add` | f64 | 4 | `33554432` | 39.714 ± 0.543 | - | 39.166 ± 0.760 | 40.501 ± 26.961 | 62.332 ± 2.754 | 130.614 ± 8.538 | 70.606 ± 1.364 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 1 | `4194304` | 13.575 ± 0.360 | - | 38.764 ± 0.348 | 54.750 ± 0.996 | 42.867 ± 0.564 | 62.670 ± 7.004 | 67.736 ± 10.507 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | f64 | 4 | `4194304` | 7.912 ± 0.220 | - | 18.926 ± 0.502 | 24.950 ± 1.727 | 21.796 ± 0.113 | 63.315 ± 11.305 | 28.059 ± 8.058 |
| cpu/elementwise_reduction | `clamp` | f64 | 1 | `8388608` | 7.411 ± 0.285 | - | 8.169 ± 0.107 | 30.200 ± 1.592 | 33.780 ± 1.504 | 32.828 ± 6.024 | 43.655 ± 7.599 |
| cpu/elementwise_reduction | `clamp` | f64 | 4 | `8388608` | 7.120 ± 0.049 | - | 6.608 ± 0.063 | 10.896 ± 0.250 | 18.554 ± 1.885 | 31.867 ± 7.859 | 25.021 ± 13.996 |
| cpu/elementwise_reduction | `compare_lt` | f64 | 1 | `33554432` | 17.149 ± 0.330 | - | 17.121 ± 0.180 | 41.191 ± 0.619 | 40.793 ± 0.615 | 18.886 ± 0.201 | - |
| cpu/elementwise_reduction | `compare_lt` | f64 | 4 | `33554432` | 14.836 ± 0.015 | - | 16.133 ± 0.376 | 17.101 ± 0.415 | 22.382 ± 0.399 | 18.991 ± 0.473 | - |
| cpu/elementwise_reduction | `cos` | f64 | 1 | `8388608` | 13.414 ± 0.037 | - | 13.590 ± 0.044 | 49.726 ± 1.212 | 92.045 ± 0.500 | 58.376 ± 9.090 | 58.238 ± 7.618 |
| cpu/elementwise_reduction | `cos` | f64 | 4 | `8388608` | 5.903 ± 0.027 | - | 6.004 ± 0.019 | 18.920 ± 1.383 | 47.303 ± 0.465 | 52.238 ± 9.400 | 28.232 ± 13.866 |
| cpu/elementwise_reduction | `div` | f64 | 1 | `33554432` | 119.754 ± 4.645 | - | 117.716 ± 5.664 | 112.800 ± 3.804 | 117.343 ± 8.321 | 129.439 ± 0.682 | 171.256 ± 19.091 |
| cpu/elementwise_reduction | `div` | f64 | 4 | `33554432` | 39.627 ± 0.269 | - | 39.389 ± 0.262 | 39.456 ± 0.599 | 68.213 ± 1.192 | 134.293 ± 6.189 | 69.395 ± 3.046 |
| cpu/elementwise_reduction | `exp` | f64 | 1 | `8388608` | 8.000 ± 0.360 | - | 8.071 ± 0.007 | 38.454 ± 0.417 | 32.361 ± 0.265 | 56.989 ± 12.737 | 53.639 ± 9.843 |
| cpu/elementwise_reduction | `exp` | f64 | 4 | `8388608` | 3.846 ± 0.058 | - | 3.984 ± 0.099 | 13.660 ± 0.171 | 16.497 ± 0.300 | 49.926 ± 9.731 | 27.660 ± 13.613 |
| cpu/elementwise_reduction | `expm1` | f64 | 1 | `4194304` | 10.989 ± 0.035 | - | 10.851 ± 0.027 | 21.430 ± 0.860 | 19.502 ± 0.120 | 30.045 ± 10.108 | 31.992 ± 9.542 |
| cpu/elementwise_reduction | `expm1` | f64 | 4 | `4194304` | 4.642 ± 0.019 | - | 4.646 ± 0.037 | 7.645 ± 0.635 | 9.905 ± 0.317 | 30.122 ± 7.702 | 12.782 ± 8.080 |
| cpu/elementwise_reduction | `log` | f64 | 1 | `8388608` | 13.762 ± 0.055 | - | 13.960 ± 0.027 | 41.911 ± 0.372 | 54.645 ± 1.246 | 61.306 ± 10.813 | 66.444 ± 11.545 |
| cpu/elementwise_reduction | `log` | f64 | 4 | `8388608` | 6.886 ± 0.025 | - | 6.911 ± 0.057 | 15.535 ± 0.615 | 27.443 ± 0.164 | 60.977 ± 11.006 | 27.217 ± 16.852 |
| cpu/elementwise_reduction | `log1p` | f64 | 1 | `4194304` | 6.859 ± 0.016 | - | 6.987 ± 0.028 | 19.498 ± 1.943 | 29.215 ± 0.878 | 34.929 ± 8.347 | 36.880 ± 7.424 |
| cpu/elementwise_reduction | `log1p` | f64 | 4 | `4194304` | 3.420 ± 0.021 | - | 3.431 ± 0.014 | 7.113 ± 0.334 | 15.079 ± 0.430 | 35.493 ± 10.099 | 15.932 ± 7.685 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 1 | `1024x64` | 0.160 ± 0.014 | 0.169 ± 0.006 | unsupported | unsupported | 0.378 ± 0.004 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | f64 | 4 | `1024x64` | 0.210 ± 0.005 | 0.240 ± 0.008 | unsupported | unsupported | 0.184 ± 0.017 | - | - |
| cpu/elementwise_reduction | `maximum` | f64 | 1 | `33554432` | 117.362 ± 0.977 | - | 118.985 ± 7.030 | 115.111 ± 0.931 | 117.639 ± 2.298 | 135.988 ± 5.926 | 175.267 ± 5.158 |
| cpu/elementwise_reduction | `maximum` | f64 | 4 | `33554432` | 38.833 ± 0.370 | - | 38.518 ± 0.574 | 39.091 ± 1.045 | 64.211 ± 2.535 | 132.137 ± 26.708 | 75.732 ± 4.723 |
| cpu/elementwise_reduction | `minimum` | f64 | 1 | `33554432` | 115.958 ± 6.954 | - | 114.043 ± 8.283 | 115.030 ± 1.028 | 118.129 ± 0.987 | 136.562 ± 3.283 | 173.994 ± 4.810 |
| cpu/elementwise_reduction | `minimum` | f64 | 4 | `33554432` | 38.859 ± 2.213 | - | 38.218 ± 0.288 | 38.876 ± 0.692 | 64.919 ± 3.537 | 132.303 ± 8.987 | 72.109 ± 2.322 |
| cpu/elementwise_reduction | `mul` | f64 | 1 | `33554432` | 114.221 ± 4.966 | - | 117.788 ± 7.545 | 112.055 ± 3.442 | 114.896 ± 5.479 | 130.916 ± 6.807 | 172.952 ± 1.525 |
| cpu/elementwise_reduction | `mul` | f64 | 4 | `33554432` | 39.477 ± 0.796 | - | 38.943 ± 0.339 | 40.020 ± 0.769 | 64.042 ± 1.819 | 130.161 ± 14.227 | 70.318 ± 5.588 |
| cpu/elementwise_reduction | `neg` | f64 | 1 | `33554432` | 100.964 ± 7.135 | - | 105.994 ± 7.797 | 101.038 ± 3.000 | 111.947 ± 2.580 | 114.803 ± 7.358 | 152.340 ± 1.414 |
| cpu/elementwise_reduction | `neg` | f64 | 4 | `33554432` | 34.769 ± 0.509 | - | 34.921 ± 0.257 | 35.066 ± 0.348 | 57.704 ± 1.328 | 114.366 ± 5.894 | 65.159 ± 5.697 |
| cpu/elementwise_reduction | `pow` | f64 | 1 | `4194304` | 43.433 ± 0.206 | - | 44.099 ± 0.225 | 34.379 ± 0.635 | 56.882 ± 0.321 | 107.989 ± 0.959 | 96.043 ± 14.248 |
| cpu/elementwise_reduction | `pow` | f64 | 4 | `4194304` | 20.668 ± 0.309 | - | 19.911 ± 0.227 | 12.529 ± 0.333 | 29.467 ± 0.078 | 108.097 ± 7.830 | 39.436 ± 12.484 |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 1 | `8192x4096` | 11.194 ± 0.019 | - | 11.365 ± 0.039 | 7.844 ± 0.623 | 37.910 ± 0.050 | 7.701 ± 0.097 | - |
| cpu/elementwise_reduction | `reduce_max_all` | f64 | 4 | `8192x4096` | 7.584 ± 0.320 | - | 7.252 ± 0.686 | 7.475 ± 0.321 | 18.928 ± 0.046 | 7.669 ± 0.141 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 1 | `2048x2048` | 1.461 ± 0.022 | - | 1.476 ± 0.013 | 22.500 ± 0.214 | 2.084 ± 0.030 | 0.907 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | f64 | 4 | `2048x2048` | 0.697 ± 0.018 | - | 0.701 ± 0.015 | 8.964 ± 0.300 | 1.442 ± 0.159 | 0.877 ± 0.027 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 1 | `2048x2048` | 1.525 ± 0.185 | - | 1.478 ± 0.107 | 4.658 ± 0.050 | 3.383 ± 0.013 | 1.053 ± 0.408 | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | f64 | 4 | `2048x2048` | 1.031 ± 0.078 | - | 1.089 ± 0.102 | 2.344 ± 0.024 | 1.809 ± 0.014 | 0.852 ± 0.215 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 1 | `8192x4096` | 11.106 ± 0.085 | - | 11.095 ± 0.032 | 7.849 ± 0.050 | 37.916 ± 0.090 | 7.804 ± 0.365 | - |
| cpu/elementwise_reduction | `reduce_min_all` | f64 | 4 | `8192x4096` | 6.691 ± 0.209 | - | 6.666 ± 0.061 | 7.547 ± 0.245 | 18.981 ± 0.071 | 7.590 ± 0.015 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 1 | `2048x2048` | 1.437 ± 0.030 | - | 1.459 ± 0.031 | 22.308 ± 0.034 | 2.015 ± 0.010 | 0.943 ± 0.040 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | f64 | 4 | `2048x2048` | 0.690 ± 0.019 | - | 0.695 ± 0.031 | 10.649 ± 1.484 | 1.141 ± 0.025 | 0.908 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 1 | `4096x4096` | 8.778 ± 0.233 | - | 8.779 ± 0.416 | 13.956 ± 0.099 | 13.474 ± 0.034 | 7.415 ± 0.193 | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | f64 | 4 | `4096x4096` | 4.557 ± 0.156 | - | 4.688 ± 0.054 | 7.036 ± 0.035 | 6.878 ± 0.153 | 7.382 ± 0.707 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 1 | `8192x4096` | 7.655 ± 0.307 | - | 7.555 ± 0.150 | 7.652 ± 0.251 | 27.437 ± 0.081 | 7.699 ± 0.207 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | f64 | 4 | `8192x4096` | 7.405 ± 0.111 | - | 7.612 ± 0.190 | 7.191 ± 0.040 | 13.854 ± 0.024 | 7.421 ± 0.073 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 1 | `2048x2048` | 0.634 ± 0.057 | - | 0.625 ± 0.078 | 2.086 ± 0.093 | 1.519 ± 0.014 | 0.725 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | f64 | 4 | `2048x2048` | 0.262 ± 0.024 | - | 0.297 ± 0.050 | 1.122 ± 0.140 | 0.913 ± 0.028 | 0.596 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 1 | `2048x2048` | 1.363 ± 0.157 | - | 1.339 ± 0.171 | 0.613 ± 0.026 | 1.037 ± 0.012 | 0.750 ± 0.203 | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | f64 | 4 | `2048x2048` | 0.732 ± 0.079 | - | 0.642 ± 0.143 | 0.295 ± 0.024 | 0.641 ± 0.053 | 0.709 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 1 | `8192x4096` | 7.394 ± 0.051 | - | 7.634 ± 0.304 | 7.634 ± 0.292 | 27.642 ± 0.092 | 7.401 ± 0.060 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | f64 | 4 | `8192x4096` | 7.191 ± 0.151 | - | 7.157 ± 0.035 | 7.199 ± 0.069 | 13.842 ± 0.022 | 7.382 ± 0.058 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 1 | `2048x2048` | 0.603 ± 0.056 | - | 0.597 ± 0.015 | 2.159 ± 0.111 | 1.508 ± 0.015 | 0.677 ± 0.067 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | f64 | 4 | `2048x2048` | 0.327 ± 0.025 | - | 0.398 ± 0.075 | 1.021 ± 0.059 | 0.938 ± 0.049 | 0.566 ± 0.103 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 1 | `2048x2048` | 1.241 ± 0.166 | - | 1.384 ± 0.125 | 0.598 ± 0.013 | 1.026 ± 0.016 | 1.014 ± 0.113 | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | f64 | 4 | `2048x2048` | 0.865 ± 0.074 | - | 0.639 ± 0.051 | 0.271 ± 0.025 | 0.599 ± 0.033 | 0.647 ± 0.091 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 1 | `2048x2048` | 0.625 ± 0.024 | 0.620 ± 0.009 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | f64 | 4 | `2048x2048` | 0.250 ± 0.010 | 0.246 ± 0.003 | unsupported | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `rem` | f64 | 1 | `8388608` | 34.272 ± 0.247 | - | 30.910 ± 0.446 | 49.296 ± 0.297 | 59.319 ± 1.107 | 57.563 ± 14.618 | 63.451 ± 7.456 |
| cpu/elementwise_reduction | `rem` | f64 | 4 | `8388608` | 14.274 ± 0.108 | - | 13.676 ± 0.056 | 18.249 ± 0.446 | 31.985 ± 0.245 | 55.182 ± 11.848 | 25.748 ± 9.918 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 1 | `33554432` | 111.828 ± 1.142 | - | 114.873 ± 8.042 | 117.508 ± 0.821 | 163.817 ± 6.311 | 225.872 ± 2.652 | 225.946 ± 1.726 |
| cpu/elementwise_reduction | `rsqrt` | f64 | 4 | `33554432` | 36.327 ± 0.514 | - | 36.500 ± 0.700 | 37.185 ± 0.348 | 86.790 ± 0.493 | 223.019 ± 5.388 | 94.001 ± 30.872 |
| cpu/elementwise_reduction | `select` | f64 | 1 | `33554432` | 119.637 ± 10.353 | - | 120.033 ± 8.304 | 131.613 ± 4.857 | 139.707 ± 6.440 | 132.466 ± 20.134 | - |
| cpu/elementwise_reduction | `select` | f64 | 4 | `33554432` | 40.581 ± 0.992 | - | 40.577 ± 0.647 | 44.845 ± 0.267 | 72.194 ± 5.121 | 134.722 ± 2.703 | - |
| cpu/elementwise_reduction | `sign` | f64 | 1 | `33554432` | 107.391 ± 0.256 | - | 107.416 ± 9.122 | 105.398 ± 0.987 | 113.936 ± 1.249 | 116.583 ± 4.293 | 156.506 ± 1.564 |
| cpu/elementwise_reduction | `sign` | f64 | 4 | `33554432` | 36.304 ± 2.988 | - | 35.162 ± 1.322 | 36.440 ± 1.621 | 57.770 ± 2.240 | 121.120 ± 8.161 | 63.744 ± 0.512 |
| cpu/elementwise_reduction | `sin` | f64 | 1 | `8388608` | 10.781 ± 0.019 | - | 11.028 ± 0.037 | 50.508 ± 1.191 | 92.406 ± 0.880 | 51.604 ± 10.965 | 54.767 ± 7.150 |
| cpu/elementwise_reduction | `sin` | f64 | 4 | `8388608` | 4.999 ± 0.017 | - | 5.074 ± 0.008 | 19.600 ± 0.330 | 47.638 ± 0.352 | 51.602 ± 7.647 | 30.220 ± 9.241 |
| cpu/elementwise_reduction | `sqrt` | f64 | 1 | `33554432` | 103.673 ± 1.291 | - | 102.731 ± 1.471 | 152.017 ± 1.763 | 111.598 ± 3.676 | 179.140 ± 3.756 | 179.997 ± 3.026 |
| cpu/elementwise_reduction | `sqrt` | f64 | 4 | `33554432` | 34.877 ± 0.316 | - | 35.551 ± 0.892 | 55.267 ± 0.514 | 59.841 ± 2.826 | 179.417 ± 11.482 | 75.588 ± 22.590 |
| cpu/elementwise_reduction | `sub` | f64 | 1 | `33554432` | 112.243 ± 7.104 | - | 118.266 ± 7.716 | 114.501 ± 3.573 | 112.717 ± 2.778 | 134.862 ± 30.969 | 172.685 ± 4.190 |
| cpu/elementwise_reduction | `sub` | f64 | 4 | `33554432` | 39.902 ± 0.417 | - | 39.373 ± 0.399 | 41.311 ± 2.857 | 62.057 ± 3.316 | 131.961 ± 28.954 | 70.452 ± 0.910 |
| cpu/elementwise_reduction | `tanh` | f64 | 1 | `8388608` | 27.077 ± 0.058 | - | 27.265 ± 0.056 | 73.059 ± 2.314 | 30.907 ± 0.999 | 63.192 ± 12.398 | 67.387 ± 10.532 |
| cpu/elementwise_reduction | `tanh` | f64 | 4 | `8388608` | 11.869 ± 0.028 | - | 11.988 ± 0.636 | 24.573 ± 2.845 | 16.087 ± 0.159 | 61.939 ± 12.156 | 28.689 ± 12.696 |
| cpu/elementwise_reduction | `where_select` | f64 | 1 | `33554432` | 112.131 ± 7.497 | 113.049 ± 8.565 | unsupported | 136.066 ± 4.989 | 141.934 ± 3.716 | - | - |
| cpu/elementwise_reduction | `where_select` | f64 | 4 | `33554432` | 40.703 ± 0.808 | 40.287 ± 0.837 | unsupported | 44.730 ± 0.685 | 76.594 ± 4.911 | - | - |
| cpu/indexing_layout | `concatenate` | f64 | 1 | `1048576+1048576` | 0.678 ± 0.019 | - | 0.711 ± 0.081 | 0.664 ± 0.035 | 0.683 ± 0.051 | 6.246 ± 4.444 | - |
| cpu/indexing_layout | `concatenate` | f64 | 4 | `1048576+1048576` | 0.274 ± 0.028 | - | 0.294 ± 0.041 | 0.342 ± 0.066 | 0.718 ± 0.116 | 7.635 ± 4.737 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 1 | `4194304 -> 2097152` | 0.590 ± 0.049 | - | 0.629 ± 0.051 | 0.622 ± 0.037 | 0.646 ± 0.116 | 6.570 ± 3.840 | - |
| cpu/indexing_layout | `dynamic_slice` | f64 | 4 | `4194304 -> 2097152` | 0.300 ± 0.196 | - | 0.305 ± 0.058 | 0.282 ± 0.064 | 0.374 ± 0.313 | 7.730 ± 0.849 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 1 | `2097152` | 1.031 ± 0.081 | - | unsupported | 0.942 ± 0.094 | 0.969 ± 0.103 | 6.475 ± 4.014 | - |
| cpu/indexing_layout | `dynamic_update_slice` | f64 | 4 | `2097152` | 0.484 ± 0.115 | - | unsupported | 0.645 ± 0.216 | 0.954 ± 0.134 | 8.106 ± 8.170 | - |
| cpu/indexing_layout | `gather` | f64 | 1 | `262144` | 0.263 ± 0.011 | - | 0.316 ± 0.022 | 0.665 ± 0.008 | 0.266 ± 0.020 | 1.011 ± 0.092 | - |
| cpu/indexing_layout | `gather` | f64 | 4 | `262144` | 0.292 ± 0.036 | - | 0.328 ± 0.012 | 0.314 ± 0.009 | 0.178 ± 0.048 | 1.155 ± 0.175 | - |
| cpu/indexing_layout | `pad` | f64 | 1 | `2097152` | 0.604 ± 0.089 | - | 0.668 ± 0.074 | 0.886 ± 0.033 | 0.868 ± 0.025 | - | - |
| cpu/indexing_layout | `pad` | f64 | 4 | `2097152` | 0.285 ± 0.045 | - | 0.281 ± 0.045 | 0.440 ± 0.038 | 0.848 ± 0.025 | - | - |
| cpu/indexing_layout | `reverse` | f64 | 1 | `2097152` | 0.668 ± 0.036 | - | 0.658 ± 0.023 | 0.789 ± 0.110 | 0.710 ± 0.036 | 1.200 ± 11.316 | - |
| cpu/indexing_layout | `reverse` | f64 | 4 | `2097152` | 0.259 ± 0.062 | - | 0.274 ± 0.071 | 0.344 ± 0.059 | 0.682 ± 0.097 | 7.525 ± 7.876 | - |
| cpu/indexing_layout | `scatter` | f64 | 1 | `262144` | 0.598 ± 0.022 | - | 0.652 ± 0.028 | 0.306 ± 0.009 | 0.303 ± 0.016 | 1.126 ± 0.099 | - |
| cpu/indexing_layout | `scatter` | f64 | 4 | `262144` | 0.850 ± 0.009 | - | 0.882 ± 0.011 | 0.359 ± 0.011 | 0.311 ± 0.022 | 1.218 ± 0.058 | - |
| cpu/indexing_layout | `slice` | f64 | 1 | `4194304 -> 2096128` | 1.238 ± 0.018 | - | 0.002 ± 0.000 | 1.334 ± 0.020 | 1.194 ± 0.367 | 8.330 ± 1.660 | - |
| cpu/indexing_layout | `slice` | f64 | 4 | `4194304 -> 2096128` | 0.622 ± 0.089 | - | 0.002 ± 0.000 | 0.756 ± 0.079 | 1.013 ± 0.133 | 9.085 ± 5.184 | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x2x2` | 0.063 ± 0.000 | - | 0.065 ± 0.001 | 0.059 ± 0.000 | 0.064 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x4x4` | 0.112 ± 0.001 | - | 0.115 ± 0.000 | 0.081 ± 0.000 | 0.113 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1024x8x8` | 0.242 ± 0.009 | - | 0.216 ± 0.010 | 0.231 ± 0.009 | 0.257 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x128x128` | 0.042 ± 0.000 | - | 0.044 ± 0.001 | 0.114 ± 0.003 | 0.090 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.024 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.001 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.005 ± 0.000 | 0.026 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x128x128` | 0.333 ± 0.009 | - | 0.293 ± 0.009 | 0.872 ± 0.007 | 0.571 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x32x32` | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.031 ± 0.000 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x2x2` | 0.064 ± 0.000 | - | 0.094 ± 0.001 | 0.069 ± 0.000 | 0.070 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x4x4` | 0.112 ± 0.001 | - | 0.146 ± 0.002 | 0.100 ± 0.001 | 0.115 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1024x8x8` | 0.088 ± 0.001 | - | 0.085 ± 0.014 | 0.247 ± 0.011 | 0.278 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x128x128` | 0.065 ± 0.001 | - | 0.059 ± 0.000 | 0.143 ± 0.001 | 0.102 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.000 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x128x128` | 0.155 ± 0.002 | - | 0.181 ± 0.013 | 1.119 ± 0.010 | 0.994 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.019 ± 0.000 | 0.045 ± 0.000 | 0.046 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x2x2` | 0.376 ± 0.014 | - | 0.379 ± 0.010 | 0.541 ± 0.005 | 0.637 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x4x4` | 1.792 ± 0.002 | - | 1.796 ± 0.010 | 1.708 ± 0.010 | 2.267 ± 0.396 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1024x8x8` | 5.695 ± 0.035 | - | 5.672 ± 0.017 | 5.177 ± 0.012 | 7.128 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x128x128` | 1.901 ± 0.008 | - | 1.902 ± 0.003 | 2.688 ± 0.011 | 2.166 ± 0.218 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x32x32` | 0.086 ± 0.001 | - | 0.088 ± 0.001 | 0.094 ± 0.003 | 0.118 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.021 ± 0.000 | 0.061 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `4x8x8` | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.026 ± 0.001 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x128x128` | 15.226 ± 0.044 | - | 15.175 ± 0.067 | 21.303 ± 0.081 | 17.121 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.004 | 0.016 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x32x32` | 0.676 ± 0.011 | - | 0.680 ± 0.011 | 0.701 ± 0.009 | 0.757 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.019 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 1 | `8x8x8` | 0.046 ± 0.000 | - | 0.048 ± 0.000 | 0.047 ± 0.000 | 0.097 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x2x2` | 0.186 ± 0.001 | - | 0.189 ± 1.245 | 0.790 ± 0.268 | 0.675 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x4x4` | 0.702 ± 0.043 | - | 0.698 ± 0.015 | 1.685 ± 0.012 | 2.054 ± 0.159 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1024x8x8` | 1.983 ± 0.012 | - | 1.975 ± 0.028 | 7.415 ± 0.020 | 4.895 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x128x128` | 1.896 ± 0.011 | - | 1.902 ± 0.031 | 1.925 ± 0.046 | 2.847 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x32x32` | 0.088 ± 0.003 | - | 0.113 ± 0.003 | 0.138 ± 0.005 | 0.134 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.012 ± 0.001 | 0.011 ± 0.000 | 0.017 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.025 ± 0.000 | 0.021 ± 0.000 | 0.051 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | 0.020 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.032 ± 0.002 | 0.026 ± 0.000 | 0.061 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x128x128` | 5.988 ± 0.035 | - | 5.987 ± 0.019 | 15.395 ± 0.254 | 22.246 ± 2.197 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.001 | 0.014 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x32x32` | 0.275 ± 0.008 | - | 0.444 ± 2.773 | 1.039 ± 0.004 | 0.815 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.018 ± 0.000 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | c64 | 4 | `8x8x8` | 0.048 ± 0.000 | - | 0.060 ± 0.002 | 0.047 ± 0.000 | 0.089 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x2x2` | 0.352 ± 0.007 | - | 0.353 ± 0.009 | 0.329 ± 0.010 | 0.312 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x4x4` | 1.599 ± 0.027 | - | 1.567 ± 0.011 | 1.476 ± 0.007 | 1.444 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1024x8x8` | 5.527 ± 0.025 | - | 5.538 ± 0.017 | 4.369 ± 0.012 | 4.994 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x128x128` | 1.380 ± 0.011 | - | 1.381 ± 0.012 | 1.090 ± 0.012 | 1.166 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x32x32` | 0.071 ± 0.002 | - | 0.072 ± 0.002 | 0.067 ± 0.002 | 0.093 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | 0.010 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `3x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.019 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `4x8x8` | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.023 ± 0.001 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x128x128` | 11.015 ± 0.063 | - | 11.180 ± 0.038 | 8.507 ± 0.054 | 8.893 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x32x32` | 0.550 ± 0.012 | - | 0.555 ± 0.011 | 0.484 ± 0.003 | 0.580 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.017 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 1 | `8x8x8` | 0.045 ± 0.000 | - | 0.047 ± 0.001 | 0.040 ± 0.000 | 0.064 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x2x2` | 0.349 ± 0.014 | - | 0.557 ± 0.012 | 0.529 ± 0.011 | 0.295 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x4x4` | 0.596 ± 0.009 | - | 0.601 ± 0.007 | 1.458 ± 0.007 | 1.343 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1024x8x8` | 1.862 ± 0.010 | - | 1.863 ± 0.013 | 6.250 ± 0.033 | 2.925 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x128x128` | 1.394 ± 0.007 | - | 1.417 ± 0.266 | 1.002 ± 0.001 | 1.997 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x32x32` | 0.072 ± 0.001 | - | 0.089 ± 0.004 | 0.097 ± 0.002 | 0.086 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x4x4` | 0.004 ± 0.002 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.013 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.025 ± 0.002 | 0.018 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.003 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x4x4` | 0.008 ± 0.003 | - | 0.013 ± 0.000 | 0.016 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | 0.031 ± 0.002 | 0.022 ± 0.000 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x128x128` | 3.977 ± 0.013 | - | 4.207 ± 0.027 | 7.816 ± 0.111 | 10.507 ± 0.244 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x2x2` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x32x32` | 0.214 ± 0.017 | - | 0.214 ± 0.010 | 0.726 ± 0.014 | 0.356 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | 0.021 ± 0.001 | 0.023 ± 0.002 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | f64 | 4 | `8x8x8` | 0.046 ± 0.001 | - | 0.058 ± 0.001 | 0.040 ± 0.001 | 0.070 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x2x2` | 0.250 ± 0.008 | - | 0.254 ± 0.008 | 0.169 ± 0.001 | 0.299 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x4x4` | 1.265 ± 0.008 | - | 1.272 ± 0.009 | 0.725 ± 0.022 | 1.470 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1024x8x8` | 3.983 ± 0.016 | - | 4.001 ± 0.021 | 2.281 ± 0.013 | 4.992 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x128x128` | 0.751 ± 0.018 | - | 0.758 ± 0.005 | 0.440 ± 0.012 | 1.151 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x2x2` | 0.002 ± 0.001 | - | 0.003 ± 0.000 | 0.006 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x32x32` | 0.052 ± 0.002 | - | 0.053 ± 0.001 | 0.031 ± 0.001 | 0.109 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.014 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `4x8x8` | 0.017 ± 0.006 | - | 0.018 ± 0.000 | 0.016 ± 0.000 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x128x128` | 5.878 ± 0.013 | - | 5.969 ± 0.008 | 3.475 ± 0.009 | 8.739 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x32x32` | 0.400 ± 0.008 | - | 0.406 ± 0.008 | 0.197 ± 0.004 | 0.581 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 1 | `8x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.001 | 0.024 ± 0.000 | 0.075 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x2x2` | 0.250 ± 0.008 | - | 0.408 ± 0.011 | 0.284 ± 0.010 | 0.276 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x4x4` | 0.470 ± 0.012 | - | 0.472 ± 0.012 | 0.724 ± 0.017 | 1.321 ± 0.372 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1024x8x8` | 1.351 ± 0.013 | - | 1.361 ± 0.030 | 2.768 ± 2.783 | 2.885 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x128x128` | 0.757 ± 0.003 | - | 0.913 ± 0.004 | 0.590 ± 0.010 | 1.324 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x32x32` | 0.053 ± 0.001 | - | 0.065 ± 0.002 | 0.042 ± 0.002 | 0.100 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.001 | 0.009 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.001 | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `3x8x8` | 0.014 ± 0.000 | - | 0.018 ± 0.002 | 0.014 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `4x8x8` | 0.017 ± 0.000 | - | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x128x128` | 1.984 ± 0.025 | - | 1.996 ± 0.022 | 4.525 ± 0.086 | 9.957 ± 0.651 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.011 ± 0.000 | 0.009 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x32x32` | 0.142 ± 0.003 | - | 0.144 ± 0.001 | 0.245 ± 0.010 | 0.335 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.017 ± 0.000 | 0.016 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | f64 | 4 | `8x8x8` | 0.033 ± 0.001 | - | 0.042 ± 0.002 | 0.024 ± 0.001 | 0.065 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x2x2` | 0.106 ± 0.001 | - | 0.108 ± 0.000 | 0.147 ± 0.001 | 0.091 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x4x4` | 0.207 ± 0.001 | - | 0.209 ± 0.007 | 0.203 ± 0.001 | 0.160 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1024x8x8` | 0.585 ± 0.028 | - | 0.589 ± 0.017 | 0.417 ± 0.012 | 0.457 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x128x128` | 0.101 ± 0.001 | - | 0.103 ± 0.001 | 0.135 ± 0.002 | 0.156 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x64x24` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x128x128` | 0.768 ± 0.016 | - | 0.773 ± 0.018 | 1.009 ± 0.009 | 0.998 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x32x32` | 0.048 ± 0.000 | - | 0.051 ± 0.001 | 0.061 ± 0.002 | 0.078 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 1 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x2x2` | 0.108 ± 0.001 | - | 0.186 ± 0.009 | 0.124 ± 0.004 | 0.084 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x4x4` | 0.209 ± 0.002 | - | 0.341 ± 0.008 | 0.164 ± 0.002 | 0.154 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1024x8x8` | 0.249 ± 0.012 | - | 0.254 ± 0.012 | 0.287 ± 0.012 | 0.521 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x128x128` | 0.155 ± 0.004 | - | 0.158 ± 0.003 | 0.171 ± 0.002 | 0.147 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.024 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.015 ± 0.003 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x64x24` | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.027 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.015 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.016 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.017 ± 0.003 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.018 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x128x128` | 0.380 ± 0.018 | - | 0.393 ± 0.686 | 0.497 ± 0.021 | 0.729 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.018 ± 0.000 | 0.013 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x32x32` | 0.034 ± 0.000 | - | 0.036 ± 0.000 | 0.053 ± 0.001 | 0.104 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | f64 | 4 | `8x8x8` | 0.008 ± 0.000 | - | 0.013 ± 0.001 | 0.020 ± 0.000 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x2x2` | 0.187 ± 0.002 | - | 0.192 ± 0.018 | 0.171 ± 0.004 | 0.244 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x4x4` | 0.519 ± 0.011 | - | 0.523 ± 0.013 | 0.411 ± 0.008 | 0.605 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1024x8x8` | 2.037 ± 0.011 | - | 2.048 ± 0.010 | 1.040 ± 0.007 | 1.716 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x128x128` | 0.343 ± 0.008 | - | 0.347 ± 0.014 | 0.461 ± 0.015 | 0.525 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x32x32` | 0.025 ± 0.001 | - | 0.027 ± 0.000 | 0.019 ± 0.000 | 0.056 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x64x24` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | 0.022 ± 0.001 | 0.040 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.007 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `4x8x8` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x128x128` | 2.724 ± 0.013 | - | 2.712 ± 0.035 | 3.487 ± 0.023 | 3.819 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x32x32` | 0.181 ± 0.004 | - | 0.184 ± 0.010 | 0.128 ± 0.001 | 0.171 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 1 | `8x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | 0.012 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x2x2` | 0.189 ± 0.002 | - | 0.270 ± 0.011 | 0.245 ± 0.002 | 0.218 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x4x4` | 0.200 ± 0.009 | - | 0.202 ± 0.008 | 0.579 ± 0.008 | 0.596 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1024x8x8` | 0.745 ± 0.010 | - | 0.747 ± 0.009 | 1.530 ± 0.006 | 0.986 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x128x128` | 0.339 ± 0.010 | - | 0.456 ± 0.009 | 0.410 ± 0.009 | 0.966 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x32x32` | 0.026 ± 0.001 | - | 0.039 ± 0.001 | 0.032 ± 0.002 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x64x24` | 0.022 ± 0.001 | - | 0.031 ± 0.003 | 0.036 ± 0.001 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `3x8x8` | 0.009 ± 0.000 | - | 0.013 ± 0.004 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.001 | 0.009 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `4x8x8` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | 0.013 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x128x128` | 1.243 ± 0.007 | - | 1.255 ± 0.018 | 3.098 ± 0.014 | 8.031 ± 0.548 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x32x32` | 0.092 ± 0.002 | - | 0.096 ± 0.002 | 0.210 ± 0.002 | 0.153 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | f64 | 4 | `8x8x8` | 0.019 ± 0.000 | - | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.140 ± 0.005 | - | 0.113 ± 0.002 | 0.076 ± 0.001 | 0.184 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.217 ± 0.001 | - | 0.196 ± 0.011 | 0.117 ± 0.001 | 0.286 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.597 ± 0.022 | - | 0.585 ± 0.010 | 0.334 ± 0.010 | 0.587 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x128x128,rhs=1` | 0.077 ± 0.001 | - | 0.080 ± 0.002 | 0.113 ± 0.004 | 0.133 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.001 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.001 | 0.047 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x128x128,rhs=1` | 0.579 ± 0.016 | - | 0.614 ± 0.015 | 0.808 ± 0.001 | 0.828 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x32x32,rhs=1` | 0.040 ± 0.001 | - | 0.046 ± 0.001 | 0.057 ± 0.001 | 0.080 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.013 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 1 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.143 ± 0.000 | - | 0.196 ± 0.002 | 0.100 ± 0.004 | 0.184 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.107 ± 0.001 | - | 0.125 ± 0.004 | 0.133 ± 0.003 | 0.283 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.249 ± 0.032 | - | 0.279 ± 0.011 | 0.300 ± 0.013 | 0.640 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x128x128,rhs=1` | 0.110 ± 0.007 | - | 0.126 ± 0.001 | 0.149 ± 0.005 | 0.122 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x32x32,rhs=1` | 0.008 ± 0.001 | - | 0.016 ± 0.000 | 0.026 ± 0.003 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.016 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.017 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.011 ± 0.001 | 0.017 ± 0.002 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x128x128,rhs=1` | 0.276 ± 0.007 | - | 0.325 ± 0.017 | 0.451 ± 0.015 | 0.588 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.019 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x32x32,rhs=1` | 0.029 ± 0.000 | - | 0.038 ± 0.001 | 0.049 ± 0.005 | 0.118 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.016 ± 0.000 | 0.022 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x2x2` | 0.939 ± 0.010 | - | 0.943 ± 0.006 | 1.183 ± 0.014 | 1.618 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x4x4` | 3.027 ± 0.011 | - | 3.027 ± 0.033 | 3.971 ± 0.014 | 4.251 ± 0.218 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1024x8x8` | 9.605 ± 0.034 | - | 9.601 ± 0.032 | 12.011 ± 0.115 | 11.895 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x128x128` | 3.212 ± 0.011 | - | 3.203 ± 0.013 | 4.654 ± 0.008 | 3.434 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x32x32` | 0.150 ± 0.003 | - | 0.150 ± 0.002 | 0.177 ± 0.010 | 0.174 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | 0.018 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x64x24` | 0.125 ± 0.004 | - | 0.129 ± 0.002 | 0.163 ± 0.011 | 0.165 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `1x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.021 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `3x8x8` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | 0.044 ± 0.001 | 0.048 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `4x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | 0.056 ± 0.000 | 0.061 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x128x128` | 25.607 ± 0.046 | - | 25.525 ± 0.051 | 37.116 ± 0.093 | 27.659 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x2x2` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.000 | 0.024 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x32x32` | 1.157 ± 0.009 | - | 1.155 ± 0.005 | 1.336 ± 0.014 | 1.201 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x4x4` | 0.026 ± 0.000 | - | 0.028 ± 0.001 | 0.040 ± 0.001 | 0.045 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 1 | `8x8x8` | 0.076 ± 0.001 | - | 0.077 ± 0.001 | 0.103 ± 0.001 | 0.203 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x2x2` | 0.405 ± 0.010 | - | 0.409 ± 0.011 | 1.149 ± 0.022 | 1.604 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x4x4` | 1.118 ± 0.046 | - | 1.112 ± 0.005 | 3.938 ± 0.011 | 1.991 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1024x8x8` | 3.238 ± 0.270 | - | 3.275 ± 0.021 | 14.455 ± 0.026 | 6.031 ± 0.379 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x128x128` | 3.264 ± 0.032 | - | 3.269 ± 0.033 | 4.005 ± 0.146 | 4.527 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | 0.010 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x32x32` | 0.150 ± 0.025 | - | 0.207 ± 0.003 | 0.270 ± 0.015 | 0.197 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x64x24` | 0.126 ± 0.002 | - | 0.167 ± 0.002 | 0.234 ± 0.012 | 0.155 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.009 ± 0.004 | 0.014 ± 0.002 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x4x4` | 0.012 ± 0.002 | - | 0.017 ± 0.000 | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `3x8x8` | 0.031 ± 0.000 | - | 0.041 ± 0.002 | 0.043 ± 0.001 | 0.048 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | 0.015 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x4x4` | 0.015 ± 0.001 | - | 0.021 ± 0.000 | 0.022 ± 0.001 | 0.029 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.051 ± 0.002 | 0.056 ± 0.004 | 0.061 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x128x128` | 11.906 ± 0.132 | - | 11.841 ± 0.133 | 31.846 ± 0.182 | 60.343 ± 6.673 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.022 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x32x32` | 0.472 ± 0.015 | - | 0.489 ± 0.027 | 1.999 ± 0.014 | 0.677 ± 0.093 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x4x4` | 0.027 ± 0.000 | - | 0.038 ± 0.002 | 0.038 ± 0.001 | 0.045 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | c64 | 4 | `8x8x8` | 0.077 ± 0.001 | - | 0.098 ± 0.001 | 0.102 ± 0.001 | 0.127 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x2x2` | 0.736 ± 0.004 | - | 0.737 ± 0.009 | 0.837 ± 0.027 | 0.970 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x4x4` | 2.526 ± 0.015 | - | 2.538 ± 0.012 | 3.362 ± 0.034 | 3.115 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1024x8x8` | 9.290 ± 0.027 | - | 9.284 ± 0.005 | 10.431 ± 0.056 | 9.790 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x128x128` | 1.806 ± 0.018 | - | 1.808 ± 0.017 | 2.011 ± 0.011 | 1.828 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x32x32` | 0.112 ± 0.002 | - | 0.114 ± 0.002 | 0.125 ± 0.005 | 0.139 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x64x24` | 0.082 ± 0.004 | - | 0.080 ± 0.004 | 0.099 ± 0.004 | 0.120 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `3x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | 0.038 ± 0.001 | 0.039 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x4x4` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | 0.020 ± 0.000 | 0.025 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `4x8x8` | 0.038 ± 0.001 | - | 0.040 ± 0.000 | 0.047 ± 0.001 | 0.049 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x128x128` | 14.321 ± 0.069 | - | 14.320 ± 0.050 | 15.926 ± 0.090 | 14.340 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x2x2` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x32x32` | 0.869 ± 0.012 | - | 0.867 ± 0.005 | 0.915 ± 0.006 | 0.902 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x4x4` | 0.022 ± 0.000 | - | 0.024 ± 0.001 | 0.034 ± 0.002 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 1 | `8x8x8` | 0.074 ± 0.000 | - | 0.076 ± 0.000 | 0.086 ± 0.001 | 0.099 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x2x2` | 0.734 ± 0.002 | - | 1.101 ± 0.362 | 0.796 ± 0.400 | 0.962 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x4x4` | 0.936 ± 0.002 | - | 0.938 ± 0.002 | 3.296 ± 0.023 | 1.536 ± 0.139 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1024x8x8` | 3.034 ± 0.014 | - | 3.041 ± 0.014 | 12.970 ± 0.066 | 4.871 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x128x128` | 1.830 ± 0.029 | - | 1.819 ± 0.106 | 2.349 ± 0.012 | 2.536 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x32x32` | 0.114 ± 0.002 | - | 0.154 ± 0.001 | 0.188 ± 0.006 | 0.128 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x4x4` | 0.006 ± 0.001 | - | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x64x24` | 0.081 ± 0.003 | - | 0.110 ± 0.002 | 0.146 ± 0.005 | 0.130 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `1x8x8` | 0.013 ± 0.003 | - | 0.016 ± 0.000 | 0.018 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.016 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `3x8x8` | 0.030 ± 0.001 | - | 0.038 ± 0.002 | 0.036 ± 0.001 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.019 ± 0.000 | 0.020 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `4x8x8` | 0.039 ± 0.000 | - | 0.049 ± 0.002 | 0.046 ± 0.000 | 0.048 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x128x128` | 6.212 ± 0.042 | - | 6.232 ± 0.034 | 18.393 ± 0.604 | 21.181 ± 6.571 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.018 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x32x32` | 0.341 ± 0.013 | - | 0.351 ± 0.920 | 1.405 ± 0.013 | 0.538 ± 0.164 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x4x4` | 0.023 ± 0.000 | - | 0.033 ± 0.001 | 0.033 ± 0.000 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | f64 | 4 | `8x8x8` | 0.075 ± 0.001 | - | 0.095 ± 0.001 | 0.086 ± 0.001 | 0.107 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x2x2` | 0.449 ± 0.007 | - | unsupported | 0.262 ± 0.006 | 0.530 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x4x4` | 1.589 ± 0.013 | - | unsupported | 1.414 ± 0.011 | 1.974 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1024x8x8` | 4.499 ± 0.019 | - | unsupported | 3.928 ± 0.057 | 5.127 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x128x128` | 1.034 ± 0.003 | - | unsupported | 0.953 ± 0.011 | 0.938 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | 0.006 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x32x32` | 0.051 ± 0.001 | - | unsupported | 0.049 ± 0.002 | 0.054 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x64x24` | 0.039 ± 0.001 | - | unsupported | 0.063 ± 0.017 | 0.049 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `3x8x8` | 0.015 ± 0.000 | - | unsupported | 0.018 ± 0.001 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | 0.012 ± 0.001 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `4x8x8` | 0.019 ± 0.000 | - | unsupported | 0.022 ± 0.001 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x128x128` | 8.248 ± 0.038 | - | unsupported | 7.374 ± 0.065 | 7.281 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x32x32` | 0.388 ± 0.009 | - | unsupported | 0.332 ± 0.010 | 0.382 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x4x4` | 0.013 ± 0.000 | - | unsupported | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | unsupported | 0.038 ± 0.006 | 0.048 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x2x2` | 0.447 ± 0.006 | - | unsupported | 0.401 ± 0.010 | 0.516 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x4x4` | 0.574 ± 0.011 | - | unsupported | 1.401 ± 0.012 | 1.024 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1024x8x8` | 1.501 ± 0.013 | - | unsupported | 5.625 ± 0.021 | 2.646 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x128x128` | 1.156 ± 0.041 | - | unsupported | 1.186 ± 0.013 | 1.372 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | 0.008 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x32x32` | 0.063 ± 0.001 | - | unsupported | 0.066 ± 0.004 | 0.054 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | 0.010 ± 0.001 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x64x24` | 0.051 ± 0.003 | - | unsupported | 0.055 ± 0.003 | 0.062 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | 0.014 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `3x8x8` | 0.019 ± 0.001 | - | unsupported | 0.018 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | 0.017 ± 0.003 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `4x8x8` | 0.024 ± 0.000 | - | unsupported | 0.022 ± 0.000 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x128x128` | 2.709 ± 0.013 | - | unsupported | 9.221 ± 0.085 | 12.606 ± 3.164 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x2x2` | 0.005 ± 0.001 | - | unsupported | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x32x32` | 0.144 ± 0.010 | - | unsupported | 0.335 ± 0.017 | 0.236 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x4x4` | 0.014 ± 0.000 | - | unsupported | 0.025 ± 0.002 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | f64 | 4 | `8x8x8` | 0.046 ± 0.002 | - | unsupported | 0.038 ± 0.001 | 0.050 ± 0.024 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x16x16,rhs=1` | 1.212 ± 0.013 | - | unsupported | 0.786 ± 0.007 | 2.741 ± 0.045 | 2.083 ± 0.019 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x2x2,rhs=1` | 0.081 ± 0.000 | - | unsupported | 0.047 ± 0.002 | 0.089 ± 0.003 | 0.107 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x4x4,rhs=1` | 0.156 ± 0.005 | - | unsupported | 0.071 ± 0.001 | 0.148 ± 0.003 | 0.174 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 1 | `1024x8x8,rhs=1` | 0.439 ± 0.013 | - | unsupported | 0.202 ± 0.001 | 0.377 ± 0.011 | 0.631 ± 0.016 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x16x16,rhs=1` | 0.483 ± 0.016 | - | unsupported | 0.388 ± 0.013 | 0.838 ± 0.028 | 1.211 ± 0.880 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x2x2,rhs=1` | 0.142 ± 0.003 | - | unsupported | 0.048 ± 0.003 | 0.070 ± 0.002 | 0.082 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x4x4,rhs=1` | 0.250 ± 0.011 | - | unsupported | 0.059 ± 0.001 | 0.141 ± 0.005 | 0.139 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | f64 | 4 | `1024x8x8,rhs=1` | 0.180 ± 0.011 | - | unsupported | 0.123 ± 0.001 | 0.417 ± 0.017 | 0.595 ± 0.037 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.528 ± 0.011 | - | unsupported | 0.303 ± 0.008 | 0.632 ± 0.013 | 0.289 ± 0.007 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.042 ± 0.000 | - | unsupported | 0.034 ± 0.000 | 0.131 ± 0.004 | 0.054 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.052 ± 0.000 | - | unsupported | 0.050 ± 0.000 | 0.162 ± 0.016 | 0.084 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.165 ± 0.001 | - | unsupported | 0.139 ± 0.002 | 0.300 ± 0.094 | 0.143 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.268 ± 0.011 | - | unsupported | 0.432 ± 0.008 | 0.637 ± 0.012 | 0.288 ± 0.020 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.072 ± 0.002 | - | unsupported | 0.055 ± 0.002 | 0.127 ± 0.005 | 0.054 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.090 ± 0.002 | - | unsupported | 0.076 ± 0.002 | 0.157 ± 0.003 | 0.082 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.110 ± 0.002 | - | unsupported | 0.182 ± 0.010 | 0.269 ± 0.018 | 0.143 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x16x16,rhs=1` | 0.287 ± 0.009 | - | 0.264 ± 0.014 | 0.161 ± 0.001 | 0.287 ± 0.010 | 0.163 ± 0.048 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x2x2,rhs=1` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | 0.056 ± 0.001 | 0.056 ± 0.001 | 0.042 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x4x4,rhs=1` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | 0.068 ± 0.001 | 0.069 ± 0.004 | 0.061 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 1 | `1024x8x8,rhs=1` | 0.102 ± 0.004 | - | 0.107 ± 0.001 | 0.096 ± 0.001 | 0.123 ± 0.002 | 0.094 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x16x16,rhs=1` | 0.119 ± 0.001 | - | 0.127 ± 0.002 | 0.209 ± 0.004 | 0.325 ± 0.069 | 0.166 ± 0.007 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x2x2,rhs=1` | 0.052 ± 0.002 | - | 0.057 ± 0.002 | 0.094 ± 0.001 | 0.058 ± 0.001 | 0.044 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x4x4,rhs=1` | 0.037 ± 0.000 | - | 0.067 ± 0.002 | 0.110 ± 0.001 | 0.071 ± 0.004 | 0.062 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | f64 | 4 | `1024x8x8,rhs=1` | 0.054 ± 0.001 | - | 0.057 ± 0.001 | 0.141 ± 0.003 | 0.135 ± 0.010 | 0.096 ± 0.002 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 1 | `1536x1536` | 27.573 ± 0.555 | - | 28.554 ± 0.549 | 54.051 ± 0.220 | 60.804 ± 1.137 | 45.550 ± 12.191 | - |
| cpu/linalg_uncovered | `cholesky` | f64 | 4 | `1536x1536` | 15.633 ± 0.069 | - | 15.812 ± 0.181 | 20.366 ± 0.326 | 43.977 ± 8.734 | 32.040 ± 14.967 | - |
| cpu/linalg_uncovered | `det` | f64 | 1 | `1024x1024` | 17.862 ± 0.453 | - | 17.165 ± 0.630 | 21.765 ± 0.162 | 20.590 ± 0.171 | 18.219 ± 3.234 | - |
| cpu/linalg_uncovered | `det` | f64 | 4 | `1024x1024` | 13.373 ± 0.105 | - | 9.961 ± 0.174 | 9.578 ± 0.205 | 12.237 ± 0.073 | 10.505 ± 0.098 | - |
| cpu/linalg_uncovered | `eig` | f64 | 1 | `160x160` | 6.188 ± 0.017 | - | 6.203 ± 0.031 | 6.520 ± 0.030 | 6.171 ± 0.043 | 5.938 ± 0.175 | - |
| cpu/linalg_uncovered | `eig` | f64 | 4 | `160x160` | 8.451 ± 0.041 | - | 8.465 ± 0.051 | 9.072 ± 0.036 | 8.954 ± 0.143 | 8.663 ± 0.114 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 1 | `192x192` | 7.567 ± 0.057 | - | 7.737 ± 0.023 | 7.180 ± 0.018 | 7.543 ± 0.118 | 6.996 ± 0.076 | - |
| cpu/linalg_uncovered | `eigvals` | f64 | 4 | `192x192` | 11.150 ± 0.083 | - | 11.173 ± 0.012 | 9.790 ± 0.098 | 10.859 ± 0.086 | 10.357 ± 0.045 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 1 | `512x512` | 16.691 ± 0.028 | - | 16.879 ± 0.055 | 15.741 ± 0.037 | 31.847 ± 0.111 | 10.905 ± 0.246 | - |
| cpu/linalg_uncovered | `eigvalsh` | f64 | 4 | `512x512` | 14.448 ± 0.133 | - | 14.361 ± 0.112 | 12.790 ± 0.111 | 26.722 ± 3.150 | 9.290 ± 0.200 | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `256x128` | 0.247 ± 0.004 | 0.255 ± 0.008 | unsupported | 0.503 ± 0.009 | 0.613 ± 0.031 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 1 | `768x384` | 4.600 ± 0.012 | 4.724 ± 0.041 | unsupported | 7.157 ± 0.096 | 7.681 ± 0.039 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `256x128` | 0.276 ± 0.002 | 0.304 ± 0.003 | unsupported | 0.416 ± 0.003 | 1.404 ± 1.226 | - | - |
| cpu/linalg_uncovered | `householder_qr` | f64 | 4 | `768x384` | 3.296 ± 0.102 | 3.360 ± 0.018 | unsupported | 4.689 ± 0.083 | 9.010 ± 0.459 | - | - |
| cpu/linalg_uncovered | `inv` | f64 | 1 | `768x768` | 26.181 ± 0.759 | - | 26.368 ± 0.178 | 37.295 ± 0.758 | 35.340 ± 10.199 | 24.585 ± 1.906 | - |
| cpu/linalg_uncovered | `inv` | f64 | 4 | `768x768` | 15.152 ± 0.094 | - | 14.711 ± 0.114 | 18.414 ± 0.066 | 19.697 ± 0.601 | 13.776 ± 3.163 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 1 | `768x384,rhs=16` | - | 12.811 ± 0.014 | 12.727 ± 0.075 | 7.433 ± 0.052 | 45.504 ± 0.325 | 6.314 ± 0.171 | - |
| cpu/linalg_uncovered | `lstsq` | f64 | 4 | `768x384,rhs=16` | - | 7.938 ± 0.318 | 8.019 ± 0.057 | 5.084 ± 0.150 | 44.389 ± 0.882 | 4.633 ± 0.069 | - |
| cpu/linalg_uncovered | `lu` | f64 | 1 | `1024x1024` | 17.735 ± 0.059 | - | 17.654 ± 0.188 | 28.471 ± 0.145 | 27.244 ± 0.206 | 26.740 ± 15.824 | - |
| cpu/linalg_uncovered | `lu` | f64 | 4 | `1024x1024` | 13.090 ± 0.055 | - | 13.025 ± 0.153 | 13.756 ± 0.546 | 19.180 ± 1.083 | 20.663 ± 12.891 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 1 | `2048x2048` | 0.682 ± 0.016 | - | 0.638 ± 0.051 | 0.941 ± 0.013 | 18.874 ± 0.609 | 2.410 ± 0.022 | - |
| cpu/linalg_uncovered | `norm_fro` | f64 | 4 | `2048x2048` | 0.642 ± 0.022 | - | 0.372 ± 0.203 | 0.953 ± 0.031 | 2.821 ± 0.140 | 2.306 ± 0.008 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 1 | `512x256` | 13.109 ± 0.122 | - | 12.923 ± 0.241 | 17.113 ± 0.257 | 16.298 ± 0.026 | 15.971 ± 0.153 | - |
| cpu/linalg_uncovered | `pinv` | f64 | 4 | `512x256` | 14.650 ± 0.389 | - | 14.298 ± 0.515 | 13.791 ± 0.111 | 17.574 ± 1.131 | 15.690 ± 1.798 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 1 | `512x256` | 13.591 ± 0.105 | - | 12.947 ± 0.310 | 17.017 ± 0.076 | 16.522 ± 0.159 | 15.937 ± 1.619 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | f64 | 4 | `512x256` | 14.492 ± 0.465 | - | 13.925 ± 0.737 | 13.912 ± 0.139 | 17.210 ± 0.588 | 15.830 ± 2.351 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `256x128` | 0.801 ± 0.005 | 0.805 ± 0.007 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 1 | `768x384` | 18.703 ± 0.657 | 18.512 ± 0.249 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `256x128` | 0.821 ± 0.012 | 0.782 ± 0.029 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | f64 | 4 | `768x384` | 11.144 ± 0.770 | 11.563 ± 0.339 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `256x128` | 0.802 ± 0.006 | 0.803 ± 0.010 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 1 | `768x384` | 18.081 ± 0.185 | 18.126 ± 0.035 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `256x128` | 0.822 ± 0.020 | 0.792 ± 0.001 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | f64 | 4 | `768x384` | 10.797 ± 0.561 | 11.276 ± 0.603 | unsupported | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 1 | `1024x1024` | 18.267 ± 0.490 | - | 16.797 ± 0.922 | 21.717 ± 0.264 | 20.709 ± 0.175 | 18.523 ± 1.438 | - |
| cpu/linalg_uncovered | `slogdet` | f64 | 4 | `1024x1024` | 13.503 ± 0.189 | - | 9.865 ± 0.241 | 9.746 ± 0.249 | 12.130 ± 0.100 | 10.529 ± 5.570 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 1 | `768x384` | - | 43.053 ± 0.155 | 42.271 ± 0.203 | 51.675 ± 0.297 | 49.610 ± 0.204 | 49.539 ± 1.647 | - |
| cpu/linalg_uncovered | `svd_full` | f64 | 4 | `768x384` | - | 26.376 ± 0.039 | 26.781 ± 0.176 | 32.275 ± 0.264 | 42.886 ± 0.462 | 41.362 ± 6.913 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 1 | `4096x4096,rhs=64` | 27.071 ± 0.323 | - | 27.380 ± 0.439 | 25.675 ± 0.138 | 128.232 ± 2.485 | 25.728 ± 0.159 | - |
| cpu/linalg_uncovered | `triangular_solve` | f64 | 4 | `4096x4096,rhs=64` | 14.516 ± 0.595 | - | 14.810 ± 0.126 | 21.292 ± 6.256 | 118.570 ± 12.523 | 17.711 ± 0.151 | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.079 ± 0.001 | unsupported | 0.084 ± 0.004 | 0.030 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | f32 | 1 | `4096x256` | 1.258 ± 0.004 | 1.247 ± 0.004 | unsupported | 1.356 ± 0.010 | 0.512 ± 0.555 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | 0.048 ± 0.000 | 0.048 ± 0.004 | unsupported | 0.065 ± 0.029 | 0.113 ± 0.031 | - | - |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | 0.572 ± 0.003 | 0.575 ± 0.002 | unsupported | 1.070 ± 0.007 | 0.189 ± 0.271 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `1024x64` | 0.038 ± 0.000 | 0.038 ± 0.001 | unsupported | 0.038 ± 0.001 | 0.186 ± 0.016 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 1 | `4096x256` | 0.628 ± 0.002 | 0.612 ± 0.003 | unsupported | 1.287 ± 0.018 | 2.070 ± 0.057 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.028 ± 0.000 | unsupported | 0.076 ± 0.012 | 0.119 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | 0.290 ± 0.006 | 0.295 ± 0.113 | unsupported | 0.689 ± 0.010 | 0.873 ± 0.018 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `1024x64` | 0.105 ± 0.000 | 0.106 ± 0.001 | unsupported | 0.111 ± 0.003 | 0.155 ± 0.016 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 1 | `4096x256` | 1.691 ± 0.002 | 1.685 ± 0.008 | unsupported | 2.509 ± 0.024 | 1.567 ± 0.059 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | 0.058 ± 0.001 | 0.058 ± 0.000 | unsupported | 0.053 ± 0.000 | 0.100 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | 0.773 ± 0.041 | 0.773 ± 0.006 | unsupported | 0.793 ± 0.017 | 0.806 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `1024x64` | 0.049 ± 0.005 | 0.060 ± 0.005 | unsupported | 0.083 ± 0.000 | 0.155 ± 0.005 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 1 | `4096x256` | 0.580 ± 0.013 | 0.625 ± 0.041 | unsupported | 0.681 ± 0.006 | 1.614 ± 0.029 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `1024x64` | 0.116 ± 0.006 | 0.138 ± 0.002 | unsupported | 0.032 ± 0.000 | 0.140 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm` | f32 | 4 | `4096x256` | 0.417 ± 0.021 | 0.429 ± 0.014 | unsupported | 0.294 ± 0.003 | 0.989 ± 0.021 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `1024x64` | 0.069 ± 0.002 | 0.079 ± 0.002 | unsupported | 0.045 ± 0.002 | 0.200 ± 0.001 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 1 | `4096x256` | 0.862 ± 0.019 | 0.926 ± 0.074 | unsupported | 0.720 ± 0.020 | 2.458 ± 0.088 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `1024x64` | 0.141 ± 0.004 | 0.155 ± 0.001 | unsupported | 0.023 ± 0.000 | 0.188 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax` | f32 | 4 | `4096x256` | 0.557 ± 0.023 | 0.579 ± 0.017 | unsupported | 0.312 ± 0.005 | 1.487 ± 0.120 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `1024x64` | 0.083 ± 0.005 | 0.100 ± 0.003 | unsupported | unsupported | 0.218 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 1 | `4096x256` | 1.070 ± 0.012 | 1.106 ± 0.048 | unsupported | unsupported | 3.234 ± 0.045 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `1024x64` | 0.167 ± 0.006 | 0.195 ± 0.002 | unsupported | unsupported | 0.222 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax` | f32 | 4 | `4096x256` | 0.706 ± 0.013 | 0.783 ± 0.050 | unsupported | unsupported | 1.784 ± 0.119 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `1024x64` | 0.008 ± 0.000 | 0.011 ± 0.000 | unsupported | 0.010 ± 0.000 | 0.037 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 1 | `4096x256` | 0.079 ± 0.002 | 0.081 ± 0.002 | unsupported | 0.060 ± 0.002 | 0.255 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.023 ± 0.001 | unsupported | 0.011 ± 0.000 | 0.028 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean` | f32 | 4 | `4096x256` | 0.066 ± 0.002 | 0.071 ± 0.001 | unsupported | 0.038 ± 0.001 | 0.162 ± 0.005 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `1024x64` | 0.024 ± 0.004 | 0.032 ± 0.005 | unsupported | 0.029 ± 0.002 | 0.138 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 1 | `4096x256` | 0.319 ± 0.012 | 0.335 ± 0.009 | unsupported | 0.439 ± 0.042 | 1.539 ± 0.025 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `1024x64` | 0.059 ± 0.004 | 0.072 ± 0.002 | unsupported | 0.052 ± 0.001 | 0.118 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | f32 | 4 | `4096x256` | 0.225 ± 0.012 | 0.243 ± 0.036 | unsupported | 0.207 ± 0.014 | 0.894 ± 0.067 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | 0.026 ± 0.001 | 0.026 ± 0.000 | unsupported | 0.028 ± 0.000 | 0.150 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | 0.449 ± 0.004 | 0.431 ± 0.006 | unsupported | 1.222 ± 0.007 | 1.423 ± 0.023 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | 0.022 ± 0.001 | 0.022 ± 0.000 | unsupported | 0.059 ± 0.001 | 0.098 ± 0.007 | - | - |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | 0.202 ± 0.001 | 0.209 ± 0.009 | unsupported | 0.669 ± 0.042 | 0.732 ± 0.083 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | unsupported | 0.030 ± 0.000 | 0.153 ± 0.001 | - | - |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | 0.466 ± 0.002 | 0.449 ± 0.001 | unsupported | 1.244 ± 0.025 | 1.424 ± 0.039 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.023 ± 0.000 | unsupported | 0.060 ± 0.001 | 0.098 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | 0.209 ± 0.006 | 0.217 ± 0.002 | unsupported | 0.668 ± 0.009 | 0.776 ± 0.130 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `1024x64` | 0.067 ± 0.000 | 0.079 ± 0.003 | unsupported | 0.049 ± 0.000 | 0.201 ± 0.010 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 1 | `4096x256` | 0.866 ± 0.014 | 0.887 ± 0.011 | unsupported | 0.796 ± 0.056 | 2.364 ± 0.053 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `1024x64` | 0.132 ± 0.010 | 0.149 ± 0.039 | unsupported | 0.023 ± 0.000 | 0.182 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax` | f32 | 4 | `4096x256` | 0.568 ± 0.007 | 0.597 ± 0.009 | unsupported | 0.304 ± 0.001 | 1.364 ± 0.029 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `1024x64` | 0.091 ± 0.000 | 0.092 ± 0.000 | unsupported | 0.099 ± 0.004 | 0.273 ± 0.004 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 1 | `4096x256` | 1.478 ± 0.002 | 1.468 ± 0.003 | unsupported | 2.343 ± 0.028 | 3.436 ± 0.029 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | 0.048 ± 0.003 | 0.048 ± 0.001 | unsupported | 0.114 ± 0.001 | 0.179 ± 0.026 | - | - |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | 0.618 ± 0.005 | 0.618 ± 0.007 | unsupported | 1.064 ± 0.024 | 1.738 ± 0.090 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `1024x64` | 0.528 ± 0.002 | 1.089 ± 0.039 | unsupported | 0.224 ± 0.003 | 0.140 ± 0.000 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 1 | `4096x256` | 10.517 ± 0.088 | 18.739 ± 0.653 | unsupported | 4.575 ± 0.066 | 1.435 ± 0.040 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `1024x64` | 0.464 ± 0.003 | 1.146 ± 0.041 | unsupported | 0.208 ± 0.002 | 0.102 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis` | f32 | 4 | `4096x256` | 7.368 ± 0.078 | 18.164 ± 0.384 | unsupported | 1.909 ± 0.053 | 0.888 ± 0.212 | - | - |
| cpu/output_reuse | `add_into` | f64 | 1 | `33554432` | 23.795 ± 0.451 | - | unsupported | 21.686 ± 0.142 | - | 22.913 ± 0.311 | 70.332 ± 0.826 |
| cpu/output_reuse | `add_into` | f64 | 4 | `33554432` | 20.844 ± 0.313 | - | unsupported | 21.959 ± 5.165 | - | 23.254 ± 0.243 | 27.757 ± 0.869 |
| cpu/output_reuse | `conj_into` | c64 | 1 | `16777216` | 17.125 ± 0.518 | - | unsupported | 15.981 ± 0.302 | - | 16.057 ± 0.265 | 15.649 ± 0.724 |
| cpu/output_reuse | `conj_into` | c64 | 4 | `16777216` | 13.840 ± 0.665 | - | unsupported | 14.072 ± 0.106 | - | 19.519 ± 0.379 | 14.260 ± 0.333 |
| cpu/output_reuse | `copy_read_into` | f64 | 1 | `33554432` | 18.238 ± 0.099 | - | unsupported | 16.569 ± 0.417 | - | 19.015 ± 0.101 | - |
| cpu/output_reuse | `copy_read_into` | f64 | 4 | `33554432` | 13.992 ± 0.347 | - | unsupported | 14.063 ± 0.137 | - | 19.126 ± 0.168 | - |
| cpu/output_reuse | `div_into` | f64 | 1 | `33554432` | 23.991 ± 0.990 | - | unsupported | 24.181 ± 1.352 | - | 25.781 ± 1.502 | 72.298 ± 0.739 |
| cpu/output_reuse | `div_into` | f64 | 4 | `33554432` | 20.657 ± 0.600 | - | unsupported | 20.827 ± 0.724 | - | 26.033 ± 0.114 | 27.285 ± 0.461 |
| cpu/output_reuse | `dot_general_read_into` | f64 | 1 | `1024x1024` | 38.622 ± 0.380 | - | unsupported | 43.300 ± 0.159 | - | 39.461 ± 0.348 | - |
| cpu/output_reuse | `dot_general_read_into` | f64 | 4 | `1024x1024` | 19.338 ± 0.062 | - | unsupported | 22.484 ± 0.535 | - | 19.486 ± 0.147 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 1 | `1024x1024` | 39.076 ± 0.523 | - | unsupported | 43.417 ± 0.309 | - | 39.717 ± 0.119 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | f64 | 4 | `1024x1024` | 19.334 ± 0.110 | - | unsupported | 22.557 ± 1.119 | - | 19.371 ± 0.065 | - |
| cpu/output_reuse | `mul_into` | f64 | 1 | `33554432` | 23.931 ± 0.475 | - | unsupported | 22.279 ± 0.461 | - | 23.621 ± 0.664 | 70.990 ± 0.836 |
| cpu/output_reuse | `mul_into` | f64 | 4 | `33554432` | 20.455 ± 0.756 | - | unsupported | 21.021 ± 3.243 | - | 25.783 ± 1.064 | 27.874 ± 1.181 |
| cpu/output_reuse | `neg_into` | f64 | 1 | `33554432` | 17.022 ± 0.837 | - | unsupported | 16.833 ± 0.691 | - | 14.745 ± 0.307 | 56.356 ± 0.540 |
| cpu/output_reuse | `neg_into` | f64 | 4 | `33554432` | 13.637 ± 0.116 | - | unsupported | 14.185 ± 0.256 | - | 19.213 ± 1.510 | 20.796 ± 0.149 |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `256x256,rhs=16` | 0.430 ± 0.005 | unsupported | unsupported | 0.768 ± 0.008 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 1 | `768x768,rhs=16` | 7.391 ± 0.022 | unsupported | unsupported | 10.981 ± 0.330 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `256x256,rhs=16` | 0.477 ± 0.008 | unsupported | unsupported | 0.516 ± 0.008 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | f64 | 4 | `768x768,rhs=16` | 5.060 ± 0.077 | unsupported | unsupported | 5.563 ± 0.075 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | f64 | 1 | `33554432` | 23.574 ± 1.539 | - | unsupported | 21.644 ± 0.149 | - | 23.299 ± 0.154 | 70.532 ± 1.353 |
| cpu/output_reuse | `sub_into` | f64 | 4 | `33554432` | 21.016 ± 0.762 | - | unsupported | 20.977 ± 0.203 | - | 25.615 ± 1.881 | 27.540 ± 0.925 |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 1 | `8192x1 -> 8192x4096` | 88.605 ± 6.053 | - | 0.001 ± 0.000 | 86.340 ± 2.470 | 85.881 ± 3.410 | 109.745 ± 5.021 | - |
| cpu/structural_shape | `broadcast_in_dim` | f64 | 4 | `8192x1 -> 8192x4096` | 42.413 ± 0.652 | - | 0.002 ± 0.000 | 29.085 ± 0.810 | 51.355 ± 9.975 | 110.615 ± 4.047 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 1 | `33554432` | 55.622 ± 3.090 | - | 58.503 ± 3.570 | 58.349 ± 2.950 | 61.995 ± 3.594 | 70.180 ± 3.242 | - |
| cpu/structural_shape | `cast_f64_f32` | f64->f32 | 4 | `33554432` | 20.981 ± 0.067 | - | 20.726 ± 0.268 | 20.782 ± 0.756 | 33.338 ± 0.668 | 70.434 ± 4.983 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 1 | `8192 -> 8192x8192` | 178.251 ± 10.184 | - | 177.987 ± 8.712 | 175.280 ± 4.798 | 175.083 ± 3.063 | 196.676 ± 10.658 | - |
| cpu/structural_shape | `embed_diagonal` | f64 | 4 | `8192 -> 8192x8192` | 59.175 ± 0.898 | - | 59.187 ± 0.706 | 58.054 ± 2.147 | 89.240 ± 12.118 | 205.000 ± 9.325 | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 1 | `8388608x2x2 -> 8388608x2` | 52.546 ± 2.188 | - | 52.327 ± 4.996 | 59.527 ± 5.673 | 59.483 ± 4.373 | - | - |
| cpu/structural_shape | `extract_diagonal` | f64 | 4 | `8388608x2x2 -> 8388608x2` | 18.247 ± 0.518 | - | 17.664 ± 0.579 | 22.082 ± 2.394 | 32.865 ± 0.918 | - | - |
| cpu/structural_shape | `reshape` | f64 | 1 | `33554432 -> 8192x4096` | 116.184 ± 6.978 | - | 0.002 ± 0.000 | 99.424 ± 2.003 | 101.000 ± 4.243 | 128.160 ± 6.843 | - |
| cpu/structural_shape | `reshape` | f64 | 4 | `33554432 -> 8192x4096` | 35.556 ± 0.646 | - | 0.002 ± 0.000 | 35.347 ± 1.230 | 37.650 ± 5.178 | 128.779 ± 1.877 | - |
| cpu/structural_shape | `transpose` | f64 | 1 | `4096x4096` | 74.334 ± 1.307 | - | 0.001 ± 0.000 | 71.133 ± 1.844 | 65.877 ± 1.757 | 176.467 ± 11.926 | 118.101 ± 4.676 |
| cpu/structural_shape | `transpose` | f64 | 4 | `4096x4096` | 25.976 ± 1.084 | - | 0.002 ± 0.000 | 72.222 ± 0.301 | 34.455 ± 0.326 | 177.117 ± 2.285 | 43.569 ± 1.288 |
| cpu/structural_shape | `tril` | f64 | 1 | `4096x4096` | 49.030 ± 1.493 | - | 49.493 ± 2.043 | 60.366 ± 3.923 | 50.613 ± 2.983 | 67.899 ± 6.512 | - |
| cpu/structural_shape | `tril` | f64 | 4 | `4096x4096` | 20.055 ± 0.299 | - | 20.172 ± 0.281 | 19.773 ± 0.931 | 29.447 ± 3.198 | 67.303 ± 2.561 | - |
| cpu/structural_shape | `triu` | f64 | 1 | `4096x4096` | 48.923 ± 0.815 | - | 48.851 ± 2.450 | 54.125 ± 1.878 | 52.177 ± 2.811 | 68.375 ± 7.059 | - |
| cpu/structural_shape | `triu` | f64 | 4 | `4096x4096` | 19.062 ± 0.514 | - | 18.966 ± 1.574 | 18.303 ± 0.205 | 29.238 ± 2.701 | 68.237 ± 3.649 | - |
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
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 6.049361 | 378085.06 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 2.562154 | 160134.62 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 2.704936 | 169058.50 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.936712 | 183544.50 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 3.367652 | 210478.25 |
| masked_log_softmax_axis1 | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 3.834776 | 239673.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 10.001640 | 625102.50 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 9.915642 | 619727.62 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 3.993061 | 249566.31 |
| reduce_sum_squares_axis0 | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 3.928686 | 245542.88 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 9.811329 | 613208.06 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 8.046998 | 502937.38 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 3.947761 | 246735.06 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 4.080809 | 255050.56 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 122.893070 | 7680816.88 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 114.517038 | 7157314.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 73.599054 | 4599940.88 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 75.588779 | 4724298.69 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 22.459736 | 1403733.50 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 6.651021 | 415688.81 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 4.423440 | 276465.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 4.863132 | 303945.75 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 144.163738 | 9010233.62 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 75.027220 | 4689201.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 52.729108 | 3295569.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 53.762713 | 3360169.56 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.814486 | 800905.38 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 12.873033 | 804564.56 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 299.243203 | 18702700.19 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 296.197443 | 18512340.19 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.141797 | 821362.31 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.514105 | 782131.56 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 178.311299 | 11144456.19 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 185.001984 | 11562624.00 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 12.828436 | 801777.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 12.849878 | 803117.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 289.290238 | 18080639.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 290.008564 | 18125535.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 13.159513 | 822469.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 12.670877 | 791929.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 172.758125 | 10797382.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 180.411324 | 11275707.75 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 1.912291 | 29879.55 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.404104 | 84439.12 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.001305 | 78145.39 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.042016 | 78781.50 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 4.093382 | 511672.75 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.847878 | 1355984.75 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.067898 | 1258487.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.975951 | 1246993.88 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.201153 | 112518.02 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.129736 | 64527.13 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.048969 | 47640.14 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.096991 | 48390.48 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.510523 | 188815.38 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.560890 | 1070111.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.578383 | 572297.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.598554 | 574819.25 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.873402 | 185521.91 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.401446 | 37522.59 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.400243 | 37503.80 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.439022 | 38109.72 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.556331 | 2069541.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.299984 | 1287498.00 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 5.027835 | 628479.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.893296 | 611662.00 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.597962 | 118718.16 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.874792 | 76168.62 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.746425 | 27287.89 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.796239 | 28066.23 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.983154 | 872894.25 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.515093 | 689386.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.322552 | 290319.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.357923 | 294740.38 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.898889 | 154670.14 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.092992 | 110828.00 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 6.728580 | 105134.06 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.760708 | 105636.06 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.535096 | 1566887.00 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 20.073285 | 2509160.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 13.531060 | 1691382.50 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 13.480986 | 1685123.25 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.401235 | 100019.30 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.368765 | 52636.95 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.714098 | 58032.78 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.741138 | 58455.28 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.445000 | 805625.00 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.345458 | 793182.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 6.181286 | 772660.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.183779 | 772972.38 |
| layer_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.936124 | 155251.94 |
| layer_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.288693 | 82635.83 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.131961 | 48936.89 |
| layer_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.840973 | 60015.20 |
| layer_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.910804 | 1613850.50 |
| layer_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.444895 | 680611.88 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.636083 | 579510.38 |
| layer_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 5.002898 | 625362.25 |
| layer_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.963220 | 140050.31 |
| layer_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.077747 | 32464.80 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.425531 | 116023.92 |
| layer_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 8.810199 | 137659.36 |
| layer_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.911077 | 988884.62 |
| layer_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.348850 | 293606.25 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.332272 | 416534.00 |
| layer_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.435795 | 429474.38 |
| log_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.801502 | 200023.47 |
| log_softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.899075 | 45298.05 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.426122 | 69158.16 |
| log_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.079842 | 79372.53 |
| log_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 19.661175 | 2457646.88 |
| log_softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 5.758451 | 719806.38 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.898623 | 862327.88 |
| log_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.405706 | 925713.25 |
| log_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.061631 | 188462.98 |
| log_softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.441892 | 22529.56 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 9.016815 | 140887.73 |
| log_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.908209 | 154815.77 |
| log_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.899750 | 1487468.75 |
| log_softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.492734 | 311591.75 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.456763 | 557095.38 |
| log_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.633015 | 579126.88 |
| masked_softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.930760 | 217668.12 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.311316 | 82989.31 |
| masked_softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.389256 | 99832.12 |
| masked_softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.868819 | 3233602.38 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 8.559678 | 1069959.75 |
| masked_softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.844352 | 1105544.00 |
| masked_softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.239675 | 222494.92 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 10.671884 | 166748.19 |
| masked_softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 12.474692 | 194917.06 |
| masked_softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.275538 | 1784442.25 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.645620 | 705702.50 |
| masked_softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.261795 | 782724.38 |
| reduce_mean | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.360868 | 36888.56 |
| reduce_mean | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.623386 | 9740.41 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.524159 | 8189.98 |
| reduce_mean | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.717376 | 11209.00 |
| reduce_mean | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.039961 | 254995.12 |
| reduce_mean | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.478000 | 59750.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.628232 | 78529.00 |
| reduce_mean | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.647442 | 80930.25 |
| reduce_mean | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.819372 | 28427.69 |
| reduce_mean | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.688082 | 10751.28 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.283968 | 20062.00 |
| reduce_mean | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.483023 | 23172.23 |
| reduce_mean | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.295845 | 161980.62 |
| reduce_mean | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.302600 | 37825.00 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.531951 | 66493.88 |
| reduce_mean | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.567373 | 70921.62 |
| rms_norm | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.827748 | 137933.56 |
| rms_norm | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.834774 | 28668.34 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.540868 | 24076.06 |
| rms_norm | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.029703 | 31714.11 |
| rms_norm | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.315119 | 1539389.88 |
| rms_norm | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.511344 | 438918.00 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.548133 | 318516.62 |
| rms_norm | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.682994 | 335374.25 |
| rms_norm | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.580987 | 118452.92 |
| rms_norm | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.349256 | 52332.12 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.789179 | 59205.92 |
| rms_norm | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.611752 | 72058.62 |
| rms_norm | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.154343 | 894292.88 |
| rms_norm | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.657322 | 207165.25 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.802629 | 225328.62 |
| rms_norm | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.940624 | 242578.00 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.587386 | 149802.91 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.774975 | 27733.98 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.647947 | 25749.17 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.691432 | 26428.62 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.382384 | 1422798.00 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.778469 | 1222308.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.590431 | 448803.88 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.450593 | 431324.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.282509 | 98164.20 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.805434 | 59459.91 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.392900 | 21764.06 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.425137 | 22267.77 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.858399 | 732299.88 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.349578 | 668697.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.612427 | 201553.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.673346 | 209168.25 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 9.803707 | 153182.92 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.889316 | 29520.56 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.716439 | 26819.36 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.741927 | 27217.61 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.388462 | 1423557.75 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.955923 | 1244490.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.725572 | 465696.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.589419 | 448677.38 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.276850 | 98075.78 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.849540 | 60149.06 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.415823 | 22122.23 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.452598 | 22696.84 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.205729 | 775716.12 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.342578 | 667822.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.675079 | 209384.88 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.735960 | 216995.00 |
| softmax | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.876623 | 201197.23 |
| softmax | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.140032 | 49063.00 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.279794 | 66871.78 |
| softmax | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.086612 | 79478.31 |
| softmax | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.909378 | 2363672.25 |
| softmax | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.364810 | 795601.25 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.930209 | 866276.12 |
| softmax | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.095495 | 886936.88 |
| softmax | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.663459 | 182241.55 |
| softmax | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.502953 | 23483.64 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.455301 | 132114.08 |
| softmax | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 9.540252 | 149066.44 |
| softmax | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.913386 | 1364173.25 |
| softmax | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.433094 | 304136.75 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.540608 | 567576.00 |
| softmax | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.778231 | 597278.88 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 17.460985 | 272827.89 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.360144 | 99377.25 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.852960 | 91452.50 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.896765 | 92136.95 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.487283 | 3435910.38 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 18.740086 | 2342510.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.822033 | 1477754.12 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.742274 | 1467784.25 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.484674 | 179448.03 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.265014 | 113515.84 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.069339 | 47958.42 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.100796 | 48449.94 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 13.901332 | 1737666.50 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.509392 | 1063674.00 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.942235 | 617779.38 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.945709 | 618213.62 |
| take_along_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 8.947495 | 139804.61 |
| take_along_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.319141 | 223736.58 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 33.766093 | 527595.20 |
| take_along_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 69.694117 | 1088970.58 |
| take_along_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.478946 | 1434868.25 |
| take_along_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 36.597551 | 4574693.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 84.133695 | 10516711.88 |
| take_along_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 149.908273 | 18738534.12 |
| take_along_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.499882 | 101560.66 |
| take_along_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 13.285850 | 207591.41 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 29.720222 | 464378.47 |
| take_along_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 73.372815 | 1146450.23 |
| take_along_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.102852 | 887856.50 |
| take_along_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.275124 | 1909390.50 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 58.947478 | 7368434.75 |
| take_along_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 145.311157 | 18163894.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 12.290439 | 768152.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 6.885944 | 430371.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 175.702338 | 10981396.12 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 118.250940 | 7390683.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 8.262736 | 516421.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 7.638884 | 477430.25 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 89.011707 | 5563231.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 80.960773 | 5060048.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.018387 | 1149.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002043 | 127.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018057 | 1128.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002063 | 128.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.016935 | 1058.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.007751 | 484.44 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.016805 | 1050.31 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007762 | 485.12 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.017526 | 1095.38 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.005699 | 356.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.017286 | 1080.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006389 | 399.31 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.016154 | 1009.63 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003325 | 207.81 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000090 | 5.62 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.016113 | 1007.06 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003085 | 192.81 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 18.177 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`julia-base`, 49.926 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`julia-base`, 49.926 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 35.493 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`julia-base`, 35.493 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 22.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 24.8x faster than the slowest successful cell (`pytorch-cpu`, 22.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 22.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 15.2x faster than the slowest successful cell (`pytorch-cpu`, 22.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 8.964 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 12.9x faster than the slowest successful cell (`pytorch-cpu`, 8.964 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 8.964 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `jax-cpu` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 22.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `julia-base` is 23.7x faster than the slowest successful cell (`pytorch-cpu`, 22.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 15.5x faster than the slowest successful cell (`pytorch-cpu`, 22.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 22.308 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `julia-base` is 11.7x faster than the slowest successful cell (`pytorch-cpu`, 10.649 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 15.4x faster than the slowest successful cell (`pytorch-cpu`, 10.649 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_axis0` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 10.649 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 51.602 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 51.602 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `jax-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 7.635 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.3x faster than the slowest successful cell (`julia-base`, 7.635 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 27.9x faster than the slowest successful cell (`julia-base`, 7.635 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 26.0x faster than the slowest successful cell (`julia-base`, 7.635 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 6.570 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `pytorch-cpu` is 10.6x faster than the slowest successful cell (`julia-base`, 6.570 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`julia-base`, 6.570 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=1, shape=`4194304 -> 2097152`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 6.570 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 20.7x faster than the slowest successful cell (`julia-base`, 7.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 27.4x faster than the slowest successful cell (`julia-base`, 7.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 25.7x faster than the slowest successful cell (`julia-base`, 7.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 25.3x faster than the slowest successful cell (`julia-base`, 7.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 12.6x faster than the slowest successful cell (`julia-base`, 8.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 16.7x faster than the slowest successful cell (`julia-base`, 8.106 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 11.0x faster than the slowest successful cell (`julia-base`, 7.525 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 21.9x faster than the slowest successful cell (`julia-base`, 7.525 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 29.0x faster than the slowest successful cell (`julia-base`, 7.525 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 27.5x faster than the slowest successful cell (`julia-base`, 7.525 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 5433.6x faster than the slowest successful cell (`julia-base`, 8.330 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`julia-base`, 9.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.6x faster than the slowest successful cell (`julia-base`, 9.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4581.6x faster than the slowest successful cell (`julia-base`, 9.085 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 13.9x faster than the slowest successful cell (`jax-cpu`, 0.026 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.027 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `pytorch-cpu` is 20.0x faster than the slowest successful cell (`jax-cpu`, 18.874 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-direct` is 27.7x faster than the slowest successful cell (`jax-cpu`, 18.874 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=1, shape=`2048x2048`): `tenferro-trace` is 29.6x faster than the slowest successful cell (`jax-cpu`, 18.874 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 13.1x faster than the slowest successful cell (`tenferro-eager`, 18.739 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`1024x64`): `jax-cpu` is 11.3x faster than the slowest successful cell (`tenferro-eager`, 1.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 20.5x faster than the slowest successful cell (`tenferro-eager`, 18.164 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 79410.3x faster than the slowest successful cell (`julia-base`, 109.745 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 60379.1x faster than the slowest successful cell (`julia-base`, 110.615 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 84761.7x faster than the slowest successful cell (`julia-base`, 128.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 68755.5x faster than the slowest successful cell (`julia-base`, 128.779 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 130522.8x faster than the slowest successful cell (`julia-base`, 176.467 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 102261.3x faster than the slowest successful cell (`julia-base`, 177.117 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 151.1x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 175.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 91.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 90.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 168.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 167.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 10938.7 GB/s at 0.002 ms. The conservative physical lower bound is 0.168 ms, so the cell is 109.4x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 8456.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 21.1x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194236.9 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1942.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 146525.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 366.3x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 177536.7 GB/s at 0.002 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1775.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 143318.4 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 358.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 99273.5 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 992.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 77492.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 193.7x faster than the bound.
