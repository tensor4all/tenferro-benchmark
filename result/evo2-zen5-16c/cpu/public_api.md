# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/public_api/20261223_193713/run.yaml`
- Timestamp: `2026-12-23T10:37:13.606959+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 4 8`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/evo2-zen5-16c/cpu/public_api/20261223_193713`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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

- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261223_193713/cpu_public_api_t4_20261223_193713.csv`
- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261223_193713/cpu_public_api_t8_20261223_193713.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.781 ± 0.003 | - | 0.786 ± 0.001 | - | 1.438 ± 0.004 | 1.199 ± 0.077 | 1.266 ± 0.023 | - |
| cpu/complex | `cholesky` | - | c64 | 8 | `448x448` | 0.638 ± 0.002 | - | 0.671 ± 0.004 | - | 0.772 ± 0.006 | 1.406 ± 0.046 | 1.236 ± 0.070 | - |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 18.717 ± 0.407 | - | 18.716 ± 0.851 | - | 18.056 ± 0.112 | 18.183 ± 0.397 | 64.599 ± 0.509 | 37.245 ± 1.184 |
| cpu/complex | `conj` | - | c64 | 8 | `16777216` | 11.891 ± 0.253 | - | 11.682 ± 0.212 | - | 12.759 ± 0.552 | 18.061 ± 0.347 | 69.073 ± 1.710 | 25.922 ± 2.576 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 18.019 ± 0.195 | - | 17.988 ± 0.171 | - | 16.780 ± 0.146 | 17.219 ± 0.302 | 74.902 ± 1.184 | 29.702 ± 2.842 |
| cpu/complex | `div` | - | c64 | 8 | `8388608` | 9.829 ± 0.178 | - | 9.775 ± 0.089 | - | 10.405 ± 0.266 | 16.156 ± 0.151 | 75.753 ± 2.289 | 19.960 ± 1.379 |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 6.276 ± 0.020 | - | 6.266 ± 0.015 | - | 17.702 ± 0.042 | 16.395 ± 0.102 | 7.958 ± 0.432 | - |
| cpu/complex | `dot_general` | - | c64 | 8 | `640x640` | 3.195 ± 0.023 | - | 3.191 ± 0.014 | - | 6.682 ± 0.019 | 8.820 ± 0.226 | 4.233 ± 0.278 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 6.275 ± 0.018 | - | unsupported | - | 17.821 ± 0.037 | 16.700 ± 0.656 | 7.985 ± 0.415 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 8 | `640x640` | 3.188 ± 0.013 | - | unsupported | - | 6.810 ± 0.017 | 8.914 ± 0.337 | 4.331 ± 0.415 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 5.372 ± 0.023 | - | 5.398 ± 0.018 | - | 8.959 ± 0.012 | 10.811 ± 0.021 | 10.966 ± 0.029 | - |
| cpu/complex | `eig` | - | c64 | 8 | `112x112` | 5.496 ± 0.026 | - | 5.516 ± 0.018 | - | 8.619 ± 0.036 | 11.551 ± 0.645 | 10.999 ± 0.045 | - |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 17.709 ± 0.027 | - | 17.689 ± 0.021 | - | 23.003 ± 0.142 | 18.448 ± 0.193 | 55.524 ± 4.387 | 18.015 ± 1.765 |
| cpu/complex | `exp` | - | c64 | 8 | `4194304` | 8.880 ± 0.030 | - | 8.839 ± 0.032 | - | 11.723 ± 0.469 | 18.477 ± 0.094 | 56.026 ± 3.966 | 12.302 ± 1.652 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 22.488 ± 0.037 | - | 22.618 ± 0.021 | - | 29.615 ± 0.247 | 33.957 ± 0.171 | 101.171 ± 0.742 | 30.484 ± 2.076 |
| cpu/complex | `log` | - | c64 | 8 | `4194304` | 11.350 ± 0.013 | - | 11.276 ± 0.016 | - | 15.335 ± 0.786 | 17.755 ± 0.846 | 99.043 ± 1.241 | 17.706 ± 1.610 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 11.320 ± 0.274 | - | 11.259 ± 0.307 | - | 11.607 ± 0.140 | 11.993 ± 0.306 | 35.383 ± 0.099 | 18.930 ± 1.856 |
| cpu/complex | `mul` | - | c64 | 8 | `8388608` | 8.338 ± 0.091 | - | 8.343 ± 0.120 | - | 8.764 ± 0.229 | 11.968 ± 0.267 | 35.742 ± 0.393 | 15.351 ± 16.960 |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.522 ± 0.029 | - | 3.987 ± 0.005 | - | 4.289 ± 0.018 | 1.694 ± 0.090 | 4.247 ± 0.006 | - |
| cpu/complex | `norm_fro` | - | c64 | 8 | `2048x1536` | 0.421 ± 0.023 | - | 2.074 ± 0.010 | - | 2.150 ± 0.018 | 1.656 ± 0.185 | 4.249 ± 0.013 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.663 ± 0.010 | - | 1.674 ± 0.008 | - | 3.705 ± 0.010 | 4.258 ± 0.028 | 4.709 ± 0.115 | - |
| cpu/complex | `qr` | - | c64 | 8 | `256x256` | 1.368 ± 0.012 | - | 1.333 ± 0.007 | - | 2.947 ± 0.028 | 4.380 ± 0.021 | 4.348 ± 0.055 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.144 ± 0.011 | - | 1.117 ± 0.010 | - | 1.831 ± 0.034 | 1.702 ± 0.033 | 1.560 ± 0.030 | - |
| cpu/complex | `solve` | - | c64 | 8 | `384x384,rhs=8` | 0.929 ± 0.009 | - | 0.856 ± 0.003 | - | 1.351 ± 0.011 | 1.949 ± 0.042 | 1.177 ± 0.014 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.752 ± 0.029 | - | 3.754 ± 0.029 | - | 3.287 ± 0.027 | 3.336 ± 0.033 | 3.201 ± 0.203 | - |
| cpu/complex | `svd` | - | c64 | 8 | `160x160` | 3.725 ± 0.038 | - | 3.741 ± 0.015 | - | 2.665 ± 0.022 | 3.316 ± 0.027 | 3.309 ± 0.049 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 6.278 ± 0.028 | - | 6.337 ± 0.022 | - | 17.718 ± 0.040 | 16.343 ± 0.150 | 7.542 ± 0.044 | - |
| cpu/complex | `tensordot` | - | c64 | 8 | `640x640` | 3.184 ± 0.008 | - | 3.195 ± 0.009 | - | 6.712 ± 0.020 | 8.257 ± 0.076 | 3.927 ± 0.041 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 6.163 ± 0.011 | - | unsupported | - | 17.708 ± 0.017 | 12.894 ± 0.050 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 8 | `1024x1024` | 3.176 ± 0.008 | - | unsupported | - | 11.205 ± 0.031 | 6.817 ± 0.366 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 16.804 ± 0.144 | - | 16.800 ± 0.228 | - | 17.171 ± 0.213 | 19.596 ± 0.463 | 73.338 ± 0.347 | 43.441 ± 0.522 |
| cpu/elementwise_reduction | `abs` | - | f64 | 8 | `33554432` | 11.591 ± 0.175 | - | 11.408 ± 0.116 | - | 12.468 ± 0.173 | 19.234 ± 0.307 | 72.027 ± 1.594 | 25.756 ± 0.277 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 20.938 ± 0.464 | - | 20.616 ± 0.166 | - | 21.644 ± 0.437 | 23.475 ± 0.232 | 69.781 ± 0.381 | 52.405 ± 2.658 |
| cpu/elementwise_reduction | `add` | - | f64 | 8 | `33554432` | 16.229 ± 0.103 | - | 16.070 ± 0.092 | - | 16.998 ± 0.240 | 22.626 ± 0.262 | 75.242 ± 2.754 | 32.061 ± 1.695 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 3.982 ± 0.050 | - | 9.675 ± 0.065 | - | 14.435 ± 0.737 | 10.246 ± 0.100 | 55.554 ± 0.267 | 15.429 ± 6.281 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 8 | `4194304` | 3.292 ± 0.022 | - | 4.599 ± 0.015 | - | 9.180 ± 0.454 | 10.288 ± 0.108 | 55.799 ± 1.078 | 8.873 ± 8.685 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 4.175 ± 0.022 | - | 4.296 ± 0.106 | - | 6.679 ± 0.099 | 7.157 ± 0.301 | 17.633 ± 4.712 | 10.198 ± 8.936 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 8 | `8388608` | 4.274 ± 0.162 | - | 4.313 ± 0.151 | - | 5.404 ± 0.346 | 7.372 ± 0.165 | 17.798 ± 5.405 | 7.386 ± 6.248 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 9.291 ± 0.106 | - | 9.344 ± 0.122 | - | 11.854 ± 0.269 | 11.793 ± 0.182 | 15.654 ± 0.052 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 8 | `33554432` | 9.423 ± 0.127 | - | 9.462 ± 0.135 | - | 10.283 ± 0.243 | 11.775 ± 0.408 | 15.719 ± 0.031 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.028 ± 0.009 | - | 3.035 ± 0.010 | - | 10.596 ± 0.141 | 26.220 ± 0.166 | 48.609 ± 5.495 | 13.831 ± 7.905 |
| cpu/elementwise_reduction | `cos` | - | f64 | 8 | `8388608` | 1.807 ± 0.033 | - | 1.805 ± 0.271 | - | 6.558 ± 0.308 | 26.169 ± 0.237 | 52.105 ± 3.862 | 7.078 ± 9.081 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 20.748 ± 0.139 | - | 20.772 ± 0.240 | - | 21.173 ± 0.342 | 22.650 ± 0.915 | 82.786 ± 0.663 | 48.845 ± 1.021 |
| cpu/elementwise_reduction | `div` | - | f64 | 8 | `33554432` | 16.140 ± 0.163 | - | 15.985 ± 0.124 | - | 16.624 ± 0.115 | 22.745 ± 0.394 | 78.973 ± 0.442 | 30.517 ± 0.636 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 1.846 ± 0.049 | - | 1.914 ± 0.395 | - | 8.092 ± 0.087 | 6.001 ± 0.121 | 40.252 ± 5.823 | 12.240 ± 8.427 |
| cpu/elementwise_reduction | `exp` | - | f64 | 8 | `8388608` | 1.792 ± 0.014 | - | 1.806 ± 0.039 | - | 5.300 ± 0.889 | 6.035 ± 0.163 | 40.838 ± 6.357 | 6.878 ± 7.918 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.265 ± 0.004 | - | 2.275 ± 0.009 | - | 4.056 ± 0.306 | 3.693 ± 0.257 | 24.960 ± 0.338 | 7.287 ± 4.655 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 8 | `4194304` | 1.159 ± 0.021 | - | 1.146 ± 0.006 | - | 2.086 ± 0.190 | 3.599 ± 0.152 | 25.029 ± 0.358 | 4.098 ± 6.115 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 2.993 ± 0.009 | - | 3.003 ± 0.007 | - | 10.077 ± 0.170 | 11.537 ± 0.192 | 50.777 ± 5.718 | 14.284 ± 8.488 |
| cpu/elementwise_reduction | `log` | - | f64 | 8 | `8388608` | 1.806 ± 0.443 | - | 1.804 ± 0.195 | - | 5.445 ± 0.364 | 12.534 ± 0.172 | 50.535 ± 5.521 | 10.247 ± 6.851 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 1.578 ± 0.010 | - | 1.589 ± 0.006 | - | 4.001 ± 0.288 | 6.370 ± 0.383 | 29.602 ± 0.331 | 8.665 ± 5.794 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 8 | `4194304` | 0.821 ± 0.058 | - | 0.828 ± 0.038 | - | 2.162 ± 0.323 | 6.356 ± 0.214 | 30.300 ± 0.632 | 4.554 ± 6.648 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 4 | `1024x64` | 0.097 ± 0.001 (superseded) | 0.111 ± 0.001 (superseded) | unsupported | - | unsupported | 0.103 ± 0.005 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 8 | `1024x64` | 0.093 ± 0.001 (superseded) | 0.110 ± 0.001 (superseded) | unsupported | - | unsupported | 0.148 ± 0.003 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.059 ± 0.000 | 0.059 ± 0.004 | unsupported | - | unsupported | 0.151 ± 0.010 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 8 | `1024x64` | 0.035 ± 0.001 | 0.035 ± 0.000 | unsupported | - | unsupported | 0.151 ± 0.006 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.055 ± 0.000 | 0.054 ± 0.029 | unsupported | - | unsupported | 0.135 ± 0.011 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 8 | `1024x64` | 0.036 ± 0.001 | 0.036 ± 0.000 | unsupported | - | unsupported | 0.133 ± 0.014 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 21.037 ± 0.113 | - | 20.904 ± 0.236 | - | 21.350 ± 0.229 | 23.496 ± 0.434 | 85.241 ± 0.818 | 48.980 ± 2.006 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 8 | `33554432` | 16.156 ± 0.070 | - | 16.042 ± 0.129 | - | 16.762 ± 0.149 | 23.245 ± 0.438 | 79.310 ± 0.317 | 31.475 ± 0.637 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 21.142 ± 0.210 | - | 20.974 ± 0.284 | - | 21.610 ± 0.142 | 23.462 ± 0.677 | 78.799 ± 0.447 | 48.249 ± 0.461 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 8 | `33554432` | 16.165 ± 0.110 | - | 16.074 ± 0.060 | - | 16.726 ± 0.131 | 22.948 ± 0.288 | 79.758 ± 0.696 | 30.673 ± 1.165 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 21.021 ± 0.274 | - | 20.782 ± 0.499 | - | 22.205 ± 0.187 | 23.290 ± 0.526 | 81.408 ± 0.834 | 46.784 ± 1.037 |
| cpu/elementwise_reduction | `mul` | - | f64 | 8 | `33554432` | 16.223 ± 0.165 | - | 16.058 ± 0.066 | - | 17.108 ± 0.238 | 23.125 ± 0.428 | 76.110 ± 0.680 | 31.264 ± 0.769 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 17.222 ± 0.159 | - | 17.224 ± 0.194 | - | 17.261 ± 0.230 | 19.524 ± 0.432 | 75.216 ± 0.692 | 41.784 ± 0.514 |
| cpu/elementwise_reduction | `neg` | - | f64 | 8 | `33554432` | 11.591 ± 0.257 | - | 11.446 ± 0.080 | - | 12.549 ± 0.109 | 19.243 ± 0.382 | 70.192 ± 1.384 | 25.709 ± 1.780 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 12.314 ± 0.008 | - | 12.374 ± 0.019 | - | 7.854 ± 0.249 | 14.799 ± 0.295 | 124.605 ± 0.242 | 22.246 ± 5.138 |
| cpu/elementwise_reduction | `pow` | - | f64 | 8 | `4194304` | 6.193 ± 0.004 | - | 6.296 ± 0.008 | - | 4.117 ± 0.332 | 15.099 ± 0.382 | 125.240 ± 0.417 | 11.512 ± 6.983 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 4.316 ± 0.021 | - | 4.291 ± 0.017 | - | 4.243 ± 0.023 | 17.004 ± 0.029 | 12.527 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 8 | `8192x4096` | 4.211 ± 0.024 | - | 4.241 ± 0.012 | - | 4.159 ± 0.026 | 16.982 ± 0.007 | 11.427 ± 0.217 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 4 | `2048x2048` | 0.504 ± 0.014 (superseded) | - | 0.507 ± 0.027 (superseded) | - | 8.231 ± 0.059 (superseded) | 0.462 ± 0.021 (superseded) | 1.124 ± 0.131 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 8 | `2048x2048` | 0.253 ± 0.003 (superseded) | - | 0.259 ± 0.012 (superseded) | - | 5.639 ± 0.029 (superseded) | 0.452 ± 0.063 (superseded) | 1.214 ± 0.067 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 4 | `2048x2048` | 0.460 ± 0.009 (superseded) | - | 0.471 ± 0.007 (superseded) | - | 0.787 ± 0.012 (superseded) | 1.171 ± 0.040 (superseded) | 0.622 ± 0.036 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 8 | `2048x2048` | 0.332 ± 0.003 (superseded) | - | 0.273 ± 0.005 (superseded) | - | 0.397 ± 0.008 (superseded) | 1.180 ± 0.037 (superseded) | 0.594 ± 0.020 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.498 ± 0.022 | - | 0.514 ± 0.023 | - | 0.207 ± 0.009 | 1.181 ± 0.051 | 1.180 ± 0.186 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.255 ± 0.008 | - | 0.254 ± 0.006 | - | 0.112 ± 0.015 | 1.215 ± 0.051 | 1.065 ± 0.153 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.397 ± 0.007 | - | 0.394 ± 0.009 | - | 0.643 ± 0.195 | 0.504 ± 0.036 | 0.587 ± 0.023 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.225 ± 0.007 | - | 0.229 ± 0.005 | - | 0.418 ± 0.004 | 0.467 ± 0.110 | 0.560 ± 0.027 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 4.329 ± 0.032 | - | 4.306 ± 0.022 | - | 4.233 ± 0.009 | 16.985 ± 0.016 | 12.175 ± 0.140 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 8 | `8192x4096` | 4.403 ± 0.008 | - | 4.237 ± 0.022 | - | 4.116 ± 0.009 | 16.980 ± 0.013 | 12.723 ± 0.047 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 4 | `2048x2048` | 0.483 ± 0.024 (superseded) | - | 0.522 ± 0.066 (superseded) | - | 8.177 ± 0.144 (superseded) | 0.485 ± 0.056 (superseded) | 1.109 ± 0.084 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 8 | `2048x2048` | 0.237 ± 0.004 (superseded) | - | 0.240 ± 0.006 (superseded) | - | 6.321 ± 0.025 (superseded) | 0.531 ± 0.030 (superseded) | 1.121 ± 0.127 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 4 | `4096x4096` | 2.525 ± 0.039 (superseded) | - | 2.583 ± 0.022 (superseded) | - | 2.915 ± 0.014 (superseded) | 4.541 ± 0.103 (superseded) | 4.537 ± 0.079 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 8 | `4096x4096` | 2.091 ± 0.011 (superseded) | - | 2.134 ± 0.026 (superseded) | - | 1.941 ± 0.016 (superseded) | 4.549 ± 0.093 (superseded) | 4.500 ± 0.042 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.495 ± 0.045 | - | 0.478 ± 0.038 | - | 0.189 ± 0.021 | 1.197 ± 0.033 | 1.101 ± 0.130 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.243 ± 0.013 | - | 0.240 ± 0.005 | - | 0.111 ± 0.002 | 1.192 ± 0.042 | 1.126 ± 0.148 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.449 ± 0.014 | - | 0.458 ± 0.007 | - | 0.628 ± 0.147 | 0.520 ± 0.024 | 0.593 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.251 ± 0.007 | - | 0.255 ± 0.007 | - | 0.423 ± 0.007 | 0.466 ± 0.053 | 0.568 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 4.938 ± 0.017 | - | 4.953 ± 0.013 | - | 4.139 ± 0.008 | 8.278 ± 0.057 | 6.908 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 8 | `8192x4096` | 4.673 ± 0.004 | - | 4.683 ± 0.003 | - | 4.185 ± 0.014 | 8.370 ± 0.037 | 6.630 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 4 | `2048x2048` | 0.178 ± 0.008 (superseded) | - | 0.170 ± 0.005 (superseded) | - | 0.684 ± 0.025 (superseded) | 0.428 ± 0.045 (superseded) | 0.590 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 8 | `2048x2048` | 0.094 ± 0.005 (superseded) | - | 0.099 ± 0.004 (superseded) | - | 0.570 ± 0.005 (superseded) | 0.442 ± 0.074 (superseded) | 0.611 ± 0.045 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 4 | `2048x2048` | 0.413 ± 0.006 (superseded) | - | 0.415 ± 0.006 (superseded) | - | 0.168 ± 0.008 (superseded) | 0.368 ± 0.064 (superseded) | 0.569 ± 0.063 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 8 | `2048x2048` | 0.239 ± 0.004 (superseded) | - | 0.240 ± 0.004 (superseded) | - | 0.096 ± 0.009 (superseded) | 0.367 ± 0.050 (superseded) | 0.591 ± 0.030 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.197 ± 0.012 | - | 0.199 ± 0.020 | - | 0.183 ± 0.010 | 0.364 ± 0.034 | 0.525 ± 0.016 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.104 ± 0.004 | - | 0.101 ± 0.005 | - | 0.096 ± 0.008 | 0.328 ± 0.082 | 0.578 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.414 ± 0.008 | - | 0.423 ± 0.008 | - | 0.651 ± 0.025 | 0.490 ± 0.062 | 0.567 ± 0.027 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.237 ± 0.003 | - | 0.236 ± 0.006 | - | 0.463 ± 0.010 | 0.446 ± 0.056 | 0.571 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 4.935 ± 0.008 | - | 4.953 ± 0.010 | - | 4.234 ± 0.036 | 5.999 ± 0.197 | 6.815 ± 0.070 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 8 | `8192x4096` | 4.673 ± 0.005 | - | 4.682 ± 0.005 | - | 4.180 ± 0.058 | 6.027 ± 0.144 | 7.186 ± 0.062 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 4 | `2048x2048` | 0.181 ± 0.007 (superseded) | - | 0.174 ± 0.015 (superseded) | - | 0.647 ± 0.010 (superseded) | 0.454 ± 0.054 (superseded) | 0.656 ± 0.072 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 8 | `2048x2048` | 0.089 ± 0.005 (superseded) | - | 0.098 ± 0.004 (superseded) | - | 0.431 ± 0.006 (superseded) | 0.426 ± 0.059 (superseded) | 0.573 ± 0.028 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 4 | `2048x2048` | 0.410 ± 0.008 (superseded) | - | 0.413 ± 0.006 (superseded) | - | 0.181 ± 0.014 (superseded) | 0.329 ± 0.032 (superseded) | 0.577 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 8 | `2048x2048` | 0.240 ± 0.003 (superseded) | - | 0.246 ± 0.004 (superseded) | - | 0.093 ± 0.003 (superseded) | 0.304 ± 0.045 (superseded) | 0.591 ± 0.048 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.170 ± 0.008 | - | 0.175 ± 0.007 | - | 0.178 ± 0.010 | 0.322 ± 0.055 | 0.588 ± 0.029 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.097 ± 0.002 | - | 0.097 ± 0.003 | - | 0.095 ± 0.005 | 0.355 ± 0.054 | 0.525 ± 0.039 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 4 | `2048x2048` | 0.172 ± 0.002 (superseded) | 0.166 ± 0.002 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 8 | `2048x2048` | 0.088 ± 0.001 (superseded) | 0.085 ± 0.004 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.172 ± 0.002 | 0.168 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.087 ± 0.002 | 0.087 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.391 ± 0.001 | 0.397 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.236 ± 0.002 | 0.231 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.408 ± 0.007 | - | 0.420 ± 0.006 | - | 0.644 ± 0.006 | 0.447 ± 0.082 | 0.572 ± 0.028 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.234 ± 0.005 | - | 0.242 ± 0.006 | - | 0.458 ± 0.007 | 0.495 ± 0.023 | 0.544 ± 0.026 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 10.505 ± 0.456 | - | 8.674 ± 0.030 | - | 11.040 ± 0.126 | 13.480 ± 0.214 | 48.218 ± 3.748 | 16.735 ± 7.786 |
| cpu/elementwise_reduction | `rem` | - | f64 | 8 | `8388608` | 4.416 ± 0.079 | - | 4.261 ± 0.028 | - | 6.710 ± 0.177 | 14.373 ± 0.642 | 47.141 ± 3.773 | 8.357 ± 7.155 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 17.757 ± 0.414 | - | 17.579 ± 0.213 | - | 21.651 ± 0.096 | 35.645 ± 0.670 | 184.572 ± 1.937 | 65.994 ± 0.300 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 8 | `33554432` | 11.332 ± 0.192 | - | 11.278 ± 0.119 | - | 13.551 ± 0.213 | 35.166 ± 0.525 | 182.135 ± 0.374 | 37.901 ± 2.938 |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 22.070 ± 0.102 | - | 22.135 ± 0.265 | - | 26.117 ± 0.274 | 24.345 ± 0.287 | 80.543 ± 1.346 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 8 | `33554432` | 17.717 ± 0.070 | - | 17.647 ± 0.157 | - | 18.120 ± 0.156 | 24.570 ± 0.120 | 78.696 ± 0.530 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 17.626 ± 0.071 | - | 17.359 ± 0.113 | - | 19.041 ± 0.276 | 19.947 ± 1.028 | 75.202 ± 0.415 | 43.400 ± 0.959 |
| cpu/elementwise_reduction | `sign` | - | f64 | 8 | `33554432` | 11.725 ± 0.246 | - | 11.554 ± 0.062 | - | 12.968 ± 0.086 | 19.828 ± 0.482 | 70.025 ± 1.733 | 26.652 ± 0.873 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.265 ± 0.014 | - | 2.279 ± 0.163 | - | 11.398 ± 0.131 | 26.029 ± 0.164 | 47.827 ± 3.674 | 13.629 ± 7.083 |
| cpu/elementwise_reduction | `sin` | - | f64 | 8 | `8388608` | 1.808 ± 0.027 | - | 1.811 ± 0.094 | - | 6.790 ± 0.367 | 26.078 ± 0.270 | 50.220 ± 3.846 | 12.759 ± 8.102 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 17.018 ± 0.512 | - | 16.641 ± 0.322 | - | 32.535 ± 0.324 | 19.410 ± 0.811 | 140.377 ± 1.428 | 53.752 ± 4.279 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 8 | `33554432` | 11.367 ± 0.144 | - | 11.345 ± 0.108 | - | 18.116 ± 0.301 | 19.075 ± 0.282 | 139.281 ± 1.284 | 33.580 ± 1.591 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 21.442 ± 0.270 | - | 20.861 ± 0.601 | - | 21.757 ± 0.265 | 23.400 ± 0.417 | 79.864 ± 0.504 | 47.800 ± 1.865 |
| cpu/elementwise_reduction | `sub` | - | f64 | 8 | `33554432` | 16.247 ± 0.110 | - | 16.074 ± 0.121 | - | 16.903 ± 0.142 | 22.882 ± 0.426 | 78.976 ± 2.175 | 30.563 ± 0.461 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 5.435 ± 0.014 | - | 5.450 ± 0.024 | - | 14.924 ± 0.137 | 5.714 ± 0.332 | 54.918 ± 6.139 | 16.258 ± 8.787 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 8 | `8388608` | 2.725 ± 0.039 | - | 2.734 ± 0.007 | - | 8.831 ± 0.233 | 5.772 ± 0.254 | 54.932 ± 6.098 | 8.633 ± 6.655 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 21.742 ± 0.123 | 21.285 ± 0.107 | unsupported | - | 26.098 ± 0.346 | 24.327 ± 0.403 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 8 | `33554432` | 17.576 ± 0.139 | 17.447 ± 0.134 | unsupported | - | 18.057 ± 0.185 | 24.634 ± 0.288 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.159 ± 0.006 | - | 0.155 ± 0.006 | - | 0.161 ± 0.008 | 0.497 ± 0.150 | 3.599 ± 1.436 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 8 | `1048576+1048576` | 0.093 ± 0.003 | - | 0.100 ± 0.002 | - | 0.078 ± 0.007 | 0.638 ± 0.143 | 3.500 ± 1.770 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.163 ± 0.014 | - | 0.164 ± 0.013 | - | 0.148 ± 0.007 | 0.155 ± 0.033 | 0.789 ± 0.203 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 8 | `4194304 -> 2097152` | 0.094 ± 0.005 | - | 0.095 ± 0.003 | - | 0.077 ± 0.004 | 0.187 ± 0.070 | 3.437 ± 1.633 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.275 ± 0.007 | - | unsupported | - | 0.265 ± 0.036 | 0.555 ± 0.190 | 4.146 ± 1.124 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 8 | `2097152` | 0.228 ± 0.033 | - | unsupported | - | 0.177 ± 0.021 | 0.512 ± 0.174 | 3.930 ± 2.745 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.129 ± 0.001 | - | 0.129 ± 0.004 | - | 0.143 ± 0.003 | 0.110 ± 0.045 | 0.651 ± 0.320 | - |
| cpu/indexing_layout | `gather` | - | f64 | 8 | `262144` | 0.069 ± 0.001 | - | 0.072 ± 0.002 | - | 0.073 ± 0.002 | 0.101 ± 0.059 | 0.645 ± 0.366 | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.164 ± 0.008 | - | 0.162 ± 0.013 | - | 0.228 ± 0.011 | 0.232 ± 0.022 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 8 | `2097152` | 0.083 ± 0.002 | - | 0.096 ± 0.006 | - | 0.118 ± 0.010 | 0.240 ± 0.040 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.154 ± 0.004 | - | 0.149 ± 0.007 | - | 0.153 ± 0.006 | 0.156 ± 0.042 | 3.384 ± 3.625 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 8 | `2097152` | 0.088 ± 0.005 | - | 0.095 ± 0.009 | - | 0.077 ± 0.007 | 0.170 ± 0.037 | 3.710 ± 4.022 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.661 ± 0.003 | - | 0.666 ± 0.003 | - | 0.272 ± 0.003 | 0.356 ± 0.026 | 0.347 ± 0.512 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 8 | `262144` | 0.665 ± 0.003 | - | 0.666 ± 0.004 | - | 0.264 ± 0.004 | 0.356 ± 0.071 | 0.281 ± 0.013 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.515 ± 0.047 | - | 0.001 ± 0.000 | - | 0.431 ± 0.023 | 0.278 ± 0.076 | 5.470 ± 2.539 | - |
| cpu/indexing_layout | `slice` | - | f64 | 8 | `4194304 -> 2096128` | 0.376 ± 0.038 | - | 0.001 ± 0.000 | - | 0.327 ± 0.019 | 0.737 ± 0.260 | 5.272 ± 2.182 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.072 ± 0.000 | - | 0.075 ± 0.001 | - | 0.035 ± 0.000 | 0.074 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.125 ± 0.001 | - | 0.128 ± 0.000 | - | 0.054 ± 0.000 | 0.119 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.069 ± 0.000 | - | 0.076 ± 0.000 | - | 0.178 ± 0.001 | 0.272 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.034 ± 0.000 | - | 0.036 ± 0.001 | - | 0.106 ± 0.001 | 0.090 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.069 ± 0.000 | - | 0.068 ± 0.000 | - | 0.790 ± 0.003 | 0.306 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.027 ± 0.000 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x2x2` | 0.072 ± 0.000 | - | 0.074 ± 0.001 | - | 0.032 ± 0.000 | 0.092 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x4x4` | 0.126 ± 0.001 | - | 0.128 ± 0.000 | - | 0.050 ± 0.000 | 0.128 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x8x8` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | - | 0.164 ± 0.001 | 0.285 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x128x128` | 0.036 ± 0.000 | - | 0.037 ± 0.001 | - | 0.102 ± 0.003 | 0.140 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x128x128` | 0.037 ± 0.000 | - | 0.038 ± 0.000 | - | 0.729 ± 0.003 | 0.322 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x32x32` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.026 ± 0.000 | 0.034 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.113 ± 0.001 | - | 0.114 ± 0.000 | - | 0.585 ± 0.004 | 0.751 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.499 ± 0.002 | - | 0.499 ± 0.002 | - | 2.017 ± 0.003 | 2.516 ± 0.939 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.513 ± 0.003 | - | 1.524 ± 0.007 | - | 6.141 ± 0.009 | 5.028 ± 0.535 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 1.486 ± 0.007 | - | 1.492 ± 0.015 | - | 1.280 ± 0.007 | 2.194 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.078 ± 0.000 | - | 0.079 ± 0.001 | - | 0.103 ± 0.001 | 0.117 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.034 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 2.983 ± 0.006 | - | 2.992 ± 0.004 | - | 9.969 ± 0.017 | 9.490 ± 0.360 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.160 ± 0.002 | - | 0.161 ± 0.001 | - | 0.791 ± 0.002 | 0.383 ± 0.087 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.049 ± 0.000 | - | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.087 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x2x2` | 0.060 ± 0.001 | - | 0.061 ± 0.001 | - | 0.587 ± 0.005 | 0.770 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x4x4` | 0.251 ± 0.002 | - | 0.252 ± 0.002 | - | 2.018 ± 0.002 | 1.616 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x8x8` | 0.763 ± 0.001 | - | 0.763 ± 0.002 | - | 6.144 ± 0.008 | 5.162 ± 0.425 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x128x128` | 1.485 ± 0.022 | - | 1.487 ± 0.043 | - | 1.078 ± 0.012 | 3.216 ± 0.358 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x32x32` | 0.078 ± 0.002 | - | 0.079 ± 0.000 | - | 0.104 ± 0.001 | 0.118 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.023 ± 0.000 | 0.035 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.029 ± 0.000 | 0.043 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x128x128` | 1.519 ± 0.005 | - | 1.520 ± 0.003 | - | 8.273 ± 0.017 | 6.920 ± 0.466 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x32x32` | 0.083 ± 0.001 | - | 0.085 ± 0.001 | - | 0.804 ± 0.002 | 0.546 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x8x8` | 0.049 ± 0.000 | - | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.082 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.389 ± 0.003 | - | 0.388 ± 0.003 | - | 0.333 ± 0.004 | 0.296 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.439 ± 0.002 | - | 0.440 ± 0.002 | - | 1.719 ± 0.003 | 1.192 ± 0.062 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.329 ± 0.005 | - | 1.333 ± 0.007 | - | 5.229 ± 0.004 | 2.156 ± 1.201 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.136 ± 0.011 | - | 1.207 ± 0.007 | - | 0.730 ± 0.010 | 1.203 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.072 ± 0.003 | - | 0.070 ± 0.001 | - | 0.073 ± 0.001 | 0.088 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 2.438 ± 0.009 | - | 2.443 ± 0.008 | - | 5.590 ± 0.020 | 5.398 ± 1.469 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.143 ± 0.003 | - | 0.141 ± 0.002 | - | 0.549 ± 0.003 | 0.259 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.056 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x2x2` | 0.388 ± 0.003 | - | 0.387 ± 0.003 | - | 0.332 ± 0.003 | 0.317 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x4x4` | 0.221 ± 0.003 | - | 0.223 ± 0.002 | - | 1.719 ± 0.002 | 1.242 ± 0.134 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x8x8` | 0.667 ± 0.003 | - | 0.669 ± 0.003 | - | 5.242 ± 0.012 | 3.146 ± 0.868 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x128x128` | 1.218 ± 0.019 | - | 1.224 ± 0.024 | - | 0.704 ± 0.016 | 1.194 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x32x32` | 0.069 ± 0.001 | - | 0.071 ± 0.001 | - | 0.074 ± 0.000 | 0.119 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x4x4` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | 0.023 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x128x128` | 1.289 ± 0.013 | - | 1.283 ± 0.005 | - | 5.424 ± 0.012 | 3.821 ± 0.473 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x32x32` | 0.076 ± 0.002 | - | 0.077 ± 0.001 | - | 0.562 ± 0.002 | 0.314 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x8x8` | 0.043 ± 0.001 | - | 0.044 ± 0.000 | - | 0.045 ± 0.000 | 0.064 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.313 ± 0.001 | - | 0.315 ± 0.004 | - | 0.176 ± 0.001 | 0.304 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.310 ± 0.003 | - | 0.312 ± 0.005 | - | 0.881 ± 0.001 | 1.174 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.889 ± 0.002 | - | 0.890 ± 0.003 | - | 2.752 ± 0.004 | 3.027 ± 1.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.519 ± 0.004 | - | 0.518 ± 0.004 | - | 0.495 ± 0.002 | 1.195 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.039 ± 0.002 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.087 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.030 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.048 ± 0.003 | - | 1.052 ± 0.006 | - | 3.805 ± 0.004 | 4.795 ± 1.422 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.079 ± 0.000 | - | 0.080 ± 0.000 | - | 0.230 ± 0.000 | 0.229 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.027 ± 0.000 | 0.064 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x2x2` | 0.313 ± 0.002 | - | 0.313 ± 0.002 | - | 0.177 ± 0.001 | 0.320 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x4x4` | 0.157 ± 0.001 | - | 0.159 ± 0.002 | - | 0.881 ± 0.001 | 1.186 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x8x8` | 0.445 ± 0.003 | - | 0.448 ± 0.003 | - | 2.775 ± 0.004 | 3.264 ± 1.595 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x128x128` | 0.520 ± 0.003 | - | 0.518 ± 0.006 | - | 0.521 ± 0.004 | 1.174 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.088 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x128x128` | 0.535 ± 0.003 | - | 0.534 ± 0.005 | - | 4.022 ± 0.017 | 3.857 ± 0.590 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x32x32` | 0.043 ± 0.000 | - | 0.044 ± 0.001 | - | 0.227 ± 0.002 | 0.252 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.012 ± 0.000 | 0.020 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x8x8` | 0.029 ± 0.000 | - | 0.030 ± 0.000 | - | 0.027 ± 0.000 | 0.064 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.107 ± 0.000 | - | 0.109 ± 0.000 | - | 0.074 ± 0.000 | 0.094 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.201 ± 0.002 | - | 0.202 ± 0.005 | - | 0.108 ± 0.001 | 0.174 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.153 ± 0.002 | - | 0.155 ± 0.001 | - | 0.177 ± 0.001 | 0.397 ± 0.040 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.103 ± 0.002 | - | 0.101 ± 0.002 | - | 0.137 ± 0.003 | 0.144 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.018 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.210 ± 0.002 | - | 0.214 ± 0.005 | - | 0.299 ± 0.002 | 0.533 ± 0.083 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.033 ± 0.001 | 0.077 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.016 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x2x2` | 0.109 ± 0.007 | - | 0.108 ± 0.000 | - | 0.064 ± 0.001 | 0.118 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x4x4` | 0.198 ± 0.002 | - | 0.203 ± 0.001 | - | 0.098 ± 0.001 | 0.191 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x8x8` | 0.085 ± 0.001 | - | 0.085 ± 0.002 | - | 0.149 ± 0.001 | 0.706 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x128x128` | 0.106 ± 0.002 | - | 0.102 ± 0.002 | - | 0.135 ± 0.001 | 0.172 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x32x32` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.000 | 0.034 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x64x24` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.018 ± 0.000 | 0.036 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.029 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.029 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x128x128` | 0.112 ± 0.000 | - | 0.111 ± 0.001 | - | 0.211 ± 0.001 | 0.500 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x32x32` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.028 ± 0.000 | 0.117 ± 0.107 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.013 ± 0.000 | 0.025 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.225 ± 0.000 | - | 0.230 ± 0.004 | - | 0.137 ± 0.000 | 0.223 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.150 ± 0.001 | - | 0.143 ± 0.001 | - | 0.416 ± 0.003 | 0.663 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.378 ± 0.004 | - | 0.380 ± 0.004 | - | 1.084 ± 0.005 | 0.714 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.260 ± 0.004 | - | 0.273 ± 0.004 | - | 0.321 ± 0.005 | 0.558 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.020 ± 0.001 | - | 0.020 ± 0.001 | - | 0.021 ± 0.000 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.025 ± 0.000 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.568 ± 0.007 | - | 0.562 ± 0.006 | - | 2.369 ± 0.009 | 4.359 ± 2.352 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.040 ± 0.002 | - | 0.040 ± 0.001 | - | 0.136 ± 0.000 | 0.129 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x2x2` | 0.224 ± 0.001 | - | 0.230 ± 0.001 | - | 0.135 ± 0.000 | 0.255 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x4x4` | 0.075 ± 0.001 | - | 0.080 ± 0.000 | - | 0.409 ± 0.003 | 0.675 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x8x8` | 0.196 ± 0.002 | - | 0.203 ± 0.002 | - | 1.077 ± 0.005 | 0.747 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x128x128` | 0.271 ± 0.004 | - | 0.271 ± 0.006 | - | 0.285 ± 0.005 | 1.252 ± 0.278 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x32x32` | 0.019 ± 0.001 | - | 0.020 ± 0.001 | - | 0.023 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x64x24` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.026 ± 0.001 | 0.034 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x128x128` | 0.315 ± 0.005 | - | 0.302 ± 0.014 | - | 2.095 ± 0.007 | 5.534 ± 0.328 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x32x32` | 0.024 ± 0.001 | - | 0.025 ± 0.001 | - | 0.134 ± 0.000 | 0.163 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.146 ± 0.000 | - | 0.113 ± 0.001 | - | 0.055 ± 0.000 | 0.238 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.062 ± 0.000 | - | 0.080 ± 0.001 | - | 0.076 ± 0.001 | 0.345 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.147 ± 0.001 | - | 0.168 ± 0.005 | - | 0.219 ± 0.002 | 0.891 ± 0.125 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.065 ± 0.001 | - | 0.063 ± 0.002 | - | 0.117 ± 0.001 | 0.117 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.139 ± 0.001 | - | 0.153 ± 0.003 | - | 0.264 ± 0.002 | 0.544 ± 0.153 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.016 ± 0.000 | - | 0.019 ± 0.000 | - | 0.033 ± 0.000 | 0.093 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.147 ± 0.002 | - | 0.114 ± 0.001 | - | 0.052 ± 0.000 | 0.266 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.035 ± 0.000 | - | 0.045 ± 0.001 | - | 0.072 ± 0.001 | 0.348 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.079 ± 0.001 | - | 0.098 ± 0.006 | - | 0.199 ± 0.001 | 0.953 ± 0.117 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x128x128,rhs=1` | 0.066 ± 0.001 | - | 0.064 ± 0.002 | - | 0.117 ± 0.001 | 0.114 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x128x128,rhs=1` | 0.079 ± 0.001 | - | 0.101 ± 0.002 | - | 0.188 ± 0.002 | 0.468 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x32x32,rhs=1` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.028 ± 0.000 | 0.160 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.281 ± 0.003 | - | 0.282 ± 0.002 | - | 1.278 ± 0.003 | 1.715 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.895 ± 0.001 | - | 0.899 ± 0.003 | - | 4.630 ± 0.005 | 1.529 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.685 ± 0.007 | - | 2.708 ± 0.006 | - | 14.555 ± 0.012 | 6.870 ± 3.205 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.645 ± 0.006 | - | 2.639 ± 0.018 | - | 3.026 ± 0.007 | 3.376 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.144 ± 0.005 | - | 0.143 ± 0.001 | - | 0.198 ± 0.002 | 0.202 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.106 ± 0.001 | - | 0.106 ± 0.001 | - | 0.173 ± 0.002 | 0.191 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.001 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.032 ± 0.000 | - | 0.034 ± 0.000 | - | 0.048 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.064 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 5.335 ± 0.006 | - | 5.326 ± 0.013 | - | 23.890 ± 0.035 | 15.054 ± 0.274 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.288 ± 0.002 | - | 0.295 ± 0.002 | - | 1.525 ± 0.003 | 0.445 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.030 ± 0.000 | - | 0.031 ± 0.000 | - | 0.042 ± 0.000 | 0.046 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.083 ± 0.000 | - | 0.086 ± 0.000 | - | 0.120 ± 0.000 | 0.122 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x2x2` | 0.144 ± 0.001 | - | 0.146 ± 0.001 | - | 1.277 ± 0.003 | 1.719 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x4x4` | 0.453 ± 0.002 | - | 0.453 ± 0.003 | - | 4.623 ± 0.006 | 1.576 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x8x8` | 1.354 ± 0.003 | - | 1.350 ± 0.005 | - | 14.579 ± 0.008 | 3.644 ± 1.750 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x128x128` | 2.617 ± 0.022 | - | 2.623 ± 0.025 | - | 2.716 ± 0.013 | 3.565 ± 0.896 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x32x32` | 0.143 ± 0.002 | - | 0.144 ± 0.001 | - | 0.201 ± 0.002 | 0.199 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x64x24` | 0.105 ± 0.004 | - | 0.106 ± 0.001 | - | 0.171 ± 0.002 | 0.202 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x8x8` | 0.013 ± 0.003 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.049 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x4x4` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x8x8` | 0.042 ± 0.000 | - | 0.044 ± 0.000 | - | 0.064 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x128x128` | 2.708 ± 0.023 | - | 2.701 ± 0.018 | - | 21.404 ± 0.043 | 12.234 ± 0.939 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x2x2` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.016 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x32x32` | 0.149 ± 0.002 | - | 0.151 ± 0.002 | - | 1.552 ± 0.003 | 0.351 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x8x8` | 0.082 ± 0.000 | - | 0.084 ± 0.000 | - | 0.120 ± 0.000 | 0.142 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.894 ± 0.004 | - | 0.897 ± 0.007 | - | 0.910 ± 0.005 | 1.102 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.749 ± 0.003 | - | 0.754 ± 0.004 | - | 3.915 ± 0.002 | 1.167 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 2.276 ± 0.007 | - | 2.268 ± 0.007 | - | 12.758 ± 0.006 | 5.655 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.703 ± 0.036 | - | 1.714 ± 0.032 | - | 1.816 ± 0.011 | 1.957 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.117 ± 0.013 | - | 0.116 ± 0.001 | - | 0.138 ± 0.001 | 0.154 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.081 ± 0.001 | - | 0.080 ± 0.001 | - | 0.107 ± 0.000 | 0.138 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.027 ± 0.000 | - | 0.029 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 3.406 ± 0.013 | - | 3.412 ± 0.009 | - | 14.156 ± 0.035 | 8.513 ± 3.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.230 ± 0.002 | - | 0.231 ± 0.002 | - | 1.061 ± 0.001 | 0.338 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.026 ± 0.000 | - | 0.027 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.071 ± 0.001 | - | 0.072 ± 0.000 | - | 0.100 ± 0.000 | 0.095 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x2x2` | 0.925 ± 0.003 | - | 0.897 ± 0.039 | - | 0.910 ± 0.005 | 1.102 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x4x4` | 0.389 ± 0.002 | - | 0.388 ± 0.002 | - | 3.925 ± 0.002 | 1.271 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x8x8` | 1.152 ± 0.007 | - | 1.145 ± 0.006 | - | 12.805 ± 0.010 | 2.958 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x128x128` | 1.689 ± 0.023 | - | 1.681 ± 0.028 | - | 1.752 ± 0.013 | 1.956 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x32x32` | 0.116 ± 0.004 | - | 0.116 ± 0.001 | - | 0.140 ± 0.002 | 0.143 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x64x24` | 0.080 ± 0.002 | - | 0.081 ± 0.000 | - | 0.106 ± 0.001 | 0.135 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x8x8` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x4x4` | 0.014 ± 0.000 | - | 0.016 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x8x8` | 0.036 ± 0.001 | - | 0.037 ± 0.000 | - | 0.052 ± 0.000 | 0.052 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x128x128` | 1.741 ± 0.016 | - | 1.741 ± 0.022 | - | 13.678 ± 0.012 | 9.408 ± 2.075 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x2x2` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x32x32` | 0.120 ± 0.001 | - | 0.122 ± 0.002 | - | 1.081 ± 0.002 | 0.277 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x4x4` | 0.026 ± 0.000 | - | 0.028 ± 0.000 | - | 0.036 ± 0.000 | 0.038 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x8x8` | 0.071 ± 0.000 | - | 0.073 ± 0.000 | - | 0.100 ± 0.000 | 0.105 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.455 ± 0.003 | - | unsupported | - | 0.259 ± 0.003 | 0.559 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.462 ± 0.003 | - | unsupported | - | 1.714 ± 0.003 | 0.782 ± 0.077 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.292 ± 0.002 | - | unsupported | - | 4.565 ± 0.008 | 3.276 ± 1.384 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.022 ± 0.007 | - | unsupported | - | 0.965 ± 0.010 | 1.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.050 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.000 | 0.048 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.008 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.028 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.097 ± 0.003 | - | unsupported | - | 7.481 ± 0.008 | 3.018 ± 1.856 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.103 ± 0.001 | - | unsupported | - | 0.360 ± 0.002 | 0.179 ± 0.053 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x2x2` | 0.452 ± 0.006 | - | unsupported | - | 0.258 ± 0.002 | 0.563 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x4x4` | 0.232 ± 0.004 | - | unsupported | - | 1.702 ± 0.004 | 0.773 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x8x8` | 0.649 ± 0.003 | - | unsupported | - | 4.570 ± 0.006 | 0.956 ± 0.684 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x128x128` | 1.026 ± 0.008 | - | unsupported | - | 0.970 ± 0.011 | 1.061 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x32x32` | 0.050 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x8x8` | 0.016 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x8x8` | 0.021 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x128x128` | 1.045 ± 0.003 | - | unsupported | - | 7.490 ± 0.011 | 6.294 ± 0.685 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x32x32` | 0.054 ± 0.001 | - | unsupported | - | 0.361 ± 0.002 | 0.128 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x8x8` | 0.041 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.331 ± 0.006 | - | unsupported | - | 0.248 ± 0.003 | 0.752 ± 0.040 | 1.696 ± 0.687 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.089 ± 0.000 | - | unsupported | - | 0.028 ± 0.002 | 0.091 ± 0.001 | 0.080 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.153 ± 0.001 | - | unsupported | - | 0.039 ± 0.001 | 0.166 ± 0.022 | 0.146 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.131 ± 0.002 | - | unsupported | - | 0.071 ± 0.001 | 0.669 ± 0.070 | 0.506 ± 0.142 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.196 ± 0.003 | - | unsupported | - | 0.128 ± 0.001 | 0.656 ± 0.349 | 1.650 ± 0.626 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.096 ± 0.000 | - | unsupported | - | 0.025 ± 0.001 | 0.099 ± 0.021 | 0.077 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.152 ± 0.002 | - | unsupported | - | 0.035 ± 0.001 | 0.148 ± 0.005 | 0.145 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.076 ± 0.006 | - | unsupported | - | 0.052 ± 0.001 | 0.595 ± 0.099 | 0.520 ± 0.049 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.173 ± 0.002 | - | unsupported | - | 0.331 ± 0.002 | 0.611 ± 0.030 | 0.320 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.043 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.174 ± 0.012 | 0.051 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.198 ± 0.027 | 0.086 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.068 ± 0.000 | - | unsupported | - | 0.150 ± 0.001 | 0.330 ± 0.030 | 0.151 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.116 ± 0.001 | - | unsupported | - | 0.332 ± 0.003 | 0.612 ± 0.031 | 0.318 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.043 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.183 ± 0.026 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.210 ± 0.026 | 0.081 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.052 ± 0.000 | - | unsupported | - | 0.149 ± 0.001 | 0.329 ± 0.016 | 0.149 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.074 ± 0.000 | - | 0.075 ± 0.001 | - | 0.173 ± 0.001 | 0.278 ± 0.050 | 0.187 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.055 ± 0.001 | 0.077 ± 0.000 | 0.039 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.040 ± 0.000 | - | 0.068 ± 0.001 | 0.099 ± 0.001 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.101 ± 0.001 | 0.162 ± 0.014 | 0.094 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.040 ± 0.000 | - | 0.042 ± 0.000 | - | 0.174 ± 0.003 | 0.305 ± 0.058 | 0.187 ± 0.003 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | 0.033 ± 0.000 | - | 0.056 ± 0.001 | 0.077 ± 0.000 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.069 ± 0.001 | 0.096 ± 0.001 | 0.055 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.102 ± 0.001 | 0.170 ± 0.025 | 0.095 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 7.478 ± 0.099 | - | 7.006 ± 0.139 | - | 18.997 ± 0.561 | 20.763 ± 2.738 | 21.805 ± 2.206 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 8 | `1536x1536` | 5.077 ± 0.084 | - | 4.820 ± 0.087 | - | 9.291 ± 0.132 | 16.911 ± 4.137 | 22.580 ± 1.506 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 6.173 ± 0.044 | - | 3.704 ± 0.014 | - | 5.920 ± 0.015 | 6.277 ± 0.071 | 5.765 ± 0.356 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 8 | `1024x1024` | 5.090 ± 0.076 | - | 2.608 ± 0.009 | - | 3.503 ± 0.031 | 5.345 ± 0.286 | 3.493 ± 0.437 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 5.771 ± 0.025 | - | 5.784 ± 0.013 | - | 6.309 ± 0.019 | 6.456 ± 0.007 | 6.278 ± 0.014 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 8 | `160x160` | 5.805 ± 0.023 | - | 5.851 ± 0.012 | - | 6.320 ± 0.017 | 6.509 ± 0.022 | 6.514 ± 0.122 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.676 ± 0.017 | - | 7.658 ± 0.010 | - | 7.186 ± 0.016 | 8.134 ± 0.022 | 7.912 ± 0.019 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 8 | `192x192` | 7.786 ± 0.010 | - | 7.794 ± 0.012 | - | 7.122 ± 0.031 | 8.218 ± 0.031 | 8.039 ± 0.021 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 7.707 ± 0.009 | - | 7.459 ± 0.017 | - | 8.933 ± 0.010 | 22.281 ± 0.094 | 8.009 ± 0.050 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 8 | `512x512` | 7.182 ± 0.031 | - | 7.195 ± 0.010 | - | 7.645 ± 0.013 | 22.146 ± 0.586 | 7.960 ± 0.027 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.147 ± 0.000 | 0.148 ± 0.001 | unsupported | - | 0.318 ± 0.056 | 1.086 ± 0.026 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.494 ± 0.005 | 1.508 ± 0.001 | unsupported | - | 3.118 ± 0.021 | 4.604 ± 2.255 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `256x128` | 0.142 ± 0.000 | 0.148 ± 0.005 | unsupported | - | 0.262 ± 0.009 | 0.866 ± 0.503 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `768x384` | 1.256 ± 0.003 | 1.257 ± 0.003 | unsupported | - | 1.797 ± 0.009 | 7.136 ± 1.009 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 5.719 ± 0.029 | - | 5.817 ± 0.036 | - | 10.466 ± 0.039 | 8.887 ± 0.044 | 7.161 ± 0.110 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 8 | `768x768` | 3.753 ± 0.019 | - | 3.834 ± 0.032 | - | 5.913 ± 0.019 | 6.652 ± 0.323 | 4.757 ± 0.079 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 3.705 ± 0.015 | 3.659 ± 0.029 | - | 3.430 ± 0.017 | 31.324 ± 0.305 | 3.153 ± 0.047 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 8 | `768x384,rhs=16` | - | 2.993 ± 0.019 | 3.013 ± 0.033 | - | 2.013 ± 0.021 | 31.512 ± 7.341 | 2.827 ± 0.255 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 6.249 ± 0.063 | - | 6.249 ± 0.049 | - | 9.443 ± 0.031 | 10.927 ± 0.078 | 13.990 ± 5.107 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 8 | `1024x1024` | 5.071 ± 0.082 | - | 5.168 ± 0.119 | - | 6.633 ± 0.842 | 10.187 ± 0.364 | 10.644 ± 6.773 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.200 ± 0.005 | - | 0.169 ± 0.005 | - | 0.863 ± 0.019 | 1.691 ± 0.148 | 2.924 ± 0.177 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 8 | `2048x2048` | 0.103 ± 0.007 | - | 0.098 ± 0.012 | - | 0.852 ± 0.023 | 5.156 ± 0.717 | 2.986 ± 0.005 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 8.848 ± 0.103 | - | 8.925 ± 0.010 | - | 11.755 ± 0.043 | 11.859 ± 0.127 | 12.428 ± 0.631 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 8 | `512x256` | 8.738 ± 0.084 | - | 8.847 ± 0.044 | - | 9.708 ± 0.043 | 14.758 ± 3.162 | 12.132 ± 0.662 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 8.862 ± 0.071 | - | 8.923 ± 0.020 | - | 11.767 ± 0.045 | 11.691 ± 0.184 | 12.343 ± 0.331 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 8 | `512x256` | 8.824 ± 0.089 | - | 8.845 ± 0.069 | - | 9.711 ± 0.026 | 14.682 ± 2.736 | 12.178 ± 0.516 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.514 ± 0.006 | 0.518 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 5.437 ± 0.140 | 5.473 ± 0.027 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `256x128` | 0.513 ± 0.002 | 0.517 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `768x384` | 4.069 ± 0.114 | 4.018 ± 0.020 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.510 ± 0.006 | 0.515 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 5.464 ± 0.045 | 5.413 ± 0.008 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `256x128` | 0.510 ± 0.001 | 0.514 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `768x384` | 4.074 ± 0.024 | 4.021 ± 0.022 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 6.234 ± 0.069 | - | 3.694 ± 0.008 | - | 5.915 ± 0.013 | 6.256 ± 0.030 | 5.830 ± 0.328 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 8 | `1024x1024` | 5.130 ± 0.070 | - | 2.602 ± 0.011 | - | 3.489 ± 0.008 | 5.292 ± 0.250 | 3.517 ± 0.572 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 12.001 ± 0.093 | 12.084 ± 0.028 | - | 22.659 ± 0.013 | 30.951 ± 0.289 | 32.083 ± 1.329 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 8 | `768x384` | - | 9.561 ± 0.090 | 9.567 ± 0.035 | - | 19.774 ± 0.049 | 32.382 ± 0.559 | 30.554 ± 0.861 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 7.315 ± 0.039 | - | 7.298 ± 0.027 | - | 10.356 ± 0.030 | 43.972 ± 2.156 | 8.970 ± 0.256 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 8 | `4096x4096,rhs=64` | 6.917 ± 0.028 | - | 6.708 ± 0.029 | - | 7.300 ± 0.106 | 44.463 ± 9.548 | 7.740 ± 0.152 | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.021 ± 0.000 | 0.021 ± 0.000 | 1 | 0.038 ± 0.002 | 0.055 ± 0.009 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.247 ± 0.004 | 0.251 ± 0.004 | 0.251 ± 0.004 | 1 | 0.372 ± 0.005 | 0.149 ± 0.067 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `1024x64` | 0.013 ± 0.000 | 0.014 ± 0.000 | 0.014 ± 0.000 | 1 | 0.023 ± 0.004 | 0.028 ± 0.006 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `4096x256` | 0.128 ± 0.003 | 0.130 ± 0.001 | 0.130 ± 0.001 | 1 | 0.278 ± 0.017 | 0.173 ± 0.125 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | 1 | 0.043 ± 0.004 | 0.066 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.117 ± 0.002 | 0.122 ± 0.003 | 0.122 ± 0.003 | 1 | 0.233 ± 0.016 | 0.530 ± 0.037 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 1 | 0.030 ± 0.005 | 0.046 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `4096x256` | 0.063 ± 0.001 | 0.065 ± 0.001 | 0.064 ± 0.003 | 1 | 0.144 ± 0.017 | 0.326 ± 0.018 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.031 ± 0.000 | 1 | 0.041 ± 0.001 | 0.059 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.415 ± 0.001 | 0.419 ± 0.003 | 0.419 ± 0.003 | 1 | 0.577 ± 0.027 | 0.373 ± 0.029 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | 1 | 0.025 ± 0.001 | 0.076 ± 0.016 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `4096x256` | 0.210 ± 0.001 | 0.212 ± 0.002 | 0.213 ± 0.003 | 1 | 0.301 ± 0.016 | 0.393 ± 0.048 | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `1024x64` | 0.050 ± 0.000 (superseded) | 0.063 ± 0.001 (superseded) | unsupported | - | 0.037 ± 0.001 (superseded) | 0.084 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `4096x256` | 0.213 ± 0.006 (superseded) | 0.230 ± 0.005 (superseded) | unsupported | - | 0.224 ± 0.004 (superseded) | 0.404 ± 0.016 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `1024x64` | 0.051 ± 0.001 (superseded) | 0.063 ± 0.000 (superseded) | unsupported | - | 0.023 ± 0.001 (superseded) | 0.083 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `4096x256` | 0.199 ± 0.005 (superseded) | 0.212 ± 0.004 (superseded) | unsupported | - | 0.192 ± 0.010 (superseded) | 0.550 ± 0.141 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.055 ± 0.000 | 11 | 0.038 ± 0.001 | 0.086 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.105 ± 0.002 | 0.105 ± 0.002 | 0.338 ± 0.011 | 11 | 0.223 ± 0.005 | 0.426 ± 0.052 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.013 ± 0.000 | 0.013 ± 0.000 | 0.049 ± 0.000 | 11 | 0.024 ± 0.001 | 0.085 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.054 ± 0.002 | 0.055 ± 0.002 | 0.195 ± 0.008 | 11 | 0.201 ± 0.018 | 0.425 ± 0.023 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.014 ± 0.000 | 0.053 ± 0.001 | 11 | 0.083 ± 0.002 | 0.071 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.153 ± 0.002 | 0.156 ± 0.001 | 0.219 ± 0.014 | 11 | 0.771 ± 0.017 | 0.366 ± 0.027 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.021 ± 0.000 | 0.014 ± 0.000 | 0.052 ± 0.001 | 11 | 0.070 ± 0.001 | 0.047 ± 0.019 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.101 ± 0.001 | 0.085 ± 0.001 | 0.212 ± 0.007 | 11 | 0.905 ± 0.023 | 0.386 ± 0.040 | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `1024x64` | 0.060 ± 0.002 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.021 ± 0.000 (superseded) | 0.151 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.005 (superseded) | 0.278 ± 0.001 (superseded) | unsupported | - | 0.139 ± 0.003 (superseded) | 0.675 ± 0.019 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `1024x64` | 0.060 ± 0.001 (superseded) | 0.069 ± 0.001 (superseded) | unsupported | - | 0.018 ± 0.001 (superseded) | 0.147 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `4096x256` | 0.238 ± 0.008 (superseded) | 0.242 ± 0.010 (superseded) | unsupported | - | 0.155 ± 0.021 (superseded) | 0.855 ± 0.037 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.027 ± 0.000 | 0.027 ± 0.000 | 0.070 ± 0.000 | 10 | 0.023 ± 0.003 | 0.147 ± 0.007 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.256 ± 0.001 | 0.255 ± 0.001 | 0.413 ± 0.015 | 10 | 0.140 ± 0.002 | 0.702 ± 0.025 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.063 ± 0.000 | 10 | 0.018 ± 0.002 | 0.146 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.136 ± 0.001 | 0.134 ± 0.001 | 0.246 ± 0.010 | 10 | 0.158 ± 0.014 | 0.823 ± 0.028 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.025 ± 0.000 | 0.024 ± 0.000 | 0.061 ± 0.000 | 10 | 0.044 ± 0.000 | 0.083 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.262 ± 0.002 | 0.264 ± 0.003 | 0.265 ± 0.007 | 10 | 0.194 ± 0.002 | 0.448 ± 0.019 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.020 ± 0.000 | 0.021 ± 0.001 | 0.059 ± 0.000 | 10 | 0.044 ± 0.000 | 0.085 ± 0.005 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.154 ± 0.003 | 0.150 ± 0.003 | 0.236 ± 0.012 | 10 | 0.358 ± 0.004 | 0.575 ± 0.035 | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.086 ± 0.001 (superseded) | unsupported | - | unsupported | 0.166 ± 0.004 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `4096x256` | 0.353 ± 0.005 (superseded) | 0.371 ± 0.012 (superseded) | unsupported | - | unsupported | 0.849 ± 0.033 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.087 ± 0.001 (superseded) | unsupported | - | unsupported | 0.168 ± 0.062 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `4096x256` | 0.329 ± 0.010 (superseded) | 0.340 ± 0.011 (superseded) | unsupported | - | unsupported | 0.888 ± 0.228 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.045 ± 0.000 | 0.045 ± 0.001 | 0.089 ± 0.000 | 13 | unsupported | 0.165 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.592 ± 0.001 | 0.591 ± 0.004 | 0.629 ± 0.009 | 13 | unsupported | 0.878 ± 0.041 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.028 ± 0.000 | 0.028 ± 0.000 | 0.083 ± 0.000 | 13 | unsupported | 0.169 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.302 ± 0.014 | 0.303 ± 0.003 | 0.375 ± 0.014 | 13 | unsupported | 0.895 ± 0.062 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.048 ± 0.000 | 0.088 ± 0.001 | 13 | unsupported | 0.101 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.554 ± 0.010 | 0.546 ± 0.007 | 0.421 ± 0.006 | 13 | unsupported | 0.634 ± 0.059 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.031 ± 0.000 | 0.032 ± 0.000 | 0.087 ± 0.001 | 13 | unsupported | 0.140 ± 0.049 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.319 ± 0.006 | 0.314 ± 0.008 | 0.405 ± 0.006 | 13 | unsupported | 0.637 ± 0.062 | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.001 (superseded) | unsupported | - | 0.007 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `4096x256` | 0.033 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.019 ± 0.000 (superseded) | 0.076 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.000 (superseded) | unsupported | - | 0.006 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `4096x256` | 0.023 ± 0.001 (superseded) | 0.026 ± 0.000 (superseded) | unsupported | - | 0.012 ± 0.000 (superseded) | 0.078 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.027 ± 0.002 | 0.024 ± 0.001 | 0.028 ± 0.001 | 3 | 0.019 ± 0.001 | 0.079 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.015 ± 0.000 | 0.018 ± 0.000 | 0.017 ± 0.000 | 3 | 0.012 ± 0.000 | 0.092 ± 0.018 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.007 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.028 ± 0.001 | 0.033 ± 0.000 | 0.031 ± 0.000 | 3 | 0.066 ± 0.000 | 0.054 ± 0.004 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.010 ± 0.000 | 0.010 ± 0.000 | 3 | 0.007 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.023 ± 0.000 | 0.022 ± 0.001 | 0.025 ± 0.001 | 3 | 0.041 ± 0.001 | 0.060 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.072 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `4096x256` | 0.111 ± 0.003 (superseded) | 0.121 ± 0.003 (superseded) | unsupported | - | 0.105 ± 0.001 (superseded) | 0.384 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `1024x64` | 0.026 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.075 ± 0.006 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `4096x256` | 0.103 ± 0.003 (superseded) | 0.110 ± 0.002 (superseded) | unsupported | - | 0.146 ± 0.010 (superseded) | 0.494 ± 0.048 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.030 ± 0.000 | 7 | 0.041 ± 0.001 | 0.075 ± 0.006 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.065 ± 0.003 | 0.064 ± 0.002 | 0.190 ± 0.006 | 7 | 0.106 ± 0.001 | 0.397 ± 0.034 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.026 ± 0.000 | 7 | 0.041 ± 0.002 | 0.053 ± 0.002 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.036 ± 0.002 | 0.036 ± 0.001 | 0.102 ± 0.005 | 7 | 0.168 ± 0.023 | 0.527 ± 0.080 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.027 ± 0.000 | 7 | 0.090 ± 0.001 | 0.066 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.107 ± 0.007 | 0.109 ± 0.001 | 0.107 ± 0.003 | 7 | 0.842 ± 0.010 | 0.375 ± 0.029 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.011 ± 0.000 | 0.027 ± 0.000 | 7 | 0.090 ± 0.000 | 0.067 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.070 ± 0.002 | 0.063 ± 0.002 | 0.109 ± 0.002 | 7 | 1.076 ± 0.010 | 0.386 ± 0.179 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.029 ± 0.004 | 0.055 ± 0.007 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.084 ± 0.001 | 0.088 ± 0.002 | 0.087 ± 0.002 | 1 | 0.222 ± 0.015 | 0.326 ± 0.038 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.001 | 1 | 0.029 ± 0.002 | 0.054 ± 0.007 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `4096x256` | 0.045 ± 0.002 | 0.047 ± 0.002 | 0.047 ± 0.002 | 1 | 0.139 ± 0.018 | 0.313 ± 0.020 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.028 ± 0.001 | 0.055 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.087 ± 0.002 | 0.092 ± 0.001 | 0.092 ± 0.002 | 1 | 0.228 ± 0.019 | 0.318 ± 0.018 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.028 ± 0.002 | 0.059 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `4096x256` | 0.047 ± 0.002 | 0.049 ± 0.001 | 0.050 ± 0.003 | 1 | 0.137 ± 0.019 | 0.370 ± 0.028 | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.025 ± 0.001 (superseded) | 0.145 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.003 (superseded) | 0.276 ± 0.004 (superseded) | unsupported | - | 0.171 ± 0.003 (superseded) | 0.666 ± 0.025 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.071 ± 0.000 (superseded) | unsupported | - | 0.017 ± 0.000 (superseded) | 0.144 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `4096x256` | 0.239 ± 0.015 (superseded) | 0.247 ± 0.011 (superseded) | unsupported | - | 0.089 ± 0.002 (superseded) | 0.860 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.068 ± 0.000 | 9 | 0.026 ± 0.003 | 0.146 ± 0.008 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.121 ± 0.001 | 0.120 ± 0.001 | 0.442 ± 0.008 | 9 | 0.169 ± 0.002 | 0.689 ± 0.025 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.062 ± 0.002 | 9 | 0.018 ± 0.001 | 0.144 ± 0.006 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.064 ± 0.002 | 0.067 ± 0.002 | 0.252 ± 0.011 | 9 | 0.089 ± 0.002 | 0.702 ± 0.188 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.020 ± 0.000 | 0.020 ± 0.000 | 0.061 ± 0.000 | 9 | 0.053 ± 0.001 | 0.081 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.177 ± 0.004 | 0.166 ± 0.002 | 0.260 ± 0.006 | 9 | 0.585 ± 0.004 | 0.449 ± 0.017 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.018 ± 0.000 | 0.017 ± 0.000 | 0.060 ± 0.000 | 9 | 0.073 ± 0.001 | 0.061 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.116 ± 0.003 | 0.120 ± 0.002 | 0.242 ± 0.010 | 9 | 0.424 ± 0.002 | 0.611 ± 0.169 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.000 | 1 | 0.065 ± 0.001 | 0.129 ± 0.006 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.363 ± 0.002 | 0.368 ± 0.001 | 0.369 ± 0.004 | 1 | 0.531 ± 0.019 | 0.933 ± 0.049 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `1024x64` | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.017 ± 0.000 | 1 | 0.066 ± 0.002 | 0.127 ± 0.020 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `4096x256` | 0.185 ± 0.001 | 0.186 ± 0.001 | 0.188 ± 0.003 | 1 | 0.284 ± 0.019 | 0.967 ± 0.038 | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `1024x64` | 0.240 ± 0.003 (superseded) | 0.565 ± 0.010 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.041 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `4096x256` | 3.178 ± 0.027 (superseded) | 8.718 ± 0.122 (superseded) | unsupported | - | 1.089 ± 0.017 (superseded) | 0.311 ± 0.021 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `1024x64` | 0.244 ± 0.003 (superseded) | 0.561 ± 0.003 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.055 ± 0.007 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `4096x256` | 2.475 ± 0.017 (superseded) | 8.023 ± 0.031 (superseded) | unsupported | - | 0.637 ± 0.016 (superseded) | 0.320 ± 0.036 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.245 ± 0.002 | 0.249 ± 0.002 | 0.243 ± 0.001 | 43 | 0.117 ± 0.002 | 0.043 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 3.178 ± 0.024 | 3.500 ± 0.022 | 3.505 ± 0.028 | 49 | 1.166 ± 0.044 | 0.331 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.240 ± 0.002 | 0.255 ± 0.003 | 0.249 ± 0.002 | 43 | 0.116 ± 0.003 | 0.046 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 2.344 ± 0.011 | 2.410 ± 0.028 | 2.435 ± 0.056 | 49 | 0.653 ± 0.023 | 0.357 ± 0.036 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.237 ± 0.001 | 0.251 ± 0.002 | 0.244 ± 0.001 | 43 | 0.180 ± 0.000 | 0.052 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 3.217 ± 0.035 | 3.540 ± 0.023 | 3.523 ± 0.026 | 49 | 1.431 ± 0.008 | 0.554 ± 0.042 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.245 ± 0.001 | 0.255 ± 0.002 | 0.250 ± 0.001 | 43 | 0.181 ± 0.000 | 0.057 ± 0.003 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 2.510 ± 0.026 | 2.576 ± 0.030 | 2.628 ± 0.013 | 49 | 0.755 ± 0.008 | 0.522 ± 0.023 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 13.377 ± 0.036 | - | unsupported | - | 13.188 ± 0.011 | - | 21.930 ± 0.026 | 21.706 ± 0.408 |
| cpu/output_reuse | `add_into` | - | f64 | 8 | `33554432` | 13.482 ± 0.009 | - | unsupported | - | 13.172 ± 0.017 | - | 21.930 ± 0.020 | 15.291 ± 0.190 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 9.236 ± 0.009 | - | unsupported | - | 8.913 ± 0.018 | - | 14.376 ± 0.056 | 8.816 ± 0.037 |
| cpu/output_reuse | `conj_into` | - | c64 | 8 | `16777216` | 9.280 ± 0.008 | - | unsupported | - | 8.823 ± 0.018 | - | 14.342 ± 0.035 | 8.621 ± 0.020 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 8.925 ± 0.122 | - | unsupported | - | 8.897 ± 0.009 | - | 11.091 ± 0.071 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 8 | `33554432` | 9.076 ± 0.019 | - | unsupported | - | 8.826 ± 0.026 | - | 11.046 ± 0.040 | - |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 13.277 ± 0.017 | - | unsupported | - | 13.128 ± 0.018 | - | 22.064 ± 0.031 | 22.326 ± 0.087 |
| cpu/output_reuse | `div_into` | - | f64 | 8 | `33554432` | 13.310 ± 0.009 | - | unsupported | - | 13.099 ± 0.010 | - | 22.073 ± 0.031 | 15.405 ± 0.268 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 6.143 ± 0.010 | - | unsupported | - | 17.650 ± 0.023 | - | 7.684 ± 0.008 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 8 | `1024x1024` | 3.156 ± 0.012 | - | unsupported | - | 11.107 ± 0.035 | - | 4.309 ± 0.018 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 6.177 ± 0.010 | - | unsupported | - | 17.571 ± 0.024 | - | 7.636 ± 0.013 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 8 | `1024x1024` | 3.179 ± 0.010 | - | unsupported | - | 11.078 ± 0.026 | - | 3.668 ± 0.009 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 13.290 ± 0.008 | - | unsupported | - | 13.161 ± 0.006 | - | 22.033 ± 0.015 | 22.106 ± 0.066 |
| cpu/output_reuse | `mul_into` | - | f64 | 8 | `33554432` | 13.375 ± 0.029 | - | unsupported | - | 13.111 ± 0.016 | - | 21.939 ± 0.030 | 15.386 ± 0.110 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 8.883 ± 0.102 | - | unsupported | - | 8.905 ± 0.007 | - | 14.509 ± 0.059 | 16.472 ± 0.069 |
| cpu/output_reuse | `neg_into` | - | f64 | 8 | `33554432` | 9.073 ± 0.025 | - | unsupported | - | 8.818 ± 0.016 | - | 14.564 ± 0.030 | 11.711 ± 0.105 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.243 ± 0.001 | unsupported | unsupported | - | 0.309 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.126 ± 0.002 | unsupported | unsupported | - | 3.543 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `256x256,rhs=16` | 0.227 ± 0.001 | unsupported | unsupported | - | 0.299 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `768x768,rhs=16` | 1.669 ± 0.002 | unsupported | unsupported | - | 2.060 ± 0.005 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 13.324 ± 0.031 | - | unsupported | - | 13.178 ± 0.011 | - | 22.027 ± 0.027 | 22.114 ± 0.084 |
| cpu/output_reuse | `sub_into` | - | f64 | 8 | `33554432` | 13.466 ± 0.022 | - | unsupported | - | 13.160 ± 0.009 | - | 21.922 ± 0.010 | 15.416 ± 0.180 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 19.246 ± 0.274 | - | 0.001 ± 0.000 | - | 14.345 ± 0.458 | 14.778 ± 0.499 | 63.239 ± 0.395 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 8 | `8192x1 -> 8192x4096` | 10.367 ± 0.050 | - | 0.001 ± 0.000 | - | 9.000 ± 0.153 | 14.921 ± 0.274 | 64.302 ± 0.551 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 10.850 ± 0.195 | - | 10.252 ± 0.294 | - | 10.928 ± 0.182 | 12.116 ± 0.276 | 32.604 ± 0.404 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 8 | `33554432` | 8.372 ± 0.134 | - | 8.295 ± 0.191 | - | 8.428 ± 0.116 | 12.039 ± 0.190 | 32.676 ± 0.430 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 28.952 ± 0.418 | - | 29.411 ± 0.655 | - | 28.519 ± 0.179 | 29.395 ± 0.452 | 126.656 ± 2.143 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 8 | `8192 -> 8192x8192` | 16.458 ± 0.795 | - | 16.691 ± 0.444 | - | 16.797 ± 0.485 | 29.434 ± 0.409 | 126.194 ± 2.014 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 8.768 ± 0.362 | - | 8.653 ± 0.218 | - | 11.976 ± 0.083 | 10.910 ± 0.348 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 8 | `8388608x2x2 -> 8388608x2` | 6.185 ± 0.282 | - | 6.194 ± 0.108 | - | 8.712 ± 0.089 | 10.924 ± 0.327 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 17.715 ± 0.529 | - | 0.001 ± 0.000 | - | 16.906 ± 0.594 | 21.447 ± 0.444 | 77.215 ± 1.392 | - |
| cpu/structural_shape | `reshape` | - | f64 | 8 | `33554432 -> 8192x4096` | 11.720 ± 0.281 | - | 0.001 ± 0.000 | - | 12.310 ± 0.339 | 13.927 ± 0.325 | 79.922 ± 0.743 | - |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 16.736 ± 0.525 | - | 0.001 ± 0.000 | - | 40.478 ± 0.293 | 19.381 ± 1.483 | 156.622 ± 0.499 | 35.700 ± 2.079 |
| cpu/structural_shape | `transpose` | - | f64 | 8 | `4096x4096` | 9.219 ± 0.173 | - | 0.001 ± 0.000 | - | 40.260 ± 0.063 | 19.667 ± 1.295 | 158.759 ± 0.527 | 24.272 ± 1.791 |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 9.286 ± 0.154 | - | 8.594 ± 0.352 | - | 11.685 ± 0.367 | 10.046 ± 0.218 | 40.663 ± 0.700 | - |
| cpu/structural_shape | `tril` | - | f64 | 8 | `4096x4096` | 5.728 ± 0.239 | - | 4.810 ± 0.926 | - | 6.858 ± 0.177 | 10.168 ± 0.158 | 40.867 ± 0.688 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 8.833 ± 0.461 | - | 9.031 ± 0.376 | - | 10.014 ± 0.143 | 10.079 ± 0.302 | 40.839 ± 0.266 | - |
| cpu/structural_shape | `triu` | - | f64 | 8 | `4096x4096` | 5.114 ± 1.075 | - | 5.791 ± 0.334 | - | 6.660 ± 0.330 | 10.116 ± 0.205 | 40.797 ± 0.239 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 8 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 8 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 8 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 8 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |

## Superseded rows

The following legacy axis-specific rows are preserved with their original recorded values for historical traceability, marked `superseded` (`benchmarks/superseded-rows.yaml`). Do not read ratios across backends from these rows; use the `contiguous_axis` and `strided_axis` replacement rows instead.

- `cpu/elementwise_reduction/masked_log_softmax_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_log_softmax_contiguous_axis`, `masked_log_softmax_strided_axis`.
- `cpu/elementwise_reduction/reduce_max_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis`, `reduce_max_strided_axis`.
- `cpu/elementwise_reduction/reduce_max_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_max_contiguous_axis`, `reduce_max_strided_axis`.
- `cpu/elementwise_reduction/reduce_min_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis`, `reduce_min_strided_axis`.
- `cpu/elementwise_reduction/reduce_min_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_min_contiguous_axis`, `reduce_min_strided_axis`.
- `cpu/elementwise_reduction/reduce_prod_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis`, `reduce_prod_strided_axis`.
- `cpu/elementwise_reduction/reduce_prod_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_prod_contiguous_axis`, `reduce_prod_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis`, `reduce_sum_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_axis1` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_contiguous_axis`, `reduce_sum_strided_axis`.
- `cpu/elementwise_reduction/reduce_sum_squares_axis0` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_sum_squares_contiguous_axis`, `reduce_sum_squares_strided_axis`.
- `cpu/neural_public_api/layer_norm` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `layer_norm_contiguous_axis`, `layer_norm_strided_axis`.
- `cpu/neural_public_api/log_softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `log_softmax_contiguous_axis`, `log_softmax_strided_axis`.
- `cpu/neural_public_api/masked_softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `masked_softmax_contiguous_axis`, `masked_softmax_strided_axis`.
- `cpu/neural_public_api/reduce_mean` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `reduce_mean_contiguous_axis`, `reduce_mean_strided_axis`.
- `cpu/neural_public_api/rms_norm` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `rms_norm_contiguous_axis`, `rms_norm_strided_axis`.
- `cpu/neural_public_api/softmax` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `softmax_contiguous_axis`, `softmax_strided_axis`.
- `cpu/neural_public_api/take_along_axis` (tenferro-benchmark#626): paired logical axis across row-major (PyTorch/JAX) and column-major (tenferro-rs/Julia) native layouts; superseded by layout_class-paired contiguous_axis and strided_axis rows. Replaced by: `take_along_axis_contiguous_axis`, `take_along_axis_strided_axis`.

## Trace launch counts

Per-operation trace launch and elementwise-region counters recorded on a steady-state untimed pass.

| suite | benchmark | dtype | threads | shape | backend | launches/op | planned commands | submissions/op | planned regions (ops) | fused/op | fallback/op |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| cpu/neural_public_api | `erf` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `erf` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `gelu_tanh` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softplus` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 43 | 43 | 43 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `take_along_axis_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 49 | 49 | 49 | 0 (0) | 0 | 0 |

## Short-operation batches

Total batch duration and normalized ns/op are shown without rounding sub-microsecond calls to zero. Metadata views require no execution session.

| Operation | Dtype | Shape | Threads | Backend | Operations/batch | Median batch ms | Median ns/op |
|---|---|---|---:|---|---:|---:|---:|
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.411184 | 150699.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.939341 | 58708.81 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.945271 | 59079.44 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.409464 | 150591.50 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.566932 | 35433.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.558202 | 34887.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.167892 | 135493.25 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.875233 | 54702.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.870504 | 54406.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 2.125374 | 132835.88 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.574902 | 35931.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.568352 | 35522.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 2.745246 | 171577.88 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 2.690458 | 168153.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 1.387087 | 86692.94 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 1.392116 | 87007.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.249129 | 390570.56 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.345096 | 396568.50 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 3.775622 | 235976.38 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 3.688395 | 230524.69 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 17.374320 | 1085895.00 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 5.082922 | 317682.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.358746 | 147421.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.365026 | 147814.12 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 73.670187 | 4604386.69 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 49.886728 | 3117920.50 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 23.907394 | 1494212.12 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 24.122707 | 1507669.19 |
| householder_qr | f64 | `256x128` | 8 | JAX Python (XLA CPU) (ms) | 16 | 13.855820 | 865988.75 |
| householder_qr | f64 | `256x128` | 8 | PyTorch Python (ms) | 16 | 4.189819 | 261863.69 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 2.269199 | 141824.94 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 2.366396 | 147899.75 |
| householder_qr | f64 | `768x384` | 8 | JAX Python (XLA CPU) (ms) | 16 | 114.171527 | 7135720.44 |
| householder_qr | f64 | `768x384` | 8 | PyTorch Python (ms) | 16 | 28.754400 | 1797150.00 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 20.101852 | 1256365.75 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 20.106472 | 1256654.50 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.226093 | 514130.81 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.287841 | 517990.06 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 86.998413 | 5437400.81 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 87.572326 | 5473270.38 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.215394 | 513462.12 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.278301 | 517393.81 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 65.096247 | 4068515.44 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 64.283082 | 4017692.62 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 8.165575 | 510348.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 8.244143 | 515258.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 87.425700 | 5464106.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 86.605815 | 5412863.44 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 8.154246 | 509640.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 8.218654 | 513665.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 65.184065 | 4074004.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 64.343671 | 4021479.44 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.530750 | 55167.97 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.431804 | 37996.94 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.304400 | 20381.25 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.318569 | 20602.64 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.363478 | 21304.34 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.189603 | 148700.38 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.972528 | 371566.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.973579 | 246697.38 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.006997 | 250874.63 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.005357 | 250669.62 |
| erf | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.806221 | 28222.20 |
| erf | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.501972 | 23468.31 |
| erf | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.863123 | 13486.30 |
| erf | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.869753 | 13589.89 |
| erf | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.919811 | 14372.05 |
| erf | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 1.382675 | 172834.38 |
| erf | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.220411 | 277551.38 |
| erf | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.024698 | 128087.25 |
| erf | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.036567 | 129570.88 |
| erf | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.037278 | 129659.75 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.253737 | 66464.64 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.739015 | 42797.11 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.705088 | 11017.00 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.716978 | 11202.78 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.768006 | 12000.09 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.238718 | 529839.75 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.864172 | 233021.50 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.936090 | 117011.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.979719 | 122464.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.978790 | 122348.75 |
| gelu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.951565 | 46118.20 |
| gelu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.926440 | 30100.62 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.496205 | 7753.20 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.498634 | 7791.16 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.550043 | 8594.42 |
| gelu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.605005 | 325625.62 |
| gelu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.150384 | 143798.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.504095 | 63011.87 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.517704 | 64713.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.514384 | 64298.00 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.806331 | 59473.92 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.622878 | 40982.47 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.892881 | 29576.27 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.911140 | 29861.56 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.960949 | 30639.83 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.986667 | 373333.38 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.613566 | 576695.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.317326 | 414665.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.355755 | 419469.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.353795 | 419224.38 |
| gelu_tanh | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.849562 | 75774.41 |
| gelu_tanh | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.577831 | 24653.61 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.087316 | 16989.31 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.095366 | 17115.09 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.187103 | 18548.48 |
| gelu_tanh | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.144528 | 393066.00 |
| gelu_tanh | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.411605 | 301450.62 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.679948 | 209993.50 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.698307 | 212288.38 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.702156 | 212769.50 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.482168 | 85658.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.430734 | 37980.22 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.830514 | 12976.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.844234 | 13191.16 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.530079 | 55157.48 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.408374 | 426046.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.786204 | 223275.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.837884 | 104735.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.841534 | 105191.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.701735 | 337716.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.426424 | 84787.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.539732 | 24058.31 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.828364 | 12943.19 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.843954 | 13186.78 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.107263 | 48550.98 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.399450 | 424931.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.608590 | 201073.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.430507 | 53813.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.439646 | 54955.75 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.556291 | 194536.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.564498 | 71320.28 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.281286 | 82520.09 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.356848 | 21200.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.906801 | 14168.77 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.399853 | 53122.70 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.931228 | 366403.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.171518 | 771439.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.225782 | 153222.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.244222 | 155527.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.751725 | 218965.62 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.999952 | 46874.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.497369 | 70271.39 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.352307 | 21129.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.907712 | 14183.00 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.346136 | 52283.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.085860 | 385732.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 7.241153 | 905144.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.805675 | 100709.38 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.677238 | 84654.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.695197 | 211899.62 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.420875 | 147201.17 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.483864 | 23185.38 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.743755 | 27246.17 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.753946 | 27405.41 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.477690 | 69963.91 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.613755 | 701719.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.118475 | 139809.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.046636 | 255829.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.041336 | 255167.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.306727 | 413340.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.358736 | 146230.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.174623 | 18353.48 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.224972 | 19140.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.234741 | 19292.83 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 4.059543 | 63430.36 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 6.584626 | 823078.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.266121 | 158265.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.085706 | 135713.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.070767 | 133845.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.971358 | 246419.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.286175 | 82596.48 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.810222 | 43909.72 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.626869 | 25419.83 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.559001 | 24359.39 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.932977 | 61452.77 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.587308 | 448413.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.551682 | 193960.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.097044 | 262130.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.112284 | 264035.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.119124 | 264890.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.468022 | 85437.84 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 2.800182 | 43752.84 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.277840 | 19966.25 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.374647 | 21478.86 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.803341 | 59427.20 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.600221 | 575027.62 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.866201 | 358275.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.235991 | 154498.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.197103 | 149637.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.891511 | 236438.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.553410 | 164897.03 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.886770 | 45105.78 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.881930 | 45030.16 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.708492 | 89195.19 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.026790 | 878348.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.739502 | 592437.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.728322 | 591040.25 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.032323 | 629040.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 10.842928 | 169420.75 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.775984 | 27749.75 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.789074 | 27954.28 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 5.337723 | 83401.92 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.162708 | 895338.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.417705 | 302213.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.424684 | 303085.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 3.003296 | 375412.00 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.461798 | 100965.59 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.069124 | 47955.06 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.058585 | 47790.39 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.655373 | 88365.20 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.075472 | 634434.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.429052 | 553631.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.368444 | 546055.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.368675 | 421084.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 8.961450 | 140022.66 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.979548 | 30930.44 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 2.054576 | 32102.75 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 5.563786 | 86934.16 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.097635 | 637204.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 2.552950 | 319118.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 2.510881 | 313860.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 3.239059 | 404882.38 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.406916 | 21983.06 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.414067 | 6469.80 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.602491 | 9413.92 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.649300 | 10145.31 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.662120 | 10345.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.631360 | 78920.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.152626 | 19078.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.216803 | 27100.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.189074 | 23634.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.225023 | 28127.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.399385 | 21865.39 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.401058 | 6266.53 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.604351 | 9442.98 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.643790 | 10059.22 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.679129 | 10611.39 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.733346 | 91668.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.096837 | 12104.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.121076 | 15134.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.143296 | 17912.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.134056 | 16757.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.978660 | 15291.56 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.423937 | 6624.02 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.590722 | 9230.03 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.630270 | 9847.97 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.651330 | 10177.03 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.435966 | 54495.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.526644 | 65830.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.226043 | 28255.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.265712 | 33214.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.248202 | 31025.25 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 0.991578 | 15493.41 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.440856 | 6888.38 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.600221 | 9378.45 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.637570 | 9962.03 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.662429 | 10350.45 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.481724 | 60215.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.329850 | 41231.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.186925 | 23365.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.177215 | 22151.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.201424 | 25178.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.827309 | 75426.70 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.634349 | 41161.70 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.591642 | 9244.41 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.601082 | 9391.91 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.892681 | 29573.14 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.177961 | 397245.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.845573 | 105696.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.523353 | 65419.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.510584 | 63823.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.518653 | 189831.62 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.386620 | 52915.94 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 2.650897 | 41420.27 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.596622 | 9322.22 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.600121 | 9376.89 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.682477 | 26288.70 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.215633 | 526954.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.342708 | 167838.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.291811 | 36476.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.289101 | 36137.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.819795 | 102474.38 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.216798 | 65887.47 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.745200 | 89768.75 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.871863 | 13622.86 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.692638 | 10822.47 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.722956 | 26921.19 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.999917 | 374989.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.732861 | 841607.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.852923 | 106615.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.870573 | 108821.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.857944 | 107243.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.261722 | 66589.41 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 5.780079 | 90313.73 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.871233 | 13613.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.696318 | 10879.97 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.698587 | 26540.42 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.087950 | 385993.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 8.607281 | 1075910.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.561602 | 70200.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.507084 | 63385.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.871923 | 108990.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.511860 | 54872.81 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.832783 | 28637.23 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.566652 | 8853.94 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.578082 | 9032.53 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.632080 | 9876.25 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.611829 | 326478.62 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.776815 | 222101.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.669549 | 83693.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.703438 | 87929.75 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.699968 | 87496.00 |
| sigmoid | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.458168 | 54033.88 |
| sigmoid | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.829373 | 28583.95 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.426037 | 6656.83 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.433147 | 6767.92 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.515124 | 8048.81 |
| sigmoid | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.505079 | 313134.88 |
| sigmoid | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.110515 | 138814.38 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.360038 | 45004.75 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.378678 | 47334.75 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.377558 | 47194.75 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.510951 | 54858.61 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.762555 | 27539.92 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.583192 | 9112.38 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.596032 | 9313.00 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.641550 | 10024.22 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.545330 | 318166.25 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.822984 | 227873.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.698948 | 87368.50 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.735147 | 91893.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.735877 | 91984.62 |
| silu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.773568 | 58962.00 |
| silu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.765555 | 27586.80 |
| silu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.435337 | 6802.14 |
| silu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.440526 | 6883.22 |
| silu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.496384 | 7756.00 |
| silu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.961574 | 370196.75 |
| silu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.099656 | 137457.00 |
| silu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.374148 | 46768.50 |
| silu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.393888 | 49236.00 |
| silu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.403718 | 50464.75 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.368488 | 146382.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.655458 | 25866.53 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.900042 | 14063.16 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.906872 | 14169.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 4.371763 | 68308.80 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.513088 | 689136.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.355938 | 169492.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.968900 | 121112.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.959680 | 119960.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.538530 | 442316.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.245891 | 144467.05 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.120485 | 17507.58 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.926571 | 14477.67 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.920871 | 14388.61 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.937647 | 61525.73 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.614468 | 701808.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.709128 | 88641.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.514984 | 64373.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.535973 | 66996.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 2.015687 | 251960.87 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.196868 | 81201.06 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.405154 | 53205.53 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.294420 | 20225.31 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.272810 | 19887.66 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.885288 | 60707.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.591548 | 448943.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.677045 | 584630.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.418836 | 177354.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.327639 | 165954.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.078565 | 259820.63 |
| softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.873024 | 60516.00 |
| softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.671354 | 72989.91 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.130804 | 17668.81 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.091445 | 17053.83 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.829210 | 59831.41 |
| softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.884251 | 610531.38 |
| softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 3.388374 | 423546.75 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.925311 | 115663.88 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.959940 | 119992.50 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.936520 | 242065.00 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.252562 | 128946.28 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.179310 | 65301.72 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.695948 | 26499.19 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.704526 | 26633.22 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.758015 | 27468.98 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.462477 | 932809.62 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.251518 | 531439.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.907610 | 363451.25 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.947948 | 368493.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.949698 | 368712.25 |
| softplus | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 8.153585 | 127399.77 |
| softplus | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.241977 | 66280.89 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.988389 | 15443.58 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.991099 | 15485.92 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.083166 | 16924.47 |
| softplus | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.739849 | 967481.12 |
| softplus | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.269279 | 283659.88 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.479764 | 184970.50 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.490113 | 186264.12 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.503963 | 187995.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.740695 | 42823.36 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.500326 | 117192.59 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.656691 | 244635.80 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 15.940932 | 249077.06 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.524115 | 242564.30 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.645887 | 330735.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.329090 | 1166136.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 25.420476 | 3177559.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 28.001296 | 3500162.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 28.039225 | 3504903.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.916185 | 45565.39 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 7.436557 | 116196.20 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.363649 | 240057.02 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.294000 | 254593.75 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 15.919052 | 248735.19 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.857547 | 357193.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 5.224936 | 653117.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 18.755013 | 2344376.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 19.282277 | 2410284.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 19.480511 | 2435063.88 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.345715 | 52276.80 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.517212 | 179956.44 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 15.148937 | 236702.14 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.032249 | 250503.89 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.631932 | 244248.94 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.429362 | 553670.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.447934 | 1430991.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 25.738497 | 3217312.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 28.318236 | 3539779.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 28.182950 | 3522868.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.643232 | 56925.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 11.566878 | 180732.47 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.688260 | 245129.06 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 16.298410 | 254662.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 15.983360 | 249740.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 4.175335 | 521916.87 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.036012 | 754501.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 20.083352 | 2510419.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 20.607416 | 2575927.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 21.026732 | 2628341.50 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.936917 | 308557.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 3.886390 | 242899.38 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.695085 | 3543442.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 34.009008 | 2125563.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | PyTorch Python (ms) | 16 | 4.783980 | 298998.75 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 3.627557 | 226722.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | PyTorch Python (ms) | 16 | 32.957469 | 2059841.81 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 26.711016 | 1669438.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.019380 | 1211.25 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001850 | 115.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.019529 | 1220.56 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.001950 | 121.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018019 | 1126.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.008630 | 539.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.017970 | 1123.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.007379 | 461.19 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.018590 | 1161.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006780 | 423.75 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | PyTorch Python (ms) | 16 | 0.018229 | 1139.31 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | tenferro-rs direct API (ms) | 16 | 0.006240 | 390.00 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017329 | 1083.06 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003539 | 221.19 |
| transpose_view | f64 | `4096x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 8 | PyTorch Python (ms) | 16 | 0.018099 | 1131.19 |
| transpose_view | f64 | `4096x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.003280 | 205.00 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=8, shape=`2048x1536`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 4.249 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`julia-base`, 55.554 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`julia-base`, 55.799 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 12.1x faster than the slowest successful cell (`julia-base`, 55.799 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 48.609 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.0x faster than the slowest successful cell (`julia-base`, 48.609 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.8x faster than the slowest successful cell (`julia-base`, 52.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 28.9x faster than the slowest successful cell (`julia-base`, 52.105 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.8x faster than the slowest successful cell (`julia-base`, 40.252 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 21.0x faster than the slowest successful cell (`julia-base`, 40.252 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 22.8x faster than the slowest successful cell (`julia-base`, 40.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 22.6x faster than the slowest successful cell (`julia-base`, 40.838 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`julia-base`, 24.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`julia-base`, 24.960 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 12.0x faster than the slowest successful cell (`julia-base`, 25.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 21.6x faster than the slowest successful cell (`julia-base`, 25.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 21.8x faster than the slowest successful cell (`julia-base`, 25.029 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.0x faster than the slowest successful cell (`julia-base`, 50.777 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`julia-base`, 50.777 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.0x faster than the slowest successful cell (`julia-base`, 50.535 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 28.0x faster than the slowest successful cell (`julia-base`, 50.535 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 18.8x faster than the slowest successful cell (`julia-base`, 29.602 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 18.6x faster than the slowest successful cell (`julia-base`, 29.602 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 14.0x faster than the slowest successful cell (`julia-base`, 30.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 36.9x faster than the slowest successful cell (`julia-base`, 30.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 36.6x faster than the slowest successful cell (`julia-base`, 30.300 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 15.9x faster than the slowest successful cell (`julia-base`, 124.605 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 124.605 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 124.605 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 30.4x faster than the slowest successful cell (`julia-base`, 125.240 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `strided-jl` is 10.9x faster than the slowest successful cell (`julia-base`, 125.240 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 125.240 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 19.9x faster than the slowest successful cell (`julia-base`, 125.240 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`jax-cpu`, 1.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`jax-cpu`, 1.192 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`julia-base`, 47.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`julia-base`, 47.141 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`julia-base`, 184.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`julia-base`, 184.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `pytorch-cpu` is 13.4x faster than the slowest successful cell (`julia-base`, 182.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 16.1x faster than the slowest successful cell (`julia-base`, 182.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 16.1x faster than the slowest successful cell (`julia-base`, 182.135 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 21.1x faster than the slowest successful cell (`julia-base`, 47.827 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 21.0x faster than the slowest successful cell (`julia-base`, 47.827 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 27.8x faster than the slowest successful cell (`julia-base`, 50.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.7x faster than the slowest successful cell (`julia-base`, 50.220 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`julia-base`, 139.281 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 12.3x faster than the slowest successful cell (`julia-base`, 139.281 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`julia-base`, 54.918 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`julia-base`, 54.918 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 54.932 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`julia-base`, 54.932 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.3x faster than the slowest successful cell (`julia-base`, 3.599 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 22.7x faster than the slowest successful cell (`julia-base`, 3.599 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 23.3x faster than the slowest successful cell (`julia-base`, 3.599 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `pytorch-cpu` is 44.8x faster than the slowest successful cell (`julia-base`, 3.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-direct` is 37.7x faster than the slowest successful cell (`julia-base`, 3.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `tenferro-trace` is 35.2x faster than the slowest successful cell (`julia-base`, 3.500 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `jax-cpu` is 18.4x faster than the slowest successful cell (`julia-base`, 3.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `pytorch-cpu` is 44.5x faster than the slowest successful cell (`julia-base`, 3.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-direct` is 36.6x faster than the slowest successful cell (`julia-base`, 3.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `tenferro-trace` is 36.3x faster than the slowest successful cell (`julia-base`, 3.437 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 15.6x faster than the slowest successful cell (`julia-base`, 4.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 15.1x faster than the slowest successful cell (`julia-base`, 4.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 22.3x faster than the slowest successful cell (`julia-base`, 3.930 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 17.2x faster than the slowest successful cell (`julia-base`, 3.930 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 21.6x faster than the slowest successful cell (`julia-base`, 3.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 22.1x faster than the slowest successful cell (`julia-base`, 3.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 22.0x faster than the slowest successful cell (`julia-base`, 3.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 22.6x faster than the slowest successful cell (`julia-base`, 3.384 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `jax-cpu` is 21.8x faster than the slowest successful cell (`julia-base`, 3.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 48.2x faster than the slowest successful cell (`julia-base`, 3.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 42.0x faster than the slowest successful cell (`julia-base`, 3.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-trace` is 39.1x faster than the slowest successful cell (`julia-base`, 3.710 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `jax-cpu` is 19.7x faster than the slowest successful cell (`julia-base`, 5.470 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.7x faster than the slowest successful cell (`julia-base`, 5.470 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`julia-base`, 5.470 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4376.2x faster than the slowest successful cell (`julia-base`, 5.470 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `pytorch-cpu` is 16.1x faster than the slowest successful cell (`julia-base`, 5.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`julia-base`, 5.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-trace` is 4251.2x faster than the slowest successful cell (`julia-base`, 5.272 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.790 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.790 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 19.5x faster than the slowest successful cell (`pytorch-cpu`, 0.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 19.1x faster than the slowest successful cell (`pytorch-cpu`, 0.729 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.770 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.770 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`jax-cpu`, 5.534 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 18.3x faster than the slowest successful cell (`jax-cpu`, 5.534 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=8, shape=`1024x4x4,rhs=1`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`jax-cpu`, 0.348 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=8, shape=`1024x8x8,rhs=1`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.953 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=8, shape=`8x32x32,rhs=1`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`jax-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=8, shape=`8x32x32,rhs=1`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.160 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 11.9x faster than the slowest successful cell (`jax-cpu`, 1.719 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`jax-cpu`, 1.719 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 4.623 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`pytorch-cpu`, 4.623 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 14.579 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 14.579 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 1.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.552 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 3.925 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.1x faster than the slowest successful cell (`pytorch-cpu`, 3.925 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 12.805 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 12.805 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x16x16,rhs=1`): `pytorch-cpu` is 12.9x faster than the slowest successful cell (`julia-base`, 1.650 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x8x8,rhs=1`): `pytorch-cpu` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.595 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `julia-base` is 11.1x faster than the slowest successful cell (`jax-cpu`, 31.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `pytorch-cpu` is 15.7x faster than the slowest successful cell (`jax-cpu`, 31.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 31.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-trace` is 10.5x faster than the slowest successful cell (`jax-cpu`, 31.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 14.6x faster than the slowest successful cell (`julia-base`, 2.924 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.3x faster than the slowest successful cell (`julia-base`, 2.924 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 50.1x faster than the slowest successful cell (`jax-cpu`, 5.156 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 52.7x faster than the slowest successful cell (`jax-cpu`, 5.156 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/layer_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.905 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 14.4x faster than the slowest successful cell (`jax-cpu`, 0.527 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 14.6x faster than the slowest successful cell (`jax-cpu`, 0.527 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`pytorch-cpu`, 1.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 1.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`jax-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-eager` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.146 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 10.0x faster than the slowest successful cell (`jax-cpu`, 0.144 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`jax-cpu`, 0.702 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.702 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 10.6x faster than the slowest successful cell (`tenferro-trace`, 3.505 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 50591.5x faster than the slowest successful cell (`julia-base`, 63.239 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 49846.4x faster than the slowest successful cell (`julia-base`, 64.302 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 60799.4x faster than the slowest successful cell (`julia-base`, 77.215 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 63480.4x faster than the slowest successful cell (`julia-base`, 79.922 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 132730.4x faster than the slowest successful cell (`julia-base`, 156.622 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-direct` is 17.2x faster than the slowest successful cell (`julia-base`, 158.759 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-trace` is 136861.5x faster than the slowest successful cell (`julia-base`, 158.759 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 160.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=8, shape=`33554432 -> 8192x4096`): `julia-base` is 187.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 145.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=8, shape=`4194304 -> 2096128`): `julia-base` is 162.7x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 180.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=8, shape=`4096x4096`): `julia-base` is 188.5x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13415.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 33.5x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13523.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.021 ms, so the cell is 16.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 214748.4 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 536.9x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 208089.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 260.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 211366.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 528.4x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 213213.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 266.5x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 113743.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 284.4x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 115704.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 144.6x faster than the bound.
