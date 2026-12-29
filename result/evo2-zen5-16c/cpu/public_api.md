# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/public_api/20261229_053308/run.yaml`
- Timestamp: `2026-12-28T20:33:08.456472+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 4 8`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/evo2-zen5-16c/cpu/public_api/20261229_053308`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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

- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261229_053308/cpu_public_api_t4_20261229_053308.csv`
- CSV: `data/results/evo2-zen5-16c/cpu/public_api/20261229_053308/cpu_public_api_t8_20261229_053308.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 0.821 ± 0.003 | - | 0.796 ± 0.001 | - | 1.440 ± 0.014 | 1.159 ± 0.069 | 1.278 ± 0.092 | - |
| cpu/complex | `cholesky` | - | c64 | 8 | `448x448` | 0.702 ± 0.030 | - | 0.679 ± 0.002 | - | 0.778 ± 0.006 | 1.339 ± 0.007 | 0.954 ± 0.040 | - |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 18.006 ± 0.280 | - | 17.765 ± 0.351 | - | 17.138 ± 0.704 | 17.545 ± 0.426 | 66.564 ± 0.693 | 33.327 ± 5.566 |
| cpu/complex | `conj` | - | c64 | 8 | `16777216` | 11.565 ± 0.289 | - | 11.470 ± 0.149 | - | 11.729 ± 0.135 | 17.391 ± 0.285 | 67.450 ± 0.665 | 24.511 ± 2.337 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 17.174 ± 0.232 | - | 17.008 ± 0.164 | - | 17.360 ± 0.240 | 15.248 ± 0.250 | 74.847 ± 0.853 | 29.484 ± 2.863 |
| cpu/complex | `div` | - | c64 | 8 | `8388608` | 9.683 ± 0.123 | - | 9.689 ± 0.213 | - | 9.623 ± 0.109 | 15.527 ± 0.260 | 74.944 ± 0.611 | 18.214 ± 1.596 |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 6.234 ± 0.021 | - | 6.248 ± 0.012 | - | 17.744 ± 0.044 | 16.430 ± 0.151 | 7.936 ± 0.422 | - |
| cpu/complex | `dot_general` | - | c64 | 8 | `640x640` | 3.193 ± 0.017 | - | 3.201 ± 0.014 | - | 6.690 ± 0.017 | 8.375 ± 0.226 | 4.247 ± 0.332 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 6.238 ± 0.019 | - | unsupported | - | 17.843 ± 0.027 | 16.606 ± 0.189 | 7.975 ± 0.405 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 8 | `640x640` | 3.202 ± 0.018 | - | unsupported | - | 6.809 ± 0.027 | 8.607 ± 0.413 | 4.316 ± 0.423 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 5.432 ± 0.022 | - | 5.451 ± 0.008 | - | 8.946 ± 0.004 | 10.844 ± 0.036 | 10.991 ± 0.029 | - |
| cpu/complex | `eig` | - | c64 | 8 | `112x112` | 5.432 ± 0.021 | - | 5.461 ± 0.010 | - | 8.632 ± 0.028 | 10.919 ± 0.024 | 11.013 ± 0.055 | - |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 17.722 ± 0.012 | - | 17.682 ± 0.029 | - | 22.145 ± 0.129 | 18.333 ± 0.149 | 55.566 ± 2.682 | 18.428 ± 2.178 |
| cpu/complex | `exp` | - | c64 | 8 | `4194304` | 8.901 ± 0.023 | - | 8.853 ± 0.008 | - | 11.507 ± 0.139 | 18.279 ± 0.233 | 55.957 ± 4.085 | 11.590 ± 1.547 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 23.398 ± 0.020 | - | 22.624 ± 0.019 | - | 29.184 ± 0.126 | 33.845 ± 0.152 | 100.928 ± 0.279 | 31.467 ± 1.918 |
| cpu/complex | `log` | - | c64 | 8 | `4194304` | 11.342 ± 0.023 | - | 11.362 ± 0.014 | - | 15.431 ± 0.347 | 17.222 ± 0.374 | 99.238 ± 1.152 | 17.229 ± 1.709 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 11.025 ± 0.157 | - | 10.846 ± 0.160 | - | 11.322 ± 0.242 | 10.920 ± 0.590 | 35.471 ± 0.116 | 20.690 ± 2.792 |
| cpu/complex | `mul` | - | c64 | 8 | `8388608` | 8.327 ± 0.163 | - | 8.262 ± 0.137 | - | 8.179 ± 0.061 | 11.345 ± 0.175 | 35.133 ± 0.224 | 15.561 ± 14.613 |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.535 ± 0.025 | - | 3.987 ± 0.007 | - | 4.315 ± 0.020 | 1.757 ± 0.206 | 4.249 ± 0.013 | - |
| cpu/complex | `norm_fro` | - | c64 | 8 | `2048x1536` | 0.467 ± 0.023 | - | 2.076 ± 0.012 | - | 2.164 ± 0.011 | 1.885 ± 0.265 | 4.254 ± 0.022 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 1.427 ± 0.009 | - | 1.419 ± 0.008 | - | 3.726 ± 0.012 | 4.235 ± 0.042 | 4.735 ± 0.129 | - |
| cpu/complex | `qr` | - | c64 | 8 | `256x256` | 1.238 ± 0.006 | - | 1.235 ± 0.006 | - | 3.073 ± 0.031 | 4.376 ± 0.026 | 4.340 ± 0.081 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 1.194 ± 0.005 | - | 1.111 ± 0.006 | - | 1.827 ± 0.008 | 1.700 ± 0.064 | 1.541 ± 0.023 | - |
| cpu/complex | `solve` | - | c64 | 8 | `384x384,rhs=8` | 0.991 ± 0.012 | - | 0.903 ± 0.004 | - | 1.338 ± 0.019 | 1.591 ± 0.062 | 1.195 ± 0.020 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 3.610 ± 0.010 | - | 3.625 ± 0.020 | - | 3.253 ± 0.011 | 5.051 ± 0.050 | 3.189 ± 0.240 | - |
| cpu/complex | `svd` | - | c64 | 8 | `160x160` | 3.586 ± 0.011 | - | 3.610 ± 0.015 | - | 2.630 ± 0.024 | 3.317 ± 0.015 | 3.317 ± 0.032 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 6.229 ± 0.019 | - | 6.235 ± 0.017 | - | 17.745 ± 0.027 | 16.363 ± 0.158 | 7.532 ± 0.052 | - |
| cpu/complex | `tensordot` | - | c64 | 8 | `640x640` | 3.204 ± 0.029 | - | 3.212 ± 0.018 | - | 6.713 ± 0.015 | 8.281 ± 0.058 | 3.917 ± 0.023 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 6.162 ± 0.007 | - | unsupported | - | 17.359 ± 0.022 | 12.882 ± 0.029 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 8 | `1024x1024` | 3.173 ± 0.009 | - | unsupported | - | 8.934 ± 0.014 | 6.942 ± 0.212 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 17.659 ± 0.670 | - | 17.250 ± 0.445 | - | 16.407 ± 0.121 | 18.372 ± 0.129 | 71.521 ± 1.649 | 40.142 ± 1.772 |
| cpu/elementwise_reduction | `abs` | - | f64 | 8 | `33554432` | 11.318 ± 0.056 | - | 11.318 ± 0.045 | - | 11.633 ± 0.335 | 19.180 ± 0.183 | 70.693 ± 2.219 | 26.085 ± 0.522 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 20.372 ± 0.084 | - | 20.218 ± 0.101 | - | 20.994 ± 0.175 | 22.501 ± 0.367 | 70.281 ± 0.681 | 49.400 ± 2.789 |
| cpu/elementwise_reduction | `add` | - | f64 | 8 | `33554432` | 15.929 ± 0.073 | - | 15.924 ± 0.121 | - | 16.228 ± 0.140 | 22.934 ± 0.695 | 70.251 ± 0.525 | 32.422 ± 1.456 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 3.903 ± 0.023 | - | 3.290 ± 0.034 | - | 13.581 ± 0.244 | 9.608 ± 0.092 | 55.674 ± 0.279 | 15.428 ± 5.680 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 8 | `4194304` | 3.332 ± 0.091 | - | 1.834 ± 0.047 | - | 8.709 ± 0.256 | 10.195 ± 0.306 | 55.651 ± 4.839 | 8.042 ± 0.294 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 4.364 ± 0.055 | - | 4.422 ± 0.180 | - | 6.473 ± 0.079 | 7.237 ± 0.285 | 18.012 ± 6.171 | 10.312 ± 6.470 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 8 | `8388608` | 4.343 ± 0.273 | - | 4.516 ± 0.275 | - | 5.261 ± 0.162 | 7.390 ± 0.435 | 22.258 ± 5.217 | 12.186 ± 5.608 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 9.399 ± 0.126 | - | 9.344 ± 0.098 | - | 11.602 ± 0.159 | 11.704 ± 0.119 | 15.419 ± 0.056 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 8 | `33554432` | 9.528 ± 0.019 | - | 9.504 ± 0.089 | - | 10.149 ± 0.065 | 11.796 ± 0.289 | 15.599 ± 0.064 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 3.030 ± 0.010 | - | 3.064 ± 0.016 | - | 10.635 ± 0.223 | 26.024 ± 0.276 | 53.219 ± 3.655 | 13.910 ± 10.256 |
| cpu/elementwise_reduction | `cos` | - | f64 | 8 | `8388608` | 1.820 ± 0.039 | - | 1.894 ± 0.263 | - | 6.474 ± 0.145 | 26.141 ± 0.284 | 49.196 ± 4.324 | 8.093 ± 8.329 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 20.975 ± 0.890 | - | 20.562 ± 0.477 | - | 20.463 ± 0.360 | 22.182 ± 0.538 | 77.207 ± 0.421 | 46.901 ± 2.024 |
| cpu/elementwise_reduction | `div` | - | f64 | 8 | `33554432` | 15.872 ± 0.102 | - | 15.867 ± 0.054 | - | 16.070 ± 0.124 | 22.559 ± 0.078 | 78.740 ± 1.509 | 30.592 ± 0.333 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 1.875 ± 0.075 | - | 1.842 ± 0.231 | - | 7.634 ± 0.277 | 5.760 ± 0.249 | 43.204 ± 6.565 | 11.733 ± 9.327 |
| cpu/elementwise_reduction | `exp` | - | f64 | 8 | `8388608` | 1.816 ± 0.014 | - | 1.809 ± 0.007 | - | 4.866 ± 0.293 | 6.107 ± 0.350 | 40.255 ± 6.500 | 6.267 ± 8.067 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 2.275 ± 0.028 | - | 2.260 ± 0.017 | - | 3.789 ± 0.250 | 3.599 ± 0.069 | 25.014 ± 0.343 | 7.259 ± 5.278 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 8 | `4194304` | 1.159 ± 0.010 | - | 1.158 ± 0.009 | - | 2.040 ± 0.082 | 3.680 ± 0.350 | 25.034 ± 4.606 | 4.046 ± 3.161 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 2.988 ± 0.006 | - | 3.040 ± 0.018 | - | 9.026 ± 0.350 | 11.236 ± 0.172 | 53.289 ± 7.891 | 15.047 ± 7.524 |
| cpu/elementwise_reduction | `log` | - | f64 | 8 | `8388608` | 1.812 ± 0.456 | - | 1.906 ± 0.258 | - | 5.339 ± 0.140 | 12.514 ± 0.216 | 52.294 ± 6.301 | 7.523 ± 7.208 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 1.582 ± 0.004 | - | 1.583 ± 0.009 | - | 3.829 ± 0.184 | 6.173 ± 0.162 | 29.758 ± 0.458 | 8.442 ± 4.545 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 8 | `4194304` | 0.866 ± 0.046 | - | 0.838 ± 0.079 | - | 2.077 ± 0.252 | 6.282 ± 0.234 | 29.986 ± 4.615 | 4.645 ± 4.021 |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 4 | `1024x64` | 0.097 ± 0.001 (superseded) | 0.111 ± 0.001 (superseded) | unsupported | - | unsupported | 0.103 ± 0.005 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_axis1` | - | f64 | 8 | `1024x64` | 0.093 ± 0.001 (superseded) | 0.110 ± 0.001 (superseded) | unsupported | - | unsupported | 0.148 ± 0.003 (superseded) | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.040 ± 0.000 | 0.041 ± 0.000 | unsupported | - | unsupported | 0.147 ± 0.005 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 8 | `1024x64` | 0.037 ± 0.001 | 0.038 ± 0.001 | unsupported | - | unsupported | 0.223 ± 0.016 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.041 ± 0.001 | 0.039 ± 0.029 | unsupported | - | unsupported | 0.129 ± 0.012 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 8 | `1024x64` | 0.037 ± 0.001 | 0.038 ± 0.001 | unsupported | - | unsupported | 0.210 ± 0.022 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 21.187 ± 0.532 | - | 21.176 ± 0.391 | - | 20.866 ± 0.130 | 22.631 ± 0.776 | 81.456 ± 1.799 | 46.276 ± 2.286 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 8 | `33554432` | 15.965 ± 0.120 | - | 15.971 ± 0.097 | - | 16.073 ± 0.155 | 22.979 ± 0.293 | 79.135 ± 1.319 | 31.019 ± 0.821 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 21.289 ± 0.668 | - | 21.138 ± 0.339 | - | 20.822 ± 0.262 | 22.646 ± 0.256 | 82.423 ± 0.723 | 46.564 ± 1.743 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 8 | `33554432` | 16.002 ± 0.059 | - | 15.963 ± 0.038 | - | 16.068 ± 0.258 | 22.996 ± 0.176 | 80.420 ± 1.522 | 30.252 ± 0.551 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 20.391 ± 0.128 | - | 20.342 ± 0.066 | - | 21.055 ± 0.186 | 22.697 ± 0.705 | 79.296 ± 0.891 | 44.224 ± 1.580 |
| cpu/elementwise_reduction | `mul` | - | f64 | 8 | `33554432` | 15.945 ± 0.034 | - | 15.898 ± 0.164 | - | 16.209 ± 0.172 | 22.939 ± 0.459 | 76.419 ± 1.634 | 30.909 ± 0.994 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 17.291 ± 0.494 | - | 16.789 ± 0.733 | - | 16.674 ± 0.223 | 18.155 ± 0.695 | 70.239 ± 0.908 | 40.842 ± 1.878 |
| cpu/elementwise_reduction | `neg` | - | f64 | 8 | `33554432` | 11.289 ± 0.090 | - | 11.312 ± 0.093 | - | 11.597 ± 0.191 | 19.258 ± 0.338 | 68.585 ± 1.225 | 26.198 ± 0.580 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 12.378 ± 0.015 | - | 12.347 ± 0.015 | - | 7.233 ± 0.089 | 14.451 ± 0.163 | 125.827 ± 0.343 | 22.399 ± 6.513 |
| cpu/elementwise_reduction | `pow` | - | f64 | 8 | `4194304` | 6.196 ± 0.011 | - | 6.203 ± 0.022 | - | 4.114 ± 0.130 | 14.985 ± 0.171 | 124.749 ± 4.972 | 11.566 ± 6.050 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 5.225 ± 0.050 | - | 5.174 ± 0.043 | - | 4.255 ± 0.019 | 16.971 ± 0.038 | 11.598 ± 0.179 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 8 | `8192x4096` | 4.755 ± 0.012 | - | 4.765 ± 0.009 | - | 4.154 ± 0.021 | 17.005 ± 0.054 | 11.490 ± 0.156 | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 4 | `2048x2048` | 0.504 ± 0.014 (superseded) | - | 0.507 ± 0.027 (superseded) | - | 8.231 ± 0.059 (superseded) | 0.462 ± 0.021 (superseded) | 1.124 ± 0.131 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis0` | - | f64 | 8 | `2048x2048` | 0.253 ± 0.003 (superseded) | - | 0.259 ± 0.012 (superseded) | - | 5.639 ± 0.029 (superseded) | 0.452 ± 0.063 (superseded) | 1.214 ± 0.067 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 4 | `2048x2048` | 0.460 ± 0.009 (superseded) | - | 0.471 ± 0.007 (superseded) | - | 0.787 ± 0.012 (superseded) | 1.171 ± 0.040 (superseded) | 0.622 ± 0.036 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_axis1` | - | f64 | 8 | `2048x2048` | 0.332 ± 0.003 (superseded) | - | 0.273 ± 0.005 (superseded) | - | 0.397 ± 0.008 (superseded) | 1.180 ± 0.037 (superseded) | 0.594 ± 0.020 (superseded) | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.297 ± 0.006 | - | 0.294 ± 0.008 | - | 0.206 ± 0.017 | 1.196 ± 0.049 | 1.192 ± 0.191 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.151 ± 0.002 | - | 0.153 ± 0.003 | - | 0.109 ± 0.011 | 1.197 ± 0.041 | 1.138 ± 0.182 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.409 ± 0.005 | - | 0.427 ± 0.004 | - | 0.615 ± 0.022 | 0.473 ± 0.077 | 0.636 ± 0.031 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.254 ± 0.006 | - | 0.278 ± 0.008 | - | 0.414 ± 0.004 | 0.455 ± 0.044 | 0.625 ± 0.044 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 5.237 ± 0.048 | - | 5.163 ± 0.065 | - | 4.244 ± 0.005 | 16.990 ± 0.014 | 12.209 ± 0.074 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 8 | `8192x4096` | 4.760 ± 0.009 | - | 4.766 ± 0.005 | - | 4.133 ± 0.016 | 16.983 ± 0.016 | 12.707 ± 0.048 | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 4 | `2048x2048` | 0.483 ± 0.024 (superseded) | - | 0.522 ± 0.066 (superseded) | - | 8.177 ± 0.144 (superseded) | 0.485 ± 0.056 (superseded) | 1.109 ± 0.084 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis0` | - | f64 | 8 | `2048x2048` | 0.237 ± 0.004 (superseded) | - | 0.240 ± 0.006 (superseded) | - | 6.321 ± 0.025 (superseded) | 0.531 ± 0.030 (superseded) | 1.121 ± 0.127 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 4 | `4096x4096` | 2.525 ± 0.039 (superseded) | - | 2.583 ± 0.022 (superseded) | - | 2.915 ± 0.014 (superseded) | 4.541 ± 0.103 (superseded) | 4.537 ± 0.079 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_axis1` | - | f64 | 8 | `4096x4096` | 2.091 ± 0.011 (superseded) | - | 2.134 ± 0.026 (superseded) | - | 1.941 ± 0.016 (superseded) | 4.549 ± 0.093 (superseded) | 4.500 ± 0.042 (superseded) | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.297 ± 0.012 | - | 0.304 ± 0.014 | - | 0.193 ± 0.008 | 1.193 ± 0.022 | 1.195 ± 0.159 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.150 ± 0.005 | - | 0.152 ± 0.001 | - | 0.107 ± 0.007 | 1.184 ± 0.033 | 1.102 ± 0.129 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.408 ± 0.010 | - | 0.418 ± 0.008 | - | 0.616 ± 0.015 | 0.506 ± 0.051 | 0.634 ± 0.019 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.253 ± 0.007 | - | 0.250 ± 0.006 | - | 0.422 ± 0.003 | 0.464 ± 0.031 | 0.621 ± 0.038 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 4.945 ± 0.014 | - | 4.869 ± 0.016 | - | 4.133 ± 0.014 | 8.344 ± 0.054 | 6.781 ± 0.022 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 8 | `8192x4096` | 4.678 ± 0.007 | - | 4.690 ± 0.004 | - | 4.165 ± 0.009 | 8.336 ± 0.047 | 6.839 ± 0.030 | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 4 | `2048x2048` | 0.178 ± 0.008 (superseded) | - | 0.170 ± 0.005 (superseded) | - | 0.684 ± 0.025 (superseded) | 0.428 ± 0.045 (superseded) | 0.590 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis0` | - | f64 | 8 | `2048x2048` | 0.094 ± 0.005 (superseded) | - | 0.099 ± 0.004 (superseded) | - | 0.570 ± 0.005 (superseded) | 0.442 ± 0.074 (superseded) | 0.611 ± 0.045 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 4 | `2048x2048` | 0.413 ± 0.006 (superseded) | - | 0.415 ± 0.006 (superseded) | - | 0.168 ± 0.008 (superseded) | 0.368 ± 0.064 (superseded) | 0.569 ± 0.063 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_axis1` | - | f64 | 8 | `2048x2048` | 0.239 ± 0.004 (superseded) | - | 0.240 ± 0.004 (superseded) | - | 0.096 ± 0.009 (superseded) | 0.367 ± 0.050 (superseded) | 0.591 ± 0.030 (superseded) | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.179 ± 0.008 | - | 0.180 ± 0.007 | - | 0.180 ± 0.012 | 0.337 ± 0.027 | 0.612 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.099 ± 0.004 | - | 0.098 ± 0.004 | - | 0.091 ± 0.008 | 0.340 ± 0.025 | 0.582 ± 0.041 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.410 ± 0.006 | - | 0.419 ± 0.005 | - | 0.672 ± 0.021 | 0.478 ± 0.040 | 0.550 ± 0.070 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.243 ± 0.005 | - | 0.246 ± 0.007 | - | 0.536 ± 0.009 | 0.425 ± 0.117 | 0.594 ± 0.043 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 4.934 ± 0.012 | - | 4.951 ± 0.011 | - | 4.174 ± 0.034 | 6.132 ± 0.252 | 7.301 ± 0.189 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 8 | `8192x4096` | 4.673 ± 0.003 | - | 4.687 ± 0.005 | - | 4.281 ± 0.106 | 6.049 ± 0.219 | 7.200 ± 0.128 | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 4 | `2048x2048` | 0.181 ± 0.007 (superseded) | - | 0.174 ± 0.015 (superseded) | - | 0.647 ± 0.010 (superseded) | 0.454 ± 0.054 (superseded) | 0.656 ± 0.072 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis0` | - | f64 | 8 | `2048x2048` | 0.089 ± 0.005 (superseded) | - | 0.098 ± 0.004 (superseded) | - | 0.431 ± 0.006 (superseded) | 0.426 ± 0.059 (superseded) | 0.573 ± 0.028 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 4 | `2048x2048` | 0.410 ± 0.008 (superseded) | - | 0.413 ± 0.006 (superseded) | - | 0.181 ± 0.014 (superseded) | 0.329 ± 0.032 (superseded) | 0.577 ± 0.021 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_axis1` | - | f64 | 8 | `2048x2048` | 0.240 ± 0.003 (superseded) | - | 0.246 ± 0.004 (superseded) | - | 0.093 ± 0.003 (superseded) | 0.304 ± 0.045 (superseded) | 0.591 ± 0.048 (superseded) | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.173 ± 0.005 | - | 0.174 ± 0.006 | - | 0.166 ± 0.015 | 0.346 ± 0.024 | 0.647 ± 0.051 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.093 ± 0.003 | - | 0.096 ± 0.003 | - | 0.090 ± 0.003 | 0.316 ± 0.028 | 0.584 ± 0.018 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 4 | `2048x2048` | 0.172 ± 0.002 (superseded) | 0.166 ± 0.002 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_axis0` | - | f64 | 8 | `2048x2048` | 0.088 ± 0.001 (superseded) | 0.085 ± 0.004 (superseded) | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.169 ± 0.002 | 0.171 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 8 | `2048x2048` | 0.087 ± 0.002 | 0.086 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.385 ± 0.001 | 0.388 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.245 ± 0.002 | 0.240 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.400 ± 0.006 | - | 0.409 ± 0.006 | - | 0.639 ± 0.009 | 0.472 ± 0.063 | 0.604 ± 0.032 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 8 | `2048x2048` | 0.239 ± 0.005 | - | 0.247 ± 0.003 | - | 0.455 ± 0.003 | 0.411 ± 0.051 | 0.593 ± 0.025 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 9.071 ± 0.017 | - | 12.410 ± 0.187 | - | 11.098 ± 0.219 | 14.246 ± 0.510 | 61.786 ± 4.059 | 15.385 ± 9.309 |
| cpu/elementwise_reduction | `rem` | - | f64 | 8 | `8388608` | 4.466 ± 0.031 | - | 6.307 ± 0.086 | - | 6.352 ± 0.154 | 15.234 ± 0.285 | 52.199 ± 5.568 | 13.078 ± 7.585 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 17.353 ± 0.138 | - | 17.469 ± 0.118 | - | 21.689 ± 0.138 | 34.958 ± 0.604 | 185.362 ± 3.074 | 62.576 ± 2.504 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 8 | `33554432` | 11.176 ± 0.094 | - | 11.144 ± 0.083 | - | 12.494 ± 0.252 | 35.038 ± 0.304 | 182.944 ± 0.281 | 39.028 ± 2.084 |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 21.938 ± 0.462 | - | 21.785 ± 0.202 | - | 25.218 ± 0.402 | 23.537 ± 0.146 | 77.611 ± 0.408 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 8 | `33554432` | 17.539 ± 0.030 | - | 17.535 ± 0.070 | - | 17.334 ± 0.157 | 23.870 ± 1.006 | 77.224 ± 0.672 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 17.996 ± 0.335 | - | 17.737 ± 0.404 | - | 18.431 ± 0.126 | 19.446 ± 0.522 | 74.611 ± 1.595 | 40.236 ± 1.513 |
| cpu/elementwise_reduction | `sign` | - | f64 | 8 | `33554432` | 11.461 ± 0.053 | - | 11.477 ± 0.052 | - | 12.071 ± 0.316 | 19.709 ± 0.337 | 70.900 ± 0.825 | 26.528 ± 0.801 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 2.264 ± 0.008 | - | 2.322 ± 0.251 | - | 10.911 ± 0.235 | 25.905 ± 0.233 | 54.404 ± 4.799 | 18.576 ± 6.163 |
| cpu/elementwise_reduction | `sin` | - | f64 | 8 | `8388608` | 1.814 ± 0.009 | - | 1.895 ± 0.100 | - | 6.725 ± 0.306 | 25.952 ± 0.193 | 46.998 ± 4.036 | 11.617 ± 6.955 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 16.511 ± 0.114 | - | 16.498 ± 0.125 | - | 32.226 ± 0.171 | 18.922 ± 0.724 | 139.759 ± 2.444 | 51.658 ± 1.914 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 8 | `33554432` | 11.185 ± 0.095 | - | 11.145 ± 0.062 | - | 16.880 ± 0.221 | 19.257 ± 0.235 | 139.371 ± 0.972 | 33.120 ± 0.460 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 20.359 ± 0.080 | - | 20.303 ± 0.105 | - | 21.004 ± 0.193 | 22.427 ± 0.368 | 76.263 ± 1.092 | 47.216 ± 2.517 |
| cpu/elementwise_reduction | `sub` | - | f64 | 8 | `33554432` | 15.922 ± 0.058 | - | 15.878 ± 0.041 | - | 16.253 ± 0.148 | 23.211 ± 0.535 | 76.461 ± 1.563 | 30.885 ± 1.028 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 5.430 ± 0.010 | - | 5.445 ± 0.005 | - | 14.782 ± 0.219 | 5.595 ± 0.177 | 56.834 ± 6.075 | 16.343 ± 7.864 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 8 | `8388608` | 2.725 ± 0.020 | - | 2.740 ± 0.013 | - | 8.916 ± 0.193 | 5.575 ± 0.273 | 55.148 ± 5.797 | 8.235 ± 7.432 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 21.691 ± 0.293 | 21.686 ± 0.316 | unsupported | - | 25.213 ± 0.519 | 23.983 ± 0.263 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 8 | `33554432` | 17.476 ± 0.070 | 17.458 ± 0.089 | unsupported | - | 17.283 ± 0.178 | 25.498 ± 1.573 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.154 ± 0.005 | - | 0.156 ± 0.008 | - | 0.150 ± 0.009 | 0.634 ± 0.138 | 3.400 ± 1.645 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 8 | `1048576+1048576` | 0.091 ± 0.005 | - | 0.102 ± 0.002 | - | 0.080 ± 0.003 | 0.658 ± 0.152 | 0.810 ± 1.815 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.162 ± 0.007 | - | 0.162 ± 0.007 | - | 0.144 ± 0.003 | 0.184 ± 0.055 | 0.906 ± 0.191 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 8 | `4194304 -> 2097152` | 0.094 ± 0.003 | - | 0.094 ± 0.008 | - | 0.077 ± 0.003 | 0.177 ± 0.081 | 0.939 ± 0.199 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.280 ± 0.025 | - | unsupported | - | 0.281 ± 0.041 | 0.665 ± 0.062 | 3.950 ± 1.406 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 8 | `2097152` | 0.208 ± 0.044 | - | unsupported | - | 0.182 ± 0.016 | 0.623 ± 0.092 | 4.017 ± 1.385 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.126 ± 0.003 | - | 0.129 ± 0.004 | - | 0.143 ± 0.003 | 0.090 ± 0.051 | 0.630 ± 0.108 | - |
| cpu/indexing_layout | `gather` | - | f64 | 8 | `262144` | 0.067 ± 0.001 | - | 0.070 ± 0.002 | - | 0.072 ± 0.003 | 0.122 ± 0.043 | 0.638 ± 0.456 | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.156 ± 0.006 | - | 0.163 ± 0.011 | - | 0.234 ± 0.015 | 0.233 ± 0.027 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 8 | `2097152` | 0.084 ± 0.005 | - | 0.090 ± 0.004 | - | 0.124 ± 0.011 | 0.247 ± 0.033 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.151 ± 0.004 | - | 0.151 ± 0.006 | - | 0.152 ± 0.003 | 0.176 ± 0.052 | 2.860 ± 3.640 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 8 | `2097152` | 0.094 ± 0.003 | - | 0.109 ± 0.035 | - | 0.076 ± 0.008 | 0.187 ± 0.050 | 2.825 ± 3.539 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.659 ± 0.003 | - | 0.665 ± 0.004 | - | 0.250 ± 0.002 | 0.276 ± 0.046 | 0.289 ± 0.482 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 8 | `262144` | 0.670 ± 0.005 | - | 0.675 ± 0.003 | - | 0.266 ± 0.003 | 0.325 ± 0.081 | 0.319 ± 0.064 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.502 ± 0.015 | - | 0.001 ± 0.000 | - | 0.412 ± 0.032 | 0.726 ± 0.263 | 5.151 ± 2.499 | - |
| cpu/indexing_layout | `slice` | - | f64 | 8 | `4194304 -> 2096128` | 0.369 ± 0.031 | - | 0.001 ± 0.000 | - | 0.335 ± 0.030 | 0.685 ± 0.216 | 5.372 ± 2.338 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.088 ± 0.000 | - | 0.089 ± 0.000 | - | 0.036 ± 0.000 | 0.083 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.141 ± 0.000 | - | 0.142 ± 0.000 | - | 0.055 ± 0.000 | 0.117 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.077 ± 0.000 | - | 0.075 ± 0.000 | - | 0.174 ± 0.001 | 0.283 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | - | 0.108 ± 0.002 | 0.099 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.072 ± 0.000 | - | 0.074 ± 0.000 | - | 0.793 ± 0.001 | 0.283 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.027 ± 0.000 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x2x2` | 0.088 ± 0.000 | - | 0.088 ± 0.001 | - | 0.033 ± 0.000 | 0.091 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x4x4` | 0.141 ± 0.001 | - | 0.143 ± 0.001 | - | 0.050 ± 0.000 | 0.126 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1024x8x8` | 0.042 ± 0.000 | - | 0.042 ± 0.000 | - | 0.163 ± 0.001 | 0.310 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x128x128` | 0.036 ± 0.000 | - | 0.039 ± 0.000 | - | 0.098 ± 0.003 | 0.129 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x32x32` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `3x8x8` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.004 ± 0.000 | 0.006 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x128x128` | 0.040 ± 0.000 | - | 0.039 ± 0.000 | - | 0.733 ± 0.003 | 0.322 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.006 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x32x32` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.026 ± 0.000 | 0.034 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 8 | `8x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.127 ± 0.001 | - | 0.129 ± 0.001 | - | 0.579 ± 0.009 | 0.762 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.503 ± 0.002 | - | 0.506 ± 0.003 | - | 2.041 ± 0.005 | 1.609 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 1.542 ± 0.005 | - | 1.526 ± 0.006 | - | 6.162 ± 0.007 | 4.664 ± 1.548 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 0.974 ± 0.011 | - | 0.961 ± 0.014 | - | 1.281 ± 0.007 | 2.196 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.067 ± 0.000 | - | 0.069 ± 0.001 | - | 0.102 ± 0.000 | 0.118 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.042 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.043 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 1.959 ± 0.004 | - | 1.948 ± 0.008 | - | 9.959 ± 0.028 | 9.546 ± 0.306 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.143 ± 0.001 | - | 0.140 ± 0.001 | - | 0.787 ± 0.002 | 0.349 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.049 ± 0.000 | - | 0.050 ± 0.000 | - | 0.053 ± 0.000 | 0.086 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x2x2` | 0.066 ± 0.000 | - | 0.069 ± 0.001 | - | 0.581 ± 0.003 | 0.775 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x4x4` | 0.255 ± 0.001 | - | 0.257 ± 0.001 | - | 2.039 ± 0.003 | 2.912 ± 0.310 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1024x8x8` | 0.765 ± 0.004 | - | 0.769 ± 0.002 | - | 6.169 ± 0.005 | 9.171 ± 1.556 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x128x128` | 0.967 ± 0.005 | - | 0.969 ± 0.022 | - | 1.061 ± 0.012 | 2.128 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x32x32` | 0.066 ± 0.002 | - | 0.070 ± 0.000 | - | 0.104 ± 0.001 | 0.154 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `3x8x8` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.023 ± 0.000 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x4x4` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `4x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.029 ± 0.000 | 0.043 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x128x128` | 0.997 ± 0.010 | - | 0.996 ± 0.005 | - | 8.148 ± 0.013 | 6.967 ± 0.694 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x32x32` | 0.073 ± 0.001 | - | 0.075 ± 0.000 | - | 0.798 ± 0.002 | 0.579 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.021 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 8 | `8x8x8` | 0.048 ± 0.000 | - | 0.051 ± 0.000 | - | 0.053 ± 0.000 | 0.090 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.415 ± 0.005 | - | 0.418 ± 0.002 | - | 0.334 ± 0.003 | 0.305 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 0.453 ± 0.002 | - | 0.455 ± 0.006 | - | 1.721 ± 0.004 | 1.152 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 1.342 ± 0.002 | - | 1.347 ± 0.007 | - | 5.235 ± 0.003 | 2.626 ± 1.290 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 0.613 ± 0.019 | - | 0.617 ± 0.010 | - | 0.733 ± 0.009 | 1.222 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.061 ± 0.002 | - | 0.063 ± 0.001 | - | 0.073 ± 0.001 | 0.089 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 1.230 ± 0.003 | - | 1.225 ± 0.006 | - | 5.605 ± 0.009 | 4.864 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.124 ± 0.003 | - | 0.125 ± 0.002 | - | 0.550 ± 0.004 | 0.238 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | 0.045 ± 0.000 | - | 0.045 ± 0.000 | 0.057 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x2x2` | 0.418 ± 0.003 | - | 0.421 ± 0.002 | - | 0.332 ± 0.003 | 0.314 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x4x4` | 0.232 ± 0.000 | - | 0.234 ± 0.002 | - | 1.721 ± 0.002 | 1.159 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1024x8x8` | 0.688 ± 0.002 | - | 0.682 ± 0.002 | - | 5.237 ± 0.006 | 4.359 ± 0.192 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x128x128` | 0.602 ± 0.011 | - | 0.610 ± 0.015 | - | 0.690 ± 0.011 | 1.369 ± 0.240 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x32x32` | 0.061 ± 0.001 | - | 0.063 ± 0.001 | - | 0.074 ± 0.001 | 0.120 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.020 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | 0.024 ± 0.000 | - | 0.025 ± 0.000 | 0.032 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x128x128` | 0.642 ± 0.004 | - | 0.647 ± 0.006 | - | 5.257 ± 0.015 | 4.029 ± 0.197 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.008 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x32x32` | 0.066 ± 0.002 | - | 0.068 ± 0.001 | - | 0.558 ± 0.003 | 0.328 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.018 ± 0.000 | 0.022 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 8 | `8x8x8` | 0.043 ± 0.000 | - | 0.045 ± 0.000 | - | 0.045 ± 0.000 | 0.057 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.334 ± 0.002 | - | 0.338 ± 0.003 | - | 0.177 ± 0.001 | 0.296 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 0.332 ± 0.002 | - | 0.334 ± 0.008 | - | 0.882 ± 0.002 | 1.146 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 0.908 ± 0.001 | - | 0.914 ± 0.007 | - | 2.756 ± 0.003 | 3.078 ± 0.321 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.511 ± 0.005 | - | 0.515 ± 0.003 | - | 0.494 ± 0.003 | 1.184 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.039 ± 0.000 | - | 0.040 ± 0.000 | - | 0.034 ± 0.000 | 0.088 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.023 ± 0.004 | - | 1.077 ± 0.007 | - | 3.796 ± 0.007 | 4.751 ± 0.094 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.079 ± 0.000 | - | 0.080 ± 0.000 | - | 0.228 ± 0.002 | 0.231 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.027 ± 0.000 | 0.066 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x2x2` | 0.345 ± 0.009 | - | 0.345 ± 0.003 | - | 0.176 ± 0.001 | 0.306 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x4x4` | 0.172 ± 0.001 | - | 0.174 ± 0.001 | - | 0.885 ± 0.002 | 1.218 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1024x8x8` | 0.459 ± 0.002 | - | 0.463 ± 0.002 | - | 2.771 ± 0.006 | 2.399 ± 0.129 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x128x128` | 0.507 ± 0.004 | - | 0.510 ± 0.004 | - | 0.501 ± 0.005 | 1.282 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x32x32` | 0.038 ± 0.001 | - | 0.040 ± 0.000 | - | 0.035 ± 0.000 | 0.087 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.007 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.014 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.017 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x128x128` | 0.527 ± 0.003 | - | 0.525 ± 0.004 | - | 3.861 ± 0.015 | 3.474 ± 0.572 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x32x32` | 0.043 ± 0.000 | - | 0.044 ± 0.000 | - | 0.228 ± 0.002 | 0.260 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.012 ± 0.000 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 8 | `8x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.027 ± 0.000 | 0.067 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.121 ± 0.003 | - | 0.121 ± 0.000 | - | 0.074 ± 0.001 | 0.094 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.211 ± 0.001 | - | 0.212 ± 0.004 | - | 0.109 ± 0.001 | 0.169 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.162 ± 0.001 | - | 0.163 ± 0.001 | - | 0.176 ± 0.001 | 0.379 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.109 ± 0.001 | - | 0.109 ± 0.001 | - | 0.138 ± 0.001 | 0.152 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.000 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.214 ± 0.002 | - | 0.217 ± 0.004 | - | 0.299 ± 0.002 | 0.536 ± 0.043 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.019 ± 0.000 | - | 0.021 ± 0.000 | - | 0.032 ± 0.000 | 0.078 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x2x2` | 0.117 ± 0.001 | - | 0.120 ± 0.001 | - | 0.064 ± 0.001 | 0.112 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x4x4` | 0.209 ± 0.001 | - | 0.211 ± 0.001 | - | 0.098 ± 0.000 | 0.193 ± 0.066 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1024x8x8` | 0.086 ± 0.000 | - | 0.090 ± 0.001 | - | 0.148 ± 0.001 | 0.700 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x128x128` | 0.111 ± 0.001 | - | 0.107 ± 0.001 | - | 0.136 ± 0.005 | 0.164 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x32x32` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.016 ± 0.000 | 0.018 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x64x24` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.038 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `3x8x8` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.014 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.000 | 0.015 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x128x128` | 0.114 ± 0.001 | - | 0.115 ± 0.002 | - | 0.209 ± 0.001 | 0.493 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x32x32` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.028 ± 0.000 | 0.102 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.029 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 8 | `8x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.000 | 0.032 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.240 ± 0.003 | - | 0.238 ± 0.003 | - | 0.138 ± 0.000 | 0.244 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.157 ± 0.001 | - | 0.154 ± 0.001 | - | 0.413 ± 0.002 | 0.677 ± 0.050 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.364 ± 0.002 | - | 0.369 ± 0.004 | - | 1.082 ± 0.004 | 0.734 ± 0.137 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.210 ± 0.003 | - | 0.211 ± 0.009 | - | 0.322 ± 0.003 | 0.563 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.018 ± 0.001 | - | 0.019 ± 0.001 | - | 0.021 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.026 ± 0.000 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.004 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 0.430 ± 0.008 | - | 0.433 ± 0.003 | - | 2.385 ± 0.017 | 2.705 ± 0.065 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.034 ± 0.001 | - | 0.035 ± 0.001 | - | 0.135 ± 0.000 | 0.137 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.007 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x2x2` | 0.237 ± 0.003 | - | 0.238 ± 0.001 | - | 0.135 ± 0.000 | 0.250 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x4x4` | 0.085 ± 0.001 | - | 0.087 ± 0.001 | - | 0.407 ± 0.002 | 0.661 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1024x8x8` | 0.188 ± 0.002 | - | 0.187 ± 0.003 | - | 1.070 ± 0.005 | 0.638 ± 0.102 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x128x128` | 0.204 ± 0.002 | - | 0.210 ± 0.003 | - | 0.284 ± 0.009 | 0.581 ± 0.424 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x32x32` | 0.017 ± 0.001 | - | 0.018 ± 0.001 | - | 0.024 ± 0.000 | 0.036 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x64x24` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.027 ± 0.000 | 0.033 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `3x8x8` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.005 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `4x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.009 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x128x128` | 0.225 ± 0.003 | - | 0.232 ± 0.002 | - | 2.111 ± 0.012 | 5.730 ± 0.314 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x32x32` | 0.021 ± 0.001 | - | 0.023 ± 0.001 | - | 0.136 ± 0.001 | 0.149 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.008 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 8 | `8x8x8` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.013 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.160 ± 0.005 | - | 0.126 ± 0.002 | - | 0.056 ± 0.000 | 0.246 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.065 ± 0.001 | - | 0.085 ± 0.001 | - | 0.077 ± 0.001 | 0.324 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.159 ± 0.001 | - | 0.175 ± 0.008 | - | 0.223 ± 0.001 | 0.653 ± 0.200 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.072 ± 0.001 | - | 0.068 ± 0.001 | - | 0.118 ± 0.001 | 0.114 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.144 ± 0.001 | - | 0.158 ± 0.002 | - | 0.267 ± 0.002 | 0.505 ± 0.138 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.016 ± 0.000 | - | 0.020 ± 0.000 | - | 0.033 ± 0.000 | 0.091 ± 0.042 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.161 ± 0.003 | - | 0.126 ± 0.000 | - | 0.053 ± 0.000 | 0.267 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.037 ± 0.000 | - | 0.049 ± 0.001 | - | 0.072 ± 0.000 | 0.363 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.086 ± 0.001 | - | 0.101 ± 0.005 | - | 0.198 ± 0.001 | 0.787 ± 0.259 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x128x128,rhs=1` | 0.069 ± 0.001 | - | 0.067 ± 0.002 | - | 0.117 ± 0.001 | 0.131 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x32x32,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.019 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.014 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.014 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x128x128,rhs=1` | 0.082 ± 0.002 | - | 0.106 ± 0.001 | - | 0.184 ± 0.001 | 0.477 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.000 | 0.010 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x32x32,rhs=1` | 0.012 ± 0.000 | - | 0.016 ± 0.000 | - | 0.028 ± 0.000 | 0.091 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 8 | `8x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.320 ± 0.002 | - | 0.322 ± 0.002 | - | 1.294 ± 0.005 | 1.758 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 0.882 ± 0.003 | - | 0.886 ± 0.005 | - | 4.618 ± 0.008 | 1.542 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 2.479 ± 0.004 | - | 2.478 ± 0.010 | - | 14.578 ± 0.010 | 7.003 ± 0.070 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 2.320 ± 0.036 | - | 2.370 ± 0.029 | - | 3.017 ± 0.011 | 3.339 ± 0.061 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.126 ± 0.005 | - | 0.128 ± 0.001 | - | 0.199 ± 0.003 | 0.200 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.099 ± 0.003 | - | 0.100 ± 0.001 | - | 0.173 ± 0.001 | 0.193 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.031 ± 0.000 | - | 0.033 ± 0.000 | - | 0.049 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.011 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.040 ± 0.000 | - | 0.042 ± 0.000 | - | 0.064 ± 0.000 | 0.066 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 4.659 ± 0.012 | - | 4.658 ± 0.013 | - | 23.820 ± 0.042 | 15.117 ± 0.210 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.251 ± 0.003 | - | 0.253 ± 0.003 | - | 1.533 ± 0.004 | 0.424 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.029 ± 0.000 | - | 0.032 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.078 ± 0.000 | - | 0.079 ± 0.000 | - | 0.119 ± 0.000 | 0.120 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x2x2` | 0.162 ± 0.001 | - | 0.165 ± 0.001 | - | 1.286 ± 0.004 | 1.896 ± 0.456 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x4x4` | 0.444 ± 0.002 | - | 0.445 ± 0.003 | - | 4.596 ± 0.008 | 1.558 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1024x8x8` | 1.251 ± 0.003 | - | 1.251 ± 0.006 | - | 14.534 ± 0.012 | 3.640 ± 1.936 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x128x128` | 2.315 ± 0.053 | - | 2.311 ± 0.018 | - | 2.691 ± 0.022 | 4.781 ± 0.118 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x32x32` | 0.124 ± 0.004 | - | 0.125 ± 0.001 | - | 0.201 ± 0.002 | 0.209 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x64x24` | 0.098 ± 0.004 | - | 0.099 ± 0.001 | - | 0.171 ± 0.002 | 0.187 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `1x8x8` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.020 ± 0.000 | 0.025 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x4x4` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.019 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `3x8x8` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.049 ± 0.000 | 0.051 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x2x2` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.024 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `4x8x8` | 0.039 ± 0.000 | - | 0.042 ± 0.000 | - | 0.064 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x128x128` | 2.368 ± 0.018 | - | 2.373 ± 0.011 | - | 21.103 ± 0.034 | 13.814 ± 2.255 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x2x2` | 0.012 ± 0.000 | - | 0.014 ± 0.000 | - | 0.016 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x32x32` | 0.131 ± 0.001 | - | 0.133 ± 0.001 | - | 1.544 ± 0.003 | 0.342 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x4x4` | 0.030 ± 0.000 | - | 0.032 ± 0.000 | - | 0.042 ± 0.000 | 0.047 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 8 | `8x8x8` | 0.077 ± 0.001 | - | 0.079 ± 0.000 | - | 0.119 ± 0.000 | 0.122 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.943 ± 0.003 | - | 0.944 ± 0.002 | - | 0.891 ± 0.006 | 1.084 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 0.683 ± 0.003 | - | 0.685 ± 0.004 | - | 3.878 ± 0.005 | 1.673 ± 0.057 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 1.983 ± 0.003 | - | 1.983 ± 0.007 | - | 12.720 ± 0.008 | 5.604 ± 2.709 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 1.360 ± 0.028 | - | 1.368 ± 0.043 | - | 1.818 ± 0.012 | 1.975 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.098 ± 0.002 | - | 0.099 ± 0.001 | - | 0.138 ± 0.001 | 0.136 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.072 ± 0.001 | - | 0.073 ± 0.000 | - | 0.106 ± 0.000 | 0.137 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.018 ± 0.000 | 0.021 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.001 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.024 ± 0.000 | - | 0.027 ± 0.000 | - | 0.040 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.032 ± 0.000 | - | 0.035 ± 0.000 | - | 0.052 ± 0.000 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 2.735 ± 0.013 | - | 2.729 ± 0.004 | - | 14.221 ± 0.025 | 8.614 ± 0.280 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.197 ± 0.003 | - | 0.197 ± 0.002 | - | 1.066 ± 0.003 | 0.345 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.023 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.063 ± 0.000 | - | 0.065 ± 0.000 | - | 0.100 ± 0.000 | 0.098 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x2x2` | 0.938 ± 0.016 | - | 0.942 ± 0.021 | - | 0.890 ± 0.003 | 1.060 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x4x4` | 0.346 ± 0.002 | - | 0.348 ± 0.003 | - | 3.872 ± 0.005 | 1.215 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1024x8x8` | 1.003 ± 0.003 | - | 1.000 ± 0.003 | - | 12.722 ± 0.006 | 2.916 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x128x128` | 1.362 ± 0.027 | - | 1.381 ± 0.055 | - | 1.745 ± 0.007 | 1.986 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x32x32` | 0.097 ± 0.003 | - | 0.100 ± 0.001 | - | 0.140 ± 0.002 | 0.153 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x64x24` | 0.072 ± 0.003 | - | 0.073 ± 0.001 | - | 0.107 ± 0.001 | 0.120 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `1x8x8` | 0.010 ± 0.000 | - | 0.012 ± 0.001 | - | 0.018 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `3x8x8` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.040 ± 0.000 | 0.042 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x4x4` | 0.013 ± 0.000 | - | 0.015 ± 0.000 | - | 0.021 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `4x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.052 ± 0.000 | 0.053 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x128x128` | 1.392 ± 0.007 | - | 1.405 ± 0.012 | - | 13.619 ± 0.018 | 9.376 ± 1.987 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x2x2` | 0.010 ± 0.000 | - | 0.012 ± 0.000 | - | 0.013 ± 0.000 | 0.019 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x32x32` | 0.103 ± 0.002 | - | 0.105 ± 0.001 | - | 1.078 ± 0.001 | 0.292 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x4x4` | 0.023 ± 0.000 | - | 0.026 ± 0.000 | - | 0.036 ± 0.000 | 0.039 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 8 | `8x8x8` | 0.063 ± 0.000 | - | 0.065 ± 0.000 | - | 0.100 ± 0.000 | 0.118 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.493 ± 0.006 | - | unsupported | - | 0.260 ± 0.005 | 0.566 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 0.473 ± 0.002 | - | unsupported | - | 1.705 ± 0.002 | 0.754 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.326 ± 0.003 | - | unsupported | - | 4.610 ± 0.003 | 2.967 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.055 ± 0.008 | - | unsupported | - | 0.960 ± 0.008 | 1.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.051 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.057 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.008 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.013 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.015 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 2.146 ± 0.003 | - | unsupported | - | 7.520 ± 0.014 | 2.996 ± 1.749 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.105 ± 0.001 | - | unsupported | - | 0.361 ± 0.002 | 0.168 ± 0.058 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.015 ± 0.000 | - | unsupported | - | 0.018 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.042 ± 0.000 | - | unsupported | - | 0.041 ± 0.000 | 0.050 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x2x2` | 0.495 ± 0.005 | - | unsupported | - | 0.264 ± 0.003 | 0.563 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x4x4` | 0.239 ± 0.001 | - | unsupported | - | 1.720 ± 0.002 | 0.806 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1024x8x8` | 0.665 ± 0.003 | - | unsupported | - | 4.591 ± 0.003 | 1.567 ± 0.688 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x128x128` | 1.046 ± 0.008 | - | unsupported | - | 0.960 ± 0.007 | 1.057 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x32x32` | 0.051 ± 0.001 | - | unsupported | - | 0.049 ± 0.000 | 0.058 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x64x24` | 0.037 ± 0.001 | - | unsupported | - | 0.041 ± 0.000 | 0.049 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.012 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.008 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.009 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.012 ± 0.000 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.023 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x128x128` | 1.076 ± 0.007 | - | unsupported | - | 7.482 ± 0.016 | 5.714 ± 1.170 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x2x2` | 0.005 ± 0.000 | - | unsupported | - | 0.008 ± 0.000 | 0.011 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x32x32` | 0.056 ± 0.001 | - | unsupported | - | 0.362 ± 0.002 | 0.133 ± 0.081 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | - | 0.019 ± 0.000 | 0.023 ± 0.000 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 8 | `8x8x8` | 0.042 ± 0.000 | - | unsupported | - | 0.041 ± 0.000 | 0.050 ± 0.001 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.339 ± 0.003 | - | unsupported | - | 0.248 ± 0.002 | 0.746 ± 0.044 | 1.416 ± 0.378 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.100 ± 0.000 | - | unsupported | - | 0.028 ± 0.002 | 0.102 ± 0.023 | 0.082 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.162 ± 0.003 | - | unsupported | - | 0.039 ± 0.001 | 0.156 ± 0.022 | 0.147 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.138 ± 0.001 | - | unsupported | - | 0.074 ± 0.001 | 0.676 ± 0.052 | 0.519 ± 0.021 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.202 ± 0.003 | - | unsupported | - | 0.128 ± 0.001 | 1.136 ± 0.089 | 1.376 ± 0.694 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.100 ± 0.001 | - | unsupported | - | 0.025 ± 0.001 | 0.098 ± 0.024 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.160 ± 0.002 | - | unsupported | - | 0.035 ± 0.001 | 0.162 ± 0.023 | 0.146 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.076 ± 0.008 | - | unsupported | - | 0.051 ± 0.001 | 0.343 ± 0.064 | 0.537 ± 0.029 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.173 ± 0.001 | - | unsupported | - | 0.333 ± 0.003 | 0.583 ± 0.036 | 0.317 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.046 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.158 ± 0.027 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.055 ± 0.000 | - | unsupported | - | 0.041 ± 0.000 | 0.212 ± 0.024 | 0.080 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.075 ± 0.000 | - | unsupported | - | 0.150 ± 0.001 | 0.322 ± 0.030 | 0.149 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.117 ± 0.001 | - | unsupported | - | 0.328 ± 0.003 | 0.864 ± 0.220 | 0.322 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.046 ± 0.000 | - | unsupported | - | 0.031 ± 0.000 | 0.180 ± 0.025 | 0.050 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.055 ± 0.000 | - | unsupported | - | 0.040 ± 0.000 | 0.227 ± 0.026 | 0.084 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.053 ± 0.000 | - | unsupported | - | 0.149 ± 0.000 | 0.331 ± 0.019 | 0.151 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.079 ± 0.000 | - | 0.081 ± 0.001 | - | 0.173 ± 0.001 | 0.529 ± 0.044 | 0.188 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.037 ± 0.000 | - | 0.039 ± 0.000 | - | 0.056 ± 0.001 | 0.074 ± 0.001 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.044 ± 0.000 | - | 0.046 ± 0.000 | - | 0.069 ± 0.001 | 0.095 ± 0.001 | 0.057 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.036 ± 0.000 | - | 0.039 ± 0.000 | - | 0.101 ± 0.001 | 0.173 ± 0.034 | 0.096 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x16x16,rhs=1` | 0.041 ± 0.000 | - | 0.044 ± 0.000 | - | 0.172 ± 0.002 | 0.423 ± 0.145 | 0.186 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x2x2,rhs=1` | 0.038 ± 0.000 | - | 0.039 ± 0.000 | - | 0.055 ± 0.001 | 0.077 ± 0.001 | 0.038 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x4x4,rhs=1` | 0.044 ± 0.000 | - | 0.046 ± 0.000 | - | 0.068 ± 0.001 | 0.096 ± 0.001 | 0.055 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 8 | `1024x8x8,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.000 | - | 0.101 ± 0.001 | 0.195 ± 0.029 | 0.095 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 7.020 ± 0.055 | - | 7.007 ± 0.050 | - | 18.406 ± 0.039 | 20.451 ± 0.921 | 21.856 ± 2.506 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 8 | `1536x1536` | 4.901 ± 0.017 | - | 4.820 ± 0.037 | - | 9.368 ± 0.034 | 18.909 ± 2.630 | 20.145 ± 2.160 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 6.217 ± 0.111 | - | 3.611 ± 0.012 | - | 5.952 ± 0.012 | 6.288 ± 0.026 | 5.684 ± 0.485 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 8 | `1024x1024` | 5.034 ± 0.035 | - | 2.615 ± 0.017 | - | 3.509 ± 0.014 | 5.325 ± 0.331 | 3.423 ± 0.480 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 5.514 ± 0.013 | - | 5.570 ± 0.010 | - | 6.317 ± 0.014 | 6.442 ± 0.009 | 6.314 ± 0.024 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 8 | `160x160` | 5.511 ± 0.009 | - | 5.528 ± 0.010 | - | 6.299 ± 0.019 | 6.487 ± 0.838 | 6.319 ± 0.126 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 7.056 ± 0.010 | - | 7.030 ± 0.010 | - | 7.170 ± 0.005 | 8.168 ± 0.033 | 7.960 ± 0.020 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 8 | `192x192` | 7.076 ± 0.026 | - | 7.085 ± 0.015 | - | 7.109 ± 0.017 | 8.192 ± 0.025 | 7.990 ± 0.044 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 7.420 ± 0.034 | - | 7.516 ± 0.016 | - | 8.954 ± 0.015 | 22.164 ± 0.037 | 7.970 ± 0.044 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 8 | `512x512` | 7.177 ± 0.024 | - | 7.194 ± 0.017 | - | 7.550 ± 0.010 | 21.962 ± 0.114 | 7.941 ± 0.151 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.154 ± 0.001 | 0.158 ± 0.000 | unsupported | - | 0.281 ± 0.009 | 0.691 ± 0.549 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 1.637 ± 0.003 | 1.646 ± 0.003 | unsupported | - | 3.082 ± 0.017 | 4.622 ± 0.049 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `256x128` | 0.151 ± 0.001 | 0.155 ± 0.002 | unsupported | - | 0.269 ± 0.005 | 0.848 ± 0.719 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 8 | `768x384` | 1.414 ± 0.003 | 1.413 ± 0.002 | unsupported | - | 1.774 ± 0.241 | 7.473 ± 0.931 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 5.889 ± 0.023 | - | 5.893 ± 0.022 | - | 10.958 ± 0.011 | 8.925 ± 0.059 | 7.181 ± 0.056 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 8 | `768x768` | 3.926 ± 0.022 | - | 3.815 ± 0.034 | - | 5.888 ± 0.057 | 6.496 ± 0.280 | 4.461 ± 0.032 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 2.826 ± 0.024 | 2.811 ± 0.010 | - | 3.421 ± 0.009 | 31.313 ± 0.192 | 3.368 ± 0.076 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 8 | `768x384,rhs=16` | - | 2.337 ± 0.004 | 2.355 ± 0.007 | - | 2.005 ± 0.017 | 31.058 ± 1.132 | 3.099 ± 0.077 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 6.104 ± 0.021 | - | 6.281 ± 0.122 | - | 9.776 ± 0.039 | 12.056 ± 0.838 | 14.681 ± 4.200 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 8 | `1024x1024` | 5.095 ± 0.031 | - | 5.052 ± 0.108 | - | 6.947 ± 0.076 | 10.382 ± 0.499 | 6.322 ± 1.024 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.177 ± 0.013 | - | 0.171 ± 0.023 | - | 0.856 ± 0.015 | 1.823 ± 0.334 | 2.993 ± 0.003 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 8 | `2048x2048` | 0.095 ± 0.002 | - | 0.101 ± 0.009 | - | 0.851 ± 0.020 | 4.692 ± 0.565 | 2.999 ± 0.097 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 9.033 ± 0.070 | - | 8.974 ± 0.067 | - | 11.709 ± 0.024 | 12.107 ± 0.180 | 12.441 ± 0.716 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 8 | `512x256` | 8.838 ± 0.074 | - | 8.866 ± 0.031 | - | 9.760 ± 0.031 | 12.298 ± 4.776 | 11.688 ± 0.270 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 9.014 ± 0.103 | - | 8.963 ± 0.018 | - | 11.457 ± 0.022 | 11.896 ± 0.296 | 12.452 ± 0.297 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 8 | `512x256` | 8.921 ± 0.075 | - | 8.878 ± 0.019 | - | 9.771 ± 0.024 | 12.222 ± 2.677 | 11.752 ± 0.421 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 0.474 ± 0.002 | 0.478 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 4.565 ± 0.107 | 4.516 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `256x128` | 0.477 ± 0.002 | 0.480 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 8 | `768x384` | 3.472 ± 0.087 | 3.456 ± 0.006 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 0.472 ± 0.001 | 0.474 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 4.510 ± 0.058 | 4.557 ± 0.051 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `256x128` | 0.473 ± 0.003 | 0.476 ± 0.001 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 8 | `768x384` | 3.454 ± 0.028 | 3.453 ± 0.007 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 6.197 ± 0.018 | - | 3.598 ± 0.010 | - | 5.954 ± 0.014 | 6.306 ± 0.027 | 5.760 ± 0.485 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 8 | `1024x1024` | 5.096 ± 0.023 | - | 2.610 ± 0.018 | - | 3.515 ± 0.010 | 5.348 ± 0.286 | 3.401 ± 0.489 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 12.264 ± 0.046 | 12.295 ± 0.041 | - | 22.485 ± 0.033 | 30.907 ± 0.177 | 31.943 ± 1.786 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 8 | `768x384` | - | 9.990 ± 0.041 | 9.981 ± 0.031 | - | 19.454 ± 0.039 | 30.755 ± 10.935 | 30.498 ± 1.834 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 6.227 ± 0.025 | - | 6.163 ± 0.147 | - | 10.500 ± 0.182 | 43.851 ± 2.103 | 8.976 ± 0.503 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 8 | `4096x4096,rhs=64` | 5.604 ± 0.019 | - | 5.521 ± 0.074 | - | 7.522 ± 0.132 | 43.332 ± 6.477 | 8.018 ± 0.285 | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.021 ± 0.000 | 0.022 ± 0.000 | 1 | 0.036 ± 0.001 | 0.052 ± 0.016 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.247 ± 0.003 | 0.250 ± 0.002 | 0.247 ± 0.004 | 1 | 0.493 ± 0.003 | 0.138 ± 0.010 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `1024x64` | 0.014 ± 0.000 | 0.014 ± 0.000 | 0.015 ± 0.000 | 1 | 0.025 ± 0.004 | 0.030 ± 0.006 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 8 | `4096x256` | 0.128 ± 0.003 | 0.130 ± 0.001 | 0.129 ± 0.003 | 1 | 0.264 ± 0.010 | 0.194 ± 0.118 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.011 ± 0.000 | 0.011 ± 0.000 | 0.012 ± 0.000 | 1 | 0.011 ± 0.000 | 0.050 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.117 ± 0.002 | 0.122 ± 0.002 | 0.120 ± 0.001 | 1 | 0.221 ± 0.013 | 0.503 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `1024x64` | 0.008 ± 0.000 | 0.008 ± 0.000 | 0.009 ± 0.000 | 1 | 0.030 ± 0.002 | 0.033 ± 0.014 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 8 | `4096x256` | 0.062 ± 0.002 | 0.064 ± 0.001 | 0.064 ± 0.001 | 1 | 0.138 ± 0.005 | 0.324 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.030 ± 0.000 | 0.030 ± 0.000 | 0.031 ± 0.000 | 1 | 0.039 ± 0.000 | 0.052 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 0.415 ± 0.001 | 0.421 ± 0.002 | 0.416 ± 0.003 | 1 | 0.562 ± 0.014 | 0.352 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.000 | 1 | 0.016 ± 0.000 | 0.061 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 8 | `4096x256` | 0.210 ± 0.001 | 0.214 ± 0.001 | 0.212 ± 0.002 | 1 | 0.302 ± 0.011 | 0.345 ± 0.016 | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `1024x64` | 0.050 ± 0.000 (superseded) | 0.063 ± 0.001 (superseded) | unsupported | - | 0.037 ± 0.001 (superseded) | 0.084 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 4 | `4096x256` | 0.213 ± 0.006 (superseded) | 0.230 ± 0.005 (superseded) | unsupported | - | 0.224 ± 0.004 (superseded) | 0.404 ± 0.016 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `1024x64` | 0.051 ± 0.001 (superseded) | 0.063 ± 0.000 (superseded) | unsupported | - | 0.023 ± 0.001 (superseded) | 0.083 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm` | - | f32 | 8 | `4096x256` | 0.199 ± 0.005 (superseded) | 0.212 ± 0.004 (superseded) | unsupported | - | 0.192 ± 0.010 (superseded) | 0.550 ± 0.141 (superseded) | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.019 ± 0.000 | 0.019 ± 0.000 | 0.019 ± 0.000 | 1 | 0.038 ± 0.002 | 0.083 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.102 ± 0.001 | 0.105 ± 0.001 | 0.105 ± 0.001 | 1 | 0.354 ± 0.012 | 0.394 ± 0.014 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.019 ± 0.000 | 0.018 ± 0.001 | 0.019 ± 0.000 | 1 | 0.015 ± 0.000 | 0.060 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.060 ± 0.003 | 0.061 ± 0.002 | 0.059 ± 0.003 | 1 | 0.120 ± 0.006 | 0.398 ± 0.025 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.021 ± 0.000 | 0.022 ± 0.000 | 0.017 ± 0.000 | 1 | 0.082 ± 0.003 | 0.062 ± 0.006 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.139 ± 0.001 | 0.124 ± 0.001 | 0.130 ± 0.001 | 1 | 1.022 ± 0.016 | 0.353 ± 0.020 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.022 ± 0.000 | 0.021 ± 0.000 | 0.021 ± 0.000 | 1 | 0.059 ± 0.001 | 0.042 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.111 ± 0.002 | 0.114 ± 0.002 | 0.107 ± 0.002 | 1 | 0.768 ± 0.009 | 0.362 ± 0.013 | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `1024x64` | 0.060 ± 0.002 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.021 ± 0.000 (superseded) | 0.151 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.005 (superseded) | 0.278 ± 0.001 (superseded) | unsupported | - | 0.139 ± 0.003 (superseded) | 0.675 ± 0.019 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `1024x64` | 0.060 ± 0.001 (superseded) | 0.069 ± 0.001 (superseded) | unsupported | - | 0.018 ± 0.001 (superseded) | 0.147 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax` | - | f32 | 8 | `4096x256` | 0.238 ± 0.008 (superseded) | 0.242 ± 0.010 (superseded) | unsupported | - | 0.155 ± 0.021 (superseded) | 0.855 ± 0.037 (superseded) | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.032 ± 0.000 | 0.031 ± 0.000 | 0.033 ± 0.000 | 1 | 0.023 ± 0.001 | 0.147 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.148 ± 0.001 | 0.152 ± 0.001 | 0.152 ± 0.001 | 1 | 0.265 ± 0.023 | 0.869 ± 0.043 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.047 ± 0.000 | 0.047 ± 0.000 | 0.048 ± 0.001 | 1 | 0.007 ± 0.000 | 0.150 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.106 ± 0.004 | 0.107 ± 0.004 | 0.110 ± 0.001 | 1 | 0.072 ± 0.002 | 0.702 ± 0.024 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.029 ± 0.001 | 0.027 ± 0.000 | 0.029 ± 0.000 | 1 | 0.042 ± 0.000 | 0.077 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.227 ± 0.003 | 0.227 ± 0.003 | 0.228 ± 0.003 | 1 | 0.353 ± 0.010 | 0.458 ± 0.038 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.031 ± 0.000 | 0.028 ± 0.000 | 0.031 ± 0.000 | 1 | 0.019 ± 0.000 | 0.084 ± 0.006 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.149 ± 0.003 | 0.149 ± 0.003 | 0.149 ± 0.001 | 1 | 0.102 ± 0.001 | 0.454 ± 0.024 | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.086 ± 0.001 (superseded) | unsupported | - | unsupported | 0.166 ± 0.004 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 4 | `4096x256` | 0.353 ± 0.005 (superseded) | 0.371 ± 0.012 (superseded) | unsupported | - | unsupported | 0.849 ± 0.033 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `1024x64` | 0.074 ± 0.001 (superseded) | 0.087 ± 0.001 (superseded) | unsupported | - | unsupported | 0.168 ± 0.062 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax` | - | f32 | 8 | `4096x256` | 0.329 ± 0.010 (superseded) | 0.340 ± 0.011 (superseded) | unsupported | - | unsupported | 0.888 ± 0.228 (superseded) | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.036 ± 0.001 | 0.037 ± 0.000 | 1 | unsupported | 0.166 ± 0.003 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.178 ± 0.001 | 0.181 ± 0.001 | 0.183 ± 0.001 | 1 | unsupported | 0.863 ± 0.027 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.048 ± 0.001 | 0.048 ± 0.000 | 0.049 ± 0.000 | 1 | unsupported | 0.171 ± 0.008 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.120 ± 0.004 | 0.120 ± 0.004 | 0.121 ± 0.003 | 1 | unsupported | 0.887 ± 0.046 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.001 | 0.024 ± 0.000 | 0.026 ± 0.000 | 1 | unsupported | 0.100 ± 0.005 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.208 ± 0.003 | 0.208 ± 0.002 | 0.208 ± 0.003 | 1 | unsupported | 0.604 ± 0.025 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.029 ± 0.001 | 0.029 ± 0.000 | 0.032 ± 0.000 | 1 | unsupported | 0.076 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.143 ± 0.002 | 0.145 ± 0.002 | 0.146 ± 0.002 | 1 | unsupported | 0.495 ± 0.053 | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.001 (superseded) | unsupported | - | 0.007 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 4 | `4096x256` | 0.033 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.019 ± 0.000 (superseded) | 0.076 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `1024x64` | 0.010 ± 0.000 (superseded) | 0.012 ± 0.000 (superseded) | unsupported | - | 0.006 ± 0.000 (superseded) | 0.022 ± 0.000 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean` | - | f32 | 8 | `4096x256` | 0.023 ± 0.001 (superseded) | 0.026 ± 0.000 (superseded) | unsupported | - | 0.012 ± 0.000 (superseded) | 0.078 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.010 ± 0.001 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.007 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.023 ± 0.003 | 0.027 ± 0.003 | 0.026 ± 0.002 | 3 | 0.019 ± 0.001 | 0.077 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.006 ± 0.000 | 0.022 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.019 ± 0.000 | 3 | 0.012 ± 0.000 | 0.084 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.007 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.034 ± 0.000 | 0.030 ± 0.000 | 0.035 ± 0.001 | 3 | 0.068 ± 0.000 | 0.055 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.010 ± 0.000 | 0.010 ± 0.000 | 0.011 ± 0.000 | 3 | 0.007 ± 0.000 | 0.016 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.024 ± 0.000 | 0.025 ± 0.001 | 0.025 ± 0.000 | 3 | 0.038 ± 0.001 | 0.055 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.072 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 4 | `4096x256` | 0.111 ± 0.003 (superseded) | 0.121 ± 0.003 (superseded) | unsupported | - | 0.105 ± 0.001 (superseded) | 0.384 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `1024x64` | 0.026 ± 0.001 (superseded) | 0.033 ± 0.000 (superseded) | unsupported | - | 0.040 ± 0.002 (superseded) | 0.075 ± 0.006 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm` | - | f32 | 8 | `4096x256` | 0.103 ± 0.003 (superseded) | 0.110 ± 0.002 (superseded) | unsupported | - | 0.146 ± 0.010 (superseded) | 0.494 ± 0.048 (superseded) | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.001 | 0.013 ± 0.000 | 1 | 0.040 ± 0.003 | 0.073 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.061 ± 0.001 | 0.062 ± 0.001 | 0.063 ± 0.002 | 1 | 0.239 ± 0.013 | 0.396 ± 0.016 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.000 | 1 | 0.025 ± 0.000 | 0.076 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.037 ± 0.001 | 0.038 ± 0.003 | 0.038 ± 0.002 | 1 | 0.059 ± 0.002 | 0.394 ± 0.021 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.018 ± 0.001 | 0.012 ± 0.001 | 0.013 ± 0.001 | 1 | 0.087 ± 0.007 | 0.059 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.095 ± 0.001 | 0.103 ± 0.002 | 0.097 ± 0.001 | 1 | 1.184 ± 0.012 | 0.378 ± 0.020 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.019 ± 0.001 | 0.017 ± 0.001 | 0.012 ± 0.001 | 1 | 0.066 ± 0.000 | 0.042 ± 0.003 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.080 ± 0.006 | 0.087 ± 0.012 | 0.077 ± 0.008 | 1 | 0.749 ± 0.011 | 0.369 ± 0.027 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.028 ± 0.002 | 0.066 ± 0.006 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.085 ± 0.000 | 0.087 ± 0.002 | 0.086 ± 0.001 | 1 | 0.212 ± 0.009 | 0.298 ± 0.010 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `1024x64` | 0.006 ± 0.000 | 0.007 ± 0.000 | 0.007 ± 0.000 | 1 | 0.028 ± 0.003 | 0.056 ± 0.008 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 8 | `4096x256` | 0.045 ± 0.002 | 0.047 ± 0.002 | 0.046 ± 0.002 | 1 | 0.128 ± 0.009 | 0.294 ± 0.022 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.009 ± 0.000 | 0.009 ± 0.000 | 0.010 ± 0.000 | 1 | 0.027 ± 0.001 | 0.066 ± 0.004 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.089 ± 0.002 | 0.091 ± 0.002 | 0.090 ± 0.001 | 1 | 0.215 ± 0.015 | 0.316 ± 0.020 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `1024x64` | 0.007 ± 0.000 | 0.007 ± 0.000 | 0.008 ± 0.000 | 1 | 0.028 ± 0.001 | 0.077 ± 0.031 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 8 | `4096x256` | 0.047 ± 0.001 | 0.048 ± 0.002 | 0.048 ± 0.003 | 1 | 0.130 ± 0.002 | 0.319 ± 0.017 | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.070 ± 0.001 (superseded) | unsupported | - | 0.025 ± 0.001 (superseded) | 0.145 ± 0.003 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 4 | `4096x256` | 0.256 ± 0.003 (superseded) | 0.276 ± 0.004 (superseded) | unsupported | - | 0.171 ± 0.003 (superseded) | 0.666 ± 0.025 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `1024x64` | 0.059 ± 0.000 (superseded) | 0.071 ± 0.000 (superseded) | unsupported | - | 0.017 ± 0.000 (superseded) | 0.144 ± 0.005 (superseded) | - | - |
| cpu/neural_public_api | `softmax` | - | f32 | 8 | `4096x256` | 0.239 ± 0.015 (superseded) | 0.247 ± 0.011 (superseded) | unsupported | - | 0.089 ± 0.002 (superseded) | 0.860 ± 0.027 (superseded) | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.029 ± 0.000 | 0.029 ± 0.000 | 0.030 ± 0.000 | 1 | 0.024 ± 0.000 | 0.143 ± 0.004 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.130 ± 0.001 | 0.135 ± 0.001 | 0.134 ± 0.001 | 1 | 0.169 ± 0.003 | 0.716 ± 0.040 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.046 ± 0.001 | 0.046 ± 0.001 | 0.047 ± 0.001 | 1 | 0.008 ± 0.000 | 0.120 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 0.098 ± 0.004 | 0.097 ± 0.004 | 0.098 ± 0.004 | 1 | 0.087 ± 0.002 | 0.679 ± 0.030 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.022 ± 0.000 | 0.020 ± 0.000 | 0.020 ± 0.000 | 1 | 0.056 ± 0.000 | 0.076 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.183 ± 0.005 | 0.187 ± 0.002 | 0.187 ± 0.004 | 1 | 0.789 ± 0.004 | 0.460 ± 0.036 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.020 ± 0.000 | 0.018 ± 0.000 | 0.018 ± 0.000 | 1 | 0.016 ± 0.000 | 0.083 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 0.120 ± 0.003 | 0.124 ± 0.003 | 0.123 ± 0.002 | 1 | 0.316 ± 0.002 | 0.427 ± 0.027 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.026 ± 0.000 | 0.027 ± 0.000 | 0.027 ± 0.000 | 1 | 0.065 ± 0.001 | 0.138 ± 0.011 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 0.367 ± 0.001 | 0.369 ± 0.002 | 0.366 ± 0.004 | 1 | 0.514 ± 0.013 | 0.910 ± 0.024 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `1024x64` | 0.015 ± 0.000 | 0.015 ± 0.000 | 0.016 ± 0.000 | 1 | 0.066 ± 0.002 | 0.124 ± 0.003 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 8 | `4096x256` | 0.186 ± 0.001 | 0.188 ± 0.001 | 0.186 ± 0.002 | 1 | 0.281 ± 0.013 | 0.914 ± 0.014 | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `1024x64` | 0.240 ± 0.003 (superseded) | 0.565 ± 0.010 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.041 ± 0.002 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 4 | `4096x256` | 3.178 ± 0.027 (superseded) | 8.718 ± 0.122 (superseded) | unsupported | - | 1.089 ± 0.017 (superseded) | 0.311 ± 0.021 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `1024x64` | 0.244 ± 0.003 (superseded) | 0.561 ± 0.003 (superseded) | unsupported | - | 0.116 ± 0.002 (superseded) | 0.055 ± 0.007 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis` | - | f32 | 8 | `4096x256` | 2.475 ± 0.017 (superseded) | 8.023 ± 0.031 (superseded) | unsupported | - | 0.637 ± 0.016 (superseded) | 0.320 ± 0.036 (superseded) | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.255 ± 0.003 | 0.275 ± 0.002 | 0.275 ± 0.002 | 43 | 0.119 ± 0.007 | 0.049 ± 0.011 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 3.310 ± 0.028 | 3.703 ± 0.326 | 3.626 ± 0.037 | 49 | 1.232 ± 0.022 | 0.322 ± 0.021 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `1024x64` | 0.254 ± 0.004 | 0.275 ± 0.003 | 0.271 ± 0.004 | 43 | 0.118 ± 0.003 | 0.045 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 8 | `4096x256` | 2.411 ± 0.008 | 2.577 ± 0.144 | 2.475 ± 0.027 | 49 | 0.616 ± 0.020 | 0.332 ± 0.022 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.250 ± 0.001 | 0.271 ± 0.000 | 0.274 ± 0.002 | 43 | 0.184 ± 0.001 | 0.049 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 3.324 ± 0.044 | 3.657 ± 0.282 | 3.626 ± 0.041 | 49 | 1.342 ± 0.008 | 0.559 ± 0.019 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `1024x64` | 0.250 ± 0.001 | 0.267 ± 0.002 | 0.265 ± 0.002 | 43 | 0.173 ± 0.001 | 0.037 ± 0.002 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 8 | `4096x256` | 2.510 ± 0.015 | 2.663 ± 0.151 | 2.619 ± 0.032 | 49 | 0.773 ± 0.013 | 0.466 ± 0.021 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 13.404 ± 0.031 | - | unsupported | - | 13.241 ± 0.027 | - | 21.866 ± 0.039 | 22.146 ± 0.055 |
| cpu/output_reuse | `add_into` | - | f64 | 8 | `33554432` | 13.467 ± 0.023 | - | unsupported | - | 13.168 ± 0.010 | - | 21.883 ± 0.024 | 15.290 ± 2.970 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 9.249 ± 0.006 | - | unsupported | - | 8.880 ± 0.025 | - | 14.240 ± 0.037 | 8.756 ± 0.085 |
| cpu/output_reuse | `conj_into` | - | c64 | 8 | `16777216` | 9.279 ± 0.004 | - | unsupported | - | 9.000 ± 0.041 | - | 14.254 ± 0.060 | 8.629 ± 0.031 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 8.970 ± 0.151 | - | unsupported | - | 8.829 ± 0.077 | - | 10.644 ± 0.030 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 8 | `33554432` | 9.060 ± 0.028 | - | unsupported | - | 8.853 ± 0.056 | - | 11.020 ± 0.055 | - |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 13.325 ± 0.012 | - | unsupported | - | 13.157 ± 0.019 | - | 22.144 ± 0.038 | 22.395 ± 0.050 |
| cpu/output_reuse | `div_into` | - | f64 | 8 | `33554432` | 13.314 ± 0.016 | - | unsupported | - | 13.107 ± 0.013 | - | 22.153 ± 0.030 | 20.562 ± 0.086 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 6.145 ± 0.008 | - | unsupported | - | 17.358 ± 0.038 | - | 7.642 ± 0.038 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 8 | `1024x1024` | 3.154 ± 0.009 | - | unsupported | - | 8.864 ± 0.024 | - | 3.698 ± 0.010 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 6.165 ± 0.010 | - | unsupported | - | 17.225 ± 0.026 | - | 7.220 ± 0.309 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 8 | `1024x1024` | 3.172 ± 0.008 | - | unsupported | - | 8.829 ± 0.018 | - | 3.675 ± 0.017 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 13.333 ± 0.009 | - | unsupported | - | 13.152 ± 0.013 | - | 21.978 ± 0.035 | 22.178 ± 0.055 |
| cpu/output_reuse | `mul_into` | - | f64 | 8 | `33554432` | 13.466 ± 0.013 | - | unsupported | - | 13.097 ± 0.010 | - | 21.877 ± 0.023 | 21.006 ± 0.390 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 8.954 ± 0.134 | - | unsupported | - | 8.824 ± 0.068 | - | 14.403 ± 0.060 | 16.721 ± 0.054 |
| cpu/output_reuse | `neg_into` | - | f64 | 8 | `33554432` | 9.076 ± 0.019 | - | unsupported | - | 8.851 ± 0.030 | - | 14.426 ± 0.038 | 10.288 ± 0.037 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.263 ± 0.001 | unsupported | unsupported | - | 0.310 ± 0.001 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 2.230 ± 0.002 | unsupported | unsupported | - | 3.532 ± 0.006 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `256x256,rhs=16` | 0.246 ± 0.001 | unsupported | unsupported | - | 0.302 ± 0.002 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 8 | `768x768,rhs=16` | 1.780 ± 0.002 | unsupported | unsupported | - | 2.071 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 13.325 ± 0.009 | - | unsupported | - | 13.214 ± 0.021 | - | 21.982 ± 0.018 | 22.130 ± 0.476 |
| cpu/output_reuse | `sub_into` | - | f64 | 8 | `33554432` | 13.441 ± 0.018 | - | unsupported | - | 13.162 ± 0.009 | - | 21.990 ± 0.041 | 18.396 ± 5.356 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 18.771 ± 0.130 | - | 0.001 ± 0.000 | - | 13.896 ± 0.105 | 14.424 ± 0.382 | 62.089 ± 0.968 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 8 | `8192x1 -> 8192x4096` | 10.218 ± 0.093 | - | 0.001 ± 0.000 | - | 7.961 ± 0.108 | 14.080 ± 0.194 | 62.860 ± 0.847 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 10.500 ± 0.216 | - | 10.329 ± 0.216 | - | 10.373 ± 0.125 | 11.548 ± 0.401 | 32.947 ± 0.734 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 8 | `33554432` | 8.236 ± 0.103 | - | 8.205 ± 0.104 | - | 8.184 ± 0.065 | 11.458 ± 0.323 | 32.723 ± 0.684 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 28.242 ± 0.159 | - | 28.189 ± 0.242 | - | 27.896 ± 0.116 | 28.707 ± 0.303 | 122.354 ± 0.343 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 8 | `8192 -> 8192x8192` | 15.834 ± 0.325 | - | 15.663 ± 0.232 | - | 15.738 ± 0.275 | 28.532 ± 0.426 | 124.302 ± 0.119 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 8.590 ± 0.131 | - | 8.383 ± 0.136 | - | 11.513 ± 0.187 | 10.536 ± 0.202 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 8 | `8388608x2x2 -> 8388608x2` | 5.941 ± 0.167 | - | 5.870 ± 0.158 | - | 8.550 ± 0.235 | 10.464 ± 0.265 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 17.149 ± 0.352 | - | 0.001 ± 0.000 | - | 16.415 ± 0.163 | 21.279 ± 0.314 | 76.618 ± 0.420 | - |
| cpu/structural_shape | `reshape` | - | f64 | 8 | `33554432 -> 8192x4096` | 11.512 ± 0.234 | - | 0.001 ± 0.000 | - | 11.455 ± 0.076 | 13.383 ± 0.203 | 79.054 ± 1.315 | - |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 16.483 ± 0.286 | - | 0.001 ± 0.000 | - | 40.398 ± 0.193 | 19.128 ± 0.651 | 156.614 ± 0.285 | 34.593 ± 2.551 |
| cpu/structural_shape | `transpose` | - | f64 | 8 | `4096x4096` | 8.970 ± 0.239 | - | 0.001 ± 0.000 | - | 40.962 ± 0.161 | 20.569 ± 1.690 | 165.439 ± 0.197 | 25.214 ± 1.405 |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 8.655 ± 0.269 | - | 8.545 ± 0.103 | - | 11.091 ± 0.513 | 9.878 ± 0.299 | 40.647 ± 0.056 | - |
| cpu/structural_shape | `tril` | - | f64 | 8 | `4096x4096` | 5.224 ± 0.546 | - | 4.858 ± 0.414 | - | 6.292 ± 0.184 | 9.844 ± 0.154 | 41.049 ± 0.135 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 8.471 ± 0.256 | - | 8.567 ± 0.346 | - | 9.170 ± 0.227 | 9.712 ± 0.155 | 40.698 ± 0.927 | - |
| cpu/structural_shape | `triu` | - | f64 | 8 | `4096x4096` | 4.729 ± 0.118 | - | 4.810 ± 0.266 | - | 5.656 ± 0.082 | 9.885 ± 0.315 | 41.983 ± 3.198 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 8 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 8 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.348204 | 146762.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.644891 | 40305.69 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.655491 | 40968.19 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 3.569871 | 223116.94 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.586272 | 36642.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.602312 | 37644.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 2.070794 | 129424.62 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 0.660961 | 41310.06 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 0.616112 | 38507.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 16 | 3.360428 | 210026.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs direct API (ms) | 16 | 0.586883 | 36680.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 16 | 0.606362 | 37897.62 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 2.704701 | 169043.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 2.733540 | 170846.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 1.396819 | 87301.19 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 1.373539 | 85846.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 6.162490 | 385155.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.211459 | 388216.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs direct API (ms) | 16 | 3.914784 | 244674.00 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 8 | tenferro-rs eager mode (ms) | 16 | 3.843146 | 240196.62 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 11.055615 | 690975.94 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 4.497032 | 281064.50 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 2.468516 | 154282.25 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 2.535163 | 158447.69 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 73.945101 | 4621568.81 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 49.319719 | 3082482.44 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 26.187556 | 1636722.25 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 26.340019 | 1646251.19 |
| householder_qr | f64 | `256x128` | 8 | JAX Python (XLA CPU) (ms) | 16 | 13.560055 | 847503.44 |
| householder_qr | f64 | `256x128` | 8 | PyTorch Python (ms) | 16 | 4.311577 | 269473.56 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 2.416936 | 151058.50 |
| householder_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 2.480475 | 155029.69 |
| householder_qr | f64 | `768x384` | 8 | JAX Python (XLA CPU) (ms) | 16 | 119.564750 | 7472796.88 |
| householder_qr | f64 | `768x384` | 8 | PyTorch Python (ms) | 16 | 28.383355 | 1773959.69 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 22.626901 | 1414181.31 |
| householder_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 22.610792 | 1413174.50 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.590848 | 474428.00 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.645656 | 477853.50 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 73.034253 | 4564640.81 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 72.258530 | 4516158.12 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 7.631187 | 476949.19 |
| rank_revealing_qr | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 7.673667 | 479604.19 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 55.553869 | 3472116.81 |
| rank_revealing_qr | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 55.295737 | 3455983.56 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 7.549340 | 471833.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 7.591838 | 474489.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 72.164033 | 4510252.06 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 72.912589 | 4557036.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs direct API (ms) | 16 | 7.575989 | 473499.31 |
| rank_revealing_qr_deficient | f64 | `256x128` | 8 | tenferro-rs eager mode (ms) | 16 | 7.613509 | 475844.31 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs direct API (ms) | 16 | 55.264349 | 3454021.81 |
| rank_revealing_qr_deficient | f64 | `768x384` | 8 | tenferro-rs eager mode (ms) | 16 | 55.242419 | 3452651.19 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.299454 | 51553.97 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.319163 | 36236.92 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.323708 | 20682.94 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.331008 | 20797.00 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.381836 | 21591.19 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.100765 | 137595.62 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.944216 | 493027.00 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.973868 | 246733.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.000017 | 250002.13 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.979688 | 247461.00 |
| erf | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.891663 | 29557.23 |
| erf | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.611041 | 25172.52 |
| erf | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.888813 | 13887.70 |
| erf | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.898482 | 14038.78 |
| erf | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.951160 | 14861.88 |
| erf | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 1.550463 | 193807.88 |
| erf | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.111485 | 263935.62 |
| erf | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.023338 | 127917.25 |
| erf | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.039648 | 129956.00 |
| erf | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.028868 | 128608.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.176698 | 49635.91 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.724359 | 11318.11 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.698238 | 10909.97 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.708167 | 11065.11 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.762584 | 11915.38 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.027300 | 503412.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.771686 | 221460.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.937047 | 117130.88 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.973635 | 121704.38 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.959006 | 119875.75 |
| gelu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.085597 | 32587.45 |
| gelu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.917111 | 29954.86 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.484505 | 7570.39 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.491805 | 7684.45 |
| gelu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.545233 | 8519.27 |
| gelu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.588171 | 323521.38 |
| gelu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.105376 | 138172.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.499885 | 62485.62 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.514104 | 64263.00 |
| gelu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.509934 | 63741.75 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.320204 | 51878.19 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.488576 | 38884.00 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.890203 | 29534.42 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.901532 | 29711.44 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.955279 | 30551.23 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.814789 | 351848.62 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.492802 | 561600.25 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.321676 | 415209.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.364384 | 420548.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.328245 | 416030.62 |
| gelu_tanh | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.911911 | 61123.61 |
| gelu_tanh | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.020638 | 15947.47 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.075886 | 16810.72 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.085716 | 16964.31 |
| gelu_tanh | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.142365 | 17849.45 |
| gelu_tanh | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.756196 | 344524.50 |
| gelu_tanh | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.414936 | 301867.00 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.676449 | 209556.12 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.708117 | 213514.62 |
| gelu_tanh | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.694287 | 211785.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 5.302470 | 82851.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.435658 | 38057.16 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.237702 | 19339.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.197074 | 18704.28 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.247422 | 19490.97 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.155719 | 394464.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.832812 | 354101.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.816312 | 102039.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.839741 | 104967.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.841631 | 105203.88 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.856713 | 60261.14 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.965101 | 15079.70 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.199973 | 18749.58 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.183523 | 18492.55 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.224612 | 19134.56 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.187394 | 398424.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.960100 | 120012.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.482935 | 60366.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.488595 | 61074.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.473686 | 59210.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.990192 | 62346.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.275029 | 82422.33 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.356147 | 21189.80 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.382036 | 21594.31 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.090700 | 17042.19 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.823200 | 352900.00 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.174998 | 1021874.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.111089 | 138886.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.988174 | 123521.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.041932 | 130241.50 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.684678 | 41948.09 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 3.791793 | 59246.77 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.397377 | 21834.02 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.339759 | 20933.73 |
| layer_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.361068 | 21266.69 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.898082 | 362260.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.144940 | 768117.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.884602 | 110575.25 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.909772 | 113721.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.858204 | 107275.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.422047 | 147219.48 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.440430 | 22506.72 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.018666 | 31541.66 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.009937 | 31405.27 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.081983 | 32530.98 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.953247 | 869155.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.116342 | 264542.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.187665 | 148458.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.213184 | 151648.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.219353 | 152419.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 9.573920 | 149592.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.419897 | 6560.89 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.011397 | 47053.08 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 3.028506 | 47320.41 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.102324 | 48473.81 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.618240 | 702280.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.574962 | 71870.25 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.851903 | 106487.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.855574 | 106946.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.883943 | 110492.88 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.937221 | 77144.08 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.706458 | 42288.41 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.824516 | 28508.06 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.758468 | 27476.06 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.837535 | 28711.48 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.660172 | 457521.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.826702 | 353337.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.814286 | 226785.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.814296 | 226787.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.820805 | 227600.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.401946 | 84405.41 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.215132 | 18986.44 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.959599 | 30618.73 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.808104 | 28251.62 |
| log_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.988819 | 31075.30 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.635440 | 454430.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.818545 | 102318.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.189083 | 148635.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.194423 | 149302.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.191593 | 148949.12 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.603640 | 165681.88 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.274294 | 35535.84 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.279585 | 35618.52 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.347281 | 36676.27 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.901278 | 862659.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.423124 | 177890.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.448243 | 181030.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.466622 | 183327.75 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 10.912369 | 170505.77 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 3.054556 | 47727.44 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 3.047936 | 47624.00 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 3.118994 | 48734.28 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.096155 | 887019.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.963041 | 120380.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.962700 | 120337.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.970671 | 121333.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.387474 | 99804.28 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.647873 | 25748.02 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.530559 | 23914.98 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.641354 | 25646.16 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.830035 | 603754.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.664013 | 208001.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.667053 | 208381.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.660363 | 207545.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.895522 | 76492.53 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.855702 | 28995.34 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.830813 | 28606.45 |
| masked_softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 2.078316 | 32473.69 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.957160 | 494645.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.145115 | 143139.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.156525 | 144565.62 |
| masked_softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.166354 | 145794.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 1.404675 | 21948.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.420892 | 6576.44 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.635830 | 9934.84 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.654540 | 10227.19 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.731256 | 11425.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.619470 | 77433.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.154244 | 19280.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.185981 | 23247.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.216320 | 27040.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.206490 | 25811.25 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.426977 | 22296.52 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.407427 | 6366.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.620531 | 9695.80 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.659729 | 10308.27 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.730377 | 11412.14 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.671320 | 83915.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.094817 | 11852.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.138336 | 17292.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.138755 | 17344.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.150615 | 18826.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 0.994878 | 15544.97 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.449251 | 7019.55 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.611142 | 9549.09 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.627740 | 9808.44 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.729356 | 11396.19 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 0.440746 | 55093.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.544947 | 68118.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.271648 | 33956.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.242819 | 30352.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.280687 | 35085.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 1.004559 | 15696.23 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.445796 | 6965.56 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.613451 | 9585.17 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.646600 | 10103.12 |
| reduce_mean_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.729908 | 11404.81 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 0.437007 | 54625.88 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.303651 | 37956.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.190274 | 23784.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.196334 | 24541.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.201864 | 25233.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.640431 | 72506.73 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 2.549123 | 39830.05 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.797283 | 12457.55 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.774224 | 12097.25 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.816012 | 12750.19 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.169749 | 396218.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.908250 | 238531.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.487577 | 60947.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.498057 | 62257.12 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.505576 | 63197.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.875642 | 76181.91 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.626500 | 25414.06 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.776816 | 12137.75 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.781826 | 12216.03 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.846994 | 13234.28 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.148655 | 393581.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.473286 | 59160.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.297571 | 37196.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.307250 | 38406.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.304991 | 38123.88 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.804148 | 59439.81 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.553598 | 86774.97 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.171556 | 18305.56 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.797973 | 12468.33 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.850960 | 13296.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.027313 | 378414.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.473985 | 1184248.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.762295 | 95286.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.825202 | 103150.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.777304 | 97163.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.675009 | 41797.02 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.252559 | 66446.23 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.245382 | 19459.09 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.117205 | 17456.33 |
| rms_norm_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.799065 | 12485.39 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.955950 | 369493.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 5.993295 | 749161.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.637840 | 79730.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.697879 | 87234.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.616321 | 77040.12 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.251243 | 66425.67 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.768876 | 27638.69 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.559664 | 8744.75 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.575653 | 8994.58 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.625601 | 9775.02 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.381904 | 297738.00 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.693479 | 211684.88 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.678059 | 84757.38 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.695528 | 86941.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.689758 | 86219.75 |
| sigmoid | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 3.583911 | 55998.61 |
| sigmoid | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.786625 | 27916.02 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.410068 | 6407.31 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.461305 | 7207.89 |
| sigmoid | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.477056 | 7454.00 |
| sigmoid | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.354708 | 294338.50 |
| sigmoid | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.024848 | 128106.00 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.362509 | 45313.62 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.374438 | 46804.75 |
| sigmoid | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.368288 | 46036.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.236454 | 66194.59 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.750387 | 27349.80 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.577043 | 9016.30 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.594443 | 9288.17 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.640451 | 10007.05 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.527058 | 315882.25 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.721818 | 215227.25 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.708497 | 88562.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.729357 | 91169.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.721977 | 90247.12 |
| silu | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 4.899491 | 76554.55 |
| silu | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.764056 | 27563.38 |
| silu | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.419227 | 6550.42 |
| silu | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.430436 | 6725.56 |
| silu | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 0.525154 | 8205.53 |
| silu | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.554252 | 319281.50 |
| silu | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 1.043238 | 130404.75 |
| silu | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.376588 | 47073.50 |
| silu | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.385549 | 48193.62 |
| silu | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.383548 | 47943.50 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.151416 | 142990.88 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.550545 | 24227.27 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.887232 | 29488.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.875574 | 29305.84 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.933920 | 30217.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.730895 | 716361.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 1.351843 | 168980.38 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.043622 | 130452.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.078130 | 134766.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.069601 | 133700.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 7.672517 | 119883.08 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 0.530374 | 8287.09 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 2.972939 | 46452.17 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 2.957339 | 46208.42 |
| softmax_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 2.999657 | 46869.64 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 5.434335 | 679291.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 0.698389 | 87298.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.780776 | 97597.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.777426 | 97178.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.781546 | 97693.25 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 4.837645 | 75588.20 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.596649 | 56197.64 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.391985 | 21749.77 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.306129 | 20408.27 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.267432 | 19803.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.683271 | 460408.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.312776 | 789097.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.462472 | 182809.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.498421 | 187302.62 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.494341 | 186792.62 |
| softmax_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 5.326248 | 83222.62 |
| softmax_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 1.030198 | 16096.84 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 1.291181 | 20174.70 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 1.143875 | 17873.05 |
| softmax_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.170303 | 18285.98 |
| softmax_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.414007 | 426750.88 |
| softmax_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.528523 | 316065.38 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 0.962980 | 120372.50 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 0.990060 | 123757.50 |
| softmax_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 0.984099 | 123012.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.831587 | 137993.55 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.138857 | 64669.64 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.695212 | 26487.69 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.704091 | 26626.42 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.756258 | 27441.53 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.283506 | 910438.25 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.111558 | 513944.75 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.932185 | 366523.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.954403 | 369300.38 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.928014 | 366001.75 |
| softplus | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 7.961538 | 124399.03 |
| softplus | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 4.206990 | 65734.22 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 0.979550 | 15305.47 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 0.987200 | 15425.00 |
| softplus | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 1.040898 | 16264.03 |
| softplus | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 7.309969 | 913746.12 |
| softplus | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 2.247301 | 280912.62 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 1.484654 | 185581.75 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 1.504624 | 188078.00 |
| softplus | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 1.491994 | 186499.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.143139 | 49111.55 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.613292 | 118957.69 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 16.346632 | 255416.12 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.618903 | 275295.36 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 17.610183 | 275159.11 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.573717 | 321714.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.859738 | 1232467.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.482931 | 3310366.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 29.620736 | 3702592.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 29.008915 | 3626114.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.866593 | 44790.52 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 7.547727 | 117933.23 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 16.236539 | 253695.92 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 17.571198 | 274549.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 17.314396 | 270537.44 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 2.653340 | 331667.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 4.927068 | 615883.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 19.290575 | 2411321.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 20.612804 | 2576600.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 19.802589 | 2475323.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.124409 | 48818.89 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.772658 | 183947.78 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 16.007178 | 250112.16 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 17.361595 | 271274.92 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 17.524107 | 273814.17 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.473876 | 559234.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 10.733512 | 1341689.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 26.589547 | 3323693.38 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 29.258613 | 3657326.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 29.010665 | 3626333.12 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | JAX Python (XLA CPU) (ms) | 64 | 2.377088 | 37142.00 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | PyTorch Python (ms) | 64 | 11.086558 | 173227.47 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs direct API (ms) | 64 | 15.986837 | 249794.33 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs eager mode (ms) | 64 | 17.093994 | 267093.66 |
| take_along_axis_strided_axis | f32 | `1024x64` | 8 | tenferro-rs trace mode (ms) | 64 | 16.932828 | 264575.44 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | JAX Python (XLA CPU) (ms) | 8 | 3.724098 | 465512.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | PyTorch Python (ms) | 8 | 6.185730 | 773216.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs direct API (ms) | 8 | 20.083191 | 2510398.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs eager mode (ms) | 8 | 21.306663 | 2663332.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 8 | tenferro-rs trace mode (ms) | 8 | 20.954304 | 2619288.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 4.967583 | 310473.94 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 4.203275 | 262704.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 56.519388 | 3532461.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 35.677595 | 2229849.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | PyTorch Python (ms) | 16 | 4.826001 | 301625.06 |
| solve_read_into | f64 | `256x256,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 3.941020 | 246313.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | PyTorch Python (ms) | 16 | 33.131399 | 2070712.44 |
| solve_read_into | f64 | `768x768,rhs=16` | 8 | tenferro-rs direct API (ms) | 16 | 28.481923 | 1780120.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.019919 | 1244.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001890 | 118.12 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.019749 | 1234.31 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.001700 | 106.25 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000110 | 6.88 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.018470 | 1154.38 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.006780 | 423.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000130 | 8.12 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | PyTorch Python (ms) | 16 | 0.018330 | 1145.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.007629 | 476.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000190 | 11.88 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.018459 | 1153.69 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006950 | 434.38 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000160 | 10.00 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | PyTorch Python (ms) | 16 | 0.018329 | 1145.56 |
| slice_view | f64 | `4194304 -> 2096128` | 8 | tenferro-rs direct API (ms) | 16 | 0.005730 | 358.12 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.017669 | 1104.31 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003010 | 188.12 |
| transpose_view | f64 | `4096x4096` | 8 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 8 | PyTorch Python (ms) | 16 | 0.017569 | 1098.06 |
| transpose_view | f64 | `4096x4096` | 8 | tenferro-rs direct API (ms) | 16 | 0.003280 | 205.00 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 14.3x faster than the slowest successful cell (`julia-base`, 55.674 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 16.9x faster than the slowest successful cell (`julia-base`, 55.674 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 16.7x faster than the slowest successful cell (`julia-base`, 55.651 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/chain_log1p_exp_mul` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 30.3x faster than the slowest successful cell (`julia-base`, 55.651 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.6x faster than the slowest successful cell (`julia-base`, 53.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.4x faster than the slowest successful cell (`julia-base`, 53.219 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 27.0x faster than the slowest successful cell (`julia-base`, 49.196 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/cos` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 26.0x faster than the slowest successful cell (`julia-base`, 49.196 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 23.0x faster than the slowest successful cell (`julia-base`, 43.204 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 23.5x faster than the slowest successful cell (`julia-base`, 43.204 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 22.2x faster than the slowest successful cell (`julia-base`, 40.255 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/exp` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 22.2x faster than the slowest successful cell (`julia-base`, 40.255 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 11.0x faster than the slowest successful cell (`julia-base`, 25.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`julia-base`, 25.014 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 12.3x faster than the slowest successful cell (`julia-base`, 25.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 21.6x faster than the slowest successful cell (`julia-base`, 25.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/expm1` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 21.6x faster than the slowest successful cell (`julia-base`, 25.034 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 17.8x faster than the slowest successful cell (`julia-base`, 53.289 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`julia-base`, 53.289 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 28.9x faster than the slowest successful cell (`julia-base`, 52.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 27.4x faster than the slowest successful cell (`julia-base`, 52.294 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 18.8x faster than the slowest successful cell (`julia-base`, 29.758 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 18.8x faster than the slowest successful cell (`julia-base`, 29.758 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 14.4x faster than the slowest successful cell (`julia-base`, 29.986 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 34.6x faster than the slowest successful cell (`julia-base`, 29.986 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/log1p` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 35.8x faster than the slowest successful cell (`julia-base`, 29.986 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `pytorch-cpu` is 17.4x faster than the slowest successful cell (`julia-base`, 125.827 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 125.827 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=4, shape=`4194304`): `tenferro-trace` is 10.2x faster than the slowest successful cell (`julia-base`, 125.827 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `pytorch-cpu` is 30.3x faster than the slowest successful cell (`julia-base`, 124.749 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `strided-jl` is 10.8x faster than the slowest successful cell (`julia-base`, 124.749 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-direct` is 20.1x faster than the slowest successful cell (`julia-base`, 124.749 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/pow` (f64, threads=8, shape=`4194304`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`julia-base`, 124.749 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_max_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`jax-cpu`, 1.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/reduce_min_contiguous_axis` (f64, threads=8, shape=`2048x2048`): `pytorch-cpu` is 11.0x faster than the slowest successful cell (`jax-cpu`, 1.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rem` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`julia-base`, 52.199 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`julia-base`, 185.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=4, shape=`33554432`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`julia-base`, 185.362 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `pytorch-cpu` is 14.6x faster than the slowest successful cell (`julia-base`, 182.944 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 16.4x faster than the slowest successful cell (`julia-base`, 182.944 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/rsqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 16.4x faster than the slowest successful cell (`julia-base`, 182.944 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 24.0x faster than the slowest successful cell (`julia-base`, 54.404 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 23.4x faster than the slowest successful cell (`julia-base`, 54.404 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 25.9x faster than the slowest successful cell (`julia-base`, 46.998 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sin` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 24.8x faster than the slowest successful cell (`julia-base`, 46.998 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`julia-base`, 139.371 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/sqrt` (f64, threads=8, shape=`33554432`): `tenferro-trace` is 12.5x faster than the slowest successful cell (`julia-base`, 139.371 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `jax-cpu` is 10.2x faster than the slowest successful cell (`julia-base`, 56.834 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`julia-base`, 56.834 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=4, shape=`8388608`): `tenferro-trace` is 10.4x faster than the slowest successful cell (`julia-base`, 56.834 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-direct` is 20.2x faster than the slowest successful cell (`julia-base`, 55.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/elementwise_reduction/tanh` (f64, threads=8, shape=`8388608`): `tenferro-trace` is 20.1x faster than the slowest successful cell (`julia-base`, 55.148 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.6x faster than the slowest successful cell (`julia-base`, 3.400 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 22.1x faster than the slowest successful cell (`julia-base`, 3.400 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 21.9x faster than the slowest successful cell (`julia-base`, 3.400 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=8, shape=`1048576+1048576`): `pytorch-cpu` is 10.1x faster than the slowest successful cell (`julia-base`, 0.810 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=8, shape=`4194304 -> 2097152`): `pytorch-cpu` is 12.3x faster than the slowest successful cell (`julia-base`, 0.939 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 14.1x faster than the slowest successful cell (`julia-base`, 3.950 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 14.1x faster than the slowest successful cell (`julia-base`, 3.950 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 22.1x faster than the slowest successful cell (`julia-base`, 4.017 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 19.3x faster than the slowest successful cell (`julia-base`, 4.017 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 2.860 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 18.8x faster than the slowest successful cell (`julia-base`, 2.860 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 19.0x faster than the slowest successful cell (`julia-base`, 2.860 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 18.9x faster than the slowest successful cell (`julia-base`, 2.860 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `jax-cpu` is 15.1x faster than the slowest successful cell (`julia-base`, 2.825 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `pytorch-cpu` is 37.0x faster than the slowest successful cell (`julia-base`, 2.825 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-direct` is 29.9x faster than the slowest successful cell (`julia-base`, 2.825 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=8, shape=`2097152`): `tenferro-trace` is 26.0x faster than the slowest successful cell (`julia-base`, 2.825 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 12.5x faster than the slowest successful cell (`julia-base`, 5.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`julia-base`, 5.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 3902.4x faster than the slowest successful cell (`julia-base`, 5.151 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `pytorch-cpu` is 16.0x faster than the slowest successful cell (`julia-base`, 5.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-direct` is 14.5x faster than the slowest successful cell (`julia-base`, 5.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`): `tenferro-trace` is 4196.7x faster than the slowest successful cell (`julia-base`, 5.372 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-direct` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.793 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x128x128`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.793 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 18.4x faster than the slowest successful cell (`pytorch-cpu`, 0.733 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 18.6x faster than the slowest successful cell (`pytorch-cpu`, 0.733 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.775 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.775 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`jax-cpu`, 2.912 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 11.3x faster than the slowest successful cell (`jax-cpu`, 2.912 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`jax-cpu`, 9.171 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 11.9x faster than the slowest successful cell (`jax-cpu`, 9.171 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.798 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.798 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-direct` is 25.5x faster than the slowest successful cell (`jax-cpu`, 5.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=8, shape=`8x128x128`): `tenferro-trace` is 24.7x faster than the slowest successful cell (`jax-cpu`, 5.730 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 1.896 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x2x2`): `tenferro-trace` is 11.5x faster than the slowest successful cell (`jax-cpu`, 1.896 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 10.4x faster than the slowest successful cell (`pytorch-cpu`, 4.596 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 4.596 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 14.534 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 14.534 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-direct` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 1.544 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (c64, threads=8, shape=`8x32x32`): `tenferro-trace` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 1.544 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-direct` is 11.2x faster than the slowest successful cell (`pytorch-cpu`, 3.872 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x4x4`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 3.872 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-direct` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 12.722 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`1024x8x8`): `tenferro-trace` is 12.7x faster than the slowest successful cell (`pytorch-cpu`, 12.722 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`8x32x32`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 1.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_svd` (f64, threads=8, shape=`8x32x32`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 1.078 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x16x16,rhs=1`): `pytorch-cpu` is 10.8x faster than the slowest successful cell (`julia-base`, 1.376 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_lu_factor` (f64, threads=8, shape=`1024x8x8,rhs=1`): `pytorch-cpu` is 10.5x faster than the slowest successful cell (`julia-base`, 0.537 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batched/batched_triangular_solve` (f64, threads=8, shape=`1024x16x16,rhs=1`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.423 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-eager` is 11.1x faster than the slowest successful cell (`jax-cpu`, 31.313 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`jax-cpu`, 31.313 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `julia-base` is 10.0x faster than the slowest successful cell (`jax-cpu`, 31.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `pytorch-cpu` is 15.5x faster than the slowest successful cell (`jax-cpu`, 31.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-eager` is 13.3x faster than the slowest successful cell (`jax-cpu`, 31.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=8, shape=`768x384,rhs=16`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`jax-cpu`, 31.058 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`julia-base`, 2.993 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 17.5x faster than the slowest successful cell (`julia-base`, 2.993 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-direct` is 49.3x faster than the slowest successful cell (`jax-cpu`, 4.692 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=8, shape=`2048x2048`): `tenferro-trace` is 46.5x faster than the slowest successful cell (`jax-cpu`, 4.692 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/log_softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `pytorch-cpu` is 22.8x faster than the slowest successful cell (`jax-cpu`, 0.150 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`jax-cpu`, 0.394 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-eager` is 10.2x faster than the slowest successful cell (`jax-cpu`, 0.394 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=8, shape=`4096x256`): `tenferro-trace` is 10.3x faster than the slowest successful cell (`jax-cpu`, 0.394 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 12.4x faster than the slowest successful cell (`pytorch-cpu`, 1.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 1.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 12.2x faster than the slowest successful cell (`pytorch-cpu`, 1.184 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/silu` (f32, threads=8, shape=`1024x64`): `tenferro-direct` is 11.7x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/silu` (f32, threads=8, shape=`1024x64`): `tenferro-eager` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.077 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/softmax_contiguous_axis` (f32, threads=8, shape=`1024x64`): `pytorch-cpu` is 14.5x faster than the slowest successful cell (`jax-cpu`, 0.120 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 11.5x faster than the slowest successful cell (`tenferro-eager`, 3.703 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 47761.0x faster than the slowest successful cell (`julia-base`, 62.089 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 48353.6x faster than the slowest successful cell (`julia-base`, 62.860 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 57651.1x faster than the slowest successful cell (`julia-base`, 76.618 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 64271.9x faster than the slowest successful cell (`julia-base`, 79.054 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 141093.4x faster than the slowest successful cell (`julia-base`, 156.614 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-direct` is 18.4x faster than the slowest successful cell (`julia-base`, 165.439 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`): `tenferro-trace` is 143860.1x faster than the slowest successful cell (`julia-base`, 165.439 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 10.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=8, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 11.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 164.9x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=8, shape=`33554432 -> 8192x4096`): `julia-base` is 143.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 96.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=8, shape=`4194304 -> 2096128`): `julia-base` is 114.6x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 184.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=8, shape=`4096x4096`): `julia-base` is 183.0x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12703.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 31.8x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=8, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 13100.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.021 ms, so the cell is 16.4x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 206488.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 516.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=8, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 206488.8 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 258.1x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 201983.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 505.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=8, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 218240.2 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 272.8x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 120916.9 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 302.3x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=8, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 116711.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 145.9x faster than the bound.
