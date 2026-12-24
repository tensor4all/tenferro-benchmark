# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/amd-cpu/cpu/public_api/20261224_185611/run.yaml`
- Timestamp: `2026-12-24T18:56:11.072592+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/amd-cpu/cpu/public_api/20261224_185611`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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

- CSV: `data/results/amd-cpu/cpu/public_api/20261224_185611/cpu_public_api_t1_20261224_185611.csv`
- CSV: `data/results/amd-cpu/cpu/public_api/20261224_185611/cpu_public_api_t4_20261224_185611.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 3.619 ± 0.036 | - | 3.552 ± 0.025 | - | 4.581 ± 0.053 | 3.868 ± 0.029 | 5.881 ± 1.922 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 2.431 ± 0.670 | - | 2.330 ± 0.024 | - | 2.293 ± 0.022 | 3.216 ± 0.048 | 3.231 ± 0.563 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 123.113 ± 2.479 | - | 123.053 ± 2.936 | - | 120.746 ± 0.668 | 124.879 ± 0.408 | 141.024 ± 1.737 | 144.499 ± 19.555 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 41.143 ± 0.993 | - | 40.704 ± 0.554 | - | 40.466 ± 1.562 | 64.286 ± 0.971 | 141.482 ± 1.118 | 81.732 ± 13.923 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 107.017 ± 0.365 | - | 110.988 ± 1.470 | - | 91.982 ± 1.815 | 94.074 ± 2.864 | 129.204 ± 3.276 | 133.603 ± 6.961 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 42.312 ± 0.451 | - | 42.159 ± 0.437 | - | 30.744 ± 0.361 | 44.748 ± 0.588 | 129.269 ± 3.642 | 60.421 ± 1.873 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 46.995 ± 0.196 | - | 47.131 ± 0.365 | - | 42.458 ± 0.403 | 67.433 ± 1.864 | 46.560 ± 0.090 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 23.199 ± 0.134 | - | 23.236 ± 0.174 | - | 29.136 ± 1.213 | 29.428 ± 0.363 | 23.223 ± 0.235 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 46.839 ± 0.377 | - | unsupported | - | 42.667 ± 0.720 | 69.872 ± 0.577 | 47.369 ± 4.798 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 23.104 ± 0.113 | - | unsupported | - | 29.323 ± 0.385 | 29.802 ± 1.030 | 26.824 ± 5.078 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.399 ± 0.055 | - | 7.420 ± 0.065 | - | 11.531 ± 0.022 | 11.910 ± 0.011 | 11.879 ± 0.081 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 10.047 ± 0.075 | - | 10.011 ± 0.022 | - | 14.082 ± 0.420 | 17.476 ± 0.731 | 17.555 ± 0.054 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 71.033 ± 0.030 | - | 71.154 ± 0.101 | - | 107.415 ± 0.853 | 103.671 ± 2.121 | 101.374 ± 35.782 | 82.608 ± 0.564 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 31.060 ± 0.498 | - | 31.236 ± 0.152 | - | 42.738 ± 0.383 | 52.796 ± 2.856 | 85.550 ± 8.297 | 37.221 ± 1.007 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 115.462 ± 0.201 | - | 117.506 ± 0.562 | - | 152.921 ± 1.080 | 175.787 ± 0.783 | 146.531 ± 0.600 | 152.531 ± 5.356 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 49.478 ± 0.157 | - | 49.425 ± 0.155 | - | 63.669 ± 1.016 | 72.384 ± 1.574 | 149.729 ± 2.660 | 63.259 ± 19.241 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 72.177 ± 1.114 | - | 71.117 ± 1.345 | - | 67.701 ± 0.762 | 71.819 ± 0.429 | 75.446 ± 5.384 | 77.091 ± 0.400 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 24.151 ± 0.433 | - | 24.255 ± 1.259 | - | 22.526 ± 5.977 | 35.517 ± 0.442 | 76.182 ± 0.539 | 32.877 ± 1.566 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 2.235 ± 0.043 | - | 20.712 ± 0.037 | - | 24.197 ± 0.066 | 15.667 ± 0.189 | 4.183 ± 0.041 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 0.880 ± 0.032 | - | 9.136 ± 0.029 | - | 11.277 ± 0.369 | 2.205 ± 0.156 | 4.211 ± 0.019 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 7.321 ± 0.028 | - | 7.358 ± 0.085 | - | 9.856 ± 0.075 | 7.563 ± 0.087 | 8.804 ± 0.630 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 4.315 ± 0.034 | - | 4.325 ± 0.032 | - | 5.639 ± 0.019 | 6.867 ± 0.037 | 7.380 ± 0.077 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 4.485 ± 0.016 | - | 4.431 ± 0.008 | - | 5.616 ± 0.054 | 5.158 ± 0.021 | 4.844 ± 0.022 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 3.075 ± 0.019 | - | 2.922 ± 0.053 | - | 3.591 ± 0.037 | 4.599 ± 0.134 | 4.135 ± 0.020 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 6.276 ± 0.033 | - | 6.258 ± 0.074 | - | 7.617 ± 0.010 | 5.461 ± 0.016 | 5.438 ± 0.127 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 6.267 ± 0.019 | - | 6.294 ± 0.022 | - | 5.845 ± 0.030 | 6.070 ± 0.026 | 6.360 ± 0.067 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 47.163 ± 0.294 | - | 46.932 ± 0.310 | - | 42.467 ± 0.130 | 69.440 ± 1.140 | 44.033 ± 0.041 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 23.208 ± 0.150 | - | 23.167 ± 0.102 | - | 29.076 ± 0.396 | 29.428 ± 0.854 | 22.338 ± 0.249 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 48.747 ± 0.098 | - | unsupported | - | 50.886 ± 0.399 | 64.879 ± 4.177 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 22.967 ± 0.096 | - | unsupported | - | 25.168 ± 0.086 | 34.509 ± 0.434 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 120.066 ± 2.753 | - | 121.246 ± 4.096 | - | 118.758 ± 3.232 | 123.502 ± 1.050 | 139.403 ± 3.685 | 152.127 ± 1.505 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 40.226 ± 1.354 | - | 39.512 ± 0.301 | - | 39.918 ± 0.642 | 63.878 ± 0.910 | 136.939 ± 3.144 | 63.605 ± 0.978 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 132.701 ± 3.826 | - | 132.028 ± 3.826 | - | 129.636 ± 1.061 | 135.182 ± 0.593 | 144.371 ± 10.327 | 160.496 ± 4.556 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 44.185 ± 0.464 | - | 43.638 ± 0.772 | - | 44.766 ± 0.761 | 71.295 ± 1.562 | 146.768 ± 4.244 | 68.607 ± 0.301 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 28.128 ± 0.425 | - | 51.354 ± 0.165 | - | 75.385 ± 0.146 | 50.392 ± 0.291 | 81.174 ± 10.355 | 86.436 ± 8.714 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 12.575 ± 0.820 | - | 21.710 ± 0.091 | - | 33.299 ± 0.818 | 25.668 ± 0.123 | 81.085 ± 9.544 | 33.186 ± 8.827 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 9.428 ± 0.200 | - | 9.320 ± 0.058 | - | 34.551 ± 0.451 | 37.336 ± 0.902 | 35.209 ± 9.014 | 40.538 ± 8.277 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.698 ± 0.065 | - | 13.910 ± 0.471 | - | 12.501 ± 0.275 | 19.750 ± 0.482 | 34.726 ± 9.091 | 14.602 ± 17.350 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 21.561 ± 0.517 | - | 21.415 ± 0.335 | - | 42.426 ± 0.513 | 42.299 ± 0.875 | 20.119 ± 0.183 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 13.809 ± 0.322 | - | 13.628 ± 0.194 | - | 19.059 ± 0.396 | 22.859 ± 0.409 | 22.102 ± 1.536 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 28.267 ± 0.067 | - | 28.556 ± 0.018 | - | 55.385 ± 2.960 | 107.867 ± 0.530 | 71.509 ± 9.097 | 75.304 ± 9.430 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 24.803 ± 1.866 | - | 11.892 ± 0.028 | - | 21.894 ± 0.229 | 54.573 ± 0.327 | 66.435 ± 13.887 | 28.910 ± 16.324 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 133.017 ± 3.196 | - | 130.702 ± 3.292 | - | 129.436 ± 1.450 | 135.876 ± 0.727 | 149.922 ± 4.750 | 158.825 ± 4.549 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 43.470 ± 0.496 | - | 42.745 ± 0.570 | - | 43.832 ± 1.227 | 73.412 ± 2.535 | 146.852 ± 5.424 | 67.591 ± 5.844 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 20.397 ± 0.032 | - | 20.425 ± 0.067 | - | 43.760 ± 0.210 | 40.831 ± 0.314 | 69.618 ± 12.576 | 67.042 ± 14.077 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 19.892 ± 1.881 | - | 20.554 ± 1.999 | - | 16.682 ± 0.430 | 21.326 ± 0.416 | 61.626 ± 15.788 | 27.274 ± 17.430 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 20.392 ± 0.151 | - | 20.605 ± 0.040 | - | 31.803 ± 0.441 | 27.578 ± 0.145 | 37.491 ± 8.905 | 40.757 ± 10.210 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 8.091 ± 0.394 | - | 8.108 ± 0.040 | - | 11.584 ± 0.365 | 13.878 ± 0.103 | 37.413 ± 9.601 | 15.909 ± 10.872 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 25.252 ± 0.090 | - | 25.513 ± 0.051 | - | 49.142 ± 0.291 | 65.144 ± 0.333 | 85.772 ± 12.840 | 89.062 ± 12.887 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 23.227 ± 3.290 | - | 22.576 ± 1.707 | - | 19.184 ± 0.260 | 33.271 ± 0.341 | 83.552 ± 14.508 | 36.304 ± 18.022 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 13.885 ± 0.017 | - | 14.021 ± 0.038 | - | 32.634 ± 0.485 | 36.816 ± 0.299 | 45.732 ± 8.801 | 50.728 ± 9.084 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 5.898 ± 0.038 | - | 5.900 ± 0.014 | - | 11.915 ± 0.093 | 18.703 ± 0.103 | 45.738 ± 9.824 | 28.338 ± 11.769 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.348 ± 0.005 | 0.351 ± 0.007 | unsupported | - | unsupported | 0.505 ± 0.008 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.170 ± 0.001 | 0.173 ± 0.001 | unsupported | - | unsupported | 0.353 ± 0.033 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.310 ± 0.001 | 0.312 ± 0.001 | unsupported | - | unsupported | 0.511 ± 0.049 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.167 ± 0.002 | 0.169 ± 0.002 | unsupported | - | unsupported | 0.358 ± 0.010 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 134.342 ± 2.402 | - | 135.060 ± 3.555 | - | 128.068 ± 2.182 | 135.297 ± 1.947 | 150.873 ± 37.496 | 162.315 ± 3.880 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 44.176 ± 0.216 | - | 43.339 ± 0.263 | - | 44.366 ± 0.873 | 70.351 ± 0.847 | 150.432 ± 27.720 | 69.153 ± 2.710 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 135.648 ± 3.298 | - | 136.504 ± 1.837 | - | 127.912 ± 2.982 | 135.372 ± 0.671 | 149.682 ± 6.728 | 164.303 ± 7.256 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 44.172 ± 0.611 | - | 43.946 ± 13.303 | - | 44.257 ± 0.366 | 70.426 ± 1.349 | 149.844 ± 32.085 | 69.003 ± 1.088 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 131.927 ± 1.930 | - | 129.556 ± 3.915 | - | 129.052 ± 1.008 | 135.954 ± 0.500 | 145.326 ± 3.224 | 160.483 ± 1.634 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 45.096 ± 0.979 | - | 43.384 ± 0.478 | - | 44.818 ± 0.194 | 70.815 ± 0.416 | 148.569 ± 3.141 | 67.739 ± 0.867 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 122.492 ± 2.939 | - | 121.301 ± 3.604 | - | 118.390 ± 3.086 | 123.878 ± 0.439 | 137.996 ± 34.841 | 153.907 ± 4.293 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 40.068 ± 0.763 | - | 39.777 ± 2.567 | - | 40.026 ± 0.735 | 63.324 ± 0.243 | 136.198 ± 1.446 | 64.242 ± 0.618 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 58.313 ± 0.127 | - | 58.824 ± 0.155 | - | 62.783 ± 0.410 | 73.581 ± 0.605 | 124.938 ± 0.337 | 122.261 ± 14.764 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 23.539 ± 1.073 | - | 23.611 ± 0.080 | - | 22.098 ± 0.324 | 37.266 ± 0.313 | 125.257 ± 13.043 | 49.712 ± 18.374 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 15.970 ± 0.241 | - | 16.126 ± 0.411 | - | 11.577 ± 0.181 | 26.037 ± 0.843 | 13.164 ± 0.208 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.598 ± 0.153 | - | 6.586 ± 0.175 | - | 6.005 ± 0.116 | 13.509 ± 0.128 | 12.337 ± 0.205 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 2.107 ± 0.052 | - | 2.038 ± 0.113 | - | 1.078 ± 0.077 | 2.392 ± 0.478 | 1.156 ± 0.165 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.793 ± 0.034 | - | 0.807 ± 0.064 | - | 5.989 ± 0.012 | 1.382 ± 0.340 | 1.310 ± 0.213 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.525 ± 0.063 | - | 2.570 ± 0.047 | - | 2.340 ± 0.052 | 2.411 ± 0.033 | 1.196 ± 0.132 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.282 ± 0.057 | - | 1.315 ± 0.109 | - | 5.999 ± 0.383 | 1.301 ± 0.015 | 1.469 ± 0.033 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 15.822 ± 0.101 | - | 16.041 ± 0.190 | - | 11.501 ± 0.121 | 25.754 ± 0.225 | 13.271 ± 0.421 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 6.740 ± 0.177 | - | 6.755 ± 0.207 | - | 6.937 ± 2.841 | 13.783 ± 1.871 | 12.279 ± 0.221 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.904 ± 0.060 | - | 1.912 ± 0.041 | - | 1.045 ± 0.060 | 2.527 ± 0.460 | 1.187 ± 0.171 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.775 ± 0.012 | - | 0.782 ± 0.011 | - | 5.996 ± 0.014 | 1.304 ± 0.039 | 1.411 ± 0.079 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 2.506 ± 0.038 | - | 2.535 ± 0.037 | - | 2.348 ± 0.025 | 2.416 ± 0.045 | 1.243 ± 0.139 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.295 ± 0.034 | - | 1.274 ± 0.017 | - | 1.058 ± 0.187 | 1.335 ± 0.045 | 1.460 ± 0.092 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 10.703 ± 0.134 | - | 10.764 ± 0.223 | - | 10.675 ± 0.207 | 19.662 ± 0.169 | 10.594 ± 0.195 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.016 ± 0.093 | - | 5.987 ± 0.142 | - | 6.050 ± 0.109 | 10.690 ± 0.154 | 10.414 ± 0.213 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.200 ± 0.070 | - | 1.112 ± 0.113 | - | 1.013 ± 0.141 | 3.094 ± 0.331 | 1.016 ± 0.132 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.404 ± 0.027 | - | 0.377 ± 0.089 | - | 0.397 ± 0.050 | 1.525 ± 0.131 | 0.836 ± 0.143 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.326 ± 0.065 | - | 1.304 ± 0.132 | - | 2.120 ± 0.062 | 1.970 ± 0.028 | 1.016 ± 0.196 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.568 ± 0.022 | - | 0.644 ± 0.031 | - | 0.913 ± 0.035 | 1.095 ± 0.052 | 1.040 ± 0.110 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 10.631 ± 0.088 | - | 10.969 ± 0.141 | - | 10.550 ± 0.177 | 19.842 ± 0.146 | 10.546 ± 0.209 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 6.115 ± 0.195 | - | 6.078 ± 0.231 | - | 6.042 ± 0.070 | 10.597 ± 0.051 | 10.386 ± 0.152 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.291 ± 0.189 | - | 1.227 ± 0.140 | - | 0.840 ± 0.022 | 3.025 ± 0.420 | 0.956 ± 0.070 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.431 ± 0.030 | - | 0.405 ± 0.054 | - | 0.533 ± 0.069 | 1.638 ± 0.160 | 1.021 ± 0.181 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 1.237 ± 0.102 | 1.115 ± 0.049 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.365 ± 0.022 | 0.377 ± 0.021 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.366 ± 0.107 | 1.213 ± 0.111 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.595 ± 0.015 | 0.628 ± 0.066 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.342 ± 0.095 | - | 1.381 ± 0.107 | - | 2.011 ± 0.095 | 1.983 ± 0.014 | 1.000 ± 0.092 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 0.565 ± 0.035 | - | 0.624 ± 0.062 | - | 0.937 ± 0.092 | 1.083 ± 0.003 | 1.038 ± 0.052 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 37.295 ± 0.857 | - | 38.963 ± 0.439 | - | 54.236 ± 0.601 | 70.092 ± 0.294 | 67.571 ± 14.245 | 77.022 ± 8.093 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 17.954 ± 0.384 | - | 17.899 ± 0.098 | - | 19.927 ± 0.889 | 36.607 ± 0.732 | 74.921 ± 13.796 | 36.173 ± 9.955 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 140.256 ± 1.831 | - | 141.974 ± 3.789 | - | 143.975 ± 1.222 | 245.035 ± 1.508 | 267.860 ± 9.325 | 263.972 ± 2.549 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 45.261 ± 0.157 | - | 45.088 ± 1.088 | - | 46.440 ± 0.490 | 125.198 ± 0.845 | 260.427 ± 2.774 | 107.767 ± 31.160 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 137.502 ± 2.498 | - | 134.844 ± 4.305 | - | 136.923 ± 2.727 | 151.584 ± 0.589 | 150.474 ± 1.410 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 46.790 ± 0.840 | - | 45.645 ± 0.717 | - | 52.513 ± 0.977 | 78.648 ± 0.902 | 151.438 ± 7.448 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 125.393 ± 3.016 | - | 123.406 ± 3.751 | - | 122.838 ± 2.409 | 131.798 ± 1.802 | 140.919 ± 3.564 | 148.781 ± 3.123 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 40.148 ± 0.417 | - | 39.828 ± 0.772 | - | 40.872 ± 0.317 | 64.717 ± 2.019 | 139.833 ± 2.490 | 61.915 ± 0.469 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 24.371 ± 0.056 | - | 24.823 ± 0.029 | - | 56.923 ± 4.439 | 107.366 ± 0.321 | 69.372 ± 13.512 | 68.549 ± 8.712 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 21.149 ± 2.251 | - | 23.286 ± 2.746 | - | 22.428 ± 0.206 | 54.149 ± 0.661 | 72.073 ± 8.820 | 40.340 ± 20.915 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 130.309 ± 1.874 | - | 130.168 ± 3.457 | - | 182.958 ± 2.294 | 133.200 ± 1.868 | 211.904 ± 2.717 | 220.205 ± 1.087 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 43.989 ± 0.551 | - | 43.588 ± 2.400 | - | 109.245 ± 9.632 | 68.111 ± 0.821 | 213.847 ± 2.890 | 92.305 ± 2.141 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 130.449 ± 4.012 | - | 132.147 ± 3.715 | - | 129.546 ± 0.685 | 136.265 ± 0.726 | 145.837 ± 42.403 | 162.054 ± 4.643 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 44.380 ± 0.509 | - | 43.176 ± 0.244 | - | 44.801 ± 0.770 | 70.289 ± 2.044 | 145.770 ± 4.280 | 67.889 ± 1.280 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 51.066 ± 0.041 | - | 51.563 ± 0.068 | - | 75.815 ± 0.499 | 38.995 ± 0.307 | 85.103 ± 13.369 | 87.256 ± 13.282 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 20.482 ± 0.230 | - | 20.502 ± 0.394 | - | 28.653 ± 0.423 | 20.234 ± 0.197 | 80.013 ± 13.944 | 34.105 ± 15.800 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 135.844 ± 4.920 | 128.773 ± 4.404 | unsupported | - | 139.091 ± 3.661 | 151.101 ± 2.168 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 45.992 ± 0.211 | 45.010 ± 1.096 | unsupported | - | 52.977 ± 2.621 | 78.482 ± 0.825 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.779 ± 0.033 | - | 0.819 ± 0.060 | - | 0.754 ± 0.027 | 0.895 ± 0.316 | 7.495 ± 3.815 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.346 ± 0.049 | - | 0.356 ± 0.071 | - | 0.329 ± 0.031 | 0.837 ± 0.052 | 7.549 ± 3.939 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.826 ± 0.219 | - | 0.834 ± 0.165 | - | 0.839 ± 0.062 | 1.002 ± 0.214 | 1.377 ± 0.089 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.364 ± 0.179 | - | 0.369 ± 0.082 | - | 0.349 ± 0.017 | 0.599 ± 0.129 | 7.378 ± 3.876 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.174 ± 0.047 | - | unsupported | - | 1.283 ± 0.161 | 1.323 ± 0.159 | 7.867 ± 2.857 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 0.541 ± 0.109 | - | unsupported | - | 0.585 ± 0.061 | 0.944 ± 0.128 | 6.598 ± 3.754 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.397 ± 0.031 | - | 0.402 ± 0.076 | - | 0.687 ± 0.007 | 0.423 ± 0.023 | 1.210 ± 0.065 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.372 ± 0.101 | - | 0.379 ± 0.037 | - | 0.348 ± 0.017 | 0.383 ± 0.035 | 1.269 ± 0.100 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 0.922 ± 0.138 | - | 0.754 ± 0.076 | - | 1.110 ± 0.052 | 1.030 ± 0.025 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.374 ± 0.097 | - | 0.364 ± 0.059 | - | 0.546 ± 0.040 | 0.618 ± 0.037 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 0.872 ± 0.097 | - | 0.832 ± 0.043 | - | 0.778 ± 0.057 | 0.809 ± 0.105 | 1.541 ± 10.646 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.331 ± 0.073 | - | 0.339 ± 0.045 | - | 0.325 ± 0.036 | 0.517 ± 0.036 | 8.036 ± 7.683 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.790 ± 0.003 | - | 0.812 ± 0.005 | - | 0.479 ± 0.047 | 0.464 ± 0.022 | 1.295 ± 0.134 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 1.064 ± 0.009 | - | 1.122 ± 0.012 | - | 0.645 ± 0.020 | 0.488 ± 0.030 | 1.320 ± 0.043 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.687 ± 0.172 | - | 0.001 ± 0.000 | - | 1.652 ± 0.036 | 1.439 ± 0.104 | 8.865 ± 1.610 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 0.688 ± 0.257 | - | 0.002 ± 0.000 | - | 0.691 ± 0.117 | 0.904 ± 0.187 | 8.955 ± 4.762 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.080 ± 0.001 | - | 0.081 ± 0.001 | - | 0.075 ± 0.001 | 0.098 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.136 ± 0.005 | - | 0.138 ± 0.010 | - | 0.121 ± 0.002 | 0.174 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.257 ± 0.009 | - | 0.264 ± 0.009 | - | 0.279 ± 0.013 | 0.321 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.045 ± 0.001 | - | 0.047 ± 0.001 | - | 0.146 ± 0.002 | 0.115 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.003 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.043 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.355 ± 0.010 | - | 0.389 ± 0.008 | - | 1.157 ± 0.015 | 0.679 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.018 ± 0.000 | - | 0.039 ± 0.001 | 0.060 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.080 ± 0.001 | - | 0.128 ± 0.002 | - | 0.085 ± 0.000 | 0.095 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.136 ± 0.002 | - | 0.201 ± 0.014 | - | 0.123 ± 0.001 | 0.161 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.256 ± 0.011 | - | 0.399 ± 0.013 | - | 0.337 ± 0.013 | 0.531 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.056 ± 0.005 | - | 0.092 ± 0.002 | - | 0.176 ± 0.002 | 0.120 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.001 | - | 0.010 ± 0.001 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.002 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.003 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.000 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.227 ± 0.023 | - | 0.209 ± 0.001 | - | 1.379 ± 0.017 | 1.110 ± 0.165 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.002 ± 0.004 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.018 ± 0.000 | - | 0.035 ± 0.002 | - | 0.058 ± 0.000 | 0.053 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.545 ± 0.014 | - | 0.549 ± 0.011 | - | 0.700 ± 0.008 | 0.847 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.974 ± 0.004 | - | 1.983 ± 0.005 | - | 2.119 ± 0.006 | 2.661 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 6.416 ± 0.007 | - | 6.396 ± 0.065 | - | 6.462 ± 0.008 | 8.880 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 2.350 ± 0.016 | - | 2.359 ± 0.015 | - | 3.218 ± 0.011 | 2.613 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.090 ± 0.002 | - | 0.091 ± 0.001 | - | 0.119 ± 0.004 | 0.162 ± 0.026 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.015 ± 0.002 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.008 ± 0.001 | - | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.022 ± 0.000 | - | 0.028 ± 0.001 | 0.072 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.000 | - | 0.017 ± 0.001 | 0.033 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.026 ± 0.001 | - | 0.028 ± 0.000 | - | 0.034 ± 0.004 | 0.081 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 18.798 ± 0.060 | - | 18.789 ± 0.016 | - | 25.553 ± 0.352 | 20.598 ± 0.239 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.714 ± 0.015 | - | 0.716 ± 0.010 | - | 0.873 ± 0.010 | 0.963 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.000 | - | 0.025 ± 0.000 | 0.043 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.051 ± 0.001 | - | 0.053 ± 0.000 | - | 0.059 ± 0.001 | 0.130 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.546 ± 0.012 | - | 0.893 ± 0.005 | - | 0.711 ± 0.404 | 0.897 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 0.817 ± 0.001 | - | 0.824 ± 0.013 | - | 2.101 ± 0.009 | 2.227 ± 0.064 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 2.435 ± 0.010 | - | 2.445 ± 0.020 | - | 9.250 ± 0.043 | 5.936 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 2.375 ± 0.015 | - | 2.389 ± 0.021 | - | 2.294 ± 0.036 | 3.403 ± 0.149 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.001 | 0.024 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.090 ± 0.001 | - | 0.131 ± 0.003 | - | 0.177 ± 0.010 | 0.190 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.011 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | - | 0.016 ± 0.001 | 0.035 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.015 ± 0.000 | - | 0.015 ± 0.001 | 0.032 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.021 ± 0.000 | - | 0.032 ± 0.003 | - | 0.028 ± 0.001 | 0.077 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.016 ± 0.001 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.010 ± 0.000 | - | 0.018 ± 0.001 | - | 0.017 ± 0.001 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.027 ± 0.000 | - | 0.041 ± 0.003 | - | 0.035 ± 0.001 | 0.083 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 8.222 ± 0.051 | - | 8.236 ± 0.123 | - | 17.813 ± 0.078 | 29.492 ± 3.836 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.013 ± 0.005 | - | 0.021 ± 0.002 | 0.030 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.291 ± 0.014 | - | 0.305 ± 0.026 | - | 1.247 ± 0.018 | 1.990 ± 0.788 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.018 ± 0.000 | - | 0.030 ± 0.002 | - | 0.025 ± 0.001 | 0.057 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.052 ± 0.003 | - | 0.078 ± 0.004 | - | 0.059 ± 0.001 | 0.101 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.494 ± 0.024 | - | 0.504 ± 0.010 | - | 0.518 ± 0.014 | 0.444 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.788 ± 0.005 | - | 1.785 ± 0.005 | - | 1.920 ± 0.042 | 1.925 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 5.824 ± 0.010 | - | 5.793 ± 0.167 | - | 5.661 ± 0.024 | 6.442 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.658 ± 0.028 | - | 1.690 ± 0.014 | - | 1.331 ± 0.015 | 1.455 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.081 ± 0.001 | - | 0.082 ± 0.000 | - | 0.087 ± 0.002 | 0.134 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.006 ± 0.006 | - | 0.010 ± 0.001 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.001 | 0.031 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.028 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.035 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.019 ± 0.000 | - | 0.020 ± 0.000 | - | 0.025 ± 0.001 | 0.043 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.010 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.016 ± 0.002 | 0.036 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.024 ± 0.001 | - | 0.026 ± 0.000 | - | 0.031 ± 0.001 | 0.055 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 12.949 ± 0.007 | - | 12.931 ± 0.047 | - | 10.464 ± 0.149 | 11.261 ± 0.085 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.012 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.650 ± 0.010 | - | 0.648 ± 0.012 | - | 0.625 ± 0.015 | 0.744 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.023 ± 0.001 | 0.047 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.047 ± 0.000 | - | 0.048 ± 0.000 | - | 0.052 ± 0.001 | 0.119 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.498 ± 0.007 | - | 0.812 ± 0.011 | - | 0.790 ± 0.053 | 0.462 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.802 ± 0.002 | - | 1.802 ± 0.016 | - | 1.889 ± 0.006 | 1.277 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.146 ± 0.007 | - | 2.154 ± 0.027 | - | 8.374 ± 0.036 | 3.715 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 1.658 ± 0.019 | - | 1.712 ± 0.103 | - | 1.204 ± 0.037 | 1.787 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | - | 0.011 ± 0.001 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.082 ± 0.001 | - | 0.117 ± 0.002 | - | 0.135 ± 0.019 | 0.130 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.010 ± 0.006 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | - | 0.014 ± 0.001 | 0.034 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | - | 0.014 ± 0.001 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.014 ± 0.000 | - | 0.014 ± 0.001 | 0.029 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.019 ± 0.000 | - | 0.030 ± 0.001 | - | 0.025 ± 0.001 | 0.043 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.015 ± 0.001 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.008 | - | 0.017 ± 0.000 | - | 0.016 ± 0.001 | 0.036 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.025 ± 0.000 | - | 0.037 ± 0.002 | - | 0.031 ± 0.001 | 0.047 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 5.537 ± 0.007 | - | 5.365 ± 0.013 | - | 9.328 ± 0.131 | 13.608 ± 11.793 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | 0.012 ± 0.000 | - | 0.017 ± 0.001 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.248 ± 0.013 | - | 0.255 ± 0.016 | - | 0.927 ± 0.026 | 0.469 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.001 | - | 0.027 ± 0.001 | - | 0.023 ± 0.003 | 0.036 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.048 ± 0.001 | - | 0.069 ± 0.002 | - | 0.052 ± 0.002 | 0.091 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.382 ± 0.009 | - | 0.380 ± 0.010 | - | 0.234 ± 0.012 | 0.444 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 1.296 ± 0.010 | - | 1.302 ± 0.010 | - | 0.947 ± 0.007 | 1.920 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 3.676 ± 0.009 | - | 3.704 ± 0.031 | - | 2.890 ± 0.009 | 6.373 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.603 ± 0.008 | - | 0.602 ± 0.008 | - | 0.554 ± 0.015 | 1.437 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.043 ± 0.002 | - | 0.044 ± 0.000 | - | 0.040 ± 0.003 | 0.129 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.022 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.001 | 0.027 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.012 ± 0.001 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.018 ± 0.002 | 0.042 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.014 ± 0.003 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.015 ± 0.000 | - | 0.017 ± 0.000 | - | 0.021 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 4.770 ± 0.004 | - | 4.748 ± 0.010 | - | 4.262 ± 0.030 | 11.099 ± 0.177 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.322 ± 0.010 | - | 0.324 ± 0.010 | - | 0.247 ± 0.015 | 0.739 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.000 | 0.039 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.029 ± 0.000 | - | 0.031 ± 0.000 | - | 0.032 ± 0.001 | 0.115 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.378 ± 0.020 | - | 0.648 ± 0.015 | - | 0.398 ± 0.012 | 0.441 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 1.305 ± 0.008 | - | 1.316 ± 0.595 | - | 1.286 ± 0.332 | 1.275 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 1.346 ± 0.012 | - | 1.366 ± 0.025 | - | 3.645 ± 0.004 | 3.676 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.619 ± 0.014 | - | 0.835 ± 0.003 | - | 0.698 ± 0.013 | 1.774 ± 1.241 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.013 ± 0.002 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.045 ± 0.001 | - | 0.063 ± 0.003 | - | 0.055 ± 0.005 | 0.144 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.002 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.002 | - | 0.012 ± 0.001 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.001 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.010 ± 0.000 | - | 0.011 ± 0.001 | - | 0.018 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.007 | - | 0.020 ± 0.001 | - | 0.019 ± 0.001 | 0.035 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.012 ± 0.002 | - | 0.013 ± 0.000 | - | 0.019 ± 0.003 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.016 ± 0.002 | - | 0.024 ± 0.000 | - | 0.021 ± 0.000 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 1.777 ± 0.008 | - | 1.780 ± 0.009 | - | 5.326 ± 1.271 | 14.848 ± 9.648 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.010 ± 0.004 | - | 0.017 ± 0.002 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.129 ± 0.002 | - | 0.133 ± 0.002 | - | 0.316 ± 0.015 | 0.444 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.009 | - | 0.020 ± 0.000 | - | 0.023 ± 0.003 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.031 ± 0.000 | - | 0.044 ± 0.003 | - | 0.032 ± 0.004 | 0.090 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.130 ± 0.001 | - | 0.134 ± 0.001 | - | 0.190 ± 0.003 | 0.121 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.265 ± 0.012 | - | 0.267 ± 0.011 | - | 0.254 ± 0.018 | 0.210 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.715 ± 0.010 | - | 0.709 ± 0.003 | - | 0.539 ± 0.012 | 0.581 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.127 ± 0.001 | - | 0.128 ± 0.001 | - | 0.173 ± 0.005 | 0.209 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.025 ± 0.001 | 0.059 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.013 ± 0.001 | 0.026 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.028 ± 0.004 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.013 ± 0.002 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.003 | - | 0.015 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.000 | 0.026 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.017 ± 0.001 | 0.059 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.015 ± 0.001 | 0.022 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.017 ± 0.000 | 0.037 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 0.977 ± 0.005 | - | 0.990 ± 0.006 | - | 1.287 ± 0.015 | 1.237 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.016 ± 0.001 | 0.021 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.062 ± 0.001 | - | 0.065 ± 0.000 | - | 0.086 ± 0.001 | 0.121 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.016 ± 0.000 | 0.050 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.020 ± 0.005 | 0.041 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.141 ± 0.005 | - | 0.244 ± 0.015 | - | 0.169 ± 0.004 | 0.129 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.303 ± 0.014 | - | 0.484 ± 0.010 | - | 0.235 ± 0.018 | 0.214 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.340 ± 0.014 | - | 0.335 ± 0.012 | - | 0.378 ± 0.018 | 0.648 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.203 ± 0.014 | - | 0.212 ± 0.015 | - | 0.225 ± 0.020 | 0.206 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.023 ± 0.004 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.011 ± 0.000 | - | 0.020 ± 0.001 | - | 0.038 ± 0.002 | 0.053 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.023 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.014 ± 0.010 | - | 0.022 ± 0.000 | - | 0.042 ± 0.009 | 0.066 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | - | 0.023 ± 0.004 | 0.024 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.001 | - | 0.025 ± 0.003 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.025 ± 0.001 | 0.020 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | - | 0.028 ± 0.001 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.026 ± 0.001 | 0.020 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.025 ± 0.001 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | - | 0.028 ± 0.001 | 0.031 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.505 ± 0.015 | - | 0.514 ± 0.018 | - | 0.705 ± 0.015 | 0.998 ± 0.182 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.027 ± 0.000 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.063 ± 0.000 | - | 0.108 ± 0.002 | - | 0.077 ± 0.002 | 0.198 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.000 | - | 0.028 ± 0.001 | 0.019 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.009 ± 0.000 | - | 0.016 ± 0.000 | - | 0.031 ± 0.001 | 0.043 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.281 ± 0.007 | - | 0.284 ± 0.010 | - | 0.223 ± 0.010 | 0.349 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.639 ± 0.008 | - | 0.647 ± 0.006 | - | 0.528 ± 0.010 | 0.859 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 1.644 ± 0.008 | - | 1.642 ± 0.014 | - | 1.359 ± 0.014 | 2.348 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.365 ± 0.009 | - | 0.373 ± 0.012 | - | 0.590 ± 0.008 | 0.671 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.024 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.026 ± 0.001 | 0.107 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.021 ± 0.002 | - | 0.023 ± 0.000 | - | 0.028 ± 0.001 | 0.066 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.006 ± 0.000 | 0.022 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.020 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.026 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.029 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.007 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.011 ± 0.000 | 0.030 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.885 ± 0.012 | - | 2.923 ± 0.045 | - | 4.381 ± 0.016 | 4.746 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.004 ± 0.006 | - | 0.005 ± 0.000 | - | 0.007 ± 0.000 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.149 ± 0.004 | - | 0.151 ± 0.001 | - | 0.177 ± 0.013 | 0.241 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.009 ± 0.000 | 0.034 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.015 ± 0.000 | - | 0.016 ± 0.000 | - | 0.016 ± 0.000 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.281 ± 0.009 | - | 0.458 ± 0.011 | - | 0.323 ± 0.014 | 0.321 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.649 ± 0.010 | - | 1.002 ± 0.002 | - | 0.759 ± 0.014 | 0.861 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 0.686 ± 0.019 | - | 0.695 ± 0.082 | - | 2.021 ± 0.008 | 1.338 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.370 ± 0.013 | - | 0.587 ± 0.015 | - | 0.506 ± 0.013 | 0.963 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.004 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.023 ± 0.006 | - | 0.034 ± 0.002 | - | 0.044 ± 0.001 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.007 ± 0.001 | - | 0.011 ± 0.000 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.022 ± 0.004 | - | 0.036 ± 0.003 | - | 0.046 ± 0.001 | 0.053 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.001 | 0.025 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.004 ± 0.000 | - | 0.009 ± 0.001 | - | 0.012 ± 0.003 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | - | 0.016 ± 0.003 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.011 ± 0.001 | 0.026 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | - | 0.013 ± 0.000 | 0.027 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | - | 0.018 ± 0.000 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.439 ± 0.032 | - | 1.435 ± 0.012 | - | 3.783 ± 0.036 | 8.056 ± 1.058 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.001 | - | 0.012 ± 0.000 | 0.021 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.076 ± 0.002 | - | 0.080 ± 0.003 | - | 0.288 ± 0.011 | 0.210 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | - | 0.015 ± 0.000 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.015 ± 0.000 | - | 0.025 ± 0.000 | - | 0.026 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.182 ± 0.006 | - | 0.139 ± 0.001 | - | 0.097 ± 0.001 | 0.256 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.303 ± 0.010 | - | 0.247 ± 0.024 | - | 0.139 ± 0.007 | 0.357 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.751 ± 0.013 | - | 0.686 ± 0.007 | - | 0.402 ± 0.016 | 0.816 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.093 ± 0.001 | - | 0.090 ± 0.004 | - | 0.148 ± 0.017 | 0.172 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.017 ± 0.002 | 0.016 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.008 ± 0.000 | - | 0.010 ± 0.000 | - | 0.031 ± 0.004 | 0.073 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.017 ± 0.001 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.018 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.017 ± 0.001 | 0.022 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.000 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.019 ± 0.001 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.003 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.019 ± 0.001 | 0.029 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.706 ± 0.010 | - | 0.717 ± 0.012 | - | 1.020 ± 0.011 | 1.001 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.017 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.049 ± 0.000 | - | 0.069 ± 0.001 | - | 0.080 ± 0.002 | 0.122 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.018 ± 0.001 | 0.026 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.021 ± 0.001 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.183 ± 0.004 | - | 0.247 ± 0.001 | - | 0.130 ± 0.001 | 0.264 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.320 ± 0.023 | - | 0.425 ± 0.012 | - | 0.171 ± 0.006 | 0.387 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.384 ± 0.013 | - | 0.341 ± 0.023 | - | 0.380 ± 0.015 | 0.851 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.138 ± 0.002 | - | 0.135 ± 0.003 | - | 0.202 ± 0.005 | 0.185 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.007 ± 0.001 | - | 0.026 ± 0.004 | 0.019 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.009 ± 0.000 | - | 0.016 ± 0.001 | - | 0.044 ± 0.003 | 0.050 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.025 ± 0.004 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.008 ± 0.000 | - | 0.026 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.028 ± 0.005 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.001 | - | 0.026 ± 0.001 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.001 | - | 0.028 ± 0.004 | 0.021 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.007 ± 0.000 | - | 0.026 ± 0.002 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.004 | - | 0.027 ± 0.004 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.006 ± 0.000 | - | 0.011 ± 0.001 | - | 0.028 ± 0.002 | 0.023 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.351 ± 0.018 | - | 0.378 ± 0.013 | - | 0.572 ± 0.020 | 0.766 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.004 ± 0.000 | - | 0.008 ± 0.000 | - | 0.030 ± 0.005 | 0.023 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.050 ± 0.000 | - | 0.116 ± 0.001 | - | 0.072 ± 0.008 | 0.157 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.005 ± 0.000 | - | 0.010 ± 0.000 | - | 0.029 ± 0.003 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.009 ± 0.000 | - | 0.015 ± 0.000 | - | 0.033 ± 0.004 | 0.025 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 1.132 ± 0.004 | - | 1.142 ± 0.007 | - | 1.535 ± 0.034 | 1.960 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 3.531 ± 0.006 | - | 3.540 ± 0.013 | - | 5.091 ± 0.036 | 5.018 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 10.772 ± 0.098 | - | 10.701 ± 0.005 | - | 15.938 ± 0.026 | 14.619 ± 0.034 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 4.126 ± 0.029 | - | 4.097 ± 0.024 | - | 5.590 ± 1.421 | 4.181 ± 0.044 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.014 ± 0.001 | 0.032 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.159 ± 0.001 | - | 0.162 ± 0.001 | - | 0.232 ± 0.016 | 0.245 ± 0.023 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.019 ± 0.001 | 0.032 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.127 ± 0.008 | - | 0.131 ± 0.013 | - | 0.206 ± 0.015 | 0.218 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.031 ± 0.001 | 0.044 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.002 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.013 ± 0.000 | - | 0.014 ± 0.000 | - | 0.029 ± 0.001 | 0.044 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.033 ± 0.000 | - | 0.035 ± 0.001 | - | 0.063 ± 0.001 | 0.072 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.007 ± 0.000 | - | 0.009 ± 0.001 | - | 0.018 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.016 ± 0.000 | - | 0.018 ± 0.000 | - | 0.035 ± 0.001 | 0.058 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.044 ± 0.002 | - | 0.045 ± 0.000 | - | 0.078 ± 0.001 | 0.088 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 32.727 ± 0.188 | - | 32.662 ± 0.262 | - | 44.234 ± 0.118 | 33.310 ± 2.242 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.025 ± 0.001 | 0.041 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.239 ± 0.010 | - | 1.246 ± 0.001 | - | 1.642 ± 0.050 | 1.536 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.030 ± 0.001 | - | 0.032 ± 0.000 | - | 0.055 ± 0.001 | 0.067 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.084 ± 0.000 | - | 0.086 ± 0.000 | - | 0.140 ± 0.015 | 0.161 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 1.153 ± 0.006 | - | 1.169 ± 0.734 | - | 1.476 ± 0.012 | 1.974 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 1.448 ± 0.013 | - | 1.451 ± 0.011 | - | 5.017 ± 0.051 | 2.759 ± 0.467 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 4.192 ± 0.018 | - | 4.206 ± 0.005 | - | 18.530 ± 0.121 | 7.524 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 4.149 ± 0.013 | - | 4.134 ± 0.026 | - | 4.705 ± 0.021 | 5.068 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.009 ± 0.000 | - | 0.018 ± 0.004 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.162 ± 0.010 | - | 0.241 ± 0.015 | - | 0.331 ± 0.022 | 0.260 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.007 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.001 | 0.032 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.128 ± 0.007 | - | 0.194 ± 0.014 | - | 0.285 ± 0.015 | 0.241 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.014 ± 0.000 | - | 0.023 ± 0.001 | - | 0.031 ± 0.002 | 0.059 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.013 ± 0.000 | - | 0.024 ± 0.005 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.000 | - | 0.022 ± 0.000 | - | 0.029 ± 0.001 | 0.043 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.034 ± 0.000 | - | 0.052 ± 0.004 | - | 0.062 ± 0.002 | 0.074 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.008 ± 0.000 | - | 0.015 ± 0.002 | - | 0.025 ± 0.002 | 0.033 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.017 ± 0.000 | - | 0.028 ± 0.001 | - | 0.034 ± 0.001 | 0.047 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.044 ± 0.003 | - | 0.069 ± 0.003 | - | 0.078 ± 0.005 | 0.088 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 15.678 ± 0.150 | - | 15.435 ± 0.085 | - | 36.703 ± 0.345 | 91.980 ± 27.826 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.012 ± 0.000 | - | 0.022 ± 0.001 | - | 0.035 ± 0.002 | 0.040 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.546 ± 0.018 | - | 0.552 ± 0.021 | - | 2.335 ± 0.018 | 0.773 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.031 ± 0.000 | - | 0.049 ± 0.003 | - | 0.056 ± 0.022 | 0.070 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.085 ± 0.003 | - | 0.128 ± 0.002 | - | 0.138 ± 0.006 | 0.179 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.943 ± 0.007 | - | 0.944 ± 0.002 | - | 1.060 ± 0.004 | 1.280 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 2.866 ± 0.003 | - | 2.877 ± 0.004 | - | 4.289 ± 0.011 | 3.985 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 9.111 ± 0.009 | - | 9.149 ± 0.055 | - | 13.805 ± 0.063 | 12.339 ± 0.786 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 2.178 ± 0.053 | - | 2.220 ± 0.010 | - | 2.459 ± 0.015 | 2.402 ± 0.041 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.012 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.125 ± 0.004 | - | 0.127 ± 0.001 | - | 0.168 ± 0.015 | 0.185 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.018 ± 0.007 | 0.030 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.085 ± 0.001 | - | 0.087 ± 0.003 | - | 0.132 ± 0.004 | 0.190 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.027 ± 0.001 | 0.050 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.015 ± 0.001 | 0.028 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.011 ± 0.001 | - | 0.013 ± 0.000 | - | 0.027 ± 0.001 | 0.046 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.028 ± 0.000 | - | 0.030 ± 0.000 | - | 0.052 ± 0.001 | 0.060 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.006 ± 0.000 | - | 0.008 ± 0.002 | - | 0.016 ± 0.001 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.031 ± 0.001 | 0.043 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.037 ± 0.001 | - | 0.038 ± 0.000 | - | 0.064 ± 0.001 | 0.075 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 17.215 ± 0.142 | - | 17.706 ± 0.089 | - | 19.211 ± 0.056 | 18.716 ± 0.104 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.010 ± 0.000 | - | 0.011 ± 0.000 | - | 0.020 ± 0.000 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.977 ± 0.005 | - | 0.984 ± 0.007 | - | 1.159 ± 0.009 | 1.125 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.046 ± 0.001 | 0.058 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.072 ± 0.001 | - | 0.074 ± 0.000 | - | 0.117 ± 0.003 | 0.135 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.937 ± 0.001 | - | 1.270 ± 0.610 | - | 1.016 ± 0.026 | 1.283 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.862 ± 0.005 | - | 2.879 ± 0.099 | - | 4.254 ± 0.058 | 2.095 ± 0.363 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 3.509 ± 0.015 | - | 3.509 ± 0.013 | - | 16.598 ± 0.005 | 6.229 ± 0.188 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 2.234 ± 0.007 | - | 2.245 ± 0.012 | - | 2.787 ± 0.008 | 3.094 ± 0.936 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.004 | - | 0.009 ± 0.000 | - | 0.017 ± 0.004 | 0.031 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.127 ± 0.009 | - | 0.186 ± 0.002 | - | 0.252 ± 0.025 | 0.206 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.006 ± 0.002 | - | 0.012 ± 0.000 | - | 0.018 ± 0.001 | 0.030 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.087 ± 0.003 | - | 0.136 ± 0.009 | - | 0.196 ± 0.012 | 0.173 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.012 ± 0.000 | - | 0.020 ± 0.001 | - | 0.027 ± 0.001 | 0.042 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.006 ± 0.000 | - | 0.011 ± 0.000 | - | 0.021 ± 0.004 | 0.028 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.012 ± 0.000 | - | 0.020 ± 0.003 | - | 0.026 ± 0.001 | 0.038 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.029 ± 0.002 | - | 0.044 ± 0.002 | - | 0.051 ± 0.001 | 0.067 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.013 ± 0.006 | - | 0.013 ± 0.002 | - | 0.023 ± 0.001 | 0.028 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.015 ± 0.000 | - | 0.024 ± 0.000 | - | 0.030 ± 0.001 | 0.053 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.038 ± 0.001 | - | 0.058 ± 0.003 | - | 0.065 ± 0.004 | 0.073 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 8.151 ± 0.071 | - | 8.168 ± 0.049 | - | 21.622 ± 0.162 | 26.060 ± 3.092 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.011 ± 0.000 | - | 0.019 ± 0.001 | - | 0.028 ± 0.005 | 0.034 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 0.391 ± 0.014 | - | 0.396 ± 0.016 | - | 1.749 ± 0.013 | 0.679 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.026 ± 0.002 | - | 0.041 ± 0.003 | - | 0.046 ± 0.001 | 0.057 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.073 ± 0.000 | - | 0.110 ± 0.002 | - | 0.116 ± 0.006 | 0.154 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.544 ± 0.026 | - | unsupported | - | 0.350 ± 0.012 | 0.744 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.905 ± 0.007 | - | unsupported | - | 1.905 ± 0.006 | 2.667 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 5.300 ± 0.070 | - | unsupported | - | 5.276 ± 0.016 | 6.774 ± 0.051 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.108 ± 0.015 | - | unsupported | - | 1.158 ± 0.060 | 1.103 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.009 ± 0.001 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.052 ± 0.001 | - | unsupported | - | 0.062 ± 0.001 | 0.075 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.038 ± 0.001 | - | unsupported | - | 0.054 ± 0.008 | 0.066 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.029 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.011 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.025 ± 0.004 | 0.040 ± 0.011 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.010 ± 0.001 | 0.018 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.017 ± 0.000 | 0.034 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.022 ± 0.000 | - | unsupported | - | 0.031 ± 0.001 | 0.051 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 8.797 ± 0.036 | - | unsupported | - | 8.895 ± 0.019 | 8.462 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.012 ± 0.009 | - | unsupported | - | 0.012 ± 0.000 | 0.025 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.401 ± 0.015 | - | unsupported | - | 0.419 ± 0.012 | 0.478 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | - | 0.024 ± 0.001 | 0.049 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.042 ± 0.000 | - | unsupported | - | 0.051 ± 0.004 | 0.072 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.556 ± 0.015 | - | unsupported | - | 0.574 ± 0.012 | 0.767 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 1.918 ± 0.014 | - | unsupported | - | 1.897 ± 0.003 | 1.724 ± 0.387 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 1.975 ± 0.007 | - | unsupported | - | 7.583 ± 0.012 | 4.873 ± 0.596 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.356 ± 0.425 | - | unsupported | - | 1.447 ± 0.010 | 5.054 ± 7.078 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.013 ± 0.001 | 0.019 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.075 ± 0.003 | - | unsupported | - | 0.089 ± 0.006 | 0.111 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | unsupported | - | 0.016 ± 0.004 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.055 ± 0.002 | - | unsupported | - | 0.079 ± 0.004 | 0.091 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.007 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.023 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.001 | - | unsupported | - | 0.022 ± 0.005 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.026 ± 0.001 | 0.036 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | unsupported | - | 0.015 ± 0.001 | 0.017 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.009 ± 0.000 | - | unsupported | - | 0.026 ± 0.004 | 0.027 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.023 ± 0.009 | - | unsupported | - | 0.031 ± 0.001 | 0.064 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 3.523 ± 0.064 | - | unsupported | - | 11.247 ± 0.040 | 31.526 ± 59.918 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.006 ± 0.000 | - | unsupported | - | 0.017 ± 0.001 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.166 ± 0.002 | - | unsupported | - | 0.420 ± 0.013 | 0.391 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.016 ± 0.000 | - | unsupported | - | 0.024 ± 0.001 | 0.066 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.043 ± 0.000 | - | unsupported | - | 0.051 ± 0.002 | 0.069 ± 0.003 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 1.462 ± 0.015 | - | unsupported | - | 0.953 ± 0.003 | 3.498 ± 0.072 | 2.487 ± 0.150 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.112 ± 0.009 | - | unsupported | - | 0.059 ± 0.003 | 0.108 ± 0.005 | 0.091 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.207 ± 0.039 | - | unsupported | - | 0.083 ± 0.001 | 0.181 ± 0.012 | 0.169 ± 0.002 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.513 ± 0.016 | - | unsupported | - | 0.242 ± 0.016 | 0.500 ± 0.016 | 0.666 ± 0.010 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.698 ± 0.009 | - | unsupported | - | 0.480 ± 0.014 | 1.096 ± 0.014 | 2.562 ± 0.810 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.198 ± 0.014 | - | unsupported | - | 0.061 ± 0.003 | 0.109 ± 0.005 | 0.091 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.330 ± 0.014 | - | unsupported | - | 0.078 ± 0.001 | 0.194 ± 0.025 | 0.169 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.236 ± 0.015 | - | unsupported | - | 0.154 ± 0.002 | 0.542 ± 0.039 | 0.679 ± 0.032 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.575 ± 0.022 | - | unsupported | - | 0.376 ± 0.028 | 0.801 ± 0.009 | 0.412 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.054 ± 0.003 | - | unsupported | - | 0.045 ± 0.001 | 0.188 ± 0.013 | 0.067 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.068 ± 0.000 | - | unsupported | - | 0.060 ± 0.004 | 0.226 ± 0.009 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.212 ± 0.022 | - | unsupported | - | 0.174 ± 0.014 | 0.372 ± 0.015 | 0.203 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.323 ± 0.014 | - | unsupported | - | 0.556 ± 0.007 | 0.869 ± 0.048 | 0.419 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.095 ± 0.003 | - | unsupported | - | 0.073 ± 0.003 | 0.209 ± 0.023 | 0.065 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.117 ± 0.001 | - | unsupported | - | 0.098 ± 0.006 | 0.221 ± 0.026 | 0.106 ± 0.001 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.359 ± 0.010 | - | unsupported | - | 0.225 ± 0.012 | 0.420 ± 0.016 | 0.202 ± 0.005 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.305 ± 0.009 | - | 0.302 ± 0.010 | - | 0.194 ± 0.011 | 0.487 ± 0.129 | 0.304 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.039 ± 0.000 | - | 0.041 ± 0.000 | - | 0.073 ± 0.010 | 0.080 ± 0.014 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.048 ± 0.000 | - | 0.087 ± 0.002 | 0.105 ± 0.020 | 0.078 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.126 ± 0.001 | - | 0.127 ± 0.001 | - | 0.121 ± 0.001 | 0.172 ± 0.015 | 0.131 ± 0.004 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.138 ± 0.002 | - | 0.142 ± 0.002 | - | 0.253 ± 0.013 | 0.413 ± 0.033 | 0.283 ± 0.016 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.068 ± 0.002 | - | 0.073 ± 0.003 | - | 0.125 ± 0.004 | 0.082 ± 0.006 | 0.052 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.047 ± 0.000 | - | 0.086 ± 0.003 | - | 0.141 ± 0.002 | 0.104 ± 0.002 | 0.078 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.127 ± 0.001 | - | 0.204 ± 0.013 | - | 0.177 ± 0.002 | 0.224 ± 0.012 | 0.132 ± 0.001 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 40.391 ± 0.165 | - | 45.830 ± 0.258 | - | 63.283 ± 0.615 | 69.209 ± 0.441 | 48.415 ± 10.671 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 23.502 ± 0.142 | - | 23.799 ± 0.454 | - | 24.864 ± 0.288 | 47.980 ± 2.777 | 46.332 ± 7.990 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 22.009 ± 0.100 | - | 20.478 ± 0.697 | - | 27.035 ± 0.213 | 21.879 ± 0.163 | 20.880 ± 3.873 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 16.650 ± 0.166 | - | 11.725 ± 0.070 | - | 11.470 ± 7.627 | 14.264 ± 0.190 | 12.760 ± 12.204 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.943 ± 0.015 | - | 6.941 ± 0.006 | - | 7.945 ± 0.033 | 7.973 ± 0.051 | 7.972 ± 0.151 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 9.505 ± 0.024 | - | 9.601 ± 0.032 | - | 10.610 ± 0.514 | 11.712 ± 0.104 | 12.126 ± 0.045 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 8.371 ± 0.087 | - | 8.341 ± 0.016 | - | 8.784 ± 0.036 | 9.534 ± 0.057 | 9.122 ± 0.039 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 11.910 ± 0.037 | - | 47.786 ± 8.370 | - | 11.880 ± 0.023 | 14.244 ± 0.046 | 13.733 ± 0.040 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 15.119 ± 0.300 | - | 15.346 ± 0.126 | - | 19.343 ± 0.337 | 37.958 ± 0.162 | 13.841 ± 0.192 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 15.040 ± 0.287 | - | 15.634 ± 0.025 | - | 14.935 ± 0.084 | 32.312 ± 0.976 | 13.367 ± 0.592 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.326 ± 0.002 | 0.328 ± 0.006 | unsupported | - | 0.603 ± 0.003 | 0.748 ± 0.025 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 6.263 ± 0.028 | 6.278 ± 0.024 | unsupported | - | 8.667 ± 0.030 | 9.540 ± 0.125 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.348 ± 0.003 | 0.342 ± 0.005 | unsupported | - | 0.515 ± 0.016 | 1.203 ± 0.121 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 4.058 ± 0.602 | 4.070 ± 0.058 | unsupported | - | 5.693 ± 0.048 | 9.558 ± 0.551 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 32.242 ± 0.650 | - | 31.657 ± 0.773 | - | 42.792 ± 0.253 | 32.713 ± 0.137 | 27.514 ± 1.737 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 18.155 ± 0.213 | - | 17.379 ± 5.703 | - | 21.587 ± 0.337 | 19.876 ± 0.272 | 16.424 ± 0.425 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 15.659 ± 0.542 | 15.478 ± 0.106 | - | 9.337 ± 0.041 | 56.291 ± 0.387 | 9.602 ± 0.165 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 10.224 ± 0.086 | 10.125 ± 0.133 | - | 6.460 ± 0.163 | 54.289 ± 2.424 | 8.704 ± 0.279 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 22.069 ± 0.219 | - | 22.055 ± 0.111 | - | 33.230 ± 0.294 | 32.013 ± 0.165 | 27.194 ± 15.476 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 16.530 ± 0.204 | - | 16.344 ± 0.064 | - | 17.010 ± 0.141 | 24.521 ± 3.469 | 24.359 ± 12.011 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 1.085 ± 0.041 | - | 1.075 ± 0.219 | - | 1.303 ± 0.141 | 3.798 ± 0.058 | 2.694 ± 0.034 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.453 ± 0.060 | - | 0.451 ± 0.071 | - | 1.312 ± 0.123 | 2.730 ± 0.873 | 2.689 ± 0.027 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 16.627 ± 0.277 | - | 16.628 ± 0.390 | - | 20.872 ± 0.085 | 19.692 ± 0.121 | 19.211 ± 0.643 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 18.388 ± 0.079 | - | 18.487 ± 0.282 | - | 16.417 ± 0.110 | 19.583 ± 1.043 | 20.516 ± 6.007 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 16.126 ± 0.163 | - | 16.205 ± 0.044 | - | 20.908 ± 0.524 | 20.042 ± 0.254 | 19.305 ± 0.316 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 18.436 ± 0.256 | - | 18.761 ± 0.405 | - | 16.519 ± 0.276 | 20.559 ± 1.059 | 20.031 ± 5.594 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 0.982 ± 0.004 | 0.980 ± 0.011 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 20.946 ± 1.240 | 21.436 ± 0.458 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 1.094 ± 0.002 | 1.121 ± 0.008 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 14.495 ± 0.349 | 13.403 ± 1.243 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 0.984 ± 0.013 | 0.977 ± 0.002 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 21.402 ± 0.303 | 22.915 ± 0.248 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 1.097 ± 0.009 | 1.118 ± 0.003 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 13.778 ± 0.431 | 13.961 ± 1.107 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 22.175 ± 0.076 | - | 19.315 ± 0.195 | - | 27.019 ± 0.232 | 21.986 ± 0.283 | 20.821 ± 0.634 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 16.486 ± 0.111 | - | 11.238 ± 0.053 | - | 11.427 ± 0.216 | 14.242 ± 0.250 | 12.407 ± 0.280 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 52.884 ± 0.638 | 52.978 ± 0.918 | - | 61.970 ± 0.613 | 62.692 ± 0.175 | 62.662 ± 1.029 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 53.612 ± 0.632 | 53.233 ± 0.422 | - | 38.950 ± 0.242 | 55.187 ± 0.626 | 53.574 ± 16.696 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 34.791 ± 0.259 | - | 35.238 ± 0.249 | - | 29.998 ± 0.114 | 127.733 ± 2.536 | 29.185 ± 1.915 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 50.690 ± 3.717 | - | 21.662 ± 29.946 | - | 25.037 ± 3.967 | 117.380 ± 11.229 | 19.797 ± 0.202 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.139 ± 0.000 | 0.139 ± 0.002 | 0.140 ± 0.001 | 1 | 0.098 ± 0.019 | 0.036 ± 0.004 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 2.212 ± 0.012 | 2.217 ± 0.010 | 2.219 ± 0.013 | 1 | 2.413 ± 0.028 | 2.024 ± 0.579 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.080 ± 0.000 | 0.081 ± 0.000 | 0.083 ± 0.001 | 1 | 0.076 ± 0.004 | 0.053 ± 0.019 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 0.909 ± 0.007 | 0.911 ± 0.020 | 0.914 ± 0.004 | 1 | 0.981 ± 0.007 | 0.975 ± 0.431 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.078 ± 0.000 | 0.079 ± 0.000 | 0.079 ± 0.000 | 1 | 0.065 ± 0.001 | 0.227 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.244 ± 0.009 | 1.256 ± 0.009 | 1.252 ± 0.001 | 1 | 1.824 ± 0.013 | 2.613 ± 0.008 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.047 ± 0.000 | 0.048 ± 0.001 | 0.050 ± 0.000 | 1 | 0.079 ± 0.023 | 0.157 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 0.571 ± 0.001 | 0.570 ± 0.002 | 0.578 ± 0.002 | 1 | 0.707 ± 0.009 | 1.100 ± 0.073 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.196 ± 0.000 | 0.197 ± 0.001 | 0.197 ± 0.001 | 1 | 0.225 ± 0.000 | 0.204 ± 0.002 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 3.134 ± 0.005 | 3.134 ± 0.005 | 3.138 ± 0.006 | 1 | 4.410 ± 0.027 | 1.812 ± 0.021 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.086 ± 0.002 | 0.086 ± 0.000 | 0.089 ± 0.000 | 1 | 0.107 ± 0.002 | 0.140 ± 0.006 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 1.194 ± 0.030 | 1.189 ± 0.101 | 1.200 ± 0.006 | 1 | 1.502 ± 0.046 | 0.972 ± 0.019 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.044 ± 0.000 | 0.044 ± 0.000 | 0.130 ± 0.002 | 11 | 0.100 ± 0.000 | 0.179 ± 0.002 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.476 ± 0.006 | 0.477 ± 0.005 | 0.719 ± 0.040 | 11 | 0.897 ± 0.007 | 1.838 ± 0.026 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.048 ± 0.001 | 0.048 ± 0.000 | 0.200 ± 0.001 | 11 | 0.067 ± 0.002 | 0.179 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.187 ± 0.003 | 0.206 ± 0.134 | 0.630 ± 0.017 | 11 | 0.658 ± 0.015 | 1.449 ± 0.182 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.031 ± 0.003 | 0.031 ± 0.001 | 0.067 ± 0.003 | 11 | 0.150 ± 0.001 | 0.178 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.555 ± 0.020 | 0.560 ± 0.026 | 0.655 ± 0.008 | 11 | 1.601 ± 0.015 | 1.991 ± 0.024 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.048 ± 0.007 | 0.047 ± 0.005 | 0.150 ± 0.003 | 11 | 0.159 ± 0.001 | 0.178 ± 0.003 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.313 ± 0.006 | 0.322 ± 0.031 | 0.474 ± 0.053 | 11 | 1.924 ± 0.097 | 1.557 ± 0.029 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.115 ± 0.000 | 0.114 ± 0.010 | 0.195 ± 0.011 | 10 | 0.076 ± 0.001 | 0.225 ± 0.020 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.358 ± 0.006 | 1.354 ± 0.004 | 1.593 ± 0.260 | 10 | 1.250 ± 0.054 | 2.305 ± 0.011 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.068 ± 0.000 | 0.068 ± 0.001 | 0.255 ± 0.006 | 10 | 0.063 ± 0.001 | 0.209 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.635 ± 0.002 | 0.634 ± 0.008 | 1.026 ± 0.159 | 10 | 0.761 ± 0.010 | 1.388 ± 0.015 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.087 ± 0.001 | 0.087 ± 0.001 | 0.135 ± 0.001 | 10 | 0.077 ± 0.001 | 0.231 ± 0.015 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.423 ± 0.019 | 1.440 ± 0.022 | 1.723 ± 0.047 | 10 | 1.585 ± 0.059 | 2.355 ± 0.022 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.063 ± 0.002 | 0.066 ± 0.001 | 0.220 ± 0.012 | 10 | 0.124 ± 0.001 | 0.200 ± 0.002 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.721 ± 0.010 | 0.730 ± 0.013 | 1.028 ± 0.024 | 10 | 1.124 ± 0.092 | 1.330 ± 0.013 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.203 ± 0.001 | 0.203 ± 0.002 | 0.240 ± 0.008 | 13 | unsupported | 0.245 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.908 ± 0.048 | 2.900 ± 0.012 | 2.022 ± 0.092 | 13 | unsupported | 3.208 ± 0.062 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.114 ± 0.002 | 0.113 ± 0.007 | 0.322 ± 0.031 | 13 | unsupported | 0.241 ± 0.009 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.436 ± 0.014 | 1.431 ± 0.009 | 1.508 ± 0.115 | 13 | unsupported | 1.822 ± 0.077 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.182 ± 0.001 | 0.183 ± 0.003 | 0.173 ± 0.006 | 13 | unsupported | 0.228 ± 0.002 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.921 ± 0.018 | 2.915 ± 0.024 | 2.156 ± 0.159 | 13 | unsupported | 3.204 ± 0.039 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.116 ± 0.001 | 0.116 ± 0.000 | 0.296 ± 0.012 | 13 | unsupported | 0.221 ± 0.004 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.529 ± 0.004 | 1.532 ± 0.149 | 1.375 ± 0.093 | 13 | unsupported | 1.911 ± 0.219 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.017 ± 0.000 | 0.017 ± 0.000 | 0.018 ± 0.003 | 3 | 0.013 ± 0.000 | 0.065 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.094 ± 0.003 | 0.096 ± 0.003 | 0.093 ± 0.005 | 3 | 0.091 ± 0.004 | 0.219 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.031 ± 0.002 | 0.032 ± 0.011 | 0.034 ± 0.001 | 3 | 0.015 ± 0.000 | 0.037 ± 0.000 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.112 ± 0.005 | 0.112 ± 0.005 | 0.091 ± 0.016 | 3 | 0.095 ± 0.002 | 0.155 ± 0.018 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.012 ± 0.000 | 0.012 ± 0.000 | 0.013 ± 0.002 | 3 | 0.016 ± 0.000 | 0.064 ± 0.001 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.107 ± 0.004 | 0.100 ± 0.008 | 0.107 ± 0.003 | 3 | 0.420 ± 0.003 | 0.281 ± 0.003 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.028 ± 0.000 | 0.029 ± 0.002 | 0.030 ± 0.001 | 3 | 0.016 ± 0.000 | 0.037 ± 0.002 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.089 ± 0.013 | 0.093 ± 0.009 | 0.086 ± 0.005 | 3 | 0.112 ± 0.013 | 0.251 ± 0.018 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.027 ± 0.001 | 0.027 ± 0.001 | 0.066 ± 0.000 | 7 | 0.042 ± 0.003 | 0.165 ± 0.010 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.290 ± 0.004 | 0.296 ± 0.003 | 0.389 ± 0.027 | 7 | 0.543 ± 0.017 | 1.667 ± 0.013 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.035 ± 0.000 | 0.035 ± 0.001 | 0.106 ± 0.002 | 7 | 0.091 ± 0.001 | 0.159 ± 0.015 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.127 ± 0.016 | 0.125 ± 0.021 | 0.353 ± 0.016 | 7 | 0.610 ± 0.062 | 1.024 ± 0.054 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.020 ± 0.003 | 0.018 ± 0.005 | 0.037 ± 0.001 | 7 | 0.093 ± 0.002 | 0.177 ± 0.024 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.364 ± 0.041 | 0.377 ± 0.044 | 0.364 ± 0.024 | 7 | 1.303 ± 0.072 | 1.654 ± 0.019 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.035 ± 0.009 | 0.034 ± 0.006 | 0.078 ± 0.002 | 7 | 0.219 ± 0.003 | 0.160 ± 0.004 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.207 ± 0.006 | 0.215 ± 0.046 | 0.240 ± 0.049 | 7 | 2.824 ± 0.058 | 1.116 ± 0.091 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.054 ± 0.001 | 0.055 ± 0.000 | 0.056 ± 0.000 | 1 | 0.062 ± 0.000 | 0.191 ± 0.023 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.854 ± 0.003 | 0.876 ± 0.004 | 0.872 ± 0.004 | 1 | 1.767 ± 0.013 | 1.736 ± 0.029 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.036 ± 0.000 | 0.036 ± 0.000 | 0.039 ± 0.001 | 1 | 0.094 ± 0.001 | 0.133 ± 0.004 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.398 ± 0.004 | 0.399 ± 0.002 | 0.407 ± 0.005 | 1 | 0.675 ± 0.008 | 0.934 ± 0.011 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.056 ± 0.000 | 0.056 ± 0.000 | 0.057 ± 0.000 | 1 | 0.064 ± 0.000 | 0.171 ± 0.003 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.884 ± 0.008 | 0.904 ± 0.003 | 0.902 ± 0.005 | 1 | 1.816 ± 0.242 | 1.732 ± 0.012 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.037 ± 0.001 | 0.038 ± 0.000 | 0.040 ± 0.000 | 1 | 0.098 ± 0.002 | 0.133 ± 0.006 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.415 ± 0.002 | 0.416 ± 0.506 | 0.424 ± 0.046 | 1 | 0.724 ± 0.008 | 0.935 ± 0.010 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.062 ± 0.001 | 0.061 ± 0.000 | 0.201 ± 0.008 | 9 | 0.080 ± 0.000 | 0.214 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.918 ± 0.004 | 0.915 ± 0.013 | 1.629 ± 0.043 | 9 | 1.217 ± 0.007 | 2.152 ± 0.026 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.045 ± 0.000 | 0.045 ± 0.000 | 0.249 ± 0.001 | 9 | 0.061 ± 0.001 | 0.205 ± 0.003 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.445 ± 0.004 | 0.431 ± 0.005 | 1.075 ± 0.018 | 9 | 0.480 ± 0.004 | 1.276 ± 0.027 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.067 ± 0.001 | 0.065 ± 0.001 | 0.137 ± 0.003 | 9 | 0.160 ± 0.000 | 0.224 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.135 ± 0.025 | 1.097 ± 0.014 | 1.706 ± 0.053 | 9 | 3.760 ± 0.037 | 2.259 ± 0.229 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.053 ± 0.006 | 0.052 ± 0.001 | 0.214 ± 0.002 | 9 | 0.138 ± 0.001 | 0.191 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.568 ± 0.009 | 0.573 ± 0.033 | 1.020 ± 0.047 | 9 | 1.384 ± 0.057 | 1.524 ± 0.325 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.191 ± 0.000 | 0.192 ± 0.006 | 0.192 ± 0.002 | 1 | 0.217 ± 0.001 | 0.318 ± 0.022 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 3.052 ± 0.007 | 3.056 ± 0.015 | 3.054 ± 0.006 | 1 | 4.280 ± 0.023 | 3.971 ± 0.030 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.085 ± 0.001 | 0.085 ± 0.001 | 0.088 ± 0.001 | 1 | 0.200 ± 0.005 | 0.209 ± 0.001 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 1.172 ± 0.001 | 1.175 ± 0.053 | 1.177 ± 0.043 | 1 | 1.532 ± 0.020 | 2.027 ± 0.020 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.740 ± 0.024 | 0.749 ± 0.009 | 0.740 ± 0.004 | 43 | 0.259 ± 0.001 | 0.210 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 12.183 ± 0.411 | 12.413 ± 0.157 | 12.243 ± 0.167 | 49 | 5.345 ± 0.045 | 2.256 ± 0.442 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.943 ± 0.042 | 0.925 ± 0.009 | 0.897 ± 0.094 | 43 | 0.224 ± 0.005 | 0.167 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 7.485 ± 0.182 | 7.334 ± 0.202 | 7.372 ± 0.815 | 49 | 2.360 ± 0.022 | 1.213 ± 0.323 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.736 ± 0.002 | 0.765 ± 0.008 | 0.743 ± 0.016 | 43 | 0.427 ± 0.001 | 0.322 ± 0.004 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 18.393 ± 0.142 | 15.054 ± 0.262 | 18.781 ± 0.172 | 49 | 10.022 ± 0.045 | 3.400 ± 0.066 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.896 ± 0.004 | 0.928 ± 0.091 | 0.891 ± 0.002 | 43 | 0.344 ± 0.005 | 0.215 ± 0.018 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 9.350 ± 0.112 | 9.088 ± 0.182 | 9.427 ± 1.302 | 49 | 3.115 ± 0.028 | 1.853 ± 0.028 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 27.590 ± 0.532 | - | unsupported | - | 25.885 ± 0.340 | - | 30.398 ± 0.302 | 37.433 ± 0.183 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 20.394 ± 0.500 | - | unsupported | - | 21.067 ± 0.177 | - | 31.435 ± 0.201 | 20.721 ± 0.872 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 21.631 ± 0.265 | - | unsupported | - | 26.180 ± 0.453 | - | 18.432 ± 0.244 | 19.965 ± 0.400 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 14.435 ± 0.605 | - | unsupported | - | 14.782 ± 0.342 | - | 18.548 ± 0.218 | 14.722 ± 0.379 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 13.658 ± 0.293 | - | unsupported | - | 21.580 ± 0.417 | - | 13.622 ± 0.185 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 14.223 ± 0.138 | - | unsupported | - | 14.659 ± 0.821 | - | 13.762 ± 0.187 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 27.541 ± 0.066 | - | unsupported | - | 26.049 ± 0.337 | - | 30.622 ± 0.378 | 37.195 ± 0.310 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 20.865 ± 0.547 | - | unsupported | - | 21.685 ± 0.484 | - | 29.030 ± 0.468 | 20.558 ± 0.213 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 48.654 ± 0.392 | - | unsupported | - | 50.555 ± 0.755 | - | 48.307 ± 0.148 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 22.920 ± 0.105 | - | unsupported | - | 25.011 ± 0.087 | - | 23.556 ± 0.107 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 48.763 ± 0.298 | - | unsupported | - | 50.403 ± 0.463 | - | 47.841 ± 0.123 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 23.008 ± 0.210 | - | unsupported | - | 24.913 ± 0.113 | - | 23.421 ± 0.152 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 27.552 ± 0.224 | - | unsupported | - | 27.068 ± 0.229 | - | 30.399 ± 0.348 | 37.511 ± 0.504 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 20.217 ± 0.212 | - | unsupported | - | 21.534 ± 0.412 | - | 31.629 ± 0.349 | 21.041 ± 0.082 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 21.498 ± 0.264 | - | unsupported | - | 21.117 ± 0.258 | - | 24.561 ± 0.255 | 26.931 ± 0.207 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 14.438 ± 0.101 | - | unsupported | - | 14.630 ± 0.746 | - | 25.575 ± 0.249 | 14.773 ± 0.386 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.537 ± 0.002 | unsupported | unsupported | - | 0.900 ± 0.011 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 9.074 ± 0.090 | unsupported | unsupported | - | 12.702 ± 0.040 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 0.556 ± 0.001 | unsupported | unsupported | - | 0.615 ± 0.004 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 5.993 ± 0.040 | unsupported | unsupported | - | 6.737 ± 0.125 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 27.597 ± 0.122 | - | unsupported | - | 26.297 ± 0.690 | - | 30.632 ± 0.170 | 37.765 ± 0.311 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 20.281 ± 0.171 | - | unsupported | - | 21.418 ± 0.355 | - | 31.549 ± 0.531 | 20.857 ± 0.480 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 110.797 ± 2.629 | - | 0.001 ± 0.000 | - | 105.898 ± 0.261 | 108.184 ± 1.722 | 132.549 ± 3.753 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 43.521 ± 0.167 | - | 0.002 ± 0.000 | - | 35.157 ± 0.839 | 55.080 ± 0.469 | 130.572 ± 17.903 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 65.956 ± 1.436 | - | 67.083 ± 1.448 | - | 66.196 ± 1.487 | 69.480 ± 0.358 | 76.590 ± 0.583 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 23.267 ± 1.326 | - | 22.548 ± 0.482 | - | 22.888 ± 0.471 | 35.653 ± 1.906 | 76.077 ± 4.044 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 214.604 ± 0.779 | - | 214.671 ± 0.813 | - | 213.456 ± 6.682 | 218.314 ± 1.207 | 248.886 ± 4.663 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 72.812 ± 1.717 | - | 72.721 ± 1.267 | - | 69.873 ± 0.695 | 110.316 ± 0.267 | 245.342 ± 4.915 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 60.964 ± 1.134 | - | 60.435 ± 2.066 | - | 69.741 ± 2.000 | 68.204 ± 1.030 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 20.251 ± 0.673 | - | 20.134 ± 0.575 | - | 24.107 ± 0.221 | 40.386 ± 0.393 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 133.907 ± 3.918 | - | 0.001 ± 0.000 | - | 121.392 ± 1.682 | 119.792 ± 0.918 | 153.025 ± 11.795 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 41.011 ± 0.732 | - | 0.002 ± 0.000 | - | 40.123 ± 0.903 | 49.877 ± 6.843 | 152.750 ± 2.778 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 85.631 ± 1.078 | - | 0.001 ± 0.000 | - | 76.687 ± 0.798 | 81.868 ± 0.500 | 215.031 ± 13.274 | 127.566 ± 1.927 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 28.840 ± 1.131 | - | 0.002 ± 0.000 | - | 75.587 ± 0.419 | 42.374 ± 0.397 | 211.921 ± 1.098 | 67.706 ± 2.588 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 58.819 ± 1.095 | - | 58.706 ± 0.519 | - | 64.248 ± 1.167 | 63.607 ± 1.268 | 80.810 ± 0.936 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 20.922 ± 0.268 | - | 21.104 ± 0.263 | - | 22.964 ± 5.773 | 33.429 ± 1.138 | 78.444 ± 2.606 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 58.184 ± 0.622 | - | 58.125 ± 0.494 | - | 62.229 ± 0.884 | 63.051 ± 0.493 | 81.049 ± 2.518 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 20.432 ± 0.203 | - | 20.343 ± 0.238 | - | 22.289 ± 0.232 | 32.512 ± 0.604 | 80.142 ± 5.920 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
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
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `layer_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 11 | 11 | 11 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `log_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 10 | 10 | 10 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `masked_softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 13 | 13 | 13 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `reduce_mean_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 3 | 3 | 3 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `rms_norm_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 7 | 7 | 7 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `sigmoid` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `silu` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 1 | 1 | 1 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_contiguous_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 1 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `1024x64` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
| cpu/neural_public_api | `softmax_strided_axis` | f32 | 4 | `4096x256` | tenferro-rs trace mode (ms) | 9 | 9 | 9 | 0 (0) | 0 | 0 |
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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.077557 | 504847.31 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 5.562396 | 347649.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.622818 | 351426.12 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.651171 | 353198.19 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.726484 | 170405.25 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.767541 | 172971.31 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.168236 | 510514.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.960680 | 310042.50 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 4.995535 | 312220.94 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 5.733456 | 358341.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.669698 | 166856.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.703251 | 168953.19 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 19.797725 | 1237357.81 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 17.847678 | 1115479.88 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 5.838368 | 364898.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 6.032772 | 377048.25 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 21.854583 | 1365911.44 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 19.409459 | 1213091.19 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 9.518124 | 594882.75 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 10.043896 | 627743.50 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 11.967809 | 747988.06 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 9.647240 | 602952.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.211416 | 325713.50 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.248365 | 328022.81 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 152.640852 | 9540053.25 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 138.678403 | 8667400.19 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 100.206405 | 6262900.31 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 100.455200 | 6278450.00 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 19.241865 | 1202616.56 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 8.247488 | 515468.00 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 5.566340 | 347896.25 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 5.478165 | 342385.31 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 152.926730 | 9557920.62 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 91.082303 | 5692643.94 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 64.921168 | 4057573.00 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 65.117696 | 4069856.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.716142 | 982258.88 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.677580 | 979848.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 335.137116 | 20946069.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 342.978033 | 21436127.06 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.500427 | 1093776.69 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.929930 | 1120620.62 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 231.918066 | 14494879.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 214.444067 | 13402754.19 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 15.741108 | 983819.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 15.638206 | 977387.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 342.435599 | 21402224.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 366.642669 | 22915166.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 17.554920 | 1097182.50 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 17.890436 | 1118152.25 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 220.451952 | 13778247.00 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 223.378334 | 13961145.88 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.299611 | 35931.42 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.282237 | 98159.95 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.871679 | 138619.98 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.895763 | 138996.30 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.973208 | 140206.38 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 16.194347 | 2024293.38 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.301472 | 2412684.00 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 17.693580 | 2211697.50 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 17.732283 | 2216535.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.751960 | 2218995.00 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.387233 | 52925.52 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.877489 | 76210.77 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.151566 | 80493.22 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.157416 | 80584.62 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.299412 | 82803.31 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.799419 | 974927.38 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 7.847178 | 980897.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 7.269764 | 908720.50 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.290954 | 911369.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 7.309369 | 913671.12 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.514465 | 226788.52 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.171590 | 65181.09 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.997885 | 78091.95 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.056455 | 79007.11 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.086431 | 79475.48 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 20.906563 | 2613320.38 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.595171 | 1824396.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.950404 | 1243800.50 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.050210 | 1256276.25 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.012901 | 1251612.62 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.034218 | 156784.66 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.055282 | 78988.78 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.003582 | 46930.97 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.054006 | 47718.84 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.190612 | 49853.31 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.796415 | 1099551.88 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.655586 | 706948.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.570030 | 571253.75 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.561805 | 570225.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 4.626656 | 578332.00 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.038470 | 203726.09 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 14.427327 | 225426.98 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.545869 | 196029.20 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.597204 | 196831.31 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.610559 | 197039.98 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.497455 | 1812181.88 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.279639 | 4409954.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 25.071675 | 3133959.38 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 25.071925 | 3133990.62 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 25.100540 | 3137567.50 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.982689 | 140354.52 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.821488 | 106585.75 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.498724 | 85917.56 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.528059 | 86375.92 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.683730 | 88808.28 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.776594 | 972074.25 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.015340 | 1501917.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.548502 | 1193562.75 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.510632 | 1188829.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.597674 | 1199709.25 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.462343 | 179099.11 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.405407 | 100084.48 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.808200 | 43878.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 2.813320 | 43958.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.321118 | 130017.47 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 14.707789 | 1838473.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 7.175317 | 896914.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.807107 | 475888.38 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.813229 | 476653.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.755600 | 719450.00 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.452651 | 178947.67 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.274009 | 66781.39 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.070156 | 47971.19 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.092087 | 48313.86 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 12.796500 | 199945.31 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.590682 | 1448835.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.266628 | 658328.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.497077 | 187134.62 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.649132 | 206141.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.038866 | 629858.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.375191 | 177737.36 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.606033 | 150094.27 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.959073 | 30610.52 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.968080 | 30751.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.291995 | 67062.42 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 15.924532 | 1990566.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.811686 | 1601460.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.436494 | 554561.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.482700 | 560337.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.236530 | 654566.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.381809 | 177840.77 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 10.206935 | 159483.36 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.085154 | 48205.53 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.022277 | 47223.08 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.587844 | 149810.06 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.453849 | 1556731.12 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.395502 | 1924437.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.500813 | 312601.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 2.574351 | 321793.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.792777 | 474097.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.415532 | 225242.69 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.872961 | 76140.02 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 7.329305 | 114520.39 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 7.307924 | 114186.31 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.477100 | 194954.69 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.441677 | 2305209.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.002353 | 1250294.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.862309 | 1357788.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.830099 | 1353762.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.742233 | 1592779.12 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.380678 | 209073.09 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.004556 | 62571.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.356600 | 68071.88 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.359947 | 68124.17 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 16.292982 | 254577.84 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.104620 | 1388077.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 6.089558 | 761194.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.076025 | 634503.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.075625 | 634453.12 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.209401 | 1026175.12 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.795087 | 231173.23 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.959794 | 77496.78 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.574323 | 87098.80 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.554997 | 86796.83 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.634715 | 134917.42 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.839641 | 2354955.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 12.677906 | 1584738.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 11.383463 | 1422932.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 11.519687 | 1439960.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.787006 | 1723375.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.802243 | 200035.05 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 7.937797 | 124028.08 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 4.063643 | 63494.42 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.213744 | 65839.75 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 14.092501 | 220195.33 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.641663 | 1330207.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 8.995648 | 1124456.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.770152 | 721269.00 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.843259 | 730407.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.223347 | 1027918.38 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 15.706137 | 245408.39 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.967697 | 202620.27 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 13.008063 | 203250.98 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 15.377302 | 240270.34 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.661972 | 3207746.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.267332 | 2908416.50 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.196069 | 2899508.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 16.176224 | 2022028.00 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.415235 | 240863.05 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.295802 | 113996.91 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.263121 | 113486.27 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 20.589691 | 321713.92 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.572941 | 1821617.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 11.487295 | 1435911.88 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 11.451779 | 1431472.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 12.061919 | 1507739.88 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.562466 | 227538.53 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.663428 | 182241.06 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.721747 | 183152.30 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.087251 | 173238.30 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 25.633715 | 3204214.38 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 23.370886 | 2921360.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 23.317393 | 2914674.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 17.249077 | 2156134.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.118893 | 220607.70 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.397692 | 115588.94 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.412430 | 115819.22 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 18.969524 | 296398.81 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 15.288682 | 1911085.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 12.231967 | 1528995.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.256332 | 1532041.50 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 10.996438 | 1374554.75 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.139975 | 64687.11 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.808883 | 12638.80 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.072255 | 16753.98 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.102741 | 17230.33 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.145963 | 17905.67 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.753497 | 219187.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.727591 | 90948.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.752928 | 94116.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.768156 | 96019.50 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.743209 | 92901.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.399110 | 37486.09 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 0.936924 | 14639.44 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.966665 | 30729.14 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.076931 | 32452.05 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.203717 | 34433.08 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.238521 | 154815.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.760914 | 95114.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.896535 | 112066.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.895153 | 111894.12 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.729413 | 91176.62 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.067550 | 63555.47 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.033282 | 16145.03 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.746656 | 11666.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.795387 | 12427.92 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.851131 | 13298.92 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 2.244294 | 280536.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 3.357869 | 419733.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.857964 | 107245.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.796729 | 99591.12 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.856312 | 107039.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 2.366198 | 36971.84 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 1.018306 | 15911.03 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.783352 | 27864.88 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.835910 | 28686.09 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.935958 | 30249.34 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.010868 | 251358.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.896939 | 112117.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.714676 | 89334.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.743880 | 92985.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 0.691683 | 86460.38 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.579633 | 165306.77 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 2.669181 | 41705.95 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.708024 | 26687.88 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.705418 | 26647.16 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.245568 | 66337.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.333061 | 1666632.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.340837 | 542604.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.316831 | 289603.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.367306 | 295913.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 3.112429 | 389053.62 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.170717 | 158917.45 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 5.833869 | 91154.20 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.210180 | 34534.06 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.231679 | 34869.98 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.802270 | 106285.47 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.189117 | 1023639.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.879702 | 609962.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.016810 | 127101.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 0.999939 | 124992.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.823316 | 352914.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.338814 | 177168.97 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.968811 | 93262.67 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.262921 | 19733.14 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.177852 | 18403.94 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.387153 | 37299.27 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.235029 | 1654378.62 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.427568 | 1303446.00 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.911033 | 363879.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.013654 | 376706.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.915972 | 364496.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.223957 | 159749.33 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.001478 | 218773.09 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.212323 | 34567.55 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.199760 | 34371.25 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.011344 | 78302.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.924993 | 1115624.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 22.591807 | 2823975.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.656114 | 207014.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.722058 | 215257.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.922573 | 240321.62 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 12.243817 | 191309.64 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.938795 | 61543.67 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.453808 | 53965.75 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.488633 | 54509.89 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.562521 | 55664.39 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.887515 | 1735939.38 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.133548 | 1766693.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.829048 | 853631.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.010056 | 876257.00 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.976603 | 872075.38 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.522416 | 133162.75 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.014077 | 93969.95 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.325715 | 36339.30 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.327108 | 36361.06 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.515450 | 39303.91 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.470643 | 933830.38 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.403394 | 675424.25 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.182557 | 397819.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.193448 | 399181.00 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.255523 | 406940.38 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 10.921289 | 170645.14 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.085659 | 63838.42 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.573562 | 55836.91 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.583080 | 55985.62 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.664231 | 57253.61 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 13.859753 | 1732469.12 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.530691 | 1816336.38 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.072724 | 884090.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.235367 | 904420.88 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 7.213616 | 901702.00 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 8.500369 | 132818.27 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.291707 | 98307.92 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.375538 | 37117.78 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.458323 | 38411.30 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.563259 | 40050.92 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.478437 | 934804.62 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 5.789987 | 723748.38 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.321337 | 415167.12 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.325965 | 415745.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.391688 | 423961.00 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.667454 | 213553.97 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.144589 | 80384.20 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.976615 | 62134.61 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.911954 | 61124.28 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.847812 | 200747.06 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.215705 | 2151963.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.734753 | 1216844.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 7.347226 | 918403.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 7.316229 | 914528.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.029581 | 1628697.62 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.099788 | 204684.19 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.876215 | 60565.86 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.903906 | 45373.53 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 2.896612 | 45259.56 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 15.923573 | 248805.83 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.211287 | 1276410.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.841560 | 480195.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 3.557497 | 444687.12 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.445327 | 430665.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.601613 | 1075201.62 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 14.319410 | 223740.78 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 10.246891 | 160107.67 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.272458 | 66757.16 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.131706 | 64557.91 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.776490 | 137132.66 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.075764 | 2259470.50 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 30.077711 | 3759713.88 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.076640 | 1134580.00 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 8.776890 | 1097111.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.647966 | 1705995.75 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.241662 | 191275.97 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.861977 | 138468.39 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 3.387429 | 52928.58 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 3.297071 | 51516.73 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 13.711880 | 214248.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 12.191199 | 1523899.88 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.071904 | 1383988.00 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 4.543129 | 567891.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.586210 | 573276.25 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.159688 | 1019961.00 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.358670 | 318104.22 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.860377 | 216568.39 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 12.242992 | 191296.75 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 12.279079 | 191860.61 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 12.311320 | 192364.38 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 31.767042 | 3970880.25 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 34.241238 | 4280154.75 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 24.412383 | 3051547.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 24.450023 | 3056252.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 24.429755 | 3053719.38 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.388001 | 209187.52 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.772217 | 199565.89 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.417472 | 84648.00 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.456475 | 85257.42 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.632314 | 88004.91 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.213211 | 2026651.38 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.259597 | 1532449.62 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.376441 | 1172055.12 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 9.397340 | 1174667.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 9.413741 | 1176717.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 13.418238 | 209659.97 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 16.605992 | 259468.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.362471 | 740038.61 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 47.935983 | 748999.73 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 47.362682 | 740041.91 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 18.045572 | 2255696.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 42.762519 | 5345314.88 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 97.464844 | 12183105.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 99.303593 | 12412949.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 97.942498 | 12242812.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.689560 | 167024.38 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.349209 | 224206.39 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 60.383885 | 943498.20 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 59.220871 | 925326.11 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 57.405199 | 896956.23 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.704618 | 1213077.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.883027 | 2360378.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 59.877338 | 7484667.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 58.668508 | 7333563.50 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 58.976884 | 7372110.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.591805 | 321746.95 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 27.319575 | 426868.36 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 47.114758 | 736168.09 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 48.966460 | 765100.94 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 47.532189 | 742690.45 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 27.196673 | 3399584.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 80.177640 | 10022205.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 147.146016 | 18393252.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 120.433385 | 15054173.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 150.250651 | 18781331.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.749590 | 214837.34 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 21.989429 | 343584.83 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 57.316203 | 895565.67 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 59.419061 | 928422.83 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 56.995192 | 890549.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 14.820394 | 1852549.25 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 24.920788 | 3115098.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 74.797397 | 9349674.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 72.704601 | 9088075.12 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 75.416765 | 9427095.62 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 14.393363 | 899585.19 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.590597 | 536912.31 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 203.226512 | 12701657.00 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 145.182005 | 9073875.31 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 9.839287 | 614955.44 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 8.900360 | 556272.50 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 107.794955 | 6737184.69 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 95.889567 | 5993097.94 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.022823 | 1426.44 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002995 | 187.19 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.023064 | 1441.50 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.002554 | 159.62 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000120 | 7.50 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.020899 | 1306.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.006813 | 425.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000511 | 31.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.021580 | 1348.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.007544 | 471.50 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000131 | 8.19 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.022302 | 1393.88 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.006342 | 396.38 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000180 | 11.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.022141 | 1383.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.006773 | 423.31 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000100 | 6.25 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.020188 | 1261.75 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.002996 | 187.25 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000101 | 6.31 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.020098 | 1256.12 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003065 | 191.56 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/norm_fro` (c64, threads=1, shape=`2048x1536`): `tenferro-direct` is 10.8x faster than the slowest successful cell (`pytorch-cpu`, 24.197 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/norm_fro` (c64, threads=4, shape=`2048x1536`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`pytorch-cpu`, 11.277 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `pytorch-cpu` is 22.9x faster than the slowest successful cell (`julia-base`, 7.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-direct` is 21.8x faster than the slowest successful cell (`julia-base`, 7.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/concatenate` (f64, threads=4, shape=`1048576+1048576`): `tenferro-trace` is 21.2x faster than the slowest successful cell (`julia-base`, 7.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `jax-cpu` is 12.3x faster than the slowest successful cell (`julia-base`, 7.378 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `pytorch-cpu` is 21.2x faster than the slowest successful cell (`julia-base`, 7.378 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-direct` is 20.3x faster than the slowest successful cell (`julia-base`, 7.378 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_slice` (f64, threads=4, shape=`4194304 -> 2097152`): `tenferro-trace` is 20.0x faster than the slowest successful cell (`julia-base`, 7.378 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 11.3x faster than the slowest successful cell (`julia-base`, 6.598 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/dynamic_update_slice` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 12.2x faster than the slowest successful cell (`julia-base`, 6.598 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `jax-cpu` is 15.5x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `pytorch-cpu` is 24.7x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-direct` is 24.3x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/reverse` (f64, threads=4, shape=`2097152`): `tenferro-trace` is 23.7x faster than the slowest successful cell (`julia-base`, 8.036 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 6461.1x faster than the slowest successful cell (`julia-base`, 8.865 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `pytorch-cpu` is 13.0x faster than the slowest successful cell (`julia-base`, 8.955 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-direct` is 13.0x faster than the slowest successful cell (`julia-base`, 8.955 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 4157.2x faster than the slowest successful cell (`julia-base`, 8.955 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.042 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x8x8`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`jax-cpu`, 0.015 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 19.9x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`jax-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigh` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.059 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`jax-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 12.0x faster than the slowest successful cell (`jax-cpu`, 0.024 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-direct` is 13.6x faster than the slowest successful cell (`pytorch-cpu`, 2.824 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-eager` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 2.824 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`4096x256`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`pytorch-cpu`, 2.824 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 95841.8x faster than the slowest successful cell (`julia-base`, 132.549 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 62956.5x faster than the slowest successful cell (`julia-base`, 130.572 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 111534.3x faster than the slowest successful cell (`julia-base`, 153.025 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 73685.5x faster than the slowest successful cell (`julia-base`, 152.750 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 167600.2x faster than the slowest successful cell (`julia-base`, 215.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 113752.4x faster than the slowest successful cell (`julia-base`, 211.921 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 163.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 42.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 174.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 125.8x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 210.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 209.3x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 12222.3 GB/s at 0.001 ms. The conservative physical lower bound is 0.168 ms, so the cell is 122.2x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 7785.1 GB/s at 0.002 ms. The conservative physical lower bound is 0.042 ms, so the cell is 19.5x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 194096.5 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1941.0x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 129428.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 323.6x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 195652.7 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 1956.5x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 129491.3 GB/s at 0.002 ms. The conservative physical lower bound is 0.671 ms, so the cell is 323.7x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 104612.4 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1046.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 72043.9 GB/s at 0.002 ms. The conservative physical lower bound is 0.336 ms, so the cell is 180.1x faster than the bound.
