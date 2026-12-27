# CPU Public API Benchmark Results

- Suite: `cpu/public_api`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/public_api.yaml`
- Run metadata: `data/results/mac-cpu/cpu/public_api/20261227_181627/run.yaml`
- Timestamp: `2026-12-27T18:16:27.890270+00:00`

Latest run: `./scripts/run_cpu_public_api.sh 1 4`.

- Public API coverage manifest: `benchmarks/cpu/public_api_coverage.yaml`

This file is generated from sequential CPU public API runs under `data/results/mac-cpu/cpu/public_api/20261227_181627`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

## CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- CSV: `data/results/mac-cpu/cpu/public_api/20261227_181627/cpu_public_api_t1_20261227_181627.csv`
- CSV: `data/results/mac-cpu/cpu/public_api/20261227_181627/cpu_public_api_t4_20261227_181627.csv`

## CPU Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

| suite | benchmark | layout_class | dtype | threads | shape | tenferro-rs direct API (ms) | tenferro-rs eager mode (ms) | tenferro-rs trace mode (ms) | tenferro-rs trace launches/op | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) | Julia (Base/LinearAlgebra) (ms) | Julia (Strided.jl) (ms) |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cpu/complex | `cholesky` | - | c64 | 1 | `448x448` | 4.617 ± 0.064 | - | 4.637 ± 0.059 | - | 3.892 ± 0.030 | 1.413 ± 0.007 | 9.294 ± 6.025 | - |
| cpu/complex | `cholesky` | - | c64 | 4 | `448x448` | 4.256 ± 0.150 | - | 3.973 ± 0.280 | - | 4.289 ± 0.276 | 1.730 ± 0.210 | 81.898 ± 26.716 | - |
| cpu/complex | `conj` | - | c64 | 1 | `16777216` | 12.805 ± 1.943 | - | 11.938 ± 0.627 | - | 13.328 ± 3.417 | 11.075 ± 0.633 | 15.070 ± 4.492 | 17.812 ± 9.358 |
| cpu/complex | `conj` | - | c64 | 4 | `16777216` | 14.535 ± 1.041 | - | 14.598 ± 0.686 | - | 13.625 ± 4.523 | 10.643 ± 2.020 | 14.937 ± 2.762 | 13.366 ± 8.389 |
| cpu/complex | `div` | - | c64 | 1 | `8388608` | 45.159 ± 3.272 | - | 45.023 ± 1.321 | - | 18.716 ± 0.153 | 36.861 ± 0.544 | 57.578 ± 18.094 | 65.091 ± 5.204 |
| cpu/complex | `div` | - | c64 | 4 | `8388608` | 24.506 ± 5.106 | - | 25.299 ± 8.588 | - | 11.178 ± 2.784 | 22.176 ± 8.748 | 47.849 ± 6.929 | 25.749 ± 3.301 |
| cpu/complex | `dot_general` | - | c64 | 1 | `640x640` | 66.124 ± 0.822 | - | 66.159 ± 0.339 | - | 10.776 ± 0.247 | 45.476 ± 0.894 | 75.612 ± 11.429 | - |
| cpu/complex | `dot_general` | - | c64 | 4 | `640x640` | 29.863 ± 0.997 | - | 31.243 ± 2.623 | - | 10.439 ± 0.554 | 51.414 ± 19.721 | 40.484 ± 9.492 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 1 | `640x640` | 66.141 ± 0.496 | - | unsupported | - | 11.060 ± 0.141 | 45.640 ± 1.276 | 86.712 ± 32.179 | - |
| cpu/complex | `dot_general_with_conj` | - | c64 | 4 | `640x640` | 29.202 ± 3.748 | - | unsupported | - | 11.395 ± 0.650 | 54.288 ± 19.617 | 49.509 ± 5.001 | - |
| cpu/complex | `eig` | - | c64 | 1 | `112x112` | 7.095 ± 0.105 | - | 7.053 ± 0.034 | - | 11.282 ± 0.871 | 18.868 ± 0.036 | 10.961 ± 4.942 | - |
| cpu/complex | `eig` | - | c64 | 4 | `112x112` | 12.010 ± 0.089 | - | 11.935 ± 0.586 | - | 11.844 ± 0.559 | 21.783 ± 0.811 | 467.246 ± 67.490 | - |
| cpu/complex | `exp` | - | c64 | 1 | `4194304` | 33.954 ± 0.733 | - | 33.785 ± 1.719 | - | 34.150 ± 0.491 | 45.623 ± 4.452 | 68.578 ± 13.968 | 58.671 ± 6.407 |
| cpu/complex | `exp` | - | c64 | 4 | `4194304` | 24.295 ± 4.186 | - | 23.393 ± 2.491 | - | 25.233 ± 4.825 | 32.555 ± 3.558 | 50.931 ± 5.839 | 25.270 ± 4.455 |
| cpu/complex | `log` | - | c64 | 1 | `4194304` | 45.056 ± 1.551 | - | 45.083 ± 0.438 | - | 45.562 ± 1.045 | 88.688 ± 1.002 | 84.036 ± 5.979 | 96.533 ± 18.526 |
| cpu/complex | `log` | - | c64 | 4 | `4194304` | 28.450 ± 2.434 | - | 24.869 ± 4.050 | - | 29.034 ± 2.276 | 50.648 ± 8.052 | 86.724 ± 28.569 | 55.545 ± 16.469 |
| cpu/complex | `mul` | - | c64 | 1 | `8388608` | 9.492 ± 0.612 | - | 10.805 ± 1.562 | - | 9.203 ± 0.266 | 8.704 ± 0.444 | 10.366 ± 5.459 | 12.559 ± 1.818 |
| cpu/complex | `mul` | - | c64 | 4 | `8388608` | 11.378 ± 3.297 | - | 11.472 ± 1.107 | - | 9.075 ± 0.331 | 8.528 ± 0.571 | 9.667 ± 0.551 | 10.751 ± 2.827 |
| cpu/complex | `norm_fro` | - | c64 | 1 | `2048x1536` | 1.216 ± 0.039 | - | 7.165 ± 0.171 | - | 5.984 ± 0.042 | 4.586 ± 0.831 | 10.091 ± 1.301 | - |
| cpu/complex | `norm_fro` | - | c64 | 4 | `2048x1536` | 1.116 ± 0.086 | - | 5.228 ± 0.342 | - | 3.657 ± 1.098 | 5.586 ± 1.212 | 9.153 ± 0.381 | - |
| cpu/complex | `qr` | - | c64 | 1 | `256x256` | 9.298 ± 0.184 | - | 9.398 ± 0.389 | - | 7.501 ± 0.188 | 6.188 ± 0.100 | 12.724 ± 2.287 | - |
| cpu/complex | `qr` | - | c64 | 4 | `256x256` | 8.237 ± 1.016 | - | 8.633 ± 0.692 | - | 8.135 ± 0.485 | 7.338 ± 1.381 | 180.195 ± 55.659 | - |
| cpu/complex | `solve` | - | c64 | 1 | `384x384,rhs=8` | 5.831 ± 0.021 | - | 5.840 ± 0.071 | - | 5.062 ± 0.058 | 2.455 ± 0.081 | 7.361 ± 1.978 | - |
| cpu/complex | `solve` | - | c64 | 4 | `384x384,rhs=8` | 5.920 ± 0.506 | - | 5.764 ± 0.325 | - | 6.311 ± 0.293 | 2.821 ± 0.681 | 201.230 ± 155.843 | - |
| cpu/complex | `svd` | - | c64 | 1 | `160x160` | 7.806 ± 0.087 | - | 7.768 ± 0.028 | - | 7.360 ± 0.149 | 6.181 ± 0.594 | 11.157 ± 8.676 | - |
| cpu/complex | `svd` | - | c64 | 4 | `160x160` | 8.547 ± 0.617 | - | 8.494 ± 0.708 | - | 7.491 ± 0.361 | 7.026 ± 0.415 | 654.985 ± 524.387 | - |
| cpu/complex | `tensordot` | - | c64 | 1 | `640x640` | 66.451 ± 1.330 | - | 65.926 ± 0.289 | - | 10.771 ± 0.161 | 45.251 ± 0.708 | 80.343 ± 9.370 | - |
| cpu/complex | `tensordot` | - | c64 | 4 | `640x640` | 30.418 ± 5.183 | - | 31.179 ± 3.723 | - | 10.868 ± 0.335 | 25.851 ± 8.311 | 39.228 ± 4.570 | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 1 | `1024x1024` | 49.910 ± 0.601 | - | unsupported | - | 13.985 ± 1.916 | 52.583 ± 0.666 | - | - |
| cpu/einsum_concrete | `einsum_ij_jk_ik` | - | f64 | 4 | `1024x1024` | 28.513 ± 5.094 | - | unsupported | - | 15.740 ± 7.002 | 32.142 ± 3.829 | - | - |
| cpu/elementwise_reduction | `abs` | - | f64 | 1 | `33554432` | 11.344 ± 0.378 | - | 11.482 ± 0.244 | - | 19.060 ± 11.459 | 15.196 ± 1.198 | 9.881 ± 1.990 | 11.899 ± 12.602 |
| cpu/elementwise_reduction | `abs` | - | f64 | 4 | `33554432` | 10.652 ± 0.809 | - | 10.201 ± 0.174 | - | 13.432 ± 1.578 | 12.873 ± 2.208 | 12.108 ± 2.344 | 15.057 ± 1.510 |
| cpu/elementwise_reduction | `add` | - | f64 | 1 | `33554432` | 18.328 ± 1.779 | - | 18.841 ± 1.067 | - | 20.857 ± 4.061 | 24.357 ± 1.205 | 17.572 ± 19.511 | 17.093 ± 4.094 |
| cpu/elementwise_reduction | `add` | - | f64 | 4 | `33554432` | 16.895 ± 2.109 | - | 15.928 ± 1.938 | - | 18.112 ± 1.192 | 22.178 ± 3.886 | 31.231 ± 19.902 | 21.035 ± 2.093 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 1 | `4194304` | 25.752 ± 0.799 | - | 30.652 ± 0.440 | - | 36.896 ± 0.205 | 28.462 ± 0.144 | 52.125 ± 5.114 | 55.215 ± 10.303 |
| cpu/elementwise_reduction | `chain_log1p_exp_mul` | - | f64 | 4 | `4194304` | 14.851 ± 1.120 | - | 14.999 ± 8.818 | - | 23.750 ± 4.028 | 21.741 ± 2.585 | 70.258 ± 19.133 | 45.392 ± 20.789 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 1 | `8388608` | 6.089 ± 0.022 | - | 6.276 ± 0.297 | - | 6.549 ± 0.221 | 8.208 ± 0.364 | 6.269 ± 1.509 | 8.437 ± 15.461 |
| cpu/elementwise_reduction | `clamp` | - | f64 | 4 | `8388608` | 6.436 ± 1.005 | - | 5.625 ± 0.253 | - | 7.737 ± 1.169 | 7.777 ± 1.129 | 7.976 ± 2.245 | 7.329 ± 47.713 |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 1 | `33554432` | 15.255 ± 3.980 | - | 16.839 ± 5.255 | - | 19.276 ± 4.496 | 18.363 ± 4.721 | 16.488 ± 8.100 | - |
| cpu/elementwise_reduction | `compare_lt` | - | f64 | 4 | `33554432` | 11.595 ± 0.987 | - | 12.533 ± 0.641 | - | 15.248 ± 2.193 | 15.430 ± 0.802 | 17.859 ± 4.964 | - |
| cpu/elementwise_reduction | `cos` | - | f64 | 1 | `8388608` | 30.816 ± 0.547 | - | 30.840 ± 4.374 | - | 32.731 ± 0.801 | 28.426 ± 0.997 | 36.658 ± 4.406 | 43.381 ± 5.363 |
| cpu/elementwise_reduction | `cos` | - | f64 | 4 | `8388608` | 20.025 ± 4.768 | - | 19.211 ± 1.943 | - | 27.239 ± 6.921 | 21.833 ± 1.943 | 38.424 ± 1.245 | 20.411 ± 4.770 |
| cpu/elementwise_reduction | `div` | - | f64 | 1 | `33554432` | 17.870 ± 0.313 | - | 18.302 ± 1.615 | - | 17.850 ± 0.357 | 25.112 ± 0.782 | 14.688 ± 0.559 | 16.245 ± 3.972 |
| cpu/elementwise_reduction | `div` | - | f64 | 4 | `33554432` | 18.042 ± 1.251 | - | 18.392 ± 1.775 | - | 22.326 ± 2.968 | 24.279 ± 1.141 | 20.103 ± 13.985 | 26.194 ± 2.493 |
| cpu/elementwise_reduction | `exp` | - | f64 | 1 | `8388608` | 16.755 ± 1.933 | - | 16.728 ± 0.634 | - | 27.141 ± 0.577 | 16.961 ± 0.243 | 33.713 ± 1.071 | 38.281 ± 0.690 |
| cpu/elementwise_reduction | `exp` | - | f64 | 4 | `8388608` | 8.852 ± 2.445 | - | 8.708 ± 0.422 | - | 21.212 ± 4.625 | 10.256 ± 3.945 | 39.375 ± 4.361 | 32.366 ± 23.508 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 1 | `4194304` | 25.956 ± 0.609 | - | 25.835 ± 0.078 | - | 27.783 ± 0.973 | 16.371 ± 0.270 | 27.769 ± 2.404 | 26.852 ± 4.321 |
| cpu/elementwise_reduction | `expm1` | - | f64 | 4 | `4194304` | 11.151 ± 2.278 | - | 14.054 ± 1.396 | - | 15.573 ± 2.570 | 12.803 ± 3.479 | 29.423 ± 6.804 | 19.130 ± 8.303 |
| cpu/elementwise_reduction | `log` | - | f64 | 1 | `8388608` | 30.207 ± 0.546 | - | 29.763 ± 0.341 | - | 40.858 ± 1.278 | 26.323 ± 0.455 | 52.954 ± 9.147 | 45.401 ± 4.814 |
| cpu/elementwise_reduction | `log` | - | f64 | 4 | `8388608` | 14.675 ± 6.968 | - | 16.047 ± 4.008 | - | 30.582 ± 4.250 | 20.702 ± 3.765 | 48.954 ± 3.656 | 23.117 ± 9.155 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 1 | `4194304` | 15.179 ± 0.104 | - | 15.182 ± 0.026 | - | 21.581 ± 0.162 | 17.523 ± 0.648 | 23.267 ± 2.632 | 24.048 ± 3.793 |
| cpu/elementwise_reduction | `log1p` | - | f64 | 4 | `4194304` | 8.299 ± 0.201 | - | 8.416 ± 0.634 | - | 13.440 ± 5.044 | 11.636 ± 2.971 | 33.652 ± 7.785 | 15.802 ± 5.698 |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 1 | `1024x64` | 0.260 ± 0.076 | 0.331 ± 0.129 | unsupported | - | unsupported | 0.306 ± 0.240 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_contiguous_axis` | contiguous_axis | f64 | 4 | `1024x64` | 0.172 ± 0.013 | 0.180 ± 0.044 | unsupported | - | unsupported | 0.419 ± 0.024 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 1 | `1024x64` | 0.301 ± 0.213 | 0.248 ± 0.119 | unsupported | - | unsupported | 0.509 ± 0.391 | - | - |
| cpu/elementwise_reduction | `masked_log_softmax_strided_axis` | strided_axis | f64 | 4 | `1024x64` | 0.182 ± 0.047 | 0.157 ± 0.006 | unsupported | - | unsupported | 0.514 ± 0.031 | - | - |
| cpu/elementwise_reduction | `maximum` | - | f64 | 1 | `33554432` | 17.738 ± 0.426 | - | 21.378 ± 5.507 | - | 22.297 ± 3.345 | 25.867 ± 0.493 | 15.428 ± 1.750 | 24.324 ± 17.905 |
| cpu/elementwise_reduction | `maximum` | - | f64 | 4 | `33554432` | 17.700 ± 1.501 | - | 16.954 ± 1.885 | - | 22.374 ± 9.023 | 27.257 ± 2.350 | 20.584 ± 11.189 | 19.481 ± 1.149 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 1 | `33554432` | 21.259 ± 2.594 | - | 19.732 ± 3.444 | - | 21.124 ± 2.706 | 28.258 ± 1.364 | 21.095 ± 2.955 | 31.650 ± 13.240 |
| cpu/elementwise_reduction | `minimum` | - | f64 | 4 | `33554432` | 16.915 ± 2.261 | - | 16.631 ± 2.005 | - | 26.283 ± 10.404 | 25.601 ± 4.854 | 17.891 ± 3.640 | 18.673 ± 1.777 |
| cpu/elementwise_reduction | `mul` | - | f64 | 1 | `33554432` | 19.250 ± 1.110 | - | 18.249 ± 0.298 | - | 17.505 ± 0.440 | 25.401 ± 2.902 | 14.681 ± 9.993 | 22.012 ± 4.939 |
| cpu/elementwise_reduction | `mul` | - | f64 | 4 | `33554432` | 18.316 ± 1.740 | - | 18.477 ± 1.251 | - | 17.771 ± 0.842 | 23.514 ± 0.825 | 19.267 ± 3.261 | 20.039 ± 2.297 |
| cpu/elementwise_reduction | `neg` | - | f64 | 1 | `33554432` | 11.296 ± 0.360 | - | 11.226 ± 0.174 | - | 13.770 ± 4.677 | 14.159 ± 1.684 | 13.147 ± 3.676 | 42.512 ± 51.652 |
| cpu/elementwise_reduction | `neg` | - | f64 | 4 | `33554432` | 10.213 ± 0.700 | - | 10.087 ± 0.925 | - | 13.469 ± 2.641 | 13.116 ± 1.895 | 13.506 ± 18.025 | 14.022 ± 2.308 |
| cpu/elementwise_reduction | `pow` | - | f64 | 1 | `4194304` | 36.563 ± 1.189 | - | 36.197 ± 0.486 | - | 68.587 ± 2.475 | 44.380 ± 6.156 | 95.566 ± 9.515 | 90.732 ± 8.973 |
| cpu/elementwise_reduction | `pow` | - | f64 | 4 | `4194304` | 13.769 ± 1.351 | - | 14.291 ± 2.670 | - | 35.767 ± 4.442 | 26.032 ± 4.766 | 115.312 ± 32.614 | 52.720 ± 26.341 |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 1 | `8192x4096` | 9.429 ± 4.915 | - | 7.294 ± 0.224 | - | 6.891 ± 0.521 | 22.330 ± 0.272 | 5.575 ± 0.206 | - |
| cpu/elementwise_reduction | `reduce_max_all` | - | f64 | 4 | `8192x4096` | 6.735 ± 1.199 | - | 6.430 ± 3.568 | - | 7.055 ± 2.547 | 16.813 ± 2.184 | 5.831 ± 0.786 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.912 ± 0.007 | - | 0.918 ± 0.028 | - | 0.766 ± 0.037 | 0.963 ± 0.054 | 0.688 ± 0.053 | - |
| cpu/elementwise_reduction | `reduce_max_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.739 ± 0.030 | - | 0.722 ± 0.043 | - | 0.906 ± 0.099 | 1.083 ± 0.220 | 1.002 ± 0.111 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.244 ± 0.926 | - | 0.916 ± 0.068 | - | 4.251 ± 0.024 | 2.380 ± 0.164 | 0.813 ± 0.025 | - |
| cpu/elementwise_reduction | `reduce_max_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.310 ± 0.089 | - | 1.639 ± 1.069 | - | 3.024 ± 0.170 | 3.163 ± 1.140 | 1.313 ± 0.195 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 1 | `8192x4096` | 7.261 ± 0.047 | - | 8.307 ± 5.685 | - | 6.387 ± 0.198 | 22.444 ± 0.251 | 6.555 ± 11.410 | - |
| cpu/elementwise_reduction | `reduce_min_all` | - | f64 | 4 | `8192x4096` | 5.699 ± 1.060 | - | 5.676 ± 0.179 | - | 6.290 ± 0.325 | 16.893 ± 0.921 | 10.123 ± 4.527 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.921 ± 0.070 | - | 1.914 ± 1.367 | - | 0.773 ± 0.016 | 1.019 ± 0.037 | 0.659 ± 0.080 | - |
| cpu/elementwise_reduction | `reduce_min_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.760 ± 0.069 | - | 0.741 ± 0.070 | - | 0.914 ± 0.027 | 2.439 ± 1.009 | 0.969 ± 0.289 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.862 ± 0.024 | - | 1.000 ± 0.178 | - | 4.217 ± 0.068 | 2.481 ± 1.429 | 0.787 ± 0.014 | - |
| cpu/elementwise_reduction | `reduce_min_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.405 ± 0.044 | - | 1.671 ± 0.365 | - | 2.961 ± 0.105 | 2.533 ± 0.742 | 1.066 ± 0.097 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 1 | `8192x4096` | 6.395 ± 0.203 | - | 6.391 ± 0.105 | - | 7.121 ± 0.527 | 40.795 ± 0.546 | 6.526 ± 5.948 | - |
| cpu/elementwise_reduction | `reduce_prod_all` | - | f64 | 4 | `8192x4096` | 6.285 ± 0.743 | - | 6.753 ± 0.412 | - | 6.549 ± 0.753 | 24.874 ± 5.234 | 6.320 ± 0.148 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.873 ± 0.047 | - | 0.850 ± 0.043 | - | 0.788 ± 0.044 | 1.719 ± 0.735 | 0.691 ± 0.060 | - |
| cpu/elementwise_reduction | `reduce_prod_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.760 ± 0.080 | - | 0.709 ± 0.036 | - | 0.930 ± 0.191 | 3.077 ± 1.047 | 0.777 ± 0.035 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.914 ± 0.607 | - | 0.869 ± 0.097 | - | 4.273 ± 0.142 | 3.696 ± 0.894 | 0.793 ± 0.021 | - |
| cpu/elementwise_reduction | `reduce_prod_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.768 ± 0.370 | - | 1.927 ± 0.414 | - | 4.580 ± 1.722 | 3.326 ± 1.186 | 1.858 ± 1.207 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 1 | `8192x4096` | 6.038 ± 0.281 | - | 7.216 ± 1.544 | - | 6.210 ± 0.180 | 31.304 ± 0.380 | 5.696 ± 0.249 | - |
| cpu/elementwise_reduction | `reduce_sum_all` | - | f64 | 4 | `8192x4096` | 7.455 ± 1.566 | - | 5.339 ± 0.164 | - | 6.840 ± 0.631 | 20.981 ± 2.544 | 7.473 ± 3.793 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.869 ± 0.119 | - | 0.800 ± 0.028 | - | 0.780 ± 0.040 | 3.295 ± 0.101 | 0.689 ± 0.036 | - |
| cpu/elementwise_reduction | `reduce_sum_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.658 ± 0.030 | - | 0.662 ± 0.018 | - | 0.970 ± 0.085 | 1.381 ± 0.195 | 1.080 ± 0.074 | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 1 | `2048x2048` | 0.823 ± 0.132 | 0.878 ± 0.124 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_contiguous_axis` | contiguous_axis | f64 | 4 | `2048x2048` | 0.726 ± 0.033 | 0.721 ± 0.063 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 0.959 ± 0.205 | 0.934 ± 0.156 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_squares_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 1.541 ± 0.132 | 1.500 ± 0.107 | unsupported | - | unsupported | unsupported | - | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 1 | `2048x2048` | 1.049 ± 0.745 | - | 0.895 ± 0.076 | - | 4.237 ± 0.012 | 2.930 ± 1.329 | 0.823 ± 0.110 | - |
| cpu/elementwise_reduction | `reduce_sum_strided_axis` | strided_axis | f64 | 4 | `2048x2048` | 2.241 ± 1.002 | - | 2.037 ± 0.870 | - | 3.155 ± 0.679 | 3.979 ± 1.454 | 1.072 ± 0.034 | - |
| cpu/elementwise_reduction | `rem` | - | f64 | 1 | `8388608` | 27.757 ± 1.007 | - | 27.480 ± 0.669 | - | 37.830 ± 3.894 | 37.367 ± 0.952 | 27.903 ± 33.102 | 29.927 ± 3.966 |
| cpu/elementwise_reduction | `rem` | - | f64 | 4 | `8388608` | 11.016 ± 2.698 | - | 11.185 ± 1.525 | - | 18.781 ± 6.560 | 26.644 ± 4.947 | 35.472 ± 11.405 | 19.453 ± 4.635 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 1 | `33554432` | 18.672 ± 3.237 | - | 18.388 ± 5.540 | - | 18.599 ± 1.162 | 37.281 ± 1.577 | 39.752 ± 0.684 | 39.568 ± 0.550 |
| cpu/elementwise_reduction | `rsqrt` | - | f64 | 4 | `33554432` | 11.011 ± 1.977 | - | 11.102 ± 0.639 | - | 14.392 ± 1.982 | 26.041 ± 8.223 | 47.602 ± 0.685 | 22.969 ± 6.042 |
| cpu/elementwise_reduction | `select` | - | f64 | 1 | `33554432` | 27.539 ± 3.087 | - | 29.627 ± 1.822 | - | 23.674 ± 3.989 | 29.569 ± 2.740 | 29.251 ± 6.024 | - |
| cpu/elementwise_reduction | `select` | - | f64 | 4 | `33554432` | 24.204 ± 1.205 | - | 24.042 ± 1.116 | - | 21.331 ± 4.421 | 25.663 ± 4.253 | 35.212 ± 10.376 | - |
| cpu/elementwise_reduction | `sign` | - | f64 | 1 | `33554432` | 11.544 ± 0.457 | - | 11.720 ± 2.003 | - | 13.775 ± 2.376 | 15.590 ± 0.597 | 9.558 ± 0.077 | 20.096 ± 10.638 |
| cpu/elementwise_reduction | `sign` | - | f64 | 4 | `33554432` | 10.487 ± 0.775 | - | 11.028 ± 0.990 | - | 19.150 ± 2.673 | 17.646 ± 3.451 | 13.807 ± 3.019 | 15.574 ± 3.454 |
| cpu/elementwise_reduction | `sin` | - | f64 | 1 | `8388608` | 23.840 ± 0.909 | - | 24.256 ± 0.770 | - | 28.459 ± 1.487 | 26.183 ± 0.921 | 31.626 ± 4.146 | 32.428 ± 2.508 |
| cpu/elementwise_reduction | `sin` | - | f64 | 4 | `8388608` | 13.823 ± 1.381 | - | 13.686 ± 0.805 | - | 23.939 ± 13.138 | 19.390 ± 5.104 | 31.709 ± 1.186 | 16.151 ± 3.121 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 1 | `33554432` | 12.388 ± 4.674 | - | 12.495 ± 2.348 | - | 12.341 ± 0.186 | 21.321 ± 2.400 | 41.423 ± 86.479 | 24.898 ± 1.027 |
| cpu/elementwise_reduction | `sqrt` | - | f64 | 4 | `33554432` | 12.377 ± 0.818 | - | 10.581 ± 0.951 | - | 13.829 ± 0.975 | 18.125 ± 6.619 | 32.310 ± 16.361 | 25.721 ± 22.876 |
| cpu/elementwise_reduction | `sub` | - | f64 | 1 | `33554432` | 18.390 ± 0.997 | - | 18.101 ± 0.589 | - | 18.847 ± 3.324 | 24.433 ± 0.935 | 17.113 ± 3.476 | 17.171 ± 20.114 |
| cpu/elementwise_reduction | `sub` | - | f64 | 4 | `33554432` | 18.285 ± 3.311 | - | 18.235 ± 1.184 | - | 17.659 ± 1.671 | 22.483 ± 2.066 | 18.873 ± 14.514 | 20.274 ± 1.706 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 1 | `8388608` | 72.237 ± 9.022 | - | 73.982 ± 9.910 | - | 65.724 ± 1.486 | 13.490 ± 0.173 | 62.030 ± 24.582 | 58.411 ± 22.755 |
| cpu/elementwise_reduction | `tanh` | - | f64 | 4 | `8388608` | 41.514 ± 6.095 | - | 44.150 ± 19.514 | - | 41.189 ± 9.099 | 11.591 ± 4.028 | 49.709 ± 15.630 | 42.699 ± 17.086 |
| cpu/elementwise_reduction | `where_select` | - | f64 | 1 | `33554432` | 31.119 ± 1.963 | 30.200 ± 1.922 | unsupported | - | 20.907 ± 2.386 | 30.559 ± 0.853 | - | - |
| cpu/elementwise_reduction | `where_select` | - | f64 | 4 | `33554432` | 22.616 ± 1.477 | 21.435 ± 0.977 | unsupported | - | 24.002 ± 8.608 | 29.742 ± 8.373 | - | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 1 | `1048576+1048576` | 0.761 ± 0.878 | - | 0.845 ± 1.120 | - | 0.660 ± 0.038 | 0.692 ± 0.040 | 0.649 ± 0.016 | - |
| cpu/indexing_layout | `concatenate` | - | f64 | 4 | `1048576+1048576` | 0.922 ± 0.150 | - | 0.832 ± 0.150 | - | 0.996 ± 0.081 | 1.069 ± 0.165 | 0.853 ± 0.076 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 1 | `4194304 -> 2097152` | 0.723 ± 0.075 | - | 0.775 ± 0.069 | - | 0.822 ± 0.190 | 0.767 ± 0.070 | 0.642 ± 0.005 | - |
| cpu/indexing_layout | `dynamic_slice` | - | f64 | 4 | `4194304 -> 2097152` | 0.703 ± 0.182 | - | 0.712 ± 0.070 | - | 0.872 ± 0.021 | 1.537 ± 0.495 | 0.867 ± 0.045 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 1 | `2097152` | 1.098 ± 0.075 | - | unsupported | - | 1.106 ± 0.032 | 1.881 ± 0.970 | 0.925 ± 3.207 | - |
| cpu/indexing_layout | `dynamic_update_slice` | - | f64 | 4 | `2097152` | 1.211 ± 0.262 | - | unsupported | - | 1.534 ± 0.182 | 1.493 ± 0.594 | 1.267 ± 3.412 | - |
| cpu/indexing_layout | `gather` | - | f64 | 1 | `262144` | 0.350 ± 0.018 | - | 0.687 ± 1.067 | - | 0.303 ± 0.027 | 0.348 ± 0.014 | 0.685 ± 0.033 | - |
| cpu/indexing_layout | `gather` | - | f64 | 4 | `262144` | 0.286 ± 0.012 | - | 0.335 ± 0.055 | - | 0.381 ± 0.167 | 0.444 ± 0.062 | 1.136 ± 0.888 | - |
| cpu/indexing_layout | `pad` | - | f64 | 1 | `2097152` | 1.347 ± 0.279 | - | 0.700 ± 0.022 | - | 1.033 ± 0.068 | 0.832 ± 0.046 | - | - |
| cpu/indexing_layout | `pad` | - | f64 | 4 | `2097152` | 0.718 ± 0.077 | - | 0.674 ± 0.048 | - | 1.472 ± 0.176 | 1.582 ± 0.649 | - | - |
| cpu/indexing_layout | `reverse` | - | f64 | 1 | `2097152` | 1.169 ± 0.735 | - | 1.645 ± 0.483 | - | 0.774 ± 0.195 | 0.773 ± 0.053 | 1.076 ± 3.466 | - |
| cpu/indexing_layout | `reverse` | - | f64 | 4 | `2097152` | 0.835 ± 0.067 | - | 0.850 ± 0.088 | - | 1.046 ± 0.101 | 1.661 ± 0.553 | 1.464 ± 3.301 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 1 | `262144` | 0.717 ± 0.854 | - | 0.656 ± 0.042 | - | 0.454 ± 0.084 | 0.398 ± 0.014 | 0.313 ± 0.013 | - |
| cpu/indexing_layout | `scatter` | - | f64 | 4 | `262144` | 0.564 ± 0.017 | - | 0.556 ± 0.134 | - | 0.637 ± 0.107 | 1.015 ± 0.506 | 1.196 ± 0.813 | - |
| cpu/indexing_layout | `slice` | - | f64 | 1 | `4194304 -> 2096128` | 1.512 ± 0.166 | - | 0.003 ± 0.003 | - | 1.213 ± 0.021 | 1.444 ± 0.487 | 1.253 ± 0.043 | - |
| cpu/indexing_layout | `slice` | - | f64 | 4 | `4194304 -> 2096128` | 1.047 ± 0.201 | - | 0.001 ± 0.000 | - | 1.424 ± 0.105 | 1.737 ± 0.901 | 1.692 ± 0.217 | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x2x2` | 0.052 ± 0.000 | - | 0.053 ± 0.001 | - | 0.123 ± 0.008 | 0.084 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x4x4` | 0.099 ± 0.000 | - | 0.100 ± 0.001 | - | 0.167 ± 0.012 | 0.163 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1024x8x8` | 0.216 ± 0.001 | - | 0.217 ± 0.001 | - | 0.416 ± 0.163 | 0.254 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x128x128` | 0.066 ± 0.107 | - | 0.066 ± 0.067 | - | 0.040 ± 0.001 | 0.086 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.006 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x32x32` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.024 ± 0.018 | 0.046 ± 0.017 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.002 | 0.007 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `1x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.002 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `3x8x8` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `4x8x8` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.002 | 0.041 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x128x128` | 0.568 ± 0.264 | - | 0.459 ± 0.120 | - | 0.257 ± 0.013 | 0.261 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.000 | 0.007 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x32x32` | 0.018 ± 0.000 | - | 0.019 ± 0.001 | - | 0.024 ± 0.004 | 0.050 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x4x4` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 1 | `8x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.064 ± 0.079 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x2x2` | 0.052 ± 0.009 | - | 0.053 ± 0.001 | - | 0.228 ± 0.104 | 0.136 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x4x4` | 0.099 ± 0.001 | - | 0.100 ± 0.001 | - | 0.240 ± 0.061 | 0.244 ± 0.123 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1024x8x8` | 0.217 ± 0.002 | - | 0.233 ± 0.023 | - | 0.327 ± 0.035 | 0.371 ± 0.151 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x128x128` | 0.045 ± 0.000 | - | 0.046 ± 0.002 | - | 0.112 ± 0.105 | 0.176 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.031 ± 0.129 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x32x32` | 0.003 ± 0.000 | - | 0.011 ± 0.011 | - | 0.022 ± 0.008 | 0.066 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x4x4` | 0.001 ± 0.000 | - | 0.002 ± 0.003 | - | 0.115 ± 0.115 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `1x8x8` | 0.001 ± 0.000 | - | 0.005 ± 0.004 | - | 0.019 ± 0.001 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.002 ± 0.000 | - | 0.163 ± 0.183 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x4x4` | 0.002 ± 0.000 | - | 0.006 ± 0.000 | - | 0.050 ± 0.048 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `3x8x8` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.019 ± 0.002 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.002 ± 0.000 | - | 0.020 ± 0.034 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.002 ± 0.000 | - | 0.069 ± 0.064 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.003 ± 0.000 | - | 0.020 ± 0.015 | 0.061 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x128x128` | 0.300 ± 0.035 | - | 0.360 ± 0.097 | - | 0.346 ± 0.144 | 0.463 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.006 ± 0.000 | - | 0.031 ± 0.040 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x32x32` | 0.022 ± 0.003 | - | 0.059 ± 0.014 | - | 0.071 ± 0.040 | 0.077 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.121 ± 0.096 | 0.009 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_cholesky` | - | f64 | 4 | `8x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.026 ± 0.032 | 0.063 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x2x2` | 0.318 ± 0.011 | - | 0.317 ± 0.002 | - | 0.460 ± 0.021 | 0.812 ± 0.200 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x4x4` | 1.366 ± 0.050 | - | 1.435 ± 0.024 | - | 1.730 ± 0.079 | 2.138 ± 0.108 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1024x8x8` | 4.531 ± 0.028 | - | 4.530 ± 0.018 | - | 6.700 ± 2.622 | 6.651 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x128x128` | 2.631 ± 0.052 | - | 2.956 ± 0.642 | - | 3.414 ± 0.093 | 3.622 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.006 ± 0.005 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x32x32` | 0.078 ± 0.001 | - | 0.079 ± 0.009 | - | 0.095 ± 0.004 | 0.144 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.004 ± 0.002 | - | 0.006 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `1x8x8` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.010 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.021 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `3x8x8` | 0.014 ± 0.000 | - | 0.015 ± 0.000 | - | 0.023 ± 0.004 | 0.067 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.006 ± 0.001 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.008 ± 0.000 | - | 0.011 ± 0.000 | 0.026 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `4x8x8` | 0.018 ± 0.000 | - | 0.019 ± 0.000 | - | 0.029 ± 0.001 | 0.078 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x128x128` | 20.984 ± 0.150 | - | 21.055 ± 0.216 | - | 27.217 ± 0.856 | 29.066 ± 0.871 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x2x2` | 0.004 ± 0.001 | - | 0.005 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x32x32` | 0.616 ± 0.006 | - | 0.629 ± 0.020 | - | 1.086 ± 0.968 | 0.800 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.017 ± 0.000 | 0.079 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 1 | `8x8x8` | 0.036 ± 0.000 | - | 0.037 ± 0.000 | - | 0.054 ± 0.001 | 0.100 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x2x2` | 0.538 ± 0.561 | - | 0.342 ± 0.321 | - | 0.693 ± 0.132 | 1.078 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x4x4` | 1.591 ± 0.378 | - | 1.680 ± 0.650 | - | 2.481 ± 4.022 | 1.488 ± 0.174 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1024x8x8` | 3.885 ± 3.270 | - | 3.879 ± 2.569 | - | 7.953 ± 0.331 | 6.381 ± 2.188 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x128x128` | 3.922 ± 2.183 | - | 2.822 ± 0.367 | - | 3.445 ± 0.072 | 3.847 ± 0.168 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.005 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x32x32` | 0.080 ± 0.002 | - | 0.218 ± 0.021 | - | 0.097 ± 0.007 | 0.186 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | 0.011 ± 0.001 | - | 0.006 ± 0.000 | 0.015 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `1x8x8` | 0.014 ± 0.001 | - | 0.018 ± 0.000 | - | 0.013 ± 0.002 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.004 ± 0.001 | - | 0.006 ± 0.000 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x4x4` | 0.013 ± 0.001 | - | 0.017 ± 0.001 | - | 0.010 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `3x8x8` | 0.033 ± 0.002 | - | 0.037 ± 0.001 | - | 0.024 ± 0.001 | 0.105 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.092 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x4x4` | 0.016 ± 0.000 | - | 0.020 ± 0.001 | - | 0.011 ± 0.000 | 0.019 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `4x8x8` | 0.043 ± 0.000 | - | 0.066 ± 0.008 | - | 0.030 ± 0.001 | 0.224 ± 0.383 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x128x128` | 20.940 ± 4.822 | - | 17.524 ± 4.986 | - | 35.476 ± 8.651 | 17.977 ± 9.663 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x2x2` | 0.004 ± 0.000 | - | 0.015 ± 0.000 | - | 0.010 ± 0.004 | 0.020 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x32x32` | 0.515 ± 0.215 | - | 0.903 ± 0.040 | - | 0.744 ± 0.033 | 0.443 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x4x4` | 0.027 ± 0.000 | - | 0.032 ± 0.001 | - | 0.021 ± 0.004 | 0.027 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | c64 | 4 | `8x8x8` | 0.042 ± 0.004 | - | 0.054 ± 0.013 | - | 0.055 ± 0.008 | 0.152 ± 0.075 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x2x2` | 0.292 ± 0.002 | - | 0.294 ± 0.003 | - | 0.259 ± 0.015 | 0.585 ± 0.029 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x4x4` | 1.178 ± 0.018 | - | 1.214 ± 0.025 | - | 1.346 ± 0.053 | 1.643 ± 0.036 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1024x8x8` | 3.955 ± 0.019 | - | 3.909 ± 0.007 | - | 5.242 ± 1.066 | 6.012 ± 0.877 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x128x128` | 1.737 ± 0.116 | - | 1.733 ± 0.034 | - | 1.006 ± 0.026 | 1.085 ± 0.150 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.004 ± 0.001 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x32x32` | 0.062 ± 0.001 | - | 0.063 ± 0.000 | - | 0.072 ± 0.006 | 0.099 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.001 | 0.014 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `1x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.009 ± 0.000 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.003 | 0.016 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `3x8x8` | 0.012 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.001 | 0.038 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.006 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x4x4` | 0.006 ± 0.000 | - | 0.007 ± 0.001 | - | 0.017 ± 0.009 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `4x8x8` | 0.016 ± 0.000 | - | 0.017 ± 0.000 | - | 0.024 ± 0.001 | 0.042 ± 0.012 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x128x128` | 13.761 ± 0.116 | - | 13.748 ± 0.221 | - | 8.049 ± 2.650 | 7.343 ± 0.180 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.006 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x32x32` | 0.499 ± 0.042 | - | 0.508 ± 0.006 | - | 0.557 ± 0.026 | 0.519 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.003 | - | 0.011 ± 0.000 | - | 0.018 ± 0.017 | 0.041 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 1 | `8x8x8` | 0.031 ± 0.005 | - | 0.032 ± 0.000 | - | 0.050 ± 0.004 | 0.104 ± 0.013 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x2x2` | 0.316 ± 0.009 | - | 0.325 ± 0.216 | - | 0.256 ± 0.070 | 0.657 ± 0.020 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x4x4` | 1.361 ± 0.153 | - | 1.400 ± 0.156 | - | 1.876 ± 0.903 | 1.514 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1024x8x8` | 2.243 ± 0.586 | - | 2.324 ± 0.223 | - | 5.760 ± 0.986 | 3.585 ± 0.084 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x128x128` | 2.503 ± 1.654 | - | 2.379 ± 0.684 | - | 1.556 ± 0.597 | 1.155 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.006 ± 0.001 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x32x32` | 0.063 ± 0.001 | - | 0.064 ± 0.000 | - | 0.071 ± 0.008 | 0.155 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x4x4` | 0.006 ± 0.000 | - | 0.010 ± 0.001 | - | 0.018 ± 0.001 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.002 | - | 0.006 ± 0.000 | - | 0.009 ± 0.003 | 0.018 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.009 ± 0.010 | 0.012 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x4x4` | 0.011 ± 0.000 | - | 0.015 ± 0.000 | - | 0.075 ± 0.200 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `3x8x8` | 0.015 ± 0.001 | - | 0.015 ± 0.003 | - | 0.024 ± 0.005 | 0.029 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x2x2` | 0.006 ± 0.000 | - | 0.004 ± 0.024 | - | 0.014 ± 0.009 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x4x4` | 0.014 ± 0.000 | - | 0.017 ± 0.000 | - | 0.030 ± 0.001 | 0.019 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `4x8x8` | 0.020 ± 0.001 | - | 0.019 ± 0.004 | - | 0.024 ± 0.001 | 0.033 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x128x128` | 12.284 ± 2.588 | - | 12.251 ± 5.200 | - | 9.258 ± 3.411 | 5.241 ± 0.262 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x2x2` | 0.009 ± 0.000 | - | 0.012 ± 0.000 | - | 0.023 ± 0.017 | 0.017 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x32x32` | 0.368 ± 0.034 | - | 0.396 ± 0.075 | - | 0.539 ± 0.020 | 0.771 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x4x4` | 0.023 ± 0.000 | - | 0.027 ± 0.000 | - | 0.042 ± 0.000 | 0.029 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_eigh` | - | f64 | 4 | `8x8x8` | 0.037 ± 0.016 | - | 0.035 ± 0.009 | - | 0.043 ± 0.000 | 0.129 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x2x2` | 0.251 ± 0.011 | - | 0.248 ± 0.010 | - | 0.138 ± 0.008 | 0.511 ± 0.025 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x4x4` | 0.937 ± 0.049 | - | 0.935 ± 0.030 | - | 0.815 ± 0.038 | 1.449 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1024x8x8` | 2.675 ± 0.054 | - | 2.640 ± 0.017 | - | 2.468 ± 0.365 | 5.066 ± 0.072 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x128x128` | 0.458 ± 0.031 | - | 0.460 ± 0.016 | - | 0.463 ± 0.020 | 0.998 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.001 | 0.028 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x32x32` | 0.028 ± 0.000 | - | 0.029 ± 0.000 | - | 0.029 ± 0.000 | 0.103 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.001 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `3x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.012 ± 0.000 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.005 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `4x8x8` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.015 ± 0.003 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x128x128` | 3.706 ± 0.015 | - | 3.709 ± 0.011 | - | 3.799 ± 0.151 | 7.920 ± 0.368 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x32x32` | 0.216 ± 0.001 | - | 0.216 ± 0.000 | - | 0.199 ± 0.021 | 0.554 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x4x4` | 0.008 ± 0.002 | - | 0.010 ± 0.002 | - | 0.010 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 1 | `8x8x8` | 0.021 ± 0.000 | - | 0.022 ± 0.005 | - | 0.023 ± 0.003 | 0.086 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x2x2` | 0.666 ± 0.056 | - | 0.305 ± 0.452 | - | 0.129 ± 0.014 | 0.541 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x4x4` | 1.179 ± 1.510 | - | 1.063 ± 0.107 | - | 0.837 ± 0.030 | 1.046 ± 0.048 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1024x8x8` | 2.253 ± 1.166 | - | 2.315 ± 0.617 | - | 2.783 ± 0.257 | 3.744 ± 1.644 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x128x128` | 0.512 ± 0.299 | - | 0.489 ± 0.043 | - | 0.505 ± 0.045 | 1.058 ± 0.060 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x2x2` | 0.001 ± 0.000 | - | 0.002 ± 0.000 | - | 0.005 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x32x32` | 0.029 ± 0.003 | - | 0.043 ± 0.054 | - | 0.037 ± 0.006 | 0.225 ± 0.063 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `1x8x8` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.006 ± 0.000 | - | 0.008 ± 0.002 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `3x8x8` | 0.009 ± 0.001 | - | 0.012 ± 0.003 | - | 0.015 ± 0.001 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.008 ± 0.000 | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x4x4` | 0.006 ± 0.001 | - | 0.014 ± 0.001 | - | 0.008 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.003 | - | 0.015 ± 0.001 | - | 0.015 ± 0.000 | 0.032 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x128x128` | 3.223 ± 0.911 | - | 3.660 ± 1.330 | - | 4.669 ± 1.076 | 4.187 ± 0.120 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.006 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x32x32` | 0.268 ± 0.081 | - | 0.165 ± 0.102 | - | 0.206 ± 0.029 | 0.481 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x4x4` | 0.017 ± 0.001 | - | 0.009 ± 0.000 | - | 0.012 ± 0.003 | 0.021 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_eigvalsh` | - | f64 | 4 | `8x8x8` | 0.044 ± 0.037 | - | 0.027 ± 0.006 | - | 0.029 ± 0.005 | 0.062 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x2x2` | 0.071 ± 0.003 | - | 0.072 ± 0.002 | - | 0.159 ± 0.005 | 0.305 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x4x4` | 0.170 ± 0.003 | - | 0.169 ± 0.007 | - | 0.252 ± 0.006 | 0.207 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1024x8x8` | 0.462 ± 0.036 | - | 0.468 ± 0.009 | - | 0.485 ± 0.029 | 0.403 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x128x128` | 0.132 ± 0.010 | - | 0.136 ± 0.012 | - | 0.069 ± 0.004 | 0.118 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x32x32` | 0.009 ± 0.002 | - | 0.009 ± 0.002 | - | 0.010 ± 0.000 | 0.044 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x64x24` | 0.011 ± 0.000 | - | 0.012 ± 0.002 | - | 0.012 ± 0.000 | 0.046 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `1x8x8` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.002 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.002 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `3x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.002 | 0.045 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.007 ± 0.000 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x4x4` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.002 | 0.018 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `4x8x8` | 0.003 ± 0.000 | - | 0.004 ± 0.001 | - | 0.009 ± 0.002 | 0.052 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x128x128` | 1.062 ± 0.031 | - | 1.051 ± 0.048 | - | 0.488 ± 0.004 | 0.550 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.001 | - | 0.003 ± 0.000 | - | 0.009 ± 0.002 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x32x32` | 0.056 ± 0.006 | - | 0.055 ± 0.002 | - | 0.038 ± 0.005 | 0.086 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.011 ± 0.001 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 1 | `8x8x8` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.042 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x2x2` | 0.082 ± 0.007 | - | 0.088 ± 0.028 | - | 0.396 ± 0.187 | 0.218 ± 0.073 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x4x4` | 0.161 ± 0.017 | - | 0.180 ± 0.010 | - | 0.433 ± 0.573 | 0.279 ± 0.045 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1024x8x8` | 0.477 ± 0.028 | - | 0.512 ± 0.151 | - | 0.899 ± 0.305 | 0.607 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x128x128` | 0.191 ± 0.007 | - | 0.192 ± 0.020 | - | 0.146 ± 0.170 | 0.166 ± 0.059 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.033 ± 0.036 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x32x32` | 0.008 ± 0.000 | - | 0.011 ± 0.002 | - | 0.031 ± 0.007 | 0.073 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.003 ± 0.000 | - | 0.030 ± 0.056 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x64x24` | 0.011 ± 0.001 | - | 0.012 ± 0.001 | - | 0.115 ± 0.043 | 0.101 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.083 ± 0.165 | 0.035 ± 0.033 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.002 | - | 0.003 ± 0.000 | - | 0.076 ± 0.011 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x4x4` | 0.006 ± 0.000 | - | 0.003 ± 0.001 | - | 0.035 ± 0.161 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `3x8x8` | 0.008 ± 0.000 | - | 0.005 ± 0.001 | - | 0.076 ± 0.139 | 0.075 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | 0.008 ± 0.007 | - | 0.070 ± 0.030 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x4x4` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.043 ± 0.022 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.005 | - | 0.023 ± 0.002 | 0.069 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x128x128` | 0.715 ± 0.042 | - | 0.742 ± 0.037 | - | 1.540 ± 0.858 | 0.997 ± 0.227 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.001 | - | 0.005 ± 0.006 | - | 0.116 ± 0.049 | 0.050 ± 0.047 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x32x32` | 0.054 ± 0.000 | - | 0.055 ± 0.000 | - | 0.065 ± 0.040 | 0.163 ± 0.055 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x4x4` | 0.008 ± 0.000 | - | 0.004 ± 0.000 | - | 0.051 ± 0.143 | 0.131 ± 0.046 | - | - |
| cpu/linalg_batch_families | `batched_lu` | - | f64 | 4 | `8x8x8` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.032 ± 0.008 | 0.024 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x2x2` | 0.474 ± 0.059 | - | 0.445 ± 0.018 | - | 0.288 ± 0.003 | 0.365 ± 0.024 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x4x4` | 0.918 ± 0.612 | - | 0.334 ± 0.003 | - | 0.660 ± 0.814 | 0.670 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1024x8x8` | 0.810 ± 0.018 | - | 0.839 ± 0.327 | - | 1.344 ± 0.064 | 1.468 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x128x128` | 0.361 ± 0.011 | - | 0.363 ± 0.030 | - | 0.388 ± 0.022 | 0.384 ± 0.032 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x2x2` | 0.005 ± 0.002 | - | 0.010 ± 0.004 | - | 0.003 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x32x32` | 0.011 ± 0.000 | - | 0.012 ± 0.000 | - | 0.046 ± 0.006 | 0.059 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.007 ± 0.000 | - | 0.003 ± 0.000 | 0.012 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x64x24` | 0.018 ± 0.010 | - | 0.019 ± 0.000 | - | 0.017 ± 0.000 | 0.057 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `1x8x8` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.013 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x2x2` | 0.004 ± 0.000 | - | 0.008 ± 0.004 | - | 0.004 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x4x4` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.005 ± 0.000 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `3x8x8` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.021 ± 0.002 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x2x2` | 0.005 ± 0.002 | - | 0.009 ± 0.007 | - | 0.004 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.005 ± 0.000 | 0.013 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `4x8x8` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.025 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x128x128` | 2.874 ± 0.062 | - | 2.837 ± 0.036 | - | 2.917 ± 0.064 | 2.680 ± 0.089 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x2x2` | 0.007 ± 0.002 | - | 0.010 ± 0.004 | - | 0.005 ± 0.000 | 0.014 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x32x32` | 0.083 ± 0.000 | - | 0.084 ± 0.014 | - | 0.285 ± 0.013 | 0.160 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x4x4` | 0.010 ± 0.000 | - | 0.014 ± 0.005 | - | 0.008 ± 0.000 | 0.018 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 1 | `8x8x8` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.044 ± 0.043 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x2x2` | 0.447 ± 0.010 | - | 0.265 ± 0.267 | - | 0.306 ± 0.020 | 1.055 ± 0.309 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x4x4` | 0.346 ± 0.015 | - | 0.926 ± 0.054 | - | 0.901 ± 0.199 | 0.720 ± 0.049 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1024x8x8` | 1.211 ± 0.387 | - | 0.603 ± 0.058 | - | 2.289 ± 0.707 | 1.422 ± 0.221 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x128x128` | 0.352 ± 0.010 | - | 0.372 ± 0.028 | - | 1.236 ± 0.903 | 0.853 ± 0.524 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x2x2` | 0.004 ± 0.000 | - | 0.007 ± 0.002 | - | 0.030 ± 0.003 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x32x32` | 0.014 ± 0.003 | - | 0.013 ± 0.000 | - | 0.028 ± 0.001 | 0.138 ± 0.037 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x4x4` | 0.005 ± 0.000 | - | 0.008 ± 0.001 | - | 0.018 ± 0.020 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x64x24` | 0.021 ± 0.004 | - | 0.019 ± 0.000 | - | 0.035 ± 0.027 | 0.103 ± 0.038 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `1x8x8` | 0.006 ± 0.000 | - | 0.009 ± 0.000 | - | 0.028 ± 0.011 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x2x2` | 0.005 ± 0.000 | - | 0.007 ± 0.000 | - | 0.062 ± 0.014 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x4x4` | 0.007 ± 0.000 | - | 0.009 ± 0.000 | - | 0.035 ± 0.043 | 0.038 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `3x8x8` | 0.011 ± 0.000 | - | 0.013 ± 0.000 | - | 0.019 ± 0.004 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x2x2` | 0.005 ± 0.000 | - | 0.008 ± 0.000 | - | 0.012 ± 0.000 | 0.038 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | 0.011 ± 0.001 | - | 0.012 ± 0.007 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `4x8x8` | 0.013 ± 0.000 | - | 0.016 ± 0.000 | - | 0.032 ± 0.106 | 0.016 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x128x128` | 1.970 ± 1.698 | - | 2.127 ± 0.633 | - | 4.445 ± 1.028 | 2.724 ± 1.522 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x2x2` | 0.007 ± 0.000 | - | 0.010 ± 0.000 | - | 0.013 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x32x32` | 0.082 ± 0.001 | - | 0.083 ± 0.010 | - | 0.148 ± 0.002 | 0.353 ± 0.074 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x4x4` | 0.011 ± 0.001 | - | 0.014 ± 0.000 | - | 0.018 ± 0.024 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_qr` | - | f64 | 4 | `8x8x8` | 0.022 ± 0.000 | - | 0.025 ± 0.000 | - | 0.029 ± 0.003 | 0.025 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.103 ± 0.001 | - | 0.074 ± 0.011 | - | 0.117 ± 0.020 | 0.168 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.153 ± 0.004 | - | 0.132 ± 0.009 | - | 0.189 ± 0.013 | 0.244 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.362 ± 0.014 | - | 0.356 ± 0.011 | - | 0.369 ± 0.025 | 0.456 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x128x128,rhs=1` | 0.087 ± 0.007 | - | 0.084 ± 0.005 | - | 0.073 ± 0.015 | 0.105 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.005 ± 0.011 | - | 0.010 ± 0.003 | 0.008 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x32x32,rhs=1` | 0.006 ± 0.000 | - | 0.007 ± 0.000 | - | 0.013 ± 0.002 | 0.038 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `1x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.000 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.019 ± 0.015 | 0.010 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.012 ± 0.010 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `3x8x8,rhs=1` | 0.002 ± 0.000 | - | 0.004 ± 0.000 | - | 0.014 ± 0.060 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.010 ± 0.005 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.013 ± 0.007 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `4x8x8,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.032 ± 0.003 | 0.024 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x128x128,rhs=1` | 0.663 ± 0.010 | - | 0.644 ± 0.020 | - | 0.466 ± 0.374 | 0.499 ± 0.008 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.017 ± 0.009 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x32x32,rhs=1` | 0.035 ± 0.000 | - | 0.037 ± 0.000 | - | 0.041 ± 0.008 | 0.086 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x4x4,rhs=1` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.010 ± 0.000 | 0.012 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 1 | `8x8x8,rhs=1` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.049 ± 0.010 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.194 ± 0.165 | - | 0.077 ± 0.001 | - | 0.362 ± 0.165 | 0.258 ± 0.076 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.155 ± 0.006 | - | 0.130 ± 0.002 | - | 0.374 ± 0.184 | 0.367 ± 0.113 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.545 ± 0.077 | - | 0.527 ± 0.013 | - | 0.510 ± 0.198 | 1.053 ± 0.278 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x128x128,rhs=1` | 0.164 ± 0.035 | - | 0.139 ± 0.087 | - | 0.083 ± 0.039 | 0.149 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.007 ± 0.081 | - | 0.011 ± 0.002 | 0.011 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x32x32,rhs=1` | 0.018 ± 0.035 | - | 0.007 ± 0.000 | - | 0.053 ± 0.043 | 0.094 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.032 ± 0.003 | 0.008 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `1x8x8,rhs=1` | 0.005 ± 0.000 | - | 0.009 ± 0.000 | - | 0.013 ± 0.001 | 0.011 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.031 | - | 0.010 ± 0.003 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.030 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `3x8x8,rhs=1` | 0.007 ± 0.000 | - | 0.011 ± 0.000 | - | 0.012 ± 0.003 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x2x2,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.001 | - | 0.010 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x4x4,rhs=1` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.031 ± 0.001 | 0.015 ± 0.021 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `4x8x8,rhs=1` | 0.008 ± 0.000 | - | 0.012 ± 0.000 | - | 0.011 ± 0.003 | 0.011 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x128x128,rhs=1` | 0.540 ± 0.012 | - | 0.573 ± 0.064 | - | 0.672 ± 0.403 | 0.856 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x2x2,rhs=1` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.018 ± 0.001 | 0.010 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x32x32,rhs=1` | 0.036 ± 0.001 | - | 0.042 ± 0.005 | - | 0.063 ± 0.195 | 0.214 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x4x4,rhs=1` | 0.004 ± 0.000 | - | 0.004 ± 0.000 | - | 0.055 ± 0.049 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_solve` | - | f64 | 4 | `8x8x8,rhs=1` | 0.012 ± 0.000 | - | 0.015 ± 0.000 | - | 0.039 ± 0.012 | 0.013 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x2x2` | 0.676 ± 0.022 | - | 0.682 ± 0.022 | - | 1.246 ± 0.080 | 2.717 ± 0.031 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x4x4` | 2.560 ± 0.042 | - | 2.594 ± 0.061 | - | 4.651 ± 1.562 | 6.690 ± 0.343 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1024x8x8` | 8.356 ± 0.132 | - | 8.318 ± 0.035 | - | 15.266 ± 0.605 | 20.030 ± 4.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x128x128` | 4.515 ± 0.047 | - | 4.615 ± 0.251 | - | 4.641 ± 0.306 | 5.651 ± 0.498 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x2x2` | 0.003 ± 0.000 | - | 0.003 ± 0.000 | - | 0.007 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x32x32` | 0.135 ± 0.009 | - | 0.136 ± 0.001 | - | 0.185 ± 0.003 | 0.837 ± 0.437 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.001 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x64x24` | 0.118 ± 0.010 | - | 0.118 ± 0.001 | - | 0.171 ± 0.010 | 0.217 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `1x8x8` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.021 ± 0.001 | 0.031 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.000 | - | 0.009 ± 0.000 | 0.022 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.018 ± 0.000 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `3x8x8` | 0.025 ± 0.000 | - | 0.026 ± 0.000 | - | 0.055 ± 0.009 | 0.066 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.000 | - | 0.011 ± 0.000 | 0.024 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x4x4` | 0.011 ± 0.000 | - | 0.013 ± 0.004 | - | 0.023 ± 0.000 | 0.035 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `4x8x8` | 0.033 ± 0.000 | - | 0.034 ± 0.000 | - | 0.065 ± 0.000 | 0.094 ± 0.096 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x128x128` | 36.020 ± 0.768 | - | 36.111 ± 0.193 | - | 36.756 ± 0.361 | 45.228 ± 4.131 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x2x2` | 0.007 ± 0.000 | - | 0.008 ± 0.000 | - | 0.015 ± 0.004 | 0.034 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x32x32` | 1.070 ± 0.014 | - | 1.079 ± 0.038 | - | 1.449 ± 0.034 | 2.200 ± 1.312 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x4x4` | 0.021 ± 0.000 | - | 0.022 ± 0.000 | - | 0.039 ± 0.001 | 0.057 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 1 | `8x8x8` | 0.064 ± 0.001 | - | 0.065 ± 0.000 | - | 0.123 ± 0.012 | 0.200 ± 0.035 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x2x2` | 0.824 ± 0.423 | - | 0.763 ± 0.055 | - | 1.283 ± 0.067 | 2.752 ± 0.056 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x4x4` | 2.842 ± 1.623 | - | 2.867 ± 6.972 | - | 4.473 ± 0.473 | 2.427 ± 0.106 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1024x8x8` | 6.199 ± 1.526 | - | 7.542 ± 3.925 | - | 18.830 ± 2.274 | 8.898 ± 0.747 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x128x128` | 6.204 ± 4.023 | - | 7.104 ± 2.362 | - | 4.601 ± 0.259 | 6.258 ± 2.814 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.008 ± 0.000 | 0.015 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x32x32` | 0.381 ± 0.043 | - | 0.175 ± 0.231 | - | 0.197 ± 0.028 | 0.256 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x4x4` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.002 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x64x24` | 0.117 ± 0.010 | - | 0.118 ± 0.001 | - | 0.184 ± 0.044 | 0.214 ± 0.039 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `1x8x8` | 0.024 ± 0.006 | - | 0.028 ± 0.002 | - | 0.022 ± 0.005 | 0.036 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x2x2` | 0.004 ± 0.000 | - | 0.006 ± 0.001 | - | 0.010 ± 0.000 | 0.022 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x4x4` | 0.009 ± 0.000 | - | 0.011 ± 0.003 | - | 0.022 ± 0.005 | 0.029 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `3x8x8` | 0.030 ± 0.025 | - | 0.026 ± 0.000 | - | 0.051 ± 0.009 | 0.062 ± 0.006 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.005 ± 0.000 | - | 0.011 ± 0.003 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x4x4` | 0.012 ± 0.000 | - | 0.013 ± 0.003 | - | 0.023 ± 0.004 | 0.034 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `4x8x8` | 0.033 ± 0.007 | - | 0.035 ± 0.001 | - | 0.067 ± 0.014 | 0.078 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x128x128` | 22.484 ± 6.372 | - | 20.394 ± 4.060 | - | 55.866 ± 14.164 | 21.377 ± 1.741 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x2x2` | 0.007 ± 0.002 | - | 0.008 ± 0.000 | - | 0.016 ± 0.000 | 0.033 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x32x32` | 0.931 ± 1.255 | - | 0.874 ± 0.207 | - | 2.521 ± 2.398 | 0.895 ± 0.014 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x4x4` | 0.022 ± 0.003 | - | 0.023 ± 0.001 | - | 0.040 ± 0.006 | 0.058 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | c64 | 4 | `8x8x8` | 0.066 ± 0.008 | - | 0.066 ± 0.002 | - | 0.137 ± 0.013 | 0.218 ± 0.110 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x2x2` | 0.494 ± 0.003 | - | 0.502 ± 0.008 | - | 0.619 ± 0.190 | 1.935 ± 0.207 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x4x4` | 1.971 ± 0.010 | - | 2.000 ± 0.184 | - | 2.951 ± 0.747 | 4.020 ± 0.554 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1024x8x8` | 6.725 ± 0.029 | - | 6.747 ± 0.071 | - | 11.857 ± 3.669 | 11.418 ± 0.109 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x128x128` | 1.890 ± 0.053 | - | 1.908 ± 0.163 | - | 1.543 ± 0.066 | 1.485 ± 0.009 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x2x2` | 0.002 ± 0.000 | - | 0.003 ± 0.000 | - | 0.009 ± 0.004 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x32x32` | 0.092 ± 0.013 | - | 0.093 ± 0.000 | - | 0.131 ± 0.016 | 0.164 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x4x4` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.009 ± 0.001 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x64x24` | 0.064 ± 0.003 | - | 0.064 ± 0.001 | - | 0.108 ± 0.006 | 0.133 ± 0.018 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `1x8x8` | 0.008 ± 0.000 | - | 0.008 ± 0.000 | - | 0.017 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.007 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.003 | 0.023 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `3x8x8` | 0.020 ± 0.000 | - | 0.021 ± 0.000 | - | 0.034 ± 0.001 | 0.043 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x2x2` | 0.003 ± 0.000 | - | 0.005 ± 0.002 | - | 0.008 ± 0.000 | 0.019 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x4x4` | 0.009 ± 0.000 | - | 0.010 ± 0.000 | - | 0.017 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `4x8x8` | 0.026 ± 0.000 | - | 0.027 ± 0.005 | - | 0.045 ± 0.001 | 0.054 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x128x128` | 15.225 ± 0.894 | - | 15.009 ± 0.158 | - | 12.286 ± 4.527 | 11.692 ± 0.171 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x2x2` | 0.005 ± 0.000 | - | 0.006 ± 0.000 | - | 0.010 ± 0.000 | 0.026 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x32x32` | 0.730 ± 0.019 | - | 0.734 ± 0.035 | - | 1.006 ± 0.040 | 1.022 ± 0.022 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x4x4` | 0.017 ± 0.000 | - | 0.018 ± 0.000 | - | 0.027 ± 0.000 | 0.041 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 1 | `8x8x8` | 0.052 ± 0.001 | - | 0.052 ± 0.000 | - | 0.083 ± 0.002 | 0.132 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x2x2` | 0.527 ± 0.040 | - | 0.608 ± 0.501 | - | 1.455 ± 0.695 | 1.895 ± 0.124 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x4x4` | 2.717 ± 1.976 | - | 3.030 ± 1.984 | - | 3.220 ± 0.291 | 1.789 ± 0.144 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1024x8x8` | 4.166 ± 0.642 | - | 5.300 ± 2.806 | - | 11.840 ± 3.546 | 6.051 ± 0.221 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x128x128` | 2.608 ± 0.801 | - | 3.134 ± 3.438 | - | 1.629 ± 1.055 | 1.898 ± 0.634 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | 0.010 ± 0.024 | - | 0.007 ± 0.001 | 0.014 ± 0.005 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x32x32` | 0.135 ± 0.213 | - | 0.237 ± 0.013 | - | 0.135 ± 0.011 | 0.190 ± 0.019 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x4x4` | 0.010 ± 0.001 | - | 0.005 ± 0.000 | - | 0.009 ± 0.001 | 0.016 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x64x24` | 0.075 ± 0.016 | - | 0.077 ± 0.003 | - | 0.102 ± 0.010 | 0.126 ± 0.052 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `1x8x8` | 0.011 ± 0.013 | - | 0.009 ± 0.000 | - | 0.017 ± 0.004 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | 0.004 ± 0.000 | - | 0.008 ± 0.000 | 0.018 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x4x4` | 0.008 ± 0.000 | - | 0.009 ± 0.000 | - | 0.014 ± 0.000 | 0.024 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `3x8x8` | 0.024 ± 0.005 | - | 0.021 ± 0.000 | - | 0.035 ± 0.005 | 0.046 ± 0.010 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x2x2` | 0.004 ± 0.000 | - | 0.015 ± 0.001 | - | 0.009 ± 0.002 | 0.019 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x4x4` | 0.011 ± 0.002 | - | 0.011 ± 0.000 | - | 0.017 ± 0.003 | 0.027 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `4x8x8` | 0.027 ± 0.001 | - | 0.027 ± 0.003 | - | 0.055 ± 0.002 | 0.054 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x128x128` | 11.977 ± 3.200 | - | 13.183 ± 2.851 | - | 14.536 ± 2.634 | 6.685 ± 0.247 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x2x2` | 0.015 ± 0.000 | - | 0.019 ± 0.001 | - | 0.011 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x32x32` | 1.038 ± 0.116 | - | 0.446 ± 0.212 | - | 0.990 ± 0.073 | 0.556 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x4x4` | 0.017 ± 0.000 | - | 0.019 ± 0.003 | - | 0.035 ± 0.006 | 0.042 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svd` | - | f64 | 4 | `8x8x8` | 0.053 ± 0.003 | - | 0.054 ± 0.005 | - | 0.275 ± 0.274 | 0.116 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x2x2` | 0.307 ± 0.008 | - | unsupported | - | 0.219 ± 0.002 | 1.256 ± 0.054 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x4x4` | 1.488 ± 0.024 | - | unsupported | - | 1.427 ± 0.029 | 2.456 ± 0.016 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1024x8x8` | 4.179 ± 0.126 | - | unsupported | - | 3.978 ± 0.032 | 5.248 ± 0.200 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x128x128` | 1.019 ± 0.019 | - | unsupported | - | 0.783 ± 0.048 | 1.210 ± 0.303 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x2x2` | 0.001 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.009 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x32x32` | 0.040 ± 0.000 | - | unsupported | - | 0.041 ± 0.001 | 0.054 ± 0.027 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x4x4` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x64x24` | 0.029 ± 0.000 | - | unsupported | - | 0.034 ± 0.001 | 0.039 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `1x8x8` | 0.006 ± 0.001 | - | unsupported | - | 0.009 ± 0.002 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.015 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `3x8x8` | 0.013 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.013 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.010 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `4x8x8` | 0.017 ± 0.000 | - | unsupported | - | 0.020 ± 0.003 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x128x128` | 8.217 ± 0.061 | - | unsupported | - | 6.340 ± 0.089 | 6.390 ± 0.337 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x32x32` | 0.325 ± 0.015 | - | unsupported | - | 0.303 ± 0.022 | 0.313 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.015 ± 0.000 | 0.027 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 1 | `8x8x8` | 0.033 ± 0.000 | - | unsupported | - | 0.034 ± 0.000 | 0.070 ± 0.122 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x2x2` | 0.317 ± 0.024 | - | unsupported | - | 0.241 ± 0.019 | 1.362 ± 0.030 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x4x4` | 1.607 ± 0.049 | - | unsupported | - | 1.410 ± 1.135 | 1.070 ± 0.015 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1024x8x8` | 2.206 ± 0.232 | - | unsupported | - | 6.320 ± 3.410 | 2.736 ± 0.078 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x128x128` | 1.026 ± 0.073 | - | unsupported | - | 1.612 ± 0.818 | 0.787 ± 0.071 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.005 ± 0.000 | 0.012 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x32x32` | 0.045 ± 0.007 | - | unsupported | - | 0.059 ± 0.025 | 0.050 ± 0.007 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x4x4` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.011 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x64x24` | 0.030 ± 0.000 | - | unsupported | - | 0.036 ± 0.001 | 0.044 ± 0.004 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `1x8x8` | 0.005 ± 0.000 | - | unsupported | - | 0.014 ± 0.033 | 0.014 ± 0.002 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.012 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x4x4` | 0.005 ± 0.000 | - | unsupported | - | 0.009 ± 0.000 | 0.017 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `3x8x8` | 0.013 ± 0.003 | - | unsupported | - | 0.056 ± 0.061 | 0.023 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x2x2` | 0.002 ± 0.000 | - | unsupported | - | 0.006 ± 0.000 | 0.014 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x4x4` | 0.007 ± 0.000 | - | unsupported | - | 0.011 ± 0.000 | 0.018 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `4x8x8` | 0.021 ± 0.004 | - | unsupported | - | 0.108 ± 0.131 | 0.029 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x128x128` | 4.621 ± 0.249 | - | unsupported | - | 8.528 ± 3.655 | 3.514 ± 0.419 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x2x2` | 0.003 ± 0.000 | - | unsupported | - | 0.007 ± 0.000 | 0.020 ± 0.003 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x32x32` | 0.183 ± 0.024 | - | unsupported | - | 0.332 ± 0.034 | 0.230 ± 0.028 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x4x4` | 0.012 ± 0.000 | - | unsupported | - | 0.016 ± 0.000 | 0.028 ± 0.001 | - | - |
| cpu/linalg_batch_families | `batched_svdvals` | - | f64 | 4 | `8x8x8` | 0.038 ± 0.002 | - | unsupported | - | 0.106 ± 0.077 | 0.050 ± 0.010 | - | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.771 ± 0.184 | - | unsupported | - | 0.941 ± 0.066 | 1.015 ± 0.036 | 2.465 ± 0.166 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.057 ± 0.003 | - | unsupported | - | 0.090 ± 0.022 | 0.133 ± 0.014 | 0.053 ± 0.005 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.105 ± 0.010 | - | unsupported | - | 0.160 ± 0.111 | 0.180 ± 0.002 | 0.129 ± 0.011 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.222 ± 0.024 | - | unsupported | - | 0.305 ± 0.049 | 0.363 ± 0.005 | 0.500 ± 0.017 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.595 ± 0.017 | - | unsupported | - | 0.912 ± 0.311 | 1.104 ± 0.106 | 3.889 ± 1.753 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.153 ± 0.003 | - | unsupported | - | 0.192 ± 0.062 | 0.173 ± 0.010 | 0.082 ± 0.012 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.253 ± 0.004 | - | unsupported | - | 0.196 ± 0.102 | 0.272 ± 0.042 | 0.228 ± 0.015 | - |
| cpu/linalg_batched | `batched_lu_factor` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.258 ± 0.359 | - | unsupported | - | 0.367 ± 0.315 | 0.548 ± 0.148 | 0.811 ± 0.059 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.433 ± 0.049 | - | unsupported | - | 0.212 ± 0.011 | 0.574 ± 0.124 | 0.426 ± 0.003 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | unsupported | - | 0.049 ± 0.004 | 0.084 ± 0.001 | 0.074 ± 0.014 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.042 ± 0.000 | - | unsupported | - | 0.050 ± 0.004 | 0.133 ± 0.027 | 0.078 ± 0.000 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.133 ± 0.001 | - | unsupported | - | 0.108 ± 0.028 | 0.188 ± 0.015 | 0.203 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.404 ± 0.032 | - | unsupported | - | 0.323 ± 0.270 | 0.770 ± 0.284 | 0.529 ± 0.076 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.032 ± 0.000 | - | unsupported | - | 0.048 ± 0.032 | 0.097 ± 0.036 | 0.060 ± 0.006 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.042 ± 0.000 | - | unsupported | - | 0.059 ± 0.041 | 0.296 ± 0.253 | 0.073 ± 0.004 | - |
| cpu/linalg_batched | `batched_lu_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.132 ± 0.001 | - | unsupported | - | 0.227 ± 0.191 | 0.250 ± 0.098 | 0.202 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x16x16,rhs=1` | 0.199 ± 0.001 | - | 0.201 ± 0.002 | - | 0.097 ± 0.012 | 0.178 ± 0.015 | 0.229 ± 0.008 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x2x2,rhs=1` | 0.021 ± 0.000 | - | 0.023 ± 0.011 | - | 0.037 ± 0.032 | 0.027 ± 0.002 | 0.028 ± 0.001 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x4x4,rhs=1` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.064 ± 0.130 | 0.033 ± 0.006 | 0.041 ± 0.000 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 1 | `1024x8x8,rhs=1` | 0.063 ± 0.001 | - | 0.065 ± 0.001 | - | 0.084 ± 0.078 | 0.093 ± 0.010 | 0.101 ± 0.017 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x16x16,rhs=1` | 0.225 ± 0.020 | - | 0.467 ± 0.391 | - | 0.157 ± 0.125 | 0.510 ± 0.104 | 0.249 ± 0.013 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x2x2,rhs=1` | 0.024 ± 0.005 | - | 0.028 ± 0.003 | - | 0.030 ± 0.004 | 0.025 ± 0.002 | 0.037 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x4x4,rhs=1` | 0.025 ± 0.000 | - | 0.027 ± 0.000 | - | 0.041 ± 0.020 | 0.038 ± 0.005 | 0.044 ± 0.002 | - |
| cpu/linalg_batched | `batched_triangular_solve` | - | f64 | 4 | `1024x8x8,rhs=1` | 0.070 ± 0.011 | - | 0.075 ± 0.002 | - | 0.045 ± 0.011 | 0.091 ± 0.099 | 0.100 ± 0.000 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 1 | `1536x1536` | 41.140 ± 1.029 | - | 39.948 ± 1.687 | - | 25.044 ± 0.582 | 33.865 ± 19.947 | 39.657 ± 9.917 | - |
| cpu/linalg_uncovered | `cholesky` | - | f64 | 4 | `1536x1536` | 32.498 ± 5.113 | - | 37.408 ± 11.143 | - | 26.194 ± 10.989 | 21.372 ± 11.130 | 348.765 ± 27.213 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 1 | `1024x1024` | 24.467 ± 1.251 | - | 20.758 ± 0.597 | - | 7.512 ± 0.106 | 8.513 ± 0.644 | 21.060 ± 0.958 | - |
| cpu/linalg_uncovered | `det` | - | f64 | 4 | `1024x1024` | 22.470 ± 1.953 | - | 18.289 ± 1.324 | - | 7.640 ± 1.714 | 8.275 ± 0.462 | 229.959 ± 52.225 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 1 | `160x160` | 6.297 ± 0.063 | - | 6.262 ± 0.054 | - | 6.830 ± 0.085 | 12.277 ± 7.766 | 6.997 ± 0.360 | - |
| cpu/linalg_uncovered | `eig` | - | f64 | 4 | `160x160` | 13.506 ± 3.643 | - | 11.964 ± 2.131 | - | 8.148 ± 1.280 | 9.221 ± 0.452 | 393.805 ± 419.660 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 1 | `192x192` | 7.175 ± 0.052 | - | 7.260 ± 0.192 | - | 7.685 ± 0.111 | 7.376 ± 0.262 | 7.789 ± 0.163 | - |
| cpu/linalg_uncovered | `eigvals` | - | f64 | 4 | `192x192` | 14.009 ± 3.387 | - | 13.610 ± 1.709 | - | 9.023 ± 3.173 | 8.432 ± 1.013 | 263.509 ± 19.532 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 1 | `512x512` | 15.068 ± 0.079 | - | 15.076 ± 2.696 | - | 20.975 ± 0.164 | 27.999 ± 0.442 | 13.643 ± 0.438 | - |
| cpu/linalg_uncovered | `eigvalsh` | - | f64 | 4 | `512x512` | 19.378 ± 3.783 | - | 18.011 ± 1.832 | - | 26.248 ± 6.340 | 29.119 ± 1.093 | 653.957 ± 65.288 | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `256x128` | 0.336 ± 0.004 | 0.339 ± 0.007 | unsupported | - | 0.317 ± 0.080 | 0.365 ± 0.004 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 1 | `768x384` | 6.325 ± 0.061 | 6.435 ± 0.607 | unsupported | - | 3.926 ± 0.024 | 4.604 ± 0.429 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `256x128` | 0.736 ± 0.048 | 0.736 ± 0.054 | unsupported | - | 0.473 ± 0.148 | 0.586 ± 0.270 | - | - |
| cpu/linalg_uncovered | `householder_qr` | - | f64 | 4 | `768x384` | 8.857 ± 1.069 | 8.431 ± 0.550 | unsupported | - | 4.910 ± 2.155 | 6.689 ± 2.481 | - | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 1 | `768x768` | 36.265 ± 0.566 | - | 36.370 ± 0.990 | - | 9.453 ± 0.166 | 8.875 ± 0.145 | 30.920 ± 1.610 | - |
| cpu/linalg_uncovered | `inv` | - | f64 | 4 | `768x768` | 29.203 ± 2.321 | - | 29.308 ± 0.630 | - | 9.264 ± 0.634 | 9.980 ± 0.692 | 386.037 ± 91.692 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 1 | `768x384,rhs=16` | - | 19.689 ± 1.443 | 19.881 ± 7.112 | - | 5.243 ± 0.096 | 30.263 ± 1.307 | 7.847 ± 0.281 | - |
| cpu/linalg_uncovered | `lstsq` | - | f64 | 4 | `768x384,rhs=16` | - | 16.696 ± 3.758 | 16.411 ± 1.001 | - | 5.977 ± 3.011 | 35.117 ± 0.491 | 124.492 ± 43.360 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 1 | `1024x1024` | 25.195 ± 8.978 | - | 27.762 ± 8.712 | - | 11.831 ± 0.227 | 11.722 ± 1.264 | 24.223 ± 1.852 | - |
| cpu/linalg_uncovered | `lu` | - | f64 | 4 | `1024x1024` | 23.124 ± 0.932 | - | 22.473 ± 3.289 | - | 12.042 ± 2.309 | 17.441 ± 7.511 | 261.965 ± 30.357 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 1 | `2048x2048` | 0.933 ± 0.124 | - | 0.937 ± 0.045 | - | 2.173 ± 0.022 | 6.054 ± 0.310 | 5.988 ± 0.111 | - |
| cpu/linalg_uncovered | `norm_fro` | - | f64 | 4 | `2048x2048` | 0.922 ± 0.115 | - | 0.808 ± 0.060 | - | 2.193 ± 0.019 | 5.324 ± 0.032 | 8.558 ± 0.979 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 1 | `512x256` | 17.929 ± 0.542 | - | 17.346 ± 0.426 | - | 10.757 ± 0.193 | 12.862 ± 0.568 | 21.022 ± 0.418 | - |
| cpu/linalg_uncovered | `pinv` | - | f64 | 4 | `512x256` | 18.280 ± 0.993 | - | 18.077 ± 1.252 | - | 12.063 ± 3.415 | 13.939 ± 0.153 | 973.867 ± 16.055 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 1 | `512x256` | 17.507 ± 0.143 | - | 17.500 ± 0.288 | - | 10.727 ± 0.049 | 12.719 ± 0.277 | 21.060 ± 2.660 | - |
| cpu/linalg_uncovered | `pinv_with_rtol` | - | f64 | 4 | `512x256` | 17.623 ± 0.639 | - | 18.009 ± 1.162 | - | 11.521 ± 4.759 | 13.436 ± 0.853 | 983.033 ± 37.156 | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `256x128` | 1.095 ± 0.026 | 1.227 ± 0.292 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 1 | `768x384` | 27.235 ± 1.300 | 29.057 ± 3.934 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `256x128` | 1.266 ± 0.098 | 1.294 ± 0.100 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr` | - | f64 | 4 | `768x384` | 27.927 ± 13.854 | 23.567 ± 1.650 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `256x128` | 1.124 ± 0.107 | 1.178 ± 0.093 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 1 | `768x384` | 27.668 ± 5.772 | 26.653 ± 0.913 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `256x128` | 1.239 ± 0.071 | 1.270 ± 0.121 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `rank_revealing_qr_deficient` | - | f64 | 4 | `768x384` | 24.070 ± 1.537 | 23.615 ± 1.168 | unsupported | - | unsupported | unsupported | - | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 1 | `1024x1024` | 24.608 ± 0.793 | - | 25.807 ± 3.341 | - | 7.749 ± 0.196 | 8.691 ± 0.752 | 22.114 ± 1.224 | - |
| cpu/linalg_uncovered | `slogdet` | - | f64 | 4 | `1024x1024` | 22.760 ± 1.120 | - | 18.443 ± 2.144 | - | 10.730 ± 12.691 | 8.469 ± 0.127 | 248.070 ± 18.685 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 1 | `768x384` | - | 66.351 ± 11.369 | 60.963 ± 1.564 | - | 34.728 ± 0.456 | 33.576 ± 0.801 | 69.356 ± 7.305 | - |
| cpu/linalg_uncovered | `svd_full` | - | f64 | 4 | `768x384` | - | 66.192 ± 5.292 | 68.622 ± 3.746 | - | 47.882 ± 9.861 | 45.135 ± 2.359 | 1739.304 ± 73.762 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 1 | `4096x4096,rhs=64` | 37.606 ± 0.753 | - | 36.940 ± 0.226 | - | 13.075 ± 0.157 | 69.764 ± 3.640 | 30.026 ± 1.506 | - |
| cpu/linalg_uncovered | `triangular_solve` | - | f64 | 4 | `4096x4096,rhs=64` | 35.838 ± 8.150 | - | 28.528 ± 0.980 | - | 13.263 ± 6.711 | 49.939 ± 3.997 | 109.095 ± 21.551 | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `1024x64` | 0.178 ± 0.006 | 0.179 ± 0.002 | 0.180 ± 0.005 | 1 | 0.057 ± 0.003 | 0.046 ± 0.015 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 1 | `4096x256` | 2.783 ± 0.015 | 2.793 ± 0.042 | 2.784 ± 0.015 | 1 | 0.846 ± 0.016 | 0.438 ± 0.003 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `1024x64` | 0.190 ± 0.016 | 0.186 ± 0.007 | 0.187 ± 0.014 | 1 | 0.140 ± 0.041 | 0.107 ± 0.041 | - | - |
| cpu/neural_public_api | `erf` | - | f32 | 4 | `4096x256` | 2.383 ± 0.605 | 2.113 ± 1.605 | 2.037 ± 0.167 | 1 | 1.646 ± 1.188 | 0.408 ± 0.242 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `1024x64` | 0.085 ± 0.003 | 0.086 ± 0.016 | 0.093 ± 0.018 | 1 | 0.086 ± 0.001 | 0.176 ± 0.004 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 1 | `4096x256` | 1.258 ± 0.005 | 1.258 ± 0.006 | 1.264 ± 0.015 | 1 | 1.372 ± 0.002 | 2.241 ± 0.007 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `1024x64` | 0.127 ± 0.017 | 0.117 ± 0.014 | 0.125 ± 0.003 | 1 | 0.146 ± 0.065 | 0.176 ± 0.119 | - | - |
| cpu/neural_public_api | `gelu` | - | f32 | 4 | `4096x256` | 1.082 ± 0.409 | 1.028 ± 0.046 | 1.017 ± 0.025 | 1 | 1.945 ± 0.573 | 1.353 ± 0.057 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `1024x64` | 0.315 ± 0.095 | 0.277 ± 0.078 | 0.284 ± 0.113 | 1 | 0.298 ± 0.008 | 0.085 ± 0.003 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 1 | `4096x256` | 4.318 ± 0.764 | 4.270 ± 0.536 | 4.237 ± 0.046 | 1 | 4.743 ± 0.023 | 0.866 ± 0.005 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `1024x64` | 0.262 ± 0.005 | 0.264 ± 0.005 | 0.265 ± 0.009 | 1 | 0.293 ± 0.130 | 0.143 ± 0.035 | - | - |
| cpu/neural_public_api | `gelu_tanh` | - | f32 | 4 | `4096x256` | 2.905 ± 0.757 | 2.897 ± 0.255 | 2.887 ± 0.835 | 1 | 3.419 ± 1.484 | 0.515 ± 0.766 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.026 ± 0.031 | 0.025 ± 0.001 | 0.073 ± 0.003 | 11 | 0.051 ± 0.011 | 0.073 ± 0.004 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.429 ± 0.003 | 0.430 ± 0.006 | 0.624 ± 0.011 | 11 | 0.560 ± 0.022 | 0.710 ± 0.149 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.027 ± 0.002 | 0.028 ± 0.002 | 0.081 ± 0.004 | 11 | 0.104 ± 0.008 | 0.121 ± 0.084 | - | - |
| cpu/neural_public_api | `layer_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.313 ± 0.144 | 0.399 ± 0.157 | 1.359 ± 0.931 | 11 | 0.457 ± 0.070 | 0.536 ± 0.358 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.033 ± 0.012 | 0.025 ± 0.001 | 0.050 ± 0.004 | 11 | 0.082 ± 0.004 | 0.060 ± 0.001 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.594 ± 0.067 | 0.569 ± 0.016 | 0.631 ± 0.024 | 11 | 1.786 ± 0.011 | 0.713 ± 0.052 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.026 ± 0.002 | 0.027 ± 0.002 | 0.057 ± 0.003 | 11 | 0.189 ± 0.044 | 0.103 ± 0.052 | - | - |
| cpu/neural_public_api | `layer_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.688 ± 0.272 | 0.894 ± 0.329 | 2.163 ± 0.880 | 11 | 2.550 ± 1.342 | 0.577 ± 0.313 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.079 ± 0.000 | 0.102 ± 0.074 | 0.144 ± 0.024 | 10 | 0.091 ± 0.001 | 0.101 ± 0.004 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.212 ± 0.006 | 1.213 ± 0.006 | 1.378 ± 0.008 | 10 | 1.422 ± 0.005 | 1.163 ± 0.100 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.116 ± 0.014 | 0.102 ± 0.019 | 0.147 ± 0.011 | 10 | 0.141 ± 0.004 | 0.228 ± 0.048 | - | - |
| cpu/neural_public_api | `log_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.024 ± 0.148 | 0.892 ± 0.079 | 1.646 ± 0.605 | 10 | 1.131 ± 0.072 | 0.937 ± 0.767 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.090 ± 0.099 | 0.076 ± 0.001 | 0.093 ± 0.001 | 10 | 0.111 ± 0.012 | 0.099 ± 0.008 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.314 ± 0.008 | 1.314 ± 0.019 | 1.219 ± 0.017 | 10 | 2.463 ± 0.055 | 1.178 ± 0.063 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.104 ± 0.004 | 0.109 ± 0.014 | 0.111 ± 0.013 | 10 | 0.228 ± 0.088 | 0.189 ± 0.064 | - | - |
| cpu/neural_public_api | `log_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.311 ± 0.972 | 1.095 ± 0.111 | 2.331 ± 0.405 | 10 | 2.104 ± 1.393 | 0.889 ± 0.496 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.168 ± 0.070 | 0.142 ± 0.042 | 0.156 ± 0.038 | 13 | unsupported | 0.122 ± 0.014 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 2.083 ± 0.008 | 2.078 ± 0.029 | 1.660 ± 0.023 | 13 | unsupported | 1.476 ± 0.017 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.165 ± 0.007 | 0.162 ± 0.007 | 0.184 ± 0.015 | 13 | unsupported | 0.240 ± 0.035 | - | - |
| cpu/neural_public_api | `masked_softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.649 ± 0.570 | 1.570 ± 0.075 | 2.212 ± 0.809 | 13 | unsupported | 1.085 ± 0.461 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.136 ± 0.057 | 0.136 ± 0.001 | 0.115 ± 0.008 | 13 | unsupported | 0.115 ± 0.001 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 2.323 ± 0.088 | 2.319 ± 0.024 | 1.611 ± 0.015 | 13 | unsupported | 1.509 ± 0.015 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.168 ± 0.028 | 0.174 ± 0.014 | 0.130 ± 0.003 | 13 | unsupported | 0.192 ± 0.073 | - | - |
| cpu/neural_public_api | `masked_softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.941 ± 1.026 | 1.750 ± 0.203 | 2.310 ± 0.167 | 13 | unsupported | 1.157 ± 0.688 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.012 ± 0.011 | 0.013 ± 0.000 | 0.016 ± 0.005 | 3 | 0.007 ± 0.000 | 0.047 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.093 ± 0.002 | 0.094 ± 0.005 | 0.110 ± 0.005 | 3 | 0.065 ± 0.005 | 0.241 ± 0.075 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.012 ± 0.000 | 0.013 ± 0.002 | 0.015 ± 0.001 | 3 | 0.062 ± 0.003 | 0.048 ± 0.019 | - | - |
| cpu/neural_public_api | `reduce_mean_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.102 ± 0.050 | 0.131 ± 0.075 | 0.330 ± 0.204 | 3 | 0.122 ± 0.010 | 0.275 ± 0.195 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.012 ± 0.000 | 0.013 ± 0.001 | 0.013 ± 0.001 | 3 | 0.010 ± 0.010 | 0.040 ± 0.005 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.106 ± 0.003 | 0.107 ± 0.005 | 0.107 ± 0.006 | 3 | 0.134 ± 0.004 | 0.174 ± 0.021 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.014 ± 0.002 | 0.014 ± 0.001 | 0.013 ± 0.005 | 3 | 0.070 ± 0.007 | 0.057 ± 0.037 | - | - |
| cpu/neural_public_api | `reduce_mean_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.232 ± 0.055 | 0.227 ± 0.069 | 0.215 ± 0.048 | 3 | 0.324 ± 0.135 | 0.135 ± 0.032 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.014 ± 0.000 | 0.015 ± 0.001 | 0.038 ± 0.000 | 7 | 0.027 ± 0.000 | 0.065 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 0.265 ± 0.006 | 0.261 ± 0.005 | 0.340 ± 0.003 | 7 | 0.344 ± 0.009 | 0.654 ± 0.137 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.016 ± 0.001 | 0.016 ± 0.001 | 0.043 ± 0.005 | 7 | 0.183 ± 0.022 | 0.167 ± 0.009 | - | - |
| cpu/neural_public_api | `rms_norm_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 0.194 ± 0.125 | 0.151 ± 0.247 | 0.469 ± 0.777 | 7 | 0.511 ± 0.083 | 0.782 ± 0.025 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.014 ± 0.004 | 0.014 ± 0.000 | 0.027 ± 0.001 | 7 | 0.064 ± 0.002 | 0.060 ± 0.001 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 0.426 ± 0.013 | 0.410 ± 0.008 | 0.346 ± 0.008 | 7 | 1.468 ± 0.022 | 0.698 ± 0.045 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.016 ± 0.002 | 0.015 ± 0.001 | 0.031 ± 0.003 | 7 | 0.268 ± 0.080 | 0.161 ± 0.011 | - | - |
| cpu/neural_public_api | `rms_norm_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 0.727 ± 0.172 | 0.556 ± 0.255 | 0.828 ± 0.341 | 7 | 2.263 ± 0.458 | 0.707 ± 0.233 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `1024x64` | 0.050 ± 0.001 | 0.050 ± 0.002 | 0.051 ± 0.001 | 1 | 0.078 ± 0.003 | 0.087 ± 0.015 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 1 | `4096x256` | 0.766 ± 0.005 | 0.767 ± 0.005 | 0.789 ± 0.041 | 1 | 1.236 ± 0.012 | 0.794 ± 0.123 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `1024x64` | 0.045 ± 0.048 | 0.074 ± 0.029 | 0.092 ± 0.016 | 1 | 0.135 ± 0.057 | 0.162 ± 0.052 | - | - |
| cpu/neural_public_api | `sigmoid` | - | f32 | 4 | `4096x256` | 0.681 ± 0.032 | 0.764 ± 0.267 | 0.678 ± 0.024 | 1 | 1.200 ± 0.895 | 0.853 ± 0.485 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `1024x64` | 0.053 ± 0.002 | 0.052 ± 0.001 | 0.053 ± 0.003 | 1 | 0.082 ± 0.005 | 0.093 ± 0.021 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 1 | `4096x256` | 0.806 ± 0.005 | 0.801 ± 0.006 | 0.805 ± 0.020 | 1 | 1.251 ± 0.017 | 1.022 ± 0.275 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `1024x64` | 0.087 ± 0.016 | 0.084 ± 0.017 | 0.101 ± 0.008 | 1 | 0.137 ± 0.068 | 0.200 ± 0.033 | - | - |
| cpu/neural_public_api | `silu` | - | f32 | 4 | `4096x256` | 0.719 ± 0.026 | 0.701 ± 0.052 | 0.779 ± 0.469 | 1 | 1.665 ± 1.335 | 0.501 ± 0.074 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.071 ± 0.003 | 0.076 ± 0.018 | 0.138 ± 0.009 | 9 | 0.098 ± 0.086 | 0.106 ± 0.002 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 1.289 ± 0.008 | 1.299 ± 0.027 | 1.655 ± 0.989 | 9 | 1.682 ± 0.068 | 1.119 ± 0.005 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.085 ± 0.009 | 0.086 ± 0.043 | 0.152 ± 0.013 | 9 | 0.141 ± 0.002 | 0.218 ± 0.093 | - | - |
| cpu/neural_public_api | `softmax_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 1.132 ± 0.483 | 0.973 ± 0.342 | 1.817 ± 0.490 | 9 | 1.387 ± 0.950 | 1.457 ± 0.099 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.075 ± 0.008 | 0.073 ± 0.005 | 0.100 ± 0.066 | 9 | 0.210 ± 0.002 | 0.096 ± 0.001 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 1.306 ± 0.063 | 1.311 ± 0.030 | 1.283 ± 0.063 | 9 | 10.138 ± 0.153 | 1.226 ± 0.154 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.099 ± 0.012 | 0.105 ± 0.031 | 0.113 ± 0.012 | 9 | 0.237 ± 0.068 | 0.234 ± 0.039 | - | - |
| cpu/neural_public_api | `softmax_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 1.147 ± 0.065 | 1.117 ± 0.448 | 1.756 ± 0.122 | 9 | 5.214 ± 0.836 | 2.017 ± 0.582 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `1024x64` | 0.226 ± 0.009 | 0.224 ± 0.003 | 0.232 ± 0.034 | 1 | 0.287 ± 0.034 | 0.323 ± 0.039 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 1 | `4096x256` | 3.531 ± 0.046 | 3.556 ± 0.143 | 3.530 ± 0.013 | 1 | 4.456 ± 0.020 | 3.958 ± 0.048 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `1024x64` | 0.252 ± 0.004 | 0.252 ± 0.003 | 0.256 ± 0.006 | 1 | 0.323 ± 0.092 | 0.404 ± 0.286 | - | - |
| cpu/neural_public_api | `softplus` | - | f32 | 4 | `4096x256` | 2.717 ± 0.197 | 2.740 ± 0.403 | 2.648 ± 0.171 | 1 | 3.519 ± 0.435 | 2.962 ± 0.752 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `1024x64` | 0.565 ± 0.024 | 0.590 ± 0.032 | 0.547 ± 0.030 | 43 | 0.118 ± 0.001 | 0.095 ± 0.005 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 1 | `4096x256` | 9.103 ± 0.430 | 9.119 ± 0.109 | 8.964 ± 0.151 | 49 | 2.233 ± 0.016 | 1.310 ± 0.222 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `1024x64` | 0.818 ± 0.011 | 0.807 ± 0.015 | 0.804 ± 0.027 | 43 | 0.244 ± 0.023 | 0.181 ± 0.017 | - | - |
| cpu/neural_public_api | `take_along_axis_contiguous_axis` | contiguous_axis | f32 | 4 | `4096x256` | 10.664 ± 0.659 | 10.184 ± 0.914 | 8.868 ± 0.769 | 49 | 1.591 ± 0.034 | 0.696 ± 0.200 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `1024x64` | 0.551 ± 0.032 | 0.557 ± 0.045 | 0.529 ± 0.003 | 43 | 0.151 ± 0.002 | 0.096 ± 0.001 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 1 | `4096x256` | 9.537 ± 0.356 | 9.569 ± 5.281 | 15.371 ± 2.659 | 49 | 3.155 ± 0.112 | 1.405 ± 0.236 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `1024x64` | 0.811 ± 0.033 | 0.795 ± 0.010 | 0.794 ± 0.036 | 43 | 0.301 ± 0.079 | 0.175 ± 0.047 | - | - |
| cpu/neural_public_api | `take_along_axis_strided_axis` | strided_axis | f32 | 4 | `4096x256` | 9.078 ± 0.705 | 9.618 ± 0.336 | 10.344 ± 1.068 | 49 | 2.484 ± 0.516 | 0.788 ± 1.089 | - | - |
| cpu/output_reuse | `add_into` | - | f64 | 1 | `33554432` | 18.161 ± 0.383 | - | unsupported | - | 17.400 ± 0.485 | - | 16.090 ± 0.956 | 16.068 ± 0.353 |
| cpu/output_reuse | `add_into` | - | f64 | 4 | `33554432` | 22.051 ± 3.308 | - | unsupported | - | 24.525 ± 2.711 | - | 18.697 ± 0.768 | 19.385 ± 1.156 |
| cpu/output_reuse | `conj_into` | - | c64 | 1 | `16777216` | 11.753 ± 1.229 | - | unsupported | - | 11.414 ± 0.297 | - | 12.559 ± 0.987 | 11.813 ± 1.360 |
| cpu/output_reuse | `conj_into` | - | c64 | 4 | `16777216` | 16.219 ± 4.311 | - | unsupported | - | 13.466 ± 1.650 | - | 12.239 ± 1.817 | 12.236 ± 0.476 |
| cpu/output_reuse | `copy_read_into` | - | f64 | 1 | `33554432` | 12.091 ± 1.829 | - | unsupported | - | 11.058 ± 0.517 | - | 11.664 ± 1.908 | - |
| cpu/output_reuse | `copy_read_into` | - | f64 | 4 | `33554432` | 15.639 ± 3.684 | - | unsupported | - | 13.876 ± 1.533 | - | 11.034 ± 1.496 | - |
| cpu/output_reuse | `div_into` | - | f64 | 1 | `33554432` | 18.179 ± 0.395 | - | unsupported | - | 17.692 ± 0.513 | - | 20.710 ± 0.633 | 23.325 ± 2.481 |
| cpu/output_reuse | `div_into` | - | f64 | 4 | `33554432` | 21.102 ± 0.589 | - | unsupported | - | 22.374 ± 1.575 | - | 18.085 ± 0.557 | 18.605 ± 2.261 |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 1 | `1024x1024` | 50.087 ± 0.594 | - | unsupported | - | 11.101 ± 0.330 | - | 52.030 ± 2.598 | - |
| cpu/output_reuse | `dot_general_read_into` | - | f64 | 4 | `1024x1024` | 26.474 ± 5.767 | - | unsupported | - | 17.819 ± 6.347 | - | 35.526 ± 5.099 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 1 | `1024x1024` | 50.774 ± 6.688 | - | unsupported | - | 12.268 ± 1.078 | - | 51.081 ± 1.942 | - |
| cpu/output_reuse | `dot_general_read_into_accum` | - | f64 | 4 | `1024x1024` | 26.343 ± 1.860 | - | unsupported | - | 17.995 ± 4.458 | - | 36.983 ± 10.249 | - |
| cpu/output_reuse | `mul_into` | - | f64 | 1 | `33554432` | 18.917 ± 0.883 | - | unsupported | - | 17.721 ± 0.683 | - | 19.196 ± 1.641 | 22.746 ± 2.819 |
| cpu/output_reuse | `mul_into` | - | f64 | 4 | `33554432` | 25.039 ± 4.834 | - | unsupported | - | 24.643 ± 4.177 | - | 17.980 ± 0.760 | 19.290 ± 1.463 |
| cpu/output_reuse | `neg_into` | - | f64 | 1 | `33554432` | 13.694 ± 1.657 | - | unsupported | - | 11.801 ± 1.878 | - | 15.186 ± 3.611 | 13.608 ± 0.779 |
| cpu/output_reuse | `neg_into` | - | f64 | 4 | `33554432` | 17.128 ± 4.231 | - | unsupported | - | 15.788 ± 2.063 | - | 12.338 ± 6.036 | 12.643 ± 0.607 |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `256x256,rhs=16` | 0.532 ± 0.019 | unsupported | unsupported | - | 0.280 ± 0.003 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 1 | `768x768,rhs=16` | 10.170 ± 0.201 | unsupported | unsupported | - | 3.446 ± 0.034 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `256x256,rhs=16` | 1.013 ± 0.134 | unsupported | unsupported | - | 0.739 ± 0.303 | unsupported | - | - |
| cpu/output_reuse | `solve_read_into` | - | f64 | 4 | `768x768,rhs=16` | 10.387 ± 0.840 | unsupported | unsupported | - | 5.029 ± 1.332 | unsupported | - | - |
| cpu/output_reuse | `sub_into` | - | f64 | 1 | `33554432` | 18.357 ± 0.358 | - | unsupported | - | 18.026 ± 1.169 | - | 15.567 ± 0.143 | 16.135 ± 0.870 |
| cpu/output_reuse | `sub_into` | - | f64 | 4 | `33554432` | 22.364 ± 2.419 | - | unsupported | - | 21.938 ± 1.136 | - | 18.488 ± 0.338 | 19.789 ± 2.576 |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 1 | `8192x1 -> 8192x4096` | 8.361 ± 0.264 | - | 0.001 ± 0.000 | - | 5.960 ± 0.073 | 5.727 ± 0.079 | 14.657 ± 0.292 | - |
| cpu/structural_shape | `broadcast_in_dim` | - | f64 | 4 | `8192x1 -> 8192x4096` | 10.919 ± 2.543 | - | 0.001 ± 0.000 | - | 6.574 ± 2.461 | 6.127 ± 0.660 | 15.762 ± 1.375 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 1 | `33554432` | 8.971 ± 1.523 | - | 9.223 ± 0.212 | - | 9.785 ± 0.076 | 8.987 ± 0.585 | 9.824 ± 3.373 | - |
| cpu/structural_shape | `cast_f64_f32` | - | f64->f32 | 4 | `33554432` | 8.711 ± 2.891 | - | 9.364 ± 1.411 | - | 10.825 ± 3.212 | 11.095 ± 1.269 | 12.430 ± 0.784 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 1 | `8192 -> 8192x8192` | 11.813 ± 1.692 | - | 12.124 ± 0.263 | - | 11.835 ± 0.443 | 17.154 ± 2.043 | 11.997 ± 0.272 | - |
| cpu/structural_shape | `embed_diagonal` | - | f64 | 4 | `8192 -> 8192x8192` | 9.890 ± 0.880 | - | 9.587 ± 0.718 | - | 13.316 ± 4.131 | 14.228 ± 4.393 | 18.617 ± 18.458 | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 1 | `8388608x2x2 -> 8388608x2` | 5.546 ± 0.127 | - | 6.083 ± 0.250 | - | 9.936 ± 0.102 | 9.049 ± 0.232 | - | - |
| cpu/structural_shape | `extract_diagonal` | - | f64 | 4 | `8388608x2x2 -> 8388608x2` | 6.360 ± 0.141 | - | 5.731 ± 0.888 | - | 10.707 ± 2.238 | 9.426 ± 0.301 | - | - |
| cpu/structural_shape | `reshape` | - | f64 | 1 | `33554432 -> 8192x4096` | 11.301 ± 0.909 | - | 0.001 ± 0.001 | - | 12.165 ± 0.406 | 12.045 ± 0.229 | 12.508 ± 8.519 | - |
| cpu/structural_shape | `reshape` | - | f64 | 4 | `33554432 -> 8192x4096` | 12.272 ± 2.684 | - | 0.001 ± 0.000 | - | 15.403 ± 2.628 | 11.893 ± 2.139 | 11.602 ± 0.828 | - |
| cpu/structural_shape | `transpose` | - | f64 | 1 | `4096x4096` | 36.012 ± 4.644 | - | 0.001 ± 0.000 | - | 46.511 ± 3.531 | 48.895 ± 0.529 | 220.311 ± 15.016 | 33.622 ± 7.532 |
| cpu/structural_shape | `transpose` | - | f64 | 4 | `4096x4096` | 14.881 ± 2.586 | - | 0.001 ± 0.000 | - | 69.737 ± 17.511 | 33.830 ± 5.279 | 227.136 ± 23.698 | 17.445 ± 1.258 |
| cpu/structural_shape | `tril` | - | f64 | 1 | `4096x4096` | 8.338 ± 0.291 | - | 8.946 ± 2.845 | - | 8.392 ± 0.141 | 6.263 ± 0.050 | 9.429 ± 0.461 | - |
| cpu/structural_shape | `tril` | - | f64 | 4 | `4096x4096` | 6.007 ± 0.252 | - | 6.733 ± 1.352 | - | 7.062 ± 0.303 | 6.684 ± 1.654 | 14.298 ± 3.476 | - |
| cpu/structural_shape | `triu` | - | f64 | 1 | `4096x4096` | 8.580 ± 0.773 | - | 8.211 ± 0.196 | - | 7.720 ± 0.156 | 6.041 ± 0.248 | 10.614 ± 7.206 | - |
| cpu/structural_shape | `triu` | - | f64 | 4 | `4096x4096` | 5.333 ± 0.825 | - | 7.049 ± 1.796 | - | 7.191 ± 0.564 | 6.412 ± 1.348 | 12.645 ± 2.394 | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 1 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | - | - |
| cpu/view_metadata | `broadcast_in_dim_view` | - | f64 | 4 | `8192x1 -> 8192x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | - | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 1 | `33554432 -> 8192x4096` | 0.001 ± 0.004 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `reshape_view` | - | f64 | 4 | `33554432 -> 8192x4096` | 0.001 ± 0.001 | - | unsupported | - | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 1 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `slice_view` | - | f64 | 4 | `4194304 -> 2096128` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 1 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.001 ± 0.000 | - | 0.000 ± 0.000 | - |
| cpu/view_metadata | `transpose_view` | - | f64 | 4 | `4096x4096` | 0.000 ± 0.000 | - | unsupported | - | 0.002 ± 0.000 | - | 0.000 ± 0.000 | - |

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
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 4.902416 | 306401.00 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.152250 | 259515.63 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 5.293084 | 330817.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 6.707500 | 419218.75 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.748250 | 171765.62 |
| masked_log_softmax_contiguous_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.887500 | 180468.75 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 16 | 8.143584 | 508974.00 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs direct API (ms) | 16 | 4.819750 | 301234.38 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 16 | 3.966083 | 247880.19 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 16 | 8.227666 | 514229.12 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs direct API (ms) | 16 | 2.907917 | 181744.81 |
| masked_log_softmax_strided_axis | f64 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 16 | 2.512000 | 157000.00 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 13.174375 | 823398.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 14.040167 | 877510.44 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 11.622500 | 726406.25 |
| reduce_sum_squares_contiguous_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 11.540000 | 721250.00 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs direct API (ms) | 16 | 15.348042 | 959252.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 1 | tenferro-rs eager mode (ms) | 16 | 14.942042 | 933877.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs direct API (ms) | 16 | 24.652458 | 1540778.62 |
| reduce_sum_squares_strided_axis | f64 | `2048x2048` | 4 | tenferro-rs eager mode (ms) | 16 | 24.000583 | 1500036.44 |
| householder_qr | f64 | `256x128` | 1 | JAX Python (XLA CPU) (ms) | 16 | 5.844167 | 365260.44 |
| householder_qr | f64 | `256x128` | 1 | PyTorch Python (ms) | 16 | 5.066958 | 316684.88 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 5.380292 | 336268.25 |
| householder_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 5.426417 | 339151.06 |
| householder_qr | f64 | `768x384` | 1 | JAX Python (XLA CPU) (ms) | 16 | 73.668583 | 4604286.44 |
| householder_qr | f64 | `768x384` | 1 | PyTorch Python (ms) | 16 | 62.811292 | 3925705.75 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 101.192625 | 6324539.06 |
| householder_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 102.959333 | 6434958.31 |
| householder_qr | f64 | `256x128` | 4 | JAX Python (XLA CPU) (ms) | 16 | 9.368959 | 585559.94 |
| householder_qr | f64 | `256x128` | 4 | PyTorch Python (ms) | 16 | 7.566458 | 472903.62 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 11.768291 | 735518.19 |
| householder_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 11.777458 | 736091.12 |
| householder_qr | f64 | `768x384` | 4 | JAX Python (XLA CPU) (ms) | 16 | 107.024292 | 6689018.25 |
| householder_qr | f64 | `768x384` | 4 | PyTorch Python (ms) | 16 | 78.567792 | 4910487.00 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 141.707750 | 8856734.38 |
| householder_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 134.890500 | 8430656.25 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.515584 | 1094724.00 |
| rank_revealing_qr | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 19.627500 | 1226718.75 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 435.754417 | 27234651.06 |
| rank_revealing_qr | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 464.918417 | 29057401.06 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 20.260708 | 1266294.25 |
| rank_revealing_qr | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 20.709291 | 1294330.69 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 446.839666 | 27927479.12 |
| rank_revealing_qr | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 377.074292 | 23567143.25 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs direct API (ms) | 16 | 17.991292 | 1124455.75 |
| rank_revealing_qr_deficient | f64 | `256x128` | 1 | tenferro-rs eager mode (ms) | 16 | 18.847166 | 1177947.88 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs direct API (ms) | 16 | 442.683167 | 27667697.94 |
| rank_revealing_qr_deficient | f64 | `768x384` | 1 | tenferro-rs eager mode (ms) | 16 | 426.449958 | 26653122.38 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs direct API (ms) | 16 | 19.830125 | 1239382.81 |
| rank_revealing_qr_deficient | f64 | `256x128` | 4 | tenferro-rs eager mode (ms) | 16 | 20.321292 | 1270080.75 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs direct API (ms) | 16 | 385.125750 | 24070359.38 |
| rank_revealing_qr_deficient | f64 | `768x384` | 4 | tenferro-rs eager mode (ms) | 16 | 377.844375 | 23615273.44 |
| erf | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.922708 | 45667.31 |
| erf | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.621416 | 56584.62 |
| erf | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 11.380417 | 177819.02 |
| erf | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 11.445458 | 178835.28 |
| erf | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 11.516375 | 179943.36 |
| erf | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 3.501625 | 437703.12 |
| erf | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 6.767250 | 845906.25 |
| erf | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 22.266791 | 2783348.88 |
| erf | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 22.341083 | 2792635.38 |
| erf | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 22.275708 | 2784463.50 |
| erf | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.823083 | 106610.67 |
| erf | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.987583 | 140430.98 |
| erf | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 12.143041 | 189735.02 |
| erf | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.901458 | 185960.28 |
| erf | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 11.950417 | 186725.27 |
| erf | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 3.264375 | 408046.88 |
| erf | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 13.165042 | 1645630.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 19.064250 | 2383031.25 |
| erf | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 16.907583 | 2113447.88 |
| erf | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 16.294583 | 2036822.88 |
| gelu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 11.241625 | 175650.39 |
| gelu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.530084 | 86407.56 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.422875 | 84732.42 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 5.494500 | 85851.56 |
| gelu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.937083 | 92766.92 |
| gelu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 17.926625 | 2240828.12 |
| gelu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.975875 | 1371984.38 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.065375 | 1258171.88 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.060625 | 1257578.12 |
| gelu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.110084 | 1263760.50 |
| gelu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.287750 | 176371.09 |
| gelu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.351041 | 146110.02 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 8.133125 | 127080.08 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 7.508583 | 117321.61 |
| gelu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.010083 | 125157.55 |
| gelu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 10.827708 | 1353463.50 |
| gelu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 15.559917 | 1944989.62 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.656250 | 1082031.25 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.225792 | 1028224.00 |
| gelu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 8.133084 | 1016635.50 |
| gelu_tanh | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.456500 | 85257.81 |
| gelu_tanh | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 19.080416 | 298131.50 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 20.184250 | 315378.91 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 17.728541 | 277008.45 |
| gelu_tanh | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 18.181792 | 284090.50 |
| gelu_tanh | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.928500 | 866062.50 |
| gelu_tanh | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 37.945791 | 4743223.88 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 34.545000 | 4318125.00 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 34.158833 | 4269854.12 |
| gelu_tanh | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 33.899125 | 4237390.62 |
| gelu_tanh | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 9.123917 | 142561.20 |
| gelu_tanh | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 18.781792 | 293465.50 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 16.777000 | 262140.63 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.864167 | 263502.61 |
| gelu_tanh | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 16.945792 | 264778.00 |
| gelu_tanh | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.118500 | 514812.50 |
| gelu_tanh | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 27.348084 | 3418510.50 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 23.243000 | 2905375.00 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 23.177875 | 2897234.38 |
| gelu_tanh | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 23.097833 | 2887229.12 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.653084 | 72704.44 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 3.239750 | 50621.09 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 1.638250 | 25597.66 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.609708 | 25151.69 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 4.655209 | 72737.64 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.681625 | 710203.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 4.483500 | 560437.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.434208 | 429276.00 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.443042 | 430380.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 4.992333 | 624041.62 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 7.749791 | 121090.48 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 6.667625 | 104181.64 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.754416 | 27412.75 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.783041 | 27860.02 |
| layer_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.197834 | 81216.16 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.290708 | 536338.50 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 3.657833 | 457229.12 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 2.506375 | 313296.88 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 3.190458 | 398807.25 |
| layer_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 10.870250 | 1358781.25 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.871167 | 60486.98 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.263958 | 82249.34 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 2.117709 | 33089.20 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 1.570416 | 24537.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.188584 | 49821.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.703916 | 712989.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 14.284750 | 1785593.75 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 4.748708 | 593588.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 4.549916 | 568739.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 5.045875 | 630734.38 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 6.591583 | 102993.48 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 12.086000 | 188843.75 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.665416 | 26022.12 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.728542 | 27008.47 |
| layer_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 3.657375 | 57146.48 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.615917 | 576989.62 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 20.397167 | 2549645.88 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.500708 | 687588.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.149292 | 893661.50 |
| layer_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 17.305458 | 2163182.25 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.494833 | 101481.77 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.832958 | 91139.97 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.031500 | 78617.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 6.540000 | 102187.50 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 9.203625 | 143806.64 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.305416 | 1163177.00 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.377958 | 1422244.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 9.694583 | 1211822.88 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 9.702334 | 1212791.75 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 11.025542 | 1378192.75 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.579750 | 227808.59 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.027084 | 141048.19 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 7.432875 | 116138.67 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.559042 | 102485.03 |
| log_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.416458 | 147132.16 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.495333 | 936916.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.051667 | 1131458.38 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 8.191125 | 1023890.62 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.133916 | 891739.50 |
| log_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 13.165292 | 1645661.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.364334 | 99442.72 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.082791 | 110668.61 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 5.780709 | 90323.58 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.873583 | 76149.73 |
| log_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 5.933167 | 92705.73 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.426625 | 1178328.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 19.700583 | 2462572.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.515459 | 1314432.38 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.510458 | 1313807.25 |
| log_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 9.755084 | 1219385.50 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.113292 | 189270.19 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 14.561875 | 227529.30 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.627375 | 103552.73 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.945542 | 108524.09 |
| log_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.133333 | 111458.33 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 7.110833 | 888854.12 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 16.829958 | 2103744.75 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 10.484375 | 1310546.88 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.757500 | 1094687.50 |
| log_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 18.648500 | 2331062.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.830750 | 122355.47 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 10.756500 | 168070.31 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 9.104916 | 142264.31 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 9.963917 | 155686.20 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.809417 | 1476177.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 16.662709 | 2082838.62 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 16.623709 | 2077963.63 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.282708 | 1660338.50 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 15.374708 | 240229.81 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 10.551875 | 164873.05 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 10.378750 | 162167.97 |
| masked_softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 11.801750 | 184402.34 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 8.678417 | 1084802.12 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 13.189083 | 1648635.38 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 12.556542 | 1569567.75 |
| masked_softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 17.692083 | 2211510.38 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 7.359917 | 114998.70 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 8.711833 | 136122.39 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 8.692292 | 135817.06 |
| masked_softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 7.345083 | 114766.92 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 12.074750 | 1509343.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 18.584542 | 2323067.75 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 18.555458 | 2319432.25 |
| masked_softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 12.891541 | 1611442.62 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.268000 | 191687.50 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 10.740458 | 167819.66 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 11.116750 | 173699.22 |
| masked_softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 8.350458 | 130475.91 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 9.257791 | 1157223.88 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 15.529041 | 1941130.12 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 14.003792 | 1750474.00 |
| masked_softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 18.483417 | 2310427.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.009417 | 47022.14 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.479458 | 7491.53 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.798917 | 12483.08 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.807042 | 12610.03 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.015041 | 15860.02 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.928042 | 241005.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 0.521167 | 65145.88 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.745042 | 93130.25 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.750291 | 93786.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.878167 | 109770.88 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.064584 | 47884.12 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 3.964917 | 61951.83 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.771916 | 12061.19 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.826666 | 12916.66 |
| reduce_mean_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.976000 | 15250.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 2.201750 | 275218.75 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 0.977000 | 122125.00 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 0.813083 | 101635.38 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.048333 | 131041.62 |
| reduce_mean_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 2.642292 | 330286.50 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 2.556625 | 39947.27 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 0.651833 | 10184.89 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.783333 | 12239.58 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.813666 | 12713.53 |
| reduce_mean_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 0.848333 | 13255.20 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 1.393250 | 174156.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 1.075708 | 134463.50 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 0.848750 | 106093.75 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 0.856917 | 107114.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 0.854584 | 106823.00 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 3.666417 | 57287.77 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 4.485750 | 70089.84 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 0.871459 | 13616.55 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.892375 | 13943.36 |
| reduce_mean_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 0.863667 | 13494.80 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 1.081917 | 135239.62 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 2.595792 | 324474.00 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.856667 | 232083.38 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.819250 | 227406.25 |
| reduce_mean_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 1.717333 | 214666.62 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 4.189083 | 65454.42 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 1.733833 | 27091.14 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.918875 | 14357.42 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.931667 | 14557.30 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 2.433500 | 38023.44 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.233375 | 654171.88 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 2.750541 | 343817.62 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 2.120958 | 265119.75 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 2.091666 | 261458.25 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.722792 | 340349.00 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.681375 | 166896.48 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 11.736125 | 183376.95 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.026500 | 16039.06 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 1.028833 | 16075.52 |
| rms_norm_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 2.726292 | 42598.31 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.255208 | 781901.00 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 4.084875 | 510609.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 1.548875 | 193609.38 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 1.204500 | 150562.50 |
| rms_norm_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 3.748292 | 468536.50 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 3.821250 | 59707.03 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.099333 | 64052.08 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 0.885167 | 13830.73 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 0.889416 | 13897.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 1.719958 | 26874.34 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 5.582625 | 697828.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 11.742666 | 1467833.25 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 3.409875 | 426234.38 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 3.279084 | 409885.50 |
| rms_norm_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 2.764625 | 345578.12 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.306708 | 161042.31 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 17.129792 | 267653.00 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 1.038125 | 16220.70 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 0.954292 | 14910.81 |
| rms_norm_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 1.999042 | 31235.03 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.654375 | 706796.88 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 18.101750 | 2262718.75 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.813417 | 726677.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 4.447625 | 555953.12 |
| rms_norm_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.622042 | 827755.25 |
| sigmoid | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.598209 | 87472.02 |
| sigmoid | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 4.986125 | 77908.20 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.172041 | 49563.14 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.189000 | 49828.12 |
| sigmoid | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.239208 | 50612.62 |
| sigmoid | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 6.352625 | 794078.12 |
| sigmoid | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 9.886500 | 1235812.50 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.129875 | 766234.38 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.134917 | 766864.62 |
| sigmoid | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.315375 | 789421.88 |
| sigmoid | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 10.343916 | 161623.69 |
| sigmoid | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.610542 | 134539.72 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 2.890625 | 45166.02 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 4.738917 | 74045.58 |
| sigmoid | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 5.916791 | 92449.86 |
| sigmoid | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.820208 | 852526.00 |
| sigmoid | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 9.602333 | 1200291.62 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.448708 | 681088.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 6.109500 | 763687.50 |
| sigmoid | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 5.422875 | 677859.38 |
| silu | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 5.932583 | 92696.61 |
| silu | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 5.242666 | 81916.66 |
| silu | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 3.380125 | 52814.45 |
| silu | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 3.296416 | 51506.50 |
| silu | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 3.384583 | 52884.11 |
| silu | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.173250 | 1021656.25 |
| silu | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 10.005709 | 1250713.62 |
| silu | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 6.444500 | 805562.50 |
| silu | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 6.411417 | 801427.12 |
| silu | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 6.437834 | 804729.25 |
| silu | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 12.791917 | 199873.70 |
| silu | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 8.799417 | 137490.89 |
| silu | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.548916 | 86701.81 |
| silu | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.363334 | 83802.09 |
| silu | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 6.447583 | 100743.48 |
| silu | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 4.004959 | 500619.88 |
| silu | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 13.323208 | 1665401.00 |
| silu | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 5.749917 | 718739.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 5.608541 | 701067.62 |
| silu | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 6.234625 | 779328.12 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.766834 | 105731.78 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 6.294666 | 98354.16 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.534916 | 70858.06 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.857375 | 75896.48 |
| softmax_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 8.810416 | 137662.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 8.951208 | 1118901.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 13.453958 | 1681744.75 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.315666 | 1289458.25 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.389500 | 1298687.50 |
| softmax_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 13.241250 | 1655156.25 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 13.961583 | 218149.73 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 9.035125 | 141173.83 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 5.470708 | 85479.81 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 5.485708 | 85714.19 |
| softmax_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 9.751208 | 152362.62 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 11.659000 | 1457375.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 11.098000 | 1387250.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.054000 | 1131750.00 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 7.785167 | 973145.88 |
| softmax_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 14.536708 | 1817088.50 |
| softmax_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.162125 | 96283.20 |
| softmax_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 13.408167 | 209502.61 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 4.813333 | 75208.33 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 4.643959 | 72561.86 |
| softmax_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 6.396333 | 99942.70 |
| softmax_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 9.807125 | 1225890.62 |
| softmax_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 81.102542 | 10137817.75 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 10.451042 | 1306380.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 10.485250 | 1310656.25 |
| softmax_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 10.263916 | 1282989.50 |
| softmax_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 14.951042 | 233610.03 |
| softmax_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.160125 | 236876.95 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 6.329917 | 98904.95 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 6.733542 | 105211.59 |
| softmax_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 7.222792 | 112856.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 16.133292 | 2016661.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 41.715708 | 5214463.50 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 9.179417 | 1147427.12 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 8.938750 | 1117343.75 |
| softmax_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 14.044416 | 1755552.00 |
| softplus | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 20.676833 | 323075.52 |
| softplus | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 18.376333 | 287130.20 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 14.474125 | 226158.20 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 14.306416 | 223537.75 |
| softplus | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 14.875833 | 232434.89 |
| softplus | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 31.664709 | 3958088.62 |
| softplus | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 35.646959 | 4455869.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 28.245791 | 3530723.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 28.446375 | 3555796.88 |
| softplus | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 28.237041 | 3529630.12 |
| softplus | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 25.856250 | 404003.91 |
| softplus | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 20.681083 | 323141.92 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 16.140917 | 252201.83 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 16.110917 | 251733.08 |
| softplus | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 16.398375 | 256224.61 |
| softplus | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 23.696625 | 2962078.12 |
| softplus | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 28.148916 | 3518614.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 21.739500 | 2717437.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 21.922916 | 2740364.50 |
| softplus | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 21.182834 | 2647854.25 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.063750 | 94746.09 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 7.568000 | 118250.00 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 36.152916 | 564889.31 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 37.777000 | 590265.62 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 34.991375 | 546740.23 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 10.479625 | 1309953.12 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 17.863208 | 2232901.00 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 72.826834 | 9103354.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 72.955958 | 9119494.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 71.713958 | 8964244.75 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.557292 | 180582.69 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 15.591708 | 243620.44 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 52.378042 | 818406.91 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 51.627708 | 806682.94 |
| take_along_axis_contiguous_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 51.442584 | 803790.38 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 5.564250 | 695531.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 12.725250 | 1590656.25 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 85.311542 | 10663942.75 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 81.475709 | 10184463.62 |
| take_along_axis_contiguous_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 70.944292 | 8868036.50 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | JAX Python (XLA CPU) (ms) | 64 | 6.160250 | 96253.91 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | PyTorch Python (ms) | 64 | 9.689791 | 151402.98 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs direct API (ms) | 64 | 35.235416 | 550553.38 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs eager mode (ms) | 64 | 35.621125 | 556580.08 |
| take_along_axis_strided_axis | f32 | `1024x64` | 1 | tenferro-rs trace mode (ms) | 64 | 33.829167 | 528580.73 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | JAX Python (XLA CPU) (ms) | 8 | 11.238167 | 1404770.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | PyTorch Python (ms) | 8 | 25.241000 | 3155125.00 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs direct API (ms) | 8 | 76.295500 | 9536937.50 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs eager mode (ms) | 8 | 76.551375 | 9568921.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 1 | tenferro-rs trace mode (ms) | 8 | 122.965834 | 15370729.25 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | JAX Python (XLA CPU) (ms) | 64 | 11.194792 | 174918.62 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | PyTorch Python (ms) | 64 | 19.236208 | 300565.75 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs direct API (ms) | 64 | 51.889375 | 810771.48 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs eager mode (ms) | 64 | 50.875833 | 794934.89 |
| take_along_axis_strided_axis | f32 | `1024x64` | 4 | tenferro-rs trace mode (ms) | 64 | 50.800125 | 793751.95 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | JAX Python (XLA CPU) (ms) | 8 | 6.306583 | 788322.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | PyTorch Python (ms) | 8 | 19.868167 | 2483520.88 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs direct API (ms) | 8 | 72.620541 | 9077567.62 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs eager mode (ms) | 8 | 76.946334 | 9618291.75 |
| take_along_axis_strided_axis | f32 | `4096x256` | 4 | tenferro-rs trace mode (ms) | 8 | 82.751000 | 10343875.00 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | PyTorch Python (ms) | 16 | 4.478542 | 279908.88 |
| solve_read_into | f64 | `256x256,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 8.517500 | 532343.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | PyTorch Python (ms) | 16 | 55.143667 | 3446479.19 |
| solve_read_into | f64 | `768x768,rhs=16` | 1 | tenferro-rs direct API (ms) | 16 | 162.726875 | 10170429.69 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | PyTorch Python (ms) | 16 | 11.823417 | 738963.56 |
| solve_read_into | f64 | `256x256,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 16.202750 | 1012671.88 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | PyTorch Python (ms) | 16 | 80.471292 | 5029455.75 |
| solve_read_into | f64 | `768x768,rhs=16` | 4 | tenferro-rs direct API (ms) | 16 | 166.192875 | 10387054.69 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.013166 | 822.88 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.004250 | 265.62 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.034000 | 2125.00 |
| broadcast_in_dim_view | f64 | `8192x1 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.001667 | 104.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000083 | 5.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | PyTorch Python (ms) | 16 | 0.011667 | 729.19 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.019916 | 1244.75 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | PyTorch Python (ms) | 16 | 0.032959 | 2059.94 |
| reshape_view | f64 | `33554432 -> 8192x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.013167 | 822.94 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | PyTorch Python (ms) | 16 | 0.010500 | 656.25 |
| slice_view | f64 | `4194304 -> 2096128` | 1 | tenferro-rs direct API (ms) | 16 | 0.003708 | 231.75 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000125 | 7.81 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | PyTorch Python (ms) | 16 | 0.030500 | 1906.25 |
| slice_view | f64 | `4194304 -> 2096128` | 4 | tenferro-rs direct API (ms) | 16 | 0.004958 | 309.88 |
| transpose_view | f64 | `4096x4096` | 1 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| transpose_view | f64 | `4096x4096` | 1 | PyTorch Python (ms) | 16 | 0.010667 | 666.69 |
| transpose_view | f64 | `4096x4096` | 1 | tenferro-rs direct API (ms) | 16 | 0.003292 | 205.75 |
| transpose_view | f64 | `4096x4096` | 4 | Julia (Base/LinearAlgebra) (ms) | 16 | 0.000084 | 5.25 |
| transpose_view | f64 | `4096x4096` | 4 | PyTorch Python (ms) | 16 | 0.030083 | 1880.19 |
| transpose_view | f64 | `4096x4096` | 4 | tenferro-rs direct API (ms) | 16 | 0.003458 | 216.12 |

## Cross-Backend Spread Audit

Rows with a successful cell more than 10x faster than the slowest successful cell are flagged for operation-specific review. This cross-backend spread check is a warning, not a correctness verdict.

- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `jax-cpu` is 47.3x faster than the slowest successful cell (`julia-base`, 81.898 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `pytorch-cpu` is 19.1x faster than the slowest successful cell (`julia-base`, 81.898 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`julia-base`, 81.898 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/cholesky` (c64, threads=4, shape=`448x448`): `tenferro-trace` is 20.6x faster than the slowest successful cell (`julia-base`, 81.898 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `jax-cpu` is 21.5x faster than the slowest successful cell (`julia-base`, 467.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `pytorch-cpu` is 39.5x faster than the slowest successful cell (`julia-base`, 467.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-direct` is 38.9x faster than the slowest successful cell (`julia-base`, 467.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/eig` (c64, threads=4, shape=`112x112`): `tenferro-trace` is 39.2x faster than the slowest successful cell (`julia-base`, 467.246 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `jax-cpu` is 24.6x faster than the slowest successful cell (`julia-base`, 180.195 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `pytorch-cpu` is 22.2x faster than the slowest successful cell (`julia-base`, 180.195 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-direct` is 21.9x faster than the slowest successful cell (`julia-base`, 180.195 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/qr` (c64, threads=4, shape=`256x256`): `tenferro-trace` is 20.9x faster than the slowest successful cell (`julia-base`, 180.195 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `jax-cpu` is 71.3x faster than the slowest successful cell (`julia-base`, 201.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `pytorch-cpu` is 31.9x faster than the slowest successful cell (`julia-base`, 201.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-direct` is 34.0x faster than the slowest successful cell (`julia-base`, 201.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/solve` (c64, threads=4, shape=`384x384,rhs=8`): `tenferro-trace` is 34.9x faster than the slowest successful cell (`julia-base`, 201.230 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `jax-cpu` is 93.2x faster than the slowest successful cell (`julia-base`, 654.985 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `pytorch-cpu` is 87.4x faster than the slowest successful cell (`julia-base`, 654.985 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-direct` is 76.6x faster than the slowest successful cell (`julia-base`, 654.985 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/complex/svd` (c64, threads=4, shape=`160x160`): `tenferro-trace` is 77.1x faster than the slowest successful cell (`julia-base`, 654.985 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`): `tenferro-trace` is 437.2x faster than the slowest successful cell (`tenferro-direct`, 1.512 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`): `tenferro-trace` is 1666.6x faster than the slowest successful cell (`jax-cpu`, 1.737 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-direct` is 15.8x faster than the slowest successful cell (`jax-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`1x32x32`): `tenferro-trace` is 12.3x faster than the slowest successful cell (`jax-cpu`, 0.046 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 26.3x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 16.5x faster than the slowest successful cell (`jax-cpu`, 0.041 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `pytorch-cpu` is 11.3x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-direct` is 26.5x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=1, shape=`8x8x8`): `tenferro-trace` is 19.5x faster than the slowest successful cell (`jax-cpu`, 0.064 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 26.4x faster than the slowest successful cell (`pytorch-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 15.1x faster than the slowest successful cell (`pytorch-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x32x32`): `tenferro-direct` is 21.4x faster than the slowest successful cell (`jax-cpu`, 0.066 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `jax-cpu` is 14.1x faster than the slowest successful cell (`pytorch-cpu`, 0.115 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-direct` is 114.5x faster than the slowest successful cell (`pytorch-cpu`, 0.115 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 47.4x faster than the slowest successful cell (`pytorch-cpu`, 0.115 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `jax-cpu` is 20.5x faster than the slowest successful cell (`pytorch-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 61.2x faster than the slowest successful cell (`pytorch-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 78.4x faster than the slowest successful cell (`pytorch-cpu`, 0.163 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x4x4`): `tenferro-direct` is 32.6x faster than the slowest successful cell (`pytorch-cpu`, 0.050 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`3x8x8`): `tenferro-direct` is 12.5x faster than the slowest successful cell (`pytorch-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 21.4x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 30.5x faster than the slowest successful cell (`pytorch-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 23.5x faster than the slowest successful cell (`jax-cpu`, 0.061 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `jax-cpu` is 14.1x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 29.1x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 17.0x faster than the slowest successful cell (`pytorch-cpu`, 0.121 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-direct` is 24.2x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_cholesky` (f64, threads=4, shape=`8x8x8`): `tenferro-trace` is 17.9x faster than the slowest successful cell (`jax-cpu`, 0.063 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x2x2`): `tenferro-direct` is 26.1x faster than the slowest successful cell (`jax-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_eigvalsh` (f64, threads=1, shape=`1x2x2`): `tenferro-trace` is 14.7x faster than the slowest successful cell (`jax-cpu`, 0.028 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-direct` is 14.9x faster than the slowest successful cell (`jax-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`3x8x8`): `tenferro-trace` is 11.4x faster than the slowest successful cell (`jax-cpu`, 0.045 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`4x8x8`): `tenferro-trace` is 11.8x faster than the slowest successful cell (`jax-cpu`, 0.052 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=1, shape=`8x4x4`): `tenferro-direct` is 12.8x faster than the slowest successful cell (`jax-cpu`, 0.038 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-direct` is 17.3x faster than the slowest successful cell (`pytorch-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x2x2`): `tenferro-trace` is 12.0x faster than the slowest successful cell (`pytorch-cpu`, 0.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x4x4`): `tenferro-trace` is 10.9x faster than the slowest successful cell (`pytorch-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x64x24`): `tenferro-direct` is 10.5x faster than the slowest successful cell (`pytorch-cpu`, 0.115 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-direct` is 36.4x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`1x8x8`): `tenferro-trace` is 26.4x faster than the slowest successful cell (`pytorch-cpu`, 0.083 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 14.0x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x2x2`): `tenferro-trace` is 25.7x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x4x4`): `tenferro-trace` is 11.1x faster than the slowest successful cell (`pytorch-cpu`, 0.035 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`3x8x8`): `tenferro-trace` is 15.8x faster than the slowest successful cell (`pytorch-cpu`, 0.076 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x2x2`): `tenferro-direct` is 31.7x faster than the slowest successful cell (`pytorch-cpu`, 0.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-direct` is 16.9x faster than the slowest successful cell (`pytorch-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x4x4`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`pytorch-cpu`, 0.043 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-direct` is 19.3x faster than the slowest successful cell (`jax-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`4x8x8`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`jax-cpu`, 0.069 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-direct` is 42.7x faster than the slowest successful cell (`pytorch-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x2x2`): `tenferro-trace` is 22.7x faster than the slowest successful cell (`pytorch-cpu`, 0.116 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-direct` is 16.0x faster than the slowest successful cell (`jax-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_lu` (f64, threads=4, shape=`8x4x4`): `tenferro-trace` is 32.9x faster than the slowest successful cell (`jax-cpu`, 0.131 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`1x32x32`): `tenferro-trace` is 11.0x faster than the slowest successful cell (`jax-cpu`, 0.138 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_qr` (f64, threads=4, shape=`3x2x2`): `tenferro-direct` is 13.1x faster than the slowest successful cell (`pytorch-cpu`, 0.062 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`3x2x2,rhs=1`): `tenferro-direct` is 10.3x faster than the slowest successful cell (`pytorch-cpu`, 0.019 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`4x8x8,rhs=1`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=1, shape=`8x8x8,rhs=1`): `tenferro-direct` is 11.5x faster than the slowest successful cell (`pytorch-cpu`, 0.049 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x32x32,rhs=1`): `tenferro-trace` is 13.3x faster than the slowest successful cell (`jax-cpu`, 0.094 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x4x4,rhs=1`): `tenferro-direct` is 19.2x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`1x4x4,rhs=1`): `tenferro-trace` is 10.7x faster than the slowest successful cell (`pytorch-cpu`, 0.032 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`3x4x4,rhs=1`): `tenferro-direct` is 14.9x faster than the slowest successful cell (`pytorch-cpu`, 0.030 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`4x4x4,rhs=1`): `tenferro-direct` is 13.9x faster than the slowest successful cell (`pytorch-cpu`, 0.031 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x4x4,rhs=1`): `tenferro-direct` is 15.6x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_batch_families/batched_solve` (f64, threads=4, shape=`8x4x4,rhs=1`): `tenferro-trace` is 13.8x faster than the slowest successful cell (`pytorch-cpu`, 0.055 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `jax-cpu` is 16.3x faster than the slowest successful cell (`julia-base`, 348.765 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `pytorch-cpu` is 13.3x faster than the slowest successful cell (`julia-base`, 348.765 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/cholesky` (f64, threads=4, shape=`1536x1536`): `tenferro-direct` is 10.7x faster than the slowest successful cell (`julia-base`, 348.765 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 27.8x faster than the slowest successful cell (`julia-base`, 229.959 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 30.1x faster than the slowest successful cell (`julia-base`, 229.959 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 10.2x faster than the slowest successful cell (`julia-base`, 229.959 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/det` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 12.6x faster than the slowest successful cell (`julia-base`, 229.959 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `jax-cpu` is 42.7x faster than the slowest successful cell (`julia-base`, 393.805 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `pytorch-cpu` is 48.3x faster than the slowest successful cell (`julia-base`, 393.805 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-direct` is 29.2x faster than the slowest successful cell (`julia-base`, 393.805 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eig` (f64, threads=4, shape=`160x160`): `tenferro-trace` is 32.9x faster than the slowest successful cell (`julia-base`, 393.805 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `jax-cpu` is 31.3x faster than the slowest successful cell (`julia-base`, 263.509 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `pytorch-cpu` is 29.2x faster than the slowest successful cell (`julia-base`, 263.509 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-direct` is 18.8x faster than the slowest successful cell (`julia-base`, 263.509 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvals` (f64, threads=4, shape=`192x192`): `tenferro-trace` is 19.4x faster than the slowest successful cell (`julia-base`, 263.509 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `jax-cpu` is 22.5x faster than the slowest successful cell (`julia-base`, 653.957 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `pytorch-cpu` is 24.9x faster than the slowest successful cell (`julia-base`, 653.957 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-direct` is 33.7x faster than the slowest successful cell (`julia-base`, 653.957 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/eigvalsh` (f64, threads=4, shape=`512x512`): `tenferro-trace` is 36.3x faster than the slowest successful cell (`julia-base`, 653.957 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `jax-cpu` is 38.7x faster than the slowest successful cell (`julia-base`, 386.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `pytorch-cpu` is 41.7x faster than the slowest successful cell (`julia-base`, 386.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-direct` is 13.2x faster than the slowest successful cell (`julia-base`, 386.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/inv` (f64, threads=4, shape=`768x768`): `tenferro-trace` is 13.2x faster than the slowest successful cell (`julia-base`, 386.037 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lstsq` (f64, threads=4, shape=`768x384,rhs=16`): `pytorch-cpu` is 20.8x faster than the slowest successful cell (`julia-base`, 124.492 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 15.0x faster than the slowest successful cell (`julia-base`, 261.965 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 21.8x faster than the slowest successful cell (`julia-base`, 261.965 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 11.3x faster than the slowest successful cell (`julia-base`, 261.965 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/lu` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 11.7x faster than the slowest successful cell (`julia-base`, 261.965 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/norm_fro` (f64, threads=4, shape=`2048x2048`): `tenferro-trace` is 10.6x faster than the slowest successful cell (`julia-base`, 8.558 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `jax-cpu` is 69.9x faster than the slowest successful cell (`julia-base`, 973.867 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 80.7x faster than the slowest successful cell (`julia-base`, 973.867 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 53.3x faster than the slowest successful cell (`julia-base`, 973.867 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 53.9x faster than the slowest successful cell (`julia-base`, 973.867 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `jax-cpu` is 73.2x faster than the slowest successful cell (`julia-base`, 983.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `pytorch-cpu` is 85.3x faster than the slowest successful cell (`julia-base`, 983.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-direct` is 55.8x faster than the slowest successful cell (`julia-base`, 983.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/pinv_with_rtol` (f64, threads=4, shape=`512x256`): `tenferro-trace` is 54.6x faster than the slowest successful cell (`julia-base`, 983.033 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `jax-cpu` is 29.3x faster than the slowest successful cell (`julia-base`, 248.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `pytorch-cpu` is 23.1x faster than the slowest successful cell (`julia-base`, 248.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-direct` is 10.9x faster than the slowest successful cell (`julia-base`, 248.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/slogdet` (f64, threads=4, shape=`1024x1024`): `tenferro-trace` is 13.5x faster than the slowest successful cell (`julia-base`, 248.070 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `jax-cpu` is 38.5x faster than the slowest successful cell (`julia-base`, 1739.304 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `pytorch-cpu` is 36.3x faster than the slowest successful cell (`julia-base`, 1739.304 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-eager` is 26.3x faster than the slowest successful cell (`julia-base`, 1739.304 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/linalg_uncovered/svd_full` (f64, threads=4, shape=`768x384`): `tenferro-trace` is 25.3x faster than the slowest successful cell (`julia-base`, 1739.304 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-direct` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_contiguous_axis` (f32, threads=4, shape=`1024x64`): `tenferro-eager` is 11.4x faster than the slowest successful cell (`pytorch-cpu`, 0.183 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`1024x64`): `tenferro-direct` is 16.5x faster than the slowest successful cell (`pytorch-cpu`, 0.268 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/rms_norm_strided_axis` (f32, threads=4, shape=`1024x64`): `tenferro-eager` is 18.0x faster than the slowest successful cell (`pytorch-cpu`, 0.268 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_contiguous_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 15.3x faster than the slowest successful cell (`tenferro-direct`, 10.664 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_strided_axis` (f32, threads=1, shape=`4096x256`): `jax-cpu` is 10.9x faster than the slowest successful cell (`tenferro-trace`, 15.371 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/neural_public_api/take_along_axis_strided_axis` (f32, threads=4, shape=`4096x256`): `jax-cpu` is 13.1x faster than the slowest successful cell (`tenferro-trace`, 10.344 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 14066.0x faster than the slowest successful cell (`julia-base`, 14.657 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-trace` is 15126.2x faster than the slowest successful cell (`julia-base`, 15.762 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 12003.5x faster than the slowest successful cell (`julia-base`, 12.508 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`): `tenferro-trace` is 15403.2x faster than the slowest successful cell (`pytorch-cpu`, 15.403 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`): `tenferro-trace` is 251783.8x faster than the slowest successful cell (`julia-base`, 220.311 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `strided-jl` is 13.0x faster than the slowest successful cell (`julia-base`, 227.136 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-direct` is 15.3x faster than the slowest successful cell (`julia-base`, 227.136 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`): `tenferro-trace` is 237094.4x faster than the slowest successful cell (`julia-base`, 227.136 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/broadcast_in_dim_view` (f64, threads=4, shape=`8192x1 -> 8192x4096`): `tenferro-direct` is 20.4x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=1, shape=`33554432 -> 8192x4096`): `julia-base` is 249.0x faster than the slowest successful cell (`tenferro-direct`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/reshape_view` (f64, threads=4, shape=`33554432 -> 8192x4096`): `julia-base` is 257.5x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=1, shape=`4194304 -> 2096128`): `julia-base` is 131.2x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/slice_view` (f64, threads=4, shape=`4194304 -> 2096128`): `julia-base` is 238.2x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=1, shape=`4096x4096`): `julia-base` is 133.4x faster than the slowest successful cell (`pytorch-cpu`, 0.001 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.
- `cpu/view_metadata/transpose_view` (f64, threads=4, shape=`4096x4096`): `julia-base` is 376.0x faster than the slowest successful cell (`pytorch-cpu`, 0.002 ms). Audit fixture semantics, synchronization, labels, and operation-specific bandwidth/FLOP bounds.

## Physical Bound Audit

This independent check derives minimum logical bytes from dtype and shape for materializing public API operations, plus conservative operation FLOPs for reductions, Frobenius norms, matrix products, triangular solves, and recognized dense linalg families. Decorated shapes (`->`, `rhs=`, and `+`) are parsed explicitly. Operations whose touched region cannot be inferred conservatively from the reported shape are left unmodeled. It assumes at most 100 GB/s and 50 GFLOP/s per requested CPU thread, capped at 1000 GB/s and 3200 GFLOP/s. A cell more than 10x faster than the resulting lower bound is flagged. These deliberately generous ceilings are a sanity screen, not a performance gate.

- `cpu/indexing_layout/slice` (f64, threads=1, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 4849.3 GB/s at 0.003 ms. The conservative physical lower bound is 0.168 ms, so the cell is 48.5x faster than the bound.
- `cpu/indexing_layout/slice` (f64, threads=4, shape=`4194304 -> 2096128`), `tenferro-trace`: 16769024 minimum logical bytes imply 16093.1 GB/s at 0.001 ms. The conservative physical lower bound is 0.042 ms, so the cell is 40.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=1, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 257615.6 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2576.2x faster than the bound.
- `cpu/structural_shape/broadcast_in_dim` (f64, threads=4, shape=`8192x1 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 257615.6 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 644.0x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=1, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 257615.6 GB/s at 0.001 ms. The conservative physical lower bound is 2.684 ms, so the cell is 2576.2x faster than the bound.
- `cpu/structural_shape/reshape` (f64, threads=4, shape=`33554432 -> 8192x4096`), `tenferro-trace`: 268435456 minimum logical bytes imply 268435.5 GB/s at 0.001 ms. The conservative physical lower bound is 0.671 ms, so the cell is 671.1x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=1, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 153391.7 GB/s at 0.001 ms. The conservative physical lower bound is 1.342 ms, so the cell is 1533.9x faster than the bound.
- `cpu/structural_shape/transpose` (f64, threads=4, shape=`4096x4096`), `tenferro-trace`: 134217728 minimum logical bytes imply 140102.0 GB/s at 0.001 ms. The conservative physical lower bound is 0.336 ms, so the cell is 350.3x faster than the bound.
