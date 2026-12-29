# CPU Linalg JVP/VJP Benchmark Results

- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/run.yaml`
- Timestamp: `2026-12-28T18:44:22.858395+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422`.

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

## Thread Environment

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

## Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

## Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

## Threads: 1

- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/cpu_ops_t1_20261229_034422.csv`

## Linalg JVP/VJP Benchmark Items

Median ± IQR (ms). Missing backends are shown as `-`.

tenferro-rs measures both arms: eager `EagerRuntime::jvp` / `vjp`, and trace-mode
`AdContext`. PyTorch uses `torch.func.jvp` / `vjp`; JAX uses `jax.jvp` / `jax.vjp`.

Both tenferro arms return the same requested outputs -- the primal and the
declared derivative -- with fixtures and wrapping outside the clock. They are
not the same execution: the eager sample runs the forward pass in a borrowed
session and then the derivative call, which carries the eager API's own AD
preparation on every call (its VJP reuses a prepared derivative when the cache
holds one, its JVP re-prepares), because that API exposes no separate prepare
step. The trace arm compiles and prepares the program before sampling. So the
trace number is a prepared-program steady state and the eager number is the
per-call cost of the public API, not a like-for-like difference in one
operation.

| suite | benchmark | dtype | threads | shape | tenferro-rs eager per call, incl. AD prepare (ms) | tenferro-rs trace mode (ms) | PyTorch Python (ms) | JAX Python (XLA CPU) (ms) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | 128.670 ± 0.712 | 185.162 ± 0.554 | 430.243 ± 2.142 | 289.657 ± 1.544 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 3.265 ± 0.010 | 5.407 ± 0.029 | 9.349 ± 0.023 | 7.100 ± 0.026 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 20.535 ± 0.049 | 30.083 ± 0.498 | 64.705 ± 0.183 | 47.800 ± 0.047 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | 128.446 ± 1.625 | 184.144 ± 0.561 | 309.352 ± 1.145 | 288.573 ± 1.176 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 3.251 ± 0.005 | 5.428 ± 0.008 | 7.567 ± 0.018 | 7.090 ± 0.017 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 20.619 ± 0.716 | 30.842 ± 0.048 | 48.866 ± 0.059 | 48.201 ± 0.307 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | 303.246 ± 1.619 | 132.327 ± 0.443 | 536.433 ± 1.939 | 212.779 ± 0.658 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 4.778 ± 0.018 | 2.877 ± 0.011 | 9.189 ± 0.010 | 4.062 ± 0.075 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 45.240 ± 0.328 | 18.414 ± 0.061 | 76.279 ± 0.295 | 31.664 ± 0.038 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | 306.989 ± 0.431 | 148.395 ± 0.125 | 276.751 ± 1.032 | 206.377 ± 14.045 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.855 ± 0.066 | 2.990 ± 0.008 | 4.911 ± 0.017 | 3.901 ± 0.006 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 45.125 ± 0.091 | 20.439 ± 0.098 | 38.760 ± 0.057 | 30.377 ± 0.047 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | 356.793 ± 15.993 | 196.753 ± 0.266 | 371.190 ± 5.757 | 282.788 ± 3.520 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 5.632 ± 0.054 | 4.106 ± 0.005 | 6.967 ± 0.006 | 5.420 ± 0.037 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 47.173 ± 0.114 | 28.822 ± 0.032 | 57.758 ± 0.068 | 39.508 ± 0.045 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | 344.097 ± 5.979 | 196.845 ± 0.118 | 359.483 ± 0.729 | 294.468 ± 2.191 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.578 ± 0.030 | 4.086 ± 0.006 | 7.012 ± 0.025 | 5.560 ± 0.019 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 45.952 ± 0.052 | 27.928 ± 0.307 | 56.905 ± 0.065 | 44.101 ± 0.065 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | 11.750 ± 0.120 | 22.417 ± 0.035 | 34.039 ± 0.081 | 19.080 ± 0.027 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.340 ± 0.001 | 0.626 ± 0.001 | 0.900 ± 0.013 | 0.510 ± 0.003 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 2.019 ± 0.278 | 3.483 ± 0.005 | 6.039 ± 0.028 | 3.410 ± 0.017 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | 11.189 ± 0.047 | 21.671 ± 0.062 | 59.215 ± 0.101 | 18.692 ± 0.030 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.342 ± 0.002 | 0.628 ± 0.001 | 1.316 ± 0.016 | 0.514 ± 0.001 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.294 ± 0.018 | 3.453 ± 0.007 | 9.717 ± 0.026 | 3.410 ± 0.016 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | 384.965 ± 7.739 | 501.287 ± 3.048 | 828.092 ± 7.305 | 582.706 ± 2.315 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 8.152 ± 0.011 | 12.508 ± 0.010 | 17.054 ± 0.059 | 12.452 ± 0.038 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 56.187 ± 2.070 | 81.060 ± 0.632 | 128.306 ± 0.226 | 100.328 ± 2.738 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | 372.655 ± 4.220 | 507.633 ± 3.566 | 633.360 ± 12.380 | 590.531 ± 5.673 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 8.055 ± 0.042 | 12.646 ± 0.013 | 14.268 ± 0.032 | 12.428 ± 0.026 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 53.706 ± 3.406 | 78.858 ± 0.121 | 110.976 ± 1.114 | 102.169 ± 0.211 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | 0.062 ± 0.000 | 0.050 ± 0.000 | 0.103 ± 0.002 | 0.027 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.050 ± 0.000 | 0.021 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | 0.104 ± 0.001 | 0.119 ± 0.000 | 0.166 ± 0.003 | 0.086 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.048 ± 0.000 | 0.023 ± 0.000 | 0.082 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.052 ± 0.000 | 0.030 ± 0.000 | 0.087 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | 0.059 ± 0.000 | 0.049 ± 0.000 | 0.088 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.046 ± 0.000 | 0.020 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | 0.101 ± 0.000 | 0.117 ± 0.000 | 0.142 ± 0.001 | 0.088 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.045 ± 0.000 | 0.023 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.049 ± 0.000 | 0.029 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | 0.142 ± 0.000 | 0.033 ± 0.000 | 0.141 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.160 ± 0.000 | 0.027 ± 0.000 | 0.128 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | 0.160 ± 0.000 | 0.049 ± 0.000 | 0.178 ± 0.003 | 0.025 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.143 ± 0.000 | 0.027 ± 0.000 | 0.127 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.156 ± 0.000 | 0.029 ± 0.000 | 0.129 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | 0.176 ± 0.013 | 0.031 ± 0.000 | 0.113 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.162 ± 0.000 | 0.025 ± 0.000 | 0.103 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | 0.156 ± 0.000 | 0.048 ± 0.000 | 0.139 ± 0.000 | 0.026 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.144 ± 0.000 | 0.025 ± 0.000 | 0.105 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.152 ± 0.000 | 0.027 ± 0.000 | 0.105 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | 0.151 ± 0.000 | 0.043 ± 0.000 | 0.102 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.171 ± 0.000 | 0.033 ± 0.000 | 0.093 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | 0.175 ± 0.000 | 0.070 ± 0.000 | 0.130 ± 0.001 | 0.033 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.157 ± 0.001 | 0.035 ± 0.000 | 0.092 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.166 ± 0.000 | 0.038 ± 0.000 | 0.094 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | 0.150 ± 0.000 | 0.043 ± 0.000 | 0.104 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.172 ± 0.000 | 0.034 ± 0.000 | 0.095 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | 0.173 ± 0.000 | 0.071 ± 0.000 | 0.131 ± 0.001 | 0.033 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.158 ± 0.000 | 0.035 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.165 ± 0.000 | 0.037 ± 0.000 | 0.096 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | 0.048 ± 0.003 | 0.021 ± 0.000 | 0.222 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.212 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | 0.045 ± 0.000 | 0.027 ± 0.000 | 0.234 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.217 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.039 ± 0.000 | 0.019 ± 0.000 | 0.215 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | 0.044 ± 0.003 | 0.021 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.090 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | 0.047 ± 0.000 | 0.027 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.038 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.043 ± 0.000 | 0.018 ± 0.000 | 0.091 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | 0.063 ± 0.000 | 0.057 ± 0.000 | 0.173 ± 0.003 | 0.044 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.035 ± 0.000 | 0.016 ± 0.000 | 0.122 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | 0.140 ± 0.000 | 0.173 ± 0.000 | 0.287 ± 0.003 | 0.133 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.037 ± 0.000 | 0.019 ± 0.000 | 0.125 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.043 ± 0.000 | 0.028 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | 0.052 ± 0.000 | 0.056 ± 0.000 | 0.118 ± 0.001 | 0.045 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | 0.129 ± 0.000 | 0.172 ± 0.000 | 0.220 ± 0.003 | 0.134 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.027 ± 0.000 | 0.018 ± 0.000 | 0.078 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.033 ± 0.000 | 0.027 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 |

## Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
