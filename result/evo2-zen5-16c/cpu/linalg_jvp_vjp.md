# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `47ca37719f06c673a46a8f43f6b7cfe4cd7f9f11`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/run.yaml`
- Timestamp: `2026-12-28T18:44:22.858395+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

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

### Thread Environment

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

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_034422/cpu_ops_t1_20261229_034422.csv`

### Linalg JVP/VJP Benchmark Items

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

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/run.yaml`
- Timestamp: `2026-12-28T19:27:49.936811+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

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

### Thread Environment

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

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/cpu_ops_t4_20261229_042749.csv`

### Linalg JVP/VJP Benchmark Items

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | 40.436 ± 0.084 | 71.978 ± 0.731 | 146.153 ± 1.806 | 128.221 ± 5.633 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 2.875 ± 0.008 | 5.107 ± 0.021 | 4.035 ± 0.017 | 6.092 ± 0.523 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 7.129 ± 0.025 | 14.253 ± 0.164 | 22.449 ± 0.049 | 26.168 ± 0.877 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | 40.294 ± 0.097 | 71.101 ± 0.770 | 102.881 ± 0.694 | 131.641 ± 1.906 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 2.849 ± 0.008 | 5.117 ± 0.122 | 3.489 ± 0.012 | 5.883 ± 0.495 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 7.071 ± 0.017 | 14.337 ± 0.024 | 16.981 ± 0.032 | 26.549 ± 0.113 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | 91.657 ± 1.369 | 43.944 ± 0.147 | 189.228 ± 2.959 | 62.037 ± 1.299 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 2.114 ± 0.006 | 1.535 ± 0.003 | 3.700 ± 0.050 | 1.349 ± 0.050 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 16.134 ± 0.040 | 7.196 ± 0.050 | 29.994 ± 0.183 | 9.366 ± 0.119 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | 92.885 ± 0.639 | 47.945 ± 0.202 | 86.859 ± 1.312 | 61.218 ± 2.481 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 2.090 ± 0.013 | 1.549 ± 0.003 | 1.789 ± 0.010 | 1.414 ± 0.060 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 15.963 ± 0.074 | 7.632 ± 0.037 | 12.564 ± 0.020 | 9.610 ± 0.087 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | 103.105 ± 6.418 | 63.773 ± 0.072 | 122.555 ± 1.499 | 106.177 ± 2.012 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 2.319 ± 0.009 | 1.972 ± 0.005 | 2.830 ± 0.014 | 3.389 ± 0.300 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 14.989 ± 0.078 | 10.673 ± 0.037 | 20.285 ± 0.108 | 17.673 ± 0.227 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | 99.267 ± 1.042 | 63.578 ± 0.059 | 124.465 ± 0.662 | 106.121 ± 2.971 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 2.294 ± 0.009 | 1.976 ± 0.005 | 3.055 ± 0.042 | 3.722 ± 0.378 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 14.910 ± 0.046 | 10.568 ± 0.065 | 22.723 ± 0.176 | 18.428 ± 0.134 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | 4.245 ± 0.028 | 8.025 ± 0.014 | 9.065 ± 0.069 | 7.775 ± 0.042 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.257 ± 0.001 | 0.455 ± 0.002 | 0.518 ± 0.014 | 0.380 ± 0.074 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 0.905 ± 0.005 | 1.598 ± 0.007 | 1.923 ± 0.028 | 2.216 ± 0.479 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | 4.038 ± 0.014 | 7.709 ± 0.007 | 14.975 ± 0.033 | 7.873 ± 0.419 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.258 ± 0.001 | 0.451 ± 0.005 | 0.581 ± 0.013 | 0.381 ± 0.008 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 0.903 ± 0.003 | 1.592 ± 0.003 | 2.871 ± 0.011 | 1.772 ± 0.080 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | 135.532 ± 0.716 | 200.720 ± 1.659 | 336.077 ± 5.454 | 349.002 ± 10.313 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 7.416 ± 0.052 | 12.099 ± 0.023 | 11.018 ± 0.031 | 10.264 ± 0.131 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 22.098 ± 0.066 | 39.707 ± 0.114 | 63.034 ± 0.051 | 73.004 ± 1.188 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | 132.399 ± 0.512 | 212.448 ± 1.203 | 297.249 ± 6.678 | 359.603 ± 6.509 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 7.359 ± 0.013 | 12.069 ± 0.009 | 10.364 ± 0.025 | 10.287 ± 0.056 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 21.805 ± 0.053 | 38.315 ± 0.031 | 62.205 ± 0.677 | 72.621 ± 0.446 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | 0.063 ± 0.000 | 0.050 ± 0.000 | 0.104 ± 0.002 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.050 ± 0.000 | 0.022 ± 0.000 | 0.081 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | 0.114 ± 0.001 | 0.130 ± 0.001 | 0.172 ± 0.003 | 0.089 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.049 ± 0.000 | 0.024 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.053 ± 0.000 | 0.030 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | 0.060 ± 0.000 | 0.049 ± 0.000 | 0.088 ± 0.001 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.047 ± 0.000 | 0.021 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | 0.111 ± 0.000 | 0.127 ± 0.003 | 0.149 ± 0.001 | 0.089 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.046 ± 0.000 | 0.023 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.050 ± 0.000 | 0.029 ± 0.000 | 0.074 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | 0.145 ± 0.000 | 0.033 ± 0.000 | 0.150 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.164 ± 0.000 | 0.027 ± 0.000 | 0.135 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | 0.196 ± 0.003 | 0.060 ± 0.001 | 0.186 ± 0.004 | 0.024 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.147 ± 0.000 | 0.028 ± 0.000 | 0.135 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.160 ± 0.000 | 0.029 ± 0.000 | 0.137 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | 0.141 ± 0.000 | 0.032 ± 0.000 | 0.119 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.165 ± 0.001 | 0.025 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | 0.191 ± 0.003 | 0.060 ± 0.001 | 0.143 ± 0.001 | 0.023 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.146 ± 0.000 | 0.026 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.158 ± 0.000 | 0.027 ± 0.000 | 0.111 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | 0.157 ± 0.000 | 0.045 ± 0.000 | 0.107 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.174 ± 0.000 | 0.034 ± 0.000 | 0.095 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | 0.215 ± 0.005 | 0.084 ± 0.001 | 0.133 ± 0.002 | 0.035 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.160 ± 0.001 | 0.035 ± 0.000 | 0.096 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.169 ± 0.000 | 0.038 ± 0.000 | 0.098 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | 0.152 ± 0.000 | 0.044 ± 0.000 | 0.110 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.176 ± 0.000 | 0.034 ± 0.000 | 0.097 ± 0.000 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | 0.212 ± 0.005 | 0.085 ± 0.001 | 0.136 ± 0.000 | 0.035 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.161 ± 0.000 | 0.035 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.169 ± 0.000 | 0.038 ± 0.000 | 0.101 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | 0.041 ± 0.000 | 0.021 ± 0.000 | 0.222 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.214 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | 0.044 ± 0.000 | 0.028 ± 0.000 | 0.231 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.035 ± 0.000 | 0.018 ± 0.000 | 0.216 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.040 ± 0.000 | 0.019 ± 0.000 | 0.216 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | 0.044 ± 0.000 | 0.021 ± 0.000 | 0.097 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.036 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | 0.047 ± 0.000 | 0.028 ± 0.000 | 0.108 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.040 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.044 ± 0.000 | 0.018 ± 0.000 | 0.094 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | 0.063 ± 0.000 | 0.057 ± 0.000 | 0.173 ± 0.003 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.035 ± 0.000 | 0.016 ± 0.000 | 0.123 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | 0.154 ± 0.007 | 0.185 ± 0.002 | 0.298 ± 0.004 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.037 ± 0.000 | 0.019 ± 0.000 | 0.126 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.044 ± 0.000 | 0.028 ± 0.000 | 0.138 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | 0.052 ± 0.000 | 0.056 ± 0.000 | 0.118 ± 0.001 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | 0.140 ± 0.002 | 0.183 ± 0.003 | 0.229 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.034 ± 0.000 | 0.027 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/run.yaml`
- Timestamp: `2026-12-28T19:57:51.667721+00:00`

Latest run: `./scripts/run_all.sh 8`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

### CPU Information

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

### Thread Environment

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

### Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

### Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/cpu_ops_t8_20261229_045751.csv`

### Linalg JVP/VJP Benchmark Items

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
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | 27.004 ± 0.078 | 55.104 ± 0.961 | 90.075 ± 0.656 | 104.775 ± 9.180 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | 2.827 ± 0.009 | 4.924 ± 0.010 | 4.368 ± 0.077 | 5.687 ± 0.103 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | 5.325 ± 0.017 | 12.331 ± 0.085 | 13.815 ± 0.065 | 25.461 ± 0.932 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | 26.772 ± 0.179 | 54.417 ± 0.807 | 65.796 ± 0.554 | 109.183 ± 4.997 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | 2.820 ± 0.014 | 4.935 ± 0.010 | 3.907 ± 0.020 | 5.753 ± 0.500 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | 5.228 ± 0.007 | 12.249 ± 0.024 | 11.074 ± 0.318 | 25.308 ± 1.042 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | 59.526 ± 1.172 | 29.388 ± 0.107 | 109.838 ± 1.243 | 42.881 ± 3.520 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | 1.684 ± 0.014 | 1.378 ± 0.005 | 3.601 ± 0.089 | 1.358 ± 0.075 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | 10.892 ± 0.166 | 5.443 ± 0.045 | 17.465 ± 0.165 | 7.110 ± 0.394 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | 60.987 ± 0.303 | 33.557 ± 0.170 | 54.269 ± 1.426 | 41.146 ± 2.059 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | 1.654 ± 0.006 | 1.365 ± 0.011 | 1.870 ± 0.015 | 1.501 ± 0.113 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | 10.734 ± 0.113 | 5.752 ± 0.063 | 7.588 ± 0.046 | 7.638 ± 0.264 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | 63.433 ± 5.036 | 40.574 ± 0.270 | 80.733 ± 0.546 | 85.258 ± 5.614 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | 1.829 ± 0.007 | 1.753 ± 0.004 | 2.848 ± 0.041 | 2.973 ± 0.204 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | 10.107 ± 0.068 | 7.533 ± 0.021 | 13.997 ± 0.736 | 16.749 ± 1.553 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | 63.033 ± 3.881 | 40.461 ± 0.288 | 80.082 ± 0.811 | 86.195 ± 5.398 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | 1.828 ± 0.012 | 1.764 ± 0.006 | 3.022 ± 0.029 | 3.278 ± 0.312 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | 10.147 ± 0.063 | 7.471 ± 0.140 | 15.269 ± 0.059 | 17.429 ± 2.357 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | 3.106 ± 0.009 | 5.892 ± 0.008 | 5.582 ± 0.016 | 7.230 ± 0.410 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | 0.242 ± 0.002 | 0.422 ± 0.001 | 0.645 ± 0.014 | 0.579 ± 0.010 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | 0.766 ± 0.006 | 1.436 ± 0.030 | 1.618 ± 0.084 | 2.013 ± 0.110 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | 2.924 ± 0.013 | 5.653 ± 0.015 | 9.138 ± 0.032 | 6.654 ± 0.294 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | 0.246 ± 0.001 | 0.424 ± 0.002 | 0.590 ± 0.019 | 0.575 ± 0.023 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | 0.757 ± 0.005 | 1.422 ± 0.016 | 2.202 ± 0.557 | 2.158 ± 0.049 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | 98.538 ± 0.762 | 151.259 ± 1.248 | 240.097 ± 1.494 | 342.477 ± 5.616 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | 7.258 ± 0.021 | 11.944 ± 0.040 | 12.148 ± 0.050 | 11.501 ± 1.130 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | 18.649 ± 0.106 | 34.455 ± 0.088 | 49.650 ± 0.507 | 76.292 ± 2.784 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | 95.877 ± 0.344 | 162.734 ± 0.452 | 228.764 ± 12.905 | 340.909 ± 6.574 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | 7.299 ± 0.026 | 12.028 ± 0.024 | 11.330 ± 0.033 | 11.336 ± 1.126 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | 18.323 ± 0.040 | 34.129 ± 0.045 | 53.530 ± 0.741 | 76.836 ± 4.356 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | 0.065 ± 0.000 | 0.051 ± 0.000 | 0.105 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | 0.047 ± 0.000 | 0.023 ± 0.000 | 0.081 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | 0.113 ± 0.001 | 0.127 ± 0.001 | 0.173 ± 0.003 | 0.090 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | 0.050 ± 0.000 | 0.025 ± 0.000 | 0.083 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | 0.055 ± 0.000 | 0.031 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | 0.062 ± 0.000 | 0.050 ± 0.000 | 0.089 ± 0.000 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | 0.044 ± 0.000 | 0.021 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | 0.109 ± 0.001 | 0.126 ± 0.001 | 0.150 ± 0.001 | 0.089 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | 0.047 ± 0.000 | 0.023 ± 0.000 | 0.070 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | 0.051 ± 0.000 | 0.030 ± 0.000 | 0.074 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | 0.146 ± 0.000 | 0.035 ± 0.000 | 0.150 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | 0.150 ± 0.001 | 0.028 ± 0.000 | 0.137 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | 0.197 ± 0.002 | 0.062 ± 0.000 | 0.228 ± 0.003 | 0.034 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | 0.149 ± 0.000 | 0.028 ± 0.000 | 0.137 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | 0.161 ± 0.000 | 0.030 ± 0.000 | 0.139 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | 0.144 ± 0.000 | 0.033 ± 0.000 | 0.117 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | 0.153 ± 0.000 | 0.026 ± 0.000 | 0.109 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | 0.193 ± 0.002 | 0.061 ± 0.000 | 0.148 ± 0.001 | 0.036 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | 0.150 ± 0.000 | 0.026 ± 0.000 | 0.110 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | 0.161 ± 0.000 | 0.029 ± 0.000 | 0.111 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | 0.159 ± 0.000 | 0.046 ± 0.000 | 0.108 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | 0.163 ± 0.000 | 0.035 ± 0.000 | 0.096 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | 0.217 ± 0.002 | 0.084 ± 0.001 | 0.142 ± 0.001 | 0.045 ± 0.004 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | 0.163 ± 0.001 | 0.036 ± 0.000 | 0.098 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | 0.172 ± 0.001 | 0.039 ± 0.000 | 0.098 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | 0.159 ± 0.000 | 0.045 ± 0.000 | 0.110 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | 0.167 ± 0.000 | 0.035 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | 0.220 ± 0.007 | 0.085 ± 0.001 | 0.157 ± 0.003 | 0.045 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | 0.164 ± 0.000 | 0.036 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | 0.172 ± 0.000 | 0.039 ± 0.000 | 0.101 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | 0.041 ± 0.000 | 0.022 ± 0.000 | 0.223 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | 0.030 ± 0.000 | 0.018 ± 0.000 | 0.216 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | 0.044 ± 0.000 | 0.028 ± 0.000 | 0.233 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | 0.035 ± 0.000 | 0.019 ± 0.000 | 0.216 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | 0.040 ± 0.000 | 0.019 ± 0.000 | 0.215 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | 0.044 ± 0.000 | 0.021 ± 0.000 | 0.097 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.093 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | 0.047 ± 0.001 | 0.028 ± 0.000 | 0.112 ± 0.000 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | 0.039 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | 0.044 ± 0.000 | 0.019 ± 0.000 | 0.093 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | 0.064 ± 0.000 | 0.058 ± 0.000 | 0.174 ± 0.003 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | 0.034 ± 0.000 | 0.016 ± 0.000 | 0.123 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | 0.153 ± 0.004 | 0.184 ± 0.003 | 0.298 ± 0.004 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | 0.039 ± 0.000 | 0.020 ± 0.000 | 0.126 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | 0.045 ± 0.000 | 0.029 ± 0.000 | 0.138 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | 0.052 ± 0.000 | 0.057 ± 0.000 | 0.119 ± 0.000 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | 0.026 ± 0.000 | 0.015 ± 0.000 | 0.076 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | 0.140 ± 0.001 | 0.183 ± 0.001 | 0.229 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | 0.035 ± 0.000 | 0.028 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
