# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `095725c5f9f4898ca9eab0a08d28fd04093d2093`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/run.yaml`
- Timestamp: `2026-12-21T00:34:11.174469+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261221_093411/cpu_ops_t1_20261221_093411.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | 263.942 ± 0.701 | 191.351 ± 0.627 | 449.159 ± 3.924 | 287.641 ± 1.632 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 8.688 ± 0.245 | 6.742 ± 0.277 | 9.376 ± 0.026 | 7.050 ± 0.037 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 42.530 ± 0.100 | 33.317 ± 0.049 | 66.420 ± 1.579 | 47.629 ± 0.036 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | 171.939 ± 0.593 | 190.474 ± 0.415 | 313.671 ± 0.274 | 286.149 ± 3.091 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.825 ± 0.032 | 6.461 ± 0.008 | 7.583 ± 0.021 | 7.067 ± 0.017 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 27.008 ± 0.194 | 33.352 ± 0.041 | 51.389 ± 1.389 | 47.362 ± 0.036 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | 270.688 ± 0.469 | 132.149 ± 0.088 | 567.456 ± 4.323 | 213.325 ± 0.364 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.066 ± 0.013 | 2.865 ± 0.007 | 9.177 ± 0.017 | 3.862 ± 0.008 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 35.685 ± 0.270 | 18.412 ± 0.021 | 83.332 ± 1.478 | 31.691 ± 0.031 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | 278.705 ± 1.781 | 155.710 ± 0.473 | 284.151 ± 1.106 | 205.558 ± 0.285 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.709 ± 0.007 | 3.029 ± 0.040 | 4.914 ± 0.007 | 3.858 ± 0.012 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 35.160 ± 0.050 | 21.264 ± 0.021 | 41.769 ± 1.482 | 30.568 ± 0.052 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | 417.449 ± 0.406 | 226.667 ± 0.361 | 382.031 ± 5.642 | 271.904 ± 0.276 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.440 ± 0.038 | 4.852 ± 0.018 | 7.019 ± 0.017 | 5.422 ± 0.057 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 58.359 ± 1.291 | 33.202 ± 0.076 | 62.285 ± 2.231 | 39.429 ± 0.038 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | 358.314 ± 1.115 | 223.189 ± 0.202 | 381.098 ± 6.967 | 293.486 ± 0.241 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.820 ± 0.013 | 4.749 ± 0.039 | 7.052 ± 0.016 | 5.513 ± 0.034 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 46.865 ± 0.027 | 32.980 ± 0.021 | 62.363 ± 1.640 | 44.049 ± 0.044 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | 23.073 ± 0.025 | 22.388 ± 0.028 | 35.336 ± 0.151 | 18.917 ± 0.031 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.653 ± 0.002 | 0.609 ± 0.002 | 0.898 ± 0.016 | 0.505 ± 0.022 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.515 ± 0.053 | 3.442 ± 0.008 | 6.132 ± 0.020 | 3.384 ± 0.010 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | 10.936 ± 0.028 | 21.998 ± 0.031 | 62.828 ± 0.360 | 18.508 ± 0.046 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.348 ± 0.003 | 0.612 ± 0.003 | 1.315 ± 0.011 | 0.515 ± 0.002 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.814 ± 0.010 | 3.403 ± 0.007 | 9.820 ± 0.029 | 3.422 ± 0.017 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | 771.591 ± 3.080 | 556.527 ± 1.502 | 849.305 ± 7.780 | 569.581 ± 1.746 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 18.436 ± 0.032 | 14.231 ± 0.024 | 17.096 ± 0.018 | 12.423 ± 0.033 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 119.291 ± 0.727 | 88.881 ± 1.031 | 131.518 ± 1.914 | 98.134 ± 0.299 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | 395.319 ± 1.752 | 559.434 ± 1.878 | 661.290 ± 14.377 | 576.420 ± 6.114 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 9.549 ± 0.017 | 14.279 ± 0.021 | 14.354 ± 0.009 | 12.400 ± 0.027 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 60.025 ± 2.216 | 86.662 ± 0.218 | 110.800 ± 0.131 | 97.838 ± 0.253 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | 0.063 ± 0.000 | 0.045 ± 0.000 | 0.101 ± 0.002 | 0.027 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.027 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | 0.164 ± 0.001 | 0.123 ± 0.000 | 0.165 ± 0.003 | 0.086 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.029 ± 0.000 | 0.019 ± 0.000 | 0.081 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.037 ± 0.000 | 0.025 ± 0.000 | 0.086 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | 0.041 ± 0.000 | 0.043 ± 0.000 | 0.086 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.067 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | 0.093 ± 0.000 | 0.120 ± 0.000 | 0.142 ± 0.000 | 0.088 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.028 ± 0.000 | 0.023 ± 0.000 | 0.073 ± 0.000 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | 0.076 ± 0.000 | 0.028 ± 0.000 | 0.138 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.064 ± 0.000 | 0.021 ± 0.000 | 0.126 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | 0.096 ± 0.000 | 0.044 ± 0.000 | 0.177 ± 0.003 | 0.025 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.066 ± 0.000 | 0.022 ± 0.000 | 0.126 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.070 ± 0.000 | 0.023 ± 0.000 | 0.128 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | 0.064 ± 0.000 | 0.027 ± 0.000 | 0.108 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.055 ± 0.000 | 0.020 ± 0.000 | 0.100 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | 0.084 ± 0.000 | 0.043 ± 0.000 | 0.137 ± 0.001 | 0.026 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.021 ± 0.000 | 0.102 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.000 | 0.022 ± 0.000 | 0.103 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | 0.075 ± 0.000 | 0.039 ± 0.000 | 0.100 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.058 ± 0.000 | 0.027 ± 0.000 | 0.090 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | 0.113 ± 0.000 | 0.068 ± 0.000 | 0.127 ± 0.001 | 0.033 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.061 ± 0.000 | 0.028 ± 0.000 | 0.090 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.065 ± 0.000 | 0.031 ± 0.000 | 0.092 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | 0.066 ± 0.000 | 0.039 ± 0.000 | 0.104 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.054 ± 0.000 | 0.028 ± 0.000 | 0.095 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | 0.091 ± 0.000 | 0.068 ± 0.000 | 0.130 ± 0.002 | 0.033 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.029 ± 0.000 | 0.095 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.000 | 0.032 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.216 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.209 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | 0.040 ± 0.000 | 0.024 ± 0.000 | 0.229 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.210 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.028 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.093 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.090 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.107 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.089 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.024 ± 0.000 | 0.015 ± 0.000 | 0.090 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | 0.088 ± 0.000 | 0.057 ± 0.000 | 0.169 ± 0.003 | 0.044 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.025 ± 0.000 | 0.012 ± 0.000 | 0.119 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | 0.279 ± 0.001 | 0.190 ± 0.001 | 0.287 ± 0.003 | 0.134 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.121 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.042 ± 0.000 | 0.026 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | 0.052 ± 0.000 | 0.057 ± 0.000 | 0.117 ± 0.001 | 0.045 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.074 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | 0.150 ± 0.000 | 0.190 ± 0.000 | 0.220 ± 0.004 | 0.135 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.077 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/run.yaml`
- Timestamp: `2026-12-21T01:19:00.336788+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261221_101900/cpu_ops_t4_20261221_101900.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | 84.568 ± 0.223 | 72.526 ± 0.070 | 143.310 ± 1.042 | 125.788 ± 3.283 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 8.508 ± 0.039 | 6.045 ± 0.243 | 4.057 ± 0.016 | 5.663 ± 0.126 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 13.749 ± 0.054 | 14.264 ± 0.023 | 22.377 ± 0.084 | 26.181 ± 0.282 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | 48.382 ± 0.189 | 72.049 ± 0.592 | 99.656 ± 0.127 | 125.857 ± 4.028 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 4.398 ± 0.113 | 6.380 ± 0.059 | 3.468 ± 0.012 | 5.682 ± 0.108 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 7.757 ± 0.025 | 14.262 ± 0.027 | 17.967 ± 0.445 | 26.674 ± 0.197 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | 80.676 ± 0.106 | 43.796 ± 0.065 | 181.677 ± 2.250 | 62.539 ± 0.848 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 2.279 ± 0.010 | 1.497 ± 0.004 | 3.674 ± 0.049 | 1.450 ± 0.019 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 12.225 ± 0.040 | 7.252 ± 0.024 | 29.660 ± 0.191 | 9.445 ± 0.344 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | 80.405 ± 1.586 | 48.672 ± 0.050 | 82.760 ± 1.814 | 61.262 ± 1.111 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 1.965 ± 0.005 | 1.569 ± 0.006 | 1.814 ± 0.013 | 1.340 ± 0.040 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 11.236 ± 0.019 | 8.163 ± 0.037 | 12.514 ± 0.040 | 9.116 ± 0.075 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | 128.134 ± 0.519 | 72.336 ± 0.072 | 118.629 ± 0.643 | 104.816 ± 0.976 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 3.153 ± 0.023 | 2.334 ± 0.004 | 2.816 ± 0.013 | 2.944 ± 0.084 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 19.124 ± 0.244 | 12.676 ± 0.035 | 20.078 ± 0.064 | 17.728 ± 0.598 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | 100.221 ± 0.302 | 72.487 ± 0.132 | 119.740 ± 0.433 | 104.378 ± 0.449 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 2.335 ± 0.007 | 2.312 ± 0.014 | 3.038 ± 0.032 | 3.069 ± 0.061 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 14.893 ± 0.045 | 12.423 ± 0.025 | 22.421 ± 0.155 | 18.538 ± 0.166 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | 8.610 ± 0.025 | 8.069 ± 0.021 | 8.922 ± 0.038 | 7.713 ± 0.045 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.472 ± 0.002 | 0.428 ± 0.001 | 0.514 ± 0.016 | 0.367 ± 0.007 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 1.761 ± 0.047 | 1.653 ± 0.014 | 1.930 ± 0.025 | 1.776 ± 0.017 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | 4.094 ± 0.017 | 7.767 ± 0.011 | 14.847 ± 0.039 | 7.464 ± 0.040 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.253 ± 0.001 | 0.429 ± 0.000 | 0.579 ± 0.015 | 0.377 ± 0.011 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 0.919 ± 0.007 | 1.635 ± 0.021 | 2.878 ± 0.009 | 1.791 ± 0.047 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | 294.976 ± 0.642 | 209.796 ± 1.893 | 323.044 ± 1.520 | 342.477 ± 1.444 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 18.012 ± 0.081 | 13.855 ± 0.037 | 10.987 ± 0.036 | 10.291 ± 0.093 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 51.630 ± 0.363 | 41.148 ± 0.036 | 63.662 ± 1.019 | 73.314 ± 0.756 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | 149.807 ± 0.149 | 224.291 ± 1.277 | 275.076 ± 2.819 | 347.292 ± 6.865 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.158 ± 0.033 | 13.850 ± 0.030 | 10.219 ± 0.021 | 10.930 ± 0.133 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 26.174 ± 0.029 | 41.116 ± 0.099 | 65.086 ± 1.435 | 73.146 ± 0.661 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | 0.065 ± 0.000 | 0.046 ± 0.000 | 0.103 ± 0.002 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | 0.180 ± 0.003 | 0.130 ± 0.001 | 0.169 ± 0.002 | 0.087 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.032 ± 0.000 | 0.020 ± 0.000 | 0.082 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.039 ± 0.000 | 0.026 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | 0.043 ± 0.000 | 0.044 ± 0.000 | 0.087 ± 0.001 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.024 ± 0.000 | 0.016 ± 0.000 | 0.067 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | 0.106 ± 0.003 | 0.128 ± 0.001 | 0.147 ± 0.000 | 0.089 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.030 ± 0.000 | 0.024 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | 0.081 ± 0.000 | 0.030 ± 0.000 | 0.146 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.070 ± 0.000 | 0.023 ± 0.000 | 0.134 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | 0.135 ± 0.001 | 0.057 ± 0.000 | 0.182 ± 0.003 | 0.023 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.132 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.075 ± 0.000 | 0.026 ± 0.000 | 0.134 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | 0.070 ± 0.000 | 0.029 ± 0.000 | 0.116 ± 0.001 | 0.013 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.061 ± 0.000 | 0.022 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | 0.119 ± 0.001 | 0.056 ± 0.001 | 0.141 ± 0.001 | 0.022 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.062 ± 0.000 | 0.022 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.065 ± 0.000 | 0.024 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | 0.081 ± 0.000 | 0.041 ± 0.000 | 0.105 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.065 ± 0.000 | 0.029 ± 0.000 | 0.095 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | 0.155 ± 0.002 | 0.082 ± 0.001 | 0.131 ± 0.001 | 0.035 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.067 ± 0.000 | 0.030 ± 0.000 | 0.096 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.072 ± 0.000 | 0.033 ± 0.000 | 0.096 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | 0.071 ± 0.000 | 0.041 ± 0.000 | 0.109 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.060 ± 0.000 | 0.029 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | 0.132 ± 0.001 | 0.084 ± 0.001 | 0.134 ± 0.001 | 0.034 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.061 ± 0.000 | 0.031 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.065 ± 0.000 | 0.033 ± 0.000 | 0.100 ± 0.000 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.218 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.214 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.232 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.030 ± 0.000 | 0.016 ± 0.000 | 0.214 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | 0.028 ± 0.000 | 0.019 ± 0.000 | 0.095 ± 0.000 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | 0.031 ± 0.000 | 0.026 ± 0.000 | 0.110 ± 0.001 | 0.014 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.026 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | 0.090 ± 0.000 | 0.059 ± 0.000 | 0.171 ± 0.004 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.121 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | 0.296 ± 0.001 | 0.205 ± 0.002 | 0.294 ± 0.004 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.124 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.118 ± 0.001 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | 0.161 ± 0.002 | 0.203 ± 0.001 | 0.226 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.080 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.030 ± 0.000 | 0.026 ± 0.000 | 0.088 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/run.yaml`
- Timestamp: `2026-12-21T01:50:46.289497+00:00`

Latest run: `./scripts/run_all.sh 8`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-refresh-495-527-2026-12-21/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261221_105046/cpu_ops_t8_20261221_105046.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | 56.701 ± 0.259 | 54.728 ± 0.877 | 88.784 ± 1.895 | 108.760 ± 6.558 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | 8.082 ± 0.057 | 6.099 ± 0.020 | 3.185 ± 0.297 | 5.739 ± 0.491 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | 10.226 ± 0.021 | 12.098 ± 0.043 | 14.451 ± 0.040 | 25.955 ± 1.285 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | 31.855 ± 0.267 | 53.799 ± 0.898 | 63.596 ± 0.350 | 108.251 ± 3.380 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | 4.099 ± 0.028 | 6.107 ± 0.024 | 2.860 ± 0.014 | 5.758 ± 0.075 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | 5.838 ± 0.083 | 12.002 ± 0.022 | 11.482 ± 0.048 | 25.550 ± 1.531 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | 50.370 ± 0.309 | 28.878 ± 0.033 | 107.956 ± 3.004 | 44.325 ± 2.812 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | 1.836 ± 0.006 | 1.312 ± 0.004 | 2.522 ± 0.024 | 1.386 ± 0.135 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | 8.527 ± 0.083 | 5.367 ± 0.013 | 17.319 ± 0.260 | 6.942 ± 0.271 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | 49.828 ± 1.557 | 32.288 ± 0.248 | 49.890 ± 1.228 | 42.549 ± 3.512 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | 1.523 ± 0.005 | 1.355 ± 0.006 | 1.292 ± 0.009 | 1.425 ± 0.074 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | 7.338 ± 0.034 | 6.101 ± 0.035 | 7.573 ± 0.209 | 7.415 ± 0.199 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | 76.793 ± 0.337 | 46.054 ± 0.307 | 78.800 ± 0.596 | 86.276 ± 5.593 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | 2.571 ± 0.015 | 2.026 ± 0.006 | 2.238 ± 0.012 | 2.970 ± 0.367 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | 12.896 ± 0.200 | 9.138 ± 0.040 | 14.259 ± 0.205 | 16.979 ± 0.981 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | 63.746 ± 0.415 | 46.671 ± 0.169 | 76.797 ± 0.335 | 84.592 ± 4.612 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | 1.832 ± 0.008 | 2.021 ± 0.008 | 2.332 ± 0.016 | 3.329 ± 0.109 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | 10.384 ± 0.034 | 9.007 ± 0.042 | 15.253 ± 0.422 | 17.362 ± 2.132 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | 6.226 ± 0.028 | 5.864 ± 0.008 | 5.514 ± 0.030 | 7.193 ± 0.300 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | 0.443 ± 0.003 | 0.391 ± 0.001 | 0.594 ± 0.081 | 0.547 ± 0.041 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | 1.430 ± 0.013 | 1.355 ± 0.010 | 1.552 ± 0.022 | 2.009 ± 0.127 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | 2.779 ± 0.011 | 5.643 ± 0.012 | 9.034 ± 0.027 | 6.650 ± 0.804 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | 0.239 ± 0.001 | 0.399 ± 0.001 | 0.588 ± 0.015 | 0.544 ± 0.051 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | 0.706 ± 0.002 | 1.339 ± 0.004 | 2.162 ± 0.014 | 2.006 ± 0.170 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | 226.457 ± 0.615 | 160.932 ± 0.330 | 236.096 ± 1.452 | 311.227 ± 6.380 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | 17.965 ± 0.116 | 13.571 ± 0.210 | 12.072 ± 0.913 | 10.787 ± 1.034 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | 44.670 ± 0.078 | 36.373 ± 0.131 | 47.708 ± 0.121 | 73.765 ± 1.509 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | 112.433 ± 0.200 | 173.599 ± 1.487 | 207.232 ± 1.794 | 319.008 ± 8.663 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | 9.131 ± 0.034 | 13.866 ± 0.022 | 9.284 ± 0.028 | 11.315 ± 0.282 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | 22.356 ± 0.037 | 35.989 ± 0.079 | 48.606 ± 0.146 | 76.678 ± 5.918 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | 0.065 ± 0.000 | 0.047 ± 0.000 | 0.104 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | 0.029 ± 0.000 | 0.019 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | 0.177 ± 0.005 | 0.130 ± 0.002 | 0.172 ± 0.003 | 0.087 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | 0.032 ± 0.000 | 0.021 ± 0.000 | 0.083 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | 0.040 ± 0.000 | 0.027 ± 0.000 | 0.087 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | 0.043 ± 0.000 | 0.045 ± 0.000 | 0.089 ± 0.000 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.068 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | 0.105 ± 0.001 | 0.128 ± 0.001 | 0.150 ± 0.001 | 0.088 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.074 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | 0.083 ± 0.000 | 0.031 ± 0.000 | 0.149 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.135 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | 0.135 ± 0.001 | 0.058 ± 0.000 | 0.226 ± 0.003 | 0.034 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | 0.073 ± 0.000 | 0.025 ± 0.000 | 0.134 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | 0.077 ± 0.000 | 0.026 ± 0.000 | 0.136 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | 0.070 ± 0.000 | 0.030 ± 0.000 | 0.118 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | 0.062 ± 0.000 | 0.023 ± 0.000 | 0.108 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | 0.119 ± 0.001 | 0.057 ± 0.000 | 0.148 ± 0.000 | 0.037 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | 0.062 ± 0.000 | 0.023 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | 0.065 ± 0.000 | 0.025 ± 0.000 | 0.110 ± 0.000 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | 0.082 ± 0.000 | 0.042 ± 0.000 | 0.107 ± 0.002 | 0.013 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | 0.067 ± 0.000 | 0.030 ± 0.000 | 0.095 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | 0.158 ± 0.002 | 0.082 ± 0.001 | 0.141 ± 0.001 | 0.045 ± 0.007 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | 0.068 ± 0.000 | 0.031 ± 0.000 | 0.096 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | 0.072 ± 0.000 | 0.034 ± 0.000 | 0.097 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | 0.071 ± 0.000 | 0.042 ± 0.000 | 0.111 ± 0.001 | 0.012 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | 0.060 ± 0.000 | 0.030 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | 0.131 ± 0.001 | 0.083 ± 0.002 | 0.157 ± 0.003 | 0.045 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | 0.062 ± 0.000 | 0.031 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | 0.066 ± 0.000 | 0.034 ± 0.000 | 0.101 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | 0.033 ± 0.000 | 0.019 ± 0.000 | 0.221 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.214 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.232 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.215 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | 0.030 ± 0.000 | 0.017 ± 0.000 | 0.215 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | 0.027 ± 0.000 | 0.019 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.090 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.108 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.016 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | 0.090 ± 0.000 | 0.060 ± 0.000 | 0.173 ± 0.003 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | 0.028 ± 0.000 | 0.014 ± 0.000 | 0.121 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | 0.298 ± 0.002 | 0.202 ± 0.002 | 0.298 ± 0.003 | 0.133 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.136 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.117 ± 0.000 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | 0.165 ± 0.005 | 0.201 ± 0.001 | 0.231 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | 0.030 ± 0.000 | 0.027 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
