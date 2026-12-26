# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `evo2-zen5-16c`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `43d0c6c4349dc7d5e7b73123902b112c109f4486`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/run.yaml`
- Timestamp: `2026-12-23T08:53:41.011987+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340`.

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261223_175340/cpu_ops_t1_20261223_175340.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `1024x1024` | 265.573 ± 0.495 | 194.140 ± 0.820 | 449.858 ± 3.698 | 284.376 ± 0.263 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 8.476 ± 0.223 | 6.660 ± 0.015 | 9.333 ± 0.016 | 7.038 ± 0.010 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 42.626 ± 0.141 | 33.178 ± 0.051 | 69.346 ± 0.209 | 47.771 ± 0.042 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `1024x1024` | 168.140 ± 0.299 | 193.081 ± 0.712 | 317.150 ± 0.574 | 286.870 ± 0.540 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.704 ± 0.035 | 6.631 ± 0.006 | 7.566 ± 0.017 | 7.056 ± 0.018 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 27.161 ± 0.038 | 33.122 ± 0.069 | 51.292 ± 0.267 | 48.020 ± 0.681 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `1024x1024` | 271.953 ± 0.361 | 132.177 ± 0.041 | 582.419 ± 8.595 | 213.437 ± 0.484 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.033 ± 0.013 | 2.873 ± 0.005 | 9.149 ± 0.017 | 3.871 ± 0.113 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 35.763 ± 0.045 | 18.268 ± 0.029 | 82.950 ± 0.807 | 31.803 ± 0.066 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `1024x1024` | 278.433 ± 1.496 | 156.326 ± 0.253 | 288.104 ± 0.943 | 205.784 ± 0.484 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.709 ± 0.008 | 3.002 ± 0.002 | 4.912 ± 0.009 | 3.881 ± 0.012 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 35.308 ± 0.024 | 21.231 ± 0.041 | 43.866 ± 1.682 | 30.495 ± 0.019 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `1024x1024` | 419.038 ± 0.251 | 227.046 ± 0.281 | 385.943 ± 6.381 | 277.820 ± 3.197 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.235 ± 0.074 | 4.762 ± 0.005 | 6.969 ± 0.015 | 5.387 ± 0.034 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 56.350 ± 0.481 | 33.130 ± 0.025 | 64.215 ± 1.854 | 39.538 ± 0.036 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `1024x1024` | 357.519 ± 0.948 | 222.337 ± 0.155 | 381.613 ± 7.744 | 306.183 ± 4.395 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.700 ± 0.020 | 4.627 ± 0.028 | 6.998 ± 0.021 | 5.545 ± 0.034 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 46.928 ± 0.034 | 32.349 ± 0.025 | 61.147 ± 1.628 | 44.201 ± 0.035 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `1024x1024,rhs=1` | 23.292 ± 0.047 | 22.483 ± 0.021 | 36.160 ± 0.099 | 18.919 ± 0.024 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.641 ± 0.002 | 0.634 ± 0.003 | 0.899 ± 0.012 | 0.504 ± 0.010 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.520 ± 0.046 | 3.442 ± 0.004 | 6.097 ± 0.021 | 3.394 ± 0.018 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `1024x1024,rhs=1` | 11.112 ± 0.025 | 21.874 ± 0.019 | 62.354 ± 0.341 | 18.490 ± 0.040 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.345 ± 0.001 | 0.628 ± 0.001 | 1.309 ± 0.008 | 0.518 ± 0.001 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.790 ± 0.007 | 3.440 ± 0.006 | 9.841 ± 0.014 | 3.428 ± 0.012 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `1024x1024` | 769.072 ± 2.108 | 560.946 ± 2.369 | 846.626 ± 4.554 | 582.563 ± 0.527 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 18.324 ± 0.026 | 14.199 ± 0.032 | 17.026 ± 0.028 | 12.385 ± 0.032 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 120.503 ± 1.139 | 88.018 ± 2.256 | 134.133 ± 1.521 | 102.056 ± 0.207 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `1024x1024` | 396.246 ± 2.325 | 563.206 ± 1.783 | 653.806 ± 4.367 | 587.066 ± 2.441 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 9.557 ± 0.015 | 14.220 ± 0.041 | 14.255 ± 0.022 | 12.401 ± 0.024 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 61.424 ± 0.721 | 87.120 ± 0.528 | 111.422 ± 0.649 | 101.835 ± 0.626 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `16x16` | 0.063 ± 0.000 | 0.045 ± 0.000 | 0.103 ± 0.002 | 0.027 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.027 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `32x32` | 0.164 ± 0.000 | 0.122 ± 0.000 | 0.165 ± 0.004 | 0.087 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.030 ± 0.000 | 0.019 ± 0.000 | 0.081 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.037 ± 0.000 | 0.025 ± 0.000 | 0.086 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `16x16` | 0.041 ± 0.000 | 0.043 ± 0.000 | 0.087 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.067 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `32x32` | 0.093 ± 0.000 | 0.120 ± 0.000 | 0.142 ± 0.000 | 0.088 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.029 ± 0.000 | 0.023 ± 0.000 | 0.074 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `16x16` | 0.075 ± 0.000 | 0.027 ± 0.000 | 0.141 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.064 ± 0.000 | 0.021 ± 0.000 | 0.126 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `32x32` | 0.097 ± 0.000 | 0.044 ± 0.000 | 0.177 ± 0.004 | 0.025 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.066 ± 0.000 | 0.022 ± 0.000 | 0.126 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.070 ± 0.000 | 0.023 ± 0.000 | 0.128 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `16x16` | 0.064 ± 0.000 | 0.027 ± 0.000 | 0.110 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.055 ± 0.000 | 0.020 ± 0.000 | 0.101 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `32x32` | 0.083 ± 0.000 | 0.043 ± 0.000 | 0.136 ± 0.001 | 0.026 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.021 ± 0.000 | 0.101 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.000 | 0.022 ± 0.000 | 0.103 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `16x16` | 0.075 ± 0.000 | 0.039 ± 0.000 | 0.101 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.059 ± 0.000 | 0.027 ± 0.000 | 0.091 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `32x32` | 0.114 ± 0.000 | 0.067 ± 0.000 | 0.129 ± 0.001 | 0.033 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.061 ± 0.000 | 0.028 ± 0.000 | 0.090 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.066 ± 0.000 | 0.031 ± 0.000 | 0.093 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `16x16` | 0.065 ± 0.000 | 0.039 ± 0.000 | 0.106 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.054 ± 0.000 | 0.027 ± 0.000 | 0.093 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `32x32` | 0.092 ± 0.001 | 0.067 ± 0.000 | 0.130 ± 0.001 | 0.033 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.028 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.000 | 0.031 ± 0.000 | 0.096 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `16x16,rhs=1` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.219 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `32x32,rhs=1` | 0.040 ± 0.000 | 0.023 ± 0.000 | 0.231 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.027 ± 0.000 | 0.013 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.214 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `16x16,rhs=1` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.094 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.091 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `32x32,rhs=1` | 0.029 ± 0.000 | 0.024 ± 0.000 | 0.107 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.023 ± 0.000 | 0.014 ± 0.000 | 0.090 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.024 ± 0.000 | 0.015 ± 0.000 | 0.092 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `16x16` | 0.090 ± 0.000 | 0.058 ± 0.000 | 0.170 ± 0.003 | 0.045 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.025 ± 0.000 | 0.012 ± 0.000 | 0.118 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `32x32` | 0.278 ± 0.001 | 0.193 ± 0.000 | 0.284 ± 0.003 | 0.132 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.121 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.042 ± 0.000 | 0.025 ± 0.000 | 0.134 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `16x16` | 0.053 ± 0.000 | 0.057 ± 0.000 | 0.117 ± 0.001 | 0.045 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `32x32` | 0.149 ± 0.000 | 0.190 ± 0.000 | 0.220 ± 0.004 | 0.134 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.078 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.029 ± 0.000 | 0.025 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/run.yaml`
- Timestamp: `2026-12-23T09:38:18.473942+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818`.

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261223_183818/cpu_ops_t4_20261223_183818.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `1024x1024` | 84.218 ± 0.337 | 73.812 ± 0.897 | 150.492 ± 2.333 | 125.942 ± 0.376 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 8.241 ± 0.035 | 6.162 ± 0.238 | 4.064 ± 0.024 | 5.114 ± 0.062 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 13.761 ± 0.110 | 14.417 ± 0.044 | 22.426 ± 0.037 | 26.083 ± 0.163 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `1024x1024` | 47.817 ± 0.140 | 72.666 ± 0.552 | 104.826 ± 2.218 | 127.829 ± 2.279 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 4.319 ± 0.054 | 6.357 ± 0.036 | 3.523 ± 0.011 | 5.193 ± 0.062 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 7.956 ± 0.041 | 14.371 ± 0.013 | 18.047 ± 0.063 | 26.563 ± 0.129 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `1024x1024` | 80.318 ± 0.121 | 43.622 ± 0.143 | 201.075 ± 2.907 | 63.170 ± 1.440 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 2.307 ± 0.030 | 1.493 ± 0.008 | 3.723 ± 0.060 | 1.319 ± 0.025 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 12.267 ± 0.040 | 7.272 ± 0.019 | 29.976 ± 0.824 | 9.512 ± 0.427 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `1024x1024` | 79.956 ± 1.551 | 48.568 ± 0.076 | 84.677 ± 2.131 | 60.297 ± 0.909 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 1.947 ± 0.008 | 1.575 ± 0.008 | 1.809 ± 0.015 | 1.438 ± 0.209 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 11.139 ± 0.032 | 8.205 ± 0.019 | 12.567 ± 0.050 | 9.163 ± 0.292 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `1024x1024` | 127.729 ± 0.189 | 72.402 ± 0.082 | 121.499 ± 1.827 | 104.882 ± 0.826 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 3.119 ± 0.018 | 2.321 ± 0.010 | 2.812 ± 0.019 | 2.722 ± 0.093 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 19.010 ± 0.154 | 12.736 ± 0.014 | 20.132 ± 0.321 | 17.663 ± 0.150 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `1024x1024` | 100.227 ± 0.105 | 72.515 ± 0.101 | 125.325 ± 2.234 | 104.451 ± 0.621 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 2.315 ± 0.005 | 2.312 ± 0.005 | 3.039 ± 0.024 | 2.850 ± 0.075 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 14.803 ± 0.019 | 12.393 ± 0.031 | 22.546 ± 0.087 | 19.045 ± 0.297 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `1024x1024,rhs=1` | 8.665 ± 0.032 | 8.189 ± 0.012 | 8.943 ± 2.090 | 7.699 ± 0.018 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.475 ± 0.003 | 0.439 ± 0.001 | 0.529 ± 0.015 | 0.519 ± 0.078 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 1.756 ± 0.014 | 1.678 ± 0.035 | 1.925 ± 0.025 | 1.785 ± 0.031 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `1024x1024,rhs=1` | 4.071 ± 0.016 | 7.875 ± 0.010 | 17.032 ± 0.035 | 7.482 ± 0.023 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.256 ± 0.003 | 0.433 ± 0.001 | 0.592 ± 0.018 | 0.394 ± 0.122 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 0.903 ± 0.004 | 1.658 ± 0.006 | 2.882 ± 0.023 | 1.802 ± 0.056 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `1024x1024` | 294.717 ± 0.697 | 211.362 ± 2.212 | 324.073 ± 2.193 | 344.561 ± 7.389 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 17.978 ± 0.067 | 13.817 ± 0.032 | 10.926 ± 0.023 | 10.296 ± 0.107 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 51.569 ± 0.152 | 41.152 ± 0.044 | 65.556 ± 0.095 | 77.037 ± 0.898 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `1024x1024` | 149.175 ± 0.271 | 224.381 ± 0.761 | 278.278 ± 2.172 | 352.313 ± 9.403 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.122 ± 0.033 | 13.767 ± 0.033 | 10.274 ± 0.021 | 10.269 ± 0.138 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 26.256 ± 0.031 | 40.893 ± 0.028 | 71.396 ± 3.959 | 76.731 ± 1.727 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `16x16` | 0.065 ± 0.000 | 0.046 ± 0.000 | 0.103 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `32x32` | 0.180 ± 0.005 | 0.131 ± 0.001 | 0.169 ± 0.003 | 0.088 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.032 ± 0.000 | 0.020 ± 0.000 | 0.081 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.040 ± 0.000 | 0.026 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `16x16` | 0.043 ± 0.000 | 0.045 ± 0.000 | 0.087 ± 0.001 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.024 ± 0.000 | 0.016 ± 0.000 | 0.068 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `32x32` | 0.107 ± 0.002 | 0.129 ± 0.001 | 0.148 ± 0.001 | 0.088 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.071 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.073 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `16x16` | 0.081 ± 0.000 | 0.030 ± 0.000 | 0.146 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.069 ± 0.000 | 0.023 ± 0.000 | 0.133 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `32x32` | 0.135 ± 0.001 | 0.057 ± 0.000 | 0.181 ± 0.004 | 0.024 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.071 ± 0.000 | 0.024 ± 0.000 | 0.132 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.075 ± 0.000 | 0.025 ± 0.000 | 0.134 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `16x16` | 0.070 ± 0.000 | 0.029 ± 0.000 | 0.116 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.061 ± 0.000 | 0.022 ± 0.000 | 0.107 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `32x32` | 0.118 ± 0.001 | 0.056 ± 0.000 | 0.140 ± 0.001 | 0.023 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.062 ± 0.000 | 0.022 ± 0.000 | 0.108 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.065 ± 0.000 | 0.024 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `16x16` | 0.081 ± 0.000 | 0.041 ± 0.000 | 0.104 ± 0.002 | 0.013 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.065 ± 0.000 | 0.029 ± 0.000 | 0.095 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `32x32` | 0.154 ± 0.003 | 0.081 ± 0.001 | 0.131 ± 0.001 | 0.035 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.066 ± 0.000 | 0.030 ± 0.000 | 0.094 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.071 ± 0.000 | 0.033 ± 0.000 | 0.096 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `16x16` | 0.070 ± 0.000 | 0.041 ± 0.000 | 0.108 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.060 ± 0.000 | 0.029 ± 0.000 | 0.097 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `32x32` | 0.130 ± 0.003 | 0.082 ± 0.001 | 0.134 ± 0.000 | 0.035 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.061 ± 0.000 | 0.031 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.064 ± 0.000 | 0.033 ± 0.000 | 0.098 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `16x16,rhs=1` | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.219 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `32x32,rhs=1` | 0.040 ± 0.000 | 0.025 ± 0.000 | 0.231 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.213 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.030 ± 0.000 | 0.016 ± 0.000 | 0.213 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `16x16,rhs=1` | 0.027 ± 0.000 | 0.019 ± 0.000 | 0.095 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `32x32,rhs=1` | 0.032 ± 0.000 | 0.025 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.091 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.091 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `16x16` | 0.090 ± 0.000 | 0.059 ± 0.000 | 0.171 ± 0.003 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.027 ± 0.000 | 0.013 ± 0.000 | 0.118 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `32x32` | 0.294 ± 0.002 | 0.204 ± 0.001 | 0.295 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.123 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.135 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `16x16` | 0.053 ± 0.000 | 0.059 ± 0.000 | 0.118 ± 0.001 | 0.046 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.022 ± 0.000 | 0.013 ± 0.000 | 0.075 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `32x32` | 0.162 ± 0.004 | 0.203 ± 0.003 | 0.226 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.080 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.030 ± 0.000 | 0.026 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 8

Source report: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/run.yaml`
- Timestamp: `2026-12-23T10:09:08.342856+00:00`

Latest run: `./scripts/run_all.sh 8`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908`.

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
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/tenferro-bench-weekly/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261223_190908/cpu_ops_t8_20261223_190908.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 8 | `1024x1024` | 56.987 ± 0.345 | 56.383 ± 0.932 | 91.802 ± 0.431 | 104.957 ± 6.831 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `256x256` | 7.816 ± 0.079 | 6.190 ± 0.014 | 4.076 ± 1.000 | 5.728 ± 0.135 |
| large | `grad_sum_eigh_jvp` | f64 | 8 | `512x512` | 10.220 ± 0.015 | 12.089 ± 0.027 | 14.618 ± 0.094 | 25.734 ± 1.254 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `1024x1024` | 31.904 ± 0.134 | 54.999 ± 0.931 | 65.428 ± 0.641 | 107.191 ± 4.697 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `256x256` | 4.065 ± 0.025 | 6.193 ± 0.021 | 2.886 ± 0.011 | 5.630 ± 0.258 |
| large | `grad_sum_eigh_vjp` | f64 | 8 | `512x512` | 5.677 ± 0.045 | 12.023 ± 0.021 | 11.722 ± 0.041 | 25.750 ± 1.128 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `1024x1024` | 50.006 ± 0.213 | 28.831 ± 0.082 | 106.676 ± 0.830 | 43.303 ± 2.368 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `256x256` | 1.831 ± 0.016 | 1.312 ± 0.003 | 2.490 ± 0.022 | 1.324 ± 0.165 |
| large | `grad_sum_lu_jvp` | f64 | 8 | `512x512` | 8.422 ± 0.086 | 5.403 ± 0.024 | 17.508 ± 0.136 | 6.988 ± 0.238 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `1024x1024` | 50.186 ± 1.596 | 32.249 ± 0.143 | 49.407 ± 0.196 | 41.691 ± 1.397 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `256x256` | 1.519 ± 0.004 | 1.374 ± 0.010 | 1.271 ± 0.008 | 1.307 ± 0.020 |
| large | `grad_sum_lu_vjp` | f64 | 8 | `512x512` | 7.244 ± 0.029 | 6.129 ± 0.027 | 7.801 ± 0.221 | 7.463 ± 0.431 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `1024x1024` | 76.499 ± 0.233 | 45.566 ± 0.058 | 78.267 ± 0.371 | 87.304 ± 4.276 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `256x256` | 2.551 ± 0.019 | 2.013 ± 0.005 | 2.809 ± 0.572 | 3.110 ± 0.130 |
| large | `grad_sum_qr_jvp` | f64 | 8 | `512x512` | 12.798 ± 0.508 | 9.100 ± 0.032 | 13.133 ± 0.335 | 16.939 ± 1.940 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `1024x1024` | 62.493 ± 0.287 | 46.511 ± 0.245 | 76.146 ± 0.428 | 86.671 ± 7.238 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `256x256` | 1.808 ± 0.007 | 2.010 ± 0.007 | 2.317 ± 0.016 | 3.372 ± 0.103 |
| large | `grad_sum_qr_vjp` | f64 | 8 | `512x512` | 9.938 ± 0.032 | 8.997 ± 0.018 | 14.851 ± 0.286 | 17.739 ± 1.943 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `1024x1024,rhs=1` | 6.233 ± 0.021 | 5.721 ± 0.013 | 5.473 ± 0.046 | 7.309 ± 0.995 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `256x256,rhs=1` | 0.439 ± 0.005 | 0.393 ± 0.001 | 1.320 ± 0.713 | 0.583 ± 0.024 |
| large | `grad_sum_solve_jvp` | f64 | 8 | `512x512,rhs=1` | 1.468 ± 0.060 | 1.365 ± 0.006 | 1.327 ± 0.027 | 1.949 ± 0.145 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `1024x1024,rhs=1` | 2.805 ± 0.029 | 5.488 ± 0.010 | 9.022 ± 0.042 | 6.995 ± 1.618 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `256x256,rhs=1` | 0.239 ± 0.001 | 0.400 ± 0.001 | 0.584 ± 0.016 | 0.552 ± 0.070 |
| large | `grad_sum_solve_vjp` | f64 | 8 | `512x512,rhs=1` | 0.761 ± 0.004 | 1.348 ± 0.027 | 1.951 ± 0.011 | 2.184 ± 0.097 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `1024x1024` | 226.608 ± 0.959 | 160.726 ± 0.762 | 238.952 ± 1.177 | 319.813 ± 3.739 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `256x256` | 17.733 ± 0.113 | 13.640 ± 0.082 | 12.265 ± 0.075 | 10.823 ± 0.941 |
| large | `grad_sum_svd_s_jvp` | f64 | 8 | `512x512` | 44.355 ± 0.193 | 36.326 ± 0.180 | 48.745 ± 0.095 | 76.464 ± 3.302 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `1024x1024` | 111.967 ± 0.211 | 173.720 ± 1.332 | 208.725 ± 3.791 | 325.901 ± 21.654 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `256x256` | 9.104 ± 0.027 | 13.722 ± 0.025 | 11.368 ± 0.065 | 11.213 ± 1.094 |
| large | `grad_sum_svd_s_vjp` | f64 | 8 | `512x512` | 22.287 ± 0.100 | 35.953 ± 0.014 | 48.304 ± 0.465 | 76.400 ± 1.071 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `16x16` | 0.065 ± 0.000 | 0.047 ± 0.000 | 0.104 ± 0.001 | 0.028 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `2x2` | 0.029 ± 0.000 | 0.018 ± 0.000 | 0.080 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `32x32` | 0.179 ± 0.004 | 0.131 ± 0.002 | 0.174 ± 0.003 | 0.088 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `4x4` | 0.032 ± 0.000 | 0.020 ± 0.000 | 0.082 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 8 | `8x8` | 0.039 ± 0.000 | 0.027 ± 0.000 | 0.086 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `16x16` | 0.043 ± 0.000 | 0.045 ± 0.000 | 0.088 ± 0.000 | 0.029 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `2x2` | 0.025 ± 0.000 | 0.017 ± 0.000 | 0.068 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `32x32` | 0.105 ± 0.001 | 0.128 ± 0.001 | 0.152 ± 0.001 | 0.088 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `4x4` | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.070 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 8 | `8x8` | 0.030 ± 0.000 | 0.025 ± 0.000 | 0.073 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `16x16` | 0.081 ± 0.001 | 0.030 ± 0.000 | 0.148 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `2x2` | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.136 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `32x32` | 0.133 ± 0.001 | 0.057 ± 0.000 | 0.231 ± 0.004 | 0.034 ± 0.004 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `4x4` | 0.072 ± 0.000 | 0.024 ± 0.000 | 0.135 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 8 | `8x8` | 0.076 ± 0.000 | 0.026 ± 0.000 | 0.136 ± 0.002 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `16x16` | 0.070 ± 0.000 | 0.029 ± 0.000 | 0.118 ± 0.000 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `2x2` | 0.061 ± 0.000 | 0.023 ± 0.000 | 0.107 ± 0.000 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `32x32` | 0.117 ± 0.002 | 0.057 ± 0.000 | 0.150 ± 0.001 | 0.037 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `4x4` | 0.062 ± 0.000 | 0.023 ± 0.000 | 0.109 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 8 | `8x8` | 0.065 ± 0.000 | 0.025 ± 0.000 | 0.110 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `16x16` | 0.081 ± 0.000 | 0.041 ± 0.000 | 0.106 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `2x2` | 0.065 ± 0.000 | 0.030 ± 0.000 | 0.096 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `32x32` | 0.155 ± 0.003 | 0.081 ± 0.001 | 0.142 ± 0.001 | 0.047 ± 0.021 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `4x4` | 0.068 ± 0.000 | 0.031 ± 0.000 | 0.095 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 8 | `8x8` | 0.072 ± 0.000 | 0.034 ± 0.000 | 0.096 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `16x16` | 0.070 ± 0.000 | 0.041 ± 0.000 | 0.108 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `2x2` | 0.060 ± 0.000 | 0.030 ± 0.000 | 0.098 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `32x32` | 0.130 ± 0.001 | 0.082 ± 0.001 | 0.158 ± 0.003 | 0.047 ± 0.005 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `4x4` | 0.062 ± 0.000 | 0.031 ± 0.000 | 0.099 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 8 | `8x8` | 0.065 ± 0.000 | 0.034 ± 0.000 | 0.100 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `16x16,rhs=1` | 0.033 ± 0.000 | 0.019 ± 0.000 | 0.222 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.213 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `32x32,rhs=1` | 0.040 ± 0.001 | 0.025 ± 0.000 | 0.231 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `4x4,rhs=1` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.217 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 8 | `8x8,rhs=1` | 0.030 ± 0.000 | 0.017 ± 0.000 | 0.216 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `16x16,rhs=1` | 0.028 ± 0.000 | 0.019 ± 0.000 | 0.096 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `2x2,rhs=1` | 0.026 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `32x32,rhs=1` | 0.032 ± 0.000 | 0.026 ± 0.000 | 0.109 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.016 ± 0.000 | 0.092 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 8 | `8x8,rhs=1` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.092 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `16x16` | 0.091 ± 0.000 | 0.060 ± 0.000 | 0.170 ± 0.004 | 0.046 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `2x2` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.120 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `32x32` | 0.297 ± 0.001 | 0.203 ± 0.004 | 0.302 ± 0.003 | 0.136 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `4x4` | 0.031 ± 0.000 | 0.017 ± 0.000 | 0.124 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 8 | `8x8` | 0.044 ± 0.000 | 0.027 ± 0.000 | 0.137 ± 0.001 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `16x16` | 0.054 ± 0.000 | 0.059 ± 0.000 | 0.118 ± 0.001 | 0.047 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `2x2` | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.075 ± 0.000 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `32x32` | 0.162 ± 0.005 | 0.201 ± 0.001 | 0.233 ± 0.003 | 0.135 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `4x4` | 0.024 ± 0.000 | 0.017 ± 0.000 | 0.079 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 8 | `8x8` | 0.031 ± 0.000 | 0.027 ± 0.000 | 0.089 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
