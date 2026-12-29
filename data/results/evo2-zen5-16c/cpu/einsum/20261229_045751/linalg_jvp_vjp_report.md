# CPU Linalg JVP/VJP Benchmark Results

- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/run.yaml`
- Timestamp: `2026-12-28T19:57:51.667721+00:00`

Latest run: `./scripts/run_all.sh 8`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751`.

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

## Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

## Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

## Threads: 8

- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_045751/cpu_ops_t8_20261229_045751.csv`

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

## Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
