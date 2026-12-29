# CPU Linalg JVP/VJP Benchmark Results

- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `evo2-zen5-16c`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/run.yaml`
- Timestamp: `2026-12-28T19:27:49.936811+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749`.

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

## Tenferro CPU BLAS Backend

- tenferro-rs features: `native`

## Python Backend Providers

- PyTorch: BLAS provider `mkl`, version `2.12.0+cpu`, BLAS_INFO `mkl`, LAPACK_INFO `mkl`
  - linked BLAS/LAPACK libs: `/home/shinaoka/work/evo2-weekly-2026-12-28/checkout/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`

## Threads: 4

- CSV: `data/results/evo2-zen5-16c/cpu/einsum/20261229_042749/cpu_ops_t4_20261229_042749.csv`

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

## Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
