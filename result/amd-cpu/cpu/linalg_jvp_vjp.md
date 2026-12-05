# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `ee3d9b6c7084c54248c0a62d56776d7c11739e3f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261205_175142/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261205_175142/run.yaml`
- Timestamp: `2026-12-05T17:51:42.149143+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261205_175142`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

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
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/amd-cpu/cpu/einsum/20261205_175142/cpu_ops_t1_20261205_175142.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 9.408 ± 0.303 | 6.562 ± 0.015 | 6.608 ± 0.109 | 4.918 ± 0.028 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 41.998 ± 0.397 | 31.718 ± 0.516 | 40.409 ± 0.118 | 29.852 ± 0.272 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 6.432 ± 1.373 | 6.508 ± 0.033 | 5.445 ± 0.107 | 4.910 ± 0.111 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 23.662 ± 0.261 | 30.641 ± 0.517 | 32.359 ± 2.389 | 29.180 ± 0.296 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 3.750 ± 0.042 | 2.041 ± 0.038 | 8.737 ± 0.328 | 2.546 ± 0.010 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 25.268 ± 0.586 | 12.803 ± 0.165 | 53.413 ± 0.294 | 19.075 ± 0.322 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 3.506 ± 0.041 | 2.167 ± 0.026 | 3.529 ± 0.064 | 2.593 ± 0.034 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 25.540 ± 0.379 | 14.651 ± 0.608 | 25.721 ± 7.681 | 17.779 ± 0.102 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 5.297 ± 0.030 | 3.336 ± 0.021 | 5.066 ± 0.097 | 3.598 ± 0.064 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 40.232 ± 13.217 | 22.405 ± 0.676 | 34.246 ± 1.430 | 24.477 ± 1.234 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 4.097 ± 0.023 | 3.250 ± 0.035 | 4.997 ± 0.065 | 3.571 ± 0.010 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 31.013 ± 0.494 | 21.473 ± 0.274 | 34.935 ± 0.464 | 27.309 ± 0.028 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.539 ± 0.002 | 0.460 ± 0.003 | 0.656 ± 0.015 | 0.348 ± 0.006 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 2.794 ± 0.014 | 2.479 ± 0.031 | 3.107 ± 0.033 | 2.333 ± 0.010 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.291 ± 0.011 | 0.456 ± 0.003 | 0.968 ± 0.029 | 0.342 ± 0.002 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.479 ± 0.049 | 2.518 ± 0.017 | 5.685 ± 0.054 | 2.275 ± 0.012 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 13.372 ± 0.077 | 10.366 ± 0.242 | 13.996 ± 0.135 | 8.218 ± 0.016 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 81.127 ± 1.501 | 61.905 ± 2.476 | 86.017 ± 3.123 | 58.071 ± 2.673 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 6.949 ± 0.046 | 10.351 ± 0.175 | 10.347 ± 0.311 | 9.341 ± 0.097 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 40.805 ± 0.182 | 61.662 ± 0.539 | 64.974 ± 2.383 | 60.366 ± 1.323 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.061 ± 0.000 | 0.013 ± 0.000 | 0.057 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.063 ± 0.000 | 0.015 ± 0.000 | 0.058 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.070 ± 0.001 | 0.020 ± 0.001 | 0.062 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.026 ± 0.000 | 0.012 ± 0.000 | 0.047 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.027 ± 0.000 | 0.015 ± 0.000 | 0.049 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.031 ± 0.000 | 0.020 ± 0.000 | 0.051 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.158 ± 0.002 | 0.016 ± 0.000 | 0.094 ± 0.004 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.160 ± 0.001 | 0.017 ± 0.000 | 0.096 ± 0.004 | 0.006 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.163 ± 0.035 | 0.018 ± 0.000 | 0.093 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.065 ± 0.001 | 0.015 ± 0.000 | 0.076 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.066 ± 0.002 | 0.016 ± 0.000 | 0.075 ± 0.004 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.075 ± 0.001 | 0.016 ± 0.000 | 0.073 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.174 ± 0.003 | 0.021 ± 0.000 | 0.065 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.176 ± 0.001 | 0.022 ± 0.000 | 0.066 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.179 ± 0.005 | 0.033 ± 0.010 | 0.070 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.058 ± 0.001 | 0.020 ± 0.000 | 0.066 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.059 ± 0.001 | 0.022 ± 0.000 | 0.067 ± 0.005 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.061 ± 0.001 | 0.022 ± 0.000 | 0.070 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.049 ± 0.000 | 0.012 ± 0.000 | 0.156 ± 0.003 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.049 ± 0.000 | 0.013 ± 0.000 | 0.148 ± 0.002 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.052 ± 0.000 | 0.014 ± 0.000 | 0.147 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.013 ± 0.000 | 0.064 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.029 ± 0.001 | 0.013 ± 0.000 | 0.064 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.029 ± 0.001 | 0.014 ± 0.001 | 0.065 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.050 ± 0.000 | 0.009 ± 0.000 | 0.091 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.054 ± 0.001 | 0.012 ± 0.000 | 0.088 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.063 ± 0.000 | 0.019 ± 0.000 | 0.099 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.025 ± 0.001 | 0.009 ± 0.000 | 0.052 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.027 ± 0.001 | 0.012 ± 0.000 | 0.055 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.032 ± 0.001 | 0.020 ± 0.003 | 0.064 ± 0.001 | 0.012 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261205_181946/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261205_181946/run.yaml`
- Timestamp: `2026-12-05T18:19:46.434494+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261205_181946`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 9V45 96-Core Processor`
- Vendor: `AuthenticAMD`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1020-azure-x86_64-with-glibc2.39`
- L3 domains (shared CPUs): `0-3`
- Container: `devcontainer`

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
  - linked BLAS/LAPACK libs: `/workspaces/tenferro-benchmark/.venv/lib/python3.12/site-packages/torch/lib/libgomp.so.1`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `none_detected`


- CSV: `data/results/amd-cpu/cpu/einsum/20261205_181946/cpu_ops_t4_20261205_181946.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 9.457 ± 0.171 | 7.590 ± 0.145 | 4.165 ± 6.632 | 6.317 ± 0.091 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 27.964 ± 5.030 | 23.983 ± 0.208 | 26.266 ± 0.503 | 28.173 ± 3.499 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 4.975 ± 0.100 | 7.496 ± 0.021 | 3.342 ± 0.049 | 6.425 ± 0.176 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 15.266 ± 0.222 | 23.955 ± 0.272 | 18.063 ± 0.567 | 28.788 ± 3.145 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 2.892 ± 0.041 | 1.687 ± 0.012 | 5.152 ± 0.245 | 3.698 ± 1.159 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 16.294 ± 0.724 | 9.013 ± 0.402 | 32.174 ± 0.486 | 15.469 ± 3.879 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 2.480 ± 0.075 | 1.773 ± 0.053 | 2.321 ± 0.056 | 2.846 ± 1.387 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 14.952 ± 0.138 | 10.020 ± 0.774 | 15.662 ± 0.140 | 15.942 ± 3.927 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 3.913 ± 0.016 | 2.569 ± 0.012 | 2.942 ± 0.032 | 5.989 ± 1.478 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 22.584 ± 0.241 | 13.903 ± 0.141 | 23.112 ± 0.512 | 27.970 ± 6.014 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 2.902 ± 0.006 | 2.519 ± 0.020 | 3.068 ± 0.030 | 5.498 ± 2.980 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 17.863 ± 0.368 | 13.718 ± 0.122 | 21.048 ± 0.889 | 27.552 ± 4.051 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.575 ± 0.005 | 0.508 ± 0.003 | 1.526 ± 1.962 | 0.457 ± 0.113 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.051 ± 0.062 | 1.918 ± 0.007 | 1.757 ± 0.030 | 1.753 ± 1.283 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.338 ± 0.004 | 0.500 ± 0.007 | 0.604 ± 0.020 | 0.565 ± 0.137 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.092 ± 0.039 | 1.940 ± 0.021 | 2.824 ± 0.018 | 1.883 ± 0.017 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 14.623 ± 0.182 | 10.934 ± 0.005 | 10.153 ± 0.215 | 9.941 ± 0.346 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 53.677 ± 1.493 | 42.002 ± 1.160 | 61.592 ± 1.155 | 64.980 ± 1.009 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 7.591 ± 0.018 | 11.284 ± 0.075 | 8.943 ± 0.069 | 9.951 ± 0.203 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 27.755 ± 0.200 | 41.940 ± 0.710 | 53.775 ± 0.994 | 63.387 ± 4.228 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.069 ± 0.001 | 0.020 ± 0.001 | 0.060 ± 0.003 | 0.007 ± 0.002 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.073 ± 0.000 | 0.022 ± 0.000 | 0.058 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.079 ± 0.001 | 0.028 ± 0.000 | 0.061 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.035 ± 0.001 | 0.019 ± 0.000 | 0.049 ± 0.001 | 0.006 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.036 ± 0.000 | 0.021 ± 0.000 | 0.048 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.039 ± 0.000 | 0.026 ± 0.000 | 0.050 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.185 ± 0.001 | 0.025 ± 0.000 | 0.152 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.183 ± 0.001 | 0.026 ± 0.000 | 0.144 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.185 ± 0.003 | 0.027 ± 0.000 | 0.146 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.092 ± 0.001 | 0.022 ± 0.000 | 0.113 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.090 ± 0.002 | 0.023 ± 0.000 | 0.109 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.093 ± 0.002 | 0.024 ± 0.000 | 0.111 ± 0.001 | 0.012 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.201 ± 0.006 | 0.033 ± 0.000 | 0.104 ± 0.003 | 0.006 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.196 ± 0.001 | 0.033 ± 0.000 | 0.098 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.201 ± 0.002 | 0.034 ± 0.000 | 0.099 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.083 ± 0.000 | 0.032 ± 0.000 | 0.105 ± 0.003 | 0.006 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.083 ± 0.000 | 0.033 ± 0.000 | 0.101 ± 0.035 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.087 ± 0.000 | 0.034 ± 0.001 | 0.101 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.057 ± 0.009 | 0.020 ± 0.000 | 0.155 ± 0.005 | 0.007 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.056 ± 0.000 | 0.020 ± 0.000 | 0.148 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.057 ± 0.000 | 0.020 ± 0.000 | 0.147 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.036 ± 0.001 | 0.019 ± 0.000 | 0.067 ± 0.001 | 0.009 ± 0.002 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.035 ± 0.001 | 0.020 ± 0.000 | 0.063 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.036 ± 0.001 | 0.020 ± 0.000 | 0.065 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.055 ± 0.000 | 0.013 ± 0.000 | 0.095 ± 0.010 | 0.006 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.058 ± 0.001 | 0.016 ± 0.000 | 0.089 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.069 ± 0.001 | 0.023 ± 0.000 | 0.099 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.031 ± 0.000 | 0.012 ± 0.000 | 0.053 ± 0.001 | 0.006 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.033 ± 0.000 | 0.015 ± 0.000 | 0.054 ± 0.000 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.038 ± 0.000 | 0.022 ± 0.000 | 0.061 ± 0.001 | 0.015 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
