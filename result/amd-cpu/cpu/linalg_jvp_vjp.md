# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `b209ae155cfd415b2b0c69c17f67ece24b51fc35`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261227_175235/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261227_175235/run.yaml`
- Timestamp: `2026-12-27T17:52:35.196798+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261227_175235`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261227_175235/cpu_ops_t1_20261227_175235.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 13.018 ± 0.213 | 9.665 ± 0.104 | 10.237 ± 0.085 | 8.949 ± 0.074 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 73.270 ± 0.465 | 53.066 ± 1.694 | 66.057 ± 0.399 | 57.020 ± 0.473 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 7.675 ± 0.210 | 9.473 ± 0.030 | 8.409 ± 0.082 | 8.972 ± 0.036 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 47.434 ± 0.309 | 54.256 ± 0.291 | 51.805 ± 0.611 | 56.224 ± 0.233 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.009 ± 0.049 | 4.860 ± 0.074 | 12.335 ± 0.377 | 4.465 ± 0.066 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 69.435 ± 0.722 | 34.903 ± 0.246 | 79.590 ± 0.426 | 31.425 ± 0.324 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.552 ± 0.200 | 5.053 ± 0.043 | 5.335 ± 0.023 | 4.522 ± 0.109 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 66.854 ± 1.070 | 39.640 ± 1.387 | 42.672 ± 0.381 | 32.927 ± 1.484 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 13.472 ± 0.235 | 8.202 ± 0.135 | 7.336 ± 0.070 | 7.134 ± 0.068 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 105.200 ± 1.209 | 58.108 ± 0.772 | 51.970 ± 1.247 | 45.302 ± 0.954 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 10.875 ± 0.106 | 8.350 ± 0.457 | 7.299 ± 0.059 | 7.257 ± 0.144 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 91.678 ± 1.976 | 57.715 ± 0.624 | 52.255 ± 0.912 | 51.243 ± 2.729 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.309 ± 0.009 | 1.034 ± 0.255 | 1.240 ± 0.027 | 0.680 ± 0.011 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.310 ± 0.082 | 6.282 ± 0.087 | 5.479 ± 0.065 | 4.176 ± 0.065 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.608 ± 0.006 | 1.042 ± 0.023 | 1.712 ± 0.026 | 0.680 ± 0.011 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.209 ± 0.015 | 6.088 ± 0.019 | 9.358 ± 0.071 | 4.079 ± 0.010 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 26.470 ± 0.302 | 19.366 ± 0.525 | 21.267 ± 0.396 | 15.500 ± 0.236 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 172.081 ± 0.965 | 125.435 ± 0.484 | 133.787 ± 1.079 | 106.925 ± 0.609 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 14.209 ± 0.280 | 19.607 ± 0.374 | 16.140 ± 0.158 | 15.558 ± 0.104 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 90.694 ± 0.441 | 122.967 ± 1.383 | 106.471 ± 0.599 | 112.615 ± 0.542 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.069 ± 0.001 | 0.028 ± 0.000 | 0.200 ± 0.007 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.077 ± 0.001 | 0.033 ± 0.000 | 0.202 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.089 ± 0.001 | 0.042 ± 0.000 | 0.213 ± 0.003 | 0.013 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.060 ± 0.001 | 0.027 ± 0.001 | 0.193 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.066 ± 0.001 | 0.032 ± 0.001 | 0.199 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.075 ± 0.001 | 0.040 ± 0.000 | 0.205 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.127 ± 0.000 | 0.027 ± 0.000 | 0.280 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.129 ± 0.002 | 0.046 ± 0.007 | 0.278 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.139 ± 0.002 | 0.032 ± 0.002 | 0.282 ± 0.002 | 0.015 ± 0.006 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.110 ± 0.001 | 0.026 ± 0.000 | 0.259 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.113 ± 0.004 | 0.027 ± 0.000 | 0.260 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.123 ± 0.003 | 0.031 ± 0.000 | 0.262 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.130 ± 0.001 | 0.044 ± 0.000 | 0.219 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.135 ± 0.002 | 0.047 ± 0.013 | 0.218 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.146 ± 0.002 | 0.053 ± 0.001 | 0.223 ± 0.001 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.121 ± 0.000 | 0.049 ± 0.000 | 0.248 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.125 ± 0.001 | 0.052 ± 0.003 | 0.249 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.134 ± 0.002 | 0.058 ± 0.001 | 0.252 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.062 ± 0.001 | 0.019 ± 0.000 | 0.413 ± 0.010 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.062 ± 0.001 | 0.019 ± 0.000 | 0.417 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.066 ± 0.000 | 0.021 ± 0.000 | 0.416 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.058 ± 0.001 | 0.021 ± 0.000 | 0.243 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.061 ± 0.003 | 0.021 ± 0.000 | 0.248 ± 0.007 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.061 ± 0.001 | 0.023 ± 0.000 | 0.248 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.058 ± 0.001 | 0.018 ± 0.000 | 0.266 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.064 ± 0.004 | 0.022 ± 0.000 | 0.274 ± 0.002 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.081 ± 0.000 | 0.034 ± 0.001 | 0.285 ± 0.002 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.049 ± 0.000 | 0.018 ± 0.000 | 0.214 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.053 ± 0.000 | 0.022 ± 0.000 | 0.218 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.063 ± 0.000 | 0.033 ± 0.000 | 0.231 ± 0.005 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261227_183414/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261227_183414/run.yaml`
- Timestamp: `2026-12-27T18:34:14.869683+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261227_183414`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261227_183414/cpu_ops_t4_20261227_183414.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 16.009 ± 0.209 | 12.351 ± 0.242 | 7.284 ± 0.174 | 11.302 ± 0.239 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 70.371 ± 0.810 | 53.888 ± 1.919 | 43.076 ± 1.136 | 55.340 ± 6.624 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 9.565 ± 0.075 | 12.370 ± 0.126 | 6.102 ± 0.214 | 11.212 ± 0.677 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 41.375 ± 1.262 | 54.991 ± 1.709 | 30.776 ± 6.766 | 56.989 ± 6.540 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 6.415 ± 0.047 | 3.781 ± 0.053 | 8.712 ± 0.559 | 5.300 ± 1.774 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 41.162 ± 0.164 | 21.297 ± 0.410 | 48.366 ± 0.979 | 34.990 ± 2.741 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.616 ± 0.121 | 3.925 ± 0.074 | 3.671 ± 0.085 | 4.279 ± 0.969 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 38.147 ± 0.189 | 23.772 ± 1.620 | 24.885 ± 0.443 | 29.444 ± 6.534 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 12.471 ± 0.180 | 9.385 ± 0.244 | 4.960 ± 0.036 | 10.646 ± 1.473 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 60.840 ± 0.931 | 34.645 ± 2.884 | 33.453 ± 0.329 | 52.453 ± 9.045 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.863 ± 0.064 | 9.250 ± 0.063 | 5.472 ± 0.126 | 10.033 ± 1.357 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 49.946 ± 0.965 | 35.606 ± 3.627 | 32.633 ± 0.308 | 49.800 ± 18.392 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.077 ± 0.013 | 0.966 ± 0.015 | 1.094 ± 0.069 | 0.886 ± 0.031 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 4.411 ± 0.046 | 4.288 ± 0.078 | 2.975 ± 0.089 | 3.961 ± 0.283 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.628 ± 0.105 | 1.008 ± 0.004 | 1.317 ± 0.022 | 0.965 ± 0.045 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.284 ± 0.057 | 4.272 ± 0.061 | 4.739 ± 0.078 | 3.726 ± 0.107 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 28.599 ± 0.815 | 21.711 ± 0.241 | 16.502 ± 0.460 | 16.808 ± 1.159 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 168.560 ± 7.271 | 120.598 ± 0.708 | 94.591 ± 11.551 | 101.034 ± 7.985 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 15.827 ± 0.063 | 21.780 ± 0.162 | 14.647 ± 0.103 | 17.994 ± 0.625 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 95.918 ± 1.394 | 120.502 ± 1.094 | 83.355 ± 2.040 | 104.782 ± 5.670 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.077 ± 0.001 | 0.034 ± 0.000 | 0.196 ± 0.007 | 0.011 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.086 ± 0.001 | 0.039 ± 0.001 | 0.202 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.098 ± 0.004 | 0.049 ± 0.000 | 0.207 ± 0.002 | 0.018 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.068 ± 0.001 | 0.032 ± 0.000 | 0.193 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.073 ± 0.001 | 0.037 ± 0.000 | 0.197 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.082 ± 0.001 | 0.046 ± 0.001 | 0.202 ± 0.004 | 0.019 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.146 ± 0.001 | 0.034 ± 0.000 | 0.385 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.151 ± 0.001 | 0.036 ± 0.000 | 0.376 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.158 ± 0.002 | 0.038 ± 0.001 | 0.379 ± 0.005 | 0.022 ± 0.003 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.128 ± 0.001 | 0.033 ± 0.000 | 0.335 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.130 ± 0.000 | 0.035 ± 0.000 | 0.331 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.137 ± 0.004 | 0.038 ± 0.000 | 0.334 ± 0.010 | 0.022 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.149 ± 0.000 | 0.053 ± 0.001 | 0.289 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.154 ± 0.001 | 0.056 ± 0.000 | 0.287 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.164 ± 0.003 | 0.063 ± 0.000 | 0.290 ± 0.004 | 0.021 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.138 ± 0.001 | 0.058 ± 0.001 | 0.318 ± 0.012 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.141 ± 0.002 | 0.062 ± 0.001 | 0.318 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.149 ± 0.002 | 0.068 ± 0.001 | 0.320 ± 0.006 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.069 ± 0.001 | 0.023 ± 0.000 | 0.411 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.070 ± 0.002 | 0.023 ± 0.000 | 0.411 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.073 ± 0.001 | 0.025 ± 0.000 | 0.413 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.066 ± 0.000 | 0.026 ± 0.002 | 0.244 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.067 ± 0.001 | 0.026 ± 0.000 | 0.243 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.069 ± 0.000 | 0.029 ± 0.000 | 0.245 ± 0.003 | 0.016 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.067 ± 0.001 | 0.023 ± 0.000 | 0.261 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.073 ± 0.000 | 0.027 ± 0.000 | 0.271 ± 0.005 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.091 ± 0.000 | 0.039 ± 0.001 | 0.285 ± 0.002 | 0.032 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.057 ± 0.001 | 0.023 ± 0.001 | 0.212 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.060 ± 0.000 | 0.028 ± 0.009 | 0.220 ± 0.005 | 0.018 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.070 ± 0.000 | 0.039 ± 0.001 | 0.230 ± 0.006 | 0.032 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
