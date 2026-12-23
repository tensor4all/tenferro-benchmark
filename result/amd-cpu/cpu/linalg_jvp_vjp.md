# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `9fa5e94365a4586c77fe8f49c567832a84e57972`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261223_175158/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261223_175158/run.yaml`
- Timestamp: `2026-12-23T17:51:58.470987+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261223_175158`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261223_175158/cpu_ops_t1_20261223_175158.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 8.548 ± 0.094 | 6.196 ± 0.063 | 4.858 ± 0.056 | 6.197 ± 0.088 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 42.988 ± 0.831 | 31.255 ± 0.129 | 29.233 ± 0.318 | 38.872 ± 0.454 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.789 ± 0.023 | 6.128 ± 0.047 | 4.036 ± 0.031 | 6.201 ± 0.145 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 28.697 ± 0.270 | 31.021 ± 0.095 | 22.608 ± 0.410 | 39.109 ± 0.217 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.215 ± 0.041 | 2.906 ± 0.016 | 4.147 ± 0.036 | 4.212 ± 0.077 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 40.138 ± 0.468 | 18.862 ± 0.133 | 35.099 ± 0.943 | 28.313 ± 0.541 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.791 ± 0.039 | 2.978 ± 0.017 | 2.807 ± 0.035 | 4.279 ± 0.067 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 37.806 ± 0.174 | 22.813 ± 0.273 | 18.871 ± 0.308 | 30.528 ± 0.184 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.381 ± 0.038 | 4.599 ± 0.027 | 3.421 ± 0.093 | 5.465 ± 0.120 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 65.571 ± 0.790 | 33.983 ± 0.855 | 24.208 ± 0.489 | 34.785 ± 1.097 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.867 ± 0.019 | 4.502 ± 0.039 | 3.372 ± 0.220 | 5.320 ± 0.104 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 56.576 ± 0.307 | 33.327 ± 0.133 | 22.899 ± 0.385 | 39.914 ± 0.814 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.754 ± 0.021 | 0.619 ± 0.013 | 0.736 ± 0.022 | 0.568 ± 0.016 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.878 ± 0.042 | 3.617 ± 0.055 | 2.893 ± 0.073 | 3.138 ± 0.048 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.415 ± 0.010 | 0.625 ± 0.005 | 0.915 ± 0.026 | 0.560 ± 0.020 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.971 ± 0.023 | 3.543 ± 0.051 | 4.467 ± 0.036 | 2.955 ± 0.041 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 16.962 ± 0.062 | 13.133 ± 0.073 | 8.899 ± 0.062 | 10.058 ± 0.127 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 123.664 ± 1.572 | 90.257 ± 1.085 | 61.581 ± 1.774 | 70.606 ± 0.690 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 8.817 ± 0.069 | 13.050 ± 0.018 | 7.193 ± 0.108 | 10.107 ± 0.186 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 62.018 ± 0.608 | 85.526 ± 0.373 | 42.364 ± 0.391 | 75.787 ± 4.118 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.085 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.027 ± 0.000 | 0.016 ± 0.000 | 0.087 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.035 ± 0.000 | 0.021 ± 0.000 | 0.090 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.078 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.080 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.026 ± 0.000 | 0.019 ± 0.000 | 0.082 ± 0.001 | 0.016 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.057 ± 0.000 | 0.017 ± 0.000 | 0.132 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.058 ± 0.000 | 0.017 ± 0.000 | 0.130 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.063 ± 0.000 | 0.019 ± 0.000 | 0.132 ± 0.002 | 0.018 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.048 ± 0.000 | 0.016 ± 0.000 | 0.110 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.049 ± 0.000 | 0.016 ± 0.000 | 0.110 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.053 ± 0.001 | 0.018 ± 0.000 | 0.112 ± 0.001 | 0.017 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.054 ± 0.001 | 0.022 ± 0.000 | 0.099 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.056 ± 0.000 | 0.022 ± 0.000 | 0.097 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.062 ± 0.000 | 0.025 ± 0.000 | 0.099 ± 0.001 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.049 ± 0.000 | 0.022 ± 0.000 | 0.104 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.051 ± 0.000 | 0.023 ± 0.000 | 0.105 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.056 ± 0.001 | 0.026 ± 0.004 | 0.105 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.025 ± 0.000 | 0.011 ± 0.000 | 0.207 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.011 ± 0.000 | 0.206 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.027 ± 0.000 | 0.012 ± 0.000 | 0.207 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.022 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.022 ± 0.000 | 0.011 ± 0.000 | 0.100 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.023 ± 0.000 | 0.012 ± 0.000 | 0.101 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.022 ± 0.000 | 0.010 ± 0.000 | 0.120 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.026 ± 0.000 | 0.013 ± 0.000 | 0.125 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.038 ± 0.000 | 0.021 ± 0.000 | 0.134 ± 0.001 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.019 ± 0.000 | 0.009 ± 0.000 | 0.085 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.021 ± 0.000 | 0.012 ± 0.000 | 0.088 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.027 ± 0.000 | 0.021 ± 0.001 | 0.095 ± 0.001 | 0.015 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261223_182139/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261223_182139/run.yaml`
- Timestamp: `2026-12-23T18:21:39.199905+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261223_182139`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `Intel(R) Xeon(R) 6975P-C`
- Vendor: `GenuineIntel`
- Logical CPUs: `4`
- Sockets: `1`
- Cores per socket: `2`
- Threads per core: `2`
- NUMA nodes: `1`
- Transparent huge pages: `madvise (always [madvise] never)`
- Transparent huge page defrag: `madvise (always defer defer+madvise [madvise] never)`
- Python platform: `Linux-7.0.0-1021-aws-x86_64-with-glibc2.39`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261223_182139/cpu_ops_t4_20261223_182139.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 9.391 ± 0.071 | 7.030 ± 0.199 | 6.094 ± 7.962 | 7.362 ± 0.931 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 25.864 ± 0.198 | 22.420 ± 0.036 | 20.176 ± 0.521 | 36.362 ± 7.462 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 5.227 ± 0.050 | 6.758 ± 0.121 | 3.473 ± 0.067 | 7.987 ± 2.001 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 16.164 ± 0.099 | 22.562 ± 0.092 | 14.586 ± 0.451 | 37.953 ± 2.004 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.259 ± 0.022 | 2.620 ± 0.033 | 2.826 ± 0.034 | 4.570 ± 0.741 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 24.688 ± 0.427 | 13.248 ± 0.076 | 20.250 ± 0.289 | 26.717 ± 2.204 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.597 ± 0.075 | 2.654 ± 0.037 | 2.052 ± 0.035 | 4.504 ± 0.948 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 21.811 ± 0.845 | 14.687 ± 0.048 | 11.208 ± 0.145 | 26.982 ± 4.949 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 5.576 ± 0.075 | 3.731 ± 0.016 | 2.467 ± 0.046 | 7.221 ± 1.003 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 35.743 ± 0.392 | 20.824 ± 0.085 | 13.671 ± 0.188 | 38.330 ± 5.107 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 4.283 ± 0.051 | 3.706 ± 0.020 | 2.474 ± 0.052 | 7.774 ± 2.236 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 29.677 ± 0.330 | 20.935 ± 0.255 | 12.787 ± 0.126 | 42.651 ± 5.012 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.934 ± 0.001 | 0.798 ± 0.020 | 1.440 ± 0.357 | 0.715 ± 0.153 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.551 ± 0.024 | 3.313 ± 0.014 | 2.040 ± 0.047 | 3.073 ± 0.981 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.518 ± 0.004 | 0.814 ± 0.009 | 0.776 ± 2.073 | 0.716 ± 0.020 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.818 ± 0.019 | 3.306 ± 0.034 | 2.920 ± 0.045 | 2.693 ± 0.045 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 17.418 ± 0.028 | 13.264 ± 0.097 | 7.858 ± 0.037 | 12.157 ± 0.751 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 84.440 ± 2.140 | 64.418 ± 0.589 | 44.448 ± 1.234 | 72.036 ± 5.897 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.243 ± 0.079 | 13.247 ± 0.033 | 6.927 ± 0.143 | 12.296 ± 0.637 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 42.351 ± 0.355 | 63.396 ± 0.844 | 33.280 ± 0.283 | 76.696 ± 1.667 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.026 ± 0.000 | 0.015 ± 0.000 | 0.086 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.088 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.037 ± 0.000 | 0.022 ± 0.000 | 0.091 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.021 ± 0.000 | 0.013 ± 0.000 | 0.078 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.023 ± 0.000 | 0.015 ± 0.000 | 0.080 ± 0.001 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.027 ± 0.001 | 0.020 ± 0.000 | 0.082 ± 0.000 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.061 ± 0.000 | 0.019 ± 0.000 | 0.169 ± 0.005 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.064 ± 0.000 | 0.019 ± 0.000 | 0.169 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.068 ± 0.000 | 0.021 ± 0.000 | 0.169 ± 0.003 | 0.016 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.053 ± 0.000 | 0.018 ± 0.000 | 0.132 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.054 ± 0.001 | 0.018 ± 0.000 | 0.135 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.058 ± 0.001 | 0.020 ± 0.000 | 0.135 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.058 ± 0.000 | 0.024 ± 0.000 | 0.121 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.060 ± 0.000 | 0.024 ± 0.000 | 0.118 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.067 ± 0.001 | 0.027 ± 0.000 | 0.121 ± 0.002 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.053 ± 0.000 | 0.024 ± 0.000 | 0.124 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.055 ± 0.001 | 0.025 ± 0.000 | 0.123 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.061 ± 0.001 | 0.027 ± 0.000 | 0.124 ± 0.000 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.026 ± 0.000 | 0.012 ± 0.000 | 0.207 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.026 ± 0.000 | 0.012 ± 0.000 | 0.207 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.028 ± 0.000 | 0.013 ± 0.000 | 0.208 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.099 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.023 ± 0.000 | 0.013 ± 0.000 | 0.098 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.024 ± 0.000 | 0.014 ± 0.000 | 0.100 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.024 ± 0.000 | 0.011 ± 0.000 | 0.121 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.028 ± 0.000 | 0.014 ± 0.000 | 0.126 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.039 ± 0.000 | 0.022 ± 0.000 | 0.134 ± 0.002 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.020 ± 0.000 | 0.011 ± 0.000 | 0.085 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.022 ± 0.000 | 0.014 ± 0.000 | 0.087 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.028 ± 0.000 | 0.022 ± 0.000 | 0.094 ± 0.001 | 0.016 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
