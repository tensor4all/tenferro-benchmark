# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`
- Benchmark commit: `eccd6659e476f186ac9c6166915b1efcbb1900d5`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261217_175245/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261217_175245/run.yaml`
- Timestamp: `2026-12-17T17:52:45.124312+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261217_175245`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261217_175245/cpu_ops_t1_20261217_175245.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 10.620 ± 0.220 | 7.625 ± 0.360 | 5.903 ± 0.079 | 7.172 ± 0.103 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 55.149 ± 3.612 | 38.690 ± 0.236 | 35.353 ± 2.798 | 44.606 ± 1.859 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.947 ± 0.042 | 7.797 ± 0.081 | 4.894 ± 0.041 | 7.107 ± 0.082 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 37.057 ± 5.264 | 37.891 ± 0.167 | 26.835 ± 0.198 | 44.279 ± 1.049 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 6.299 ± 0.019 | 3.501 ± 0.017 | 5.089 ± 0.080 | 5.245 ± 0.120 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 50.293 ± 3.506 | 23.746 ± 0.177 | 41.764 ± 1.627 | 33.727 ± 1.009 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 5.801 ± 0.043 | 3.628 ± 0.026 | 2.953 ± 0.019 | 4.917 ± 0.057 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 44.822 ± 0.483 | 27.521 ± 0.440 | 22.280 ± 0.259 | 35.789 ± 2.372 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 8.990 ± 0.076 | 5.645 ± 0.031 | 4.122 ± 0.062 | 6.412 ± 0.439 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 74.799 ± 2.611 | 41.668 ± 1.137 | 27.765 ± 0.496 | 39.487 ± 0.655 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 7.070 ± 0.057 | 5.546 ± 0.025 | 4.033 ± 0.080 | 6.302 ± 0.185 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 60.918 ± 0.373 | 39.309 ± 0.381 | 27.083 ± 0.766 | 46.372 ± 1.305 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.892 ± 0.006 | 0.787 ± 0.008 | 0.867 ± 0.034 | 0.653 ± 0.004 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.653 ± 0.058 | 4.407 ± 0.124 | 3.342 ± 0.065 | 3.763 ± 0.036 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.498 ± 0.010 | 0.792 ± 0.012 | 1.343 ± 0.019 | 0.677 ± 0.032 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.402 ± 0.029 | 4.339 ± 0.078 | 5.289 ± 0.090 | 3.686 ± 0.093 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 20.405 ± 0.084 | 16.076 ± 0.764 | 10.808 ± 0.114 | 11.807 ± 0.218 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 140.684 ± 2.686 | 105.477 ± 7.293 | 74.650 ± 4.151 | 81.604 ± 4.385 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 10.618 ± 0.023 | 15.954 ± 0.199 | 8.848 ± 0.206 | 12.117 ± 0.143 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 73.201 ± 0.940 | 101.517 ± 1.965 | 51.492 ± 0.994 | 88.304 ± 0.954 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.031 ± 0.001 | 0.016 ± 0.000 | 0.097 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.033 ± 0.000 | 0.018 ± 0.000 | 0.097 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.042 ± 0.002 | 0.024 ± 0.001 | 0.102 ± 0.002 | 0.021 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.026 ± 0.001 | 0.014 ± 0.000 | 0.088 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.026 ± 0.001 | 0.017 ± 0.000 | 0.091 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.031 ± 0.000 | 0.023 ± 0.001 | 0.094 ± 0.001 | 0.024 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.071 ± 0.002 | 0.019 ± 0.000 | 0.146 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.069 ± 0.000 | 0.020 ± 0.000 | 0.146 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.075 ± 0.001 | 0.022 ± 0.000 | 0.145 ± 0.001 | 0.025 ± 0.007 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.067 ± 0.005 | 0.018 ± 0.000 | 0.123 ± 0.001 | 0.009 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.058 ± 0.001 | 0.019 ± 0.000 | 0.125 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.063 ± 0.001 | 0.022 ± 0.001 | 0.125 ± 0.001 | 0.024 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.068 ± 0.001 | 0.025 ± 0.000 | 0.108 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.066 ± 0.000 | 0.026 ± 0.000 | 0.108 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.075 ± 0.010 | 0.030 ± 0.002 | 0.110 ± 0.001 | 0.023 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.062 ± 0.001 | 0.026 ± 0.000 | 0.118 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.061 ± 0.001 | 0.027 ± 0.000 | 0.118 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.069 ± 0.001 | 0.029 ± 0.000 | 0.118 ± 0.002 | 0.021 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.030 ± 0.001 | 0.013 ± 0.000 | 0.233 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.030 ± 0.000 | 0.013 ± 0.000 | 0.239 ± 0.009 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.032 ± 0.000 | 0.014 ± 0.000 | 0.232 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.027 ± 0.001 | 0.013 ± 0.000 | 0.113 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.026 ± 0.000 | 0.013 ± 0.000 | 0.112 ± 0.000 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.027 ± 0.001 | 0.014 ± 0.001 | 0.113 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.028 ± 0.001 | 0.011 ± 0.000 | 0.137 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.032 ± 0.000 | 0.015 ± 0.000 | 0.141 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.046 ± 0.000 | 0.025 ± 0.000 | 0.150 ± 0.002 | 0.023 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.023 ± 0.000 | 0.011 ± 0.000 | 0.099 ± 0.012 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.025 ± 0.001 | 0.014 ± 0.000 | 0.099 ± 0.000 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.033 ± 0.005 | 0.024 ± 0.001 | 0.107 ± 0.001 | 0.025 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261217_182628/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261217_182628/run.yaml`
- Timestamp: `2026-12-17T18:26:28.739531+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261217_182628`.

- tenferro-rs commit: `6ce8cc43bf5d78624d900c767fea7bc15be56bca`

### CPU Information

- Model: `Intel(R) Xeon(R) 6973P-C`
- Vendor: `GenuineIntel`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261217_182628/cpu_ops_t4_20261217_182628.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.387 ± 0.226 | 8.583 ± 0.345 | 4.596 ± 0.074 | 7.994 ± 1.293 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 29.798 ± 0.379 | 25.646 ± 0.213 | 23.820 ± 0.629 | 39.819 ± 6.548 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.153 ± 0.100 | 8.613 ± 0.255 | 3.939 ± 0.058 | 8.397 ± 0.767 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 18.322 ± 0.108 | 25.770 ± 0.370 | 17.213 ± 0.616 | 42.952 ± 3.869 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.517 ± 0.018 | 2.874 ± 0.034 | 3.583 ± 0.030 | 5.444 ± 0.984 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 27.520 ± 0.225 | 15.430 ± 0.117 | 25.035 ± 0.636 | 27.164 ± 7.051 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.978 ± 0.102 | 2.944 ± 0.023 | 2.601 ± 0.137 | 5.277 ± 0.686 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 24.754 ± 0.320 | 16.387 ± 0.315 | 13.455 ± 1.026 | 31.842 ± 5.605 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.139 ± 0.026 | 4.182 ± 0.027 | 3.079 ± 0.023 | 8.628 ± 0.553 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 39.914 ± 0.364 | 25.781 ± 1.487 | 15.698 ± 0.293 | 42.943 ± 9.671 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 4.701 ± 0.016 | 4.200 ± 0.046 | 3.013 ± 0.062 | 8.323 ± 2.183 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 32.990 ± 0.114 | 23.913 ± 0.259 | 15.240 ± 0.274 | 50.686 ± 4.790 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.980 ± 0.013 | 0.823 ± 0.007 | 0.814 ± 0.016 | 0.826 ± 0.065 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.700 ± 0.027 | 3.558 ± 0.124 | 2.209 ± 1.217 | 3.660 ± 0.207 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.529 ± 0.006 | 0.862 ± 0.013 | 0.994 ± 0.045 | 0.871 ± 0.071 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.923 ± 0.013 | 3.526 ± 0.030 | 3.324 ± 0.090 | 3.262 ± 0.259 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 20.628 ± 0.242 | 15.771 ± 0.044 | 9.570 ± 0.433 | 13.802 ± 0.925 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 87.821 ± 0.373 | 69.777 ± 1.102 | 51.144 ± 3.076 | 81.297 ± 7.044 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 10.805 ± 0.247 | 15.666 ± 0.149 | 7.919 ± 0.163 | 14.873 ± 2.075 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 44.275 ± 0.320 | 67.583 ± 1.792 | 38.779 ± 4.977 | 84.465 ± 5.888 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.033 ± 0.001 | 0.020 ± 0.001 | 0.101 ± 0.041 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.037 ± 0.001 | 0.022 ± 0.001 | 0.097 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.046 ± 0.000 | 0.029 ± 0.000 | 0.103 ± 0.005 | 0.019 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.028 ± 0.000 | 0.018 ± 0.000 | 0.087 ± 0.000 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.030 ± 0.000 | 0.020 ± 0.001 | 0.092 ± 0.008 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.035 ± 0.001 | 0.026 ± 0.001 | 0.093 ± 0.001 | 0.022 ± 0.003 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.079 ± 0.000 | 0.024 ± 0.000 | 0.188 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.080 ± 0.002 | 0.025 ± 0.000 | 0.190 ± 0.014 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.088 ± 0.003 | 0.027 ± 0.001 | 0.190 ± 0.004 | 0.018 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.066 ± 0.001 | 0.023 ± 0.000 | 0.151 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.067 ± 0.001 | 0.023 ± 0.000 | 0.154 ± 0.001 | 0.011 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.073 ± 0.001 | 0.026 ± 0.001 | 0.153 ± 0.002 | 0.018 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.076 ± 0.001 | 0.032 ± 0.001 | 0.139 ± 0.013 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.078 ± 0.001 | 0.033 ± 0.000 | 0.154 ± 0.009 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.087 ± 0.000 | 0.036 ± 0.000 | 0.147 ± 0.013 | 0.019 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.070 ± 0.000 | 0.032 ± 0.001 | 0.145 ± 0.020 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.071 ± 0.001 | 0.033 ± 0.000 | 0.141 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.079 ± 0.001 | 0.036 ± 0.001 | 0.142 ± 0.001 | 0.018 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.032 ± 0.000 | 0.016 ± 0.000 | 0.236 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.032 ± 0.000 | 0.016 ± 0.000 | 0.234 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.034 ± 0.000 | 0.017 ± 0.000 | 0.235 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.027 ± 0.001 | 0.016 ± 0.000 | 0.113 ± 0.002 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.028 ± 0.001 | 0.016 ± 0.000 | 0.114 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.029 ± 0.001 | 0.017 ± 0.000 | 0.114 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.030 ± 0.000 | 0.014 ± 0.000 | 0.133 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.034 ± 0.000 | 0.018 ± 0.000 | 0.141 ± 0.002 | 0.013 ± 0.003 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.047 ± 0.002 | 0.027 ± 0.000 | 0.150 ± 0.002 | 0.021 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.024 ± 0.001 | 0.013 ± 0.000 | 0.110 ± 0.020 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.026 ± 0.000 | 0.017 ± 0.000 | 0.099 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.034 ± 0.001 | 0.026 ± 0.000 | 0.105 ± 0.001 | 0.022 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
