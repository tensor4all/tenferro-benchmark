# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `bc8500c70360df9e8882f936eb3dd474c4ad315f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261210_175321/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261210_175321/run.yaml`
- Timestamp: `2026-12-10T17:53:21.664502+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261210_175321`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261210_175321/cpu_ops_t1_20261210_175321.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 16.751 ± 0.094 | 12.360 ± 0.212 | 10.259 ± 0.101 | 8.945 ± 0.075 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 90.182 ± 0.724 | 66.172 ± 0.464 | 66.445 ± 0.403 | 58.055 ± 0.487 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.500 ± 0.120 | 12.338 ± 0.083 | 8.440 ± 0.123 | 8.956 ± 0.174 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 55.552 ± 0.599 | 65.397 ± 0.130 | 52.615 ± 0.416 | 57.677 ± 0.801 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.573 ± 0.144 | 4.833 ± 0.023 | 12.745 ± 0.102 | 4.407 ± 0.133 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 73.134 ± 0.425 | 34.700 ± 0.125 | 81.003 ± 0.520 | 30.972 ± 0.062 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.903 ± 0.260 | 5.170 ± 0.128 | 5.484 ± 0.130 | 4.335 ± 0.095 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 70.575 ± 0.402 | 39.379 ± 1.046 | 43.172 ± 0.813 | 32.007 ± 0.203 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 14.286 ± 0.091 | 8.377 ± 0.010 | 7.461 ± 0.133 | 7.082 ± 0.037 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 108.561 ± 1.069 | 58.799 ± 0.719 | 51.752 ± 0.119 | 45.794 ± 0.635 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.380 ± 0.197 | 8.243 ± 0.055 | 7.431 ± 0.063 | 7.188 ± 0.028 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 92.958 ± 1.802 | 58.307 ± 0.446 | 51.765 ± 0.468 | 51.175 ± 0.434 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.312 ± 0.030 | 1.115 ± 0.013 | 1.249 ± 0.022 | 0.678 ± 0.011 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 7.288 ± 0.076 | 6.491 ± 0.082 | 5.589 ± 0.139 | 4.116 ± 0.034 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.744 ± 0.013 | 1.118 ± 0.008 | 1.722 ± 0.025 | 0.663 ± 0.005 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.593 ± 0.074 | 6.475 ± 0.082 | 9.524 ± 0.143 | 4.115 ± 0.026 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 28.359 ± 0.288 | 21.122 ± 0.161 | 19.339 ± 0.198 | 15.370 ± 0.144 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 182.054 ± 0.811 | 137.413 ± 1.451 | 134.330 ± 0.945 | 110.032 ± 0.991 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 14.687 ± 0.118 | 20.703 ± 0.100 | 16.387 ± 0.211 | 15.547 ± 0.189 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 95.354 ± 0.250 | 132.046 ± 1.537 | 106.918 ± 0.141 | 117.114 ± 0.714 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.159 ± 0.003 | 0.032 ± 0.000 | 0.196 ± 0.010 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.171 ± 0.001 | 0.037 ± 0.000 | 0.202 ± 0.008 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.182 ± 0.001 | 0.048 ± 0.001 | 0.209 ± 0.005 | 0.020 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.093 ± 0.002 | 0.033 ± 0.000 | 0.195 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.098 ± 0.000 | 0.038 ± 0.000 | 0.203 ± 0.008 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.105 ± 0.004 | 0.049 ± 0.007 | 0.206 ± 0.004 | 0.020 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.323 ± 0.025 | 0.032 ± 0.001 | 0.277 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.325 ± 0.007 | 0.032 ± 0.000 | 0.275 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.324 ± 0.008 | 0.036 ± 0.001 | 0.283 ± 0.006 | 0.019 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.169 ± 0.001 | 0.030 ± 0.000 | 0.256 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.171 ± 0.005 | 0.030 ± 0.000 | 0.256 ± 0.007 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.180 ± 0.001 | 0.034 ± 0.000 | 0.259 ± 0.005 | 0.016 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.344 ± 0.002 | 0.051 ± 0.001 | 0.217 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.353 ± 0.004 | 0.051 ± 0.001 | 0.216 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.358 ± 0.004 | 0.059 ± 0.002 | 0.222 ± 0.004 | 0.021 ± 0.005 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.165 ± 0.002 | 0.054 ± 0.000 | 0.245 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.168 ± 0.004 | 0.055 ± 0.000 | 0.246 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.178 ± 0.003 | 0.063 ± 0.001 | 0.248 ± 0.007 | 0.020 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.143 ± 0.012 | 0.028 ± 0.000 | 0.414 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.145 ± 0.006 | 0.028 ± 0.001 | 0.409 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.145 ± 0.001 | 0.030 ± 0.000 | 0.412 ± 0.005 | 0.014 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.098 ± 0.002 | 0.028 ± 0.000 | 0.250 ± 0.012 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.099 ± 0.002 | 0.028 ± 0.001 | 0.242 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.103 ± 0.004 | 0.030 ± 0.000 | 0.247 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.136 ± 0.003 | 0.021 ± 0.000 | 0.264 ± 0.007 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.146 ± 0.002 | 0.025 ± 0.000 | 0.273 ± 0.007 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.162 ± 0.001 | 0.038 ± 0.000 | 0.284 ± 0.010 | 0.019 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.082 ± 0.005 | 0.020 ± 0.001 | 0.213 ± 0.007 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.087 ± 0.006 | 0.024 ± 0.000 | 0.219 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.099 ± 0.002 | 0.037 ± 0.001 | 0.237 ± 0.023 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261210_183434/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261210_183434/run.yaml`
- Timestamp: `2026-12-10T18:34:34.251198+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261210_183434`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261210_183434/cpu_ops_t4_20261210_183434.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 18.181 ± 0.082 | 14.247 ± 0.237 | 7.024 ± 0.133 | 11.201 ± 0.898 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 87.822 ± 0.595 | 64.112 ± 1.102 | 42.409 ± 0.748 | 54.756 ± 3.778 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 11.017 ± 0.261 | 14.458 ± 0.014 | 5.933 ± 0.153 | 10.442 ± 0.513 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 48.873 ± 0.086 | 64.119 ± 0.139 | 30.956 ± 0.849 | 57.667 ± 9.321 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 7.089 ± 1.130 | 3.839 ± 0.030 | 8.780 ± 0.226 | 5.987 ± 1.438 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 39.614 ± 3.551 | 21.024 ± 0.347 | 47.334 ± 0.368 | 31.825 ± 4.482 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.979 ± 0.043 | 3.947 ± 0.044 | 3.698 ± 0.016 | 4.187 ± 0.744 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 36.436 ± 0.297 | 23.111 ± 0.693 | 24.285 ± 0.203 | 30.369 ± 6.161 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 12.683 ± 0.079 | 9.105 ± 0.046 | 4.981 ± 0.080 | 8.600 ± 2.004 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 56.861 ± 1.084 | 33.225 ± 0.643 | 33.417 ± 0.088 | 48.146 ± 6.178 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.950 ± 0.072 | 9.138 ± 0.033 | 5.286 ± 0.024 | 8.078 ± 2.231 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 46.637 ± 0.727 | 32.955 ± 0.269 | 31.901 ± 0.432 | 57.271 ± 8.877 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.423 ± 0.009 | 1.208 ± 0.006 | 5.066 ± 4.932 | 0.930 ± 0.482 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.196 ± 0.105 | 4.965 ± 0.081 | 2.997 ± 0.039 | 3.934 ± 0.049 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.853 ± 0.004 | 1.229 ± 0.006 | 1.263 ± 0.011 | 0.974 ± 0.074 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.922 ± 0.057 | 5.098 ± 0.085 | 4.747 ± 0.030 | 3.747 ± 0.081 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 29.313 ± 0.277 | 21.965 ± 0.075 | 16.366 ± 0.118 | 19.034 ± 1.995 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 174.219 ± 0.576 | 126.606 ± 0.590 | 92.869 ± 3.578 | 108.375 ± 1.888 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 16.346 ± 0.084 | 22.037 ± 0.201 | 14.564 ± 0.023 | 18.332 ± 0.773 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 88.647 ± 0.029 | 124.517 ± 0.277 | 82.399 ± 0.247 | 106.882 ± 2.338 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.176 ± 0.000 | 0.045 ± 0.000 | 0.192 ± 0.003 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.186 ± 0.000 | 0.050 ± 0.000 | 0.197 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.200 ± 0.003 | 0.061 ± 0.000 | 0.203 ± 0.006 | 0.019 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.108 ± 0.001 | 0.045 ± 0.000 | 0.191 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.113 ± 0.001 | 0.051 ± 0.001 | 0.198 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.122 ± 0.001 | 0.062 ± 0.001 | 0.200 ± 0.004 | 0.019 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.350 ± 0.002 | 0.045 ± 0.000 | 0.375 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.356 ± 0.030 | 0.045 ± 0.000 | 0.372 ± 0.009 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.363 ± 0.002 | 0.049 ± 0.000 | 0.377 ± 0.005 | 0.019 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.210 ± 0.002 | 0.041 ± 0.000 | 0.326 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.210 ± 0.003 | 0.042 ± 0.001 | 0.326 ± 0.009 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.221 ± 0.000 | 0.046 ± 0.000 | 0.331 ± 0.009 | 0.018 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.382 ± 0.004 | 0.068 ± 0.000 | 0.279 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.386 ± 0.004 | 0.070 ± 0.000 | 0.280 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.398 ± 0.034 | 0.076 ± 0.001 | 0.282 ± 0.004 | 0.021 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.206 ± 0.003 | 0.072 ± 0.001 | 0.307 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.206 ± 0.003 | 0.074 ± 0.001 | 0.308 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.214 ± 0.003 | 0.081 ± 0.003 | 0.313 ± 0.006 | 0.019 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.155 ± 0.001 | 0.037 ± 0.000 | 0.402 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.157 ± 0.001 | 0.038 ± 0.001 | 0.402 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.160 ± 0.000 | 0.040 ± 0.001 | 0.400 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.114 ± 0.007 | 0.038 ± 0.000 | 0.241 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.113 ± 0.001 | 0.038 ± 0.001 | 0.241 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.116 ± 0.001 | 0.040 ± 0.000 | 0.242 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.151 ± 0.003 | 0.027 ± 0.000 | 0.258 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.157 ± 0.001 | 0.032 ± 0.001 | 0.264 ± 0.004 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.176 ± 0.002 | 0.045 ± 0.000 | 0.278 ± 0.003 | 0.032 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.096 ± 0.001 | 0.026 ± 0.000 | 0.207 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.100 ± 0.001 | 0.030 ± 0.000 | 0.215 ± 0.002 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.111 ± 0.001 | 0.043 ± 0.000 | 0.226 ± 0.005 | 0.026 ± 0.005 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
