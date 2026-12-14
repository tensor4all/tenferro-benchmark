# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `5a591d6d5cb0ce76d0c8436acd22ea65fc84d021`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261214_175324/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261214_175324/run.yaml`
- Timestamp: `2026-12-14T17:53:24.334637+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261214_175324`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261214_175324/cpu_ops_t1_20261214_175324.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 16.182 ± 0.114 | 12.042 ± 0.138 | 10.271 ± 0.498 | 8.946 ± 0.048 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 88.611 ± 0.393 | 64.310 ± 0.416 | 64.935 ± 0.323 | 57.179 ± 0.325 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 9.138 ± 0.091 | 12.044 ± 0.685 | 8.460 ± 0.128 | 8.897 ± 0.072 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 54.225 ± 0.736 | 64.178 ± 0.183 | 51.304 ± 0.161 | 56.280 ± 0.275 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.206 ± 0.034 | 4.758 ± 0.010 | 12.142 ± 0.093 | 4.324 ± 0.048 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 69.661 ± 0.343 | 33.301 ± 0.082 | 79.032 ± 1.734 | 30.505 ± 1.151 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.521 ± 0.104 | 5.044 ± 0.041 | 5.355 ± 0.023 | 4.362 ± 0.070 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 68.177 ± 0.376 | 38.094 ± 0.854 | 41.539 ± 0.319 | 31.366 ± 1.075 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 13.690 ± 0.138 | 8.178 ± 0.073 | 7.245 ± 0.055 | 7.082 ± 0.041 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 106.154 ± 1.111 | 56.534 ± 0.757 | 50.961 ± 0.533 | 45.459 ± 0.575 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.007 ± 0.103 | 8.114 ± 0.080 | 7.246 ± 0.133 | 7.220 ± 0.077 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 91.987 ± 1.098 | 56.884 ± 1.243 | 50.568 ± 0.160 | 51.037 ± 0.663 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.237 ± 0.006 | 1.077 ± 0.004 | 1.237 ± 0.024 | 0.684 ± 0.006 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.537 ± 0.090 | 6.182 ± 0.068 | 5.385 ± 0.052 | 4.097 ± 0.014 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.711 ± 0.005 | 1.091 ± 0.012 | 1.703 ± 0.022 | 0.673 ± 0.001 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.462 ± 0.032 | 6.156 ± 0.056 | 9.287 ± 0.128 | 4.007 ± 0.038 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 26.919 ± 0.131 | 20.083 ± 0.052 | 18.398 ± 0.081 | 15.671 ± 0.125 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 179.102 ± 1.834 | 131.361 ± 1.104 | 133.016 ± 1.226 | 108.677 ± 0.369 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 14.117 ± 0.139 | 19.982 ± 0.121 | 15.688 ± 0.082 | 15.593 ± 0.053 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 93.728 ± 0.733 | 127.039 ± 0.543 | 105.830 ± 0.411 | 115.442 ± 0.986 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.164 ± 0.003 | 0.034 ± 0.001 | 0.194 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.173 ± 0.001 | 0.040 ± 0.000 | 0.197 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.187 ± 0.004 | 0.049 ± 0.001 | 0.208 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.095 ± 0.002 | 0.034 ± 0.000 | 0.191 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.099 ± 0.002 | 0.041 ± 0.000 | 0.199 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.108 ± 0.001 | 0.050 ± 0.000 | 0.204 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.314 ± 0.003 | 0.032 ± 0.000 | 0.273 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.319 ± 0.005 | 0.033 ± 0.000 | 0.270 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.328 ± 0.005 | 0.036 ± 0.000 | 0.276 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.172 ± 0.003 | 0.030 ± 0.000 | 0.252 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.176 ± 0.002 | 0.031 ± 0.000 | 0.253 ± 0.007 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.184 ± 0.008 | 0.035 ± 0.001 | 0.265 ± 0.008 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.347 ± 0.007 | 0.051 ± 0.000 | 0.218 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.353 ± 0.008 | 0.053 ± 0.001 | 0.214 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.362 ± 0.003 | 0.060 ± 0.001 | 0.219 ± 0.005 | 0.017 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.169 ± 0.000 | 0.055 ± 0.000 | 0.245 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.171 ± 0.002 | 0.057 ± 0.001 | 0.246 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.180 ± 0.002 | 0.064 ± 0.001 | 0.250 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.144 ± 0.002 | 0.028 ± 0.000 | 0.404 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.145 ± 0.002 | 0.029 ± 0.000 | 0.404 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.149 ± 0.002 | 0.031 ± 0.001 | 0.410 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.102 ± 0.002 | 0.028 ± 0.000 | 0.244 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.102 ± 0.001 | 0.029 ± 0.000 | 0.246 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.106 ± 0.001 | 0.030 ± 0.000 | 0.249 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.141 ± 0.001 | 0.021 ± 0.000 | 0.261 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.147 ± 0.003 | 0.026 ± 0.000 | 0.269 ± 0.004 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.166 ± 0.001 | 0.038 ± 0.000 | 0.283 ± 0.005 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.085 ± 0.001 | 0.020 ± 0.000 | 0.212 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.089 ± 0.003 | 0.025 ± 0.000 | 0.216 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.100 ± 0.001 | 0.038 ± 0.001 | 0.230 ± 0.003 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261214_183503/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261214_183503/run.yaml`
- Timestamp: `2026-12-14T18:35:03.129362+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261214_183503`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261214_183503/cpu_ops_t4_20261214_183503.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 18.118 ± 0.483 | 14.508 ± 0.031 | 7.026 ± 0.161 | 11.197 ± 0.770 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 90.083 ± 0.650 | 63.686 ± 0.197 | 42.085 ± 1.319 | 48.517 ± 1.539 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 10.892 ± 0.051 | 14.222 ± 0.028 | 5.909 ± 0.112 | 11.240 ± 0.536 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 49.884 ± 1.539 | 63.683 ± 0.151 | 30.044 ± 1.218 | 111.228 ± 56.753 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 6.821 ± 0.039 | 3.803 ± 0.014 | 8.201 ± 0.462 | 5.620 ± 1.086 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 40.051 ± 4.655 | 20.962 ± 0.202 | 49.502 ± 0.811 | 49.497 ± 11.179 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.973 ± 0.288 | 3.874 ± 0.136 | 3.569 ± 0.071 | 6.422 ± 3.070 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 36.253 ± 4.174 | 22.773 ± 0.641 | 24.295 ± 0.188 | 34.082 ± 4.563 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 12.685 ± 1.453 | 9.076 ± 0.095 | 4.760 ± 0.096 | 9.020 ± 0.954 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 58.676 ± 3.322 | 33.345 ± 0.406 | 33.516 ± 0.240 | 51.958 ± 9.481 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.920 ± 0.090 | 9.101 ± 0.073 | 5.351 ± 0.042 | 8.660 ± 2.338 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 51.345 ± 3.703 | 33.227 ± 0.553 | 33.408 ± 0.577 | 47.683 ± 10.600 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.416 ± 0.027 | 1.231 ± 0.003 | 2.463 ± 4.854 | 0.910 ± 0.063 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 5.182 ± 0.194 | 4.880 ± 0.052 | 2.929 ± 0.034 | 3.752 ± 0.041 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.841 ± 0.016 | 1.245 ± 0.026 | 1.249 ± 0.054 | 0.933 ± 0.018 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.929 ± 0.053 | 4.925 ± 0.062 | 4.768 ± 0.083 | 3.662 ± 0.396 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 29.221 ± 1.535 | 22.053 ± 2.306 | 16.368 ± 0.096 | 16.617 ± 0.814 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 175.493 ± 2.702 | 126.207 ± 0.172 | 93.442 ± 0.827 | 105.883 ± 12.743 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 16.341 ± 0.070 | 21.967 ± 0.079 | 14.756 ± 0.220 | 16.728 ± 2.133 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 89.928 ± 2.425 | 124.387 ± 0.311 | 76.985 ± 0.508 | 104.204 ± 9.766 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.172 ± 0.001 | 0.043 ± 0.000 | 0.194 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.180 ± 0.001 | 0.049 ± 0.001 | 0.198 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.194 ± 0.002 | 0.060 ± 0.000 | 0.204 ± 0.002 | 0.018 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.103 ± 0.000 | 0.044 ± 0.000 | 0.193 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.108 ± 0.002 | 0.050 ± 0.001 | 0.197 ± 0.002 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.116 ± 0.001 | 0.060 ± 0.001 | 0.204 ± 0.002 | 0.019 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.344 ± 0.008 | 0.044 ± 0.000 | 0.380 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.344 ± 0.003 | 0.045 ± 0.000 | 0.377 ± 0.006 | 0.015 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.358 ± 0.006 | 0.049 ± 0.000 | 0.378 ± 0.016 | 0.020 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.202 ± 0.001 | 0.042 ± 0.000 | 0.331 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.204 ± 0.002 | 0.042 ± 0.000 | 0.330 ± 0.010 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.213 ± 0.002 | 0.047 ± 0.001 | 0.334 ± 0.004 | 0.019 ± 0.003 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.375 ± 0.003 | 0.066 ± 0.000 | 0.287 ± 0.045 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.377 ± 0.005 | 0.068 ± 0.000 | 0.282 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.389 ± 0.010 | 0.076 ± 0.001 | 0.290 ± 0.005 | 0.021 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.199 ± 0.001 | 0.072 ± 0.002 | 0.314 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.200 ± 0.002 | 0.072 ± 0.000 | 0.313 ± 0.009 | 0.016 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.209 ± 0.002 | 0.080 ± 0.002 | 0.319 ± 0.010 | 0.018 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.151 ± 0.002 | 0.037 ± 0.000 | 0.404 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.152 ± 0.001 | 0.037 ± 0.000 | 0.405 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.157 ± 0.001 | 0.040 ± 0.000 | 0.406 ± 0.004 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.109 ± 0.000 | 0.037 ± 0.001 | 0.243 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.108 ± 0.001 | 0.038 ± 0.000 | 0.243 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.111 ± 0.002 | 0.040 ± 0.000 | 0.248 ± 0.008 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.145 ± 0.001 | 0.028 ± 0.006 | 0.260 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.152 ± 0.002 | 0.032 ± 0.000 | 0.268 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.170 ± 0.001 | 0.045 ± 0.001 | 0.282 ± 0.004 | 0.032 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.091 ± 0.002 | 0.026 ± 0.000 | 0.214 ± 0.009 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.095 ± 0.003 | 0.030 ± 0.000 | 0.219 ± 0.004 | 0.020 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.107 ± 0.002 | 0.043 ± 0.000 | 0.228 ± 0.003 | 0.032 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
