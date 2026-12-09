# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `0dac353b0db59206806053f2fd3a37b1fe8c891b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261209_175249/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261209_175249/run.yaml`
- Timestamp: `2026-12-09T17:52:49.947299+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261209_175249`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261209_175249/cpu_ops_t1_20261209_175249.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 13.884 ± 0.063 | 10.396 ± 0.037 | 8.986 ± 0.102 | 7.092 ± 0.028 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 74.756 ± 0.183 | 55.637 ± 0.123 | 58.278 ± 0.460 | 45.606 ± 0.189 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 7.578 ± 0.145 | 10.463 ± 0.137 | 7.501 ± 0.245 | 7.089 ± 0.053 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 43.238 ± 0.105 | 55.244 ± 0.196 | 45.633 ± 0.529 | 45.078 ± 0.364 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 7.768 ± 0.173 | 3.909 ± 0.013 | 10.539 ± 0.065 | 4.127 ± 0.036 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 54.091 ± 0.388 | 27.962 ± 0.132 | 69.262 ± 0.613 | 27.770 ± 0.259 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 7.207 ± 0.278 | 4.048 ± 0.022 | 4.596 ± 0.050 | 3.981 ± 0.026 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 52.484 ± 0.454 | 29.051 ± 0.266 | 37.471 ± 0.406 | 27.310 ± 0.131 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.859 ± 0.023 | 6.484 ± 0.006 | 6.505 ± 0.210 | 5.647 ± 0.039 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 76.339 ± 0.421 | 45.162 ± 0.401 | 45.771 ± 0.247 | 40.414 ± 0.530 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 8.886 ± 0.409 | 6.334 ± 0.061 | 6.457 ± 0.256 | 5.592 ± 0.053 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 64.442 ± 0.189 | 44.170 ± 0.281 | 45.533 ± 0.683 | 41.451 ± 0.140 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.022 ± 0.031 | 0.841 ± 0.002 | 1.028 ± 0.028 | 0.568 ± 0.003 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 5.402 ± 0.107 | 5.023 ± 0.024 | 4.818 ± 0.159 | 3.538 ± 0.014 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.579 ± 0.018 | 0.853 ± 0.005 | 1.413 ± 0.031 | 0.576 ± 0.005 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.127 ± 0.472 | 5.029 ± 0.036 | 8.302 ± 0.297 | 3.608 ± 0.016 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 22.797 ± 0.150 | 17.197 ± 0.073 | 18.205 ± 0.191 | 12.398 ± 0.174 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 137.125 ± 1.070 | 102.366 ± 0.820 | 118.058 ± 0.264 | 89.066 ± 0.537 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 11.901 ± 0.201 | 17.164 ± 0.112 | 13.763 ± 0.207 | 12.389 ± 0.053 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 73.249 ± 0.894 | 102.567 ± 0.846 | 94.685 ± 0.469 | 94.645 ± 0.607 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.115 ± 0.001 | 0.020 ± 0.000 | 0.118 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.122 ± 0.001 | 0.023 ± 0.000 | 0.125 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.133 ± 0.003 | 0.030 ± 0.000 | 0.131 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.056 ± 0.000 | 0.020 ± 0.000 | 0.115 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.062 ± 0.000 | 0.022 ± 0.000 | 0.122 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.068 ± 0.002 | 0.030 ± 0.001 | 0.126 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.246 ± 0.002 | 0.026 ± 0.000 | 0.187 ± 0.082 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.248 ± 0.001 | 0.026 ± 0.000 | 0.180 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.255 ± 0.005 | 0.028 ± 0.000 | 0.184 ± 0.006 | 0.014 ± 0.003 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.127 ± 0.000 | 0.023 ± 0.000 | 0.206 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.129 ± 0.003 | 0.024 ± 0.000 | 0.165 ± 0.003 | 0.010 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.134 ± 0.002 | 0.026 ± 0.000 | 0.171 ± 0.005 | 0.014 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.273 ± 0.001 | 0.033 ± 0.000 | 0.138 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.278 ± 0.003 | 0.034 ± 0.000 | 0.137 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.283 ± 0.005 | 0.038 ± 0.000 | 0.141 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.123 ± 0.003 | 0.033 ± 0.000 | 0.157 ± 0.004 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.126 ± 0.001 | 0.034 ± 0.000 | 0.161 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.133 ± 0.004 | 0.039 ± 0.000 | 0.164 ± 0.003 | 0.011 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.099 ± 0.003 | 0.020 ± 0.000 | 0.330 ± 0.067 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.099 ± 0.001 | 0.020 ± 0.000 | 0.272 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.102 ± 0.001 | 0.022 ± 0.000 | 0.272 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.062 ± 0.001 | 0.020 ± 0.000 | 0.153 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.063 ± 0.001 | 0.020 ± 0.000 | 0.153 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.065 ± 0.002 | 0.021 ± 0.000 | 0.154 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.093 ± 0.001 | 0.015 ± 0.000 | 0.179 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.100 ± 0.002 | 0.018 ± 0.000 | 0.186 ± 0.005 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.117 ± 0.000 | 0.029 ± 0.000 | 0.200 ± 0.001 | 0.015 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.049 ± 0.001 | 0.014 ± 0.000 | 0.134 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.054 ± 0.001 | 0.017 ± 0.000 | 0.139 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.064 ± 0.002 | 0.028 ± 0.000 | 0.151 ± 0.001 | 0.017 ± 0.009 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261209_182733/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261209_182733/run.yaml`
- Timestamp: `2026-12-09T18:27:33.015853+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261209_182733`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `AMD EPYC 9V74 80-Core Processor`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261209_182733/cpu_ops_t4_20261209_182733.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 15.274 ± 0.223 | 11.548 ± 0.152 | 6.027 ± 0.162 | 8.282 ± 0.974 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 46.673 ± 0.139 | 38.113 ± 0.683 | 35.338 ± 1.034 | 43.739 ± 2.710 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 8.120 ± 0.014 | 11.665 ± 0.023 | 5.246 ± 0.201 | 10.943 ± 3.021 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 26.044 ± 0.314 | 38.089 ± 0.365 | 25.589 ± 1.131 | 40.837 ± 7.876 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.548 ± 0.026 | 3.260 ± 0.009 | 7.810 ± 0.330 | 5.285 ± 0.454 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 30.894 ± 0.281 | 17.198 ± 0.122 | 40.398 ± 0.363 | 30.919 ± 6.223 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.810 ± 0.034 | 3.217 ± 0.010 | 3.076 ± 0.013 | 4.978 ± 0.370 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 27.877 ± 0.043 | 17.476 ± 0.498 | 20.762 ± 0.260 | 27.430 ± 4.368 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 7.118 ± 0.017 | 4.403 ± 0.008 | 4.114 ± 0.076 | 7.697 ± 0.778 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 41.421 ± 0.502 | 25.073 ± 0.199 | 28.622 ± 0.426 | 46.980 ± 7.938 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.541 ± 0.048 | 4.487 ± 0.023 | 4.571 ± 0.072 | 7.443 ± 1.193 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 33.587 ± 0.201 | 25.366 ± 0.045 | 27.849 ± 0.464 | 43.723 ± 7.187 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.104 ± 0.009 | 0.932 ± 0.006 | 0.830 ± 0.081 | 0.714 ± 0.008 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.923 ± 0.068 | 3.653 ± 0.042 | 2.480 ± 0.187 | 2.999 ± 0.040 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.647 ± 0.004 | 0.923 ± 0.001 | 1.169 ± 0.025 | 0.800 ± 0.059 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.110 ± 0.050 | 3.695 ± 0.098 | 4.013 ± 0.031 | 3.181 ± 0.047 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 24.216 ± 0.094 | 17.609 ± 0.025 | 14.053 ± 0.070 | 13.455 ± 1.007 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 88.252 ± 1.271 | 69.210 ± 1.577 | 80.712 ± 11.317 | 88.147 ± 1.599 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 12.414 ± 0.014 | 17.626 ± 0.044 | 12.882 ± 0.645 | 14.234 ± 0.672 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 46.980 ± 0.518 | 69.357 ± 1.149 | 71.835 ± 1.381 | 87.722 ± 5.297 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.126 ± 0.002 | 0.030 ± 0.003 | 0.118 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.134 ± 0.001 | 0.032 ± 0.000 | 0.124 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.147 ± 0.002 | 0.040 ± 0.000 | 0.131 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.067 ± 0.001 | 0.028 ± 0.000 | 0.118 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.072 ± 0.001 | 0.031 ± 0.000 | 0.123 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.079 ± 0.001 | 0.038 ± 0.000 | 0.128 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.280 ± 0.003 | 0.037 ± 0.000 | 0.247 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.281 ± 0.001 | 0.037 ± 0.000 | 0.242 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.289 ± 0.004 | 0.039 ± 0.000 | 0.248 ± 0.035 | 0.016 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.158 ± 0.002 | 0.033 ± 0.000 | 0.216 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.161 ± 0.003 | 0.033 ± 0.000 | 0.215 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.166 ± 0.002 | 0.035 ± 0.000 | 0.215 ± 0.003 | 0.016 ± 0.005 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.303 ± 0.002 | 0.048 ± 0.001 | 0.178 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.307 ± 0.003 | 0.050 ± 0.000 | 0.178 ± 0.006 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.317 ± 0.002 | 0.054 ± 0.000 | 0.180 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.154 ± 0.002 | 0.048 ± 0.000 | 0.200 ± 0.006 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.157 ± 0.002 | 0.049 ± 0.000 | 0.201 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.162 ± 0.001 | 0.054 ± 0.000 | 0.204 ± 0.038 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.108 ± 0.001 | 0.028 ± 0.000 | 0.271 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.109 ± 0.001 | 0.028 ± 0.000 | 0.271 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.111 ± 0.002 | 0.030 ± 0.000 | 0.277 ± 0.011 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.072 ± 0.000 | 0.028 ± 0.000 | 0.154 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.073 ± 0.000 | 0.028 ± 0.000 | 0.155 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.074 ± 0.000 | 0.029 ± 0.000 | 0.156 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.101 ± 0.001 | 0.020 ± 0.000 | 0.179 ± 0.008 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.108 ± 0.002 | 0.023 ± 0.000 | 0.184 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.125 ± 0.002 | 0.034 ± 0.000 | 0.198 ± 0.006 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.059 ± 0.001 | 0.018 ± 0.000 | 0.138 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.062 ± 0.002 | 0.022 ± 0.000 | 0.141 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.072 ± 0.001 | 0.032 ± 0.000 | 0.152 ± 0.002 | 0.018 ± 0.002 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
