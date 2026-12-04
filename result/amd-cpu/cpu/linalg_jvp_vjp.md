# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `3e10e039f274541ecf69c4cc580ed3bf481ab2a3`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261204_175219/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261204_175219/run.yaml`
- Timestamp: `2026-12-04T17:52:19.865440+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261204_175219`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261204_175219/cpu_ops_t1_20261204_175219.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 10.084 ± 0.164 | 7.734 ± 0.058 | 7.179 ± 0.136 | 5.495 ± 0.074 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 49.417 ± 0.390 | 36.549 ± 0.174 | 48.212 ± 0.787 | 32.915 ± 0.388 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.551 ± 0.070 | 7.537 ± 0.217 | 5.868 ± 0.040 | 5.387 ± 0.038 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 27.982 ± 0.263 | 37.009 ± 0.217 | 37.871 ± 0.379 | 32.894 ± 0.357 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 4.700 ± 0.133 | 2.276 ± 0.030 | 9.223 ± 0.058 | 2.938 ± 0.037 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 30.251 ± 0.576 | 15.276 ± 0.387 | 63.810 ± 0.955 | 21.343 ± 0.445 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.156 ± 0.033 | 2.480 ± 0.038 | 3.926 ± 0.080 | 2.963 ± 0.033 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 29.773 ± 0.255 | 16.803 ± 0.770 | 29.330 ± 1.633 | 21.196 ± 0.189 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 6.723 ± 0.135 | 3.880 ± 0.110 | 5.465 ± 0.023 | 4.268 ± 0.047 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 44.553 ± 0.563 | 25.382 ± 0.090 | 40.216 ± 0.153 | 30.141 ± 0.313 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.192 ± 0.114 | 3.727 ± 0.097 | 5.423 ± 0.090 | 4.224 ± 0.068 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 36.709 ± 0.468 | 24.880 ± 0.159 | 40.889 ± 0.497 | 31.162 ± 0.215 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.644 ± 0.010 | 0.524 ± 0.005 | 0.703 ± 0.020 | 0.391 ± 0.004 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.367 ± 0.025 | 2.859 ± 0.035 | 3.811 ± 0.174 | 2.654 ± 0.076 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.359 ± 0.004 | 0.519 ± 0.001 | 1.055 ± 0.051 | 0.398 ± 0.006 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 1.790 ± 0.056 | 2.877 ± 0.041 | 6.510 ± 0.140 | 2.621 ± 0.022 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 16.604 ± 0.240 | 12.874 ± 0.279 | 16.318 ± 0.403 | 9.813 ± 0.629 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 93.123 ± 1.343 | 71.705 ± 0.613 | 98.589 ± 1.420 | 65.465 ± 1.329 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 8.773 ± 1.123 | 12.686 ± 0.139 | 11.138 ± 0.251 | 9.748 ± 0.175 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 49.584 ± 0.335 | 70.925 ± 0.246 | 75.307 ± 0.827 | 72.163 ± 1.075 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.072 ± 0.001 | 0.015 ± 0.000 | 0.068 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.076 ± 0.001 | 0.017 ± 0.000 | 0.072 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.083 ± 0.001 | 0.022 ± 0.000 | 0.075 ± 0.001 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.032 ± 0.000 | 0.014 ± 0.000 | 0.056 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.033 ± 0.002 | 0.017 ± 0.000 | 0.059 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.038 ± 0.001 | 0.022 ± 0.000 | 0.063 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.190 ± 0.002 | 0.019 ± 0.000 | 0.113 ± 0.001 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.185 ± 0.001 | 0.020 ± 0.000 | 0.114 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.193 ± 0.008 | 0.020 ± 0.000 | 0.117 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.079 ± 0.001 | 0.018 ± 0.000 | 0.086 ± 0.002 | 0.008 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.078 ± 0.001 | 0.018 ± 0.000 | 0.086 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.082 ± 0.001 | 0.019 ± 0.000 | 0.092 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.210 ± 0.005 | 0.024 ± 0.000 | 0.078 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.208 ± 0.004 | 0.025 ± 0.000 | 0.079 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.208 ± 0.002 | 0.027 ± 0.000 | 0.083 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.073 ± 0.001 | 0.024 ± 0.000 | 0.079 ± 0.002 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.074 ± 0.002 | 0.025 ± 0.000 | 0.082 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.076 ± 0.001 | 0.027 ± 0.000 | 0.085 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.061 ± 0.000 | 0.015 ± 0.000 | 0.175 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.059 ± 0.000 | 0.015 ± 0.000 | 0.177 ± 0.003 | 0.008 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.062 ± 0.001 | 0.016 ± 0.000 | 0.185 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.037 ± 0.001 | 0.015 ± 0.000 | 0.076 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.038 ± 0.000 | 0.015 ± 0.000 | 0.077 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.038 ± 0.001 | 0.016 ± 0.000 | 0.081 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.061 ± 0.002 | 0.011 ± 0.000 | 0.104 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.063 ± 0.000 | 0.014 ± 0.000 | 0.106 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.077 ± 0.001 | 0.022 ± 0.000 | 0.119 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.032 ± 0.000 | 0.010 ± 0.000 | 0.063 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.032 ± 0.001 | 0.013 ± 0.000 | 0.067 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.040 ± 0.002 | 0.021 ± 0.000 | 0.075 ± 0.002 | 0.014 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261204_182456/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261204_182456/run.yaml`
- Timestamp: `2026-12-04T18:24:56.625402+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261204_182456`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261204_182456/cpu_ops_t4_20261204_182456.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.429 ± 0.159 | 9.402 ± 0.137 | 8.039 ± 5.971 | 7.783 ± 0.139 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 32.277 ± 0.583 | 29.521 ± 0.171 | 30.720 ± 0.985 | 33.244 ± 5.044 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.150 ± 0.079 | 9.439 ± 0.246 | 4.578 ± 0.167 | 7.731 ± 0.216 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 18.053 ± 0.090 | 29.210 ± 0.247 | 21.558 ± 0.766 | 31.986 ± 4.878 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 3.791 ± 0.044 | 1.979 ± 0.039 | 6.603 ± 0.414 | 3.295 ± 0.426 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 19.177 ± 0.300 | 10.860 ± 0.169 | 38.216 ± 1.000 | 21.644 ± 0.706 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.169 ± 0.019 | 2.077 ± 0.011 | 2.759 ± 0.098 | 3.442 ± 0.357 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 17.941 ± 0.107 | 11.724 ± 0.090 | 18.676 ± 0.286 | 21.698 ± 1.715 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 4.996 ± 0.058 | 3.084 ± 0.010 | 3.852 ± 0.128 | 5.653 ± 1.002 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 27.370 ± 0.882 | 17.426 ± 0.285 | 26.857 ± 1.276 | 36.089 ± 9.835 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 3.603 ± 0.067 | 3.073 ± 0.106 | 4.019 ± 0.095 | 5.770 ± 1.457 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 21.771 ± 0.311 | 17.345 ± 0.397 | 25.885 ± 0.403 | 32.432 ± 9.609 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.743 ± 0.014 | 0.605 ± 0.010 | 0.663 ± 0.273 | 0.572 ± 0.094 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.650 ± 0.031 | 2.436 ± 0.041 | 2.325 ± 0.098 | 2.483 ± 0.263 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.436 ± 0.006 | 0.609 ± 0.005 | 0.933 ± 0.037 | 0.615 ± 0.016 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.419 ± 0.036 | 2.414 ± 0.056 | 3.424 ± 0.042 | 2.157 ± 0.122 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 17.764 ± 0.125 | 13.905 ± 0.063 | 14.481 ± 0.214 | 11.939 ± 0.628 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 61.285 ± 1.677 | 52.060 ± 4.851 | 71.264 ± 2.120 | 72.886 ± 4.909 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 9.233 ± 0.108 | 13.875 ± 0.328 | 11.098 ± 0.095 | 11.877 ± 3.106 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 31.789 ± 0.410 | 50.458 ± 0.294 | 60.032 ± 0.649 | 70.143 ± 5.364 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.082 ± 0.002 | 0.023 ± 0.000 | 0.073 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.084 ± 0.001 | 0.025 ± 0.002 | 0.073 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.096 ± 0.001 | 0.032 ± 0.001 | 0.077 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.041 ± 0.001 | 0.022 ± 0.000 | 0.060 ± 0.001 | 0.007 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.043 ± 0.001 | 0.024 ± 0.000 | 0.063 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.048 ± 0.001 | 0.029 ± 0.000 | 0.066 ± 0.003 | 0.011 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.213 ± 0.002 | 0.028 ± 0.000 | 0.183 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.220 ± 0.004 | 0.029 ± 0.000 | 0.182 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.219 ± 0.007 | 0.030 ± 0.000 | 0.188 ± 0.133 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.108 ± 0.001 | 0.026 ± 0.000 | 0.137 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.110 ± 0.002 | 0.026 ± 0.000 | 0.142 ± 0.028 | 0.010 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.109 ± 0.002 | 0.027 ± 0.000 | 0.142 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.238 ± 0.002 | 0.037 ± 0.000 | 0.125 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.237 ± 0.002 | 0.037 ± 0.000 | 0.123 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.244 ± 0.001 | 0.039 ± 0.000 | 0.128 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.100 ± 0.003 | 0.037 ± 0.000 | 0.127 ± 0.002 | 0.007 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.099 ± 0.001 | 0.037 ± 0.001 | 0.129 ± 0.001 | 0.009 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.109 ± 0.005 | 0.039 ± 0.001 | 0.131 ± 0.001 | 0.013 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.070 ± 0.001 | 0.022 ± 0.000 | 0.188 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.071 ± 0.003 | 0.022 ± 0.000 | 0.187 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.070 ± 0.001 | 0.023 ± 0.000 | 0.192 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.045 ± 0.005 | 0.023 ± 0.002 | 0.082 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.048 ± 0.000 | 0.021 ± 0.000 | 0.080 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.046 ± 0.001 | 0.023 ± 0.000 | 0.084 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.066 ± 0.002 | 0.016 ± 0.000 | 0.109 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.073 ± 0.002 | 0.018 ± 0.000 | 0.113 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.082 ± 0.000 | 0.027 ± 0.000 | 0.127 ± 0.006 | 0.016 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.040 ± 0.000 | 0.015 ± 0.000 | 0.066 ± 0.001 | 0.008 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.041 ± 0.003 | 0.018 ± 0.000 | 0.069 ± 0.000 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.046 ± 0.001 | 0.026 ± 0.000 | 0.078 ± 0.001 | 0.016 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
