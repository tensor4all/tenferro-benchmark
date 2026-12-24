# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `6aeb4af3cbe6d1c282837e2c0b069c2caa56910d`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261224_175223/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261224_175223/run.yaml`
- Timestamp: `2026-12-24T17:52:23.037517+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261224_175223`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261224_175223/cpu_ops_t1_20261224_175223.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 13.195 ± 0.174 | 9.528 ± 0.164 | 10.361 ± 0.114 | 8.958 ± 0.614 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 73.511 ± 0.162 | 52.693 ± 0.997 | 65.693 ± 0.406 | 56.443 ± 0.143 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 7.727 ± 0.405 | 9.722 ± 0.021 | 8.498 ± 0.050 | 8.941 ± 0.020 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 47.022 ± 0.144 | 52.862 ± 0.508 | 52.660 ± 2.081 | 55.999 ± 0.387 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 8.912 ± 0.059 | 4.719 ± 0.016 | 12.603 ± 0.147 | 4.377 ± 0.051 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 68.902 ± 0.211 | 33.498 ± 0.238 | 80.348 ± 0.431 | 31.085 ± 1.503 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.409 ± 0.113 | 4.966 ± 0.012 | 5.403 ± 0.025 | 4.361 ± 0.078 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 66.561 ± 0.418 | 38.883 ± 1.106 | 41.724 ± 0.542 | 32.441 ± 0.330 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 13.346 ± 0.162 | 8.066 ± 0.053 | 7.413 ± 0.147 | 7.047 ± 0.063 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 105.291 ± 1.186 | 57.083 ± 0.414 | 51.464 ± 0.513 | 46.820 ± 2.167 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 10.805 ± 0.127 | 8.008 ± 0.143 | 7.350 ± 0.810 | 7.272 ± 0.026 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 90.861 ± 0.878 | 56.744 ± 0.792 | 50.725 ± 0.305 | 51.523 ± 0.703 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.293 ± 0.003 | 0.982 ± 0.008 | 1.254 ± 0.028 | 0.683 ± 0.006 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.341 ± 0.024 | 6.017 ± 0.026 | 5.416 ± 0.023 | 4.177 ± 0.074 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.593 ± 0.008 | 1.004 ± 0.004 | 1.709 ± 0.007 | 0.669 ± 0.012 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.191 ± 0.021 | 5.963 ± 0.069 | 9.361 ± 0.040 | 4.075 ± 0.020 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 26.018 ± 0.090 | 19.202 ± 0.099 | 21.136 ± 0.161 | 15.423 ± 0.102 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 174.204 ± 0.603 | 124.528 ± 0.396 | 133.304 ± 0.801 | 108.303 ± 0.335 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 13.614 ± 0.055 | 19.005 ± 0.110 | 15.942 ± 0.116 | 15.446 ± 0.280 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 90.920 ± 0.352 | 121.728 ± 0.466 | 106.415 ± 0.272 | 115.105 ± 0.901 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.071 ± 0.000 | 0.029 ± 0.001 | 0.190 ± 0.004 | 0.011 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.079 ± 0.001 | 0.035 ± 0.001 | 0.196 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.092 ± 0.000 | 0.044 ± 0.001 | 0.205 ± 0.013 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.061 ± 0.000 | 0.028 ± 0.000 | 0.189 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.066 ± 0.001 | 0.033 ± 0.000 | 0.191 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.075 ± 0.000 | 0.042 ± 0.000 | 0.197 ± 0.001 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.132 ± 0.003 | 0.027 ± 0.000 | 0.269 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.132 ± 0.000 | 0.028 ± 0.000 | 0.268 ± 0.007 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.141 ± 0.001 | 0.031 ± 0.000 | 0.269 ± 0.002 | 0.014 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.113 ± 0.004 | 0.026 ± 0.000 | 0.251 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.115 ± 0.001 | 0.028 ± 0.000 | 0.251 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.122 ± 0.002 | 0.031 ± 0.000 | 0.251 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.134 ± 0.002 | 0.044 ± 0.000 | 0.211 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.139 ± 0.001 | 0.048 ± 0.001 | 0.209 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.162 ± 0.020 | 0.055 ± 0.000 | 0.213 ± 0.004 | 0.018 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.127 ± 0.001 | 0.050 ± 0.001 | 0.238 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.129 ± 0.002 | 0.054 ± 0.017 | 0.240 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.137 ± 0.001 | 0.060 ± 0.000 | 0.243 ± 0.014 | 0.015 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.064 ± 0.001 | 0.019 ± 0.002 | 0.401 ± 0.002 | 0.012 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.065 ± 0.001 | 0.020 ± 0.000 | 0.404 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.067 ± 0.001 | 0.021 ± 0.000 | 0.410 ± 0.010 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.059 ± 0.000 | 0.021 ± 0.000 | 0.237 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.060 ± 0.000 | 0.021 ± 0.000 | 0.238 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.063 ± 0.001 | 0.024 ± 0.001 | 0.241 ± 0.006 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.060 ± 0.000 | 0.018 ± 0.000 | 0.256 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.066 ± 0.001 | 0.022 ± 0.000 | 0.261 ± 0.006 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.083 ± 0.002 | 0.033 ± 0.000 | 0.277 ± 0.004 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.051 ± 0.001 | 0.018 ± 0.000 | 0.208 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.055 ± 0.000 | 0.023 ± 0.000 | 0.211 ± 0.004 | 0.017 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.064 ± 0.001 | 0.034 ± 0.000 | 0.223 ± 0.003 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261224_183337/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261224_183337/run.yaml`
- Timestamp: `2026-12-24T18:33:37.807215+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261224_183337`.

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261224_183337/cpu_ops_t4_20261224_183337.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 15.818 ± 0.096 | 12.185 ± 0.159 | 6.988 ± 0.194 | 10.776 ± 0.779 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 71.382 ± 1.452 | 53.487 ± 0.915 | 41.936 ± 1.211 | 53.914 ± 5.725 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 9.372 ± 0.233 | 12.083 ± 0.155 | 5.946 ± 0.281 | 10.187 ± 1.046 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 42.808 ± 0.488 | 51.909 ± 0.705 | 30.507 ± 0.801 | 55.659 ± 3.978 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 6.320 ± 0.123 | 3.770 ± 0.034 | 8.421 ± 0.372 | 6.511 ± 0.801 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 41.122 ± 0.387 | 21.413 ± 0.126 | 46.741 ± 0.733 | 29.011 ± 7.142 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.555 ± 0.026 | 3.870 ± 0.033 | 3.592 ± 0.111 | 4.180 ± 1.723 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 38.242 ± 0.653 | 24.049 ± 0.375 | 24.035 ± 0.320 | 32.610 ± 8.379 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 12.333 ± 0.066 | 9.415 ± 0.107 | 4.890 ± 0.191 | 8.990 ± 0.509 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 59.929 ± 1.007 | 34.716 ± 0.495 | 33.290 ± 0.213 | 55.572 ± 4.604 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.697 ± 0.119 | 9.214 ± 0.043 | 5.266 ± 0.163 | 8.810 ± 1.276 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 50.332 ± 0.367 | 34.098 ± 0.361 | 32.751 ± 0.611 | 53.972 ± 11.941 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.312 ± 0.007 | 0.949 ± 0.003 | 1.026 ± 0.029 | 0.895 ± 0.008 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 4.415 ± 0.024 | 4.297 ± 0.033 | 2.974 ± 0.050 | 3.831 ± 0.215 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.618 ± 0.008 | 0.991 ± 0.004 | 1.230 ± 0.013 | 0.965 ± 0.010 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.359 ± 0.849 | 4.289 ± 0.044 | 4.770 ± 0.057 | 3.703 ± 0.030 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 28.078 ± 0.323 | 21.617 ± 0.489 | 16.419 ± 0.083 | 18.146 ± 0.480 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 168.593 ± 0.589 | 123.083 ± 0.661 | 93.331 ± 0.640 | 101.113 ± 3.020 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 15.765 ± 0.127 | 21.471 ± 0.176 | 14.753 ± 0.064 | 17.010 ± 1.161 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 88.071 ± 0.302 | 121.389 ± 0.643 | 77.261 ± 0.441 | 101.958 ± 3.988 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.077 ± 0.001 | 0.032 ± 0.000 | 0.192 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.086 ± 0.001 | 0.037 ± 0.000 | 0.196 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.098 ± 0.000 | 0.046 ± 0.001 | 0.201 ± 0.002 | 0.019 ± 0.002 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.066 ± 0.000 | 0.030 ± 0.000 | 0.185 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.072 ± 0.000 | 0.036 ± 0.000 | 0.189 ± 0.008 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.080 ± 0.001 | 0.044 ± 0.006 | 0.199 ± 0.007 | 0.019 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.144 ± 0.000 | 0.033 ± 0.000 | 0.372 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.146 ± 0.001 | 0.034 ± 0.000 | 0.367 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.154 ± 0.001 | 0.037 ± 0.000 | 0.371 ± 0.004 | 0.019 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.126 ± 0.002 | 0.032 ± 0.000 | 0.325 ± 0.012 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.128 ± 0.001 | 0.033 ± 0.000 | 0.325 ± 0.008 | 0.014 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.136 ± 0.002 | 0.037 ± 0.000 | 0.327 ± 0.009 | 0.018 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.147 ± 0.001 | 0.050 ± 0.000 | 0.280 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.152 ± 0.002 | 0.053 ± 0.000 | 0.281 ± 0.130 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.162 ± 0.002 | 0.060 ± 0.000 | 0.284 ± 0.005 | 0.021 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.138 ± 0.000 | 0.056 ± 0.001 | 0.305 ± 0.002 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.140 ± 0.001 | 0.059 ± 0.000 | 0.305 ± 0.004 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.148 ± 0.001 | 0.066 ± 0.000 | 0.310 ± 0.006 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.068 ± 0.001 | 0.023 ± 0.000 | 0.397 ± 0.005 | 0.013 ± 0.003 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.069 ± 0.003 | 0.023 ± 0.000 | 0.397 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.071 ± 0.001 | 0.025 ± 0.000 | 0.400 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.066 ± 0.001 | 0.026 ± 0.000 | 0.236 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.065 ± 0.000 | 0.026 ± 0.001 | 0.238 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.068 ± 0.000 | 0.028 ± 0.000 | 0.236 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.064 ± 0.001 | 0.021 ± 0.000 | 0.258 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.071 ± 0.012 | 0.026 ± 0.000 | 0.263 ± 0.003 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.087 ± 0.000 | 0.037 ± 0.001 | 0.279 ± 0.002 | 0.032 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.055 ± 0.000 | 0.021 ± 0.000 | 0.205 ± 0.006 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.060 ± 0.001 | 0.026 ± 0.000 | 0.211 ± 0.008 | 0.019 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.068 ± 0.001 | 0.037 ± 0.000 | 0.223 ± 0.004 | 0.026 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
