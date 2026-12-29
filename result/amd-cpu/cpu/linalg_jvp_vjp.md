# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `f75b8a58b141218e7c651e203b94ff6544d1441b`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261228_175307/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261228_175307/run.yaml`
- Timestamp: `2026-12-28T17:53:07.659116+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261228_175307`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261228_175307/cpu_ops_t1_20261228_175307.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 4.505 ± 0.057 | 6.614 ± 0.023 | 9.103 ± 0.271 | 7.050 ± 0.147 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 28.584 ± 0.230 | 41.520 ± 0.172 | 57.739 ± 0.670 | 44.786 ± 0.149 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.609 ± 0.040 | 6.750 ± 0.105 | 7.438 ± 0.041 | 7.033 ± 0.039 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 28.384 ± 0.243 | 41.265 ± 0.173 | 45.411 ± 0.305 | 44.471 ± 0.116 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 7.305 ± 0.208 | 3.963 ± 0.043 | 11.097 ± 0.635 | 4.151 ± 0.033 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 51.904 ± 0.421 | 27.492 ± 0.258 | 70.318 ± 2.155 | 27.827 ± 2.141 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 7.585 ± 0.017 | 4.175 ± 0.037 | 4.645 ± 0.074 | 3.998 ± 0.024 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 52.255 ± 0.140 | 28.763 ± 0.840 | 39.239 ± 1.462 | 27.545 ± 0.664 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 8.982 ± 0.428 | 5.855 ± 0.025 | 6.532 ± 0.229 | 5.596 ± 0.078 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 63.050 ± 0.289 | 39.447 ± 0.235 | 46.392 ± 0.930 | 37.765 ± 0.453 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 8.408 ± 0.339 | 5.769 ± 0.027 | 6.235 ± 0.109 | 5.632 ± 0.096 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 61.588 ± 0.188 | 38.689 ± 0.470 | 45.594 ± 1.199 | 42.208 ± 0.552 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.478 ± 0.008 | 0.803 ± 0.001 | 1.022 ± 0.019 | 0.578 ± 0.003 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 2.458 ± 0.009 | 4.803 ± 0.079 | 4.617 ± 0.038 | 3.523 ± 0.101 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.493 ± 0.008 | 0.808 ± 0.010 | 1.410 ± 0.007 | 0.598 ± 0.027 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.450 ± 0.007 | 4.766 ± 0.011 | 7.917 ± 0.032 | 3.620 ± 0.052 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 10.073 ± 0.077 | 15.019 ± 0.031 | 18.387 ± 0.507 | 12.561 ± 0.070 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 67.687 ± 0.358 | 89.870 ± 0.269 | 120.438 ± 1.338 | 88.866 ± 0.560 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 10.068 ± 0.089 | 14.876 ± 0.336 | 13.923 ± 0.121 | 12.366 ± 0.159 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 66.485 ± 0.341 | 89.194 ± 0.536 | 96.300 ± 1.048 | 92.482 ± 1.405 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.058 ± 0.002 | 0.024 ± 0.000 | 0.120 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.048 ± 0.000 | 0.027 ± 0.000 | 0.123 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.055 ± 0.005 | 0.033 ± 0.000 | 0.132 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.052 ± 0.001 | 0.024 ± 0.000 | 0.116 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.045 ± 0.000 | 0.026 ± 0.000 | 0.121 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.049 ± 0.001 | 0.032 ± 0.000 | 0.126 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.180 ± 0.001 | 0.029 ± 0.000 | 0.182 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.152 ± 0.006 | 0.029 ± 0.000 | 0.179 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.150 ± 0.009 | 0.031 ± 0.000 | 0.183 ± 0.003 | 0.013 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.182 ± 0.006 | 0.026 ± 0.000 | 0.171 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.152 ± 0.002 | 0.027 ± 0.000 | 0.169 ± 0.003 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.152 ± 0.007 | 0.029 ± 0.000 | 0.171 ± 0.002 | 0.015 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.200 ± 0.002 | 0.037 ± 0.000 | 0.138 ± 0.023 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.163 ± 0.002 | 0.039 ± 0.000 | 0.139 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.180 ± 0.002 | 0.043 ± 0.000 | 0.142 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.206 ± 0.003 | 0.040 ± 0.000 | 0.158 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.165 ± 0.001 | 0.041 ± 0.000 | 0.158 ± 0.003 | 0.010 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.181 ± 0.005 | 0.045 ± 0.000 | 0.161 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.034 ± 0.001 | 0.020 ± 0.000 | 0.277 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.033 ± 0.001 | 0.020 ± 0.000 | 0.277 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.033 ± 0.000 | 0.021 ± 0.000 | 0.278 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.040 ± 0.000 | 0.019 ± 0.000 | 0.151 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.038 ± 0.000 | 0.019 ± 0.000 | 0.151 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.041 ± 0.001 | 0.020 ± 0.000 | 0.153 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.040 ± 0.000 | 0.017 ± 0.000 | 0.175 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.039 ± 0.002 | 0.020 ± 0.000 | 0.184 ± 0.006 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.047 ± 0.001 | 0.029 ± 0.000 | 0.197 ± 0.004 | 0.023 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.029 ± 0.000 | 0.015 ± 0.000 | 0.134 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.028 ± 0.002 | 0.018 ± 0.001 | 0.140 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.031 ± 0.001 | 0.027 ± 0.000 | 0.149 ± 0.001 | 0.024 ± 0.004 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261228_183110/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261228_183110/run.yaml`
- Timestamp: `2026-12-28T18:31:10.487076+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261228_183110`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261228_183110/cpu_ops_t4_20261228_183110.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 4.934 ± 0.035 | 7.637 ± 0.020 | 6.068 ± 0.146 | 8.748 ± 0.274 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 16.142 ± 0.165 | 25.461 ± 0.223 | 36.001 ± 0.643 | 44.985 ± 6.726 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 4.837 ± 0.071 | 7.606 ± 0.103 | 5.148 ± 0.124 | 9.013 ± 0.166 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 16.173 ± 0.219 | 25.380 ± 0.153 | 25.981 ± 1.218 | 40.620 ± 1.529 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.719 ± 0.092 | 3.056 ± 0.007 | 6.433 ± 0.157 | 3.696 ± 3.295 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 28.828 ± 0.336 | 16.715 ± 0.041 | 40.744 ± 0.330 | 32.968 ± 2.599 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.751 ± 0.019 | 3.118 ± 0.013 | 3.094 ± 0.205 | 4.955 ± 0.507 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 29.113 ± 0.182 | 17.069 ± 0.169 | 21.378 ± 0.346 | 31.121 ± 4.607 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 5.402 ± 0.025 | 4.067 ± 0.016 | 4.124 ± 0.017 | 9.071 ± 0.723 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 33.652 ± 0.199 | 23.280 ± 0.098 | 29.327 ± 0.233 | 45.679 ± 7.200 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.392 ± 0.030 | 4.107 ± 0.046 | 4.685 ± 0.098 | 8.367 ± 1.293 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 33.403 ± 0.110 | 22.988 ± 0.121 | 28.069 ± 0.362 | 45.388 ± 5.289 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.471 ± 0.005 | 0.776 ± 0.004 | 1.500 ± 0.037 | 0.689 ± 0.039 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 1.840 ± 0.022 | 3.298 ± 0.045 | 2.471 ± 0.023 | 3.082 ± 0.251 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.472 ± 0.005 | 0.791 ± 0.011 | 1.025 ± 1.468 | 0.778 ± 0.384 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.746 ± 0.012 | 3.264 ± 0.024 | 4.015 ± 0.058 | 3.163 ± 0.101 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 10.771 ± 0.085 | 15.038 ± 0.028 | 16.349 ± 0.187 | 13.881 ± 0.738 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 40.550 ± 0.226 | 60.883 ± 0.265 | 81.104 ± 0.815 | 86.964 ± 15.032 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 10.745 ± 0.033 | 15.073 ± 0.039 | 13.098 ± 0.136 | 14.654 ± 0.814 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 40.367 ± 0.568 | 61.205 ± 0.972 | 72.027 ± 0.996 | 90.774 ± 5.883 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.052 ± 0.001 | 0.024 ± 0.000 | 0.121 ± 0.005 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.058 ± 0.001 | 0.027 ± 0.000 | 0.124 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.055 ± 0.001 | 0.033 ± 0.000 | 0.131 ± 0.002 | 0.013 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.048 ± 0.000 | 0.023 ± 0.000 | 0.116 ± 0.019 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.060 ± 0.000 | 0.026 ± 0.000 | 0.121 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.051 ± 0.001 | 0.032 ± 0.000 | 0.125 ± 0.001 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.175 ± 0.003 | 0.028 ± 0.000 | 0.247 ± 0.008 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.187 ± 0.002 | 0.029 ± 0.000 | 0.243 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.159 ± 0.004 | 0.031 ± 0.000 | 0.246 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.178 ± 0.000 | 0.026 ± 0.000 | 0.213 ± 0.003 | 0.009 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.178 ± 0.004 | 0.027 ± 0.000 | 0.217 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.158 ± 0.002 | 0.029 ± 0.000 | 0.216 ± 0.006 | 0.015 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.187 ± 0.001 | 0.036 ± 0.000 | 0.178 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.200 ± 0.004 | 0.038 ± 0.001 | 0.180 ± 0.005 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.196 ± 0.001 | 0.042 ± 0.000 | 0.181 ± 0.004 | 0.015 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.191 ± 0.002 | 0.038 ± 0.000 | 0.198 ± 0.002 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.197 ± 0.003 | 0.040 ± 0.000 | 0.198 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.179 ± 0.001 | 0.043 ± 0.000 | 0.200 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.033 ± 0.000 | 0.019 ± 0.000 | 0.279 ± 0.001 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.041 ± 0.003 | 0.019 ± 0.000 | 0.279 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.037 ± 0.001 | 0.020 ± 0.000 | 0.280 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.039 ± 0.000 | 0.018 ± 0.000 | 0.155 ± 0.002 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.047 ± 0.000 | 0.018 ± 0.000 | 0.155 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.043 ± 0.001 | 0.020 ± 0.000 | 0.157 ± 0.001 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.038 ± 0.001 | 0.017 ± 0.000 | 0.178 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.044 ± 0.001 | 0.020 ± 0.000 | 0.184 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.045 ± 0.000 | 0.029 ± 0.000 | 0.198 ± 0.002 | 0.017 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.028 ± 0.000 | 0.015 ± 0.000 | 0.133 ± 0.019 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.035 ± 0.001 | 0.018 ± 0.000 | 0.139 ± 0.001 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.035 ± 0.002 | 0.027 ± 0.000 | 0.150 ± 0.002 | 0.019 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
