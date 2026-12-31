# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`
- Benchmark commit: `e66381fb70bb385b0b916c95aceb46bbabb9759f`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261231_175207/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261231_175207/run.yaml`
- Timestamp: `2026-12-31T17:52:07.405492+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261231_175207`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261231_175207/cpu_ops_t1_20261231_175207.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 5.317 ± 0.036 | 8.065 ± 0.060 | 10.786 ± 0.208 | 9.011 ± 0.171 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 35.090 ± 0.525 | 49.719 ± 0.435 | 66.567 ± 0.688 | 58.365 ± 0.620 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 5.353 ± 0.053 | 8.102 ± 0.029 | 8.905 ± 0.090 | 9.090 ± 0.162 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 35.268 ± 0.206 | 49.720 ± 0.514 | 52.742 ± 0.617 | 57.698 ± 0.344 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 8.585 ± 0.146 | 4.832 ± 0.083 | 13.431 ± 0.387 | 4.385 ± 0.073 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 68.579 ± 0.640 | 34.954 ± 0.349 | 81.796 ± 0.396 | 32.106 ± 0.632 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 8.596 ± 0.143 | 5.126 ± 0.136 | 5.730 ± 0.269 | 4.381 ± 0.095 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 68.537 ± 0.663 | 39.091 ± 1.015 | 43.119 ± 1.128 | 32.916 ± 0.457 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 10.983 ± 0.141 | 7.444 ± 0.079 | 7.476 ± 0.289 | 7.113 ± 0.051 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 91.452 ± 1.162 | 51.936 ± 1.300 | 52.701 ± 0.144 | 48.368 ± 2.848 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 10.829 ± 0.301 | 7.308 ± 0.076 | 7.828 ± 0.651 | 7.385 ± 0.120 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 89.950 ± 1.788 | 50.682 ± 0.412 | 52.855 ± 0.750 | 50.868 ± 0.530 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.616 ± 0.036 | 1.023 ± 0.014 | 1.269 ± 0.024 | 0.690 ± 0.042 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 3.217 ± 0.035 | 6.239 ± 0.037 | 5.636 ± 0.226 | 4.249 ± 0.112 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.607 ± 0.008 | 1.015 ± 0.017 | 1.795 ± 0.056 | 0.700 ± 0.012 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.216 ± 0.043 | 6.115 ± 0.087 | 9.820 ± 0.233 | 4.113 ± 0.042 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 12.734 ± 0.165 | 18.467 ± 0.574 | 19.560 ± 0.769 | 15.745 ± 0.396 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 89.943 ± 1.579 | 117.609 ± 0.524 | 137.816 ± 0.984 | 108.709 ± 4.603 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 12.460 ± 0.027 | 18.245 ± 0.319 | 16.720 ± 0.333 | 15.956 ± 0.198 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 86.036 ± 0.633 | 114.689 ± 0.550 | 109.456 ± 0.659 | 114.014 ± 0.399 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.094 ± 0.005 | 0.042 ± 0.006 | 0.194 ± 0.005 | 0.012 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.103 ± 0.001 | 0.047 ± 0.001 | 0.200 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.097 ± 0.002 | 0.056 ± 0.001 | 0.206 ± 0.006 | 0.013 ± 0.003 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.086 ± 0.001 | 0.043 ± 0.001 | 0.191 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.099 ± 0.001 | 0.049 ± 0.001 | 0.198 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.093 ± 0.002 | 0.058 ± 0.001 | 0.203 ± 0.010 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.254 ± 0.005 | 0.039 ± 0.001 | 0.276 ± 0.009 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.282 ± 0.011 | 0.040 ± 0.000 | 0.274 ± 0.002 | 0.013 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.241 ± 0.002 | 0.044 ± 0.000 | 0.274 ± 0.003 | 0.015 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.282 ± 0.002 | 0.037 ± 0.000 | 0.257 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.272 ± 0.002 | 0.038 ± 0.000 | 0.256 ± 0.006 | 0.016 ± 0.006 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.237 ± 0.010 | 0.044 ± 0.000 | 0.262 ± 0.015 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.279 ± 0.003 | 0.061 ± 0.002 | 0.218 ± 0.006 | 0.013 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.291 ± 0.001 | 0.064 ± 0.000 | 0.217 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.263 ± 0.003 | 0.073 ± 0.001 | 0.220 ± 0.006 | 0.018 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.286 ± 0.004 | 0.068 ± 0.001 | 0.245 ± 0.004 | 0.013 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.307 ± 0.008 | 0.071 ± 0.001 | 0.247 ± 0.007 | 0.015 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.259 ± 0.003 | 0.079 ± 0.001 | 0.247 ± 0.002 | 0.015 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.055 ± 0.001 | 0.028 ± 0.000 | 0.407 ± 0.008 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.069 ± 0.003 | 0.028 ± 0.001 | 0.408 ± 0.003 | 0.013 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.064 ± 0.004 | 0.030 ± 0.000 | 0.417 ± 0.028 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.067 ± 0.001 | 0.030 ± 0.000 | 0.243 ± 0.003 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.081 ± 0.002 | 0.030 ± 0.000 | 0.245 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.078 ± 0.002 | 0.032 ± 0.000 | 0.247 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.069 ± 0.001 | 0.026 ± 0.000 | 0.262 ± 0.006 | 0.014 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.080 ± 0.002 | 0.031 ± 0.000 | 0.269 ± 0.005 | 0.017 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.082 ± 0.005 | 0.041 ± 0.001 | 0.286 ± 0.010 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.051 ± 0.001 | 0.023 ± 0.000 | 0.213 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.057 ± 0.001 | 0.029 ± 0.000 | 0.217 ± 0.006 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.002 | 0.040 ± 0.001 | 0.232 ± 0.003 | 0.020 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261231_183706/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261231_183706/run.yaml`
- Timestamp: `2026-12-31T18:37:06.691742+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261231_183706`.

- tenferro-rs commit: `99666418ed3522d8b4369101ccf3826fdb006a39`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261231_183706/cpu_ops_t4_20261231_183706.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 7.179 ± 0.055 | 10.610 ± 0.065 | 7.260 ± 3.148 | 10.878 ± 1.099 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 33.910 ± 0.610 | 49.847 ± 0.629 | 41.993 ± 1.161 | 57.634 ± 4.125 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.898 ± 0.114 | 10.588 ± 0.064 | 6.207 ± 0.450 | 10.990 ± 2.268 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 33.754 ± 0.285 | 49.532 ± 0.349 | 31.891 ± 5.503 | 56.372 ± 1.221 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.954 ± 0.157 | 3.842 ± 0.034 | 8.919 ± 0.299 | 6.926 ± 1.760 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 37.610 ± 0.738 | 21.389 ± 0.134 | 47.571 ± 4.150 | 33.991 ± 7.088 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 5.862 ± 0.058 | 3.947 ± 0.049 | 3.637 ± 0.067 | 6.294 ± 1.711 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 38.143 ± 0.462 | 23.032 ± 1.252 | 24.348 ± 1.082 | 33.251 ± 7.558 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 8.851 ± 0.375 | 8.218 ± 0.195 | 4.971 ± 0.066 | 7.592 ± 1.503 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 49.514 ± 1.464 | 31.787 ± 0.388 | 33.851 ± 0.480 | 54.271 ± 13.255 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.772 ± 0.240 | 8.113 ± 0.048 | 5.346 ± 0.041 | 9.044 ± 4.601 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 48.938 ± 0.489 | 31.495 ± 0.213 | 33.032 ± 0.626 | 51.363 ± 10.394 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 0.628 ± 0.002 | 0.999 ± 0.033 | 1.085 ± 0.018 | 0.894 ± 0.159 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 2.364 ± 0.008 | 4.496 ± 0.096 | 3.004 ± 0.071 | 3.763 ± 0.024 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.644 ± 0.012 | 1.062 ± 0.008 | 1.266 ± 0.011 | 0.979 ± 0.046 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.389 ± 0.084 | 4.456 ± 0.052 | 4.790 ± 0.082 | 3.693 ± 0.081 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 14.792 ± 0.434 | 20.175 ± 0.102 | 16.706 ± 0.377 | 17.654 ± 0.849 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 85.245 ± 0.786 | 112.262 ± 2.922 | 94.192 ± 1.940 | 105.963 ± 7.236 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 14.533 ± 0.085 | 20.540 ± 0.059 | 14.941 ± 0.400 | 18.819 ± 0.960 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 82.166 ± 0.574 | 111.872 ± 1.022 | 83.624 ± 1.186 | 114.521 ± 1.942 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.094 ± 0.001 | 0.042 ± 0.001 | 0.198 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.090 ± 0.002 | 0.048 ± 0.002 | 0.202 ± 0.042 | 0.015 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.096 ± 0.003 | 0.058 ± 0.001 | 0.210 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.088 ± 0.001 | 0.043 ± 0.001 | 0.194 ± 0.004 | 0.019 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.089 ± 0.002 | 0.049 ± 0.000 | 0.199 ± 0.004 | 0.016 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.093 ± 0.001 | 0.059 ± 0.000 | 0.205 ± 0.010 | 0.020 ± 0.003 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.271 ± 0.007 | 0.040 ± 0.000 | 0.384 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.227 ± 0.007 | 0.041 ± 0.001 | 0.376 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.242 ± 0.008 | 0.045 ± 0.000 | 0.382 ± 0.033 | 0.020 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.284 ± 0.003 | 0.038 ± 0.000 | 0.334 ± 0.005 | 0.013 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.237 ± 0.004 | 0.039 ± 0.000 | 0.337 ± 0.010 | 0.016 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.253 ± 0.004 | 0.046 ± 0.001 | 0.337 ± 0.007 | 0.018 ± 0.003 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.284 ± 0.005 | 0.063 ± 0.001 | 0.289 ± 0.005 | 0.014 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.244 ± 0.007 | 0.067 ± 0.001 | 0.286 ± 0.005 | 0.016 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.285 ± 0.003 | 0.074 ± 0.001 | 0.290 ± 0.006 | 0.022 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.287 ± 0.005 | 0.070 ± 0.001 | 0.319 ± 0.010 | 0.013 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.252 ± 0.004 | 0.074 ± 0.001 | 0.315 ± 0.010 | 0.016 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.271 ± 0.015 | 0.083 ± 0.002 | 0.318 ± 0.007 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.061 ± 0.001 | 0.029 ± 0.000 | 0.410 ± 0.003 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.072 ± 0.002 | 0.030 ± 0.000 | 0.414 ± 0.004 | 0.013 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.062 ± 0.001 | 0.032 ± 0.000 | 0.416 ± 0.007 | 0.014 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.071 ± 0.003 | 0.031 ± 0.000 | 0.247 ± 0.003 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.077 ± 0.002 | 0.031 ± 0.000 | 0.247 ± 0.005 | 0.015 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.074 ± 0.001 | 0.034 ± 0.001 | 0.246 ± 0.003 | 0.016 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.070 ± 0.002 | 0.026 ± 0.000 | 0.264 ± 0.002 | 0.014 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.071 ± 0.001 | 0.031 ± 0.000 | 0.269 ± 0.004 | 0.018 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.091 ± 0.002 | 0.044 ± 0.001 | 0.284 ± 0.002 | 0.026 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.052 ± 0.001 | 0.025 ± 0.000 | 0.213 ± 0.010 | 0.015 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.051 ± 0.000 | 0.030 ± 0.001 | 0.216 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.068 ± 0.001 | 0.042 ± 0.001 | 0.229 ± 0.003 | 0.032 ± 0.000 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
