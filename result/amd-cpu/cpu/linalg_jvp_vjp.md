# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`
- Benchmark commit: `bc8f4698f9340d07b411c27738e66c6c7e712cc3`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261213_175237/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261213_175237/run.yaml`
- Timestamp: `2026-12-13T17:52:37.923226+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261213_175237`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261213_175237/cpu_ops_t1_20261213_175237.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 11.603 ± 0.448 | 9.730 ± 0.695 | 5.227 ± 0.154 | 6.634 ± 0.218 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 59.345 ± 1.587 | 47.899 ± 2.660 | 31.570 ± 0.678 | 39.477 ± 2.116 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 6.351 ± 0.198 | 9.229 ± 0.360 | 4.657 ± 0.486 | 6.956 ± 0.839 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 36.177 ± 2.710 | 53.412 ± 4.613 | 24.710 ± 2.722 | 39.749 ± 1.212 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.783 ± 0.103 | 3.122 ± 0.016 | 4.587 ± 0.474 | 4.514 ± 0.430 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 40.418 ± 0.964 | 19.890 ± 0.163 | 40.493 ± 7.414 | 30.731 ± 1.538 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.984 ± 0.153 | 3.233 ± 0.071 | 2.687 ± 0.220 | 4.753 ± 0.250 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 38.639 ± 2.414 | 23.297 ± 0.802 | 19.399 ± 0.302 | 30.367 ± 1.235 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.924 ± 0.376 | 5.094 ± 0.138 | 3.719 ± 0.088 | 5.871 ± 0.267 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 65.876 ± 0.787 | 35.685 ± 0.604 | 24.019 ± 0.617 | 35.495 ± 1.883 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 6.667 ± 0.642 | 5.052 ± 0.208 | 3.557 ± 0.143 | 5.713 ± 0.106 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 53.450 ± 1.304 | 36.883 ± 1.479 | 22.978 ± 0.377 | 41.647 ± 3.037 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.919 ± 0.040 | 0.773 ± 0.069 | 0.800 ± 0.025 | 0.561 ± 0.016 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.516 ± 0.143 | 4.165 ± 0.055 | 3.186 ± 0.068 | 3.234 ± 0.129 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.544 ± 0.074 | 0.745 ± 0.074 | 0.953 ± 0.051 | 0.554 ± 0.031 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.536 ± 0.027 | 3.941 ± 0.429 | 4.715 ± 0.158 | 3.022 ± 0.134 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 22.181 ± 0.760 | 17.211 ± 1.113 | 9.561 ± 0.229 | 11.207 ± 0.574 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 132.035 ± 1.141 | 99.937 ± 2.816 | 65.893 ± 6.102 | 70.572 ± 4.589 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 11.609 ± 0.731 | 17.188 ± 1.264 | 7.920 ± 0.380 | 10.930 ± 0.455 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 69.928 ± 3.581 | 101.082 ± 3.471 | 49.002 ± 1.724 | 78.495 ± 3.021 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.087 ± 0.003 | 0.018 ± 0.001 | 0.101 ± 0.013 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.092 ± 0.002 | 0.020 ± 0.001 | 0.098 ± 0.005 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.108 ± 0.003 | 0.028 ± 0.002 | 0.112 ± 0.002 | 0.020 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.038 ± 0.002 | 0.018 ± 0.001 | 0.089 ± 0.011 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.039 ± 0.001 | 0.019 ± 0.001 | 0.092 ± 0.008 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.047 ± 0.002 | 0.028 ± 0.001 | 0.095 ± 0.003 | 0.022 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.228 ± 0.021 | 0.022 ± 0.000 | 0.150 ± 0.002 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.228 ± 0.002 | 0.023 ± 0.001 | 0.158 ± 0.012 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.252 ± 0.006 | 0.026 ± 0.001 | 0.152 ± 0.007 | 0.015 ± 0.002 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.094 ± 0.002 | 0.020 ± 0.001 | 0.130 ± 0.011 | 0.011 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.095 ± 0.003 | 0.020 ± 0.000 | 0.129 ± 0.008 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.109 ± 0.005 | 0.026 ± 0.000 | 0.128 ± 0.007 | 0.024 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.247 ± 0.003 | 0.028 ± 0.001 | 0.113 ± 0.006 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.255 ± 0.002 | 0.029 ± 0.000 | 0.111 ± 0.007 | 0.010 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.272 ± 0.003 | 0.034 ± 0.001 | 0.115 ± 0.010 | 0.023 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.086 ± 0.002 | 0.028 ± 0.002 | 0.120 ± 0.007 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.087 ± 0.004 | 0.029 ± 0.000 | 0.122 ± 0.009 | 0.011 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.099 ± 0.001 | 0.035 ± 0.002 | 0.128 ± 0.007 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.075 ± 0.006 | 0.019 ± 0.001 | 0.245 ± 0.011 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.077 ± 0.003 | 0.020 ± 0.001 | 0.261 ± 0.025 | 0.010 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.077 ± 0.004 | 0.020 ± 0.001 | 0.257 ± 0.023 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.044 ± 0.002 | 0.019 ± 0.000 | 0.112 ± 0.003 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.045 ± 0.002 | 0.019 ± 0.001 | 0.117 ± 0.007 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.045 ± 0.002 | 0.019 ± 0.000 | 0.117 ± 0.009 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.073 ± 0.003 | 0.013 ± 0.001 | 0.140 ± 0.008 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.079 ± 0.002 | 0.017 ± 0.001 | 0.143 ± 0.005 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.106 ± 0.003 | 0.030 ± 0.001 | 0.156 ± 0.004 | 0.024 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.036 ± 0.003 | 0.012 ± 0.000 | 0.102 ± 0.006 | 0.010 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.039 ± 0.001 | 0.016 ± 0.000 | 0.104 ± 0.007 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.051 ± 0.004 | 0.029 ± 0.002 | 0.109 ± 0.002 | 0.025 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261213_182839/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261213_182839/run.yaml`
- Timestamp: `2026-12-13T18:28:39.050194+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261213_182839`.

- tenferro-rs commit: `d87a554ba64117525dd5c2415b373f8ebd09891c`

### CPU Information

- Model: `INTEL(R) XEON(R) PLATINUM 8573C`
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


- CSV: `data/results/amd-cpu/cpu/einsum/20261213_182839/cpu_ops_t4_20261213_182839.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 14.539 ± 0.795 | 10.943 ± 0.900 | 4.335 ± 0.343 | 9.017 ± 0.531 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 40.838 ± 0.233 | 38.240 ± 2.243 | 21.690 ± 2.120 | 41.886 ± 1.202 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 7.234 ± 0.069 | 10.509 ± 0.735 | 3.875 ± 0.391 | 8.758 ± 0.301 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 25.040 ± 2.486 | 35.866 ± 0.544 | 16.479 ± 1.627 | 43.827 ± 2.145 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 5.258 ± 0.182 | 3.182 ± 0.043 | 3.278 ± 0.121 | 5.608 ± 1.017 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 26.565 ± 1.521 | 14.221 ± 0.282 | 21.008 ± 1.055 | 29.979 ± 4.992 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 4.495 ± 0.302 | 3.042 ± 0.115 | 2.496 ± 0.091 | 4.727 ± 2.767 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 23.457 ± 0.512 | 16.404 ± 1.645 | 13.353 ± 2.600 | 27.913 ± 6.005 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 7.389 ± 0.087 | 4.437 ± 0.040 | 2.653 ± 0.172 | 8.692 ± 0.929 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 40.901 ± 1.446 | 24.001 ± 0.972 | 13.487 ± 0.405 | 43.806 ± 8.105 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 5.610 ± 0.521 | 4.559 ± 0.180 | 2.627 ± 0.266 | 8.423 ± 0.535 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 32.943 ± 0.480 | 24.542 ± 3.242 | 13.181 ± 1.417 | 46.830 ± 5.954 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.215 ± 0.057 | 0.993 ± 0.018 | 0.771 ± 0.022 | 1.042 ± 0.647 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 4.252 ± 0.043 | 4.160 ± 0.064 | 1.948 ± 0.067 | 3.176 ± 0.207 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.683 ± 0.030 | 1.030 ± 0.055 | 1.135 ± 0.109 | 0.928 ± 0.066 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.331 ± 0.053 | 3.912 ± 0.198 | 2.885 ± 0.072 | 3.241 ± 0.451 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 25.351 ± 2.012 | 18.000 ± 0.750 | 8.915 ± 0.307 | 15.023 ± 3.958 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 101.209 ± 1.068 | 82.800 ± 3.276 | 46.775 ± 0.700 | 71.921 ± 7.418 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 12.442 ± 1.057 | 17.996 ± 0.722 | 7.767 ± 0.815 | 14.490 ± 1.367 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 51.404 ± 0.956 | 81.667 ± 1.923 | 36.933 ± 5.334 | 80.567 ± 3.614 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.092 ± 0.002 | 0.022 ± 0.001 | 0.098 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.099 ± 0.005 | 0.024 ± 0.001 | 0.098 ± 0.006 | 0.011 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.113 ± 0.006 | 0.034 ± 0.002 | 0.104 ± 0.009 | 0.018 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.043 ± 0.001 | 0.021 ± 0.001 | 0.088 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.045 ± 0.001 | 0.024 ± 0.002 | 0.096 ± 0.008 | 0.011 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.053 ± 0.002 | 0.032 ± 0.000 | 0.094 ± 0.005 | 0.019 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.252 ± 0.016 | 0.028 ± 0.002 | 0.216 ± 0.008 | 0.010 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.264 ± 0.004 | 0.028 ± 0.001 | 0.213 ± 0.020 | 0.011 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.277 ± 0.021 | 0.032 ± 0.000 | 0.208 ± 0.004 | 0.020 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.113 ± 0.005 | 0.025 ± 0.000 | 0.163 ± 0.018 | 0.010 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.109 ± 0.001 | 0.025 ± 0.000 | 0.165 ± 0.004 | 0.011 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.125 ± 0.003 | 0.031 ± 0.000 | 0.176 ± 0.012 | 0.020 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.269 ± 0.003 | 0.035 ± 0.001 | 0.154 ± 0.015 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.270 ± 0.005 | 0.037 ± 0.002 | 0.148 ± 0.004 | 0.011 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.291 ± 0.004 | 0.043 ± 0.001 | 0.150 ± 0.003 | 0.022 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.100 ± 0.002 | 0.035 ± 0.002 | 0.152 ± 0.002 | 0.009 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.101 ± 0.004 | 0.036 ± 0.001 | 0.153 ± 0.002 | 0.011 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.113 ± 0.010 | 0.041 ± 0.001 | 0.154 ± 0.003 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.083 ± 0.007 | 0.022 ± 0.000 | 0.241 ± 0.004 | 0.010 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.080 ± 0.001 | 0.024 ± 0.001 | 0.251 ± 0.012 | 0.010 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.083 ± 0.005 | 0.024 ± 0.001 | 0.260 ± 0.015 | 0.011 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.049 ± 0.001 | 0.023 ± 0.001 | 0.112 ± 0.002 | 0.010 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.049 ± 0.003 | 0.023 ± 0.001 | 0.114 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.051 ± 0.001 | 0.023 ± 0.002 | 0.116 ± 0.005 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.080 ± 0.004 | 0.015 ± 0.001 | 0.137 ± 0.011 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.083 ± 0.007 | 0.020 ± 0.001 | 0.147 ± 0.010 | 0.012 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.102 ± 0.002 | 0.033 ± 0.002 | 0.154 ± 0.005 | 0.024 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.039 ± 0.001 | 0.015 ± 0.001 | 0.105 ± 0.020 | 0.010 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.043 ± 0.001 | 0.019 ± 0.000 | 0.109 ± 0.007 | 0.013 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.059 ± 0.004 | 0.031 ± 0.001 | 0.107 ± 0.003 | 0.025 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
