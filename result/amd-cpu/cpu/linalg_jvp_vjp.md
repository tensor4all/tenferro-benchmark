# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `amd-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `dcd254659527b00ccbbbc038304a1217b3a6850a`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/amd-cpu/cpu/einsum/20261222_175231/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261222_175231/run.yaml`
- Timestamp: `2026-12-22T17:52:31.511205+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261222_175231`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261222_175231/cpu_ops_t1_20261222_175231.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 8.946 ± 0.217 | 7.028 ± 0.317 | 5.513 ± 0.384 | 7.425 ± 0.064 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 43.313 ± 0.521 | 35.878 ± 0.640 | 33.862 ± 0.867 | 45.278 ± 0.567 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 4.944 ± 0.069 | 6.759 ± 0.300 | 4.535 ± 0.299 | 7.392 ± 0.092 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 27.891 ± 0.159 | 35.991 ± 0.545 | 26.053 ± 0.695 | 45.123 ± 0.483 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 5.484 ± 0.142 | 3.378 ± 0.119 | 4.890 ± 0.276 | 5.117 ± 0.022 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 43.102 ± 0.205 | 21.485 ± 0.683 | 39.726 ± 0.984 | 33.916 ± 0.273 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 4.933 ± 0.035 | 3.288 ± 0.074 | 2.907 ± 0.293 | 5.114 ± 0.049 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 39.804 ± 0.867 | 25.071 ± 0.578 | 21.658 ± 0.708 | 34.324 ± 0.695 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 7.588 ± 0.115 | 5.126 ± 0.237 | 3.931 ± 0.299 | 6.696 ± 0.056 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 61.163 ± 0.631 | 37.167 ± 1.128 | 26.142 ± 1.115 | 39.973 ± 0.386 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 5.843 ± 0.110 | 5.220 ± 0.360 | 3.817 ± 0.216 | 6.520 ± 0.176 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 51.369 ± 0.376 | 37.332 ± 0.745 | 25.246 ± 0.795 | 45.305 ± 0.810 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 0.748 ± 0.009 | 0.730 ± 0.032 | 0.860 ± 0.050 | 0.623 ± 0.011 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 4.348 ± 0.115 | 4.100 ± 0.018 | 3.170 ± 0.041 | 3.600 ± 0.098 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.426 ± 0.004 | 0.720 ± 0.026 | 1.235 ± 0.053 | 0.668 ± 0.054 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 2.179 ± 0.164 | 4.054 ± 0.017 | 5.090 ± 0.093 | 3.466 ± 0.068 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 18.069 ± 0.133 | 15.393 ± 0.087 | 10.194 ± 0.842 | 12.330 ± 0.240 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 124.675 ± 12.906 | 98.768 ± 1.636 | 69.363 ± 3.730 | 78.646 ± 1.542 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 9.473 ± 0.095 | 15.036 ± 0.137 | 8.688 ± 0.153 | 12.396 ± 0.101 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 59.439 ± 0.774 | 94.709 ± 0.532 | 52.223 ± 0.981 | 86.276 ± 0.813 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.030 ± 0.001 | 0.016 ± 0.001 | 0.103 ± 0.097 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.033 ± 0.001 | 0.019 ± 0.001 | 0.101 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.043 ± 0.016 | 0.026 ± 0.000 | 0.112 ± 0.007 | 0.021 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.092 ± 0.005 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.028 ± 0.001 | 0.017 ± 0.000 | 0.097 ± 0.009 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.031 ± 0.001 | 0.024 ± 0.000 | 0.101 ± 0.003 | 0.021 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.072 ± 0.001 | 0.021 ± 0.001 | 0.157 ± 0.021 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.073 ± 0.001 | 0.020 ± 0.001 | 0.156 ± 0.005 | 0.011 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.074 ± 0.001 | 0.024 ± 0.000 | 0.157 ± 0.007 | 0.026 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.061 ± 0.001 | 0.020 ± 0.000 | 0.136 ± 0.008 | 0.011 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.063 ± 0.001 | 0.019 ± 0.001 | 0.129 ± 0.006 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.063 ± 0.001 | 0.022 ± 0.001 | 0.140 ± 0.007 | 0.024 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.066 ± 0.000 | 0.026 ± 0.001 | 0.118 ± 0.007 | 0.010 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.067 ± 0.002 | 0.028 ± 0.001 | 0.114 ± 0.006 | 0.011 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.084 ± 0.020 | 0.031 ± 0.000 | 0.120 ± 0.006 | 0.022 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.062 ± 0.003 | 0.026 ± 0.001 | 0.129 ± 0.012 | 0.010 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.061 ± 0.004 | 0.028 ± 0.001 | 0.123 ± 0.007 | 0.011 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.080 ± 0.045 | 0.032 ± 0.000 | 0.127 ± 0.010 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.031 ± 0.000 | 0.014 ± 0.001 | 0.259 ± 0.020 | 0.011 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.031 ± 0.001 | 0.014 ± 0.000 | 0.251 ± 0.018 | 0.011 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.030 ± 0.001 | 0.015 ± 0.000 | 0.264 ± 0.007 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.027 ± 0.000 | 0.014 ± 0.000 | 0.124 ± 0.005 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.027 ± 0.001 | 0.014 ± 0.001 | 0.120 ± 0.010 | 0.012 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.027 ± 0.000 | 0.015 ± 0.001 | 0.122 ± 0.008 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.027 ± 0.001 | 0.013 ± 0.000 | 0.155 ± 0.006 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.032 ± 0.001 | 0.016 ± 0.001 | 0.154 ± 0.006 | 0.013 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.046 ± 0.001 | 0.026 ± 0.001 | 0.168 ± 0.002 | 0.025 ± 0.002 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.022 ± 0.002 | 0.012 ± 0.000 | 0.105 ± 0.008 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.024 ± 0.002 | 0.015 ± 0.001 | 0.108 ± 0.007 | 0.013 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.033 ± 0.001 | 0.025 ± 0.000 | 0.116 ± 0.003 | 0.027 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/amd-cpu/cpu/einsum/20261222_182656/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `amd-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/amd-cpu/cpu/einsum/20261222_182656/run.yaml`
- Timestamp: `2026-12-22T18:26:56.244846+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/amd-cpu/cpu/einsum/20261222_182656`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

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


- CSV: `data/results/amd-cpu/cpu/einsum/20261222_182656/cpu_ops_t4_20261222_182656.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 11.622 ± 0.216 | 8.589 ± 0.545 | 7.437 ± 3.500 | 8.980 ± 0.818 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 29.995 ± 0.449 | 26.761 ± 0.167 | 23.770 ± 1.318 | 44.963 ± 6.816 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 6.390 ± 0.182 | 8.748 ± 0.325 | 4.006 ± 0.099 | 9.978 ± 3.080 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 18.390 ± 0.387 | 26.526 ± 0.618 | 17.336 ± 0.965 | 40.827 ± 1.544 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 4.684 ± 0.052 | 2.821 ± 0.198 | 3.369 ± 0.026 | 4.702 ± 0.831 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 27.799 ± 0.213 | 15.491 ± 0.183 | 23.011 ± 0.467 | 30.969 ± 7.009 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 3.994 ± 0.035 | 2.992 ± 0.134 | 2.443 ± 0.050 | 5.689 ± 1.174 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 24.908 ± 0.248 | 16.867 ± 0.129 | 12.702 ± 0.165 | 33.430 ± 3.056 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 6.219 ± 0.084 | 4.163 ± 0.289 | 2.897 ± 0.137 | 7.987 ± 0.911 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 40.765 ± 0.319 | 24.134 ± 1.109 | 15.257 ± 0.411 | 40.960 ± 10.557 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 4.710 ± 0.022 | 4.156 ± 0.089 | 2.912 ± 0.020 | 8.662 ± 0.816 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 33.347 ± 0.759 | 23.497 ± 0.219 | 14.676 ± 0.508 | 46.032 ± 8.349 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.193 ± 0.018 | 0.868 ± 0.052 | 0.874 ± 0.096 | 0.825 ± 0.075 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 3.784 ± 0.033 | 3.449 ± 0.039 | 2.134 ± 0.071 | 3.496 ± 0.345 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.551 ± 0.012 | 0.874 ± 0.013 | 0.913 ± 0.041 | 0.862 ± 0.080 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 1.940 ± 0.047 | 3.452 ± 0.036 | 3.146 ± 0.082 | 3.335 ± 0.153 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 21.012 ± 0.272 | 15.712 ± 0.586 | 9.651 ± 0.501 | 13.742 ± 1.372 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 91.896 ± 1.233 | 68.383 ± 1.617 | 50.747 ± 0.843 | 80.955 ± 4.711 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 11.269 ± 0.106 | 15.599 ± 0.252 | 8.617 ± 0.327 | 14.012 ± 3.692 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 46.248 ± 0.447 | 69.407 ± 1.624 | 39.274 ± 1.107 | 80.265 ± 8.050 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.032 ± 0.000 | 0.018 ± 0.000 | 0.103 ± 0.006 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.036 ± 0.001 | 0.021 ± 0.000 | 0.107 ± 0.003 | 0.011 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.046 ± 0.001 | 0.028 ± 0.001 | 0.113 ± 0.002 | 0.019 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.027 ± 0.000 | 0.017 ± 0.000 | 0.097 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.029 ± 0.001 | 0.019 ± 0.000 | 0.097 ± 0.004 | 0.012 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.035 ± 0.000 | 0.025 ± 0.000 | 0.103 ± 0.002 | 0.019 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.079 ± 0.001 | 0.024 ± 0.000 | 0.216 ± 0.018 | 0.011 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.081 ± 0.001 | 0.025 ± 0.000 | 0.227 ± 0.009 | 0.012 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.086 ± 0.005 | 0.026 ± 0.001 | 0.228 ± 0.011 | 0.020 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.068 ± 0.001 | 0.022 ± 0.000 | 0.172 ± 0.008 | 0.010 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.068 ± 0.001 | 0.023 ± 0.000 | 0.182 ± 0.007 | 0.012 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.075 ± 0.000 | 0.025 ± 0.001 | 0.178 ± 0.003 | 0.019 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.074 ± 0.001 | 0.030 ± 0.000 | 0.155 ± 0.009 | 0.010 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.077 ± 0.001 | 0.031 ± 0.001 | 0.162 ± 0.005 | 0.012 ± 0.000 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.084 ± 0.002 | 0.034 ± 0.000 | 0.165 ± 0.008 | 0.021 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.067 ± 0.001 | 0.030 ± 0.000 | 0.162 ± 0.008 | 0.009 ± 0.001 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.069 ± 0.000 | 0.032 ± 0.000 | 0.168 ± 0.007 | 0.011 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.077 ± 0.002 | 0.034 ± 0.001 | 0.169 ± 0.002 | 0.019 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.033 ± 0.000 | 0.015 ± 0.000 | 0.261 ± 0.002 | 0.011 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.033 ± 0.001 | 0.016 ± 0.000 | 0.264 ± 0.007 | 0.011 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.035 ± 0.001 | 0.017 ± 0.001 | 0.266 ± 0.004 | 0.011 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.029 ± 0.000 | 0.016 ± 0.000 | 0.122 ± 0.004 | 0.011 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.029 ± 0.001 | 0.016 ± 0.000 | 0.119 ± 0.008 | 0.012 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.030 ± 0.000 | 0.019 ± 0.002 | 0.123 ± 0.003 | 0.012 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.030 ± 0.001 | 0.014 ± 0.000 | 0.149 ± 0.013 | 0.010 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.035 ± 0.000 | 0.018 ± 0.000 | 0.154 ± 0.006 | 0.013 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.050 ± 0.000 | 0.028 ± 0.001 | 0.169 ± 0.004 | 0.024 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.025 ± 0.000 | 0.014 ± 0.000 | 0.107 ± 0.007 | 0.010 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.027 ± 0.000 | 0.017 ± 0.000 | 0.109 ± 0.003 | 0.014 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.035 ± 0.000 | 0.027 ± 0.000 | 0.119 ± 0.001 | 0.025 ± 0.001 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
