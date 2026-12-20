# CPU Linalg JVP/VJP Benchmark Results

- Target profile: `mac-cpu`
- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`
- Benchmark commit: `1f535e1fbaf9c29d77b73435cefd6fab66887ddc`

Generated from the explicit runs below; each section retains its own provenance and thread settings.

## Threads: 1

Source report: `data/results/mac-cpu/cpu/einsum/20261220_172548/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261220_172548/run.yaml`
- Timestamp: `2026-12-20T17:25:48.963158+00:00`

Latest run: `./scripts/run_all.sh 1`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261220_172548`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`


- CSV: `data/results/mac-cpu/cpu/einsum/20261220_172548/cpu_ops_t1_20261220_172548.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 1 | `256x256` | 14.915 ± 0.481 | 11.509 ± 5.624 | 8.356 ± 3.635 | 6.661 ± 0.541 |
| large | `grad_sum_eigh_jvp` | f64 | 1 | `512x512` | 80.178 ± 6.374 | 52.550 ± 0.464 | 36.948 ± 9.599 | 40.696 ± 8.159 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `256x256` | 8.583 ± 1.054 | 10.074 ± 1.659 | 7.381 ± 2.153 | 8.461 ± 2.618 |
| large | `grad_sum_eigh_vjp` | f64 | 1 | `512x512` | 45.216 ± 2.428 | 52.522 ± 1.147 | 34.435 ± 9.390 | 50.961 ± 8.498 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `256x256` | 9.886 ± 0.455 | 5.352 ± 0.094 | 3.429 ± 2.148 | 2.954 ± 0.126 |
| large | `grad_sum_lu_jvp` | f64 | 1 | `512x512` | 70.626 ± 6.082 | 34.721 ± 0.608 | 27.668 ± 9.888 | 24.072 ± 3.849 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `256x256` | 9.072 ± 0.735 | 7.519 ± 3.401 | 2.655 ± 1.396 | 2.659 ± 0.196 |
| large | `grad_sum_lu_vjp` | f64 | 1 | `512x512` | 70.411 ± 3.778 | 37.320 ± 9.502 | 12.338 ± 9.570 | 19.952 ± 2.294 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `256x256` | 14.050 ± 0.193 | 8.067 ± 0.149 | 3.407 ± 0.621 | 3.949 ± 0.042 |
| large | `grad_sum_qr_jvp` | f64 | 1 | `512x512` | 99.763 ± 8.137 | 59.367 ± 3.559 | 20.802 ± 2.754 | 30.429 ± 0.499 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `256x256` | 11.700 ± 1.188 | 9.352 ± 1.542 | 3.506 ± 1.256 | 3.827 ± 0.009 |
| large | `grad_sum_qr_vjp` | f64 | 1 | `512x512` | 79.192 ± 4.896 | 60.308 ± 7.533 | 16.428 ± 1.245 | 31.162 ± 1.530 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `256x256,rhs=1` | 1.053 ± 0.122 | 1.016 ± 0.241 | 0.531 ± 0.252 | 0.317 ± 0.012 |
| large | `grad_sum_solve_jvp` | f64 | 1 | `512x512,rhs=1` | 6.954 ± 0.876 | 6.404 ± 1.083 | 3.331 ± 1.771 | 1.464 ± 0.117 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `256x256,rhs=1` | 0.554 ± 0.022 | 1.189 ± 0.503 | 1.541 ± 1.252 | 0.382 ± 0.035 |
| large | `grad_sum_solve_vjp` | f64 | 1 | `512x512,rhs=1` | 3.635 ± 0.163 | 6.066 ± 0.181 | 3.752 ± 0.481 | 3.116 ± 0.892 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `256x256` | 25.018 ± 2.803 | 20.981 ± 3.088 | 11.499 ± 5.049 | 9.450 ± 0.255 |
| large | `grad_sum_svd_s_jvp` | f64 | 1 | `512x512` | 189.097 ± 5.649 | 134.227 ± 4.843 | 84.561 ± 16.161 | 66.048 ± 2.969 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `256x256` | 12.712 ± 0.673 | 21.783 ± 1.001 | 10.878 ± 1.152 | 9.464 ± 0.087 |
| large | `grad_sum_svd_s_vjp` | f64 | 1 | `512x512` | 86.136 ± 4.519 | 125.710 ± 3.227 | 72.122 ± 9.773 | 67.186 ± 11.202 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `2x2` | 0.026 ± 0.001 | 0.016 ± 0.001 | 0.075 ± 0.008 | 0.006 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `4x4` | 0.032 ± 0.001 | 0.019 ± 0.002 | 0.073 ± 0.020 | 0.008 ± 0.001 |
| small | `grad_sum_eigh_jvp` | f64 | 1 | `8x8` | 0.057 ± 0.008 | 0.028 ± 0.003 | 0.085 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `2x2` | 0.022 ± 0.001 | 0.015 ± 0.001 | 0.058 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `4x4` | 0.025 ± 0.000 | 0.015 ± 0.000 | 0.061 ± 0.002 | 0.009 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 1 | `8x8` | 0.026 ± 0.002 | 0.027 ± 0.008 | 0.073 ± 0.008 | 0.009 ± 0.001 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `2x2` | 0.061 ± 0.006 | 0.015 ± 0.000 | 0.118 ± 0.041 | 0.010 ± 0.004 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `4x4` | 0.065 ± 0.003 | 0.017 ± 0.002 | 0.101 ± 0.003 | 0.007 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 1 | `8x8` | 0.079 ± 0.014 | 0.019 ± 0.001 | 0.107 ± 0.004 | 0.006 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `2x2` | 0.046 ± 0.001 | 0.017 ± 0.001 | 0.097 ± 0.016 | 0.008 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `4x4` | 0.050 ± 0.005 | 0.017 ± 0.001 | 0.083 ± 0.004 | 0.007 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 1 | `8x8` | 0.049 ± 0.003 | 0.020 ± 0.005 | 0.090 ± 0.005 | 0.007 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `2x2` | 0.063 ± 0.008 | 0.022 ± 0.000 | 0.081 ± 0.011 | 0.009 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `4x4` | 0.053 ± 0.001 | 0.023 ± 0.000 | 0.076 ± 0.005 | 0.007 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 1 | `8x8` | 0.054 ± 0.001 | 0.039 ± 0.015 | 0.089 ± 0.014 | 0.005 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `2x2` | 0.054 ± 0.003 | 0.023 ± 0.000 | 0.077 ± 0.009 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `4x4` | 0.054 ± 0.008 | 0.027 ± 0.001 | 0.077 ± 0.007 | 0.008 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 1 | `8x8` | 0.059 ± 0.061 | 0.031 ± 0.007 | 0.090 ± 0.004 | 0.005 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `2x2,rhs=1` | 0.026 ± 0.014 | 0.010 ± 0.001 | 0.160 ± 0.018 | 0.009 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `4x4,rhs=1` | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.169 ± 0.017 | 0.007 ± 0.001 |
| small | `grad_sum_solve_jvp` | f64 | 1 | `8x8,rhs=1` | 0.024 ± 0.000 | 0.012 ± 0.003 | 0.176 ± 0.044 | 0.009 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `2x2,rhs=1` | 0.026 ± 0.002 | 0.010 ± 0.000 | 0.077 ± 0.005 | 0.009 ± 0.001 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `4x4,rhs=1` | 0.025 ± 0.001 | 0.011 ± 0.001 | 0.074 ± 0.008 | 0.007 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 1 | `8x8,rhs=1` | 0.024 ± 0.002 | 0.014 ± 0.003 | 0.076 ± 0.002 | 0.010 ± 0.003 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `2x2` | 0.025 ± 0.000 | 0.010 ± 0.000 | 0.118 ± 0.097 | 0.009 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `4x4` | 0.032 ± 0.014 | 0.015 ± 0.001 | 0.100 ± 0.108 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 1 | `8x8` | 0.041 ± 0.005 | 0.034 ± 0.008 | 0.122 ± 0.048 | 0.020 ± 0.003 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `2x2` | 0.020 ± 0.002 | 0.010 ± 0.001 | 0.063 ± 0.010 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `4x4` | 0.025 ± 0.010 | 0.013 ± 0.000 | 0.065 ± 0.082 | 0.011 ± 0.000 |
| small | `grad_sum_svd_s_vjp` | f64 | 1 | `8x8` | 0.030 ± 0.004 | 0.022 ± 0.011 | 0.074 ± 0.011 | 0.019 ± 0.004 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A

## Threads: 4

Source report: `data/results/mac-cpu/cpu/einsum/20261220_175925/linalg_jvp_vjp_report.md`.


- Suite: `cpu/linalg_jvp_vjp`
- Target profile: `mac-cpu`
- Suite file: `benchmarks/cpu/einsum.yaml`
- Run metadata: `data/results/mac-cpu/cpu/einsum/20261220_175925/run.yaml`
- Timestamp: `2026-12-20T17:59:25.128825+00:00`

Latest run: `./scripts/run_all.sh 4`.

Derived from the CPU ops CSV under `data/results/mac-cpu/cpu/einsum/20261220_175925`.

- tenferro-rs commit: `4a9a7fdca885c1717fdf5a7c7c6246920e796dcd`

### CPU Information

- Model: `Apple M1 (Virtual)`
- Vendor: `Apple`
- Logical CPUs: `3`
- Physical CPUs: `3`
- Sockets: `1`
- Cores per socket: `3`
- Threads per core: `1`
- NUMA nodes: `1`
- Performance levels: `Standard: 3 physical / 3 logical (L1i 192 KiB, L1d 128 KiB, L2 12 MiB, 3 CPUs/L2)`
- Python platform: `macOS-26.7.3-arm64-arm-64bit-Mach-O`
- Container: `none`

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

- PyTorch: BLAS provider `accelerate`, version `2.12.0`, BLAS_INFO `accelerate`, LAPACK_INFO `accelerate`
  - linked BLAS/LAPACK libs: `/System/Library/Frameworks/Accelerate.framework/Versions/A/Accelerate`; `@rpath/libomp.dylib`
- JAX: dot backend `xla_cpu`, version `0.10.1`, jaxlib `0.10.1`, default backend `cpu`, LAPACK provider `internal_lapack`
  - linked LAPACK libs: `bazel-out/darwin_arm64-opt/bin/jaxlib/cpu/_lapack.so`


- CSV: `data/results/mac-cpu/cpu/einsum/20261220_175925/cpu_ops_t4_20261220_175925.csv`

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
| large | `grad_sum_eigh_jvp` | f64 | 4 | `256x256` | 16.223 ± 0.576 | 10.266 ± 0.640 | 4.616 ± 0.642 | 7.673 ± 2.390 |
| large | `grad_sum_eigh_jvp` | f64 | 4 | `512x512` | 76.738 ± 6.551 | 52.922 ± 1.892 | 32.821 ± 2.091 | 42.557 ± 6.919 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `256x256` | 7.739 ± 1.013 | 10.674 ± 5.568 | 6.038 ± 0.357 | 6.939 ± 2.389 |
| large | `grad_sum_eigh_vjp` | f64 | 4 | `512x512` | 39.463 ± 1.730 | 50.027 ± 8.505 | 30.433 ± 4.778 | 40.018 ± 3.496 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `256x256` | 6.187 ± 2.638 | 3.879 ± 0.520 | 2.223 ± 0.559 | 3.775 ± 1.756 |
| large | `grad_sum_lu_jvp` | f64 | 4 | `512x512` | 41.506 ± 6.505 | 23.133 ± 7.551 | 24.438 ± 7.461 | 14.050 ± 1.272 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `256x256` | 6.621 ± 0.105 | 6.907 ± 2.302 | 1.676 ± 1.043 | 4.737 ± 1.670 |
| large | `grad_sum_lu_vjp` | f64 | 4 | `512x512` | 39.243 ± 5.029 | 23.445 ± 6.120 | 12.584 ± 2.385 | 14.370 ± 3.389 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `256x256` | 9.164 ± 1.601 | 9.245 ± 1.759 | 2.997 ± 1.154 | 5.826 ± 4.123 |
| large | `grad_sum_qr_jvp` | f64 | 4 | `512x512` | 78.324 ± 24.837 | 42.938 ± 4.036 | 16.795 ± 0.586 | 23.741 ± 2.786 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `256x256` | 8.835 ± 1.224 | 7.982 ± 1.303 | 3.282 ± 0.595 | 5.568 ± 2.172 |
| large | `grad_sum_qr_vjp` | f64 | 4 | `512x512` | 64.205 ± 8.921 | 42.538 ± 6.549 | 16.449 ± 0.958 | 24.632 ± 3.087 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `256x256,rhs=1` | 1.250 ± 0.169 | 1.480 ± 0.591 | 0.583 ± 0.123 | 0.504 ± 0.187 |
| large | `grad_sum_solve_jvp` | f64 | 4 | `512x512,rhs=1` | 6.469 ± 2.006 | 4.579 ± 0.454 | 1.990 ± 0.494 | 2.333 ± 0.254 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `256x256,rhs=1` | 0.493 ± 0.030 | 1.285 ± 0.654 | 0.588 ± 0.048 | 0.791 ± 0.211 |
| large | `grad_sum_solve_vjp` | f64 | 4 | `512x512,rhs=1` | 2.541 ± 0.200 | 4.286 ± 0.377 | 4.596 ± 0.501 | 1.894 ± 0.098 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `256x256` | 22.108 ± 1.113 | 22.924 ± 6.525 | 10.283 ± 2.061 | 12.070 ± 1.751 |
| large | `grad_sum_svd_s_jvp` | f64 | 4 | `512x512` | 144.392 ± 9.203 | 137.746 ± 9.243 | 56.205 ± 4.383 | 73.544 ± 7.457 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `256x256` | 11.555 ± 1.226 | 24.755 ± 3.434 | 8.659 ± 1.732 | 12.736 ± 5.309 |
| large | `grad_sum_svd_s_vjp` | f64 | 4 | `512x512` | 79.991 ± 9.649 | 123.823 ± 3.308 | 53.465 ± 10.634 | 76.676 ± 8.138 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `2x2` | 0.031 ± 0.007 | 0.016 ± 0.000 | 0.068 ± 0.008 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `4x4` | 0.034 ± 0.002 | 0.018 ± 0.003 | 0.223 ± 0.104 | 0.010 ± 0.000 |
| small | `grad_sum_eigh_jvp` | f64 | 4 | `8x8` | 0.037 ± 0.004 | 0.022 ± 0.007 | 0.088 ± 0.008 | 0.021 ± 0.006 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `2x2` | 0.026 ± 0.007 | 0.015 ± 0.003 | 0.054 ± 0.003 | 0.008 ± 0.000 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `4x4` | 0.031 ± 0.003 | 0.016 ± 0.000 | 0.082 ± 0.164 | 0.010 ± 0.001 |
| small | `grad_sum_eigh_vjp` | f64 | 4 | `8x8` | 0.029 ± 0.004 | 0.031 ± 0.005 | 0.063 ± 0.004 | 0.020 ± 0.007 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `2x2` | 0.064 ± 0.002 | 0.027 ± 0.015 | 0.290 ± 0.035 | 0.009 ± 0.002 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `4x4` | 0.075 ± 0.038 | 0.017 ± 0.001 | 0.276 ± 0.076 | 0.008 ± 0.000 |
| small | `grad_sum_lu_jvp` | f64 | 4 | `8x8` | 0.056 ± 0.001 | 0.023 ± 0.006 | 0.409 ± 0.171 | 0.010 ± 0.006 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `2x2` | 0.055 ± 0.006 | 0.021 ± 0.006 | 0.197 ± 0.005 | 0.007 ± 0.001 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `4x4` | 0.072 ± 0.020 | 0.019 ± 0.002 | 0.177 ± 0.011 | 0.008 ± 0.000 |
| small | `grad_sum_lu_vjp` | f64 | 4 | `8x8` | 0.055 ± 0.005 | 0.019 ± 0.003 | 0.305 ± 0.064 | 0.011 ± 0.005 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `2x2` | 0.058 ± 0.003 | 0.023 ± 0.001 | 0.105 ± 0.001 | 0.007 ± 0.002 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `4x4` | 0.069 ± 0.035 | 0.025 ± 0.001 | 0.176 ± 0.064 | 0.009 ± 0.001 |
| small | `grad_sum_qr_jvp` | f64 | 4 | `8x8` | 0.056 ± 0.021 | 0.030 ± 0.002 | 0.196 ± 0.038 | 0.015 ± 0.003 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `2x2` | 0.067 ± 0.015 | 0.025 ± 0.006 | 0.117 ± 0.006 | 0.007 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `4x4` | 0.067 ± 0.006 | 0.025 ± 0.001 | 0.191 ± 0.093 | 0.009 ± 0.000 |
| small | `grad_sum_qr_vjp` | f64 | 4 | `8x8` | 0.063 ± 0.004 | 0.026 ± 0.002 | 0.224 ± 0.056 | 0.016 ± 0.003 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `2x2,rhs=1` | 0.026 ± 0.001 | 0.011 ± 0.002 | 0.142 ± 0.007 | 0.009 ± 0.002 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `4x4,rhs=1` | 0.031 ± 0.001 | 0.011 ± 0.001 | 0.155 ± 0.022 | 0.006 ± 0.000 |
| small | `grad_sum_solve_jvp` | f64 | 4 | `8x8,rhs=1` | 0.026 ± 0.000 | 0.012 ± 0.002 | 0.203 ± 0.017 | 0.012 ± 0.006 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `2x2,rhs=1` | 0.030 ± 0.013 | 0.012 ± 0.002 | 0.074 ± 0.010 | 0.008 ± 0.002 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `4x4,rhs=1` | 0.027 ± 0.007 | 0.011 ± 0.000 | 0.074 ± 0.011 | 0.008 ± 0.000 |
| small | `grad_sum_solve_vjp` | f64 | 4 | `8x8,rhs=1` | 0.027 ± 0.001 | 0.012 ± 0.000 | 0.099 ± 0.014 | 0.010 ± 0.002 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `2x2` | 0.037 ± 0.018 | 0.011 ± 0.002 | 0.086 ± 0.004 | 0.009 ± 0.000 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `4x4` | 0.032 ± 0.004 | 0.014 ± 0.001 | 0.134 ± 0.072 | 0.013 ± 0.001 |
| small | `grad_sum_svd_s_jvp` | f64 | 4 | `8x8` | 0.037 ± 0.003 | 0.023 ± 0.001 | 0.126 ± 0.032 | 0.036 ± 0.011 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `2x2` | 0.024 ± 0.001 | 0.011 ± 0.003 | 0.061 ± 0.012 | 0.009 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `4x4` | 0.025 ± 0.003 | 0.014 ± 0.001 | 0.096 ± 0.038 | 0.011 ± 0.001 |
| small | `grad_sum_svd_s_vjp` | f64 | 4 | `8x8` | 0.026 ± 0.002 | 0.022 ± 0.001 | 0.077 ± 0.015 | 0.047 ± 0.009 |

### Loss Definitions

- `grad_sum_eigh`: loss = sum(eigenvalues); w.r.t. SPD input matrix A
- `grad_sum_lu`: loss = sum(L) + sum(U); w.r.t. input matrix A
- `grad_sum_qr`: loss = sum(Q) + sum(R); w.r.t. input matrix A
- `grad_sum_solve`: loss = sum(solve(A, b)); w.r.t. input matrix A (rhs fixed)
- `grad_sum_svd_s`: loss = sum(singular values); w.r.t. input matrix A
